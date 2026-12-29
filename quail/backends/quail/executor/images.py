"""Image documents on the GPU: pixels, the vision encoder, and positions.

A token store holds an image document as the vision start token, one
token per merged patch, and the vision end token. Each image token's
id is ``IMAGE_TOKEN_BASE`` or more: the image's first id plus the
token's index, row by row. ``RegionImages`` reads each image's PNG from
its scan's value columns, runs the model's vision encoder on the images
a chunk reads, and gives each image token its embedding.

Qwen's vision models give an image token at row ``i`` and column ``j``
of an image that starts at position ``s`` the rotary position
``(s, s + i, s + j)`` (time, height, width), and the token after the
image the position ``s + max(rows, columns)``: an image of ``N`` tokens
advances the positions by ``max(rows, columns)``, not ``N``. Quail's
positions also say where each token's KV goes, so they stay one per
token; ``RegionImages.rotary_positions`` gives every row after an image
its position less the image's ``N - max(rows, columns)``.
"""

from __future__ import annotations

import io
import logging
import struct
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
from _quail_native import AUDIO_TOKEN_BASE, IMAGE_TOKEN_BASE, image_size

logger = logging.getLogger("quail")

TEMPORAL_PATCH = 2
IMAGE_SIGNATURES = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")
DECODE_THREADS = 8
ENCODER_PATCHES = 32_768
UNDECODED_SHADE = 128
DEFAULT_IMAGE_MAX_TOKENS = 512


@dataclass(frozen=True)
class Image:
    """One image of a region: its first token id, size, and encoded bytes.

    The size is the one the model reads the image at; the bytes are a
    PNG or a JPEG.
    """

    first: int
    rows: int
    columns: int
    encoded: bytes

    @property
    def tokens(self) -> int:
        return self.rows * self.columns

    @property
    def shift(self) -> int:
        """How much less the rows after the image advance than its tokens."""
        return self.tokens - max(self.rows, self.columns)


def document_key(key):
    """The (alias, document) an arena key names, or None.

    A document's key is (alias, document); a map's branch and an
    extraction's own documents nest it in a longer tuple.
    """
    if not isinstance(key, tuple):
        return None
    if len(key) == 2 and isinstance(key[0], str) and isinstance(
            key[1], (int, np.integer)):
        return key[0], int(key[1])
    for part in key:
        found = document_key(part)
        if found is not None:
            return found
    return None


def png_size(png: bytes) -> tuple[int, int]:
    """The (width, height) of a PNG's header."""
    return (int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big"))


def pixel_patches(torch, rgb, patch_pixels: int, merge: int, *,
                  normalize: bool = True):
    """An image's pixels as the vision encoder's patches, in Qwen's order.

    Args:
        torch: The torch module.
        rgb: The image, (height, width, 3) uint8 on the GPU.
        patch_pixels: The side of one patch, in pixels.
        merge: The patches merged along each side of one image token.
        normalize: Scale [0, 255] to [-1, 1] here; False when the
            encoder normalizes on the device itself.

    Returns:
        (patches, grid): (rows * columns * 4, 1536) float32 patches, and
        the (1, height, width) patch grid, as Qwen2VLImageProcessor
        writes them.
    """
    height, width, _ = rgb.shape
    grid_h, grid_w = height // patch_pixels, width // patch_pixels
    x = rgb.permute(2, 0, 1).float()
    if normalize:
        x = x.div(255.0).sub(0.5).div(0.5)
    x = x.unsqueeze(0).expand(TEMPORAL_PATCH, -1, -1, -1)
    x = x.reshape(1, TEMPORAL_PATCH, 3, grid_h // merge, merge, patch_pixels,
                  grid_w // merge, merge, patch_pixels)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    patches = x.reshape(grid_h * grid_w, 3 * TEMPORAL_PATCH * patch_pixels ** 2)
    return patches, (1, grid_h, grid_w)


def decode_image(image: Image, token_pixels: int, unified=False) -> np.ndarray:
    """An image's pixels at the size the model reads, as (height, width, 3) uint8.

    An image whose data does not decode, such as a truncated JPEG,
    reads as gray at the size the planner counted, with a warning.

    Args:
        image: The image.
        token_pixels: The pixels along each side of one image token.
        unified: Use the Gemma 4 Unified processor's tensor resize.
    """
    from PIL import Image as PILImage

    width, height = image.columns * token_pixels, image.rows * token_pixels
    try:
        with PILImage.open(io.BytesIO(image.encoded)) as opened:
            if (opened.mode in ("RGBA", "LA", "PA")
                    or "transparency" in opened.info):
                rgba = opened.convert("RGBA")
                canvas = PILImage.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = PILImage.alpha_composite(canvas, rgba).convert("RGB")
            else:
                rgb = opened.convert("RGB")
    except (OSError, SyntaxError, ValueError, struct.error,
            PILImage.DecompressionBombError) as error:
        logger.warning(
            "an image of %d by %d tokens does not decode (%s); the model reads "
            "it as gray", image.columns, image.rows, type(error).__name__)
        return np.full((height, width, 3), UNDECODED_SHADE, dtype=np.uint8)
    if unified and rgb.size != (width, height):
        from torchvision.transforms.v2 import functional as vision

        tensor = vision.pil_to_tensor(rgb)
        resized = vision.resize(tensor, [height, width],
                                interpolation=vision.InterpolationMode.BICUBIC,
                                antialias=True)
        return resized.permute(1, 2, 0).numpy()
    if rgb.size != (width, height):
        rgb = rgb.resize((width, height), PILImage.Resampling.BICUBIC)
    return np.asarray(rgb)


def unified_patches(image: Image, side: int):
    """Return unscaled RGB patches and their (column, row) coordinates."""
    pixels = decode_image(image, side, unified=True)
    grid = np.indices((image.rows, image.columns))[::-1].reshape(2, -1).T
    patches = pixels.reshape(image.rows, side, image.columns, side, 3)
    return patches.transpose(0, 2, 1, 3, 4).reshape(image.tokens, -1), grid


def unified_embeddings(visual, pixels, positions):
    """Project raw RGB patches and their coordinates into the language model."""
    encoder = visual.vision_embedder
    values = pixels.float().mul_(1 / 255).to(encoder.pos_embedding.dtype)
    return visual.embed_vision(encoder(values, positions))


class RegionImages:
    """The images a region's documents hold, and their embeddings.

    Args:
        documents: The region's token documents by alias.
        columns: The region's value columns by alias; an alias whose
            documents are images has a binary column of their PNGs or
            JPEGs.
        spec: The model's spec, whose image fields size each image.
    """

    def __init__(self, documents: dict, columns: dict, spec, *, staging=None):
        self.patch_pixels = spec.image_patch_pixels
        self.merge = spec.image_merge
        self.token_pixels = self.patch_pixels * self.merge
        self._staging = staging
        self.unified = spec.image_encoder == "gemma4_unified"
        self.images: dict[int, Image] = {}
        self.firsts: dict[str, list[tuple[int, ...]]] = {}
        for alias, table in columns.items():
            column = _binary_column(table)
            if column is None or alias not in documents:
                continue
            bounds = (spec.image_min_pixels,
                      _max_pixels(spec, column.type, self.token_pixels),
                      self.unified)
            store = documents[alias]
            firsts = []
            for index, value in enumerate(column.to_pylist()):
                parts = value if isinstance(value, list) else [value]
                parts = [part.get("image") if isinstance(part, dict) else part
                         for part in parts]
                encoded = [part for part in parts
                           if part is not None and part.startswith(IMAGE_SIGNATURES)]
                found = (tuple(_image_firsts(tokens_of(store[index])))
                         if encoded else ())
                firsts.append(found)
                for first, image in zip(found, encoded, strict=True):
                    if first not in self.images:
                        width, height = image_size(image, self.token_pixels, *bounds)
                        self.images[first] = Image(
                            first, height // self.token_pixels,
                            width // self.token_pixels, image)
            self.firsts[alias] = firsts
        order = sorted(self.images)
        self._sorted = np.asarray(order, dtype=np.int64)
        self._pool = None
        self._pixels: dict = {}
        if self.images:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(max_workers=DECODE_THREADS)
            if not self.unified:
                self._pixels = {first: self._pool.submit(decode_image, image,
                                                         self.token_pixels)
                                for first, image in self.images.items()}
        self._embeddings: dict[int, object] = {}
        self._encoder_events: list = []
        self.decode_wait_s = 0.0
        self.encoded = 0
        self._starts: dict = {}
        self._image_starts: dict[int, int] = {}

    def __bool__(self) -> bool:
        return bool(self.images)

    def encoder_s(self) -> float:
        """The GPU seconds the vision encoder took so far."""
        return sum(start.elapsed_time(end) for start, end in
                   self._encoder_events) / 1000.0

    def close(self) -> None:
        """Stop decoding and drop every image's pixels and embeddings."""
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
        self._pixels.clear()
        self._embeddings.clear()

    def image_of(self, token: int) -> Image:
        """The image a token id belongs to."""
        at = int(np.searchsorted(self._sorted, token, side="right")) - 1
        return self.images[int(self._sorted[at])]

    def prefill_end(self, prefixes, anchor, end):
        """Keep all patches of a bidirectional image in one forward pass."""
        token = int(prefixes[anchor][end])
        if IMAGE_TOKEN_BASE <= token < AUDIO_TOKEN_BASE:
            return end - (token - self.image_of(token).first)
        return end

    def key_images(self, key) -> list[Image]:
        """The images an arena key's document holds, in order."""
        found = document_key(key)
        if found is None or found[0] not in self.firsts:
            return []
        return [self.images[first] for first in self.firsts[found[0]][found[1]]]


    def embed(self, torch, visual, chunk, text_embed):
        """The input embeddings of a chunk's token ids.

        The rows are found from the host's copy of the ids, so the GPU
        loop does not wait for the device.

        Args:
            torch: The torch module.
            visual: The model's vision encoder.
            chunk: The packed chunk.
            text_embed: The model's token embedding module.
        """
        ids = chunk.input_ids
        hidden = text_embed(ids.masked_fill(ids >= IMAGE_TOKEN_BASE, 0))
        self.overlay(torch, visual, chunk, hidden)
        return hidden

    def overlay(self, torch, visual, chunk, hidden):
        """Replace only image rows in a chunk's embeddings."""
        host = host_array(chunk.host_ids, chunk.input_ids)
        image_rows = np.flatnonzero(
            (host >= IMAGE_TOKEN_BASE) & (host < AUDIO_TOKEN_BASE))
        if not len(image_rows):
            return
        tokens = host[image_rows]
        starts = self._sorted[np.searchsorted(self._sorted, tokens, side="right") - 1]
        unique_starts, inverse = np.unique(starts, return_inverse=True)
        firsts = unique_starts.tolist()
        missing = [first for first in firsts if first not in self._embeddings]
        if missing:
            self._encode(torch, visual, missing, hidden.dtype)
        if self.unified:
            chunk.meta["image_canvas"] = self._image_canvas(
                torch, chunk.meta["unified"], image_rows, starts, hidden.device)
        scatter_embeddings(
            torch, hidden, image_rows, tokens, starts, unique_starts, inverse,
            self.images, self._embeddings, staging=getattr(self, "_staging", None))

    def _image_canvas(self, torch, unified, rows, starts, device):
        """Give each image bidirectional attention up to its last patch."""
        offsets = np.asarray(unified["cu_q_host"])
        sequences = np.searchsorted(offsets, rows, side="right") - 1
        boundaries = np.flatnonzero((np.diff(rows) != 1) | (np.diff(starts) != 0)
                                    | (np.diff(sequences) != 0)) + 1
        cumulative = np.r_[0, boundaries, len(rows)]
        last = cumulative[1:] - 1
        sequence = sequences[last]
        pool = unified.get("sliding", unified)
        trailing = offsets[sequence + 1] - rows[last] - 1
        used = np.asarray(pool["used_host"])[sequence] - trailing

        def upload(name, values):
            return _upload(torch, values, device, staging=self._staging, name=name)

        return dict(rows=upload("image_rows", rows),
                    cu_q=upload("image_offsets", cumulative).int(),
                    max_q=int(np.diff(cumulative).max()),
                    table=pool["table"].index_select(
                        0, upload("image_sequence", sequence)),
                    used=upload("image_used", used).int(), max_used=int(used.max()))

    def _encode(self, torch, visual, firsts, dtype):
        """Run the vision encoder on images, keeping their embeddings.

        Images go in calls of at most ENCODER_PATCHES patches, and an
        image larger than that alone.
        """
        batch, patches = [], 0
        for first in firsts:
            size = self.merge * self.merge * self.images[first].tokens
            if batch and patches + size > ENCODER_PATCHES:
                self._encode_batch(torch, visual, batch, dtype)
                batch, patches = [], 0
            batch.append(first)
            patches += size
        if batch:
            self._encode_batch(torch, visual, batch, dtype)

    def _unified_inputs(self, torch, device, firsts):
        import time

        waited = time.perf_counter()
        futures = [self._pool.submit(unified_patches, self.images[first],
                                     self.token_pixels) for first in firsts]
        patches, grids = zip(*(future.result() for future in futures), strict=True)
        self.decode_wait_s += time.perf_counter() - waited
        pixels = np.concatenate(patches)
        if self._staging is None:
            values = torch.from_numpy(pixels).to(device)
        else:
            values = self._staging.copy(
                "image_pixels", pixels, torch.uint8).view(pixels.shape)
        positions = _upload(torch, np.concatenate(grids), device,
                            staging=self._staging, name="image_xy").view(-1, 2)
        return values, positions

    def _qwen_inputs(self, torch, visual, device, firsts):
        import time

        normalize = not hasattr(getattr(visual, "input_norm", None), "weight")
        patches, grids = [], []
        for first in firsts:
            waited = time.perf_counter()
            future = self._pixels.pop(first, None)
            pixels = (decode_image(self.images[first], self.token_pixels)
                      if future is None else future.result())
            self.decode_wait_s += time.perf_counter() - waited
            rgb = torch.from_numpy(pixels.copy()).to(device)
            found, grid = pixel_patches(torch, rgb, self.patch_pixels,
                                        self.merge, normalize=normalize)
            patches.append(found)
            grids.append(grid)
        return (torch.cat(patches).to(module_dtype(visual)),
                torch.tensor(grids, dtype=torch.int64, device=device))

    def _encode_batch(self, torch, visual, firsts, dtype):
        """Run the vision encoder on one call's images."""
        device = module_device(visual)
        if self.unified:
            pixels, positions = self._unified_inputs(torch, device, firsts)
        else:
            pixels, positions = self._qwen_inputs(torch, visual, device, firsts)
        timed = pixels.is_cuda
        if timed:
            start, end = (torch.cuda.Event(enable_timing=True),
                          torch.cuda.Event(enable_timing=True))
            start.record()
        if self.unified:
            embeddings = unified_embeddings(visual, pixels, positions)
        else:
            embeddings = visual(pixels, grid_thw=positions)
        if timed:
            end.record()
            self._encoder_events.append((start, end))
        self.encoded += len(firsts)
        sizes = [self.images[first].tokens for first in firsts]
        for first, found in zip(firsts, embeddings.split(sizes), strict=True):
            self._embeddings[first] = found.to(dtype)


    def rotary_positions(self, chunk, answer_keys):
        """Each row's rotary position, or None for a chunk of no image.

        Returns (3, rows) positions for a chunk with image tokens, the
        rows' positions less their images' shifts for one without, and
        None when no row follows an image. A document of several images
        shifts each row by every image that ends before it.

        Args:
            chunk: The packed chunk.
            answer_keys: The arena's answer slot keys, for decode rows.
        """
        if self.unified:
            return None
        ids = host_array(chunk.host_ids, chunk.input_ids)
        positions = host_array(chunk.host_positions, chunk.positions)
        rotary = np.broadcast_to(positions, (3, len(positions))).copy()
        changed = False
        for key, row0, _, end in chunk.row_spans:
            images = self.key_images(key)
            if not images:
                continue
            rows = slice(row0, end)
            found = ids[rows]
            marked = (found >= IMAGE_TOKEN_BASE) & (found < AUDIO_TOKEN_BASE)
            starts = self._starts.setdefault(key, {})
            index = np.flatnonzero(marked)
            if len(index):
                firsts = self._sorted[np.searchsorted(
                    self._sorted, found[index], side="right") - 1]
                for first in np.unique(firsts).tolist():
                    at = int(np.flatnonzero(firsts == first)[0])
                    start = int(positions[row0 + index[at]]
                                - (found[index[at]] - first))
                    starts[first] = start
                    self._image_starts[first] = start
            for image in images:
                if image.first not in starts and image.first in self._image_starts:
                    starts[image.first] = self._image_starts[image.first]
            known = sorted((starts[image.first], image) for image in images
                           if image.first in starts)
            if not known:
                continue
            ends = np.array([start + image.tokens for start, image in known])
            shifted = np.cumsum([image.shift for _, image in known])
            before = np.searchsorted(ends, positions[rows], side="right")
            shift = np.where(before > 0, shifted[np.maximum(before, 1) - 1], 0)
            plain = np.flatnonzero(~marked)
            rotary[:, row0 + plain] -= shift[plain]
            if len(index):
                within = found[index] - firsts
                columns = np.array([self.images[first].columns
                                    for first in firsts.tolist()])
                anchors = np.array([starts[first] for first in firsts.tolist()])
                anchors = anchors - shift[index]
                grid_row, grid_column = np.divmod(within, columns)
                rotary[0, row0 + index] = anchors
                rotary[1, row0 + index] = anchors + grid_row
                rotary[2, row0 + index] = anchors + grid_column
            changed = True
        decode = chunk.decode_rows
        if decode is not None and len(decode):
            first = len(ids) - len(decode)
            for row, slot in enumerate(np.asarray(decode.slots).tolist()):
                images = self.key_images(answer_keys[slot])
                if images:
                    rotary[:, first + row] -= sum(image.shift for image in images)
                    changed = True
        if not changed:
            return None
        import torch

        if (rotary[1:] == rotary[0]).all():
            rotary = rotary[0]
        return _upload(torch, rotary, chunk.positions.device)


class EmbeddingCache:
    """LRU embedding map tracking distinct backing storage bytes in O(1)."""

    def __init__(self):
        self._entries: OrderedDict[int, object] = OrderedDict()
        self._storage: dict[int, tuple[int, int]] = {}
        self._storage_refs: dict[int, int] = {}
        self.storage_bytes = 0

    def __contains__(self, key: int) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    def __getitem__(self, key: int):
        return self._entries[key]

    def __setitem__(self, key: int, tensor) -> None:
        if key in self._entries:
            self.pop(key)
        storage = tensor.untyped_storage()
        pointer, size = storage.data_ptr(), storage.nbytes()
        self._entries[key] = tensor
        self._storage[key] = (pointer, size)
        refs = self._storage_refs.get(pointer, 0) + 1
        self._storage_refs[pointer] = refs
        if refs == 1:
            self.storage_bytes += size

    def touch(self, key: int) -> None:
        """Move an existing key to the most-recently-used position."""
        self._entries.move_to_end(key)

    def pop(self, key: int, default=None):
        """Remove and return key's tensor, updating retained storage bytes."""
        if key not in self._entries:
            return default
        tensor = self._entries.pop(key)
        pointer, size = self._storage.pop(key)
        refs = self._storage_refs[pointer] - 1
        if refs:
            self._storage_refs[pointer] = refs
        else:
            del self._storage_refs[pointer]
            self.storage_bytes -= size
        return tensor

    def clear(self) -> None:
        """Drop every cached tensor and reset storage accounting."""
        self._entries.clear()
        self._storage.clear()
        self._storage_refs.clear()
        self.storage_bytes = 0

    def values(self):
        return self._entries.values()

    def trim(
        self,
        limit_bytes: int,
        *,
        protected: set[int] | frozenset[int] = frozenset(),
    ) -> None:
        """Evict oldest unprotected entries until storage_bytes fits limit_bytes."""
        if self.storage_bytes <= limit_bytes:
            return
        skipped = 0
        while self.storage_bytes > limit_bytes and skipped < len(self._entries):
            key = next(iter(self._entries))
            if key in protected:
                self.touch(key)
                skipped += 1
            else:
                self.pop(key)


def retained_storage_bytes(embeddings) -> int:
    """Return total distinct backing storage bytes pinned by cached tensors."""
    if isinstance(embeddings, EmbeddingCache):
        return embeddings.storage_bytes
    seen: set[int] = set()
    total = 0
    for tensor in embeddings.values():
        storage = tensor.untyped_storage()
        pointer = storage.data_ptr()
        if pointer not in seen:
            seen.add(pointer)
            total += storage.nbytes()
    return total


def trim_embedding_cache(
    embeddings,
    limit_bytes: int,
    *,
    protected: set[int] | frozenset[int] = frozenset(),
) -> None:
    """Evict oldest unprotected embeddings until retained storage fits limit_bytes."""
    if isinstance(embeddings, EmbeddingCache):
        embeddings.trim(limit_bytes, protected=protected)
        return
    storages: dict[int, tuple[int, int]] = {}
    refs: dict[int, int] = {}
    total = 0
    for key, tensor in embeddings.items():
        storage = tensor.untyped_storage()
        pointer, size = storage.data_ptr(), storage.nbytes()
        storages[key] = (pointer, size)
        count = refs.get(pointer, 0) + 1
        refs[pointer] = count
        if count == 1:
            total += size
    if total <= limit_bytes:
        return
    for key in list(embeddings):
        if key in protected:
            continue
        embeddings.pop(key, None)
        pointer, size = storages[key]
        count = refs[pointer] - 1
        if count:
            refs[pointer] = count
        else:
            del refs[pointer]
            total -= size
        if total <= limit_bytes:
            break


def scatter_embeddings(
    torch,
    hidden,
    rows: np.ndarray,
    tokens: np.ndarray,
    starts: np.ndarray,
    unique_starts: np.ndarray,
    inverse: np.ndarray,
    items: dict,
    embeddings,
    *,
    cache_limit_bytes: int | None = None,
    staging=None,
) -> None:
    """Scatter encoded media embeddings into hidden rows and manage cache retention."""
    firsts = unique_starts.tolist()
    lengths = np.fromiter(
        (items[first].tokens for first in firsts),
        dtype=np.int64,
        count=len(firsts),
    )
    if len(firsts) == 1:
        stacked = embeddings[firsts[0]]
        slots = tokens - starts
    else:
        stacked = torch.cat([embeddings[first] for first in firsts])
        offsets = np.empty_like(lengths)
        offsets[0] = 0
        np.cumsum(lengths[:-1], out=offsets[1:])
        slots = (tokens - starts) + offsets[inverse]
    device = hidden.device
    hidden[_upload(torch, rows, device, staging=staging, name="media_rows")] = stacked[
        _upload(torch, slots, device, staging=staging, name="media_slots")]
    done = tokens == (starts + lengths[inverse] - 1)
    finished = (
        np.bincount(inverse[done], minlength=len(firsts)).tolist()
        if done.any() else [0] * len(firsts)
    )
    if cache_limit_bytes is None:
        for position, count in enumerate(finished):
            if count:
                embeddings.pop(firsts[position], None)
        return
    partial: set[int] = set()
    is_cache = isinstance(embeddings, EmbeddingCache)
    for position, first in enumerate(firsts):
        if is_cache:
            embeddings.touch(first)
        else:
            embeddings[first] = embeddings.pop(first)
        if not finished[position]:
            partial.add(first)
    trim_embedding_cache(embeddings, cache_limit_bytes, protected=partial)


def _upload(torch, values: np.ndarray, device, *, staging=None, name: str = "media"):
    """A host array on the device, copied from pinned memory without waiting."""
    contiguous = np.ascontiguousarray(values, dtype=np.int64)
    if device.type != "cuda":
        return torch.from_numpy(contiguous)
    if staging is not None:
        return staging.copy(name, contiguous, torch.int64)
    return torch.from_numpy(contiguous).pin_memory().to(device, non_blocking=True)


def host_array(values, device_values) -> np.ndarray:
    """A chunk's host copy of a tensor, or the tensor copied to the host."""
    if values is not None:
        return np.asarray(values, dtype=np.int64)
    return device_values.cpu().numpy().astype(np.int64)


def tokens_of(document) -> np.ndarray:
    """A document's token ids as one array."""
    parts = getattr(document, "token_parts", (document,))
    arrays = [part.numpy() if hasattr(part, "numpy") else np.asarray(part)
              for part in parts]
    return np.concatenate(arrays) if arrays else np.zeros(0, dtype=np.int64)


def _image_firsts(tokens: np.ndarray) -> list[int]:
    """The first token id of each image in a document's tokens, in order."""
    marked = (tokens >= IMAGE_TOKEN_BASE) & (tokens < AUDIO_TOKEN_BASE)
    begins = marked & ~np.concatenate([[False], marked[:-1]])
    return tokens[begins].astype(np.int64).tolist()


def _is_pdf_pages(kind: pa.DataType) -> bool:
    """Whether a column holds AI.PDF_PAGES structs (page number and image)."""
    if not (pa.types.is_list(kind) or pa.types.is_large_list(kind)):
        return False
    part = kind.value_type
    return (pa.types.is_struct(part) and part.get_field_index("image") >= 0
            and (pa.types.is_binary(part.field("image").type)
                 or pa.types.is_large_binary(part.field("image").type)))


def _max_pixels(spec, column_type: pa.DataType, token_pixels: int) -> int:
    """The pixel ceiling for one image column, matching Rust's image_token_lists."""
    cap = getattr(spec, "image_cap_pixels", 0)
    if cap > 0:
        return min(cap, spec.image_max_pixels)
    if _is_pdf_pages(column_type):
        return spec.image_max_pixels
    default_plain = DEFAULT_IMAGE_MAX_TOKENS * token_pixels * token_pixels
    return min(default_plain, spec.image_max_pixels)


def _binary_column(table: pa.Table):
    """A scan's document column: binary PNGs, or a list of binary parts."""
    if "__quail_images" in table.column_names:
        return table.column("__quail_images")

    if "__quail_audio" in table.column_names or "__quail_media" in table.column_names:
        return None

    def binary(kind):
        return pa.types.is_binary(kind) or pa.types.is_large_binary(kind)

    def pages(kind):
        return (pa.types.is_struct(kind) and kind.get_field_index("image") >= 0
                and binary(kind.field("image").type))

    for index, field in enumerate(table.schema):
        kind = field.type
        if binary(kind) or ((pa.types.is_list(kind) or pa.types.is_large_list(kind))
                            and (binary(kind.value_type) or pages(kind.value_type))):
            return table.column(index)
    return None


def module_device(module):
    """The device of a module's first parameter."""
    return next(module.parameters()).device


def module_dtype(module):
    """The dtype of a module's first parameter."""
    return next(module.parameters()).dtype
