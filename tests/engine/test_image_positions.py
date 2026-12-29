"""Rotary positions of rows that read image tokens (executor/images.py).

Qwen's vision models place image token (i, j) of an image that starts
at position s at (s, s + i, s + j), and the token after the image at
s + max(rows, columns).
"""

import io
import struct
import zlib
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import torch
from _quail_native import IMAGE_TOKEN_BASE
from helpers.images import jpeg, png

from quail.backends.quail.executor.images import RegionImages, decode_image
from quail.specs import MODELS

FIRST = IMAGE_TOKEN_BASE
START, END = 3060, 3061
# a 256 by 320 image: 8 columns by 10 rows of image tokens, 80 tokens,
# and positions advance 10, its rows
COLUMNS, ROWS = 8, 10
TOKENS = COLUMNS * ROWS
IMAGE = [START, *range(FIRST, FIRST + TOKENS), END]
KEY = ("pages", 0)
SPEC = MODELS["qwen3.5-4b-bf16"]


def _images():
    columns = {"pages": pa.table({"image": pa.array([png(256, 320)], pa.binary())})}
    return RegionImages({"pages": [IMAGE]}, columns, SPEC)


def _chunk(ids, positions, row_spans, decode=None):
    return SimpleNamespace(input_ids=torch.tensor(ids), row_spans=row_spans,
                           positions=torch.tensor(positions), decode_rows=decode,
                           host_ids=None, host_positions=None)


def test_an_image_token_takes_its_grid_position_and_later_rows_follow_the_grid():
    images = _images()
    ids = [7, 8, *IMAGE, 9, 10]
    chunk = _chunk(ids, list(range(len(ids))), [(KEY, 0, len(ids) - 2, len(ids))])
    rotary = images.rotary_positions(chunk, ()).numpy()
    image = [3 + offset for offset in range(TOKENS)]
    assert rotary[:, :3].tolist() == [[0, 1, 2]] * 3
    assert rotary[0, image].tolist() == [3] * TOKENS
    grid = [divmod(index, COLUMNS) for index in range(TOKENS)]
    assert rotary[1, image].tolist() == [3 + row for row, _ in grid]
    assert rotary[2, image].tolist() == [3 + column for _, column in grid]
    # the vision end token and the question after it start at 3 + ROWS
    assert rotary[:, 3 + TOKENS:].tolist() == [[13, 14, 15]] * 3


class _Decode:
    """Decode rows: each row's answer slot."""

    def __init__(self, slots):
        self.slots = np.asarray(slots)

    def __len__(self):
        return len(self.slots)


def test_a_question_and_an_answer_after_an_earlier_image_shift_by_its_grid():
    images = _images()
    ids = [7, 8, *IMAGE]
    images.rotary_positions(_chunk(ids, list(range(len(ids))),
                                   [(KEY, 0, len(ids), len(ids))]), ())
    # a question of two rows, then one answer row whose slot is the key's;
    # each moves back by the image's 80 tokens less its 10 rows
    first = len(ids)
    chunk = _chunk([9, 10, 11], [first, first + 1, first + 2], [(KEY, 0, 0, 2)],
                   _Decode([0]))
    assert images.rotary_positions(chunk, [KEY]).tolist() == [
        first - 70, first - 69, first - 68]


def test_a_chunk_with_no_image_document_keeps_its_positions():
    chunk = _chunk([7, 8], [0, 1], [(("notes", 0), 0, 0, 2)])
    assert _images().rotary_positions(chunk, ()) is None


class _Visual(torch.nn.Module):
    """A vision encoder whose token embeddings count its calls' tokens."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.calls = 0

    def forward(self, pixel_values, grid_thw):
        self.calls += 1
        tokens = int(grid_thw.prod(-1).sum()) // 4
        assert pixel_values.shape == (tokens * 4, 1536)
        return torch.arange(tokens, dtype=torch.float32)[:, None].expand(tokens, 4)


def test_each_image_token_takes_its_own_embedding_and_text_takes_the_vocabulary():
    images, visual = _images(), _Visual()
    text = torch.nn.Embedding(4096, 4)
    with torch.no_grad():
        text.weight.copy_(-torch.ones(4096, 4))
        # the image's last three tokens, then text, then its first three
        ids = torch.tensor([FIRST + 3, FIRST + 4, FIRST + 5, 7, FIRST, FIRST + 1,
                            FIRST + 2])
        hidden = images.embed(torch, visual, SimpleNamespace(
            input_ids=ids, host_ids=ids.numpy()), text)
    assert hidden[:, 0].tolist() == [3, 4, 5, -1, 0, 1, 2]
    assert visual.calls == 1


def test_a_document_of_two_images_shifts_each_row_by_the_images_before_it():
    # image a: 8 columns by 10 rows; image b: 8 by 8, after a word of text
    a, b = range(FIRST, FIRST + 80), range(FIRST + 80, FIRST + 144)
    parts = pa.array([[png(256, 320), b"between", png(256, 256)]],
                     pa.list_(pa.binary()))
    document = [START, *a, END, 9, START, *b, END, 10]
    images = RegionImages({"pages": [document]}, {"pages": pa.table({"parts": parts})},
                          SPEC)
    ids = [7, 8, *document]
    chunk = _chunk(ids, list(range(len(ids))), [(KEY, 0, len(ids), len(ids))])
    rotary = images.rotary_positions(chunk, ()).numpy()
    # after image a, positions advance by its 10 rows, not its 80 tokens;
    # after image b, by its 8 rows
    assert rotary[0].tolist() == [0, 1, 2, *[3] * 80, 13, 14, 15, *[16] * 64, 24, 25]
    b_tokens = slice(86, 150)
    assert rotary[1, b_tokens].tolist() == [16 + index // 8 for index in range(64)]
    assert rotary[2, b_tokens].tolist() == [16 + index % 8 for index in range(64)]


def test_an_image_decodes_at_the_size_the_planner_counts():
    # small images grow to 65,536 px; large plain images cap at 512 tokens
    for image, (rows, columns) in [(png(60, 96), (11, 7)), (jpeg(1000, 750), (19, 26))]:
        tokens = rows * columns
        document = [START, *range(FIRST, FIRST + tokens), END]
        found = RegionImages({"pages": [document]}, {"pages": pa.table(
            {"image": pa.array([image], pa.binary())})}, SPEC).images[FIRST]
        assert (found.rows, found.columns) == (rows, columns)
        assert decode_image(found, 32).shape == (32 * rows, 32 * columns, 3)


def test_gemma4_composites_transparency_before_resizing_and_merging_patches():
    import io
    from contextlib import closing

    from PIL import Image
    from transformers.models.gemma4_unified.image_processing_gemma4_unified import (
        Gemma4UnifiedImageProcessor,
    )

    from quail.backends.quail.executor.images import unified_patches

    source = Image.new("RGBA", (173, 129), (1, 2, 3, 0))
    source.paste((243, 11, 97, 128), (37, 0, 100, 113))
    with io.BytesIO() as buffer:
        source.save(buffer, format="PNG")
        columns = {"pages": pa.table({"__quail_images": [buffer.getvalue()]})}
    white = Image.new("RGBA", source.size, "white")
    expected = Gemma4UnifiedImageProcessor()(
        Image.alpha_composite(white, source).convert("RGB"), return_tensors="pt")
    spec = MODELS["gemma-4-12b-fp8"]
    count = int(expected["num_soft_tokens_per_image"][0])
    ids = [START, *range(FIRST, FIRST + count), END]
    with closing(RegionImages({"pages": [ids]}, columns, spec)) as images:
        assert images.rotary_positions(_chunk(ids, range(len(ids)), []), ()) is None
        patches, coordinates = unified_patches(
            images.image_of(FIRST), images.token_pixels)
    torch.testing.assert_close(torch.from_numpy(patches).float() / 255,
                               expected["pixel_values"][0, :count])
    np.testing.assert_array_equal(
        coordinates, expected["image_position_ids"][0, :count])


def test_gemma4_image_attention_stops_before_later_images_and_audio():
    from contextlib import closing

    from _quail_native import AUDIO_TOKEN_BASE

    spec = MODELS["gemma-4-12b-fp8"]
    columns = {"pages": pa.table({"__quail_images": [png(64, 64)]})}
    image = [START, *range(FIRST, FIRST + 256), END]
    ids = [*image, *image, AUDIO_TOKEN_BASE, *image]
    rows = np.flatnonzero((np.array(ids) >= FIRST) & (np.array(ids) < AUDIO_TOKEN_BASE))
    pool = {"used_host": [32 + 517, 258], "table": torch.tensor([[9], [4]])}
    unified = {"cu_q_host": [0, 517, len(ids)], "sliding": pool}
    with closing(RegionImages({"pages": [image]}, columns, spec)) as images:
        assert images.prefill_end([ids], 0, 300) == 259
        canvas = images._image_canvas(torch, unified, rows, np.full_like(rows, FIRST),
                                      torch.device("cpu"))
    assert canvas["cu_q"].tolist() == [0, 256, 512, 768]
    assert canvas["table"].tolist() == [[9], [9], [4]]
    assert canvas["used"].tolist() == [32 + 257, 32 + 515, 257]


def test_a_pdf_page_keeps_the_model_ceiling_and_image_cap_overrides_it():
    from dataclasses import replace

    page = pa.array([[{"page": 1, "image": jpeg(1000, 750)}]],
                    pa.list_(pa.struct([("page", pa.int32()), ("image", pa.binary())])))
    full_doc = [START, *range(FIRST, FIRST + 23 * 31), END]
    pages_table = pa.table({"pages": page})
    found_pdf = RegionImages({"pages": [full_doc]}, {"pages": pages_table},
                             SPEC).images[FIRST]
    assert (found_pdf.rows, found_pdf.columns) == (23, 31)
    raised = replace(SPEC, image_cap_pixels=1_048_576)
    found_raised = RegionImages(
        {"pages": [full_doc]},
        {"pages": pa.table({"image": pa.array([jpeg(1000, 750)], pa.binary())})},
        raised).images[FIRST]
    assert (found_raised.rows, found_raised.columns) == (23, 31)


def _png_cut_in_a_later_chunk() -> bytes:
    """A PNG whose data sits in two chunks, cut inside the second chunk's header."""
    whole = png(1000, 750)
    start = whole.index(b"IDAT") - 4
    (length,) = struct.unpack(">I", whole[start:start + 4])
    first = whole[start + 8:start + 8 + length // 2]
    return (whole[:start] + struct.pack(">I", len(first)) + b"IDAT" + first
            + struct.pack(">I", zlib.crc32(b"IDAT" + first))
            + struct.pack(">I", length - len(first)) + b"ID")


def test_an_image_that_does_not_decode_reads_as_gray_at_its_counted_size(caplog):
    whole = jpeg(1000, 750)
    for undecoded in (whole[: len(whole) // 2], _png_cut_in_a_later_chunk()):
        caplog.clear()
        document = [START, *range(FIRST, FIRST + 19 * 26), END]
        column = pa.table({"image": pa.array([undecoded], pa.binary())})
        found = RegionImages({"pages": [document]}, {"pages": column},
                             SPEC).images[FIRST]
        with caplog.at_level("WARNING", logger="quail"):
            pixels = decode_image(found, 32)
        assert pixels.shape == (32 * 19, 32 * 26, 3)
        assert (pixels == 128).all()
        assert "does not decode" in caplog.text


def test_a_transparent_png_composites_onto_white_instead_of_black():
    from PIL import Image as PILImage

    source = PILImage.new("RGBA", (256, 256), (0, 0, 0, 0))
    for y in range(64, 192):
        for x in range(64, 192):
            source.putpixel((x, y), (10, 20, 30, 255))
    buf = io.BytesIO()
    source.save(buf, format="PNG")
    document = [START, *range(FIRST, FIRST + 8 * 8), END]
    column = pa.table({"image": pa.array([buf.getvalue()], pa.binary())})
    found = RegionImages({"pages": [document]}, {"pages": column},
                         SPEC).images[FIRST]
    pixels = decode_image(found, 32)
    assert pixels[0, 0].tolist() == [255, 255, 255]
    assert pixels[128, 128].tolist() == [10, 20, 30]


def test_an_encoder_with_device_input_norm_receives_unnormalized_pixels():
    seen = []

    class _Visual(torch.nn.Module):
        def __init__(self, with_norm: bool):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            if with_norm:
                self.input_norm = SimpleNamespace(weight=torch.ones(3))

        def forward(self, pixel_values, grid_thw):
            seen.append(pixel_values.detach().clone())
            tokens = int((grid_thw[:, 1] * grid_thw[:, 2]).sum().item()) // 4
            return torch.zeros((tokens, 4), dtype=pixel_values.dtype)

    chunk = _chunk([START, *range(FIRST, FIRST + TOKENS), END],
                   range(TOKENS + 2), [(KEY, 0, TOKENS + 2, TOKENS + 2)])
    embed = torch.nn.Embedding(4096, 4)
    _images().embed(torch, _Visual(with_norm=True), chunk, embed)
    _images().embed(torch, _Visual(with_norm=False), chunk, embed)
    assert seen[0].min().item() == 255.0 and seen[0].max().item() == 255.0
    assert seen[1].min().item() == 1.0 and seen[1].max().item() == 1.0
