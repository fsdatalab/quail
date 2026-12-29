"""Audio documents on the GPU: waveforms, features, encoders, and embeddings.

A token store holds an audio document as the model's audio start token,
one placeholder token per audio frame, and the audio end token. Each
audio token's id is ``AUDIO_TOKEN_BASE`` or more: the clip's first id
plus the token's index. ``RegionAudio`` decodes each clip via Rust
Symphonia and extracts encoder features in a bounded lookahead window,
runs the model's audio encoder or projector in bounded HBM batches, and
scatters embeddings into hidden states before layer 0 via pinned staging.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
from _quail_native import (
    AUDIO_TOKEN_BASE,
    is_audio_bytes,
)
from _quail_native import decode_audio as _native_decode_audio

from quail.backends.quail.executor.chunk import InputStaging
from quail.backends.quail.executor.images import (
    EmbeddingCache,
    host_array,
    module_device,
    module_dtype,
    scatter_embeddings,
    tokens_of,
    trim_embedding_cache,
)

DECODE_THREADS = 4
PREFETCH_CLIPS = 16
GEMMA4_CACHE_BYTES = 64 << 20
QWEN3_CACHE_BYTES = 192 << 20
QWEN3_WINDOW_MEL_FRAMES = 800
ENCODER_MEL_FRAMES = 30 * QWEN3_WINDOW_MEL_FRAMES
ENCODER_UNIFIED_TOKENS = 4_096
WHISPER_HOP_LENGTH = 160
WHISPER_N_FFT = 400
WHISPER_MEL_BINS = 128


@dataclass(frozen=True)
class AudioClip:
    """One audio clip of a region: its first token id, length, and bytes."""

    first: int
    tokens: int
    encoded: bytes


def decode_audio(clip: AudioClip, sample_rate: int) -> np.ndarray:
    """Decode an audio clip to a 1-D mono float32 waveform at sample_rate."""
    raw = _native_decode_audio(clip.encoded, sample_rate)
    return np.frombuffer(raw, dtype=np.float32)


def _qwen3_mel_bounds(num_tokens: int) -> tuple[int, int]:
    """Inclusive mel-frame range [low, high] whose AuT CNN output equals num_tokens."""
    full, rem = divmod(num_tokens, 13)
    if rem == 0:
        return (full - 1) * 100 + 97 if full > 0 else 0, full * 100
    low = full * 100 + (rem - 1) * 8 + 1
    high = full * 100 + min(rem * 8, 99)
    return low, high


def _qwen3_output_tokens(mel_frames: int) -> int:
    """Output token count of Qwen3-Omni's AuT CNN for mel_frames."""
    return (mel_frames % 100 + 7) // 8 + (mel_frames // 100) * 13


class _WhisperMel:
    """Thread-safe log-mel extractor matching HuggingFace WhisperFeatureExtractor."""

    def __init__(self, sample_rate: int):
        import torch
        from transformers import WhisperFeatureExtractor

        extractor = WhisperFeatureExtractor(
            feature_size=WHISPER_MEL_BINS,
            sampling_rate=sample_rate,
            hop_length=WHISPER_HOP_LENGTH,
            n_fft=WHISPER_N_FFT,
            dither=0.0,
            chunk_length=300,
        )
        self._torch = torch
        self._window = torch.hann_window(WHISPER_N_FFT)
        self._filters_t = torch.from_numpy(
            np.ascontiguousarray(extractor.mel_filters.T, dtype=np.float32)
        )

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        torch = self._torch
        audio = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
        min_samples = WHISPER_N_FFT // 2 + 1
        if audio.numel() < min_samples:
            audio = torch.nn.functional.pad(audio, (0, min_samples - audio.numel()))
        stft = torch.stft(
            audio, WHISPER_N_FFT, WHISPER_HOP_LENGTH,
            window=self._window, return_complex=True,
        )
        magnitudes = (stft[..., :-1].abs() ** 2).contiguous()
        mel_spec = self._filters_t @ magnitudes
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        return ((log_spec + 4.0) / 4.0).numpy()


def _prepare_clip(clip: AudioClip, sample_rate: int, encoder_kind: str,
                  samples_per_token: int, mel_extractor):
    """Decode one clip and compute its model-ready CPU features off the GPU thread."""
    waveform = decode_audio(clip, sample_rate)
    if encoder_kind == "gemma4_unified":
        target = clip.tokens * samples_per_token
        if waveform.size < target:
            waveform = np.pad(waveform, (0, target - waveform.size))
        elif waveform.size > target:
            waveform = waveform[:target]
        return np.ascontiguousarray(
            waveform.reshape(clip.tokens, samples_per_token), dtype=np.float32)
    if encoder_kind == "qwen3_omni":
        mel = mel_extractor(waveform)
        length = mel.shape[1]
        low, high = _qwen3_mel_bounds(clip.tokens)
        if length < low:
            floor = float(mel.min()) if mel.size else -1.5
            mel = np.pad(
                mel, ((0, 0), (0, low - length)),
                mode="constant", constant_values=floor,
            )
            length = low
        elif length > high:
            mel = mel[:, :high]
            length = high
        return np.ascontiguousarray(mel, dtype=np.float32), length
    raise ValueError(f"unsupported audio encoder {encoder_kind!r}")


def _row_encoded_parts(cell) -> list[bytes]:
    """Extract raw audio byte slices from one Arrow scalar cell."""
    if not cell.is_valid:
        return []
    kind = cell.type
    if pa.types.is_binary(kind) or pa.types.is_large_binary(kind):
        raw = bytes(cell.as_buffer())
        return [raw] if is_audio_bytes(raw) else []
    value = cell.as_py()
    if value is None:
        return []
    parts = value if isinstance(value, list) else [value]
    found = []
    for part in parts:
        raw = part.get("audio") if isinstance(part, dict) else part
        if isinstance(raw, (bytes, bytearray)):
            raw_bytes = bytes(raw)
            if is_audio_bytes(raw_bytes):
                found.append(raw_bytes)
    return found


class RegionAudio:
    """The audio clips a region's documents hold, and their embeddings."""

    def __init__(self, documents: dict, columns: dict, spec, *, staging=None):
        self.spec = spec
        self.sample_rate = spec.audio_sample_rate
        self.samples_per_token = spec.audio_samples_per_token
        self.encoder_kind = spec.audio_encoder
        self._cache_limit_bytes = (
            QWEN3_CACHE_BYTES if self.encoder_kind == "qwen3_omni"
            else GEMMA4_CACHE_BYTES
        )
        self._staging = staging
        self.clips: dict[int, AudioClip] = {}
        for alias, table in columns.items():
            column = _audio_column(table)
            if column is None or alias not in documents:
                continue
            store = documents[alias]
            row_index = 0
            for chunk in column.chunks:
                for local in range(len(chunk)):
                    spans = _audio_spans(tokens_of(store[row_index]))
                    row_index += 1
                    if not spans or all(first in self.clips for first, _ in spans):
                        continue
                    encoded = _row_encoded_parts(chunk[local])
                    for (first, num_tokens), raw_bytes in zip(
                        spans, encoded, strict=True
                    ):
                        if first not in self.clips:
                            self.clips[first] = AudioClip(
                                first, num_tokens, raw_bytes)
        self._order = sorted(self.clips)
        self._sorted = np.asarray(self._order, dtype=np.int64)
        self._prefetch_cursor = 0
        self._pool = None
        self._prepared: dict = {}
        self._embeddings = EmbeddingCache()
        self._whisper = None
        if self.clips:
            self._pool = ThreadPoolExecutor(max_workers=DECODE_THREADS)
            self._refill_prefetch()
        self.encoded = 0
        self._encoder_events: list = []
        self.decode_wait_s = 0.0

    def __bool__(self) -> bool:
        return bool(self.clips)

    def encoder_s(self) -> float:
        """The GPU seconds the audio encoder took so far."""
        total_ms = sum(
            start.elapsed_time(end) for start, end in self._encoder_events
        )
        return total_ms / 1000.0

    def close(self) -> None:
        """Stop decoding and drop every clip's features and embeddings."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self._prepared.clear()
        self._embeddings.clear()

    def clip_of(self, token: int) -> AudioClip:
        """The audio clip a token id belongs to."""
        at = int(np.searchsorted(self._sorted, token, side="right")) - 1
        return self.clips[int(self._sorted[at])]

    def _mel_extractor(self):
        if self._whisper is None:
            self._whisper = _WhisperMel(self.sample_rate)
        return self._whisper

    def _submit_clip(self, first: int) -> None:
        if self._pool is None or first in self._prepared or first in self._embeddings:
            return
        extractor = (self._mel_extractor()
                     if self.encoder_kind == "qwen3_omni" else None)
        self._prepared[first] = self._pool.submit(
            _prepare_clip, self.clips[first], self.sample_rate,
            self.encoder_kind, self.samples_per_token, extractor,
        )

    def _refill_prefetch(self) -> None:
        while (len(self._prepared) < PREFETCH_CLIPS
               and self._prefetch_cursor < len(self._order)):
            first = self._order[self._prefetch_cursor]
            self._prefetch_cursor += 1
            self._submit_clip(first)

    def _ensure_staging(self, torch, device):
        if device.type != "cuda":
            return None
        if self._staging is None:
            self._staging = InputStaging(torch, device=device)
        return self._staging

    def _upload_features(self, torch, array: np.ndarray, device, dtype):
        """Copy host float32 features to device in target dtype via pinned staging."""
        contiguous = np.ascontiguousarray(array, dtype=np.float32)
        if device.type != "cuda":
            return torch.from_numpy(contiguous).to(dtype=dtype)
        staging = self._ensure_staging(torch, device)
        host = staging.host("audio_features", contiguous.size, dtype)
        host.copy_(torch.from_numpy(contiguous.reshape(-1)))
        return staging.upload("audio_features", contiguous.size).view(
            *contiguous.shape)

    def embed(self, torch, encoder, chunk, text_embed, normalizer=None):
        """Token embeddings for a chunk, with audio embeddings at audio rows."""
        ids = chunk.input_ids
        hidden = text_embed(ids.masked_fill(ids >= AUDIO_TOKEN_BASE, 0))
        if normalizer is not None:
            hidden.mul_(normalizer)
        self.overlay(torch, encoder, chunk, hidden)
        return hidden

    def overlay(self, torch, encoder, chunk, hidden):
        """Replace only audio rows in a chunk's embeddings."""
        host = host_array(chunk.host_ids, chunk.input_ids)
        audio_rows = np.flatnonzero(host >= AUDIO_TOKEN_BASE)
        if not len(audio_rows):
            return
        tokens = host[audio_rows]
        starts = self._sorted[
            np.searchsorted(self._sorted, tokens, side="right") - 1]
        unique_starts, inverse = np.unique(starts, return_inverse=True)
        firsts = unique_starts.tolist()
        missing = [first for first in firsts if first not in self._embeddings]
        if missing:
            if encoder is None:
                raise ValueError("audio tokens require a loaded audio encoder")
            row_bytes = hidden.shape[1] * hidden.element_size()
            needed = sum(self.clips[first].tokens for first in missing) * row_bytes
            trim_embedding_cache(
                self._embeddings,
                max(0, self._cache_limit_bytes - needed),
                protected=set(firsts),
            )
            for first in missing:
                self._submit_clip(first)
            self._encode(torch, encoder, missing, hidden.dtype)
        scatter_embeddings(
            torch, hidden, audio_rows, tokens, starts, unique_starts, inverse,
            self.clips, self._embeddings,
            cache_limit_bytes=self._cache_limit_bytes,
            staging=self._ensure_staging(torch, hidden.device),
        )

    def _take_prepared(self, first: int):
        import time

        future = self._prepared.pop(first, None)
        self._refill_prefetch()
        if future is None:
            extractor = (self._mel_extractor()
                         if self.encoder_kind == "qwen3_omni" else None)
            return _prepare_clip(
                self.clips[first], self.sample_rate, self.encoder_kind,
                self.samples_per_token, extractor)
        t0 = time.perf_counter()
        ready = future.result()
        self.decode_wait_s += time.perf_counter() - t0
        return ready

    def _encode(self, torch, encoder, firsts: list[int], dtype) -> None:
        if self.encoder_kind == "gemma4_unified":
            batch, total = [], 0
            for first in firsts:
                frames = self._take_prepared(first)
                size = frames.shape[0]
                if size > ENCODER_UNIFIED_TOKENS:
                    if batch:
                        self._encode_gemma4_batch(torch, encoder, batch, dtype)
                        batch, total = [], 0
                    self._encode_gemma4_long(torch, encoder, first, frames, dtype)
                    continue
                if batch and total + size > ENCODER_UNIFIED_TOKENS:
                    self._encode_gemma4_batch(torch, encoder, batch, dtype)
                    batch, total = [], 0
                batch.append((first, frames))
                total += size
            if batch:
                self._encode_gemma4_batch(torch, encoder, batch, dtype)
        elif self.encoder_kind == "qwen3_omni":
            batch, total = [], 0
            for first in firsts:
                mel, length = self._take_prepared(first)
                if length > ENCODER_MEL_FRAMES:
                    if batch:
                        self._encode_qwen3_batch(torch, encoder, batch, dtype)
                        batch, total = [], 0
                    self._encode_qwen3_long(
                        torch, encoder, first, mel, length, dtype)
                    continue
                if batch and total + length > ENCODER_MEL_FRAMES:
                    self._encode_qwen3_batch(torch, encoder, batch, dtype)
                    batch, total = [], 0
                batch.append((first, mel, length))
                total += length
            if batch:
                self._encode_qwen3_batch(torch, encoder, batch, dtype)
        else:
            raise ValueError(f"unsupported audio encoder {self.encoder_kind!r}")

    def _run_gemma4(self, torch, encoder, frames: np.ndarray, dtype):
        device = module_device(encoder)
        encoder_dtype = module_dtype(encoder)
        inputs = self._upload_features(torch, frames, device, encoder_dtype)
        timed = inputs.is_cuda
        if timed:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        embeddings = encoder(inputs).to(dtype)
        if timed:
            end.record()
            self._encoder_events.append((start, end))
        return embeddings

    def _encode_gemma4_batch(self, torch, encoder, items: list, dtype) -> None:
        firsts = [item[0] for item in items]
        frames = [item[1] for item in items]
        sizes = [frame.shape[0] for frame in frames]
        joined = frames[0] if len(frames) == 1 else np.concatenate(frames, axis=0)
        embeddings = self._run_gemma4(torch, encoder, joined, dtype)
        self.encoded += len(firsts)
        if len(firsts) == 1:
            self._embeddings[firsts[0]] = embeddings
        else:
            for first, piece in zip(firsts, embeddings.split(sizes), strict=True):
                self._embeddings[first] = piece.clone()

    def _encode_gemma4_long(self, torch, encoder, first: int,
                            frames: np.ndarray, dtype) -> None:
        pieces = [
            self._run_gemma4(
                torch, encoder,
                frames[start:start + ENCODER_UNIFIED_TOKENS], dtype,
            )
            for start in range(0, frames.shape[0], ENCODER_UNIFIED_TOKENS)
        ]
        self.encoded += 1
        self._embeddings[first] = torch.cat(pieces, dim=0)

    def _run_qwen3(self, torch, encoder, mels: list[np.ndarray],
                   feature_lens: list[int], output_lens: list[int], dtype):
        device = module_device(encoder)
        encoder_dtype = module_dtype(encoder)
        joined = mels[0] if len(mels) == 1 else np.concatenate(mels, axis=1)
        packed = self._upload_features(torch, joined, device, encoder_dtype)
        lens_tensor = torch.tensor(feature_lens, dtype=torch.long)
        aftercnn_tensor = torch.tensor(output_lens, dtype=torch.long)
        timed = packed.is_cuda
        if timed:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        embeddings = encoder(
            packed,
            feature_lens=lens_tensor,
            aftercnn_lens=aftercnn_tensor,
        ).to(dtype)
        expected = sum(output_lens)
        if embeddings.shape[0] != expected:
            raise ValueError(
                f"audio encoder returned {embeddings.shape[0]} rows, "
                f"expected {expected}")
        if timed:
            end.record()
            self._encoder_events.append((start, end))
        return embeddings

    def _encode_qwen3_batch(self, torch, encoder, items: list, dtype) -> None:
        firsts = [item[0] for item in items]
        mels = [item[1] for item in items]
        feature_lens = [item[2] for item in items]
        output_lens = [self.clips[first].tokens for first in firsts]
        embeddings = self._run_qwen3(
            torch, encoder, mels, feature_lens, output_lens, dtype)
        self.encoded += len(firsts)
        if len(firsts) == 1:
            self._embeddings[firsts[0]] = embeddings
        else:
            for first, piece in zip(
                firsts, embeddings.split(output_lens), strict=True
            ):
                self._embeddings[first] = piece.clone()

    def _encode_qwen3_long(self, torch, encoder, first: int,
                           mel: np.ndarray, length: int, dtype) -> None:
        """Encode a clip longer than ENCODER_MEL_FRAMES on window boundaries."""
        window_mel = max(
            100,
            int(getattr(encoder, "n_window_infer", QWEN3_WINDOW_MEL_FRAMES)
                or QWEN3_WINDOW_MEL_FRAMES),
        )
        step = max(window_mel, (ENCODER_MEL_FRAMES // window_mel) * window_mel)
        total_tokens = self.clips[first].tokens
        out = None
        written = 0
        for start in range(0, length, step):
            end = min(start + step, length)
            slice_len = end - start
            slice_tokens = _qwen3_output_tokens(slice_len)
            piece = self._run_qwen3(
                torch, encoder, [mel[:, start:end]], [slice_len],
                [slice_tokens], dtype)
            if out is None:
                out = torch.empty(
                    (total_tokens, piece.shape[1]),
                    dtype=dtype, device=piece.device,
                )
            out[written:written + slice_tokens].copy_(piece)
            written += slice_tokens
        if written != total_tokens:
            raise ValueError(
                f"long audio clip encoded {written} rows, expected {total_tokens}")
        self.encoded += 1
        self._embeddings[first] = out


def _audio_spans(tokens: np.ndarray) -> list[tuple[int, int]]:
    """Return (first_token_id, num_tokens) for each audio clip in a document."""
    marked = tokens >= AUDIO_TOKEN_BASE
    if not marked.any():
        return []
    starts = marked & np.concatenate(([True], ~marked[:-1]))
    breaks = marked & np.concatenate(([False], tokens[1:] != tokens[:-1] + 1))
    begin_indices = np.flatnonzero(starts | breaks)
    ends = marked & np.concatenate((~marked[1:], [True]))
    end_breaks = marked & np.concatenate((tokens[1:] != tokens[:-1] + 1, [False]))
    end_indices = np.flatnonzero(ends | end_breaks) + 1
    return [
        (int(tokens[begin]), int(end - begin))
        for begin, end in zip(begin_indices.tolist(), end_indices.tolist(), strict=True)
    ]


def _audio_column(table: pa.Table):
    """The audio column of a scan's value table, or None."""
    if "__quail_audio" in table.column_names:
        return table.column("__quail_audio")
    return None
