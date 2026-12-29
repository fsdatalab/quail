"""Audio documents: AI functions over binary audio columns and AI.AUDIO_CHUNKS."""

import pyarrow as pa
import pytest
from helpers.audio import wav
from helpers.oracle import Oracle, oracle_executor
from helpers.sessions import CONFIG, TOKENIZER
from helpers.transcript import Transcripts, assert_transcript

import quail
from quail.api.config import EngineConfig
from quail.api.context import SessionContext

GEMMA_AUDIO = EngineConfig(model="gemma-4-12b-fp8", device="h100-sxm")
QWEN_AUDIO = EngineConfig(model="qwen3-omni-30b-a3b-fp8", device="h100-sxm")

SESSIONS = pa.table({
    "id": ["s1", "s2", "s3"],
    "combined_audio": pa.array(
        [wav(1.5, 440.0), wav(2.0, 880.0), wav(1.5, 440.0)],
        pa.binary(),
    ),
})


def _answer(kind, prompt, rows):
    if kind == "filter":
        return rows[0] != "s2"
    return "interruption" if rows[0] == "s2" else "ok"


def _transcript(*queries, tables=None, config=GEMMA_AUDIO) -> str:
    with Transcripts(tables or {"sessions": SESSIONS}, _answer, config=config) as runs:
        return "\n".join(runs.query(sql) for sql in queries)


def _context(config, table):
    session = quail.Session(config, tokenizer=TOKENIZER)
    oracle = Oracle()
    oracle.catalog = session.catalog
    context = SessionContext(session, physical_executor=oracle_executor(oracle))
    context.register("sessions", quail.DocumentProvider.from_table(table, id_col="id"))
    return session, context


def test_a_filter_asks_about_each_distinct_audio_clip_once_on_gemma4():
    assert_transcript(_transcript(
        "SELECT s.id FROM sessions s "
        "WHERE AI.IF(PROMPT('Did the model talk over the caller? {0}', "
        "s.combined_audio))",
        config=GEMMA_AUDIO), """\
--- SELECT s.id FROM sessions s WHERE AI.IF(PROMPT('Did the model talk over the caller?
    {0}', s.combined_audio)) ---
plan
  __quail_answer_1 = ai_filter('Did the model talk over the caller? {0}',
      s.combined_audio), inline_predicate: __quail_answer_1, returns: []
asked 2 of 3
  'Did the model talk over the caller? {0}': s1/s3 TRUE, s2 FALSE
rows 2
  s1
  s3
""")


def test_a_classification_runs_over_audio_columns_on_qwen3_omni():
    assert_transcript(_transcript(
        "SELECT s.id, AI.CLASSIFY(s.combined_audio, ['ok', 'interruption']) AS issue "
        "FROM sessions s ORDER BY s.id",
        config=QWEN_AUDIO), """\
--- SELECT s.id, AI.CLASSIFY(s.combined_audio, ['ok', 'interruption']) AS issue FROM
    sessions s ORDER BY s.id ---
plan
  issue = ai_classify(s.combined_audio, make_array('ok', 'interruption'))
asked 2 of 3
  '?': s1/s3 'ok', s2 'interruption'
rows 3
  s1, 'ok'
  s2, 'interruption'
  s3, 'ok'
""")


def test_ai_audio_chunks_splits_long_audio_for_unnest_and_whole_session_queries():
    long_sessions = pa.table({
        "id": ["call1"],
        "combined_audio": pa.array([wav(5.0, 440.0)], pa.binary()),
    })
    with Transcripts({"sessions": long_sessions}, _answer, config=GEMMA_AUDIO) as runs:
        rows = runs._optimized.sql(
            "SELECT c.id, c.u['chunk'] AS chunk, c.u['start_seconds'] AS start_s "
            "FROM (SELECT s.id, UNNEST(AI.AUDIO_CHUNKS(s.combined_audio, 2, 0.5)) AS u "
            "      FROM sessions s) c "
            "WHERE AI.IF(PROMPT('Is there speech? {0}', c.u['audio'])) "
            "ORDER BY chunk"
        ).to_pylist()
    assert [(row["c.id"], row["chunk"], row["start_s"]) for row in rows] == [
        ("call1", 1, 0.0), ("call1", 2, 1.5), ("call1", 3, 3.0)
    ]

    with Transcripts({"sessions": long_sessions}, _answer, config=QWEN_AUDIO) as runs:
        whole = runs._optimized.sql(
            "SELECT s.id, AI.CLASSIFY(AI.AUDIO_CHUNKS(s.combined_audio, 2), "
            "['ok', 'interruption']) AS label FROM sessions s"
        ).to_pylist()
    assert len(whole) == 1 and whole[0]["s.id"] == "call1"


def test_a_model_without_an_audio_tower_refuses_audio():
    session, context = _context(CONFIG, SESSIONS)
    with session, pytest.raises(RuntimeError, match="reads no audio"):
        context.sql(
            "SELECT s.id FROM sessions s "
            "WHERE AI.IF(PROMPT('Is there speech? {0}', s.combined_audio))")


def test_gemma4_refuses_an_audio_clip_longer_than_30_seconds():
    too_long = pa.table({
        "id": ["s1"],
        "combined_audio": pa.array([wav(31.0, 440.0)], pa.binary()),
    })
    session, context = _context(GEMMA_AUDIO, too_long)
    with session, pytest.raises(RuntimeError, match="AI.AUDIO_CHUNKS"):
        context.sql(
            "SELECT s.id FROM sessions s "
            "WHERE AI.IF(PROMPT('Is there speech? {0}', s.combined_audio))")


def test_qwen3_omni_accepts_audio_longer_than_30_seconds():
    long_call = pa.table({
        "id": ["s1"],
        "combined_audio": pa.array([wav(45.0, 440.0)], pa.binary()),
    })
    with Transcripts({"sessions": long_call}, _answer, config=QWEN_AUDIO) as runs:
        rows = runs._optimized.sql(
            "SELECT s.id FROM sessions s "
            "WHERE AI.IF(PROMPT('Is there speech? {0}', s.combined_audio))"
        ).to_pylist()
    assert rows == [{"s.id": "s1"}]


def test_an_extraction_from_audio_is_refused():
    session, context = _context(QWEN_AUDIO, SESSIONS)
    with session, pytest.raises(RuntimeError, match="audio has none"):
        context.sql(
            "SELECT s.id, AI.EXTRACT(s.combined_audio, {'issue': 'What happened?'}) "
            "AS e FROM sessions s")


def test_a_list_with_leading_text_and_audio_routes_to_audio_column():
    from quail.backends.quail.executor.audio import RegionAudio
    from quail.specs import MODELS

    mixed = pa.table({
        "id": ["q1"],
        "parts": pa.array(
            [[b"Listen to this call:", wav(1.5, 440.0)]],
            pa.list_(pa.binary()),
        ),
    })
    with Transcripts({"questions": mixed}, _answer, config=GEMMA_AUDIO) as runs:
        captured = []
        delegate = oracle_executor(next(iter(runs._oracles.values())))
        context = SessionContext(
            runs._optimized.session,
            physical_executor=lambda req: (captured.append(req), delegate(req))[1],
        )
        rows = context.sql(
            "SELECT q.id FROM questions q "
            "WHERE AI.IF(PROMPT('Check {0}', q.parts))"
        ).to_pylist()
    assert rows == [{"q.id": "q1"}]
    request = captured[0]
    tables = request.column_tables()
    assert "__quail_audio" in tables["q"].column_names
    docs = {alias: item.documents for alias, item in request.inputs.items()}
    region_audio = RegionAudio(docs, tables, MODELS["gemma-4-12b-fp8"])
    try:
        assert len(region_audio.clips) == 1
    finally:
        region_audio.close()


def test_utf16_bom_is_rejected_and_48khz_resampling_suppresses_aliasing():
    import numpy as np
    from _quail_native import is_audio_bytes

    from quail.backends.quail.executor.audio import AudioClip, decode_audio

    assert not is_audio_bytes(b"\xff\xfeH\x00e\x00l\x00l\x00o\x00")
    assert not is_audio_bytes(b"\xff\xff\xff\xff")
    assert not is_audio_bytes(b"ID3 tag overview for call")
    assert not is_audio_bytes(b"OggS plain text")
    assert is_audio_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x10")
    assert is_audio_bytes(b"\xff\xfb\x90\x00")
    high_tone = wav(1.0, 12_000.0, sample_rate=48_000)
    resampled = decode_audio(AudioClip(0, 1, high_tone), 16_000)
    assert resampled.size == 16_000
    assert float(np.sqrt(np.mean(resampled ** 2))) < 0.01


def test_malformed_and_undecodable_wavs_fail_at_plan_time_without_panicking():
    import json
    import struct
    from dataclasses import asdict

    from _quail_native import audio_tokens, decode_audio

    from quail.specs import MODELS

    spec_json = json.dumps(asdict(MODELS["gemma-4-12b-fp8"]))
    zero_rate = (
        b"RIFF" + struct.pack("<I", 68) + b"WAVE"
        + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 0, 0, 2, 16)
        + b"data" + struct.pack("<I", 32) + b"\x00" * 32
    )
    with pytest.raises(ValueError):
        audio_tokens(zero_rate, spec_json)
    with pytest.raises(ValueError):
        decode_audio(zero_rate, 16_000)

    for format_tag, block_align, bits in ((1, 2, 0), (1, 2, 12), (0x0011, 256, 4)):
        bad = (
            b"RIFF" + struct.pack("<I", 36 + block_align * 4) + b"WAVE"
            + b"fmt " + struct.pack(
                "<IHHIIHH", 16, format_tag, 1, 16_000, 16_000, block_align, bits)
            + b"data" + struct.pack("<I", block_align * 4) + b"\x00" * (block_align * 4)
        )
        with pytest.raises(ValueError):
            audio_tokens(bad, spec_json)


def test_short_10ms_clips_and_trailing_audio_chunks_do_not_crash_qwen3_stft():
    import json
    from dataclasses import asdict

    import numpy as np
    from _quail_native import audio_tokens

    from quail.backends.quail.executor.audio import _WhisperMel
    from quail.specs import MODELS

    spec_json = json.dumps(asdict(MODELS["qwen3-omni-30b-a3b-fp8"]))
    mel = _WhisperMel(16_000)
    for num_samples in (80, 160, 200, 201):
        clip = wav(num_samples / 16_000, 440.0)
        assert int(audio_tokens(clip, spec_json)) == 1
        out = mel(np.zeros(num_samples, dtype=np.float32))
        assert out.shape == (128, 1)
        assert np.isfinite(out).all()

    sliver = pa.table({
        "id": ["call1"],
        "combined_audio": pa.array([wav(4.005, 440.0)], pa.binary()),
    })
    with Transcripts({"sessions": sliver}, _answer, config=QWEN_AUDIO) as runs:
        rows = runs._optimized.sql(
            "SELECT c.id, c.u['chunk'] AS chunk "
            "FROM (SELECT s.id, UNNEST(AI.AUDIO_CHUNKS(s.combined_audio, 2)) AS u "
            "      FROM sessions s) c "
            "WHERE AI.IF(PROMPT('Check {0}', c.u['audio'])) "
            "ORDER BY chunk"
        ).to_pylist()
    assert [row["chunk"] for row in rows] == [1, 2, 3]


def test_in_flight_chunked_audio_embedding_survives_intervening_chunk_eviction():
    import numpy as np
    import torch
    from _quail_native import AUDIO_TOKEN_BASE

    from quail.backends.quail.executor.audio import AudioClip
    from quail.backends.quail.executor.images import (
        retained_storage_bytes,
        scatter_embeddings,
    )

    first_a = AUDIO_TOKEN_BASE
    first_b = AUDIO_TOKEN_BASE + 10
    first_c = AUDIO_TOKEN_BASE + 20
    items = {
        first_a: AudioClip(first_a, 10, b""),
        first_b: AudioClip(first_b, 4, b""),
        first_c: AudioClip(first_c, 10, b""),
    }
    embeddings = {
        first_a: torch.ones((10, 8), dtype=torch.bfloat16),
    }
    part_a = np.arange(first_a, first_a + 5, dtype=np.int64)
    hidden_a = torch.zeros((5, 8), dtype=torch.bfloat16)
    scatter_embeddings(
        torch, hidden_a, np.arange(5, dtype=np.int64), part_a,
        np.full(5, first_a, dtype=np.int64), np.array([first_a], dtype=np.int64),
        np.zeros(5, dtype=np.int64), items, embeddings,
        cache_limit_bytes=256,
    )
    assert first_a in embeddings

    # Prefix-sharing borrower finishes clip A's tail without evicting A for Doc 1.
    tail_a = np.arange(first_a + 5, first_a + 10, dtype=np.int64)
    scatter_embeddings(
        torch, hidden_a, np.arange(5, dtype=np.int64), tail_a,
        np.full(5, first_a, dtype=np.int64), np.array([first_a], dtype=np.int64),
        np.zeros(5, dtype=np.int64), items, embeddings,
        cache_limit_bytes=256,
    )
    assert first_a in embeddings

    # Intervening clip B fits beside A inside the 256-byte LRU cap.
    embeddings[first_b] = torch.full((4, 8), 2.0, dtype=torch.bfloat16)
    full_b = np.arange(first_b, first_b + 4, dtype=np.int64)
    hidden_b = torch.zeros((4, 8), dtype=torch.bfloat16)
    scatter_embeddings(
        torch, hidden_b, np.arange(4, dtype=np.int64), full_b,
        np.full(4, first_b, dtype=np.int64), np.array([first_b], dtype=np.int64),
        np.zeros(4, dtype=np.int64), items, embeddings,
        cache_limit_bytes=256,
    )
    assert first_a in embeddings and first_b in embeddings

    # Cancelled/stale clip A is evicted once newer clip C pushes storage over budget.
    embeddings[first_c] = torch.full((10, 8), 3.0, dtype=torch.bfloat16)
    full_c = np.arange(first_c, first_c + 10, dtype=np.int64)
    hidden_c = torch.zeros((10, 8), dtype=torch.bfloat16)
    scatter_embeddings(
        torch, hidden_c, np.arange(10, dtype=np.int64), full_c,
        np.full(10, first_c, dtype=np.int64), np.array([first_c], dtype=np.int64),
        np.zeros(10, dtype=np.int64), items, embeddings,
        cache_limit_bytes=256,
    )
    assert first_a not in embeddings
    assert retained_storage_bytes(embeddings) <= 256


def test_batched_audio_embeddings_own_compact_storage_without_pinning_full_batches():
    from types import SimpleNamespace

    import numpy as np
    import torch
    from _quail_native import AUDIO_TOKEN_BASE

    from quail.backends.quail.executor.audio import RegionAudio
    from quail.backends.quail.executor.images import retained_storage_bytes
    from quail.specs import MODELS

    spec = MODELS["gemma-4-12b-fp8"]
    clips_bytes = [wav(0.4 + 0.04 * i, 400.0 + 10.0 * i) for i in range(6)]
    docs = []
    next_id = AUDIO_TOKEN_BASE
    for index, _ in enumerate(clips_bytes):
        n_tokens = 10 + index
        docs.append(np.array(
            [10, *range(next_id, next_id + n_tokens), 11], dtype=np.int64))
        next_id += n_tokens
    columns = {"s": pa.table({"__quail_audio": pa.array(clips_bytes, pa.binary())})}
    region_audio = RegionAudio({"s": docs}, columns, spec)
    region_audio._cache_limit_bytes = 640

    class _TinyEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(640, 8, dtype=torch.bfloat16))

        def forward(self, inputs):
            return inputs @ self.weight

    encoder = _TinyEncoder()
    text_embed = torch.nn.Embedding(100, 8, dtype=torch.bfloat16)
    try:
        for pair in ((0, 1), (2, 3), (4, 5)):
            joined = np.concatenate([docs[pair[0]], docs[pair[1]]])
            chunk = SimpleNamespace(
                input_ids=torch.tensor(joined, dtype=torch.long),
                host_ids=joined,
            )
            region_audio.embed(torch, encoder, chunk, text_embed)
        for tensor in region_audio._embeddings.values():
            expected_bytes = tensor.numel() * tensor.element_size()
            assert tensor.untyped_storage().nbytes() == expected_bytes
        assert retained_storage_bytes(region_audio._embeddings) <= 640
    finally:
        region_audio.close()


def test_embedding_cache_handles_shared_storages_and_linear_trim():
    import torch

    from quail.backends.quail.executor.images import (
        EmbeddingCache,
        retained_storage_bytes,
        trim_embedding_cache,
    )

    shared = torch.zeros((4, 8), dtype=torch.bfloat16)
    cache = EmbeddingCache()
    cache[1] = shared[:2]
    cache[2] = shared[2:]
    cache[3] = torch.ones((2, 8), dtype=torch.bfloat16)
    assert cache.storage_bytes == 64 + 32
    assert retained_storage_bytes(cache) == 96

    cache.trim(32, protected={1})
    assert list(cache) == [1]
    assert cache.storage_bytes == 64

    plain = {
        1: shared[:2],
        2: shared[2:],
        3: torch.ones((2, 8), dtype=torch.bfloat16),
    }
    trim_embedding_cache(plain, 32, protected={3})
    assert list(plain) == [3]
    assert retained_storage_bytes(plain) == 32


def test_request_backends_reject_audio_models_and_null_audio_column_is_not_images():
    from quail.baselines.vllm import stock_vllm_backend
    from quail.specs import H100_SXM, MODELS

    for model_name in ("gemma-4-12b-fp8", "qwen3-omni-30b-a3b-fp8"):
        support = stock_vllm_backend().supports(MODELS[model_name], H100_SXM, 1)
        assert not support.supported

    empty_media = pa.table({
        "id": ["q1"],
        "parts": pa.array([[b"ID3 tag overview for call"]], pa.list_(pa.binary())),
    })
    with Transcripts({"questions": empty_media}, _answer, config=GEMMA_AUDIO) as runs:
        captured = []
        delegate = oracle_executor(next(iter(runs._oracles.values())))
        context = SessionContext(
            runs._optimized.session,
            physical_executor=lambda req: (captured.append(req), delegate(req))[1],
        )
        rows = context.sql(
            "SELECT q.id FROM questions q "
            "WHERE AI.IF(PROMPT('Check {0}', q.parts))"
        ).to_pylist()
    assert rows == [{"q.id": "q1"}]
    assert "__quail_images" not in captured[0].column_tables()["q"].column_names


def test_duplicate_audio_clip_across_chunks_encodes_once():
    from types import SimpleNamespace

    import numpy as np
    import torch
    from _quail_native import AUDIO_TOKEN_BASE

    from quail.backends.quail.executor.audio import RegionAudio
    from quail.specs import MODELS

    spec = MODELS["gemma-4-12b-fp8"]
    clip_bytes = wav(1.0, 440.0)
    first = AUDIO_TOKEN_BASE
    num_tokens = 25
    document_tokens = np.array(
        [10, *range(first, first + num_tokens), 11], dtype=np.int64)
    columns = {"s": pa.table({
        "__quail_audio": pa.array([clip_bytes, clip_bytes], pa.binary()),
    })}
    region_audio = RegionAudio(
        {"s": [document_tokens, document_tokens]}, columns, spec)

    class _CountingEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(640, 16, dtype=torch.bfloat16))
            self.calls = 0

        def forward(self, inputs):
            self.calls += 1
            return inputs @ self.weight

    encoder = _CountingEncoder()
    text_embed = torch.nn.Embedding(100, 16, dtype=torch.bfloat16)
    chunk = SimpleNamespace(
        input_ids=torch.tensor(document_tokens, dtype=torch.long),
        host_ids=document_tokens,
    )
    try:
        region_audio.embed(torch, encoder, chunk, text_embed)
        region_audio.embed(torch, encoder, chunk, text_embed)
        assert encoder.calls == 1
    finally:
        region_audio.close()

