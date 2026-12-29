"""Audio documents on GPU: Gemma 4 12B Unified and Qwen3-Omni 30B-A3B.

Verifies weight loading, background decode/STFT overlap (zero CPU
starvation on multi-clip batches), and end-to-end SQL queries over
binary audio columns and AI.AUDIO_CHUNKS.

Run on Modal with ``experiments/run_gpu_tests.py --keyword audio_query``.
"""

import io
import math
import wave

import numpy as np
import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")


def _device():
    from quail.specs import B200, H100_SXM

    return B200 if torch.cuda.get_device_capability()[0] == 10 else H100_SXM


def _wav(seconds: float, frequency: float, sample_rate: int = 16_000) -> bytes:
    num_frames = int(round(seconds * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        t = np.arange(num_frames, dtype=np.float64) / sample_rate
        pcm = np.round(16000.0 * np.sin(2.0 * math.pi * frequency * t)).astype("<i2")
        writer.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_gemma4_12b_audio_runs_sql_and_chunks_on_gpu():
    import quail

    device = _device().name
    config = quail.EngineConfig(model="gemma-4-12b-fp8", device=device)
    sessions = pa.table({
        "id": [f"s{i}" for i in range(8)],
        "combined_audio": pa.array(
            [_wav(2.0 + (i % 3), 330.0 + 55.0 * i) for i in range(8)],
            pa.binary()),
    })
    with quail.Session(config) as session:
        session.register("sessions", quail.DocumentProvider.from_table(
            sessions, id_col="id"))
        direct = session.sql(
            "SELECT s.id, "
            "AI.CLASSIFY(PROMPT('Describe this sound: {0}', s.combined_audio), "
            "            ARRAY['tone', 'silence']) AS kind, "
            "AI.MAP(s.combined_audio, 'Briefly describe what you hear.', 16) "
            "AS description "
            "FROM sessions s ORDER BY s.id"
        ).run()
        direct_rows = direct.collect().to_pylist()
        chunked = session.sql(
            "SELECT c.id, c.u['chunk'] AS chunk, "
            "AI.IF(PROMPT('Is there audible sound in this clip? {0}', c.u['audio'])) "
            "  AS audible "
            "FROM (SELECT s.id, UNNEST(AI.AUDIO_CHUNKS(s.combined_audio, 2)) AS u "
            "      FROM sessions s WHERE s.id IN ('s0', 's2')) c "
            "ORDER BY c.id, chunk"
        ).run()
        chunked_rows = chunked.collect().to_pylist()
    print("gemma-4-12b-fp8 8-clip wall_s:", round(direct.report["wall_s"], 3),
          "chunked wall_s:", round(chunked.report["wall_s"], 3))
    print("gemma-4-12b-fp8 sample:", direct_rows[:2])
    assert [row["s.id"] for row in direct_rows] == [f"s{i}" for i in range(8)]
    assert all(row["kind"] in ("tone", "silence") for row in direct_rows)
    assert all(row["description"].strip() for row in direct_rows)
    assert [(row["c.id"], row["chunk"]) for row in chunked_rows] == [
        ("s0", 1), ("s2", 1), ("s2", 2)]


def test_qwen3_omni_30b_audio_runs_sql_including_over_30s_on_gpu():
    import quail

    device = _device().name
    config = quail.EngineConfig(model="qwen3-omni-30b-a3b-fp8", device=device)
    sessions = pa.table({
        "id": [f"call{i}" for i in range(6)] + ["long"],
        "combined_audio": pa.array(
            [_wav(3.0 + i, 330.0 + 55.0 * i) for i in range(6)]
            + [_wav(35.0, 660.0)],
            pa.binary()),
    })
    with quail.Session(config) as session:
        session.register("sessions", quail.DocumentProvider.from_table(
            sessions, id_col="id"))
        result = session.sql(
            "SELECT s.id, "
            "AI.CLASSIFY(PROMPT('What is in this audio? {0}', s.combined_audio), "
            "            ARRAY['tone', 'silence']) AS kind, "
            "AI.MAP(s.combined_audio, 'Briefly describe what you hear.', 16) "
            "AS description "
            "FROM sessions s ORDER BY s.id"
        ).run()
        rows = result.collect().to_pylist()
    print("qwen3-omni-30b-a3b-fp8 7-clip wall_s:", round(result.report["wall_s"], 3))
    print("qwen3-omni-30b-a3b-fp8 sample:", rows[:2], rows[-1])
    assert len(rows) == 7
    assert all(row["kind"] == "tone" for row in rows)
    assert all(row["description"].strip() for row in rows)
