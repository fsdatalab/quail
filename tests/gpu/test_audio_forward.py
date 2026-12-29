"""Quail's audio forward passes against stock vLLM's, on a GPU.

Stock vLLM runs each audio model in a child process with native
``multi_modal_data={"audio": (waveform, 16000)}`` and records the last
layer's hidden state on the final prompt row. Quail loads the same
checkpoint under a NaN-poisoned CUDA allocator, runs ``RegionAudio``
with the model's pipeline, and checks quantitative hidden-state cosine
parity, TRUE-minus-FALSE logit agreement, zero NaNs, and zero GPU-CPU
syncs during text decode steps.

Run on Modal with ``experiments/run_gpu_tests.py --keyword audio_forward``.
"""

import json
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import asdict

import numpy as np
import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
from media_forward import (  # noqa: E402
    LAYER0_COSINE,
    ROW_COSINE,
    SAMPLE_RATE,
    compare_rows,
    media_chunk,
    quail_model,
    stock_rows,
    wav_and_samples,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")

QUESTION = "Is there an audible tone in {0}?"
CLIPS = [(2.0, 440.0), (3.0, 880.0)]


def _stock_last_rows_main(model_name: str, out_path: str):
    from quail.specs import MODELS

    spec = MODELS[model_name]
    placeholder = (
        "<|audio|>" if spec.audio_encoder == "gemma4_unified"
        else "<|audio_start|><|audio_pad|><|audio_end|>"
    )
    prompt_text = (
        spec.turn_prefix
        + QUESTION.replace("{0}", placeholder)
        + "\nAnswer TRUE or FALSE."
        + spec.turn_suffix
    )
    requests = []
    for seconds, freq in CLIPS:
        _, samples = wav_and_samples(seconds, freq)
        requests.append(dict(prompt=prompt_text,
                             multi_modal_data={"audio": (samples, SAMPLE_RATE)}))
    torch.save(stock_rows(model_name, requests), out_path)


def _run_quail_audio_parity(model_name: str, stock_file: str, out_path: str):
    stock_last, stock_l0, _ = torch.load(stock_file)
    with quail_model(model_name) as (model, spec, device, tok, true_ids, false_ids):
        cosines, margins = _run_quail_audio_body(
            model, model_name, spec, device, tok, true_ids, false_ids,
            stock_last, stock_l0,
        )
    torch.save((cosines, margins), out_path)


def _run_quail_audio_body(
    model, model_name, spec, device, tok, true_ids, false_ids,
    stock_last, stock_l0,
):
    from _quail_native import AUDIO_TOKEN_BASE, audio_tokens

    from quail.backends.quail.executor.audio import RegionAudio
    from quail.backends.quail.executor.chunk import pack_chunk

    spec_json = json.dumps(asdict(spec))
    wavs = [wav_and_samples(s, f)[0] for s, f in CLIPS]
    start_id = tok(spec.audio_start_token)[0]
    end_id = tok(spec.audio_end_token)[0]
    before_ids = tok(spec.turn_prefix + QUESTION.split("{0}")[0])
    after_ids = tok(
        QUESTION.split("{0}")[1] + "\nAnswer TRUE or FALSE." + spec.turn_suffix)

    prompt_seqs = []
    doc_views = []
    next_id = AUDIO_TOKEN_BASE
    for raw in wavs:
        n_audio = int(audio_tokens(raw, spec_json))
        audio_ids = list(range(next_id, next_id + n_audio))
        next_id += n_audio
        doc_tokens = [start_id, *audio_ids, end_id]
        doc_views.append(np.asarray(doc_tokens, dtype=np.int64))
        prompt_seqs.append([*before_ids, *doc_tokens, *after_ids])
    print(f"quail {model_name}: prompt_lens={[len(s) for s in prompt_seqs]}, "
          f"head={prompt_seqs[0][:6]}, tail={prompt_seqs[0][-6:]}")

    columns = {"s": pa.table({"__quail_audio": pa.array(wavs, pa.binary())})}
    with ExitStack() as resources:
        pipeline, arena, chunk = media_chunk(
            model, spec, device, prompt_seqs, resources)
        pipeline.audio = RegionAudio({"s": doc_views}, columns, spec)
        resources.callback(pipeline.audio.close)
        with torch.inference_mode():
            emb_rows = pipeline.audio.embed(
                torch,
                getattr(pipeline, "audio_embed",
                        getattr(pipeline, "audio_tower", None)),
                chunk,
                pipeline.embed,
                normalizer=getattr(pipeline, "normalizer", None),
            ).float().cpu()
            out_normed = pipeline.forward_chunk(chunk).float().cpu()

        offset = 0
        l0_cosines = []
        for idx, seq in enumerate(prompt_seqs):
            ours_l0 = emb_rows[offset:offset + len(seq)]
            offset += len(seq)
            diff = (ours_l0 - stock_l0[idx]).abs().max().item()
            cos = torch.cosine_similarity(
                ours_l0.flatten(), stock_l0[idx].flatten(), dim=0).item()
            l0_cosines.append((round(cos, 6), round(diff, 6)))
        print(f"{model_name} layer-0 embed (cosine, max_abs_diff) vs stock:",
              l0_cosines)
        assert min(cos for cos, _ in l0_cosines) >= LAYER0_COSINE, (
            f"layer-0 audio embedding mismatch: {l0_cosines}")

        decode_chunk = pack_chunk(
            torch, arena,
            [dict(key=("s", 0), prefix=[], f=0, suffixes=[[after_ids[-1]]])],
            resources=resources, attention_mode="unified",
        )
        warm_audio = RegionAudio({"s": doc_views}, columns, spec)
        audio_encoder = getattr(
            pipeline, "audio_embed", getattr(pipeline, "audio_tower", None))
        normalizer = getattr(pipeline, "normalizer", None)
        try:
            with torch.inference_mode():
                _ = pipeline.forward_chunk(decode_chunk)
                _ = warm_audio.embed(
                    torch, audio_encoder, chunk, pipeline.embed,
                    normalizer=normalizer)
            warm_audio._embeddings.clear()
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                with torch.inference_mode():
                    _ = warm_audio.embed(
                        torch, audio_encoder, chunk, pipeline.embed,
                        normalizer=normalizer)
                    _ = pipeline.forward_chunk(decode_chunk)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        finally:
            warm_audio.close()

        if spec.audio_encoder == "qwen3_omni":
            from quail.backends.quail.executor import audio as audio_mod

            long_wav, _ = wav_and_samples(16.0, 520.0)
            n_long = int(audio_tokens(long_wav, spec_json))
            long_ids = np.asarray(
                [start_id, *range(AUDIO_TOKEN_BASE, AUDIO_TOKEN_BASE + n_long), end_id],
                dtype=np.int64,
            )
            long_cols = {"s": pa.table({
                "__quail_audio": pa.array([long_wav], pa.binary()),
            })}
            full_audio = RegionAudio({"s": [long_ids]}, long_cols, spec)
            split_audio = RegionAudio({"s": [long_ids]}, long_cols, spec)
            try:
                with torch.inference_mode():
                    full_audio._encode(
                        torch, pipeline.audio_tower, [AUDIO_TOKEN_BASE],
                        torch.bfloat16)
                    previous = audio_mod.ENCODER_MEL_FRAMES
                    audio_mod.ENCODER_MEL_FRAMES = audio_mod.QWEN3_WINDOW_MEL_FRAMES
                    try:
                        split_audio._encode(
                            torch, pipeline.audio_tower, [AUDIO_TOKEN_BASE],
                            torch.bfloat16)
                    finally:
                        audio_mod.ENCODER_MEL_FRAMES = previous
                    full_emb = full_audio._embeddings[AUDIO_TOKEN_BASE].float()
                    split_emb = split_audio._embeddings[AUDIO_TOKEN_BASE].float()
                    split_diff = (full_emb - split_emb).abs().max().item()
                    split_cos = torch.cosine_similarity(
                        full_emb.flatten(), split_emb.flatten(), dim=0).item()
                    print(
                        f"{model_name} window-split cosine={split_cos:.6f}, "
                        f"max_abs_diff={split_diff:.6f}"
                    )
                    assert split_cos >= 0.999
                    assert split_diff <= 0.05
            finally:
                full_audio.close()
                split_audio.close()

    return compare_rows(model, model_name, true_ids, false_ids, stock_last, out_normed)


@pytest.mark.parametrize("model_name", [
    "gemma-4-12b-fp8",
    "qwen3-omni-30b-a3b-fp8",
])
def test_audio_forward_matches_stock_vllm_and_has_no_decode_sync(
    model_name, tmp_path,
):
    stock_file = tmp_path / f"stock_{model_name}.pt"
    quail_file = tmp_path / f"quail_{model_name}.pt"
    subprocess.run(
        [sys.executable, __file__, "stock", model_name, str(stock_file)],
        check=True,
    )
    subprocess.run(
        [sys.executable, __file__, "quail", model_name, str(stock_file),
         str(quail_file)],
        check=True,
    )
    cosines, margins = torch.load(quail_file)
    assert min(cosines) >= ROW_COSINE, f"low cosine: {cosines}"
    assert all((a > 0) == (b > 0) for a, b in margins), f"sign flip: {margins}"


if __name__ == "__main__":
    if sys.argv[1] == "stock":
        _stock_last_rows_main(sys.argv[2], sys.argv[3])
    else:
        _run_quail_audio_parity(sys.argv[2], sys.argv[3], sys.argv[4])
