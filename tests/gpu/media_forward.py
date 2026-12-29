"""Stock vLLM and Quail runners for GPU forward parity tests."""

import io
import math
import wave
from contextlib import contextmanager

import numpy as np
import torch

ROW_COSINE = 0.97
LAYER0_COSINE = 0.995
SAMPLE_RATE = 16_000


def _device():
    from quail.specs import B200, H100_SXM

    return B200 if torch.cuda.get_device_capability()[0] == 10 else H100_SXM


def wav_and_samples(seconds: float, frequency: float) -> tuple[bytes, np.ndarray]:
    num_frames = int(round(seconds * SAMPLE_RATE))
    t = np.arange(num_frames, dtype=np.float64) / SAMPLE_RATE
    pcm_i16 = np.round(16000.0 * np.sin(2.0 * math.pi * frequency * t)).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(SAMPLE_RATE)
        writer.writeframes(pcm_i16.tobytes())
    return buf.getvalue(), pcm_i16.astype(np.float32) / 32768.0


def stock_rows(model_name, requests, *, images=False):
    import os

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams

    from quail.specs import MODELS

    spec = MODELS[model_name]
    kwargs = dict(
        model=spec.hf_name,
        revision=spec.revision,
        gpu_memory_utilization=0.9,
        block_size=_device().page_tokens,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_model_len=8192,
        disable_log_stats=True,
        limit_mm_per_prompt={"image": int(images), "video": 0, "audio": 1},
    )
    if spec.arch == "gemma4" and _device().name == "b200":
        kwargs["attention_config"] = {"backend": "TRITON_ATTN"}
    if spec.arch == "qwen3_omni":
        kwargs["hf_overrides"] = {
            "architectures": ["Qwen3OmniMoeThinkerForConditionalGeneration"],
        }
        kwargs["quantization"] = "fp8"
    llm = LLM(**kwargs)
    captured = []
    captured_l0 = []

    def record(module, args, output):
        row = output[0] if isinstance(output, tuple) else output
        captured.append(row.detach().clone())

    def record_l0(module, args):
        captured_l0.append(args[1].detach().clone())

    def hook_model(model):
        backbone = getattr(model, "language_model", model).model
        backbone.layers[0].register_forward_pre_hook(record_l0)
        backbone.norm.register_forward_hook(record)

    llm.apply_model(hook_model)

    rows = []
    l0_rows = []
    prompts = []
    for request in requests:
        captured.clear()
        captured_l0.clear()
        outputs = llm.generate([request], SamplingParams(max_tokens=1), use_tqdm=False)
        prompt_ids = outputs[0].prompt_token_ids
        prompts.append(list(prompt_ids))
        prompt_len = len(prompt_ids)
        print(f"stock {model_name}: prompt_len={prompt_len}, "
              f"captured_shape={tuple(captured[0].shape)}, "
              f"head={prompt_ids[:6]}, tail={prompt_ids[-6:]}")
        rows.append(captured[0][prompt_len - 1].float().cpu())
        l0_rows.append(captured_l0[0][:prompt_len].float().cpu())
    return rows, l0_rows, prompts


@contextmanager
def quail_model(model_name):
    from quail.backends.quail.executor.model_loading import load_model
    from quail.common.tokens import Tokenizer, model_answers
    from quail.specs import MODELS
    from quail.specs.files import resolve_model_path, tokenizer_file_in

    spec = MODELS[model_name]
    device = _device()
    model_dir = resolve_model_path(spec.hf_name, spec.revision)
    tok = Tokenizer(tokenizer_file_in(model_dir))
    true_ids, false_ids, _ = model_answers(spec, tok)

    poison = torch.full((128 * 1024 * 1024,), float("nan"),
                        dtype=torch.float32, device="cuda")
    del poison

    model = load_model(
        spec.hf_name, spec.revision,
        max_batched_tokens=8192,
        answer_token_ids=sorted(true_ids) + sorted(false_ids),
        moe_backend=spec.moe_backend,
        text_only=True,
        images=spec.vision_tower,
        audio=True,
        quantize_fp8=(spec.arch in ("gemma4", "qwen3_omni")
                      and spec.weight_precision == "fp8"),
    )
    try:
        yield model, spec, device, tok, true_ids, false_ids
    finally:
        model.quail_vllm_config.compilation_config.static_forward_context.clear()


def media_chunk(model, spec, device, prompts, resources):
    from quail.backends.quail.executor.arena import KVArena
    from quail.backends.quail.executor.chunk import pack_chunk
    from quail.backends.quail.executor.models import build_pipeline

    num_pages = sum(math.ceil(len(seq) / device.page_tokens)
                    for seq in prompts) + 4
    arena = KVArena(
        num_layers=spec.layers, num_pages=num_pages,
        page_tokens=device.page_tokens, num_kv_heads=spec.num_kv_heads,
        d_head=spec.d_head, dtype=torch.bfloat16,
        layer_kv=spec.kv_shapes,
        sliding_layers=spec.sliding_layer_set,
        sliding_window=spec.sliding_window,
        num_sliding_pages=num_pages if spec.sliding_layer_set else 0,
    )
    pipeline = build_pipeline(spec, model, arena)
    groups = []
    for index, seq in enumerate(prompts):
        key = ("s", index)
        split = len(seq) - 8
        handle, _ = arena.acquire(key, len(seq), tokens=split)
        resources.callback(arena.release, handle)
        groups.append(dict(key=key, prefix=seq[:split], f=split,
                           suffixes=[seq[split:]]))
    chunk = pack_chunk(torch, arena, groups, resources=resources,
                       attention_mode="unified")
    return pipeline, arena, chunk


def compare_rows(model, model_name, true_ids, false_ids, stock_last, out_normed):
    assert not torch.isnan(out_normed).any()
    assert not torch.isinf(out_normed).any()

    weights = model.quail_answer_weights.float().cpu()
    answer_cols = list(model.quail_answer_token_ids)

    def _margin(normed):
        logits = normed @ weights.T
        t = max(logits[answer_cols.index(i)] for i in true_ids if i in answer_cols)
        f = max(logits[answer_cols.index(i)] for i in false_ids if i in answer_cols)
        return (t - f).item()

    cosines = []
    margins = []
    for idx in range(len(stock_last)):
        ref_normed = stock_last[idx]
        ours = out_normed[idx]
        cosines.append(torch.cosine_similarity(ref_normed, ours, dim=0).item())
        margins.append((_margin(ref_normed), _margin(ours)))

    print(f"{model_name} last-row cosine vs stock vLLM:",
          [round(v, 4) for v in cosines])
    print(f"{model_name} TRUE-FALSE margin (stock, quail):",
          [(round(a, 2), round(b, 2)) for a, b in margins])
    return cosines, margins
