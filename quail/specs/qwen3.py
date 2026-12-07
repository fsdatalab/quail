import json
from dataclasses import replace
from pathlib import Path

from .base import ModelSpec
from .prompts import (
    QWEN3_PROMPT_FORMAT,
    QWEN3_RERANKER_PROMPT_FORMAT,
    QWEN3_TURN_PREFIX,
    QWEN3_TURN_SUFFIX,
)

FP8_BLOCK = [128, 128]


def qwen3_spec(name: str, hf_name: str, revision: str = "", *,
               config: dict | str | Path | None = None,
               config_file: str = "config.json", **fields) -> ModelSpec:
    config = _read_config(hf_name, revision, config, config_file)
    if config.get("model_type") != "qwen3":
        raise ValueError(
            f"{hf_name}: model_type is {config.get('model_type')!r}, not 'qwen3'")
    if config.get("use_sliding_window"):
        raise ValueError(f"{hf_name}: sliding-window Qwen3 is not supported")
    weight_precision, w_bytes = _weight_precision(hf_name, config)
    layers = config["num_hidden_layers"]
    hidden = config["hidden_size"]
    num_q_heads = config["num_attention_heads"]
    num_kv_heads = config["num_key_value_heads"]
    d_head = config.get("head_dim") or hidden // num_q_heads
    intermediate = config["intermediate_size"]
    per_layer = (hidden * (num_q_heads + 2 * num_kv_heads) * d_head
                 + num_q_heads * d_head * hidden
                 + 3 * hidden * intermediate
                 + 2 * hidden + 2 * d_head)
    params = float(layers * per_layer + hidden)
    tied_head = bool(config.get("tie_word_embeddings", False))
    embedding_bytes = config["vocab_size"] * hidden * 2
    spec = ModelSpec(
        name=name,
        params=params,
        layers=layers,
        hidden=hidden,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        d_head=d_head,
        ffn_width=2 * intermediate,
        w_bytes=w_bytes,
        hf_name=hf_name,
        revision=revision,
        vocab=config["vocab_size"],
        tied_head=tied_head,
        w_mem_bytes=(params * w_bytes
                     + embedding_bytes * (1 if tied_head else 2)),
        weight_precision=weight_precision,
        arch="qwen3",
    )
    role = fields.get("role", spec.role)
    if role == "generative":
        spec = replace(spec, turn_prefix=QWEN3_TURN_PREFIX,
                       turn_suffix=QWEN3_TURN_SUFFIX,
                       prompt_format=QWEN3_PROMPT_FORMAT)
    elif role == "reranker":
        spec = replace(spec, prompt_format=QWEN3_RERANKER_PROMPT_FORMAT)
    return replace(spec, **fields)


def _read_config(hf_name, revision, config, config_file) -> dict:
    if isinstance(config, dict):
        return config
    if config is None:
        from huggingface_hub import hf_hub_download

        config = hf_hub_download(hf_name, config_file, revision=revision or None)
    return json.loads(Path(config).read_text())


def _weight_precision(hf_name, config) -> tuple[str, float]:
    dtype = config.get("torch_dtype") or config.get("dtype") or "bfloat16"
    if dtype != "bfloat16":
        raise ValueError(
            f"{hf_name}: the executor runs bfloat16 activations; the "
            f"checkpoint stores {dtype}")
    quant = config.get("quantization_config")
    if quant is None:
        return "bf16", 2.0
    if (quant.get("quant_method") != "fp8"
            or quant.get("weight_block_size") != FP8_BLOCK):
        raise ValueError(
            f"{hf_name}: the executor reads bf16 weights or fp8 weights in "
            f"{FP8_BLOCK} blocks, not {quant.get('quant_method')!r} with "
            f"block size {quant.get('weight_block_size')}")
    return "fp8", 1.0
