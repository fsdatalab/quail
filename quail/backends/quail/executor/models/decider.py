"""Load Decider's text weights and its pinned Locate adapter."""

import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM


def projections(weights):
    """Pair FP8 projections and their block scales in either checkpoint order."""
    pending = {}
    for name, tensor in weights:
        if not name.startswith("language_model."):
            continue
        key, _, part = name.rpartition(".")
        if part == "weight_scale_inv" or tensor.dtype == torch.float8_e4m3fn:
            pair = pending.setdefault(key, {})
            pair[part] = tensor
            if len(pair) == 2:
                del pending[key]
                yield key + ".weight", pair["weight"], pair["weight_scale_inv"]
        else:
            yield name, tensor, None
    if pending:
        raise ValueError(f"Incomplete FP8 projections {list(pending)[:3]}")


def merge_projection(weight, scales, a, b, scale):
    """Merge a Locate update in FP32, then restore the projection precision."""
    from vllm.utils.deep_gemm import per_block_cast_to_fp8

    merged = weight.to(a.device).float()
    if scales is not None:
        rows, cols = scales.shape
        merged.view(rows, 128, cols, 128).mul_(scales.to(a.device)[:, None, :, None])
    merged.addmm_(b.float(), a.float(), alpha=scale)
    if scales is not None:
        return per_block_cast_to_fp8(merged, [128, 128])
    return merged.bfloat16(), None


def _blackwell_linear():
    """Return a B200 block-FP8 linear callable with kernel imports resolved once."""
    from flashinfer.gemm import gemm_fp8_nt_groupwise
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    def apply(x, module):
        bias = getattr(module, "bias", None)
        if module.weight.dtype != torch.float8_e4m3fn:
            return module.quant_method.apply(module, x, bias)
        m = x.shape[0]
        if m % 4:
            x = torch.nn.functional.pad(x, (0, 0, 0, -m % 4))
        a, scales = per_token_group_quant_fp8(x.contiguous(), 128, use_ue8m0=False)
        result = gemm_fp8_nt_groupwise(
            a, module.weight, scales, module.weight_scale_inv,
            scale_major_mode="K", mma_sm=2, backend="cutlass")[:m]
        if bias is not None:
            result.add_(bias)
        return result

    return apply


def separate_adapter(layers, adapter, scale, *, fused, base):
    """Keep BF16 factors beside each packed projection, in vLLM shard order."""
    sites = {}

    def bind(module, prefix, *names):
        keys = [prefix + name for name in names]
        a = torch.cat([adapter.pop(k + ".lora_a").bfloat16() for k in keys])
        b = tuple(adapter.pop(k + ".lora_b").bfloat16() for k in keys)
        if (sum(part.shape[0] for part in b), a.shape[1]) != tuple(module.weight.shape):
            raise ValueError(f"Unexpected packed projection shape for {keys}")
        sites[module] = a, b, [part.shape[0] for part in b]

    for index, layer in enumerate(layers):
        root = f"language_model.layers.{index}."
        if hasattr(layer, "linear_attn"):
            mixer = layer.linear_attn
            prefix = root + "linear_attn."
            bind(mixer.in_proj_qkvz, prefix, "in_proj_qkv", "in_proj_z")
            bind(mixer.in_proj_ba, prefix, "in_proj_b", "in_proj_a")
            bind(mixer.out_proj, prefix, "out_proj")
        else:
            prefix = root + "self_attn."
            bind(layer.self_attn.qkv_proj, prefix, "q_proj", "k_proj", "v_proj")
            bind(layer.self_attn.o_proj, prefix, "o_proj")
        bind(layer.mlp.gate_up_proj, root + "mlp.", "gate_proj", "up_proj")
        bind(layer.mlp.down_proj, root + "mlp.", "down_proj")

    def apply(x, module):
        result = (base(x, module) if base else
                  module.quant_method.apply(module, x, getattr(module, "bias", None)))
        a, b, sizes = sites[module]
        low = torch.nn.functional.linear(x, a).chunk(len(b), dim=-1)
        parts = result.split(sizes, dim=-1)
        for out, values, weight in zip(parts, low, b, strict=True):
            if fused:
                out.addmm_(values, weight.T, alpha=scale)
            else:
                out.add_(torch.nn.functional.linear(values, weight), alpha=scale)
        return result

    return apply


class DeciderForLocate(Qwen3_5ForCausalLM):
    """Map the bare text backbone into Quail's fused Qwen projections."""

    def __init__(self, *, vllm_config, prefix=""):
        """Match BF16 exclusions by module name and share the unused LM head."""
        vllm_config.model_config.hf_text_config.tie_word_embeddings = True
        if vllm_config.quant_config is not None:
            vllm_config.quant_config.ignored_layers_match_mode = "suffix"
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for layer in self.model.layers:
            mixer = getattr(layer, "linear_attn", None)
            if mixer is not None and mixer.in_proj_ba.weight.dtype != torch.bfloat16:
                raise ValueError("Decider needs BF16 recurrent gates")
        self.fp8 = vllm_config.quant_config is not None
        self.directory = Path(vllm_config.model_config.model)

    def load_weights(self, weights):
        from quail.backends.quail.executor.locate import Locate

        directory = self.directory / "locate-span"
        config = json.loads((directory / "locate_config.json").read_text())
        if config["format"] != "pplx-decider-locate-span-v1":
            raise ValueError("Unsupported Locate checkpoint")
        adapter = load_file(str(directory / "adapter.safetensors"), device="cuda")
        scale = config["lora"]["alpha"] / config["lora"]["rank"]
        mode = os.environ.get("QUAIL_LOCATE_ADAPTER", "addmm")
        backend = os.environ.get("QUAIL_LOCATE_FP8", "auto")
        if backend not in ("auto", "vllm", "flashinfer"):
            raise ValueError(f"Unknown Locate FP8 backend {backend!r}")
        linear = None
        if self.fp8 and backend != "vllm":
            if torch.cuda.get_device_capability() == (10, 0):
                linear = _blackwell_linear()
            elif backend == "flashinfer":
                raise ValueError("FlashInfer Locate FP8 requires SM100")
        self.decision_linear = linear
        marker = adapter.pop("language_model.embed_tokens.locate")
        self.locate_marker = marker.bfloat16().view(1, -1)
        if mode in ("separate", "addmm"):
            self.locate_adapter = config["lora"]["rank"]
            linear = separate_adapter(
                self.model.layers, adapter, scale, fused=mode == "addmm", base=linear)
        elif mode != "merged":
            raise ValueError(f"Unknown Locate adapter mode {mode!r}")
        if linear is not None:
            self.locate_linear = linear

        def adapted():
            for name, weight, scales in projections(weights):
                key = name.removesuffix(".weight")
                if key + ".lora_a" in adapter:
                    a = adapter.pop(key + ".lora_a")
                    b = adapter.pop(key + ".lora_b")
                    weight, scales = merge_projection(weight, scales, a, b, scale)
                target = "model." + name.removeprefix("language_model.")
                yield target, weight
                if scales is not None:
                    yield target.removesuffix(".weight") + ".weight_scale_inv", scales
            if adapter:
                raise ValueError(f"Unused Locate tensors {sorted(adapter)[:3]}")

        loaded = super().load_weights(adapted())
        self.locate = Locate(self.directory, config)
        return loaded
