"""Load Decider's text weights and merge its pinned Locate adapter."""

import json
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
    merged.addmm_(b, a, alpha=scale)
    if scales is not None:
        return per_block_cast_to_fp8(merged, [128, 128])
    return merged.bfloat16(), None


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
        self.directory = Path(vllm_config.model_config.model)

    def load_weights(self, weights):
        from quail.backends.quail.executor.locate import Locate

        directory = self.directory / "locate-span"
        config = json.loads((directory / "locate_config.json").read_text())
        if config["format"] != "pplx-decider-locate-span-v1":
            raise ValueError("Unsupported Locate checkpoint")
        adapter = load_file(str(directory / "adapter.safetensors"), device="cuda")
        scale = config["lora"]["alpha"] / config["lora"]["rank"]

        def adapted():
            for name, weight, scales in projections(weights):
                key = name.removesuffix(".weight")
                if key == "language_model.embed_tokens":
                    weight = weight.cuda()
                    weight[config["marker_id"]] = adapter.pop(key + ".locate")
                elif key + ".lora_a" in adapter:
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
