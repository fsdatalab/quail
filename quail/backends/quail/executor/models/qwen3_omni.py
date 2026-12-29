"""Qwen3-Omni Thinker forward pass over vLLM's loaded Thinker module.

Each layer runs fused RMSNorm + dynamic FP8 QKV projection when the
checkpoint uses dynamic per-token FP8 linears, fused per-head Q and K
RMSNorm with rotary plus contiguous V extraction, unified paged
attention over the arena's KV, and vLLM's fused sparse MoE block. Audio
clips are encoded once by the Thinker's AuT audio tower and scattered
into the token embeddings before layer 0.
"""

from contextlib import ExitStack

from quail.backends.quail.executor.attention import Engine
from quail.backends.quail.executor.models.base import ModelPipeline
from quail.backends.quail.executor.moe import init_moe_workspace
from quail.common.budgets import kernel_index_cap


def _supports_dynamic_fp8_input(module) -> bool:
    """Whether a vLLM linear accepts pre-quantized per-token FP8 activations."""
    method = getattr(module, "quant_method", None)
    kernel = getattr(method, "fp8_linear", None)
    if (kernel is None or getattr(method, "use_marlin", False)
            or getattr(method, "block_quant", False)):
        return False
    key = kernel.input_quant_key()
    if key is None:
        return False
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
    )

    return key == kFp8DynamicTokenSym


def _apply_prequant_fp8(module, x_q, x_s, out_dtype):
    """Apply a vLLM FP8 linear kernel to pre-quantized per-token FP8 rows."""
    kernel = module.quant_method.fp8_linear
    return kernel.apply_scaled_mm(
        A=x_q,
        B=module.weight,
        out_dtype=out_dtype,
        As=x_s,
        Bs=module.weight_scale,
        bias=getattr(module, "bias", None),
        output_shape=[x_q.shape[0], module.weight.shape[1]],
    )


class Qwen3OmniPipeline(ModelPipeline):
    """Forward passes for Qwen3-Omni Thinker checkpoints loaded by vLLM."""

    needs_pages = True
    tree_attention = False
    gemm_warmup = False
    warm_tokens = ModelPipeline.warm_tokens + (4096, 8192, 16384)
    audio = None

    def __init__(self, model, arena, *, spec, engine_class=Engine):
        backbone = getattr(model, "language_model", model).model
        self.spec = spec
        self.audio_tower = getattr(model, "audio_tower", None)
        if spec.audio_tower and self.audio_tower is None:
            raise ValueError(
                f"{spec.name} expects audio_tower on the loaded model")
        self.vllm_config = getattr(model, "quail_vllm_config", None)
        self.layers = backbone.layers
        self.embed = backbone.embed_tokens
        self.final_norm = backbone.norm
        attn = self.layers[0].self_attn
        self.engine = engine_class(
            arena, num_q_heads=attn.num_heads, num_kv_heads=attn.num_kv_heads,
            head_dim=attn.head_dim, rotary=attn.rotary_emb, fp8=False)
        self._fused_qkv = all(
            _supports_dynamic_fp8_input(layer.self_attn.qkv_proj)
            for layer in self.layers
        )
        if spec.experts:
            init_moe_workspace()
        self.max_chunk_tokens = kernel_index_cap(spec)

    def forward_context(self, num_tokens):
        """Enter vLLM's config and forward context for MoE and linear kernels."""
        stack = ExitStack()
        if self.vllm_config is not None:
            from vllm.config import set_current_vllm_config
            from vllm.forward_context import set_forward_context

            stack.enter_context(set_current_vllm_config(self.vllm_config))
            stack.enter_context(set_forward_context(
                None, self.vllm_config, num_tokens=num_tokens))
        return stack

    def forward_chunk(self, chunk):
        engine = self.engine
        torch = engine.torch
        num_tokens = chunk.input_ids.shape[0]
        if self.audio:
            hidden = self.audio.embed(torch, self.audio_tower, chunk, self.embed)
        else:
            hidden = self.embed(chunk.input_ids)
        meta = chunk.meta
        positions = chunk.positions
        H = engine.num_q_heads
        KH = engine.num_kv_heads
        D = engine.head_dim
        kv_split = (H + KH) * D
        fused_qkv = self._fused_qkv and hidden.is_cuda
        residual = hidden
        x_q = x_s = None
        last = len(self.layers) - 1
        with self.forward_context(num_tokens):
            if fused_qkv:
                first_norm = self.layers[0].input_layernorm
                x_q, x_s = engine.norm_quant_rows(
                    residual, first_norm.weight, first_norm.variance_epsilon)
            for index, layer in enumerate(self.layers):
                attn = layer.self_attn
                if fused_qkv:
                    qkv = _apply_prequant_fp8(
                        attn.qkv_proj, x_q, x_s, hidden.dtype)
                elif index == 0:
                    normed = engine.norm_rows(
                        hidden, layer.input_layernorm.weight,
                        layer.input_layernorm.variance_epsilon)
                    qkv, _ = attn.qkv_proj(normed)
                else:
                    normed, residual = engine.fused_add_rms_norm(
                        hidden, residual, layer.input_layernorm)
                    qkv, _ = attn.qkv_proj(normed)
                if qkv.is_cuda and engine.kernels == "quail":
                    q, k, v = engine.qkv_norm_rope_heads(
                        qkv, positions, num_q_heads=H, num_kv_heads=KH,
                        head_dim=D, q_weight=attn.q_norm.weight,
                        k_weight=attn.k_norm.weight,
                        eps=attn.q_norm.variance_epsilon,
                        cos_sin_cache=attn.rotary_emb.cos_sin_cache,
                        norm_v=False,
                    )
                else:
                    q, k = engine.qk_norm_rope(qkv, positions, attn)
                    v = qkv[:, kv_split:].contiguous()
                meta["layer"] = index
                attended = engine.attention_unified(
                    q.view(num_tokens, H, D),
                    k.view(num_tokens, KH, D),
                    v.view(num_tokens, KH, D),
                    meta,
                )
                out, _ = attn.o_proj(attended)
                normed, residual = engine.fused_add_rms_norm(
                    out, residual, layer.post_attention_layernorm)
                hidden = layer.mlp(normed)
                if fused_qkv and index < last:
                    next_norm = self.layers[index + 1].input_layernorm
                    x_q, x_s = engine.scale_add_norm_quant(
                        hidden, residual, 1.0, next_norm.weight,
                        next_norm.variance_epsilon)
        final = chunk.final_indices
        if final is None:
            normed, _ = engine.fused_add_rms_norm(hidden, residual, self.final_norm)
            return normed
        normed, _ = engine.fused_add_rms_norm(
            hidden.index_select(0, final),
            residual.index_select(0, final),
            self.final_norm,
        )
        return normed
