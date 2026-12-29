"""Run one Gemma 4 forward pass with Quail's batching and KV.

Sliding-window layers read the last `sliding_window` tokens, and every
sixth layer reads every token with wider heads. A layer with experts
adds their output to its dense MLP's.
"""

from _quail_native import IMAGE_TOKEN_BASE

from quail.backends.quail.executor.attention import Engine
from quail.backends.quail.executor.models.base import ModelPipeline
from quail.backends.quail.executor.moe import FP8Experts, init_moe_workspace
from quail.common import budgets


class Gemma4Pipeline(ModelPipeline):
    """Forward passes for fp8 Gemma 4 checkpoints loaded by vLLM.

    The full-attention layers read paged KV through FlashAttention 4
    on H100 and FlashInfer on B200, so every chunk carries pages.

    Args:
        model: vLLM's Gemma4ForConditionalGeneration module, or a
            module whose `model` is a Gemma 4 backbone.
        arena: KVArena with one pool per layer at that layer's KV
            geometry (spec.kv_shapes).
        spec: The ModelSpec, whose window and head geometry must match
            the checkpoint's.
        engine_class: Engine class, replaceable by tests.
    """

    needs_pages = True
    tree_attention = False
    gemm_warmup = False
    warm_tokens = ModelPipeline.warm_tokens + (4096, 8192, 16384, 32768)
    images = None
    audio = None

    def __init__(self, model, arena, *, spec, engine_class=Engine):
        backbone = getattr(model, "language_model", model).model
        self.spec = spec
        self.visual = model if spec.image_encoder == "gemma4_unified" else None
        if self.visual is not None and not all(
                getattr(model, name, None) is not None
                for name in ("vision_embedder", "embed_vision")):
            raise ValueError(f"{spec.name} expects a unified vision embedder")
        self.audio_embed = getattr(model, "embed_audio", None)
        if spec.audio_tower and self.audio_embed is None:
            raise ValueError(
                f"{spec.name} expects embed_audio on the loaded model")
        self.layers = backbone.layers
        self.embed = backbone.embed_tokens
        self.normalizer = backbone.normalizer
        self.final_norm = backbone.norm
        self.vllm_config = model.quail_vllm_config
        self.window = spec.sliding_window
        attn = self.layers[0].self_attn
        loaded = (backbone.config.sliding_window, attn.num_heads,
                  attn.num_kv_heads, attn.head_dim)
        expected = (
            spec.sliding_window,
            spec.num_q_heads,
            spec.num_kv_heads,
            spec.d_head,
        )
        if loaded != expected:
            raise ValueError(
                f"the loaded model's geometry (window, q heads, kv heads, "
                f"head dim) {loaded} differs from the spec's {expected}")
        self.engine = engine_class(
            arena, num_q_heads=attn.num_heads, num_kv_heads=attn.num_kv_heads,
            head_dim=attn.head_dim, rotary=attn.rotary_emb, fp8=False)
        self._ones = {}
        for layer in self.layers:
            rope = layer.self_attn.rotary_emb
            rope.cos_sin_cache = rope.cos_sin_cache.to(self.engine.torch.bfloat16)
            router = layer.router
            if router is not None:
                router.quail_scale = (router.root_size.to(router.scale.dtype)
                                      * router.scale).detach()
        if any(layer.self_attn.v_norm.has_weight for layer in self.layers):
            raise ValueError("the fused qkv kernel expects a weightless v norm")
        self._fold_layer_scalars(model)
        self.scales = [float(layer.layer_scalar) for layer in self.layers]
        self.max_chunk_tokens = budgets.kernel_index_cap(spec)
        if spec.experts:
            init_moe_workspace()
        self.experts = [FP8Experts(layer.experts, self.engine)
                        if layer.enable_moe_block else None
                        for layer in self.layers]

    def _norm(self, x, module):
        """One of the model's RMS norms, through the engine's kernel."""
        weight = module.weight if module.has_weight else self._ones_like(module, x)
        return self.engine.norm_rows(x, weight, module.variance_epsilon)

    def _ones_like(self, module, x):
        key = (module.hidden_size, x.dtype)
        if key not in self._ones:
            self._ones[key] = self.engine.torch.ones(
                module.hidden_size, dtype=x.dtype, device=x.device)
        return self._ones[key]

    def _fold_layer_scalars(self, model):
        """Fold each layer's output scalar into its post-feedforward norm.

        Layer l multiplies its output, the norm of its feedforward
        branch plus the residual, by s_l. Scaling that norm's weight by
        s_l leaves only the residual to scale, which the fused path does
        in place. The scalars are far below one (0.07 to 0.5), so a
        cumulative fold across layers would overflow the weights.
        """
        if getattr(model, "quail_scalars_folded", False):
            return
        for layer in self.layers:
            layer.post_feedforward_layernorm.weight.data.mul_(
                float(layer.layer_scalar))
        model.quail_scalars_folded = True

    def forward_chunk(self, chunk):
        hidden = self.backbone_rows(chunk)
        return self._norm(hidden.index_select(0, chunk.final_indices),
                          self.final_norm)

    def backbone_rows(self, chunk):
        """Every row's hidden state after the last layer, before the final norm."""
        from vllm.forward_context import set_forward_context

        meta = chunk.meta
        meta["layer"] = 0
        n = chunk.input_ids.shape[0]
        hidden = self.embedded_rows(chunk)
        with set_forward_context(None, self.vllm_config, num_tokens=n):
            return self._layers(hidden, chunk.positions, meta)


    def embedded_rows(self, chunk):
        """Scale text embeddings before inserting unscaled image and audio rows."""
        ids = chunk.input_ids
        if self.images or self.audio:
            ids = ids.masked_fill(ids >= IMAGE_TOKEN_BASE, 0)
        hidden = self.embed(ids) * self.normalizer
        if self.images:
            self.images.overlay(self.engine.torch, self.visual, chunk, hidden)
        if self.audio:
            self.audio.overlay(self.engine.torch, self.audio_embed, chunk, hidden)
        return hidden

    def _norm_quant(self, x, norm):
        return self.engine.norm_quant_rows(x, norm.weight,
                                           norm.variance_epsilon)

    def _layers(self, hidden, positions, meta):
        engine = self.engine
        residual = hidden
        x_q, x_s = self._norm_quant(residual, self.layers[0].input_layernorm)
        last = len(self.layers) - 1
        for index, layer in enumerate(self.layers):
            attn = layer.self_attn
            qkv = engine.fp8_linear(attn.qkv_proj, x_q, x_s)
            out = self._attention_fused(attn, qkv, positions, meta)
            out = self._norm(out, layer.post_attention_layernorm)
            pre = layer.pre_feedforward_layernorm
            x_q, x_s = engine.scale_add_norm_quant(
                out, residual, 1.0, pre.weight, pre.variance_epsilon)
            mlp = layer.mlp
            gate_up = engine.fp8_linear(mlp.gate_up_proj, x_q, x_s)
            d_q, d_s = engine.gelu_mul_quant(gate_up)
            dense = engine.fp8_linear(mlp.down_proj, d_q, d_s)
            if layer.enable_moe_block:
                dense = self._norm(dense, layer.post_feedforward_layernorm_1)
                router = layer.router
                pre = layer.pre_feedforward_layernorm_2
                routed_in, routed_scale, router_in = engine.norm_router_quant(
                    residual, pre.weight, router.quail_scale,
                    pre.variance_epsilon)
                logits, _ = router.proj(router_in)
                routed = self.experts[index](routed_in, routed_scale, logits)
                routed = self._norm(routed, layer.post_feedforward_layernorm_2)
                engine.fused_add_rms_norm(dense, routed,
                                          layer.post_feedforward_layernorm)
            else:
                dense = self._norm(dense, layer.post_feedforward_layernorm)
            scale = self.scales[index]
            if index == last:
                return dense + residual * scale
            next_norm = self.layers[index + 1].input_layernorm
            x_q, x_s = engine.scale_add_norm_quant(
                dense, residual, scale, next_norm.weight,
                next_norm.variance_epsilon)
        raise AssertionError("a model needs at least one layer")

    def _attention_fused(self, attn, qkv, positions, meta):
        n = qkv.shape[0]
        H, KH, D = attn.num_heads, attn.num_kv_heads, attn.head_dim
        rope = attn.rotary_emb
        q, k, v = self.engine.qkv_norm_rope_heads(
            qkv, positions, num_q_heads=H, num_kv_heads=KH, head_dim=D,
            q_weight=attn.q_norm.weight, k_weight=attn.k_norm.weight,
            eps=attn.q_norm.variance_epsilon, cos_sin_cache=rope.cos_sin_cache)
        q3, k3, v3 = q.view(n, H, D), k.view(n, KH, D), v.view(n, KH, D)
        out, _ = attn.o_proj(self._attend(attn, q3, k3, v3, meta))
        return out

    def _attend(self, attn, q3, k3, v3, meta):
        """One layer's attention: the unified paged call."""
        window = self.window if attn.is_sliding else None
        if "image_canvas" in meta:
            meta["canvas"] = meta["image_canvas"] if attn.is_sliding else None
        return self.engine.attention_unified(q3, k3, v3, meta,
                                             softmax_scale=1.0, window=window)
