"""Qwen4 MoE forward pass over vLLM's loaded model weights.

Layers alternate three Gated DeltaNet layers and one Qwen Sparse
Attention (QSA) layer across four HyperConnection (HC) residual streams,
each followed by a 256-expert FP8 MoE block with a gated BF16 shared
expert. Layer 2 (index 1) folds a host-offloaded 20B N-gram embedding
table (PLE) into the four streams via a gated projection and dilated
short convolution. The final HyperConnection mixer collapses the four
streams into the output hidden state for the LM head.
"""

from __future__ import annotations

import math
from contextlib import ExitStack

from quail.backends.quail.executor.attention import Engine
from quail.backends.quail.executor.gdn import (
    _move_states,
    _pool_delta_rule,
    gdn_core,
    gdn_decode_step,
    gdn_prefill_backend,
)
from quail.backends.quail.executor.models.base import ModelPipeline, overlaid_rows
from quail.backends.quail.executor.models.qwen3_5_kernels import (
    fp8_linear,
    gdn_gated_norm,
    is_static_fp8,
    qkv_gemma_norm_rope_gate,
    sigmoid_gate,
    silu_mul,
)
from quail.backends.quail.executor.models.qwen4_kernels import (
    GatedSharedMoEOutput,
    ensure_gvr2_initialized,
    gdn_decode_conv_silu,
    gdn_decode_fused,
    gdn_fused_gather_conv_prep,
    gdn_scatter_gated_norm,
    gdn_suffix1_readonly,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix_triton,
    ple_conv_phase,
    ple_gate,
    ple_lookup_uva,
    ple_ngram_ids,
    qsa_flashinfer_primts_prefill,
    qsa_grouped_sparse_paged_attention,
    qsa_index_q_norm_rope,
    qsa_select_blocks,
    qsa_sparse_paged_attention,
    qsa_update_indexer_cache,
)
from quail.backends.quail.executor.moe import init_moe_workspace
from quail.common.budgets import kernel_index_cap

_HC_TRITON_UP_MIN_ROWS = 512
_HC_VLLM_SMALL_M_MAX = 48
_B200_SHARED_OVERLAP_MIN_ROWS = 8192
_H100_GROUPED_QSA_MAX_SEQ_LEN = 131072
_DECODE_GRAPH_BUCKETS = (64, 128, 256, 384, 512)
_DECODE_GRAPH_TABLE_WIDTHS = (64, 128, 256, 512, 1024, 2048, 4096, 8192)


def _hc_streams(hc) -> int:
    streams = getattr(hc, "hc_count", None)
    return int(hc.num_streams if streams is None else streams)


def _hc_eps(hc) -> float:
    eps = getattr(hc, "rms_norm_eps", None)
    return float(hc.config.rms_norm_eps if eps is None else eps)


def _norm_eps(norm) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    return float(norm.eps if eps is None else eps)


def _indexer_heads(indexer) -> int:
    heads = getattr(indexer, "index_n_heads", None)
    return int(indexer.index_num_heads if heads is None else heads)


def _gemma_norm_cpu(x, weight, eps: float):
    import torch

    xf = x.float()
    rrms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * (1.0 + weight.float())).to(x.dtype)


def _apply_partial_rope_cpu(rotary_emb, positions, tensor):
    import torch

    rows, num_heads, head_dim = tensor.shape
    rotary_dim = int(rotary_emb.rotary_dim)
    half_rot = rotary_dim // 2
    positions_1d = positions[0] if positions.ndim == 2 else positions
    cache = rotary_emb.cos_sin_cache[positions_1d.long()].float()
    cos = cache[:, :half_rot].unsqueeze(1)
    sin = cache[:, half_rot:2 * half_rot].unsqueeze(1)
    x1 = tensor[..., :half_rot].float()
    x2 = tensor[..., half_rot:rotary_dim].float()
    r1 = (x1 * cos - x2 * sin).to(tensor.dtype)
    r2 = (x2 * cos + x1 * sin).to(tensor.dtype)
    if rotary_dim < head_dim:
        return torch.cat((r1, r2, tensor[..., rotary_dim:]), dim=-1)
    return torch.cat((r1, r2), dim=-1)


def _ple_ngram_ids_cpu(
    input_ids,
    query_start_loc,
    ngram_context,
    layer_multipliers,
    vocab_sizes,
    vocab_offsets,
    eos_token_id: int,
    heads_per_ngram: int,
):
    import torch

    flat_ids = input_ids.reshape(-1).long()
    qsl = query_start_loc.long()
    num_reqs = qsl.numel() - 1
    num_tokens = flat_ids.shape[0]
    context_len = ngram_context.shape[1]
    ngram_size = context_len + 1
    ngram_heads = context_len * heads_per_ngram
    out = torch.empty(
        (num_tokens, ngram_heads), dtype=torch.int64, device=flat_ids.device
    )
    mult = layer_multipliers.long()
    sizes = vocab_sizes.long()
    offsets = vocab_offsets.long()
    for req in range(num_reqs):
        start = int(qsl[req].item())
        end = int(qsl[req + 1].item())
        if end <= start:
            continue
        seq = torch.cat((ngram_context[req].long(), flat_ids[start:end]), dim=0)
        for j in range(end - start):
            position = context_len + j
            cur = seq[position]
            crossed = False
            history = [cur]
            for shift in range(1, ngram_size):
                cand = (
                    seq[position - shift]
                    if position - shift >= 0
                    else seq.new_full((), eos_token_id)
                )
                if crossed:
                    cand = seq.new_full((), eos_token_id)
                elif int(cand.item()) == eos_token_id:
                    crossed = True
                history.append(cand)
            row_ids = []
            for ngram in range(2, ngram_size + 1):
                mixed = history[0] * mult[0]
                for step in range(1, ngram):
                    mixed = torch.bitwise_xor(mixed, history[step] * mult[step])
                lo = (ngram - 2) * heads_per_ngram
                hi = lo + heads_per_ngram
                row_ids.append(torch.remainder(mixed, sizes[lo:hi]) + offsets[lo:hi])
            out[start + j] = torch.cat(row_ids, dim=0)
    return out


def _ple_gate_cpu(
    key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, eps: float
):
    import torch

    rows, width = value.shape
    num_streams = hidden.shape[-1] // width
    dtype = hidden.dtype
    k = key.view(rows, num_streams, width)
    q = hidden.view(rows, num_streams, width)
    k_normed = _gemma_norm_cpu(k, norm_key_w.view(num_streams, width), eps)
    q_normed = _gemma_norm_cpu(q, norm_query_w.view(num_streams, width), eps)
    prod = (k_normed.float() * q_normed.float()).to(dtype)
    dot = prod.float().sum(dim=-1, keepdim=True).to(dtype).float()
    d = (dot / math.sqrt(float(width))).to(dtype).float()
    sign = torch.where(d < 0, -1.0, torch.where(d > 0, 1.0, 0.0))
    mag = torch.sqrt(torch.clamp(d.abs(), min=1e-6)).to(dtype)
    gate = torch.sigmoid(sign * mag).to(dtype).float()
    gated = (gate * value.unsqueeze(1).float()).to(dtype).reshape(rows, -1)
    normed = _gemma_norm_cpu(
        gated.view(rows, num_streams, width),
        norm_conv_w.view(num_streams, width),
        eps,
    ).reshape(rows, -1)
    return gated, normed


def _ple_conv_phase_cpu(
    conv_input,
    gated_output,
    outer_residual,
    conv_state,
    conv_weight,
    phase,
    dilation: int,
):
    import torch
    import torch.nn.functional as F

    num_reqs = phase.cu_seqlens.numel() - 1
    kernel_size = conv_weight.shape[1]
    state_len = (kernel_size - 1) * dilation
    dtype = gated_output.dtype
    read_state = (
        conv_state.clone()
        if phase.read_slots is not None and phase.write_slots is not None
        else conv_state
    )
    for req in range(num_reqs):
        start = int(phase.cu_seqlens[req].item())
        end = int(phase.cu_seqlens[req + 1].item())
        length = end - start
        if length <= 0:
            continue
        rows = (
            torch.arange(start, end, device=conv_input.device)
            if phase.contiguous_from_zero
            else phase.rows[start:end]
        )
        seq_x = conv_input.index_select(0, rows)
        if phase.read_slots is not None:
            prior = read_state[int(phase.read_slots[req].item())].transpose(0, 1)
        else:
            prior = conv_input.new_zeros((state_len, conv_input.shape[1]))
        window = torch.cat((prior, seq_x), dim=0)
        if phase.output:
            acc = torch.zeros_like(seq_x, dtype=torch.float32)
            for tap in range(kernel_size):
                offset = tap * dilation
                tap_w = conv_weight[:, tap].float()
                acc += window[offset:offset + length].float() * tap_w
            conv_y = F.silu(acc.to(dtype).float()).to(dtype)
            res = gated_output.index_select(0, rows)
            ple_sum = (res + conv_y).to(dtype)
            outer = outer_residual.index_select(0, rows)
            total = (outer.float() + ple_sum.float()).to(dtype)
            gated_output.index_copy_(0, rows, total)
        if phase.write_slots is not None:
            new_tail = window[-state_len:].transpose(0, 1).contiguous()
            conv_state[int(phase.write_slots[req].item())].copy_(new_tail)


def _update_ngram_context(
    ngram_context, input_ids, phase, eos_token_id: int
):
    import torch

    context_len = ngram_context.shape[1]
    num_reqs = phase.cu_seqlens.numel() - 1
    if phase.read_slots is None:
        prior = torch.full(
            (num_reqs, context_len),
            eos_token_id,
            dtype=torch.int64,
            device=input_ids.device,
        )
    else:
        prior = ngram_context.index_select(0, phase.read_slots)
    if phase.write_slots is not None:
        phase_tokens = int(sum(phase.lengths))
        seq_ids = (
            input_ids[:phase_tokens]
            if phase.contiguous_from_zero
            else input_ids.index_select(0, phase.rows)
        )
        starts = phase.cu_seqlens[:-1].long()
        ends = phase.cu_seqlens[1:].long()
        lengths = ends - starts
        new_ctx = prior.clone()
        for col in range(context_len):
            back = context_len - col
            from_seq = lengths >= back
            seq_index = (ends - back).clamp(min=0)
            from_prior_col = (col + lengths).clamp(max=context_len - 1)
            prior_val = prior.gather(1, from_prior_col.unsqueeze(1)).squeeze(1)
            seq_val = seq_ids.index_select(0, seq_index).long()
            new_ctx[:, col] = torch.where(from_seq, seq_val, prior_val)
        ngram_context.index_copy_(0, phase.write_slots, new_ctx)
    return prior


def _select_final_block(block_output, final):
    if isinstance(block_output, GatedSharedMoEOutput):
        return GatedSharedMoEOutput(
            block_output.routed.index_select(0, final),
            block_output.shared.index_select(0, final),
            block_output.shared_gate.index_select(0, final),
        )
    return block_output.index_select(0, final)


class Qwen4Pipeline(ModelPipeline):
    """Forward pass for Qwen4 MoE hybrid checkpoints (GDN + QSA + PLE + HC)."""

    needs_pages = True
    tree_attention = False
    warm_row_classes = False
    warm_joins = False
    gemm_warmup = False
    masks = ("causal",)
    visual = None
    images = None

    def __init__(self, model, arena, *, spec, kernels="quail", engine_class=Engine):
        text = getattr(model, "language_model", model)
        self.spec = spec
        self.visual = getattr(model, "visual", None)
        self.arena = arena
        self.vllm_config = getattr(model, "quail_vllm_config", None)
        self.layers = text.model.layers
        self.embed = text.model.embed_tokens
        self.final_mixer = text.model.hyper_connection_mixer
        self.num_streams = _hc_streams(self.final_mixer)
        self.attention_layer = next(
            layer for layer in self.layers if hasattr(layer, "self_attn")
        )
        self.gdn_layer = next(
            layer for layer in self.layers if hasattr(layer, "linear_attn")
        )
        self.ple_layers = {
            index: layer.ple
            for index, layer in enumerate(self.layers)
            if getattr(layer, "ple", None) is not None
        }
        attn = self.attention_layer.self_attn
        self.engine = engine_class(
            arena,
            num_q_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads,
            head_dim=attn.head_dim,
            rotary=attn.rotary_emb,
            fp8=False,
            kernels=kernels,
        )
        gdn_layers = [
            index for index, layer in enumerate(self.layers)
            if hasattr(layer, "linear_attn")
        ]
        self.gdn_slots = {index: slot for slot, index in enumerate(gdn_layers)}
        qsa_layers = [
            index for index, layer in enumerate(self.layers)
            if hasattr(layer, "self_attn")
        ]
        self.qsa_slots = {index: slot for slot, index in enumerate(qsa_layers)}
        self.qkv_index_weights = {}
        self.gdn_fused_weights = {}
        self.shared_fused_weights = {}
        self._is_blackwell = False
        self._graph_ple_prefetched = {}
        self._decode_buffers = None
        self._detect_device_arch()
        self._fuse_qkv_index_weights()
        self._fuse_shared_expert_weights()
        if self._is_blackwell:
            self._fuse_gdn_in_weights()
        if spec.experts:
            self._reserve_expert_workspace()
            self.warm_tokens += (4096, 8192, 16384)
            self.warm_row_classes = True
        self.max_chunk_tokens = kernel_index_cap(spec)
        self._ple_state_slots = -1
        self.ple_conv_state = {}
        self.ple_ngram_context = {}
        self._ple_conv_weights = {}
        self._ple_stream = None
        self._shared_stream = None
        self._shared_events = None
        self._qsa_pages = -1
        self.qsa_raw_k = []
        self.qsa_compressed_k = []
        self._qsa_primts_workspace = {}
        self._qsa_select_workspace = {}

    def _reserve_expert_workspace(self):
        """Size the shared expert workspace before CUDA graphs capture its address."""
        import torch
        from vllm.v1.worker.workspace import current_workspace_manager

        init_moe_workspace()
        tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
        with torch.inference_mode(), self.forward_context(tokens):
            x = torch.zeros((tokens, self.spec.hidden),
                            dtype=torch.bfloat16, device="cuda")
            self.layers[0].mlp.experts(hidden_states=x, router_logits=x)
        current_workspace_manager().lock()

    def _detect_device_arch(self) -> None:
        import torch

        weight = getattr(self.embed, "weight", None)
        if weight is not None and weight.is_cuda:
            cap = torch.cuda.get_device_capability(weight.device)
            self._is_blackwell = cap[0] == 10

    def _fuse_shared_expert_weights(self) -> None:
        import torch

        for index, layer in enumerate(self.layers):
            mlp = layer.mlp
            shared = getattr(mlp, "shared_expert", None)
            gate = getattr(mlp, "shared_expert_gate", None)
            if shared is None or gate is None:
                continue
            gu = getattr(shared, "gate_up_proj", None)
            if (
                getattr(gu, "weight", None) is not None
                and getattr(gate, "weight", None) is not None
                and gu.weight.is_cuda
                and gu.weight.dtype == torch.bfloat16
                and gate.weight.dtype == torch.bfloat16
                and getattr(gu, "bias", None) is None
                and getattr(gate, "bias", None) is None
            ):
                gu_rows = gu.weight.shape[0]
                gate_rows = gate.weight.shape[0]
                pad_rows = (-(gu_rows + gate_rows)) % 16
                parts = [gu.weight.detach(), gate.weight.detach()]
                if pad_rows:
                    parts.append(
                        torch.zeros(
                            (pad_rows, gu.weight.shape[1]),
                            dtype=gu.weight.dtype,
                            device=gu.weight.device,
                        )
                    )
                self.shared_fused_weights[index] = (
                    torch.cat(parts, dim=0).contiguous(),
                    gu_rows,
                )
                gu.weight = None
                gate.weight = None

    def _fuse_gdn_in_weights(self) -> None:
        import torch

        for index in self.gdn_slots:
            mixer = self.layers[index].linear_attn
            qkvz = mixer.in_proj_qkvz
            ba = mixer.in_proj_ba
            if (
                getattr(qkvz, "weight", None) is not None
                and getattr(ba, "weight", None) is not None
                and qkvz.weight.dtype == torch.bfloat16
                and ba.weight.dtype == torch.bfloat16
                and getattr(qkvz, "bias", None) is None
                and getattr(ba, "bias", None) is None
            ):
                self.gdn_fused_weights[index] = torch.cat(
                    (qkvz.weight.detach(), ba.weight.detach()), dim=0
                ).contiguous()
                if qkvz.weight.is_cuda:
                    qkvz.weight = None
                    ba.weight = None

    def _fuse_qkv_index_weights(self) -> None:
        import torch

        for index in self.qsa_slots:
            attn = self.layers[index].self_attn
            if getattr(attn, "fuse_indexer_projection", False):
                continue
            qkv = attn.qkv_proj
            index_proj = getattr(attn.indexer, "index_qk_proj", None)
            if (
                index_proj is not None
                and getattr(qkv, "weight", None) is not None
                and getattr(index_proj, "weight", None) is not None
                and qkv.weight.dtype == torch.bfloat16
                and index_proj.weight.dtype == torch.bfloat16
                and getattr(qkv, "bias", None) is None
                and getattr(index_proj, "bias", None) is None
            ):
                self.qkv_index_weights[index] = torch.cat(
                    (qkv.weight.detach(), index_proj.weight.detach()), dim=0
                ).contiguous()
                if qkv.weight.is_cuda:
                    qkv.weight = None
                    index_proj.weight = None

    def convolutions(self):
        """Return the GDN convolution weights and activation used by this model."""
        conv = self.gdn_layer.linear_attn.conv1d
        return ((conv.weight.squeeze(1), conv.bias, True),)

    def _ensure_ple_state(self, device) -> None:
        import torch

        if not self.ple_layers:
            return
        num_slots = max(1, getattr(self.arena, "num_state_slots", 0))
        if self._ple_state_slots == num_slots and self.ple_conv_state:
            return
        self.ple_conv_state = {}
        self.ple_ngram_context = {}
        for index, ple in self.ple_layers.items():
            self.ple_conv_state[index] = torch.zeros(
                (num_slots, ple.hc_hidden_size, ple.conv_state_len),
                dtype=torch.bfloat16,
                device=device,
            )
            context_len = ple.ple_embedding.ngram_size - 1
            self.ple_ngram_context[index] = torch.full(
                (num_slots + 1, context_len),
                ple.ple_embedding.eos_token_id,
                dtype=torch.int64,
                device=device,
            )
        self._ple_state_slots = num_slots

    def _ensure_qsa_cache(self, device) -> None:
        import torch

        if self.arena is None or not getattr(self.arena, "num_pages", 0):
            return
        num_pages = self.arena.num_pages
        if self._qsa_pages == num_pages and self.qsa_raw_k:
            return
        self.qsa_raw_k = []
        self.qsa_compressed_k = []
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        page_tokens = self.arena.page_tokens
        indexer = self.attention_layer.self_attn.indexer
        head_dim = indexer.index_head_dim
        ratio = indexer.compress_ratio
        if page_tokens % ratio:
            raise ValueError(
                f"page_tokens ({page_tokens}) must divide by "
                f"compress_ratio ({ratio})"
            )
        comp_dtype = (
            torch.float8_e4m3fn if str(device).startswith("cuda") else torch.bfloat16
        )
        num_qsa = len(self.qsa_slots)
        self.qsa_raw_k = [
            torch.zeros(
                (num_pages * page_tokens, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            for _ in range(num_qsa)
        ]
        self.qsa_compressed_k = [
            torch.zeros(
                (num_pages, page_tokens // ratio, head_dim),
                dtype=comp_dtype,
                device=device,
            )
            for _ in range(num_qsa)
        ]
        self._qsa_pages = num_pages

    def _linear(self, x, module):
        bias = getattr(module, "bias", None)
        if x.is_cuda and is_static_fp8(module) and x.dtype != module.weight.dtype:
            from vllm._custom_ops import scaled_fp8_quant

            x_fp8, _ = scaled_fp8_quant(x, module.input_scale)
            return fp8_linear(x_fp8, module, bias)
        if hasattr(module, "quant_method"):
            return module.quant_method.apply(module, x, bias)
        import torch.nn.functional as F

        return F.linear(x, module.weight, bias)

    def _hc_down_and_inject(self, hc, xn):
        if (
            xn.is_cuda
            and xn.shape[0] > 0
            and hasattr(hc, "_down_and_inject")
            and (self._is_blackwell or xn.shape[0] <= _HC_VLLM_SMALL_M_MAX)
        ):
            return hc._down_and_inject(xn)
        streams = _hc_streams(hc)
        if not hc.use_combine:
            lowrank = self._linear(xn, hc.input_mix_weight_down)
            if xn.is_cuda:
                return hc_silu(lowrank, streams), None
            import torch.nn.functional as F

            return F.silu(lowrank.float() / streams).to(xn.dtype), None
        down_inj = self._linear(xn, hc.input_mix_weight_down_block_inject)
        lowrank, injection = down_inj.split(
            [hc.hc_lowrank, streams], dim=-1
        )[:2] if hc.pad_size == 0 else down_inj.split(
            [hc.hc_lowrank, streams, hc.pad_size], dim=-1
        )[:2]
        if xn.is_cuda:
            return hc_silu(lowrank, streams), injection
        import torch.nn.functional as F

        return F.silu(lowrank.float() / streams).to(xn.dtype), injection

    def _hc_up_gate_mix(self, hc, lowrank, xn):
        if (
            xn.is_cuda
            and xn.shape[0] > 0
            and hasattr(hc, "_up_gate_mix")
            and (self._is_blackwell or xn.shape[0] <= _HC_VLLM_SMALL_M_MAX)
        ):
            return hc._up_gate_mix(lowrank, xn)
        streams = _hc_streams(hc)
        if xn.is_cuda:
            w_up = hc.input_mix_weight_up.weight
            if (
                not self._is_blackwell
                and xn.shape[0] >= _HC_TRITON_UP_MIN_ROWS
                and streams == 4
                and w_up.dtype == xn.dtype
                and w_up.shape[1] % 32 == 0
                and w_up.shape[0] % 128 == 0
            ):
                return hc_up_gate_mix_triton(lowrank, xn, w_up, streams)
            gate = self._linear(lowrank, hc.input_mix_weight_up)
            return hc_gate_mix(xn, gate, streams)
        import torch

        gate = torch.sigmoid(self._linear(lowrank, hc.input_mix_weight_up).float())
        mixed = (
            gate.unflatten(-1, (streams, hc.hidden_size))
            * xn.float().unflatten(-1, (streams, hc.hidden_size))
        ).mean(dim=-2)
        return mixed.to(xn.dtype)

    def _hc_mix(self, hc, hidden):
        streams = _hc_streams(hc)
        eps = _hc_eps(hc)
        if hidden.is_cuda:
            xn = grouped_gemma_rmsnorm(
                hidden, hc.hc_norm.weight, eps, streams
            )
        else:
            xn = _gemma_norm_cpu(
                hidden.unflatten(-1, (streams, hc.hidden_size)),
                hc.hc_norm.weight.view(streams, hc.hidden_size),
                eps,
            ).flatten(-2)
        lowrank, injection = self._hc_down_and_inject(hc, xn)
        return hidden, self._hc_up_gate_mix(hc, lowrank, xn), injection

    def _hc_combine(self, hc, hidden, block_output, injection):
        streams = _hc_streams(hc)
        if hidden.is_cuda:
            return hc_combine(hidden, block_output, injection, streams)
        import torch

        if isinstance(block_output, GatedSharedMoEOutput):
            gate = torch.sigmoid(block_output.shared_gate.float())
            block = block_output.routed.float() + gate * block_output.shared.float()
        else:
            block = block_output.float()
        res = hidden.float().unflatten(-1, (streams, hc.hidden_size))
        if injection is not None:
            inj = 2.0 * torch.sigmoid(injection.float() / streams)
            block = block.unsqueeze(-2) * inj.unsqueeze(-1)
        else:
            block = block.unsqueeze(-2)
        return (res + block).flatten(-2).to(hidden.dtype)

    def _hc_combine_and_mix(
        self, hc, hidden, block_output, injection, *, inplace: bool = False
    ):
        streams = _hc_streams(hc)
        eps = _hc_eps(hc)
        if hidden.is_cuda:
            hidden, xn = hc_combine_norm(
                hidden,
                block_output,
                injection,
                hc.hc_norm.weight,
                eps,
                streams,
                inplace=inplace,
                num_warps=4 if self._is_blackwell else 8,
            )
        else:
            hidden = self._hc_combine(hc, hidden, block_output, injection)
            xn = _gemma_norm_cpu(
                hidden.unflatten(-1, (streams, hc.hidden_size)),
                hc.hc_norm.weight.view(streams, hc.hidden_size),
                eps,
            ).flatten(-2)
        lowrank, next_injection = self._hc_down_and_inject(hc, xn)
        return hidden, self._hc_up_gate_mix(hc, lowrank, xn), next_injection

    def _compute_ple_ngram_ids(self, index: int, input_ids, phases):
        import torch

        ple = self.ple_layers[index]
        emb = ple.ple_embedding
        num_tokens = input_ids.shape[0]
        ngram_ids = torch.empty(
            (num_tokens, emb.ngram_heads),
            dtype=torch.int64,
            device=input_ids.device,
        )
        ctx_pool = self.ple_ngram_context[index]
        for phase in phases:
            prior = _update_ngram_context(
                ctx_pool, input_ids, phase, emb.eos_token_id
            )
            if not phase.output:
                continue
            phase_tokens = int(sum(phase.lengths))
            seq_ids = (
                input_ids[:phase_tokens]
                if phase.contiguous_from_zero
                else input_ids.index_select(0, phase.rows)
            )
            if input_ids.is_cuda:
                ids = ple_ngram_ids(
                    seq_ids,
                    phase.cu_seqlens,
                    prior,
                    emb.layer_multipliers,
                    emb.ngram_heads_vocab_sizes,
                    emb.ngram_heads_offsets,
                    emb.eos_token_id,
                    emb.heads_per_ngram,
                )
            else:
                ids = _ple_ngram_ids_cpu(
                    seq_ids,
                    phase.cu_seqlens,
                    prior,
                    emb.layer_multipliers,
                    emb.ngram_heads_vocab_sizes,
                    emb.ngram_heads_offsets,
                    emb.eos_token_id,
                    emb.heads_per_ngram,
                )
            if phase.contiguous_from_zero and phase_tokens == num_tokens:
                ngram_ids = ids
            elif phase.contiguous_from_zero:
                ngram_ids[:phase_tokens].copy_(ids)
            else:
                ngram_ids.index_copy_(0, phase.rows, ids)
        return ngram_ids

    def _start_ple_prefetch(self, input_ids, phases) -> dict:
        import torch

        prefetched = {}
        for index, ple in self.ple_layers.items():
            ngram_ids = self._compute_ple_ngram_ids(index, input_ids, phases)
            table = ple.ple_embedding.ngram_embedding
            uva_weight = getattr(table, "_uva_weight", None)
            if uva_weight is None:
                uva_weight = getattr(table, "uva_weight", None)
            weight_scale = getattr(table, "weight_scale", None)
            if input_ids.is_cuda and uva_weight is not None:
                if self._ple_stream is None:
                    self._ple_stream = torch.cuda.Stream(device=input_ids.device)
                stream = self._ple_stream
                stream.wait_stream(torch.cuda.current_stream())
                ngram_ids.record_stream(stream)
                with torch.cuda.stream(stream):
                    embeddings = ple_lookup_uva(
                        uva_weight,
                        ngram_ids,
                        weight_scale,
                        ple.ple_embedding.head_dim,
                    )
                    done = torch.cuda.Event()
                    done.record(stream)
                prefetched[index] = (embeddings, done)
            else:
                host_weight = getattr(table, "host_weight", None)
                if host_weight is None:
                    host_weight = table.weight
                rows = host_weight[ngram_ids.cpu()].to(
                    device=input_ids.device, dtype=torch.bfloat16
                )
                if weight_scale is not None:
                    rows = rows * weight_scale.to(
                        device=input_ids.device, dtype=torch.bfloat16
                    )
                prefetched[index] = (rows.flatten(-2), None)
        return prefetched

    def _run_ple(self, index: int, hidden, prefetched: dict, phases):
        import torch

        ple = self.ple_layers[index]
        embeddings, done = prefetched.pop(index)
        if done is not None:
            current = torch.cuda.current_stream()
            current.wait_event(done)
            embeddings.record_stream(current)
        kv = self._linear(embeddings, ple.kv_proj)
        key, value = kv.split([ple.hc_hidden_size, ple.hidden_size], dim=-1)
        ple_eps = _norm_eps(ple.norm_key)
        if hidden.is_cuda:
            gated, conv_input = ple_gate(
                key,
                value,
                hidden,
                ple.norm_key.weight,
                ple.norm_query.weight,
                ple.norm_conv.weight,
                ple_eps,
            )
            conv_weight = self._ple_conv_weights.get(index)
            if conv_weight is None:
                conv_weight = ple.conv1d.weight.squeeze(1).contiguous()
                self._ple_conv_weights[index] = conv_weight
            conv_state = self.ple_conv_state[index]
            for phase in phases:
                ple_conv_phase(
                    conv_input,
                    gated,
                    hidden,
                    conv_state,
                    conv_weight,
                    phase,
                    dilation=ple.short_conv_dilation,
                )
            return gated
        gated, conv_input = _ple_gate_cpu(
            key,
            value,
            hidden,
            ple.norm_key.weight,
            ple.norm_query.weight,
            ple.norm_conv.weight,
            ple_eps,
        )
        conv_weight = ple.conv1d.weight.squeeze(1).contiguous()
        conv_state = self.ple_conv_state[index]
        for phase in phases:
            _ple_conv_phase_cpu(
                conv_input,
                gated,
                hidden,
                conv_state,
                conv_weight,
                phase,
                ple.short_conv_dilation,
            )
        return gated

    def _gdn_project(self, index: int, mixer, x):
        fused_w = self.gdn_fused_weights.get(index)
        if fused_w is not None:
            import torch.nn.functional as F

            combined = F.linear(x, fused_w)
            mixed, beta_alpha = combined.split(
                [mixer.conv_dim + mixer.value_dim, 2 * self.spec.gdn_value_heads],
                dim=-1,
            )
        else:
            mixed = self._linear(x, mixer.in_proj_qkvz)
            beta_alpha = self._linear(x, mixer.in_proj_ba)
        qkv, z = mixed.split([mixer.conv_dim, mixer.value_dim], dim=-1)
        b, a = beta_alpha.chunk(2, dim=-1)
        return qkv, z, b, a

    def _supports_fused_gdn(self, mixer) -> bool:
        return (
            mixer.conv1d.bias is None
            and mixer.A_log is not None
            and mixer.dt_bias is not None
            and self.spec.gdn_key_dim == 128
            and hasattr(mixer.norm, "weight")
            and getattr(mixer.norm, "activation", "sigmoid") == "sigmoid"
        )

    def _gdn_mix(self, index: int, mixer, qkv, z, b, a, phases, *, output=None):
        conv_weight = mixer.conv1d.weight
        conv_w2d = conv_weight.view(conv_weight.shape[0], conv_weight.shape[2])
        slot = self.gdn_slots[index]
        if (
            qkv.is_cuda
            and self._supports_fused_gdn(mixer)
            and gdn_prefill_backend() == "flashinfer"
        ):
            active = [phase for phase in phases if phase is not None]
            if active and all(
                (
                    phase.read_slots is None
                    and (phase.write_slots is None or phase.unique_writes)
                )
                or (
                    phase.read_slots is not None
                    and phase.write_slots is None
                )
                or (
                    phase.state_rows is not None
                    and phase.write_slots_i32 is not None
                )
                or (
                    phase.read_slots is not None
                    and phase.write_slots is not None
                    and (phase.same_unique_slots or phase.moves_in_place)
                    and phase.read_slots_i32 is not None
                    and phase.write_slots_i32 is not None
                )
                for phase in active
            ):
                import torch

                rows = qkv.shape[0]
                width = self.spec.gdn_value_heads * self.spec.gdn_value_dim
                covered = sum(phase.rows.numel() for phase in active if phase.output)
                if output is not None:
                    gated = output if covered == rows else output.zero_()
                else:
                    gated = (torch.empty if covered == rows else torch.zeros)(
                        (rows, width), dtype=qkv.dtype, device=qkv.device
                    )
                conv_pool = (
                    self.arena.conv_state[:, slot]
                    if self.arena.conv_state is not None
                    else None
                )
                gdn_pool = (
                    self.arena.gdn_state[:, slot]
                    if self.arena.gdn_state is not None
                    else None
                )
                for phase in active:
                    if (
                        phase.state_rows is not None
                        and phase.write_slots_i32 is not None
                    ):
                        _move_states(self.arena, phase, slot)
                        if len(phase.lengths) <= 128:
                            gdn_decode_fused(
                                qkv,
                                a,
                                b,
                                phase,
                                conv_w2d,
                                conv_pool,
                                mixer.A_log,
                                mixer.dt_bias,
                                gdn_pool,
                                z,
                                mixer.norm.weight,
                                gated,
                                num_k_heads=self.spec.gdn_key_heads,
                                num_v_heads=self.spec.gdn_value_heads,
                                head_k_dim=self.spec.gdn_key_dim,
                                head_v_dim=self.spec.gdn_value_dim,
                                eps=mixer.norm.eps,
                            )
                        else:
                            mixed = gdn_decode_conv_silu(
                                qkv, phase, conv_w2d, conv_pool
                            )
                            span = phase.contiguous_span
                            if phase.contiguous_from_zero and span is not None:
                                a_in = a[: span[1]]
                                b_in = b[: span[1]]
                            elif span is not None:
                                a_in = a[span[0] : span[1]]
                                b_in = b[span[0] : span[1]]
                            else:
                                a_in = a.index_select(0, phase.rows)
                                b_in = b.index_select(0, phase.rows)
                            core = torch.empty(
                                (
                                    len(phase.lengths),
                                    self.spec.gdn_value_heads,
                                    self.spec.gdn_value_dim,
                                ),
                                dtype=qkv.dtype,
                                device=qkv.device,
                            )
                            gdn_decode_step(
                                mixed,
                                a_in,
                                b_in,
                                mixer.A_log,
                                mixer.dt_bias,
                                self.arena.gdn_state_rows[:, slot],
                                phase.state_rows,
                                core,
                                num_key_heads=self.spec.gdn_key_heads,
                                scale=self.spec.gdn_key_dim**-0.5,
                            )
                            if phase.output:
                                row_arg = (
                                    None if phase.contiguous_from_zero else phase.rows
                                )
                                gdn_scatter_gated_norm(
                                    core,
                                    row_arg,
                                    z,
                                    mixer.norm.weight,
                                    mixer.norm.eps,
                                    gated,
                                )
                    elif (
                        phase.read_slots is not None
                        and phase.write_slots is None
                        and phase.output
                        and all(length == 1 for length in phase.lengths)
                    ):
                        gdn_suffix1_readonly(
                            qkv,
                            a,
                            b,
                            phase,
                            conv_w2d,
                            conv_pool,
                            mixer.A_log,
                            mixer.dt_bias,
                            gdn_pool,
                            z,
                            mixer.norm.weight,
                            gated,
                            num_k_heads=self.spec.gdn_key_heads,
                            num_v_heads=self.spec.gdn_value_heads,
                            head_k_dim=self.spec.gdn_key_dim,
                            head_v_dim=self.spec.gdn_value_dim,
                            eps=mixer.norm.eps,
                        )
                    else:
                        conv_read = None
                        if (
                            conv_pool is not None
                            and phase.read_slots is not None
                            and phase.write_slots is not None
                            and not phase.disjoint_rw
                            and max(phase.lengths, default=0) > 32
                        ):
                            conv_read = conv_pool[phase.read_slots].contiguous()
                        q, k, v, g_val, beta_val = gdn_fused_gather_conv_prep(
                            qkv,
                            a,
                            b,
                            phase,
                            conv_w2d,
                            mixer.A_log,
                            mixer.dt_bias,
                            num_k_heads=self.spec.gdn_key_heads,
                            num_v_heads=self.spec.gdn_value_heads,
                            head_k_dim=self.spec.gdn_key_dim,
                            head_v_dim=self.spec.gdn_value_dim,
                            conv_state_pool=conv_pool,
                            conv_read_pool=conv_read,
                        )
                        core = _pool_delta_rule(
                            self.spec,
                            q,
                            k,
                            v,
                            g_val,
                            beta_val,
                            self.arena,
                            phase,
                            slot,
                        )
                        if phase.output:
                            row_arg = None if phase.contiguous_from_zero else phase.rows
                            gdn_scatter_gated_norm(
                                core,
                                row_arg,
                                z,
                                mixer.norm.weight,
                                mixer.norm.eps,
                                gated,
                            )
                return gated
        tensors = {
            "qkv": qkv,
            "b": b,
            "a": a,
            "conv_weight": conv_w2d,
            "conv_bias": mixer.conv1d.bias,
            "A_log": mixer.A_log,
            "dt_bias": mixer.dt_bias,
        }
        core = gdn_core(self.spec, tensors, phases, self.arena, slot)
        if core.is_cuda and hasattr(mixer.norm, "weight"):
            activation = getattr(mixer.norm, "activation", "sigmoid")
            gated = gdn_gated_norm(
                core, z, mixer.norm.weight, mixer.norm.eps, activation=activation
            )
            if output is not None:
                output.copy_(gated)
                return output
            return gated
        rows, heads, width = core.shape
        gated = mixer.norm(core.reshape(-1, width), z.reshape(-1, width)).reshape(
            rows, heads * width
        )
        if output is not None:
            output.copy_(gated)
            return output
        return gated

    def _gdn(self, index: int, mixer, x, phases):
        qkv, z, b, a = self._gdn_project(index, mixer, x)
        gated = self._gdn_mix(index, mixer, qkv, z, b, a, phases)
        return self._linear(gated, mixer.out_proj)

    def _qsa_update_and_select_cpu(
        self,
        index: int,
        attn,
        index_q_raw,
        index_k_raw,
        positions,
        unified,
    ):
        import torch

        slot = self.qsa_slots[index]
        indexer = attn.indexer
        ratio = indexer.compress_ratio
        raw_cache = self.qsa_raw_k[slot]
        comp_cache = self.qsa_compressed_k[slot]
        tail_src, tail_dst = unified.get("tail_src"), unified.get("tail_dst")
        if tail_src is not None and tail_src.numel() > 0:
            valid = tail_dst >= 0
            ts, td = tail_src[valid], tail_dst[valid]
            raw_cache[td] = raw_cache[ts]
            done = (td % ratio) == (ratio - 1)
            if done.any():
                comp_cache.view(-1, indexer.index_head_dim)[
                    td[done] // ratio
                ] = comp_cache.view(-1, indexer.index_head_dim)[ts[done] // ratio]
        src, dst = unified["src"], unified["dst"]
        active = dst >= 0
        src_active, dst_active = src[active], dst[active]
        raw_cache[dst_active] = index_k_raw[src_active]
        positions_1d = positions[0] if positions.ndim == 2 else positions
        comp_flat = comp_cache.view(-1, indexer.index_head_dim)
        eps = indexer.k_layernorm.variance_epsilon
        for s_val, d_val in zip(src_active.tolist(), dst_active.tolist()):
            if d_val % ratio != ratio - 1:
                continue
            base = d_val - (ratio - 1)
            pooled = (
                raw_cache[base:base + ratio].float().mean(dim=0).to(raw_cache.dtype)
            )
            normed = _gemma_norm_cpu(pooled, indexer.k_layernorm.weight, eps).view(
                1, 1, -1
            )
            first_position = positions_1d[s_val:s_val + 1] - (ratio - 1)
            rot = _apply_partial_rope_cpu(attn.rotary_emb, first_position, normed)
            comp_flat[d_val // ratio] = rot.view(-1).to(comp_flat.dtype)

        max_used = int(unified["max_used"])
        if max_used <= indexer.token_topk + ratio - 1:
            return None
        q_normed = _gemma_norm_cpu(
            index_q_raw,
            indexer.q_layernorm.weight,
            indexer.q_layernorm.variance_epsilon,
        )
        q_rot = _apply_partial_rope_cpu(attn.rotary_emb, positions, q_normed).float()
        rows = q_rot.shape[0]
        block_topk = indexer.block_topk
        block_indices = torch.full(
            (rows, block_topk), -1, dtype=torch.int32, device=q_rot.device
        )
        cu_q = unified["cu_q"].tolist()
        table = unified["table"]
        for req in range(len(cu_q) - 1):
            r_start, r_end = cu_q[req], cu_q[req + 1]
            pages = table[req].long()
            seq_keys = comp_cache[pages].reshape(-1, indexer.index_head_dim).float()
            for r in range(r_start, r_end):
                vis = (int(positions_1d[r].item()) + 1) // ratio
                if vis == 0:
                    continue
                dots = torch.einsum("hd,bd->bh", q_rot[r], seq_keys[:vis])
                scores = torch.relu(dots).sum(dim=-1)
                k = min(block_topk, vis)
                top = torch.topk(scores, k, largest=True, sorted=False).indices
                block_indices[r, :k] = top.to(torch.int32)
        return block_indices

    def _qsa_sparse_attention_cpu(
        self, layer_index: int, attn, q3, block_indices, positions, unified, gate
    ):
        import torch

        rows, num_heads, head_dim = q3.shape
        kp, vp = self.arena.paged_kv(layer_index)
        group = num_heads // attn.num_kv_heads
        ratio = attn.indexer.compress_ratio
        positions_1d = positions[0] if positions.ndim == 2 else positions
        cu_q = unified["cu_q"].tolist()
        table = unified["table"]
        out = torch.zeros_like(q3)
        for req in range(len(cu_q) - 1):
            r_start, r_end = cu_q[req], cu_q[req + 1]
            pages = table[req].long()
            keys = kp[pages].reshape(-1, attn.num_kv_heads, head_dim)
            vals = vp[pages].reshape(-1, attn.num_kv_heads, head_dim)
            for r in range(r_start, r_end):
                seq_len = int(positions_1d[r].item()) + 1
                vis = seq_len // ratio
                blocks = block_indices[r]
                blocks = blocks[blocks >= 0].long()
                tokens = []
                for b in blocks.tolist():
                    tokens.extend(range(b * ratio, (b + 1) * ratio))
                tokens.extend(range(vis * ratio, seq_len))
                if not tokens:
                    continue
                sel = torch.tensor(tokens, dtype=torch.long, device=q3.device)
                k_sel = keys.index_select(0, sel).repeat_interleave(group, dim=1)
                v_sel = vals.index_select(0, sel).repeat_interleave(group, dim=1)
                scores = torch.einsum(
                    "hd,khd->hk", q3[r].float(), k_sel.float()
                ) * attn.scaling
                weights = torch.softmax(scores, dim=-1)
                out[r] = torch.einsum("hk,khd->hd", weights, v_sel.float()).to(q3.dtype)
        return (out.reshape(rows, -1) * torch.sigmoid(gate)).to(q3.dtype)

    def _qsa_split_plan(self, unified, budget_limit: int, device):
        import numpy as np
        import torch

        cu_q_host = unified.get("cu_q_host")
        used_host = unified.get("used_host")
        if cu_q_host is None or used_host is None:
            return None
        num_seqs = len(used_host)
        dense_parts, sparse_parts = [], []
        dense_cu, sparse_cu = [0], [0]
        dense_used, dense_seqs, sparse_seqs, sparse_t2r = [], [], [], []
        for req in range(num_seqs):
            q_start = int(cu_q_host[req])
            q_end = int(cu_q_host[req + 1])
            q_len = q_end - q_start
            seen = int(used_host[req])
            start_position = seen - q_len
            dense_len = max(0, min(q_len, budget_limit - start_position))
            if dense_len > 0:
                dense_parts.append(
                    np.arange(q_start, q_start + dense_len, dtype=np.int64)
                )
                dense_cu.append(dense_cu[-1] + dense_len)
                dense_used.append(start_position + dense_len)
                dense_seqs.append(req)
            sparse_len = q_len - dense_len
            if sparse_len > 0:
                sparse_parts.append(
                    np.arange(q_start + dense_len, q_end, dtype=np.int64)
                )
                sparse_cu.append(sparse_cu[-1] + sparse_len)
                sparse_seqs.append(req)
                sparse_t2r.extend([len(sparse_seqs) - 1] * sparse_len)
        if not dense_parts:
            return None
        dense_rows = torch.from_numpy(np.concatenate(dense_parts)).to(device)
        dense_seq_t = torch.tensor(dense_seqs, dtype=torch.long, device=device)
        plan = dict(
            dense_rows=dense_rows,
            dense_cu_q=torch.tensor(dense_cu, dtype=torch.int32, device=device),
            dense_max_q=max(b - a for a, b in zip(dense_cu, dense_cu[1:])),
            dense_used=torch.tensor(dense_used, dtype=torch.int32, device=device),
            dense_max_used=max(dense_used),
            dense_table=unified["table"].index_select(0, dense_seq_t),
            sparse_rows=None,
        )
        if sparse_parts:
            sparse_rows = torch.from_numpy(np.concatenate(sparse_parts)).to(device)
            sparse_seq_t = torch.tensor(sparse_seqs, dtype=torch.long, device=device)
            sparse_cu_cpu = torch.tensor(sparse_cu, dtype=torch.int32)
            sparse_used = [int(used_host[req]) for req in sparse_seqs]
            plan.update(
                sparse_rows=sparse_rows,
                sparse_cu_q=sparse_cu_cpu.to(device),
                sparse_cu_q_cpu=sparse_cu_cpu,
                sparse_max_q=max(b - a for a, b in zip(sparse_cu, sparse_cu[1:])),
                sparse_used=torch.tensor(
                    sparse_used, dtype=torch.int32, device=device
                ),
                sparse_table=unified["table"].index_select(0, sparse_seq_t),
                sparse_token_to_req=torch.tensor(
                    sparse_t2r, dtype=torch.int32, device=device
                ),
            )
        return plan

    def _qsa_sparse_attention_cuda(
        self,
        q3,
        kp,
        vp,
        block_indices,
        positions_1d,
        block_table,
        token_to_req,
        *,
        gate,
        cu_q_cpu,
        seq_lens,
        max_query_len: int,
        max_seq_len: int,
        compress_ratio: int,
        softmax_scale: float,
        meta,
        cache_key: str,
    ):
        if self._is_blackwell and max_query_len > 1:
            from flashinfer.attention.prims_ts import (
                make_q_token_kv_block_sparse_qo_indptr,
            )

            group_size = 16 if max_query_len >= 16 else 8
            key = f"{cache_key}_{group_size}"
            qo_indptr = meta.get(key)
            if qo_indptr is None:
                qo_indptr = make_q_token_kv_block_sparse_qo_indptr(
                    cu_q_cpu,
                    q3.shape[0],
                    group_size=group_size,
                    device="cpu",
                ).to(q3.device, non_blocking=True)
                meta[key] = qo_indptr
            return qsa_flashinfer_primts_prefill(
                q3,
                kp,
                vp,
                block_indices,
                positions_1d,
                block_table,
                token_to_req,
                qo_indptr,
                seq_lens,
                gate=gate,
                compress_ratio=compress_ratio,
                max_seq_len=max_seq_len,
                softmax_scale=softmax_scale,
                workspace_cache=self._qsa_primts_workspace,
                meta=meta,
                group_size=group_size,
            )
        if (
            not self._is_blackwell
            and max_query_len >= 4
            and max_seq_len <= _H100_GROUPED_QSA_MAX_SEQ_LEN
        ):
            return qsa_grouped_sparse_paged_attention(
                q3,
                kp,
                vp,
                block_indices,
                positions_1d,
                block_table,
                cu_q_cpu,
                gate=gate,
                compress_ratio=compress_ratio,
                max_seq_len=max_seq_len,
                softmax_scale=softmax_scale,
                workspace_cache=self._qsa_select_workspace,
                meta=meta,
                cache_key=f"{cache_key}_h100_g8",
                group_size=8,
            )
        return qsa_sparse_paged_attention(
            q3,
            kp,
            vp,
            block_indices,
            positions_1d,
            block_table,
            token_to_req,
            gate=gate,
            compress_ratio=compress_ratio,
            softmax_scale=softmax_scale,
            workspace_cache=self._qsa_select_workspace,
        )

    def _qsa_sparse_cuda(
        self,
        attn,
        q3,
        k3,
        v3,
        gate,
        index_q_raw,
        positions,
        positions_1d,
        comp_cache,
        meta,
        unified,
        max_seq_len: int,
    ):
        import torch

        rows = q3.shape[0]
        indexer = attn.indexer
        budget_limit = indexer.token_topk + indexer.compress_ratio - 1
        self.engine.write_kv(k3, v3, meta)
        kp, vp = self.arena.paged_kv(meta["layer"])
        if "_qsa_split" not in meta:
            meta["_qsa_split"] = self._qsa_split_plan(
                unified, budget_limit, q3.device
            )
        split = meta["_qsa_split"]
        if split is not None:
            out = torch.empty_like(q3)
            dense_rows = split["dense_rows"]
            dense_out = self.engine._paged(
                q3.index_select(0, dense_rows),
                kp,
                vp,
                split["dense_cu_q"],
                split["dense_max_q"],
                split["dense_used"],
                split["dense_max_used"],
                split["dense_table"],
                causal=True,
                softmax_scale=attn.scaling,
            )
            dense_gated = sigmoid_gate(
                dense_out.reshape(dense_rows.numel(), -1).contiguous(),
                gate.index_select(0, dense_rows),
            ).view(dense_rows.numel(), attn.num_heads, attn.head_dim)
            out.index_copy_(0, dense_rows, dense_gated)
            sparse_rows = split["sparse_rows"]
            if sparse_rows is not None:
                sparse_positions = (
                    positions.index_select(1, sparse_rows)
                    if positions.ndim == 2
                    else positions.index_select(0, sparse_rows)
                )
                sparse_positions_1d = positions_1d.index_select(0, sparse_rows)
                q_index = qsa_index_q_norm_rope(
                    index_q_raw.index_select(0, sparse_rows),
                    sparse_positions,
                    indexer.q_layernorm.weight,
                    attn.rotary_emb,
                    indexer.q_layernorm.variance_epsilon,
                    out_dtype=comp_cache.dtype,
                )
                visible = (
                    sparse_positions_1d.to(torch.int32) + 1
                ) // indexer.compress_ratio
                block_indices = qsa_select_blocks(
                    q_index,
                    comp_cache,
                    split["sparse_table"],
                    split["sparse_cu_q"],
                    visible,
                    max_query_len=split["sparse_max_q"],
                    max_seq_len=max_seq_len,
                    block_topk=indexer.block_topk,
                    compress_ratio=indexer.compress_ratio,
                    workspace_cache=self._qsa_select_workspace,
                )
                sparse_out = self._qsa_sparse_attention_cuda(
                    q3.index_select(0, sparse_rows),
                    kp,
                    vp,
                    block_indices,
                    sparse_positions_1d,
                    split["sparse_table"],
                    split["sparse_token_to_req"],
                    gate=gate.index_select(0, sparse_rows),
                    cu_q_cpu=split["sparse_cu_q_cpu"],
                    seq_lens=split["sparse_used"],
                    max_query_len=split["sparse_max_q"],
                    max_seq_len=max_seq_len,
                    compress_ratio=indexer.compress_ratio,
                    softmax_scale=attn.scaling,
                    meta=meta,
                    cache_key="_qsa_split_qo_indptr",
                )
                out.index_copy_(0, sparse_rows, sparse_out)
            meta["layer"] += 1
            return out.reshape(rows, -1)

        q_index = qsa_index_q_norm_rope(
            index_q_raw,
            positions,
            indexer.q_layernorm.weight,
            attn.rotary_emb,
            indexer.q_layernorm.variance_epsilon,
            out_dtype=comp_cache.dtype,
        )
        visible = (positions_1d.to(torch.int32) + 1) // indexer.compress_ratio
        block_indices = qsa_select_blocks(
            q_index,
            comp_cache,
            unified["table"],
            unified["cu_q"],
            visible,
            max_query_len=int(unified["max_q"]),
            max_seq_len=max_seq_len,
            block_topk=indexer.block_topk,
            compress_ratio=indexer.compress_ratio,
            workspace_cache=self._qsa_select_workspace,
        )
        cu_q = unified["cu_q"]
        token_to_req = meta.get("_qsa_token_to_req")
        if token_to_req is None:
            lengths = cu_q[1:] - cu_q[:-1]
            token_to_req = torch.repeat_interleave(
                torch.arange(
                    lengths.numel(), dtype=torch.int32, device=q3.device
                ),
                lengths,
            )
            meta["_qsa_token_to_req"] = token_to_req
        cu_q_host = unified.get("cu_q_host")
        cu_q_cpu = (
            torch.as_tensor(cu_q_host, dtype=torch.int32)
            if cu_q_host is not None
            else cu_q.cpu()
        )
        gated = self._qsa_sparse_attention_cuda(
            q3,
            kp,
            vp,
            block_indices,
            positions_1d,
            unified["table"],
            token_to_req,
            gate=gate,
            cu_q_cpu=cu_q_cpu,
            seq_lens=unified["used"],
            max_query_len=int(unified["max_q"]),
            max_seq_len=max_seq_len,
            compress_ratio=indexer.compress_ratio,
            softmax_scale=attn.scaling,
            meta=meta,
            cache_key="_qsa_full_qo_indptr",
        ).reshape(rows, -1)
        meta["layer"] += 1
        return gated

    def _qsa_project(self, index: int, attn, x, positions, *, targets=None):
        rows = x.shape[0]
        indexer = attn.indexer
        index_heads = _indexer_heads(indexer)
        qkv_width = attn.q_size * 2 + attn.kv_size * 2
        index_width = (
            index_heads + indexer.index_kv_heads
        ) * indexer.index_head_dim
        fused_w = self.qkv_index_weights.get(index)
        if fused_w is not None:
            import torch.nn.functional as F

            combined = F.linear(x, fused_w)
            qkv, index_qk = combined.split([qkv_width, index_width], dim=-1)
        elif getattr(attn, "fuse_indexer_projection", False):
            combined = self._linear(x, attn.qkv_proj)
            qkv, index_qk = combined.split([qkv_width, index_width], dim=-1)
        else:
            qkv = self._linear(x, attn.qkv_proj)
            index_qk = self._linear(x, indexer.index_qk_proj)
        if (
            qkv.is_cuda
            and hasattr(attn.rotary_emb, "cos_sin_cache")
            and getattr(attn.rotary_emb, "is_neox_style", True)
        ):
            q, k, v, gate = qkv_gemma_norm_rope_gate(
                qkv, positions, attn, **(targets or {})
            )
        else:
            q_gate, k, v = qkv.split(
                [attn.q_size * 2, attn.kv_size, attn.kv_size], dim=-1
            )
            q, gate = q_gate.view(rows, attn.num_heads, -1).chunk(2, dim=-1)
            q = attn.q_norm(q.reshape(rows, attn.num_heads, attn.head_dim))
            k = attn.k_norm(k.reshape(rows, attn.num_kv_heads, attn.head_dim))
            q, k = attn.rotary_emb(
                positions, q.reshape(rows, -1), k.reshape(rows, -1)
            )
            v = v.contiguous()
            gate = gate.reshape(rows, -1)
            if targets:
                targets["q_out"].copy_(q)
                targets["k_out"].copy_(k)
                targets["v_out"].copy_(v)
                targets["gate_out"].copy_(gate)
                q, k, v, gate = (
                    targets["q_out"],
                    targets["k_out"],
                    targets["v_out"],
                    targets["gate_out"],
                )
        return q, k, v, gate, index_qk

    def _qsa_mix(
        self,
        index: int,
        attn,
        q,
        k,
        v,
        gate,
        index_qk,
        positions,
        chunk,
        *,
        output=None,
    ):
        import torch

        rows = q.shape[0]
        indexer = attn.indexer
        q3 = q.view(rows, attn.num_heads, attn.head_dim)
        k3 = k.view(rows, attn.num_kv_heads, attn.head_dim)
        v3 = v.view(rows, attn.num_kv_heads, attn.head_dim)
        meta = chunk.meta
        unified = meta.get("unified")
        if unified is None or not self.qsa_raw_k:
            out = self.engine.attention_unified(
                q3, k3, v3, meta, softmax_scale=attn.scaling
            )
            gated = (
                sigmoid_gate(out.contiguous(), gate)
                if out.is_cuda
                else (out * torch.sigmoid(gate)).to(out.dtype)
            )
            if output is not None:
                output.copy_(gated)
                return output
            return gated

        index_heads = _indexer_heads(indexer)
        index_q_raw, index_k_raw = index_qk.split(
            [
                index_heads * indexer.index_head_dim,
                indexer.index_kv_heads * indexer.index_head_dim,
            ],
            dim=-1,
        )
        index_q_raw = index_q_raw.view(
            rows, index_heads, indexer.index_head_dim
        )
        slot = self.qsa_slots[index]
        if q3.is_cuda:
            raw_cache = self.qsa_raw_k[slot]
            comp_cache = self.qsa_compressed_k[slot]
            qsa_update_indexer_cache(
                index_k_raw,
                positions,
                raw_cache,
                comp_cache.view(-1, indexer.index_head_dim),
                unified["src"],
                unified["dst"],
                unified.get("tail_src"),
                unified.get("tail_dst"),
                indexer.k_layernorm.weight,
                attn.rotary_emb,
                indexer.k_layernorm.variance_epsilon,
                compress_ratio=indexer.compress_ratio,
            )
            max_used = int(unified["max_used"])
            if max_used <= indexer.token_topk + indexer.compress_ratio - 1:
                out = self.engine.attention_unified(
                    q3, k3, v3, meta, softmax_scale=attn.scaling
                )
                gated = sigmoid_gate(out.contiguous(), gate)
            else:
                gated = self._qsa_sparse_cuda(
                    attn,
                    q3,
                    k3,
                    v3,
                    gate,
                    index_q_raw,
                    positions,
                    chunk.positions,
                    comp_cache,
                    meta,
                    unified,
                    max_used,
                )
            if output is not None:
                output.copy_(gated)
                return output
            return gated

        block_indices = self._qsa_update_and_select_cpu(
            index, attn, index_q_raw, index_k_raw, positions, unified
        )
        if block_indices is None:
            out = self.engine.attention_unified(
                q3, k3, v3, meta, softmax_scale=attn.scaling
            )
            gated = (out * torch.sigmoid(gate)).to(out.dtype)
        else:
            self.engine.write_kv(k3, v3, meta)
            gated = self._qsa_sparse_attention_cpu(
                meta["layer"], attn, q3, block_indices, chunk.positions, unified, gate
            )
            meta["layer"] += 1
        if output is not None:
            output.copy_(gated)
            return output
        return gated

    def _qsa(self, index: int, attn, x, positions, chunk):
        q, k, v, gate, index_qk = self._qsa_project(index, attn, x, positions)
        gated = self._qsa_mix(index, attn, q, k, v, gate, index_qk, positions, chunk)
        return self._linear(gated, attn.o_proj)

    def _run_shared_expert(self, index: int, mlp, x):
        fused = self.shared_fused_weights.get(index)
        if fused is not None:
            import torch.nn.functional as F

            weight, gu_rows = fused
            combined = F.linear(x, weight)
            gate_up = combined[:, :gu_rows]
            shared_gate = combined[:, gu_rows:gu_rows + 1]
            act = silu_mul(gate_up)
            shared = self._linear(act, mlp.shared_expert.down_proj)
            return shared, shared_gate
        gate_up = self._linear(x, mlp.shared_expert.gate_up_proj)
        act = (
            silu_mul(gate_up)
            if gate_up.is_cuda
            else mlp.shared_expert.act_fn(gate_up)
        )
        shared = self._linear(act, mlp.shared_expert.down_proj)
        shared_gate = self._linear(x, mlp.shared_expert_gate)
        return shared, shared_gate

    def _moe(self, index: int, mlp, x):
        if hasattr(mlp, "shared_expert") and mlp.shared_expert is not None:
            if (
                x.is_cuda
                and self._is_blackwell
                and x.shape[0] >= _B200_SHARED_OVERLAP_MIN_ROWS
            ):
                import torch

                if self._shared_stream is None:
                    self._shared_stream = torch.cuda.Stream(device=x.device)
                    self._shared_events = (torch.cuda.Event(), torch.cuda.Event())
                main = torch.cuda.current_stream(x.device)
                ready_in, ready_out = self._shared_events
                ready_in.record(main)
                with torch.cuda.stream(self._shared_stream):
                    ready_in.wait(self._shared_stream)
                    x.record_stream(self._shared_stream)
                    shared, shared_gate = self._run_shared_expert(index, mlp, x)
                    ready_out.record(self._shared_stream)
                routed = mlp.experts(hidden_states=x, router_logits=x)
                ready_out.wait(main)
                shared.record_stream(main)
                shared_gate.record_stream(main)
                return GatedSharedMoEOutput(routed, shared, shared_gate)
            shared, shared_gate = self._run_shared_expert(index, mlp, x)
            routed = mlp.experts(hidden_states=x, router_logits=x)
            return GatedSharedMoEOutput(routed, shared, shared_gate)
        return mlp(x)

    def forward_context(self, num_tokens):
        """Enter vLLM's config and MoE forward context."""
        stack = ExitStack()
        if self.vllm_config is not None:
            from vllm.config import set_current_vllm_config

            stack.enter_context(set_current_vllm_config(self.vllm_config))
        if self.spec.experts and self.vllm_config is not None:
            import torch
            from vllm.forward_context import set_forward_context

            stack.enter_context(
                set_forward_context(None, self.vllm_config, num_tokens=num_tokens)
            )
            stack.enter_context(torch.cuda.stream(torch.cuda.current_stream()))
        return stack

    def forward_chunk(self, chunk):
        with self.forward_context(chunk.input_ids.shape[0]):
            return self._forward_qwen4(chunk)

    def _forward_qwen4(self, chunk):
        import torch

        phases = chunk.meta.get("gdn")
        if phases is None:
            raise ValueError(
                "a Qwen4 chunk needs its Gated DeltaNet phases; the "
                "arena has no checkpoint slots"
            )
        device = chunk.input_ids.device
        self._ensure_ple_state(device)
        self._ensure_qsa_cache(device)
        prefetched = self._start_ple_prefetch(chunk.input_ids, phases)
        if self.images:
            embed = self.images.embed(torch, self.visual, chunk, self.embed)
        else:
            embed = self.embed(chunk.input_ids)
        hidden = torch.cat([embed] * self.num_streams, dim=-1)
        rotary = getattr(chunk, "rotary", None)
        positions = chunk.positions if rotary is None else rotary
        block_output = None
        injection = None
        for index, layer in enumerate(self.layers):
            attn_hc = layer.attn_hyper_connection
            if index in self.ple_layers:
                if block_output is not None:
                    hidden = self._hc_combine(
                        attn_hc, hidden, block_output, injection
                    )
                    block_output = None
                    injection = None
                hidden = self._run_ple(index, hidden, prefetched, phases)
            if block_output is not None:
                hidden, x, injection = self._hc_combine_and_mix(
                    attn_hc, hidden, block_output, injection, inplace=True
                )
            else:
                hidden, x, injection = self._hc_mix(attn_hc, hidden)
            chunk.meta["layer"] = index
            if hasattr(layer, "linear_attn"):
                attn_out = self._gdn(index, layer.linear_attn, x, phases)
            else:
                attn_out = self._qsa(index, layer.self_attn, x, positions, chunk)
            hidden, x, injection = self._hc_combine_and_mix(
                layer.mlp_hyper_connection,
                hidden,
                attn_out,
                injection,
                inplace=True,
            )
            block_output = self._moe(index, layer.mlp, x)
        final = chunk.final_indices
        final_hidden = hidden.index_select(0, final)
        final_block = _select_final_block(block_output, final)
        final_inj = None if injection is None else injection.index_select(0, final)
        _, sample_hidden, _ = self._hc_combine_and_mix(
            self.final_mixer, final_hidden, final_block, final_inj
        )
        return sample_hidden

    def prepare_graph_chunk(self, chunk) -> None:
        """Prepare PLE/QSA state and launch PLE UVA prefetch before graph replay."""
        phases = chunk.meta.get("gdn")
        if phases is None:
            raise ValueError(
                "a Qwen4 chunk needs its Gated DeltaNet phases; the "
                "arena has no checkpoint slots"
            )
        device = chunk.input_ids.device
        self._ensure_ple_state(device)
        self._ensure_qsa_cache(device)
        self._graph_ple_prefetched = self._start_ple_prefetch(chunk.input_ids, phases)

    def boundary(self, num_tokens, device) -> dict:
        """Row-major tensors passed between captured pieces and eager mixers."""
        import torch

        spec = self.spec
        attn = self.attention_layer.self_attn
        indexer = attn.indexer
        gdn = self.gdn_layer.linear_attn
        q_width = attn.q_size
        kv_width = attn.kv_size
        index_width = (
            _indexer_heads(indexer) + indexer.index_kv_heads
        ) * indexer.index_head_dim
        value_width = gdn.value_dim
        hidden = torch.zeros(
            (num_tokens, self.num_streams * spec.hidden),
            dtype=torch.bfloat16,
            device=device,
        )
        injection = torch.zeros(
            (num_tokens, self.num_streams), dtype=torch.bfloat16, device=device
        )
        (gdn_gated,), (qsa_gated,) = overlaid_rows(
            torch, num_tokens, device, [value_width], [q_width]
        )
        (qkv, z, b, a), (q, k, v, gate, index_qk) = overlaid_rows(
            torch,
            num_tokens,
            device,
            [
                gdn.conv_dim,
                value_width,
                spec.gdn_value_heads,
                spec.gdn_value_heads,
            ],
            [q_width, kv_width, kv_width, q_width, index_width],
        )
        return dict(
            hidden=hidden,
            injection=injection,
            gdn_gated=gdn_gated,
            qsa_gated=qsa_gated,
            qkv=qkv,
            z=z,
            b=b,
            a=a,
            q=q,
            k=k,
            v=v,
            gate=gate,
            index_qk=index_qk,
        )

    def _project_mixer_into(self, index: int, layer, x, buffers) -> None:
        if hasattr(layer, "linear_attn"):
            qkv, z, b, a = self._gdn_project(index, layer.linear_attn, x)
            buffers.qkv.copy_(qkv)
            buffers.z.copy_(z)
            buffers.b.copy_(b)
            buffers.a.copy_(a)
            return
        targets = dict(
            q_out=buffers.q,
            k_out=buffers.k,
            v_out=buffers.v,
            gate_out=buffers.gate,
        )
        _, _, _, _, index_qk = self._qsa_project(
            index, layer.self_attn, x, buffers.positions, targets=targets
        )
        buffers.index_qk.copy_(index_qk)
        buffers.write_kv(self.engine, buffers.k, buffers.v, index)

    def piece(self, index, buffers) -> None:
        """Captured dense/HC/MoE work before layer index's token mixer."""
        import torch

        if index == 0:
            embed = self.embed(buffers.ids)
            buffers.hidden.copy_(torch.cat([embed] * self.num_streams, dim=-1))
            layer = self.layers[0]
            if 0 in self.ple_layers:
                return
            _, x, inj = self._hc_mix(layer.attn_hyper_connection, buffers.hidden)
            buffers.injection.copy_(inj)
            self._project_mixer_into(0, layer, x, buffers)
            return

        prev_index = index - 1
        prev_layer = self.layers[prev_index]
        if hasattr(prev_layer, "linear_attn"):
            attn_out = self._linear(buffers.gdn_gated, prev_layer.linear_attn.out_proj)
        else:
            attn_out = self._linear(buffers.qsa_gated, prev_layer.self_attn.o_proj)
        hidden, x, inj = self._hc_combine_and_mix(
            prev_layer.mlp_hyper_connection,
            buffers.hidden,
            attn_out,
            buffers.injection,
            inplace=True,
        )
        block_output = self._moe(prev_index, prev_layer.mlp, x)
        if index == len(self.layers):
            _, sample_hidden, _ = self._hc_combine_and_mix(
                self.final_mixer, hidden, block_output, inj
            )
            buffers.output.copy_(sample_hidden)
            return

        layer = self.layers[index]
        if index in self.ple_layers:
            combined = self._hc_combine(
                layer.attn_hyper_connection, hidden, block_output, inj
            )
            if combined is not buffers.hidden:
                buffers.hidden.copy_(combined)
            return
        hidden, x, inj = self._hc_combine_and_mix(
            layer.attn_hyper_connection, hidden, block_output, inj, inplace=True
        )
        if hidden is not buffers.hidden:
            buffers.hidden.copy_(hidden)
        buffers.injection.copy_(inj)
        self._project_mixer_into(index, layer, x, buffers)

    def mixer(self, index, buffers, chunk) -> None:
        """Run layer index's PLE/GDN/QSA mixer eagerly over real rows."""
        n = chunk.tokens
        layer = self.layers[index]
        phases = chunk.meta["gdn"]
        rotary = getattr(chunk, "rotary", None)
        positions = chunk.positions if rotary is None else rotary
        if index in self.ple_layers:
            ple_hidden = self._run_ple(
                index, buffers.hidden[:n], self._graph_ple_prefetched, phases
            )
            buffers.hidden[:n].copy_(ple_hidden)
            _, x, inj = self._hc_mix(layer.attn_hyper_connection, buffers.hidden[:n])
            buffers.injection[:n].copy_(inj)
            if hasattr(layer, "linear_attn"):
                qkv, z, b, a = self._gdn_project(index, layer.linear_attn, x)
                self._gdn_mix(
                    index,
                    layer.linear_attn,
                    qkv,
                    z,
                    b,
                    a,
                    phases,
                    output=buffers.gdn_gated[:n],
                )
            else:
                q, k, v, gate, index_qk = self._qsa_project(
                    index, layer.self_attn, x, positions
                )
                prev_written = chunk.meta.get("kv_written")
                chunk.meta["kv_written"] = False
                try:
                    self._qsa_mix(
                        index,
                        layer.self_attn,
                        q,
                        k,
                        v,
                        gate,
                        index_qk,
                        positions,
                        chunk,
                        output=buffers.qsa_gated[:n],
                    )
                finally:
                    chunk.meta["kv_written"] = prev_written
            return
        if hasattr(layer, "linear_attn"):
            self._gdn_mix(
                index,
                layer.linear_attn,
                buffers.qkv[:n],
                buffers.z[:n],
                buffers.b[:n],
                buffers.a[:n],
                phases,
                output=buffers.gdn_gated[:n],
            )
        else:
            self._qsa_mix(
                index,
                layer.self_attn,
                buffers.q[:n],
                buffers.k[:n],
                buffers.v[:n],
                buffers.gate[:n],
                buffers.index_qk[:n],
                positions,
                chunk,
                output=buffers.qsa_gated[:n],
            )

    def invalidate_decode_graphs(self) -> None:
        """Release decode buffers, QSA/PLE caches, and workspaces on arena resize."""
        if self._ple_stream is not None:
            self._ple_stream.synchronize()
        if self._shared_stream is not None:
            self._shared_stream.synchronize()
        self._decode_buffers = None
        self.qsa_raw_k = []
        self.qsa_compressed_k = []
        self._qsa_pages = -1
        self.ple_conv_state = {}
        self.ple_ngram_context = {}
        self._ple_state_slots = -1
        self._graph_ple_prefetched = {}
        self._qsa_select_workspace.clear()
        self._qsa_primts_workspace.clear()

    def _can_use_decode_graph(self, chunk):
        graphs = self.piecewise_graphs
        if (
            self.forward_hook is not None
            or graphs is None
            or not graphs.enabled
            or not graphs.graphs
            or graphs.pool is None
            or self.arena is None
            or self.arena.k is None
            or self.arena.gdn_state is None
            or self.arena.conv_state is None
            or graphs.storage is not self.arena.k
            or not chunk.input_ids.is_cuda
            or not 0 < chunk.tokens <= _DECODE_GRAPH_BUCKETS[-1]
            or chunk.meta.get("canvas") is not None
            or chunk.meta.get("shared") is not None
            or chunk.positions.ndim != 1
            or getattr(chunk, "rotary", None) is not None
        ):
            return None
        unified = chunk.meta.get("unified")
        if (
            unified is None
            or int(unified["max_q"]) != 1
            or not unified.get("causal", True)
        ):
            return None
        tail_src = unified.get("tail_src")
        if tail_src is not None and tail_src.numel() > 0:
            return None
        if unified["src"].numel() != chunk.tokens:
            return None
        phases = chunk.meta.get("gdn")
        if not phases:
            return None
        active = [phase for phase in phases if phase is not None]
        if len(active) != 1:
            return None
        phase = active[0]
        if (
            phase.state_rows is None
            or phase.write_slots_i32 is None
            or not phase.contiguous_from_zero
            or not phase.output
            or phase.copy_reads is not None
            or not phase.same_unique_slots
            or len(phase.lengths) != chunk.tokens
        ):
            return None
        table = unified["table"]
        if table.shape[0] != chunk.tokens:
            return None
        if table.shape[1] > _DECODE_GRAPH_TABLE_WIDTHS[-1]:
            return None
        if not all(
            self._supports_fused_gdn(self.layers[index].linear_attn)
            for index in self.gdn_slots
        ):
            return None
        for ple in self.ple_layers.values():
            tbl = ple.ple_embedding.ngram_embedding
            if (
                getattr(tbl, "_uva_weight", None) is None
                and getattr(tbl, "uva_weight", None) is None
            ):
                return None
        return unified, phase

    def _decode_buffer_spec(self, device) -> dict:
        import torch

        from quail.backends.quail.executor.attention import (
            _SPLITKV_MAX_SPLITS,
            supports_splitkv_decode,
        )
        from quail.backends.quail.executor.models.qwen4_kernels import (
            _MAX_INDEXER_LOGITS_BYTES,
            _TOPK_WORKSPACE_BYTES,
            _qsa_split_config,
        )

        max_bucket = _DECODE_GRAPH_BUCKETS[-1]
        max_table_width = _DECODE_GRAPH_TABLE_WIDTHS[-1]
        attn = self.attention_layer.self_attn
        indexer = attn.indexer
        page_blocks = self.arena.page_tokens // indexer.compress_ratio
        max_columns = max_table_width * page_blocks
        logits_elems = max(
            max_columns,
            min(max_bucket * max_columns, _MAX_INDEXER_LOGITS_BYTES // 4),
        )
        max_row_splits = max(
            bucket
            * _qsa_split_config(
                bucket * attn.num_kv_heads, (indexer.block_topk + 7) // 8
            )[1]
            for bucket in _DECODE_GRAPH_BUCKETS
        )
        splitk_po_elems = max_row_splits * attn.num_heads * attn.head_dim
        splitk_pl_elems = max_row_splits * attn.num_heads
        splitkv_q = 0
        if supports_splitkv_decode(
            self.engine.fa_version,
            attn.head_dim,
            self.arena.page_tokens,
            attn.num_heads,
            attn.num_kv_heads,
            causal=True,
            max_q=1,
            dtype=torch.bfloat16,
        ):
            dev_index = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
            num_sms = int(
                torch.cuda.get_device_properties(dev_index).multi_processor_count
            )
            splitkv_q = max(
                (
                    bucket
                    for bucket in _DECODE_GRAPH_BUCKETS
                    if 4 * num_sms > bucket * attn.num_kv_heads
                ),
                default=0,
            )
        group = attn.num_heads // attn.num_kv_heads
        splitkv_bytes = (
            splitkv_q
            * attn.num_kv_heads
            * _SPLITKV_MAX_SPLITS
            * group
            * (attn.head_dim + 1)
            * 4
        )
        total_bytes = (
            max_bucket * (7 * 8 + 4 * 4 + self.spec.hidden * 2)
            + (max_bucket + 1) * 4
            + max_bucket * max_table_width * 4
            + (logits_elems + splitk_po_elems + splitk_pl_elems) * 4
            + _TOPK_WORKSPACE_BYTES
            + splitkv_bytes
        )
        return dict(
            max_bucket=max_bucket,
            max_table_width=max_table_width,
            logits_elems=logits_elems,
            topk_bytes=_TOPK_WORKSPACE_BYTES,
            splitk_po_elems=splitk_po_elems,
            splitk_pl_elems=splitk_pl_elems,
            splitkv_q=splitkv_q,
            splitkv_max_splits=_SPLITKV_MAX_SPLITS,
            total_bytes=total_bytes,
        )

    def _ensure_decode_buffers(self, device, buffer_spec: dict) -> dict:
        import torch

        ensure_gvr2_initialized(device)
        if self._decode_buffers is not None:
            return self._decode_buffers
        max_bucket = buffer_spec["max_bucket"]
        max_table_width = buffer_spec["max_table_width"]
        num_slots = self._ple_state_slots
        attn = self.attention_layer.self_attn
        ws = {
            "logits_buf": torch.empty(
                (buffer_spec["logits_elems"],), dtype=torch.float32, device=device
            ),
            "topk_ws": torch.empty(
                (buffer_spec["topk_bytes"],), dtype=torch.uint8, device=device
            ),
            "splitk_po": torch.empty(
                (buffer_spec["splitk_po_elems"],), dtype=torch.float32, device=device
            ),
            "splitk_pl": torch.empty(
                (buffer_spec["splitk_pl_elems"],), dtype=torch.float32, device=device
            ),
        }
        splitkv_ws = {}
        splitkv_q = buffer_spec["splitkv_q"]
        if splitkv_q > 0:
            group = attn.num_heads // attn.num_kv_heads
            max_splits = buffer_spec["splitkv_max_splits"]
            buf_key = (device, attn.num_kv_heads, group, attn.head_dim)
            splitkv_ws[buf_key] = (
                torch.empty(
                    (splitkv_q, attn.num_kv_heads, max_splits, group, attn.head_dim),
                    dtype=torch.float32,
                    device=device,
                ),
                torch.empty(
                    (splitkv_q, attn.num_kv_heads, max_splits, group),
                    dtype=torch.float32,
                    device=device,
                ),
            )
        self._decode_buffers = dict(
            ids=torch.zeros(max_bucket, dtype=torch.int64, device=device),
            positions=torch.zeros(max_bucket, dtype=torch.int64, device=device),
            write_slots=torch.full(
                (max_bucket,), -1, dtype=torch.int64, device=device
            ),
            write_slots_i32=torch.full(
                (max_bucket,), -1, dtype=torch.int32, device=device
            ),
            write_slots_safe=torch.full(
                (max_bucket,), num_slots, dtype=torch.int64, device=device
            ),
            state_rows=torch.zeros(max_bucket, dtype=torch.int64, device=device),
            cu_q=torch.arange(max_bucket + 1, dtype=torch.int32, device=device),
            token_to_req=torch.full(
                (max_bucket,), -1, dtype=torch.int32, device=device
            ),
            visible=torch.zeros(max_bucket, dtype=torch.int32, device=device),
            kv_src=torch.zeros(max_bucket, dtype=torch.int64, device=device),
            kv_dst=torch.full((max_bucket,), -1, dtype=torch.int64, device=device),
            used=torch.zeros(max_bucket, dtype=torch.int32, device=device),
            table_flat=torch.zeros(
                max_bucket * max_table_width, dtype=torch.int32, device=device
            ),
            output=torch.empty(
                (max_bucket, self.spec.hidden), dtype=torch.bfloat16, device=device
            ),
            ws=ws,
            splitkv_ws=splitkv_ws,
        )
        return self._decode_buffers

    def _decode_graph_state(self, buf: dict, key: tuple) -> dict:
        bucket, sparse, table_width = key
        page_tokens = self.arena.page_tokens
        indexer = self.attention_layer.self_attn.indexer
        max_used_dense = min(
            table_width * page_tokens,
            indexer.token_topk + indexer.compress_ratio - 1,
        )
        table = buf["table_flat"][: bucket * table_width].view(bucket, table_width)
        cu_q = buf["cu_q"][: bucket + 1]
        kv_meta = dict(
            layer=0,
            kv_written=True,
            unified=dict(
                src=buf["kv_src"][:bucket],
                dst=buf["kv_dst"][:bucket],
                tail_src=None,
                tail_dst=None,
                cu_q=cu_q,
                max_q=1,
                used=buf["used"][:bucket],
                max_used=max_used_dense,
                table=table,
                causal=True,
            ),
        )
        return dict(
            bucket=bucket,
            sparse=sparse,
            table_width=table_width,
            ids=buf["ids"][:bucket],
            positions=buf["positions"][:bucket],
            write_slots=buf["write_slots"][:bucket],
            write_slots_i32=buf["write_slots_i32"][:bucket],
            write_slots_safe=buf["write_slots_safe"][:bucket],
            state_rows=buf["state_rows"][:bucket],
            cu_q=cu_q,
            token_to_req=buf["token_to_req"][:bucket],
            visible=buf["visible"][:bucket],
            kv_meta=kv_meta,
            ws=buf["ws"],
            splitkv_ws=buf["splitkv_ws"],
            output=buf["output"][:bucket],
        )

    def _mask_decode_state(self, state: dict) -> None:
        state["ids"].zero_()
        state["positions"].zero_()
        state["write_slots"].fill_(-1)
        state["write_slots_i32"].fill_(-1)
        state["write_slots_safe"].fill_(self._ple_state_slots)
        state["state_rows"].zero_()
        state["token_to_req"].fill_(-1)
        state["visible"].zero_()
        u_meta = state["kv_meta"]["unified"]
        u_meta["src"].zero_()
        u_meta["dst"].fill_(-1)
        u_meta["used"].zero_()
        u_meta["table"].zero_()

    def _run_decode_graph_body(self, state) -> None:
        import torch

        from quail.backends.quail.executor.gdn import GdnPhase

        bucket = state["bucket"]
        sparse = state["sparse"]
        table_width = state["table_width"]
        ids = state["ids"]
        positions = state["positions"]
        write_slots = state["write_slots"]
        write_slots_safe = state["write_slots_safe"]
        state_rows = state["state_rows"]
        cu_q = state["cu_q"]
        token_to_req = state["token_to_req"]
        visible = state["visible"]
        kv_meta = state["kv_meta"]
        ws = state["ws"]
        splitkv_ws = state["splitkv_ws"]
        decode_phase = GdnPhase(
            rows=None,
            cu_seqlens=cu_q,
            lengths=(1,) * bucket,
            read_slots=write_slots,
            write_slots=write_slots,
            output=True,
            contiguous_from_zero=True,
            contiguous_span=(0, bucket),
            state_rows=state_rows,
            write_slots_i32=state["write_slots_i32"],
            same_unique_slots=True,
        )
        embed = self.embed(ids)
        hidden = torch.cat([embed] * self.num_streams, dim=-1)
        pending_output = None
        pending_injection = None
        page_tokens = self.arena.page_tokens
        max_seq_len = table_width * page_tokens
        for index, layer in enumerate(self.layers):
            if index in self.ple_layers:
                if pending_output is not None:
                    hidden = self._hc_combine(
                        layer.attn_hyper_connection,
                        hidden,
                        pending_output,
                        pending_injection,
                    )
                ple = self.ple_layers[index]
                emb = ple.ple_embedding
                ctx_pool = self.ple_ngram_context[index]
                prior = ctx_pool.index_select(0, write_slots_safe)
                new_ctx = torch.cat([prior[:, 1:], ids.unsqueeze(1)], dim=1)
                ctx_pool.index_copy_(0, write_slots_safe, new_ctx)
                ngram_ids = ple_ngram_ids(
                    ids,
                    cu_q,
                    prior,
                    emb.layer_multipliers,
                    emb.ngram_heads_vocab_sizes,
                    emb.ngram_heads_offsets,
                    emb.eos_token_id,
                    emb.heads_per_ngram,
                )
                tbl = emb.ngram_embedding
                uva_weight = getattr(tbl, "_uva_weight", None)
                if uva_weight is None:
                    uva_weight = getattr(tbl, "uva_weight", None)
                embeddings = ple_lookup_uva(
                    uva_weight,
                    ngram_ids,
                    getattr(tbl, "weight_scale", None),
                    emb.head_dim,
                )
                kv = self._linear(embeddings, ple.kv_proj)
                key, value = kv.split([ple.hc_hidden_size, ple.hidden_size], dim=-1)
                gated_ple, conv_in = ple_gate(
                    key,
                    value,
                    hidden,
                    ple.norm_key.weight,
                    ple.norm_query.weight,
                    ple.norm_conv.weight,
                    _norm_eps(ple.norm_key),
                )
                conv_w = self._ple_conv_weights.get(index)
                if conv_w is None:
                    conv_w = ple.conv1d.weight.squeeze(1).contiguous()
                    self._ple_conv_weights[index] = conv_w
                ple_conv_phase(
                    conv_in,
                    gated_ple,
                    hidden,
                    self.ple_conv_state[index],
                    conv_w,
                    decode_phase,
                    dilation=ple.short_conv_dilation,
                )
                hidden = gated_ple
                hidden, x, inj = self._hc_mix(layer.attn_hyper_connection, hidden)
            elif pending_output is None:
                hidden, x, inj = self._hc_mix(layer.attn_hyper_connection, hidden)
            else:
                hidden, x, inj = self._hc_combine_and_mix(
                    layer.attn_hyper_connection,
                    hidden,
                    pending_output,
                    pending_injection,
                    inplace=True,
                )
            if hasattr(layer, "linear_attn"):
                mixer = layer.linear_attn
                qkv, z, b, a = self._gdn_project(index, mixer, x)
                slot = self.gdn_slots[index]
                conv_w2d = mixer.conv1d.weight.view(
                    mixer.conv1d.weight.shape[0], mixer.conv1d.weight.shape[2]
                )
                conv_pool = self.arena.conv_state[:, slot]
                gdn_pool = self.arena.gdn_state[:, slot]
                gated_gdn = torch.empty(
                    (bucket, self.spec.gdn_value_heads * self.spec.gdn_value_dim),
                    dtype=qkv.dtype,
                    device=qkv.device,
                )
                if bucket <= 128:
                    gdn_decode_fused(
                        qkv,
                        a,
                        b,
                        decode_phase,
                        conv_w2d,
                        conv_pool,
                        mixer.A_log,
                        mixer.dt_bias,
                        gdn_pool,
                        z,
                        mixer.norm.weight,
                        gated_gdn,
                        num_k_heads=self.spec.gdn_key_heads,
                        num_v_heads=self.spec.gdn_value_heads,
                        head_k_dim=self.spec.gdn_key_dim,
                        head_v_dim=self.spec.gdn_value_dim,
                        eps=mixer.norm.eps,
                    )
                else:
                    mixed = gdn_decode_conv_silu(qkv, decode_phase, conv_w2d, conv_pool)
                    core = torch.empty(
                        (bucket, self.spec.gdn_value_heads, self.spec.gdn_value_dim),
                        dtype=qkv.dtype,
                        device=qkv.device,
                    )
                    gdn_decode_step(
                        mixed,
                        a,
                        b,
                        mixer.A_log,
                        mixer.dt_bias,
                        self.arena.gdn_state_rows[:, slot],
                        state_rows,
                        core,
                        num_key_heads=self.spec.gdn_key_heads,
                        scale=self.spec.gdn_key_dim**-0.5,
                    )
                    gdn_scatter_gated_norm(
                        core,
                        None,
                        z,
                        mixer.norm.weight,
                        mixer.norm.eps,
                        gated_gdn,
                    )
                attn_out = self._linear(gated_gdn, mixer.out_proj)
            else:
                attn = layer.self_attn
                indexer = attn.indexer
                q, k, v, gate, index_qk = self._qsa_project(index, attn, x, positions)
                q3 = q.view(bucket, attn.num_heads, attn.head_dim)
                k3 = k.view(bucket, attn.num_kv_heads, attn.head_dim)
                v3 = v.view(bucket, attn.num_kv_heads, attn.head_dim)
                kv_meta["layer"] = index
                kv_meta["kv_written"] = False
                self.engine.write_kv(k3, v3, kv_meta, copy_tail=False)
                kv_meta["kv_written"] = True
                index_heads = _indexer_heads(indexer)
                index_q_raw, index_k_raw = index_qk.split(
                    [
                        index_heads * indexer.index_head_dim,
                        indexer.index_kv_heads * indexer.index_head_dim,
                    ],
                    dim=-1,
                )
                index_q_raw = index_q_raw.view(
                    bucket, index_heads, indexer.index_head_dim
                )
                qsa_slot = self.qsa_slots[index]
                raw_cache = self.qsa_raw_k[qsa_slot]
                comp_cache = self.qsa_compressed_k[qsa_slot]
                qsa_update_indexer_cache(
                    index_k_raw,
                    positions,
                    raw_cache,
                    comp_cache.view(-1, indexer.index_head_dim),
                    kv_meta["unified"]["src"],
                    kv_meta["unified"]["dst"],
                    None,
                    None,
                    indexer.k_layernorm.weight,
                    attn.rotary_emb,
                    indexer.k_layernorm.variance_epsilon,
                    compress_ratio=indexer.compress_ratio,
                )
                if not sparse:
                    out = self.engine.attention_unified(
                        q3,
                        k3,
                        v3,
                        kv_meta,
                        softmax_scale=attn.scaling,
                        workspace=splitkv_ws,
                    )
                    gated_qsa = sigmoid_gate(out.contiguous(), gate)
                else:
                    q_index = qsa_index_q_norm_rope(
                        index_q_raw,
                        positions,
                        indexer.q_layernorm.weight,
                        attn.rotary_emb,
                        indexer.q_layernorm.variance_epsilon,
                        out_dtype=comp_cache.dtype,
                    )
                    block_indices = qsa_select_blocks(
                        q_index,
                        comp_cache,
                        kv_meta["unified"]["table"],
                        cu_q,
                        visible,
                        max_query_len=1,
                        max_seq_len=max_seq_len,
                        block_topk=indexer.block_topk,
                        compress_ratio=indexer.compress_ratio,
                        workspace_cache=ws,
                    )
                    kp, vp = self.arena.paged_kv(index)
                    gated_qsa = qsa_sparse_paged_attention(
                        q3,
                        kp,
                        vp,
                        block_indices,
                        positions,
                        kv_meta["unified"]["table"],
                        token_to_req,
                        gate=gate,
                        compress_ratio=indexer.compress_ratio,
                        softmax_scale=attn.scaling,
                        workspace_cache=ws,
                    ).reshape(bucket, -1)
                attn_out = self._linear(gated_qsa, attn.o_proj)
            hidden, x, inj = self._hc_combine_and_mix(
                layer.mlp_hyper_connection, hidden, attn_out, inj, inplace=True
            )
            pending_output = self._moe(index, layer.mlp, x)
            pending_injection = inj
        _, sample_hidden, _ = self._hc_combine_and_mix(
            self.final_mixer, hidden, pending_output, pending_injection
        )
        state["output"].copy_(sample_hidden)

    def forward_decode_graph(self, chunk, graphs=None):
        """Replay a single full-model CUDA graph for a pure decode-only chunk."""
        import torch

        checked = self._can_use_decode_graph(chunk)
        if checked is None:
            return None
        graphs = self.piecewise_graphs if graphs is None else graphs
        unified, phase = checked
        device = chunk.input_ids.device
        self._ensure_ple_state(device)
        self._ensure_qsa_cache(device)
        n = chunk.tokens
        bucket = next(b for b in _DECODE_GRAPH_BUCKETS if b >= n)
        indexer = self.attention_layer.self_attn.indexer
        max_used = int(unified["max_used"])
        sparse = max_used > indexer.token_topk + indexer.compress_ratio - 1
        table = unified["table"]
        tw = table.shape[1]
        table_width = next(w for w in _DECODE_GRAPH_TABLE_WIDTHS if w >= tw)
        key = (bucket, sparse, table_width)
        graph = graphs.full_graph(key)
        if graph is None:
            buffer_spec = (
                None
                if self._decode_buffers is not None
                else self._decode_buffer_spec(device)
            )
            extra_bytes = 0 if buffer_spec is None else buffer_spec["total_bytes"]

            def prepare_body():
                buf = self._ensure_decode_buffers(device, buffer_spec)
                state = self._decode_graph_state(buf, key)
                self._mask_decode_state(state)
                return lambda: self._run_decode_graph_body(state)

            graph = graphs.capture_full_graph(
                key,
                bucket,
                prepare_body,
                extra_bytes=extra_bytes,
                label=f"decode {'sparse' if sparse else 'dense'} tw={table_width}",
            )
            if graph is None:
                found = graphs.find_full_graph(
                    lambda k: k[1] == sparse and k[0] >= n and k[2] >= tw
                )
                if found is None:
                    return None
                key, graph = found
                bucket, sparse, table_width = key
        buf = self._decode_buffers
        state = self._decode_graph_state(buf, key)
        state["ids"][:n].copy_(chunk.input_ids)
        if n < bucket:
            state["ids"][n:].zero_()
        state["positions"][:n].copy_(chunk.positions)
        if n < bucket:
            state["positions"][n:].zero_()
        state["write_slots"][:n].copy_(phase.write_slots)
        state["write_slots_i32"][:n].copy_(phase.write_slots_i32)
        state["write_slots_safe"][:n].copy_(phase.write_slots)
        state["state_rows"][:n].copy_(phase.state_rows)
        if n < bucket:
            state["write_slots"][n:].fill_(-1)
            state["write_slots_i32"][n:].fill_(-1)
            state["write_slots_safe"][n:].fill_(self._ple_state_slots)
            state["state_rows"][n:].zero_()
        u_meta = state["kv_meta"]["unified"]
        u_meta["src"][:n].copy_(unified["src"])
        u_meta["dst"][:n].copy_(unified["dst"])
        u_meta["used"][:n].copy_(unified["used"])
        u_meta["table"][:n, :tw].copy_(table)
        if n < bucket:
            u_meta["src"][n:].zero_()
            u_meta["dst"][n:].fill_(-1)
            u_meta["used"][n:].zero_()
            u_meta["table"][n:, :].zero_()
        if tw < table_width:
            u_meta["table"][:n, tw:].zero_()
        if sparse:
            state["token_to_req"][:n].copy_(buf["cu_q"][:n])
            state["visible"][:n].copy_(
                (chunk.positions.to(torch.int32) + 1) // indexer.compress_ratio
            )
            if n < bucket:
                state["token_to_req"][n:].fill_(-1)
                state["visible"][n:].zero_()
        with self.forward_context(bucket):
            graph.replay()
        return state["output"].index_select(0, chunk.final_indices)
