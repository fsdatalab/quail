# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the vLLM project.
"""Fused Triton kernels for Qwen4 MoE layers.

Kernels for 4-stream gated residuals (HyperConnections), host-offloaded
per-layer N-gram embeddings (PLE) with dilated short convolution, and
Qwen Sparse Attention (QSA) indexer and split-K sparse paged GQA are
adapted from vllm-project/vllm@937ab3837e (PR #71659):
- vllm/models/qwen4_exp/nvidia/ops/hc.py
- vllm/models/qwen4_exp/common/ops/ple.py
- vllm/models/qwen4_exp/common/ngram_embedding.py
- vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
- vllm/models/qwen4_exp/nvidia/ops/qsa.py
- vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py
"""

from __future__ import annotations

from dataclasses import dataclass

from quail.backends.quail.executor.attention import launch_triton, pdl_enabled

_KERNELS: dict = {}
_TOPK_WORKSPACE_BYTES = 1024 * 1024
_MAX_INDEXER_LOGITS_BYTES = 128 * 1024 * 1024
_MAX_GROUPED_BITMAP_BYTES = 64 * 1024 * 1024
_GVR2_MAX_ROWS = 32768


@dataclass(slots=True)
class GatedSharedMoEOutput:
    """MoE output combining routed experts and sigmoid-gated shared expert."""

    routed: object
    shared: object
    shared_gate: object


def _kernels() -> dict:
    if _KERNELS:
        return _KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def grouped_gemma_rmsnorm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_x,
        stride_y,
        DIM: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        W_SHARED: tl.constexpr,
        EPS: tl.constexpr,
        PDL: tl.constexpr,
    ):
        GROUP_DIM: tl.constexpr = DIM // NUM_GROUPS
        BLOCK: tl.constexpr = triton.next_power_of_2(GROUP_DIM)
        pid = tl.program_id(0)
        group_id = pid % NUM_GROUPS
        row = (pid // NUM_GROUPS).to(tl.int64)
        offs_g = tl.arange(0, BLOCK)
        offsets = group_id * GROUP_DIM + offs_g
        mask = offs_g < GROUP_DIM
        w_offs = offs_g if W_SHARED else offsets
        if PDL:
            tl.extra.cuda.gdc_wait()
        x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + w_offs, mask, other=0.0)
        rrms = tl.rsqrt(tl.sum(x * x) / GROUP_DIM + EPS)
        y = x * rrms
        y += y * w.to(tl.float32)
        if PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(y_ptr + row * stride_y + offsets, y, mask)

    @triton.jit(do_not_specialize=["num_rows"])
    def hc_silu_kernel(
        x_ptr,
        y_ptr,
        num_rows,
        stride_x,
        stride_y,
        DIM: tl.constexpr,
        HC: tl.constexpr,
        BLOCK_R: tl.constexpr,
        PDL: tl.constexpr,
    ):
        BLOCK: tl.constexpr = triton.next_power_of_2(DIM)
        rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
        offs = tl.arange(0, BLOCK)
        mask = (rows[:, None] < num_rows) & (offs[None, :] < DIM)
        if PDL:
            tl.extra.cuda.gdc_wait()
        x = (
            tl.load(
                x_ptr + rows[:, None] * stride_x + offs[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            * (1.0 / HC)
        )
        y = x * tl.sigmoid(x)
        if PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(
            y_ptr + rows[:, None] * stride_y + offs[None, :],
            y.to(y_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def hc_gate_mix_kernel(
        x_ptr,
        g_ptr,
        y_ptr,
        stride_x,
        stride_g,
        stride_y,
        DIM: tl.constexpr,
        HC: tl.constexpr,
        BLOCK: tl.constexpr,
        PDL: tl.constexpr,
    ):
        HC_DIM: tl.constexpr = DIM // HC
        row = tl.program_id(0).to(tl.int64)
        tile_id = tl.program_id(1)
        offs_inner = tile_id * BLOCK + tl.arange(0, BLOCK)
        mask = offs_inner < HC_DIM
        if PDL:
            tl.extra.cuda.gdc_wait()
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for stream in tl.static_range(HC):
            offsets = stream * HC_DIM + offs_inner
            g = tl.load(g_ptr + row * stride_g + offsets, mask, other=0.0)
            x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0)
            acc += tl.sigmoid(g.to(tl.float32)) * x.to(tl.float32)
        acc /= HC
        if PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(y_ptr + row * stride_y + offs_inner, acc, mask)

    @triton.jit(do_not_specialize=["num_tokens"])
    def hc_up_gate_mix_triton_kernel(
        lowrank,
        weight,
        xn,
        output,
        num_tokens,
        stride_lowrank_m: tl.constexpr,
        stride_lowrank_k: tl.constexpr,
        stride_weight_cols: tl.constexpr,
        stride_weight_k: tl.constexpr,
        stride_xn_m: tl.constexpr,
        stride_xn_cols: tl.constexpr,
        HIDDEN: tl.constexpr,
        RANK: tl.constexpr,
        HC: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        GROUP_M: tl.constexpr = 8
        tile = tl.program_id(0)
        num_m = tl.cdiv(num_tokens, BLOCK_M)
        num_h: tl.constexpr = HIDDEN // (BLOCK_N // HC)
        first_m = tile // (GROUP_M * num_h) * GROUP_M
        group_m = tl.minimum(num_m - first_m, GROUP_M)
        in_group = tile % (GROUP_M * num_h)
        tile_m = first_m + in_group % group_m
        tile_h = in_group // group_m
        rows = (tile_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        features = tile_h * (BLOCK_N // HC) + cols % (BLOCK_N // HC)
        gate_cols = cols // (BLOCK_N // HC) * HIDDEN + features
        k = tl.arange(0, BLOCK_K)
        acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
        for block in range(RANK // BLOCK_K):
            offset = block * BLOCK_K + k
            a = tl.load(
                lowrank
                + rows[:, None] * stride_lowrank_m
                + offset[None, :] * stride_lowrank_k,
                rows[:, None] < num_tokens,
                other=0.0,
            )
            w = tl.load(
                weight
                + gate_cols[:, None] * stride_weight_cols
                + offset[None, :] * stride_weight_k,
            )
            acc = tl.dot(a, tl.trans(w), acc)
        gate = tl.sigmoid(acc.to(output.dtype.element_ty).to(tl.float32))
        x = tl.load(
            xn + rows[:, None] * stride_xn_m + gate_cols[None, :] * stride_xn_cols,
            rows[:, None] < num_tokens,
            other=0.0,
        ).to(tl.float32)
        gate = tl.permute(tl.reshape(gate, (BLOCK_M, HC, BLOCK_N // HC)), (0, 2, 1))
        x = tl.permute(tl.reshape(x, (BLOCK_M, HC, BLOCK_N // HC)), (0, 2, 1))
        g_even, g_odd = tl.split(tl.reshape(gate, (BLOCK_M, BLOCK_N // HC, 2, 2)))
        x_even, x_odd = tl.split(tl.reshape(x, (BLOCK_M, BLOCK_N // HC, 2, 2)))
        g0, g2 = tl.split(g_even)
        g1, g3 = tl.split(g_odd)
        x0, x2 = tl.split(x_even)
        x1, x3 = tl.split(x_odd)
        mixed = tl.fma(g3, x3, tl.fma(g2, x2, tl.fma(g1, x1, g0 * x0))) / HC
        out_cols = tile_h * (BLOCK_N // HC) + tl.arange(0, BLOCK_N // HC)
        tl.store(
            output + rows[:, None] * HIDDEN + out_cols[None, :],
            mixed,
            rows[:, None] < num_tokens,
        )

    @triton.jit
    def hc_combine_kernel(
        block_ptr,
        res_ptr,
        inj_ptr,
        shared_ptr,
        gate_ptr,
        out_ptr,
        stride_block,
        stride_res,
        stride_inj,
        stride_shared,
        stride_gate,
        stride_out,
        HC_DIM: tl.constexpr,
        HC: tl.constexpr,
        BLOCK: tl.constexpr,
        HAS_INJ: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        PDL: tl.constexpr,
    ):
        HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
        row = tl.program_id(0).to(tl.int64)
        tile_id = tl.program_id(1)
        offs_inner = tile_id * BLOCK + tl.arange(0, BLOCK)
        mask_inner = offs_inner < HC_DIM
        offs_hc = tl.arange(0, HC_PAD)
        mask_hc = offs_hc < HC
        offs = offs_hc[:, None] * HC_DIM + offs_inner[None, :]
        mask = mask_hc[:, None] & mask_inner[None, :]
        if PDL:
            tl.extra.cuda.gdc_wait()
        if HAS_INJ:
            inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
        block = tl.load(
            block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0
        )
        res = tl.load(res_ptr + row * stride_res + offs, mask, other=0.0)
        if HAS_SHARED:
            shared = tl.load(
                shared_ptr + row * stride_shared + offs_inner, mask_inner, other=0.0
            )
            gate = tl.sigmoid(tl.load(gate_ptr + row * stride_gate).to(tl.float32))
            block = block.to(tl.float32) + gate * shared.to(tl.float32)
        if HAS_INJ:
            inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
            block = block.to(tl.float32)[None, :] * inj[:, None]
        out = res.to(tl.float32) + block.to(tl.float32)
        if PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(out_ptr + row * stride_out + offs, out, mask=mask)

    @triton.jit
    def hc_combine_norm_kernel(
        block_ptr,
        res_ptr,
        inj_ptr,
        shared_ptr,
        gate_ptr,
        w_ptr,
        out_ptr,
        y_ptr,
        stride_block,
        stride_res,
        stride_inj,
        stride_shared,
        stride_gate,
        stride_out,
        stride_y,
        HC_DIM: tl.constexpr,
        HC: tl.constexpr,
        W_SHARED: tl.constexpr,
        EPS: tl.constexpr,
        HAS_INJ: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        PDL: tl.constexpr,
    ):
        BLOCK: tl.constexpr = triton.next_power_of_2(HC_DIM)
        row = tl.program_id(0).to(tl.int64)
        offs_inner = tl.arange(0, BLOCK)
        mask_inner = offs_inner < HC_DIM
        if PDL:
            tl.extra.cuda.gdc_wait()
        block = tl.load(
            block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0
        ).to(tl.float32)
        if HAS_SHARED:
            shared = tl.load(
                shared_ptr + row * stride_shared + offs_inner, mask_inner, other=0.0
            ).to(tl.float32)
            gate = tl.sigmoid(tl.load(gate_ptr + row * stride_gate).to(tl.float32))
            block = block + gate * shared
        inv_hc: tl.constexpr = 1.0 / HC
        for stream in tl.static_range(HC):
            offs = stream * HC_DIM + offs_inner
            w_offs = offs_inner if W_SHARED else offs
            res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0).to(
                tl.float32
            )
            if HAS_INJ:
                inj_s = tl.load(inj_ptr + row * stride_inj + stream).to(tl.float32)
                w_inj = 2.0 * tl.sigmoid(inj_s * inv_hc)
                out = (res + block * w_inj).to(out_ptr.dtype.element_ty)
            else:
                out = (res + block).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)
            out_f = out.to(tl.float32)
            rrms = tl.rsqrt(tl.sum(out_f * out_f, axis=0) / HC_DIM + EPS)
            w = tl.load(w_ptr + w_offs, mask_inner, other=0.0).to(tl.float32)
            y = out_f * rrms
            y += y * w
            tl.store(
                y_ptr + row * stride_y + offs,
                y.to(y_ptr.dtype.element_ty),
                mask=mask_inner,
            )
        if PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["num_tokens", "num_reqs", "binary_search_iters"])
    def ple_ngram_ids_kernel(
        input_ids_ptr,
        qsl_ptr,
        ctx_ptr,
        multipliers_ptr,
        sizes_ptr,
        offsets_ptr,
        out_ptr,
        num_tokens,
        num_reqs,
        eos_token_id,
        binary_search_iters,
        NGRAM_CONTEXT_LEN: tl.constexpr,
        HEADS_PER_NGRAM: tl.constexpr,
        BLOCK_T: tl.constexpr,
        PDL: tl.constexpr,
    ):
        NGRAM_HEADS: tl.constexpr = NGRAM_CONTEXT_LEN * HEADS_PER_NGRAM
        BLOCK_H: tl.constexpr = triton.next_power_of_2(NGRAM_HEADS)
        pid = tl.program_id(0)
        token_offsets = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        token_mask = token_offsets < num_tokens
        if PDL:
            tl.extra.cuda.gdc_wait()
        p_lo = tl.full([BLOCK_T], 1, tl.int32)
        p_hi = tl.full([BLOCK_T], num_reqs + 1, tl.int32)
        for _ in range(binary_search_iters):
            mid = (p_lo + p_hi) // 2
            qmid = tl.load(qsl_ptr + mid, mask=token_mask & (mid <= num_reqs), other=0)
            pred = qmid <= token_offsets
            p_lo = tl.where(pred, mid + 1, p_lo)
            p_hi = tl.where(pred, p_hi, mid)
        req = tl.minimum(p_lo - 1, num_reqs - 1).to(tl.int64)
        request_start = tl.load(qsl_ptr + req, mask=token_mask, other=0)
        chunk_position = token_offsets - request_start
        current_token = tl.load(
            input_ids_ptr + token_offsets, mask=token_mask, other=0
        ).to(tl.int64)
        current_multiplier = tl.load(multipliers_ptr)
        mixed = current_token[:, None] * current_multiplier
        g = tl.arange(0, BLOCK_H)
        head_mask = g < NGRAM_HEADS
        ngram_order = g // HEADS_PER_NGRAM + 2
        crossed = tl.zeros([BLOCK_T], tl.int1)
        for shift in tl.static_range(1, NGRAM_CONTEXT_LEN + 1):
            in_step = chunk_position >= shift
            ctx_col = NGRAM_CONTEXT_LEN - shift + chunk_position
            step_token = tl.load(
                input_ids_ptr + token_offsets - shift,
                mask=token_mask & in_step,
                other=0,
            )
            context_token = tl.load(
                ctx_ptr + req * NGRAM_CONTEXT_LEN + ctx_col,
                mask=token_mask & (~in_step),
                other=0,
            )
            candidate = tl.where(in_step, step_token, context_token).to(tl.int64)
            candidate = tl.where(crossed, eos_token_id, candidate)
            crossed = crossed | (candidate == eos_token_id)
            multiplier = tl.load(multipliers_ptr + shift)
            term = candidate[:, None] * multiplier
            mixed = mixed ^ tl.where((ngram_order > shift)[None, :], term, 0)
        sizes = tl.load(sizes_ptr + g, mask=head_mask, other=1)[None, :]
        head_offsets = tl.load(offsets_ptr + g, mask=head_mask, other=0)[None, :]
        remainders = mixed % sizes
        remainders = tl.where(remainders < 0, remainders + sizes, remainders)
        ids = remainders + head_offsets
        if PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(
            out_ptr + token_offsets[:, None] * NGRAM_HEADS + g[None, :],
            ids,
            mask=token_mask[:, None] & head_mask[None, :],
        )

    @triton.jit
    def ple_lookup_uva_fp8_kernel(
        weight_ptr,
        scale_ptr,
        ids_ptr,
        output_ptr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_FP8: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        table_row = tl.load(ids_ptr + row).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < HEAD_DIM
        vals = tl.load(
            weight_ptr + table_row * HEAD_DIM + offs, mask=mask, other=0.0
        )
        if IS_FP8:
            scale = tl.load(scale_ptr).to(tl.bfloat16)
            out = (vals.to(tl.bfloat16).to(tl.float32) * scale.to(tl.float32)).to(
                tl.bfloat16
            )
        else:
            out = vals.to(tl.bfloat16)
        tl.store(output_ptr + row * HEAD_DIM + offs, out, mask=mask)

    @triton.jit
    def ple_gate_kernel(
        key_ptr,
        value_ptr,
        hidden_ptr,
        nk_ptr,
        nq_ptr,
        ncw_ptr,
        gated_ptr,
        normed_ptr,
        key_rs,
        value_rs,
        eps,
        H: tl.constexpr,
        HC: tl.constexpr,
        BLOCK_H: tl.constexpr,
        PDL: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1)
        lanes = tl.arange(0, BLOCK_H)
        mask = lanes < H
        offs = s * H + lanes
        dtype: tl.constexpr = key_ptr.dtype.element_ty
        if PDL:
            tl.extra.cuda.gdc_wait()
        k = tl.load(key_ptr + t * key_rs + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.load(hidden_ptr + t * HC * H + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        nk = tl.load(nk_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        nq = tl.load(nq_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        k_normed = (k * tl.rsqrt(tl.sum(k * k) / H + eps) * (1.0 + nk)).to(dtype)
        q_normed = (q * tl.rsqrt(tl.sum(q * q) / H + eps) * (1.0 + nq)).to(dtype)
        products = (k_normed.to(tl.float32) * q_normed.to(tl.float32)).to(dtype)
        dot = tl.sum(products.to(tl.float32)).to(dtype).to(tl.float32)
        d = (dot / tl.sqrt(float(H))).to(dtype).to(tl.float32)
        sign = tl.where(d < 0, -1.0, 0.0)
        sign = tl.where(d > 0, 1.0, sign)
        magnitude = tl.sqrt(tl.maximum(tl.abs(d), 1e-6)).to(dtype)
        g = tl.sigmoid(sign * magnitude).to(dtype).to(tl.float32)
        v = tl.load(value_ptr + t * value_rs + lanes, mask=mask, other=0.0).to(
            tl.float32
        )
        gated = (g * v).to(dtype)
        gf = gated.to(tl.float32)
        ncw = tl.load(ncw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        normed = gf * tl.rsqrt(tl.sum(gf * gf) / H + eps) * (1.0 + ncw)
        if PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(gated_ptr + t * HC * H + offs, gated, mask=mask)
        tl.store(normed_ptr + t * HC * H + offs, normed, mask=mask)

    @triton.jit(do_not_specialize=["num_reqs", "bs_iters"])
    def ple_conv_phase_kernel(
        x_ptr,
        state_ptr,
        w_ptr,
        residual_ptr,
        outer_residual_ptr,
        read_slots_ptr,
        qsl_ptr,
        rows_ptr,
        num_reqs,
        bs_iters,
        state_bs,
        state_ws,
        state_cs,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        STATE_LEN: tl.constexpr,
        DILATION: tl.constexpr,
        KERNEL_SIZE: tl.constexpr,
        HAS_READ: tl.constexpr,
        HAS_ROWS: tl.constexpr,
        PDL: tl.constexpr,
    ):
        t = tl.program_id(0)
        pid_c = tl.program_id(1)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        if PDL:
            tl.extra.cuda.gdc_wait()
        lo = tl.full([], 1, tl.int32)
        hi = tl.full([], num_reqs + 1, tl.int32)
        for _ in range(bs_iters):
            mid = (lo + hi) // 2
            qmid = tl.load(qsl_ptr + mid, mask=mid <= num_reqs, other=0)
            pred = qmid <= t
            lo = tl.where(pred, mid + 1, lo)
            hi = tl.where(pred, hi, mid)
        r = tl.minimum(lo - 1, num_reqs - 1)
        q_start = tl.load(qsl_ptr + r)
        j = (t - q_start).to(tl.int32)
        if HAS_READ:
            sid = tl.load(read_slots_ptr + r).to(tl.int64)
            if sid < 0:
                return
            base_state = state_ptr + sid * state_bs
        else:
            base_state = state_ptr
        acc = tl.zeros([BLOCK_C], tl.float32)
        for k in tl.static_range(0, KERNEL_SIZE):
            h = j + DILATION * k
            from_state = h <= STATE_LEN - 1
            if HAS_READ:
                state_tap = tl.load(
                    base_state + h * state_ws + c_offs * state_cs,
                    mask=c_mask & from_state,
                    other=0.0,
                )
            else:
                state_tap = tl.zeros([BLOCK_C], dtype=x_ptr.dtype.element_ty)
            input_t = q_start + h - STATE_LEN
            if HAS_ROWS:
                input_row = tl.load(
                    rows_ptr + input_t,
                    mask=~from_state,
                    other=0,
                ).to(tl.int64)
            else:
                input_row = input_t.to(tl.int64)
            input_tap = tl.load(
                x_ptr + input_row * C + c_offs,
                mask=c_mask & (~from_state),
                other=0.0,
            )
            tap = tl.where(from_state, state_tap, input_tap).to(tl.float32)
            weight = tl.load(
                w_ptr + c_offs * KERNEL_SIZE + k, mask=c_mask, other=0.0
            ).to(tl.float32)
            acc += weight * tap
        conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
        conv_out = (conv * tl.sigmoid(conv)).to(residual_ptr.dtype.element_ty)
        if HAS_ROWS:
            out_row = tl.load(rows_ptr + t).to(tl.int64)
        else:
            out_row = t.to(tl.int64)
        res = tl.load(residual_ptr + out_row * C + c_offs, mask=c_mask, other=0.0)
        ple_sum = (res + conv_out).to(residual_ptr.dtype.element_ty)
        outer = tl.load(
            outer_residual_ptr + out_row * C + c_offs, mask=c_mask, other=0.0
        )
        total = (outer.to(tl.float32) + ple_sum.to(tl.float32)).to(
            residual_ptr.dtype.element_ty
        )
        if PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(residual_ptr + out_row * C + c_offs, total, mask=c_mask)

    @triton.jit
    def ple_conv_writeback_phase_kernel(
        x_ptr,
        state_ptr,
        read_state_ptr,
        read_slots_ptr,
        write_slots_ptr,
        qsl_ptr,
        rows_ptr,
        state_bs,
        state_ws,
        state_cs,
        rstate_bs,
        rstate_ws,
        rstate_cs,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        STATE_LEN: tl.constexpr,
        HAS_READ: tl.constexpr,
        HAS_ROWS: tl.constexpr,
    ):
        r = tl.program_id(0)
        pid_c = tl.program_id(1)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        q_start = tl.load(qsl_ptr + r)
        q_end = tl.load(qsl_ptr + r + 1)
        qlen = (q_end - q_start).to(tl.int32)
        if qlen <= 0:
            return
        write_sid = tl.load(write_slots_ptr + r).to(tl.int64)
        if write_sid < 0:
            return
        write_base = state_ptr + write_sid * state_bs
        if HAS_READ:
            read_sid = tl.load(read_slots_ptr + r).to(tl.int64)
            if read_sid < 0:
                return
            read_base = read_state_ptr + read_sid * rstate_bs
        else:
            read_base = read_state_ptr
        for i in tl.static_range(0, STATE_LEN):
            m = qlen + i
            from_state = m <= STATE_LEN - 1
            if HAS_READ:
                state_val = tl.load(
                    read_base + m * rstate_ws + c_offs * rstate_cs,
                    mask=c_mask & from_state,
                    other=0.0,
                )
            else:
                state_val = tl.zeros([BLOCK_C], dtype=x_ptr.dtype.element_ty)
            input_t = q_start + m - STATE_LEN
            if HAS_ROWS:
                input_row = tl.load(
                    rows_ptr + input_t, mask=~from_state, other=0
                ).to(tl.int64)
            else:
                input_row = input_t.to(tl.int64)
            input_val = tl.load(
                x_ptr + input_row * C + c_offs,
                mask=c_mask & (~from_state),
                other=0.0,
            )
            val = tl.where(from_state, state_val, input_val)
            tl.store(write_base + i * state_ws + c_offs * state_cs, val, mask=c_mask)

    @triton.jit
    def qsa_index_q_norm_rope_kernel(
        q_in_ptr,
        q_out_ptr,
        qw_ptr,
        cs_ptr,
        positions_ptr,
        stride_in,
        stride_out,
        stride_cs,
        stride_pm,
        stride_pt,
        eps,
        QH: tl.constexpr,
        HD: tl.constexpr,
        ROT: tl.constexpr,
        HALF_ROT: tl.constexpr,
        HEAD_BLOCK: tl.constexpr,
        ROT_BLOCK: tl.constexpr,
        HAS_PASS: tl.constexpr,
        HAS_MROPE: tl.constexpr,
        MROPE_H: tl.constexpr,
        MROPE_W: tl.constexpr,
        PDL: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        head_offs = tl.arange(0, HEAD_BLOCK)
        rot_offs = tl.arange(0, ROT_BLOCK)
        head_mask = head_offs < HD
        rot_mask = rot_offs < HALF_ROT
        in_base = q_in_ptr + row * stride_in + head * HD
        out_base = q_out_ptr + row * stride_out + head * HD
        w = 1.0 + tl.load(qw_ptr + head_offs, mask=head_mask, other=0.0).to(tl.float32)
        w1 = 1.0 + tl.load(qw_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
        w2 = 1.0 + tl.load(
            qw_ptr + HALF_ROT + rot_offs, mask=rot_mask, other=0.0
        ).to(tl.float32)
        position = tl.load(positions_ptr + row * stride_pt).to(tl.int64)
        if HAS_MROPE:
            position_h = tl.load(
                positions_ptr + stride_pm + row * stride_pt
            ).to(tl.int64)
            position_w = tl.load(
                positions_ptr + 2 * stride_pm + row * stride_pt
            ).to(tl.int64)
            position = tl.where(
                (rot_offs % 3 == 1) & (rot_offs < 3 * MROPE_H),
                position_h,
                tl.where(
                    (rot_offs % 3 == 2) & (rot_offs < 3 * MROPE_W),
                    position_w,
                    position,
                ),
            )
        cs_base = cs_ptr + position * stride_cs
        cos = tl.load(cs_base + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
        sin = tl.load(cs_base + HALF_ROT + rot_offs, mask=rot_mask, other=0.0).to(
            tl.float32
        )
        if PDL:
            tl.extra.cuda.gdc_wait()
        x = tl.load(in_base + head_offs, mask=head_mask, other=0.0).to(tl.float32)
        inv_rms = tl.math.rsqrt(tl.sum(x * x, axis=0) / HD + eps)
        if HAS_PASS:
            pass_val = (x * inv_rms * w).to(tl.bfloat16)
            tl.store(
                out_base + head_offs,
                pass_val.to(q_out_ptr.dtype.element_ty),
                mask=head_mask & (head_offs >= ROT),
            )
        x1 = (
            tl.load(in_base + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
            * inv_rms
            * w1
        ).to(tl.bfloat16).to(tl.float32)
        x2 = (
            tl.load(
                in_base + HALF_ROT + rot_offs, mask=rot_mask, other=0.0
            ).to(tl.float32)
            * inv_rms
            * w2
        ).to(tl.bfloat16).to(tl.float32)
        r1 = (x1 * cos - x2 * sin).to(tl.bfloat16).to(q_out_ptr.dtype.element_ty)
        r2 = (x2 * cos + x1 * sin).to(tl.bfloat16).to(q_out_ptr.dtype.element_ty)
        if PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(out_base + rot_offs, r1, mask=rot_mask)
        tl.store(out_base + HALF_ROT + rot_offs, r2, mask=rot_mask)

    @triton.jit
    def qsa_scatter_raw_k_kernel(
        raw_k_ptr,
        raw_cache_ptr,
        src_ptr,
        dst_ptr,
        stride_in,
        stride_cache,
        HD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        dst = tl.load(dst_ptr + row).to(tl.int64)
        if dst < 0:
            return
        src = tl.load(src_ptr + row).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < HD
        vals = tl.load(raw_k_ptr + src * stride_in + offs, mask=mask, other=0.0)
        tl.store(raw_cache_ptr + dst * stride_cache + offs, vals, mask=mask)

    @triton.jit
    def qsa_compress_k_kernel(
        raw_cache_ptr,
        comp_cache_ptr,
        src_ptr,
        dst_ptr,
        positions_ptr,
        kw_ptr,
        cs_ptr,
        stride_raw,
        stride_comp,
        stride_cs,
        stride_pt,
        eps,
        COMPRESS_RATIO: tl.constexpr,
        HD: tl.constexpr,
        ROT: tl.constexpr,
        HALF_ROT: tl.constexpr,
        HEAD_BLOCK: tl.constexpr,
        ROT_BLOCK: tl.constexpr,
        HAS_PASS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        dst = tl.load(dst_ptr + row).to(tl.int64)
        if dst < 0 or (dst % COMPRESS_RATIO) != (COMPRESS_RATIO - 1):
            return
        src = tl.load(src_ptr + row).to(tl.int64)
        base_dst = dst - (COMPRESS_RATIO - 1)
        block_slot = dst // COMPRESS_RATIO
        head_offs = tl.arange(0, HEAD_BLOCK)
        rot_offs = tl.arange(0, ROT_BLOCK)
        head_mask = head_offs < HD
        rot_mask = rot_offs < HALF_ROT
        acc = tl.zeros([HEAD_BLOCK], dtype=tl.float32)
        for step in tl.static_range(0, COMPRESS_RATIO):
            acc += tl.load(
                raw_cache_ptr + (base_dst + step) * stride_raw + head_offs,
                mask=head_mask,
                other=0.0,
            ).to(tl.float32)
        pooled = (acc * (1.0 / COMPRESS_RATIO)).to(tl.bfloat16).to(tl.float32)
        inv_rms = tl.math.rsqrt(tl.sum(pooled * pooled, axis=0) / HD + eps)
        w = 1.0 + tl.load(kw_ptr + head_offs, mask=head_mask, other=0.0).to(tl.float32)
        normed = (pooled * inv_rms * w).to(tl.bfloat16)
        first_position = (
            tl.load(positions_ptr + src * stride_pt).to(tl.int64)
            - (COMPRESS_RATIO - 1)
        )
        cs_base = cs_ptr + first_position * stride_cs
        cos = tl.load(cs_base + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
        sin = tl.load(cs_base + HALF_ROT + rot_offs, mask=rot_mask, other=0.0).to(
            tl.float32
        )
        out_base = comp_cache_ptr + block_slot * stride_comp
        if HAS_PASS:
            tl.store(
                out_base + head_offs,
                normed.to(comp_cache_ptr.dtype.element_ty),
                mask=head_mask & (head_offs >= ROT),
            )
        acc1 = tl.zeros([ROT_BLOCK], dtype=tl.float32)
        acc2 = tl.zeros([ROT_BLOCK], dtype=tl.float32)
        for step in tl.static_range(0, COMPRESS_RATIO):
            acc1 += tl.load(
                raw_cache_ptr + (base_dst + step) * stride_raw + rot_offs,
                mask=rot_mask,
                other=0.0,
            ).to(tl.float32)
            acc2 += tl.load(
                raw_cache_ptr
                + (base_dst + step) * stride_raw
                + HALF_ROT
                + rot_offs,
                mask=rot_mask,
                other=0.0,
            ).to(tl.float32)
        w1 = 1.0 + tl.load(kw_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
        w2 = 1.0 + tl.load(
            kw_ptr + HALF_ROT + rot_offs, mask=rot_mask, other=0.0
        ).to(tl.float32)
        x1 = (
            (acc1 * (1.0 / COMPRESS_RATIO)).to(tl.bfloat16).to(tl.float32)
            * inv_rms
            * w1
        ).to(tl.bfloat16).to(tl.float32)
        x2 = (
            (acc2 * (1.0 / COMPRESS_RATIO)).to(tl.bfloat16).to(tl.float32)
            * inv_rms
            * w2
        ).to(tl.bfloat16).to(tl.float32)
        r1 = (x1 * cos - x2 * sin).to(tl.bfloat16).to(comp_cache_ptr.dtype.element_ty)
        r2 = (x2 * cos + x1 * sin).to(tl.bfloat16).to(comp_cache_ptr.dtype.element_ty)
        tl.store(out_base + rot_offs, r1, mask=rot_mask)
        tl.store(out_base + HALF_ROT + rot_offs, r2, mask=rot_mask)

    @triton.jit(
        do_not_specialize=[
            "stride_table_req",
            "stride_logits_row",
            "num_rows",
            "query_offset",
            "page_table_width",
        ]
    )
    def qsa_mqa_paged_prefill_kernel(
        q_ptr,
        k_cache_ptr,
        page_table_ptr,
        query_start_loc_ptr,
        visible_blocks_ptr,
        logits_ptr,
        stride_q_row,
        stride_q_head,
        stride_cache_block,
        stride_cache_token,
        stride_table_req,
        stride_logits_row,
        num_rows,
        query_offset,
        page_table_width,
        PAGE_SIZE: tl.constexpr,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        TILE_R: tl.constexpr,
        BLOCK_N: tl.constexpr,
        K_TILES: tl.constexpr,
        STAGES: tl.constexpr,
    ):
        num_columns = page_table_width * PAGE_SIZE
        NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
        BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
        request = tl.program_id(0).to(tl.int64)
        query_base = tl.load(query_start_loc_ptr)
        query_end = query_offset + num_rows
        request_start = tl.maximum(
            tl.load(query_start_loc_ptr + request) - query_base, query_offset
        )
        request_end = tl.minimum(
            tl.load(query_start_loc_ptr + request + 1) - query_base, query_end
        )
        absolute_row_start = request_start + tl.program_id(1) * TILE_R
        if absolute_row_start >= request_end:
            return
        lanes = tl.arange(0, TILE_R)
        absolute_rows = absolute_row_start + lanes
        rows = (absolute_rows - query_offset).to(tl.int64)
        valid_rows = absolute_rows < request_end
        visible = tl.load(visible_blocks_ptr + absolute_rows, mask=valid_rows, other=0)
        max_visible = tl.max(visible, axis=0)
        k_tile_start = tl.program_id(2) * K_TILES
        if k_tile_start * BLOCK_N >= max_visible:
            return
        k_tile_end = tl.minimum(k_tile_start + K_TILES, tl.cdiv(max_visible, BLOCK_N))
        k_tile_end = tl.minimum(k_tile_end, tl.cdiv(num_columns, BLOCK_N))
        dims = tl.arange(0, BLOCK_D)
        m = tl.arange(0, TILE_R * NUM_HEADS_PADDED)
        q_row_offsets = m // NUM_HEADS_PADDED
        q_rows = (absolute_row_start + q_row_offsets).to(tl.int64)
        heads = m % NUM_HEADS_PADDED
        query = tl.load(
            q_ptr
            + q_rows[None, :] * stride_q_row
            + heads[None, :] * stride_q_head
            + dims[:, None],
            mask=(heads[None, :] < NUM_HEADS)
            & (absolute_row_start + q_row_offsets[None, :] < request_end)
            & (dims[:, None] < HEAD_DIM),
            other=0.0,
        )
        column_offsets = tl.arange(0, BLOCK_N)
        for tile in tl.range(k_tile_start, k_tile_end, num_stages=STAGES):
            columns = tile * BLOCK_N + column_offsets
            active = columns < max_visible
            logical_page = tl.minimum(columns // PAGE_SIZE, page_table_width - 1)
            page_offset = columns % PAGE_SIZE
            physical_page = tl.load(
                page_table_ptr + request * stride_table_req + logical_page,
                mask=active,
                other=0,
            )
            keys = tl.load(
                k_cache_ptr
                + physical_page[:, None].to(tl.int64) * stride_cache_block
                + page_offset[:, None] * stride_cache_token
                + dims[None, :],
                mask=active[:, None] & (dims[None, :] < HEAD_DIM),
                other=0.0,
                eviction_policy="evict_first",
            )
            scores = tl.dot(keys, query, out_dtype=tl.float32)
            scores = tl.reshape(scores, (BLOCK_N, TILE_R, NUM_HEADS_PADDED))
            score = tl.sum(tl.maximum(scores, 0.0), axis=2)
            store_mask = (
                valid_rows[None, :]
                & (columns[:, None] < visible[None, :])
                & (columns[:, None] < num_columns)
            )
            tl.store(
                logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
                score,
                mask=store_mask,
            )

    @triton.jit(
        do_not_specialize=[
            "stride_table_req",
            "num_rows",
            "num_requests",
            "num_cache_blocks",
            "page_table_width",
            "num_splits",
        ]
    )
    def qsa_sparse_paged_gqa_splitk_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        indices_ptr,
        positions_ptr,
        block_table_ptr,
        token_to_req_ptr,
        partial_output_ptr,
        partial_lse_ptr,
        output_ptr,
        softmax_scale,
        output_gate_ptr,
        stride_q_row,
        stride_q_head,
        stride_k_block,
        stride_k_token,
        stride_k_head,
        stride_v_block,
        stride_v_token,
        stride_v_head,
        stride_indices_row,
        stride_table_req,
        stride_output_row,
        stride_output_head,
        stride_gate_row,
        stride_gate_head,
        num_rows,
        num_cache_blocks,
        num_requests,
        page_table_width,
        num_splits,
        BLOCK_TOPK: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_QUERY_HEADS: tl.constexpr,
        IS_SPLIT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCKS_PER_TILE: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        PDL: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        kv_head = tl.program_id(1)
        split_id = tl.program_id(2)
        if PDL:
            tl.extra.cuda.gdc_wait()
        request = tl.load(token_to_req_ptr + row)
        safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
        position = tl.load(positions_ptr + row).to(tl.int32)
        seq_len = tl.maximum(position + 1, 0)
        visible_blocks = seq_len // COMPRESS_RATIO
        num_sel_blocks = tl.minimum(visible_blocks, BLOCK_TOPK)
        head_offsets = tl.arange(0, BLOCK_M)
        dim_offsets = tl.arange(0, HEAD_DIM)
        first_head = kv_head * GROUP_SIZE
        query = tl.load(
            q_ptr
            + row * stride_q_row
            + (first_head + head_offsets[:, None]) * stride_q_head
            + dim_offsets[None, :],
            mask=head_offsets[:, None] < GROUP_SIZE,
            other=0.0,
        )
        max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
        normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
        accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        score_scale = softmax_scale * 1.4426950408889634
        blk_offs = tl.arange(0, BLOCKS_PER_TILE)
        sub_offs = tl.arange(0, COMPRESS_RATIO)
        tile_end = tl.cdiv(num_sel_blocks, BLOCKS_PER_TILE)
        req_table_base = block_table_ptr + safe_request.to(tl.int64) * stride_table_req
        index_row_base = indices_ptr + row * stride_indices_row
        PAGE_BLOCKS: tl.constexpr = PAGE_SIZE // COMPRESS_RATIO
        TILE_TOKENS: tl.constexpr = BLOCKS_PER_TILE * COMPRESS_RATIO
        req_valid = (request >= 0) & (request < num_requests)
        for tile in tl.range(split_id, tile_end, num_splits, num_stages=NUM_STAGES):
            b_position = tile * BLOCKS_PER_TILE + blk_offs
            b_valid = req_valid & (b_position < num_sel_blocks)
            blk_id = tl.load(index_row_base + b_position, mask=b_valid, other=-1)
            b_valid &= blk_id >= 0
            safe_blk = tl.maximum(blk_id, 0)
            logical_page = safe_blk // PAGE_BLOCKS
            page_blk_off = (safe_blk % PAGE_BLOCKS) * COMPRESS_RATIO
            b_valid &= logical_page < page_table_width
            physical_page = tl.load(
                req_table_base + tl.minimum(logical_page, page_table_width - 1),
                mask=b_valid,
                other=-1,
            )
            b_valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
            safe_page = tl.maximum(physical_page, 0).to(tl.int64)
            token_page = tl.reshape(
                tl.broadcast_to(safe_page[:, None], (BLOCKS_PER_TILE, COMPRESS_RATIO)),
                (TILE_TOKENS,),
            )
            token_off = tl.reshape(
                page_blk_off[:, None] + sub_offs[None, :], (TILE_TOKENS,)
            )
            valid = tl.reshape(
                tl.broadcast_to(b_valid[:, None], (BLOCKS_PER_TILE, COMPRESS_RATIO)),
                (TILE_TOKENS,),
            )
            key_tile = tl.load(
                k_cache_ptr
                + token_page[None, :] * stride_k_block
                + token_off[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            scores = tl.dot(query, key_tile, out_dtype=tl.float32) * score_scale
            scores = tl.where(valid[None, :], scores, -float("inf"))
            tile_max = tl.max(scores, axis=1)
            new_max = tl.maximum(max_value, tile_max)
            alpha = tl.math.exp2(max_value - new_max)
            weights = tl.where(
                valid[None, :], tl.math.exp2(scores - new_max[:, None]), 0.0
            )
            value_tile = tl.load(
                v_cache_ptr
                + token_page[:, None] * stride_v_block
                + token_off[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            accumulator = accumulator * alpha[:, None] + tl.dot(
                weights.to(value_tile.dtype), value_tile, out_dtype=tl.float32
            )
            normalizer = normalizer * alpha + tl.sum(weights, axis=1)
            max_value = new_max
        tail_start = visible_blocks * COMPRESS_RATIO
        tail_len = seq_len - tail_start
        if split_id == 0 and tail_len > 0:
            t_offs = tl.arange(0, 16)
            t_valid = req_valid & (t_offs < tail_len)
            t_token = tail_start + t_offs
            t_page_l = t_token // PAGE_SIZE
            t_page_off = t_token % PAGE_SIZE
            t_valid &= t_page_l < page_table_width
            t_phys = tl.load(
                req_table_base + tl.minimum(t_page_l, page_table_width - 1),
                mask=t_valid,
                other=-1,
            )
            t_valid &= (t_phys >= 0) & (t_phys < num_cache_blocks)
            t_safe = tl.maximum(t_phys, 0).to(tl.int64)
            k_tail = tl.load(
                k_cache_ptr
                + t_safe[None, :] * stride_k_block
                + t_page_off[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=t_valid[None, :],
                other=0.0,
            )
            scores = tl.dot(query, k_tail, out_dtype=tl.float32) * score_scale
            scores = tl.where(t_valid[None, :], scores, -float("inf"))
            tile_max = tl.max(scores, axis=1)
            new_max = tl.maximum(max_value, tile_max)
            alpha = tl.math.exp2(max_value - new_max)
            weights = tl.where(
                t_valid[None, :], tl.math.exp2(scores - new_max[:, None]), 0.0
            )
            v_tail = tl.load(
                v_cache_ptr
                + t_safe[:, None] * stride_v_block
                + t_page_off[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=t_valid[:, None],
                other=0.0,
            )
            accumulator = accumulator * alpha[:, None] + tl.dot(
                weights.to(v_tail.dtype), v_tail, out_dtype=tl.float32
            )
            normalizer = normalizer * alpha + tl.sum(weights, axis=1)
            max_value = new_max
        if not IS_SPLIT:
            safe_norm = tl.where(normalizer[:, None] > 0.0, normalizer[:, None], 1.0)
            result = tl.where(
                normalizer[:, None] > 0.0,
                accumulator / safe_norm,
                0.0,
            ).to(tl.bfloat16)
            if HAS_GATE:
                gate_val = tl.load(
                    output_gate_ptr
                    + row * stride_gate_row
                    + (first_head + head_offsets[:, None]) * stride_gate_head
                    + dim_offsets[None, :],
                    mask=head_offsets[:, None] < GROUP_SIZE,
                    other=0.0,
                )
                sig = tl.sigmoid(gate_val.to(tl.float32)).to(tl.bfloat16)
                result = (result.to(tl.float32) * sig.to(tl.float32)).to(tl.bfloat16)
            if PDL:
                tl.extra.cuda.gdc_launch_dependents()
            tl.store(
                output_ptr
                + row * stride_output_row
                + (first_head + head_offsets[:, None]) * stride_output_head
                + dim_offsets[None, :],
                result,
                mask=head_offsets[:, None] < GROUP_SIZE,
            )
        else:
            has_vals = normalizer > 0.0
            safe_norm = tl.where(has_vals, normalizer, 1.0)
            lse = tl.where(has_vals, max_value + tl.math.log2(safe_norm), -1.0e20)
            out_tile = tl.where(
                has_vals[:, None],
                accumulator / tl.where(has_vals[:, None], normalizer[:, None], 1.0),
                0.0,
            )
            head_ids = first_head + head_offsets
            split_base = (
                (row * NUM_QUERY_HEADS + head_ids) * num_splits + split_id
            )
            if PDL:
                tl.extra.cuda.gdc_launch_dependents()
            tl.store(
                partial_lse_ptr + split_base,
                lse,
                mask=head_offsets < GROUP_SIZE,
            )
            tl.store(
                partial_output_ptr
                + split_base[:, None] * HEAD_DIM
                + dim_offsets[None, :],
                out_tile,
                mask=head_offsets[:, None] < GROUP_SIZE,
            )

    @triton.jit(do_not_specialize=["num_splits"])
    def qsa_sparse_paged_gqa_reduce_kernel(
        partial_output_ptr,
        partial_lse_ptr,
        output_ptr,
        output_gate_ptr,
        stride_output_row,
        stride_output_head,
        stride_gate_row,
        stride_gate_head,
        num_splits,
        NUM_QUERY_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        MAX_SPLITS: tl.constexpr,
        HAS_GATE: tl.constexpr,
        PDL: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        dim_offsets = tl.arange(0, HEAD_DIM)
        splits = tl.arange(0, MAX_SPLITS)
        in_range = splits < num_splits
        base = (row * NUM_QUERY_HEADS + head) * num_splits
        if PDL:
            tl.extra.cuda.gdc_wait()
        lse = tl.load(partial_lse_ptr + base + splits, mask=in_range, other=-1.0e20)
        max_lse = tl.max(lse, axis=0)
        valid = in_range & (lse > -1.0e19)
        weights = tl.where(valid, tl.math.exp2(lse - max_lse), 0.0)
        denom = tl.sum(weights, axis=0)
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        for s in range(0, num_splits):
            lse_s = tl.load(partial_lse_ptr + base + s)
            w_s = tl.where(
                lse_s > -1.0e19,
                tl.math.exp2(lse_s - max_lse),
                0.0,
            )
            part = tl.load(
                partial_output_ptr + (base + s) * HEAD_DIM + dim_offsets
            )
            acc += w_s * part
        result = tl.where(denom > 0.0, acc / tl.where(denom > 0.0, denom, 1.0), 0.0).to(
            tl.bfloat16
        )
        if HAS_GATE:
            gate_val = tl.load(
                output_gate_ptr
                + row * stride_gate_row
                + head * stride_gate_head
                + dim_offsets
            )
            sig = tl.sigmoid(gate_val.to(tl.float32)).to(tl.bfloat16)
            result = (result.to(tl.float32) * sig.to(tl.float32)).to(tl.bfloat16)
        if PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(
            output_ptr
            + row * stride_output_row
            + head * stride_output_head
            + dim_offsets,
            result,
        )

    @triton.jit
    def zero_partial_tail_kernel(
        k_ptr,
        v_ptr,
        block_table_ptr,
        seq_lens_ptr,
        stride_block,
        stride_token,
        stride_head,
        stride_table,
        PAGE_SIZE: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        KV_BLOCK: tl.constexpr,
    ):
        req = tl.program_id(0).to(tl.int64)
        seq_len = tl.load(seq_lens_ptr + req).to(tl.int64)
        block_end = (seq_len + KV_BLOCK - 1) // KV_BLOCK * KV_BLOCK
        cols = tl.arange(0, HEAD_DIM)
        zeros = tl.zeros([HEAD_DIM], dtype=k_ptr.dtype.element_ty)
        for step in tl.static_range(KV_BLOCK - 1):
            position = seq_len + step
            if position < block_end:
                page = tl.load(
                    block_table_ptr + req * stride_table + position // PAGE_SIZE
                ).to(tl.int64)
                base = page * stride_block + (position % PAGE_SIZE) * stride_token
                for head in tl.static_range(NUM_KV_HEADS):
                    tl.store(k_ptr + base + head * stride_head + cols, zeros)
                    tl.store(v_ptr + base + head * stride_head + cols, zeros)

    @triton.jit
    def store_qat_row(dst, x, HEAD_DIM: tl.constexpr):
        groups = tl.reshape(x, (HEAD_DIM // 16, 16))
        abs_x = tl.abs(groups)
        amax = tl.max(tl.where(abs_x == abs_x, abs_x, float("inf")), axis=1)
        scale = tl.clamp(amax * (1.0 / 6.0), 2.0**-9, 448.0).to(tl.float8e4nv)
        scale_bytes = tl.where(
            amax < float("inf"), scale.to(tl.uint8, bitcast=True), 0x7F
        ).to(tl.uint8)
        s = scale.to(tl.float32)[:, None]
        code = (
            (abs_x > 0.25 * s).to(tl.int32)
            + (abs_x >= 0.75 * s).to(tl.int32)
            + (abs_x > 1.25 * s).to(tl.int32)
            + (abs_x >= 1.75 * s).to(tl.int32)
            + (abs_x > 2.5 * s).to(tl.int32)
            + (abs_x >= 3.5 * s).to(tl.int32)
            + (abs_x > 5.0 * s).to(tl.int32)
        )
        sign = (groups.to(tl.int32, bitcast=True) >> 31) & 1
        lo, hi = tl.split(tl.reshape(code | (sign << 3), (HEAD_DIM // 2, 2)))
        tl.store(dst + tl.arange(0, HEAD_DIM // 2), (lo | (hi << 4)).to(tl.uint8))
        tl.store(dst + HEAD_DIM // 2 + tl.arange(0, HEAD_DIM // 16), scale_bytes)

    @triton.jit(do_not_specialize=["num_blocks"])
    def store_nvfp4_kernel(
        cache,
        slots,
        rows,
        stride_block,
        stride_token,
        stride_head,
        stride_row,
        stride_row_head,
        stride_row_dim,
        num_blocks,
        PAGE_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        slot = tl.load(slots + row).to(tl.int64)
        page = slot // PAGE_SIZE
        if slot < 0 or page >= num_blocks:
            return
        dims = tl.arange(0, HEAD_DIM)
        x = tl.load(
            rows
            + row * stride_row
            + head * stride_row_head
            + dims * stride_row_dim
        ).to(tl.float32)
        dst = (
            cache
            + page * stride_block
            + (slot % PAGE_SIZE) * stride_token
            + head * stride_head
        )
        store_qat_row(dst, x, HEAD_DIM)

    @triton.jit
    def qsa_copy_indexer_tail_kernel(
        raw_cache_ptr,
        comp_cache_ptr,
        tail_src_ptr,
        tail_dst_ptr,
        stride_raw,
        stride_comp,
        COMPRESS_RATIO: tl.constexpr,
        HD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        dst = tl.load(tail_dst_ptr + row).to(tl.int64)
        if dst < 0:
            return
        src = tl.load(tail_src_ptr + row).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < HD
        raw_vals = tl.load(
            raw_cache_ptr + src * stride_raw + offs, mask=mask, other=0.0
        )
        tl.store(raw_cache_ptr + dst * stride_raw + offs, raw_vals, mask=mask)
        if (dst % COMPRESS_RATIO) == (COMPRESS_RATIO - 1):
            comp_vals = tl.load(
                comp_cache_ptr + (src // COMPRESS_RATIO) * stride_comp + offs,
                mask=mask,
                other=0.0,
            )
            tl.store(
                comp_cache_ptr + (dst // COMPRESS_RATIO) * stride_comp + offs,
                comp_vals,
                mask=mask,
            )

    @triton.jit
    def gdn_fused_gather_conv_prep_kernel(
        qkv_ptr,
        a_ptr,
        b_ptr,
        rows_ptr,
        cu_ptr,
        w_ptr,
        a_log_ptr,
        dt_bias_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        conv_state_ptr,
        conv_read_state_ptr,
        read_slots_ptr,
        write_slots_ptr,
        stride_qkv,
        stride_a,
        stride_b,
        stride_q,
        stride_k,
        stride_v,
        stride_state_slot,
        stride_state_t,
        stride_state_c,
        stride_rstate_slot,
        stride_rstate_t,
        stride_rstate_c,
        H_K: tl.constexpr,
        H_V: tl.constexpr,
        K_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        BLOCK_T: tl.constexpr,
        HAS_ROWS: tl.constexpr,
        HAS_READ: tl.constexpr,
        WRITE_STATE: tl.constexpr,
    ):
        seq = tl.program_id(0).to(tl.int64)
        tile_t = tl.program_id(1)
        head_id = tl.program_id(2)
        seq_start = tl.load(cu_ptr + seq).to(tl.int64)
        seq_end = tl.load(cu_ptr + seq + 1).to(tl.int64)
        seq_len = seq_end - seq_start
        t0 = tile_t * BLOCK_T
        if t0 >= seq_len:
            return
        t_local = t0 + tl.arange(0, BLOCK_T)
        t_mask = t_local < seq_len
        phase_position = seq_start + t_local
        read_slot = (
            tl.load(read_slots_ptr + seq).to(tl.int64)
            if HAS_READ
            else tl.zeros((), dtype=tl.int64)
        )

        if head_id < H_K:
            d = tl.arange(0, K_DIM)
            for is_k in tl.static_range(2):
                c_base = (is_k * H_K + head_id) * K_DIM + d
                w0 = tl.load(w_ptr + c_base * 4 + 0).to(tl.float32)
                w1 = tl.load(w_ptr + c_base * 4 + 1).to(tl.float32)
                w2 = tl.load(w_ptr + c_base * 4 + 2).to(tl.float32)
                w3 = tl.load(w_ptr + c_base * 4 + 3).to(tl.float32)
                acc = tl.zeros((BLOCK_T, K_DIM), dtype=tl.float32)
                for tap in tl.static_range(4):
                    src_local = t_local - (3 - tap)
                    in_seq = t_mask & (src_local >= 0)
                    safe_phase = tl.where(in_seq, seq_start + src_local, 0)
                    src_row = (
                        tl.load(rows_ptr + safe_phase, mask=in_seq, other=0).to(
                            tl.int64
                        )
                        if HAS_ROWS
                        else safe_phase
                    )
                    x_val = tl.load(
                        qkv_ptr + src_row[:, None] * stride_qkv + c_base[None, :],
                        mask=in_seq[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    if HAS_READ:
                        from_state = t_mask & (src_local < 0)
                        st_index = tl.where(from_state, 3 + src_local, 0).to(tl.int64)
                        st_val = tl.load(
                            conv_read_state_ptr
                            + read_slot * stride_rstate_slot
                            + st_index[:, None] * stride_rstate_t
                            + c_base[None, :] * stride_rstate_c,
                            mask=from_state[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        x_val = tl.where(from_state[:, None], st_val, x_val)
                    wt = (
                        w0
                        if tap == 0
                        else (w1 if tap == 1 else (w2 if tap == 2 else w3))
                    )
                    acc += x_val * wt[None, :]
                conv = (acc * tl.sigmoid(acc)).to(q_ptr.dtype.element_ty).to(tl.float32)
                inv = tl.rsqrt(tl.sum(conv * conv, axis=1) + 1e-6)
                normed = (conv * inv[:, None]).to(q_ptr.dtype.element_ty)
                if is_k == 0:
                    tl.store(
                        q_ptr
                        + phase_position[:, None] * stride_q
                        + head_id * K_DIM
                        + d[None, :],
                        normed,
                        mask=t_mask[:, None],
                    )
                else:
                    tl.store(
                        k_ptr
                        + phase_position[:, None] * stride_k
                        + head_id * K_DIM
                        + d[None, :],
                        normed,
                        mask=t_mask[:, None],
                    )
                if WRITE_STATE and t0 + BLOCK_T >= seq_len:
                    slot = tl.load(write_slots_ptr + seq).to(tl.int64)
                    for step in tl.static_range(3):
                        src_l = seq_len - 3 + step
                        valid_s = src_l >= 0
                        safe_p = tl.where(valid_s, seq_start + src_l, 0)
                        s_row = (
                            tl.load(rows_ptr + safe_p, mask=valid_s, other=0).to(
                                tl.int64
                            )
                            if HAS_ROWS
                            else safe_p
                        )
                        sv = tl.load(
                            qkv_ptr + s_row * stride_qkv + c_base,
                            mask=valid_s,
                            other=0.0,
                        )
                        if HAS_READ:
                            old_step = tl.where(valid_s, 0, 3 + src_l).to(tl.int64)
                            old_sv = tl.load(
                                conv_read_state_ptr
                                + read_slot * stride_rstate_slot
                                + old_step * stride_rstate_t
                                + c_base * stride_rstate_c,
                                mask=~valid_s,
                                other=0.0,
                            )
                            sv = tl.where(valid_s, sv, old_sv)
                        tl.store(
                            conv_state_ptr
                            + slot * stride_state_slot
                            + step * stride_state_t
                            + c_base * stride_state_c,
                            sv,
                        )
        else:
            hv = head_id - H_K
            d = tl.arange(0, V_DIM)
            c_base = 2 * H_K * K_DIM + hv * V_DIM + d
            w0 = tl.load(w_ptr + c_base * 4 + 0).to(tl.float32)
            w1 = tl.load(w_ptr + c_base * 4 + 1).to(tl.float32)
            w2 = tl.load(w_ptr + c_base * 4 + 2).to(tl.float32)
            w3 = tl.load(w_ptr + c_base * 4 + 3).to(tl.float32)
            acc = tl.zeros((BLOCK_T, V_DIM), dtype=tl.float32)
            for tap in tl.static_range(4):
                src_local = t_local - (3 - tap)
                in_seq = t_mask & (src_local >= 0)
                safe_phase = tl.where(in_seq, seq_start + src_local, 0)
                src_row = (
                    tl.load(rows_ptr + safe_phase, mask=in_seq, other=0).to(tl.int64)
                    if HAS_ROWS
                    else safe_phase
                )
                x_val = tl.load(
                    qkv_ptr + src_row[:, None] * stride_qkv + c_base[None, :],
                    mask=in_seq[:, None],
                    other=0.0,
                ).to(tl.float32)
                if HAS_READ:
                    from_state = t_mask & (src_local < 0)
                    st_index = tl.where(from_state, 3 + src_local, 0).to(tl.int64)
                    st_val = tl.load(
                        conv_read_state_ptr
                        + read_slot * stride_rstate_slot
                        + st_index[:, None] * stride_rstate_t
                        + c_base[None, :] * stride_rstate_c,
                        mask=from_state[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    x_val = tl.where(from_state[:, None], st_val, x_val)
                wt = w0 if tap == 0 else (w1 if tap == 1 else (w2 if tap == 2 else w3))
                acc += x_val * wt[None, :]
            conv_v = (acc * tl.sigmoid(acc)).to(v_ptr.dtype.element_ty)
            tl.store(
                v_ptr
                + phase_position[:, None] * stride_v
                + hv * V_DIM
                + d[None, :],
                conv_v,
                mask=t_mask[:, None],
            )
            if WRITE_STATE and t0 + BLOCK_T >= seq_len:
                slot = tl.load(write_slots_ptr + seq).to(tl.int64)
                for step in tl.static_range(3):
                    src_l = seq_len - 3 + step
                    valid_s = src_l >= 0
                    safe_p = tl.where(valid_s, seq_start + src_l, 0)
                    s_row = (
                        tl.load(rows_ptr + safe_p, mask=valid_s, other=0).to(tl.int64)
                        if HAS_ROWS
                        else safe_p
                    )
                    sv = tl.load(
                        qkv_ptr + s_row * stride_qkv + c_base,
                        mask=valid_s,
                        other=0.0,
                    )
                    if HAS_READ:
                        old_step = tl.where(valid_s, 0, 3 + src_l).to(tl.int64)
                        old_sv = tl.load(
                            conv_read_state_ptr
                            + read_slot * stride_rstate_slot
                            + old_step * stride_rstate_t
                            + c_base * stride_rstate_c,
                            mask=~valid_s,
                            other=0.0,
                        )
                        sv = tl.where(valid_s, sv, old_sv)
                    tl.store(
                        conv_state_ptr
                        + slot * stride_state_slot
                        + step * stride_state_t
                        + c_base * stride_state_c,
                        sv,
                    )
            a_log_val = tl.load(a_log_ptr + hv).to(tl.float32)
            dt_bias_val = tl.load(dt_bias_ptr + hv).to(tl.float32)
            row_cur = (
                tl.load(rows_ptr + phase_position, mask=t_mask, other=0).to(tl.int64)
                if HAS_ROWS
                else phase_position
            )
            a_val = tl.load(
                a_ptr + row_cur * stride_a + hv, mask=t_mask, other=0.0
            ).to(tl.float32)
            b_val = tl.load(
                b_ptr + row_cur * stride_b + hv, mask=t_mask, other=0.0
            ).to(tl.float32)
            x_gate = a_val + dt_bias_val
            softplus = tl.where(
                x_gate > 0,
                x_gate + tl.log(1.0 + tl.exp(-x_gate)),
                tl.log(1.0 + tl.exp(x_gate)),
            )
            softplus = tl.where(x_gate <= 20.0, softplus, x_gate)
            g_val = tl.exp(-tl.exp(a_log_val) * softplus)
            beta_val = tl.sigmoid(b_val)
            tl.store(g_ptr + phase_position * H_V + hv, g_val, mask=t_mask)
            tl.store(beta_ptr + phase_position * H_V + hv, beta_val, mask=t_mask)

    @triton.jit
    def gdn_scatter_gated_norm_kernel(
        core_ptr,
        rows_ptr,
        z_ptr,
        w_ptr,
        out_ptr,
        stride_core,
        stride_z,
        stride_out,
        eps,
        HEADS: tl.constexpr,
        D: tl.constexpr,
        HEADS_PER_BLOCK: tl.constexpr,
        HAS_ROWS: tl.constexpr,
        PDL: tl.constexpr,
    ):
        src_row = tl.program_id(0).to(tl.int64)
        dst_row = tl.load(rows_ptr + src_row).to(tl.int64) if HAS_ROWS else src_row
        h_offs = tl.program_id(1).to(tl.int64) * HEADS_PER_BLOCK + tl.arange(
            0, HEADS_PER_BLOCK
        )
        d_offs = tl.arange(0, D)
        mask = (h_offs < HEADS)[:, None]
        offsets = h_offs[:, None] * D + d_offs[None, :]
        w = tl.load(w_ptr + d_offs).to(tl.float32)
        if PDL:
            tl.extra.cuda.gdc_wait()
        x = tl.load(
            core_ptr + src_row * stride_core + offsets, mask=mask, other=0.0
        ).to(tl.float32)
        z = tl.load(
            z_ptr + dst_row * stride_z + offsets, mask=mask, other=0.0
        ).to(tl.float32)
        normed = (
            x
            * tl.math.rsqrt(tl.sum(x * x, axis=1) / D + eps)[:, None]
            * w[None, :]
        )
        gated = (normed * tl.sigmoid(z)).to(out_ptr.dtype.element_ty)
        if PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(out_ptr + dst_row * stride_out + offsets, gated, mask=mask)

    @triton.jit
    def gdn_suffix1_readonly_kernel(
        qkv_ptr,
        a_ptr,
        b_ptr,
        rows_ptr,
        read_slots_ptr,
        conv_w_ptr,
        conv_state_ptr,
        a_log_ptr,
        dt_bias_ptr,
        gdn_state_ptr,
        z_ptr,
        norm_w_ptr,
        out_ptr,
        stride_qkv,
        stride_a,
        stride_b,
        stride_z,
        stride_out,
        stride_cs_slot,
        stride_cs_t,
        stride_cs_c,
        stride_gs_slot,
        scale,
        eps,
        H_K: tl.constexpr,
        H_V: tl.constexpr,
        K_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        BV: tl.constexpr,
        HAS_ROWS: tl.constexpr,
        WRITE_STATE: tl.constexpr,
        WRITE_OUT: tl.constexpr,
    ):
        seq_head = tl.program_id(0)
        seq = (seq_head // H_V).to(tl.int64)
        hv = seq_head % H_V
        hk = hv // (H_V // H_K)
        row = tl.load(rows_ptr + seq).to(tl.int64) if HAS_ROWS else seq
        slot = tl.load(read_slots_ptr + seq).to(tl.int64)
        if slot < 0:
            if WRITE_OUT:
                offs_v = tl.arange(0, V_DIM)
                tl.store(
                    out_ptr + row * stride_out + hv * V_DIM + offs_v,
                    tl.zeros([V_DIM], dtype=out_ptr.dtype.element_ty),
                )
            return
        offs_k = tl.arange(0, K_DIM)
        cs_base = conv_state_ptr + slot * stride_cs_slot
        qkv_row = qkv_ptr + row * stride_qkv

        cq = hk * K_DIM + offs_k
        q_acc = (
            tl.load(cs_base + 0 * stride_cs_t + cq * stride_cs_c).to(tl.float32)
            * tl.load(conv_w_ptr + cq * 4 + 0).to(tl.float32)
            + tl.load(cs_base + 1 * stride_cs_t + cq * stride_cs_c).to(tl.float32)
            * tl.load(conv_w_ptr + cq * 4 + 1).to(tl.float32)
            + tl.load(cs_base + 2 * stride_cs_t + cq * stride_cs_c).to(tl.float32)
            * tl.load(conv_w_ptr + cq * 4 + 2).to(tl.float32)
            + tl.load(qkv_row + cq).to(tl.float32)
            * tl.load(conv_w_ptr + cq * 4 + 3).to(tl.float32)
        )
        q = (q_acc * tl.sigmoid(q_acc)).to(tl.bfloat16).to(tl.float32)
        q = (q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)).to(tl.bfloat16).to(
            tl.float32
        ) * scale

        ck = (H_K + hk) * K_DIM + offs_k
        k_acc = (
            tl.load(cs_base + 0 * stride_cs_t + ck * stride_cs_c).to(tl.float32)
            * tl.load(conv_w_ptr + ck * 4 + 0).to(tl.float32)
            + tl.load(cs_base + 1 * stride_cs_t + ck * stride_cs_c).to(tl.float32)
            * tl.load(conv_w_ptr + ck * 4 + 1).to(tl.float32)
            + tl.load(cs_base + 2 * stride_cs_t + ck * stride_cs_c).to(tl.float32)
            * tl.load(conv_w_ptr + ck * 4 + 2).to(tl.float32)
            + tl.load(qkv_row + ck).to(tl.float32)
            * tl.load(conv_w_ptr + ck * 4 + 3).to(tl.float32)
        )
        k = (k_acc * tl.sigmoid(k_acc)).to(tl.bfloat16).to(tl.float32)
        k = (k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)).to(tl.bfloat16).to(
            tl.float32
        )

        a_val = tl.load(a_ptr + row * stride_a + hv).to(tl.float32) + tl.load(
            dt_bias_ptr + hv
        ).to(tl.float32)
        softplus = tl.where(
            a_val > 0,
            a_val + tl.log(1.0 + tl.exp(-a_val)),
            tl.log(1.0 + tl.exp(a_val)),
        )
        decay = tl.exp(
            -tl.exp(tl.load(a_log_ptr + hv).to(tl.float32))
            * tl.where(a_val <= 20.0, softplus, a_val)
        )
        beta = tl.sigmoid(tl.load(b_ptr + row * stride_b + hv).to(tl.float32))

        gs_base = gdn_state_ptr + slot * stride_gs_slot + hv * V_DIM * K_DIM
        sum_sq = tl.zeros((), dtype=tl.float32)
        for vb in tl.static_range(V_DIM // BV):
            ov = vb * BV + tl.arange(0, BV)
            cv = 2 * H_K * K_DIM + hv * V_DIM + ov
            v_acc = (
                tl.load(cs_base + 0 * stride_cs_t + cv * stride_cs_c).to(tl.float32)
                * tl.load(conv_w_ptr + cv * 4 + 0).to(tl.float32)
                + tl.load(cs_base + 1 * stride_cs_t + cv * stride_cs_c).to(tl.float32)
                * tl.load(conv_w_ptr + cv * 4 + 1).to(tl.float32)
                + tl.load(cs_base + 2 * stride_cs_t + cv * stride_cs_c).to(tl.float32)
                * tl.load(conv_w_ptr + cv * 4 + 2).to(tl.float32)
                + tl.load(qkv_row + cv).to(tl.float32)
                * tl.load(conv_w_ptr + cv * 4 + 3).to(tl.float32)
            )
            v = (v_acc * tl.sigmoid(v_acc)).to(tl.bfloat16).to(tl.float32)
            state = (
                tl.load(gs_base + ov[:, None] * K_DIM + offs_k[None, :]).to(tl.float32)
                * decay
            )
            dv = (v - tl.sum(state * k[None, :], axis=1)) * beta
            state = state + dv[:, None] * k[None, :]
            if WRITE_STATE:
                tl.store(
                    gs_base + ov[:, None] * K_DIM + offs_k[None, :],
                    state.to(gdn_state_ptr.dtype.element_ty),
                )
            if WRITE_OUT:
                o_blk = tl.sum(state * q[None, :], axis=1).to(tl.bfloat16)
                tl.store(out_ptr + row * stride_out + hv * V_DIM + ov, o_blk)
                of = o_blk.to(tl.float32)
                sum_sq += tl.sum(of * of, axis=0)
        if WRITE_OUT:
            offs_v = tl.arange(0, V_DIM)
            o_full = tl.load(out_ptr + row * stride_out + hv * V_DIM + offs_v).to(
                tl.float32
            )
            z_full = tl.load(z_ptr + row * stride_z + hv * V_DIM + offs_v).to(
                tl.float32
            )
            nw = tl.load(norm_w_ptr + offs_v).to(tl.float32)
            rrms = tl.rsqrt(sum_sq / V_DIM + eps)
            gated = (o_full * rrms * nw * tl.sigmoid(z_full)).to(
                out_ptr.dtype.element_ty
            )
            tl.store(out_ptr + row * stride_out + hv * V_DIM + offs_v, gated)

    @triton.jit
    def gdn_conv_state_shift_kernel(
        qkv_ptr,
        rows_ptr,
        slots_ptr,
        conv_state_ptr,
        stride_qkv,
        stride_cs_slot,
        stride_cs_t,
        stride_cs_c,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_ROWS: tl.constexpr,
    ):
        seq = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        offs = blk * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < C
        row = tl.load(rows_ptr + seq).to(tl.int64) if HAS_ROWS else seq
        slot = tl.load(slots_ptr + seq).to(tl.int64)
        if slot < 0:
            return
        cs_base = conv_state_ptr + slot * stride_cs_slot
        c1 = tl.load(cs_base + 1 * stride_cs_t + offs * stride_cs_c, mask=mask)
        c2 = tl.load(cs_base + 2 * stride_cs_t + offs * stride_cs_c, mask=mask)
        c_new = tl.load(qkv_ptr + row * stride_qkv + offs, mask=mask)
        tl.store(cs_base + 0 * stride_cs_t + offs * stride_cs_c, c1, mask=mask)
        tl.store(cs_base + 1 * stride_cs_t + offs * stride_cs_c, c2, mask=mask)
        tl.store(cs_base + 2 * stride_cs_t + offs * stride_cs_c, c_new, mask=mask)

    @triton.jit
    def gdn_decode_conv_silu_kernel(
        qkv_ptr,
        rows_ptr,
        slots_ptr,
        conv_w_ptr,
        conv_state_ptr,
        out_ptr,
        stride_qkv,
        stride_out,
        stride_cs_slot,
        stride_cs_t,
        stride_cs_c,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_ROWS: tl.constexpr,
    ):
        seq = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        offs = blk * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < C
        row = tl.load(rows_ptr + seq).to(tl.int64) if HAS_ROWS else seq
        slot = tl.load(slots_ptr + seq).to(tl.int64)
        if slot < 0:
            tl.store(
                out_ptr + seq * stride_out + offs,
                tl.zeros([BLOCK_C], dtype=out_ptr.dtype.element_ty),
                mask=mask,
            )
            return
        cs_base = conv_state_ptr + slot * stride_cs_slot
        c0 = tl.load(cs_base + 0 * stride_cs_t + offs * stride_cs_c, mask=mask)
        c1 = tl.load(cs_base + 1 * stride_cs_t + offs * stride_cs_c, mask=mask)
        c2 = tl.load(cs_base + 2 * stride_cs_t + offs * stride_cs_c, mask=mask)
        c_new = tl.load(qkv_ptr + row * stride_qkv + offs, mask=mask)
        w0 = tl.load(conv_w_ptr + offs * 4 + 0, mask=mask).to(tl.float32)
        w1 = tl.load(conv_w_ptr + offs * 4 + 1, mask=mask).to(tl.float32)
        w2 = tl.load(conv_w_ptr + offs * 4 + 2, mask=mask).to(tl.float32)
        w3 = tl.load(conv_w_ptr + offs * 4 + 3, mask=mask).to(tl.float32)
        acc = (
            c0.to(tl.float32) * w0
            + c1.to(tl.float32) * w1
            + c2.to(tl.float32) * w2
            + c_new.to(tl.float32) * w3
        )
        y = (acc * tl.sigmoid(acc)).to(out_ptr.dtype.element_ty)
        tl.store(cs_base + 0 * stride_cs_t + offs * stride_cs_c, c1, mask=mask)
        tl.store(cs_base + 1 * stride_cs_t + offs * stride_cs_c, c2, mask=mask)
        tl.store(cs_base + 2 * stride_cs_t + offs * stride_cs_c, c_new, mask=mask)
        tl.store(out_ptr + seq * stride_out + offs, y, mask=mask)

    @triton.jit(do_not_specialize=["stride_bitmap", "max_blocks"])
    def qsa_group_union_mark_kernel(
        indices_ptr,
        positions_ptr,
        group_starts_ptr,
        group_lens_ptr,
        bitmap_ptr,
        stride_indices,
        stride_bitmap,
        max_blocks,
        BLOCK_TOPK: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
    ):
        group_id = tl.program_id(0).to(tl.int64)
        q_local = tl.program_id(1)
        group_len = tl.load(group_lens_ptr + group_id)
        if q_local >= group_len:
            return
        row = tl.load(group_starts_ptr + group_id).to(tl.int64) + q_local
        position = tl.load(positions_ptr + row).to(tl.int32)
        visible = tl.maximum(position + 1, 0) // COMPRESS_RATIO
        num_selected = tl.minimum(visible, BLOCK_TOPK)
        bit = 1 << q_local
        bitmap_base = bitmap_ptr + group_id * stride_bitmap
        indices_base = indices_ptr + row * stride_indices
        offs = tl.arange(0, 128)
        for start in tl.static_range(0, BLOCK_TOPK, 128):
            k = start + offs
            valid = k < num_selected
            block_id = tl.load(indices_base + k, mask=valid, other=-1)
            valid &= (block_id >= 0) & (block_id < max_blocks)
            tl.atomic_or(
                bitmap_base + tl.where(valid, block_id, 0), bit, mask=valid
            )

    @triton.jit(do_not_specialize=["stride_bitmap", "stride_out", "max_blocks"])
    def qsa_group_union_compact_kernel(
        bitmap_ptr,
        union_ids_ptr,
        union_masks_ptr,
        union_counts_ptr,
        stride_bitmap,
        stride_out,
        max_blocks,
        TILE_B: tl.constexpr,
    ):
        group_id = tl.program_id(0).to(tl.int64)
        bitmap_base = bitmap_ptr + group_id * stride_bitmap
        id_base = union_ids_ptr + group_id * stride_out
        mask_base = union_masks_ptr + group_id * stride_out
        offs = tl.arange(0, TILE_B)
        cursor = tl.zeros((), dtype=tl.int32)
        for start in range(0, max_blocks, TILE_B):
            b = start + offs
            valid = b < max_blocks
            entry = tl.load(bitmap_base + b, mask=valid, other=0)
            nonzero = valid & (entry != 0)
            nonzero_i = nonzero.to(tl.int32)
            count = tl.sum(nonzero_i, axis=0)
            if count > 0:
                slot = cursor + tl.cumsum(nonzero_i, axis=0) - 1
                tl.store(id_base + slot, b, mask=nonzero)
                tl.store(mask_base + slot, entry, mask=nonzero)
                cursor += count
                tl.store(bitmap_base + b, 0, mask=nonzero)
        tl.store(union_counts_ptr + group_id, cursor)

    @triton.jit(
        do_not_specialize=[
            "stride_union",
            "stride_table_req",
            "num_cache_blocks",
            "num_requests",
            "page_table_width",
        ]
    )
    def qsa_grouped_sparse_gqa_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        union_ids_ptr,
        union_masks_ptr,
        union_counts_ptr,
        group_starts_ptr,
        group_lens_ptr,
        group_reqs_ptr,
        positions_ptr,
        block_table_ptr,
        output_ptr,
        output_gate_ptr,
        softmax_scale,
        stride_q_row,
        stride_q_head,
        stride_k_block,
        stride_k_token,
        stride_k_head,
        stride_v_block,
        stride_v_token,
        stride_v_head,
        stride_union,
        stride_table_req,
        stride_output_row,
        stride_output_head,
        stride_gate_row,
        stride_gate_head,
        num_cache_blocks,
        num_requests,
        page_table_width,
        COMPRESS_RATIO: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        G: tl.constexpr,
        BLOCKS_PER_TILE: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        TAIL_W: tl.constexpr,
    ):
        group_id = tl.program_id(0).to(tl.int64)
        kv_head = tl.program_id(1)
        group_start = tl.load(group_starts_ptr + group_id).to(tl.int64)
        group_len = tl.load(group_lens_ptr + group_id).to(tl.int32)
        req = tl.load(group_reqs_ptr + group_id).to(tl.int64)
        req_valid = (req >= 0) & (req < num_requests)
        safe_req = tl.minimum(tl.maximum(req, 0), num_requests - 1)
        num_union = tl.load(union_counts_ptr + group_id).to(tl.int32)

        M_ROWS: tl.constexpr = G * GROUP_SIZE
        m_offs = tl.arange(0, M_ROWS)
        q_local = m_offs // GROUP_SIZE
        head_in_group = m_offs % GROUP_SIZE
        q_valid = req_valid & (q_local < group_len)
        q_rows = group_start + tl.where(q_valid, q_local, 0)
        q_heads = kv_head * GROUP_SIZE + head_in_group
        d_offs = tl.arange(0, HEAD_DIM)

        query = tl.load(
            q_ptr
            + q_rows[:, None] * stride_q_row
            + q_heads[:, None] * stride_q_head
            + d_offs[None, :],
            mask=q_valid[:, None],
            other=0.0,
        )
        q_bit = (1 << q_local).to(tl.int32)
        max_val = tl.full((M_ROWS,), -1.0e20, dtype=tl.float32)
        norm = tl.zeros((M_ROWS,), dtype=tl.float32)
        acc = tl.zeros((M_ROWS, HEAD_DIM), dtype=tl.float32)
        score_scale = softmax_scale * 1.4426950408889634

        blk_offs = tl.arange(0, BLOCKS_PER_TILE)
        sub_offs = tl.arange(0, COMPRESS_RATIO)
        PAGE_BLOCKS: tl.constexpr = PAGE_SIZE // COMPRESS_RATIO
        TILE_TOKENS: tl.constexpr = BLOCKS_PER_TILE * COMPRESS_RATIO
        req_table_base = block_table_ptr + safe_req * stride_table_req
        uid_base = union_ids_ptr + group_id * stride_union
        umk_base = union_masks_ptr + group_id * stride_union
        tile_end = tl.cdiv(num_union, BLOCKS_PER_TILE)

        for tile in tl.range(0, tile_end, 1, num_stages=NUM_STAGES):
            b_offset = tile * BLOCKS_PER_TILE + blk_offs
            b_valid = req_valid & (b_offset < num_union)
            blk_id = tl.load(uid_base + b_offset, mask=b_valid, other=0)
            blk_mask = tl.load(umk_base + b_offset, mask=b_valid, other=0)
            logical_page = blk_id // PAGE_BLOCKS
            page_blk_off = (blk_id % PAGE_BLOCKS) * COMPRESS_RATIO
            page_valid = b_valid & (blk_id >= 0) & (logical_page < page_table_width)
            safe_page = tl.minimum(tl.maximum(logical_page, 0), page_table_width - 1)
            phys_page = tl.load(
                req_table_base + safe_page,
                mask=page_valid,
                other=-1,
            ).to(tl.int64)
            block_valid = page_valid & (phys_page >= 0) & (phys_page < num_cache_blocks)
            safe_phys = tl.where(block_valid, phys_page, 0)
            token_page = tl.reshape(
                tl.broadcast_to(safe_phys[:, None], (BLOCKS_PER_TILE, COMPRESS_RATIO)),
                (TILE_TOKENS,),
            )
            token_off = tl.reshape(
                tl.where(block_valid, page_blk_off, 0)[:, None] + sub_offs[None, :],
                (TILE_TOKENS,),
            )
            token_mask = tl.reshape(
                tl.broadcast_to(
                    tl.where(block_valid, blk_mask, 0)[:, None],
                    (BLOCKS_PER_TILE, COMPRESS_RATIO),
                ),
                (TILE_TOKENS,),
            )
            token_valid = tl.reshape(
                tl.broadcast_to(
                    block_valid[:, None], (BLOCKS_PER_TILE, COMPRESS_RATIO)
                ),
                (TILE_TOKENS,),
            )
            k_tile = tl.load(
                k_cache_ptr
                + token_page[:, None] * stride_k_block
                + token_off[:, None] * stride_k_token
                + kv_head * stride_k_head
                + d_offs[None, :],
                mask=token_valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            scores = tl.dot(query, tl.trans(k_tile), out_dtype=tl.float32) * score_scale
            member = q_valid[:, None] & ((token_mask[None, :] & q_bit[:, None]) != 0)
            scores = tl.where(member, scores, -float("inf"))
            t_max = tl.max(scores, axis=1)
            new_max = tl.maximum(max_val, t_max)
            alpha = tl.math.exp2(max_val - new_max)
            weights = tl.where(member, tl.math.exp2(scores - new_max[:, None]), 0.0)
            v_tile = tl.load(
                v_cache_ptr
                + token_page[:, None] * stride_v_block
                + token_off[:, None] * stride_v_token
                + kv_head * stride_v_head
                + d_offs[None, :],
                mask=token_valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            acc = acc * alpha[:, None] + tl.dot(
                weights.to(v_tile.dtype), v_tile, out_dtype=tl.float32
            )
            norm = norm * alpha + tl.sum(weights, axis=1)
            max_val = new_max

        q_position = tl.load(positions_ptr + q_rows, mask=q_valid, other=0).to(tl.int32)
        q_tail_lo = ((q_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
        has_group = req_valid & (group_len > 0)
        first_position = tl.load(
            positions_ptr + group_start, mask=has_group, other=0
        ).to(tl.int32)
        last_position = tl.load(
            positions_ptr + group_start + tl.maximum(group_len - 1, 0),
            mask=has_group,
            other=-1,
        ).to(tl.int32)
        tail_base = ((first_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
        t_offs = tl.arange(0, TAIL_W)
        t_token = tail_base + t_offs
        t_in_range = has_group & (t_token >= 0) & (t_token <= last_position)
        t_page_l = t_token // PAGE_SIZE
        t_page_off = t_token % PAGE_SIZE
        t_page_valid = t_in_range & (t_page_l >= 0) & (t_page_l < page_table_width)
        t_safe_page = tl.minimum(tl.maximum(t_page_l, 0), page_table_width - 1)
        t_phys = tl.load(
            req_table_base + t_safe_page,
            mask=t_page_valid,
            other=-1,
        ).to(tl.int64)
        t_valid = t_page_valid & (t_phys >= 0) & (t_phys < num_cache_blocks)
        t_safe_phys = tl.where(t_valid, t_phys, 0)
        t_safe_off = tl.where(t_valid, t_page_off, 0)
        k_tail = tl.load(
            k_cache_ptr
            + t_safe_phys[:, None] * stride_k_block
            + t_safe_off[:, None] * stride_k_token
            + kv_head * stride_k_head
            + d_offs[None, :],
            mask=t_valid[:, None],
            other=0.0,
        )
        scores = tl.dot(query, tl.trans(k_tail), out_dtype=tl.float32) * score_scale
        tail_member = (
            q_valid[:, None]
            & t_valid[None, :]
            & (t_token[None, :] >= q_tail_lo[:, None])
            & (t_token[None, :] <= q_position[:, None])
        )
        scores = tl.where(tail_member, scores, -float("inf"))
        t_max = tl.max(scores, axis=1)
        new_max = tl.maximum(max_val, t_max)
        alpha = tl.math.exp2(max_val - new_max)
        weights = tl.where(tail_member, tl.math.exp2(scores - new_max[:, None]), 0.0)
        v_tail = tl.load(
            v_cache_ptr
            + t_safe_phys[:, None] * stride_v_block
            + t_safe_off[:, None] * stride_v_token
            + kv_head * stride_v_head
            + d_offs[None, :],
            mask=t_valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(
            weights.to(v_tail.dtype), v_tail, out_dtype=tl.float32
        )
        norm = norm * alpha + tl.sum(weights, axis=1)

        safe_norm = tl.where(norm[:, None] > 0.0, norm[:, None], 1.0)
        result = tl.where(norm[:, None] > 0.0, acc / safe_norm, 0.0).to(tl.bfloat16)
        if HAS_GATE:
            gv = tl.load(
                output_gate_ptr
                + q_rows[:, None] * stride_gate_row
                + q_heads[:, None] * stride_gate_head
                + d_offs[None, :],
                mask=q_valid[:, None],
                other=0.0,
            )
            sig = tl.sigmoid(gv.to(tl.float32)).to(tl.bfloat16)
            result = (result.to(tl.float32) * sig.to(tl.float32)).to(tl.bfloat16)
        tl.store(
            output_ptr
            + q_rows[:, None] * stride_output_row
            + q_heads[:, None] * stride_output_head
            + d_offs[None, :],
            result,
            mask=q_valid[:, None],
        )

    _KERNELS.update(
        grouped_gemma_rmsnorm=grouped_gemma_rmsnorm_kernel,
        hc_silu=hc_silu_kernel,
        hc_gate_mix=hc_gate_mix_kernel,
        hc_up_gate_mix_triton=hc_up_gate_mix_triton_kernel,
        hc_combine=hc_combine_kernel,
        hc_combine_norm=hc_combine_norm_kernel,
        ple_ngram_ids=ple_ngram_ids_kernel,
        ple_lookup_uva_fp8=ple_lookup_uva_fp8_kernel,
        ple_gate=ple_gate_kernel,
        ple_conv_phase=ple_conv_phase_kernel,
        ple_conv_writeback_phase=ple_conv_writeback_phase_kernel,
        qsa_index_q_norm_rope=qsa_index_q_norm_rope_kernel,
        qsa_scatter_raw_k=qsa_scatter_raw_k_kernel,
        qsa_compress_k=qsa_compress_k_kernel,
        qsa_copy_indexer_tail=qsa_copy_indexer_tail_kernel,
        qsa_mqa_paged_prefill=qsa_mqa_paged_prefill_kernel,
        qsa_sparse_paged_gqa_splitk=qsa_sparse_paged_gqa_splitk_kernel,
        qsa_sparse_paged_gqa_reduce=qsa_sparse_paged_gqa_reduce_kernel,
        qsa_group_union_mark=qsa_group_union_mark_kernel,
        qsa_group_union_compact=qsa_group_union_compact_kernel,
        qsa_grouped_sparse_gqa=qsa_grouped_sparse_gqa_kernel,
        zero_partial_tail=zero_partial_tail_kernel,
        store_nvfp4=store_nvfp4_kernel,
        gdn_fused_gather_conv_prep=gdn_fused_gather_conv_prep_kernel,
        gdn_scatter_gated_norm=gdn_scatter_gated_norm_kernel,
        gdn_suffix1_readonly=gdn_suffix1_readonly_kernel,
        gdn_conv_state_shift=gdn_conv_state_shift_kernel,
        gdn_decode_conv_silu=gdn_decode_conv_silu_kernel,
    )
    return _KERNELS


def _split_block_output(block_output):
    if not isinstance(block_output, GatedSharedMoEOutput):
        return block_output, None, None, 0, 0
    return (
        block_output.routed,
        block_output.shared,
        block_output.shared_gate,
        block_output.shared.stride(0),
        block_output.shared_gate.stride(0),
    )


def grouped_gemma_rmsnorm(x, weight, eps: float, num_streams: int):
    """Per-stream Gemma RMSNorm over (rows, num_streams * hidden)."""
    rows, width = x.shape
    y = x.new_empty(x.shape)
    if rows == 0:
        return y
    group_dim = width // num_streams
    w_shared = weight.numel() == group_dim
    pdl = pdl_enabled(x.device, rows)
    launch_triton(
        _kernels()["grouped_gemma_rmsnorm"],
        (rows * num_streams,),
        (x, weight, y, x.stride(0), y.stride(0)),
        key=(width, num_streams, w_shared, eps, pdl),
        kwargs=dict(
            DIM=width,
            NUM_GROUPS=num_streams,
            W_SHARED=w_shared,
            EPS=eps,
            PDL=pdl,
            launch_pdl=pdl,
        ),
    )
    return y


def hc_silu(x, num_streams: int):
    """Compute silu(x / num_streams) on the low-rank HC projection."""
    rows, width = x.shape
    out = x.new_empty(x.shape)
    if rows == 0:
        return out
    block_rows = 8 if rows >= 64 else 1
    pdl = pdl_enabled(x.device, rows)
    launch_triton(
        _kernels()["hc_silu"],
        ((rows + block_rows - 1) // block_rows,),
        (x, out, rows, x.stride(0), out.stride(0)),
        key=(width, num_streams, block_rows, pdl),
        kwargs=dict(
            DIM=width,
            HC=num_streams,
            BLOCK_R=block_rows,
            PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        ),
    )
    return out


def hc_gate_mix(x, gate, num_streams: int):
    """Apply sigmoid(gate) and average across the HC streams."""
    rows, width = gate.shape
    hc_dim = width // num_streams
    out = x.new_empty((rows, hc_dim))
    if rows == 0:
        return out
    block = 512
    pdl = pdl_enabled(x.device, rows)
    launch_triton(
        _kernels()["hc_gate_mix"],
        (rows, (hc_dim + block - 1) // block),
        (x, gate, out, x.stride(0), gate.stride(0), out.stride(0)),
        key=(width, num_streams, block, pdl),
        kwargs=dict(
            DIM=width,
            HC=num_streams,
            BLOCK=block,
            PDL=pdl,
            launch_pdl=pdl,
        ),
    )
    return out


def hc_up_gate_mix_triton(lowrank, xn, w_up, num_streams: int = 4):
    """Fused HC up projection, sigmoid gating, and 4-stream weighted mean."""
    rows = xn.shape[0]
    hidden = xn.shape[1] // num_streams
    rank = lowrank.shape[1]
    out = xn.new_empty((rows, hidden))
    if rows == 0:
        return out
    use_wide_k = rank % 64 == 0 and rows >= 1024
    block_m = 128 if use_wide_k else 64
    block_cols = 128
    block_k = 64 if use_wide_k else 32
    warps = 8 if use_wide_k else 4
    stages = 3 if use_wide_k else 4
    grid = (
        ((rows + block_m - 1) // block_m) * (xn.shape[1] // block_cols),
    )
    launch_triton(
        _kernels()["hc_up_gate_mix_triton"],
        grid,
        (lowrank, w_up, xn, out, rows),
        key=(
            lowrank.stride(),
            w_up.stride(),
            xn.stride(),
            hidden,
            rank,
            num_streams,
            block_m,
            block_cols,
            block_k,
            warps,
            stages,
        ),
        kwargs=dict(
            stride_lowrank_m=lowrank.stride(0),
            stride_lowrank_k=lowrank.stride(1),
            stride_weight_cols=w_up.stride(0),
            stride_weight_k=w_up.stride(1),
            stride_xn_m=xn.stride(0),
            stride_xn_cols=xn.stride(1),
            HIDDEN=hidden,
            RANK=rank,
            HC=num_streams,
            BLOCK_M=block_m,
            BLOCK_N=block_cols,
            BLOCK_K=block_k,
            num_warps=warps,
            num_stages=stages,
        ),
    )
    return out


def hc_combine(residual, block_output, injection_logits, num_streams: int):
    """Inject a sublayer output (optionally with gated shared MoE) into streams."""
    routed, shared, shared_gate, stride_shared, stride_gate = _split_block_output(
        block_output
    )
    rows, width = residual.shape
    hc_dim = width // num_streams
    out = residual.new_empty(residual.shape)
    if rows == 0:
        return out
    has_inj = injection_logits is not None
    has_shared = shared is not None
    block = 512
    pdl = pdl_enabled(residual.device, rows)
    launch_triton(
        _kernels()["hc_combine"],
        (rows, (hc_dim + block - 1) // block),
        (
            routed,
            residual,
            injection_logits if has_inj else routed,
            shared if has_shared else routed,
            shared_gate if has_shared else routed,
            out,
            routed.stride(0),
            residual.stride(0),
            injection_logits.stride(0) if has_inj else 0,
            stride_shared,
            stride_gate,
            out.stride(0),
        ),
        key=(hc_dim, num_streams, block, has_inj, has_shared, pdl),
        kwargs=dict(
            HC_DIM=hc_dim,
            HC=num_streams,
            BLOCK=block,
            HAS_INJ=has_inj,
            HAS_SHARED=has_shared,
            PDL=pdl,
            launch_pdl=pdl,
        ),
    )
    return out


def hc_combine_norm(
    residual,
    block_output,
    injection_logits,
    norm_weight,
    eps: float,
    num_streams: int,
    *,
    inplace: bool = False,
    num_warps: int = 8,
):
    """Fuse HC residual combine (with optional gated shared MoE) and Gemma norm."""
    routed, shared, shared_gate, stride_shared, stride_gate = _split_block_output(
        block_output
    )
    rows, width = residual.shape
    hc_dim = width // num_streams
    out = residual if inplace else residual.new_empty(residual.shape)
    y = residual.new_empty(residual.shape)
    if rows == 0:
        return out, y
    has_inj = injection_logits is not None
    has_shared = shared is not None
    w_shared = norm_weight.numel() == hc_dim
    pdl = pdl_enabled(residual.device, rows)
    launch_triton(
        _kernels()["hc_combine_norm"],
        (rows,),
        (
            routed,
            residual,
            injection_logits if has_inj else routed,
            shared if has_shared else routed,
            shared_gate if has_shared else routed,
            norm_weight,
            out,
            y,
            routed.stride(0),
            residual.stride(0),
            injection_logits.stride(0) if has_inj else 0,
            stride_shared,
            stride_gate,
            out.stride(0),
            y.stride(0),
        ),
        key=(hc_dim, num_streams, w_shared, eps, has_inj, has_shared, num_warps, pdl),
        kwargs=dict(
            HC_DIM=hc_dim,
            HC=num_streams,
            W_SHARED=w_shared,
            EPS=eps,
            HAS_INJ=has_inj,
            HAS_SHARED=has_shared,
            PDL=pdl,
            num_warps=num_warps,
            launch_pdl=pdl,
        ),
    )
    return out, y


def ple_ngram_ids(
    input_ids,
    query_start_loc,
    ngram_context,
    layer_multipliers,
    vocab_sizes,
    vocab_offsets,
    eos_token_id: int,
    heads_per_ngram: int,
    output=None,
):
    """Compute per-token hashed N-gram embedding IDs on GPU."""
    import torch

    flat_ids = input_ids.reshape(-1)
    num_tokens = flat_ids.shape[0]
    num_reqs = query_start_loc.numel() - 1
    context_len = ngram_context.shape[1]
    if output is None:
        output = torch.empty(
            (num_tokens, context_len * heads_per_ngram),
            dtype=torch.int64,
            device=flat_ids.device,
        )
    if num_tokens == 0:
        return output
    block_t = 8
    pdl = pdl_enabled(flat_ids.device, num_tokens)
    launch_triton(
        _kernels()["ple_ngram_ids"],
        ((num_tokens + block_t - 1) // block_t,),
        (
            flat_ids,
            query_start_loc,
            ngram_context,
            layer_multipliers,
            vocab_sizes,
            vocab_offsets,
            output,
            num_tokens,
            num_reqs,
            eos_token_id,
            max(num_reqs, 1).bit_length(),
        ),
        key=(context_len, heads_per_ngram, block_t, pdl),
        kwargs=dict(
            NGRAM_CONTEXT_LEN=context_len,
            HEADS_PER_NGRAM=heads_per_ngram,
            BLOCK_T=block_t,
            PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        ),
    )
    return output


def ple_lookup_uva(uva_weight, ids, weight_scale, head_dim: int):
    """Gather host-pinned PLE rows over UVA and dequantize FP8 to BF16."""
    import torch

    num_tokens, num_heads = ids.shape
    out = torch.empty(
        (num_tokens, num_heads * head_dim),
        dtype=torch.bfloat16,
        device=ids.device,
    )
    total_rows = num_tokens * num_heads
    if total_rows == 0:
        return out
    is_fp8 = weight_scale is not None
    block_d = 1 << (head_dim - 1).bit_length()
    launch_triton(
        _kernels()["ple_lookup_uva_fp8"],
        (total_rows,),
        (
            uva_weight,
            weight_scale if is_fp8 else out,
            ids.reshape(-1),
            out,
        ),
        key=(head_dim, block_d, is_fp8),
        kwargs=dict(HEAD_DIM=head_dim, BLOCK_D=block_d, IS_FP8=is_fp8),
    )
    return out


def ple_gate(
    key, value, hidden, norm_key_weight, norm_query_weight, norm_conv_weight, eps: float
):
    """Apply PLE per-stream gating and pre-convolution Gemma RMSNorm."""
    import torch

    num_tokens = hidden.shape[0]
    width = value.shape[-1]
    num_streams = hidden.shape[-1] // width
    gated = torch.empty_like(hidden)
    normed = torch.empty_like(hidden)
    if num_tokens == 0:
        return gated, normed
    block_h = 1 << (width - 1).bit_length()
    pdl = pdl_enabled(hidden.device, num_tokens)
    launch_triton(
        _kernels()["ple_gate"],
        (num_tokens, num_streams),
        (
            key,
            value,
            hidden,
            norm_key_weight,
            norm_query_weight,
            norm_conv_weight,
            gated,
            normed,
            key.stride(0),
            value.stride(0),
            eps,
        ),
        key=(width, num_streams, block_h, pdl),
        kwargs=dict(
            H=width,
            HC=num_streams,
            BLOCK_H=block_h,
            PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        ),
    )
    return gated, normed


def ple_conv_phase(
    conv_input,
    gated_output,
    outer_residual,
    conv_state,
    conv_weight,
    phase,
    *,
    dilation: int,
):
    """Run one GdnPhase of PLE dilated depthwise convolution on GPU."""
    num_reqs = phase.cu_seqlens.numel() - 1
    num_tokens = int(sum(phase.lengths))
    if num_tokens == 0:
        return
    channels = conv_input.shape[1]
    kernel_size = conv_weight.shape[1]
    state_len = (kernel_size - 1) * dilation
    state_bs, state_cs, state_ws = conv_state.stride()
    has_read = phase.read_slots is not None
    has_rows = not phase.contiguous_from_zero
    rows_arg = phase.rows if has_rows else phase.cu_seqlens
    read_arg = phase.read_slots if has_read else phase.cu_seqlens
    block_c = 512
    grid_c = (channels + block_c - 1) // block_c
    if phase.output:
        pdl = pdl_enabled(conv_input.device, num_tokens)
        launch_triton(
            _kernels()["ple_conv_phase"],
            (num_tokens, grid_c),
            (
                conv_input,
                conv_state,
                conv_weight,
                gated_output,
                outer_residual,
                read_arg,
                phase.cu_seqlens,
                rows_arg,
                num_reqs,
                max(num_reqs, 1).bit_length(),
                state_bs,
                state_ws,
                state_cs,
            ),
            key=(
                channels,
                block_c,
                state_len,
                dilation,
                kernel_size,
                has_read,
                has_rows,
                pdl,
            ),
            kwargs=dict(
                C=channels,
                BLOCK_C=block_c,
                STATE_LEN=state_len,
                DILATION=dilation,
                KERNEL_SIZE=kernel_size,
                HAS_READ=has_read,
                HAS_ROWS=has_rows,
                PDL=pdl,
                num_warps=4,
                launch_pdl=pdl,
            ),
        )
    if phase.write_slots is not None:
        import torch

        if has_read and not (phase.same_unique_slots or phase.moves_in_place):
            read_state = conv_state[phase.read_slots].contiguous()
            wb_read_arg = torch.arange(
                num_reqs, dtype=torch.int64, device=conv_input.device
            )
            rstate_bs, rstate_cs, rstate_ws = read_state.stride()
        else:
            read_state = conv_state
            wb_read_arg = read_arg
            rstate_bs, rstate_cs, rstate_ws = state_bs, state_cs, state_ws
        launch_triton(
            _kernels()["ple_conv_writeback_phase"],
            (num_reqs, grid_c),
            (
                conv_input,
                conv_state,
                read_state,
                wb_read_arg,
                phase.write_slots,
                phase.cu_seqlens,
                rows_arg,
                state_bs,
                state_ws,
                state_cs,
                rstate_bs,
                rstate_ws,
                rstate_cs,
            ),
            key=(channels, block_c, state_len, has_read, has_rows),
            kwargs=dict(
                C=channels,
                BLOCK_C=block_c,
                STATE_LEN=state_len,
                HAS_READ=has_read,
                HAS_ROWS=has_rows,
                num_warps=4,
            ),
        )


def qsa_index_q_norm_rope(
    raw_q, positions, q_norm_weight, rotary_emb, eps: float, *, out_dtype=None
):
    """Apply Gemma RMSNorm and partial RoPE/MRoPE to QSA indexer queries."""
    import torch

    rows, num_heads, head_dim = raw_q.shape
    dtype = out_dtype or raw_q.dtype
    out = torch.empty((rows, num_heads, head_dim), dtype=dtype, device=raw_q.device)
    if rows == 0:
        return out
    rotary_dim = int(rotary_emb.rotary_dim)
    half_rot = rotary_dim // 2
    mrope_section = getattr(rotary_emb, "mrope_section", None)
    if positions.ndim == 2 and not mrope_section:
        positions = positions[0]
    has_mrope = positions.ndim == 2
    stride_pm, stride_pt = (
        positions.stride() if has_mrope else (0, positions.stride(0))
    )
    mrope_h, mrope_w = (mrope_section[1], mrope_section[2]) if has_mrope else (0, 0)
    head_block = 1 << (head_dim - 1).bit_length()
    rot_block = max(16, 1 << (half_rot - 1).bit_length())
    has_pass = rotary_dim < head_dim
    pdl = pdl_enabled(raw_q.device, rows)
    raw_2d = raw_q.reshape(rows, num_heads * head_dim)
    out_2d = out.reshape(rows, num_heads * head_dim)
    launch_triton(
        _kernels()["qsa_index_q_norm_rope"],
        (rows, num_heads),
        (
            raw_2d,
            out_2d,
            q_norm_weight,
            rotary_emb.cos_sin_cache,
            positions,
            raw_2d.stride(0),
            out_2d.stride(0),
            rotary_emb.cos_sin_cache.stride(0),
            stride_pm,
            stride_pt,
            eps,
        ),
        key=(
            num_heads,
            head_dim,
            rotary_dim,
            half_rot,
            head_block,
            rot_block,
            has_pass,
            has_mrope,
            mrope_h,
            mrope_w,
            dtype,
            pdl,
        ),
        kwargs=dict(
            QH=num_heads,
            HD=head_dim,
            ROT=rotary_dim,
            HALF_ROT=half_rot,
            HEAD_BLOCK=head_block,
            ROT_BLOCK=rot_block,
            HAS_PASS=has_pass,
            HAS_MROPE=has_mrope,
            MROPE_H=mrope_h,
            MROPE_W=mrope_w,
            PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        ),
    )
    return out


def qsa_update_indexer_cache(
    raw_k,
    positions,
    raw_cache,
    compressed_cache,
    src,
    dst,
    tail_src,
    tail_dst,
    k_norm_weight,
    rotary_emb,
    eps: float,
    *,
    compress_ratio: int = 4,
):
    """Scatter raw indexer keys and compress completed 4-token blocks into cache."""
    head_dim = raw_k.shape[-1]
    block = 1 << (head_dim - 1).bit_length()
    if tail_src is not None and tail_src.numel() > 0:
        launch_triton(
            _kernels()["qsa_copy_indexer_tail"],
            (tail_src.numel(),),
            (
                raw_cache,
                compressed_cache,
                tail_src,
                tail_dst,
                raw_cache.stride(0),
                compressed_cache.stride(0),
            ),
            key=(compress_ratio, head_dim, block, compressed_cache.dtype),
            kwargs=dict(
                COMPRESS_RATIO=compress_ratio,
                HD=head_dim,
                BLOCK=block,
                num_warps=4,
            ),
        )
    num_writes = dst.numel()
    if num_writes == 0:
        return
    launch_triton(
        _kernels()["qsa_scatter_raw_k"],
        (num_writes,),
        (
            raw_k,
            raw_cache,
            src,
            dst,
            raw_k.stride(0),
            raw_cache.stride(0),
        ),
        key=(head_dim, block),
        kwargs=dict(HD=head_dim, BLOCK=block, num_warps=4),
    )
    positions_1d = positions[0] if positions.ndim == 2 else positions
    rotary_dim = int(rotary_emb.rotary_dim)
    half_rot = rotary_dim // 2
    rot_block = max(16, 1 << (half_rot - 1).bit_length())
    has_pass = rotary_dim < head_dim
    launch_triton(
        _kernels()["qsa_compress_k"],
        (num_writes,),
        (
            raw_cache,
            compressed_cache,
            src,
            dst,
            positions_1d,
            k_norm_weight,
            rotary_emb.cos_sin_cache,
            raw_cache.stride(0),
            compressed_cache.stride(0),
            rotary_emb.cos_sin_cache.stride(0),
            positions_1d.stride(0),
            eps,
        ),
        key=(
            compress_ratio,
            head_dim,
            rotary_dim,
            half_rot,
            block,
            rot_block,
            has_pass,
            compressed_cache.dtype,
        ),
        kwargs=dict(
            COMPRESS_RATIO=compress_ratio,
            HD=head_dim,
            ROT=rotary_dim,
            HALF_ROT=half_rot,
            HEAD_BLOCK=block,
            ROT_BLOCK=rot_block,
            HAS_PASS=has_pass,
            num_warps=4,
        ),
    )


def ensure_gvr2_initialized(device=None) -> bool:
    """Initialize vLLM's GVR2 top-k state outside CUDA graph capture."""
    import torch

    if device is not None and not str(device).startswith("cuda"):
        return False
    if not torch.cuda.is_available():
        return False
    try:
        from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer
    except ImportError:
        return False
    starts = getattr(qsa_indexer, "_gvr2_prefill_zero_starts", None)
    if starts is not None and starts.numel() >= _GVR2_MAX_ROWS:
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    qsa_indexer.init_gvr2(_GVR2_MAX_ROWS)
    return True


def _select_topk_blocks(
    logits, visible_blocks, block_topk: int, block_indices, workspace_cache=None
):
    import torch

    rows, cols = logits.shape
    if logits.is_cuda and rows <= _GVR2_MAX_ROWS:
        try:
            from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
                _gvr2_topk,
                use_gvr2_topk,
            )
        except ImportError:
            use_gvr2_topk = None
        if (
            use_gvr2_topk is not None
            and use_gvr2_topk("auto", block_topk, cols)
            and ensure_gvr2_initialized(logits.device)
        ):
            _gvr2_topk(logits, visible_blocks, block_topk, block_indices, prefill=True)
            return
    if (
        logits.is_cuda
        and hasattr(torch.ops, "_C")
        and hasattr(torch.ops._C, "persistent_topk")
    ):
        cap = torch.cuda.get_device_capability(logits.device)
        use_coop = (
            (cap == (9, 0) or cap[0] == 10)
            and rows <= 64
            and logits.stride(0) % 4 == 0
            and hasattr(torch.ops._C, "cooperative_topk")
        )
        op = (
            torch.ops._C.cooperative_topk
            if use_coop
            else torch.ops._C.persistent_topk
        )
        workspace = (
            None if workspace_cache is None else workspace_cache.get("topk_ws")
        )
        if workspace is None or workspace.device != logits.device:
            workspace = torch.empty(
                (_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=logits.device
            )
            if workspace_cache is not None:
                workspace_cache["topk_ws"] = workspace
        op(logits, visible_blocks, block_indices, workspace, block_topk, cols)
        return
    mask = (
        torch.arange(cols, device=logits.device).unsqueeze(0)
        >= visible_blocks.unsqueeze(1)
    )
    masked = logits.masked_fill(mask, float("-inf"))
    k = min(block_topk, cols)
    _, top = torch.topk(masked, k, dim=-1, largest=True, sorted=False)
    top = top.to(torch.int32)
    valid = (
        torch.arange(k, device=logits.device).unsqueeze(0)
        < visible_blocks.unsqueeze(1)
    )
    top = torch.where(valid, top, top.new_full((), -1))
    if k < block_topk:
        block_indices[:, :k].copy_(top)
        block_indices[:, k:].fill_(-1)
    else:
        block_indices.copy_(top)


def qsa_select_blocks(
    q_index,
    compressed_k_cache,
    block_table,
    query_start_loc,
    visible_blocks,
    *,
    max_query_len: int,
    max_seq_len: int,
    block_topk: int = 512,
    compress_ratio: int = 4,
    workspace_cache: dict | None = None,
):
    """Score compressed blocks with paged MQA and select top-k block IDs."""
    import torch

    rows, num_heads, head_dim = q_index.shape
    page_blocks = compressed_k_cache.shape[1]
    max_columns = block_table.shape[1] * page_blocks
    raw_width = (max_seq_len + compress_ratio - 1) // compress_ratio
    logits_width = min(max(64, ((raw_width + 63) // 64) * 64), max_columns)
    block_indices = torch.empty(
        (rows, block_topk), dtype=torch.int32, device=q_index.device
    )
    if rows == 0:
        return block_indices
    rows_per_chunk = min(
        _GVR2_MAX_ROWS, max(1, _MAX_INDEXER_LOGITS_BYTES // (logits_width * 4))
    )
    chunk_rows = min(rows, rows_per_chunk)
    needed_elems = chunk_rows * logits_width
    buf = None if workspace_cache is None else workspace_cache.get("logits_buf")
    if buf is None or buf.numel() < needed_elems or buf.device != q_index.device:
        buf = torch.empty((needed_elems,), dtype=torch.float32, device=q_index.device)
        if workspace_cache is not None:
            workspace_cache["logits_buf"] = buf
    workspace = buf[:needed_elems].view(chunk_rows, logits_width)
    is_fp8 = compressed_k_cache.dtype == torch.float8_e4m3fn
    tile_r, stages, warps = (32, 2, 8) if is_fp8 else (64, 2, 4)
    block_cols, k_tiles = 64, 16
    for start in range(0, rows, rows_per_chunk):
        end = min(start + rows_per_chunk, rows)
        num_q = end - start
        logits = workspace[:num_q]
        grid = (
            block_table.shape[0],
            (min(num_q, max_query_len) + tile_r - 1) // tile_r,
            (logits_width + block_cols * k_tiles - 1) // (block_cols * k_tiles),
        )
        launch_triton(
            _kernels()["qsa_mqa_paged_prefill"],
            grid,
            (
                q_index,
                compressed_k_cache,
                block_table,
                query_start_loc,
                visible_blocks,
                logits,
                q_index.stride(0),
                q_index.stride(1),
                compressed_k_cache.stride(0),
                compressed_k_cache.stride(1),
                block_table.stride(0),
                logits.stride(0),
                num_q,
                start,
                block_table.shape[1],
            ),
            key=(
                page_blocks,
                num_heads,
                head_dim,
                tile_r,
                block_cols,
                k_tiles,
                stages,
                compressed_k_cache.dtype,
            ),
            kwargs=dict(
                PAGE_SIZE=page_blocks,
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                TILE_R=tile_r,
                BLOCK_N=block_cols,
                K_TILES=k_tiles,
                STAGES=stages,
                num_warps=warps,
            ),
        )
        _select_topk_blocks(
            logits,
            visible_blocks[start:end],
            block_topk,
            block_indices[start:end],
            workspace_cache=workspace_cache,
        )
    return block_indices


def _qsa_split_config(base_programs: int, max_tiles: int) -> tuple[int, int, int, int]:
    """Return (blocks_per_tile, num_splits, num_warps, num_stages) for SM90/SM100."""
    blocks_per_tile = 8
    num_warps = 2
    num_stages = 2
    if base_programs > 512:
        target_splits = 1
    elif base_programs <= 32:
        target_splits = 64
    elif base_programs <= 64:
        target_splits = 16
    elif base_programs <= 256:
        target_splits = 8
    else:
        target_splits = 4
    num_splits = min(target_splits, max(1, max_tiles))
    num_splits = 1 << (num_splits.bit_length() - 1)
    return blocks_per_tile, num_splits, num_warps, num_stages


def qsa_sparse_paged_attention(
    q,
    k_cache,
    v_cache,
    block_indices,
    positions,
    block_table,
    token_to_req,
    *,
    gate=None,
    compress_ratio: int = 4,
    softmax_scale: float | None = None,
    output=None,
    workspace_cache=None,
):
    """Run Triton split-K sparse paged GQA with optional fused sigmoid gate."""
    import torch

    rows, num_q_heads, head_dim = q.shape
    num_blocks, page_size, num_kv_heads, _ = k_cache.shape
    group_size = num_q_heads // num_kv_heads
    block_topk = block_indices.shape[1]
    scale = head_dim**-0.5 if softmax_scale is None else softmax_scale
    out = (
        output
        if output is not None
        else torch.empty((rows, num_q_heads, head_dim), dtype=q.dtype, device=q.device)
    )
    if rows == 0:
        return out
    block_m = max(16, 1 << (group_size - 1).bit_length())
    blocks_per_tile, num_splits, num_warps, num_stages = _qsa_split_config(
        rows * num_kv_heads, (block_topk + 7) // 8
    )
    has_gate = gate is not None
    gate_3d = gate.view(rows, num_q_heads, head_dim) if has_gate else out
    pdl = pdl_enabled(q.device, rows)
    if num_splits == 1:
        partial_out = out
        partial_lse = positions
    else:
        po_elems = rows * num_q_heads * num_splits * head_dim
        pl_elems = rows * num_q_heads * num_splits
        po_buf = (
            None if workspace_cache is None else workspace_cache.get("splitk_po")
        )
        if po_buf is None or po_buf.numel() < po_elems or po_buf.device != q.device:
            po_buf = torch.empty((po_elems,), dtype=torch.float32, device=q.device)
            if workspace_cache is not None:
                workspace_cache["splitk_po"] = po_buf
        pl_buf = (
            None if workspace_cache is None else workspace_cache.get("splitk_pl")
        )
        if pl_buf is None or pl_buf.numel() < pl_elems or pl_buf.device != q.device:
            pl_buf = torch.empty((pl_elems,), dtype=torch.float32, device=q.device)
            if workspace_cache is not None:
                workspace_cache["splitk_pl"] = pl_buf
        partial_out = po_buf[:po_elems].view(rows, num_q_heads, num_splits, head_dim)
        partial_lse = pl_buf[:pl_elems].view(rows, num_q_heads, num_splits)
    positions_1d = positions[0] if positions.ndim == 2 else positions
    launch_triton(
        _kernels()["qsa_sparse_paged_gqa_splitk"],
        (rows, num_kv_heads, num_splits),
        (
            q,
            k_cache,
            v_cache,
            block_indices,
            positions_1d,
            block_table,
            token_to_req,
            partial_out,
            partial_lse,
            out,
            scale,
            gate_3d,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            block_indices.stride(0),
            block_table.stride(0),
            out.stride(0),
            out.stride(1),
            gate_3d.stride(0),
            gate_3d.stride(1),
            rows,
            num_blocks,
            block_table.shape[0],
            block_table.shape[1],
            num_splits,
        ),
        key=(
            block_topk,
            compress_ratio,
            page_size,
            group_size,
            head_dim,
            num_q_heads,
            num_splits > 1,
            block_m,
            blocks_per_tile,
            num_stages,
            num_warps,
            has_gate,
            pdl,
        ),
        kwargs=dict(
            BLOCK_TOPK=block_topk,
            COMPRESS_RATIO=compress_ratio,
            PAGE_SIZE=page_size,
            GROUP_SIZE=group_size,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_q_heads,
            IS_SPLIT=num_splits > 1,
            BLOCK_M=block_m,
            BLOCKS_PER_TILE=blocks_per_tile,
            NUM_STAGES=num_stages,
            HAS_GATE=has_gate,
            PDL=pdl,
            num_warps=num_warps,
            launch_pdl=pdl,
        ),
    )
    if num_splits > 1:
        launch_triton(
            _kernels()["qsa_sparse_paged_gqa_reduce"],
            (rows, num_q_heads),
            (
                partial_out,
                partial_lse,
                out,
                gate_3d,
                out.stride(0),
                out.stride(1),
                gate_3d.stride(0),
                gate_3d.stride(1),
                num_splits,
            ),
            key=(num_q_heads, head_dim, 64, has_gate, pdl),
            kwargs=dict(
                NUM_QUERY_HEADS=num_q_heads,
                HEAD_DIM=head_dim,
                MAX_SPLITS=64,
                HAS_GATE=has_gate,
                PDL=pdl,
                num_warps=4,
                launch_pdl=pdl,
            ),
        )
    return out


def qsa_flashinfer_primts_prefill(
    q,
    k_cache,
    v_cache,
    block_indices,
    positions,
    block_table,
    token_to_req,
    qo_indptr,
    seq_lens,
    *,
    gate=None,
    compress_ratio: int = 4,
    max_seq_len: int,
    softmax_scale: float | None = None,
    workspace_cache: dict,
    meta: dict | None = None,
    group_size: int = 8,
):
    """Run FlashInfer 0.7.6 PrimTS grouped-query block-sparse prefill on SM100."""
    import torch
    from flashinfer.attention.prims_ts import (
        QTokenKvBlockSparsePagedTSWrapper,
        get_q_token_kv_block_sparse_workspace_size,
    )

    from quail.backends.quail.executor.models.qwen3_5_kernels import sigmoid_gate

    rows, num_q_heads, head_dim = q.shape
    _, page_size, num_kv_heads, _ = k_cache.shape
    out = torch.empty((rows, num_q_heads, head_dim), dtype=q.dtype, device=q.device)
    if rows == 0:
        return out
    launch_triton(
        _kernels()["zero_partial_tail"],
        (seq_lens.numel(),),
        (
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            block_table.stride(0),
        ),
        key=(page_size, num_kv_heads, head_dim, compress_ratio),
        kwargs=dict(
            PAGE_SIZE=page_size,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            KV_BLOCK=compress_ratio,
            num_warps=4,
        ),
    )
    k_hnd = k_cache.transpose(1, 2)
    v_hnd = v_cache.transpose(1, 2)
    aligned_max_kv = min(
        block_table.shape[1] * page_size,
        ((max_seq_len + page_size - 1) // page_size) * page_size,
    )
    needed = get_q_token_kv_block_sparse_workspace_size(
        q,
        k_hnd,
        block_table,
        block_topk=block_indices.shape[1],
        max_seq_len_kv=aligned_max_kv,
        qo_indptr=qo_indptr,
        group_size=group_size,
        kv_block_size=compress_ratio,
        split_kv=False,
        out_dtype=out.dtype,
    )
    needed = ((needed + 255) // 256) * 256
    buf = workspace_cache.get("buf")
    if buf is None or buf.numel() < needed:
        buf = torch.empty(needed, dtype=torch.uint8, device=q.device)
        workspace_cache["buf"] = buf
    workspace = buf[:needed]
    scale = head_dim**-0.5 if softmax_scale is None else softmax_scale
    positions_1d = positions[0] if positions.ndim == 2 else positions
    plan_key = (
        qo_indptr.numel() - 1,
        num_q_heads,
        num_kv_heads,
        head_dim,
        compress_ratio,
        page_size,
        block_indices.shape[1],
        aligned_max_kv,
        group_size,
        needed,
        q.dtype,
        k_hnd.dtype,
        out.dtype,
    )
    wrapper = None
    if meta is not None and meta.get("_primts_plan_key") == plan_key:
        wrapper = meta.get("_primts_wrapper")
    if wrapper is None:
        wrapper = QTokenKvBlockSparsePagedTSWrapper()
        wrapper.plan(
            qo_indptr.numel() - 1,
            num_q_heads,
            num_kv_heads,
            head_dim,
            compress_ratio,
            page_size,
            block_indices.shape[1],
            aligned_max_kv,
            device=q.device,
            workspace_buffer=workspace,
            group_size=group_size,
            packed_query=True,
            split_kv=False,
            q_dtype=q.dtype,
            kv_dtype=k_hnd.dtype,
            out_dtype=out.dtype,
        )
        if meta is not None:
            meta["_primts_wrapper"] = wrapper
            meta["_primts_plan_key"] = plan_key
    wrapper.run(
        q,
        (k_hnd, v_hnd),
        block_table,
        block_indices,
        token_to_req,
        positions_1d,
        qo_indptr=qo_indptr,
        sm_scale=scale,
        v_scale=1.0,
        out=out,
    )
    if gate is not None:
        sigmoid_gate(out.reshape(rows, -1), gate.reshape(rows, -1))
    return out


def qsa_grouped_sparse_paged_attention(
    q,
    k_cache,
    v_cache,
    block_indices,
    positions,
    block_table,
    cu_q_cpu,
    *,
    gate=None,
    compress_ratio: int = 4,
    max_seq_len: int,
    softmax_scale: float | None = None,
    workspace_cache: dict,
    meta: dict | None = None,
    cache_key: str = "_qsa_h100_groups",
    group_size: int = 8,
):
    """Run grouped block-union sparse paged GQA on Hopper."""
    import torch

    rows, num_q_heads, head_dim = q.shape
    num_blocks, page_size, num_kv_heads, _ = k_cache.shape
    head_group = num_q_heads // num_kv_heads
    block_topk = block_indices.shape[1]
    scale = head_dim**-0.5 if softmax_scale is None else softmax_scale
    out = torch.empty((rows, num_q_heads, head_dim), dtype=q.dtype, device=q.device)
    if rows == 0:
        return out
    max_blocks = max(64, ((max_seq_len + compress_ratio - 1) // compress_ratio))
    max_blocks = ((max_blocks + 255) // 256) * 256
    group_info = None if meta is None else meta.get(cache_key)
    if group_info is None:
        cu_list = cu_q_cpu.tolist() if hasattr(cu_q_cpu, "tolist") else list(cu_q_cpu)
        starts, lens, reqs = [], [], []
        for req_index in range(len(cu_list) - 1):
            r_start, r_end = int(cu_list[req_index]), int(cu_list[req_index + 1])
            for start in range(r_start, r_end, group_size):
                starts.append(start)
                lens.append(min(group_size, r_end - start))
                reqs.append(req_index)
        group_info = (
            len(starts),
            torch.tensor(starts, dtype=torch.int32, device=q.device),
            torch.tensor(lens, dtype=torch.int32, device=q.device),
            torch.tensor(reqs, dtype=torch.int32, device=q.device),
        )
        if meta is not None:
            meta[cache_key] = group_info
    num_groups, group_starts, group_lens, group_reqs = group_info
    if num_groups == 0:
        return out
    max_union = min(max_blocks, group_size * block_topk)
    bytes_per_group = (max_blocks + 2 * max_union) * 4
    groups_per_chunk = max(
        1, min(num_groups, _MAX_GROUPED_BITMAP_BYTES // bytes_per_group)
    )
    needed = groups_per_chunk * max_blocks
    union_needed = groups_per_chunk * max_union
    bitmap_buf = workspace_cache.get("h100_bitmap")
    if (
        bitmap_buf is None
        or bitmap_buf.numel() < needed
        or bitmap_buf.device != q.device
    ):
        bitmap_buf = torch.zeros((needed,), dtype=torch.int32, device=q.device)
        workspace_cache["h100_bitmap"] = bitmap_buf
    union_ids_buf = workspace_cache.get("h100_union_ids")
    if (
        union_ids_buf is None
        or union_ids_buf.numel() < union_needed
        or union_ids_buf.device != q.device
    ):
        union_ids_buf = torch.empty((union_needed,), dtype=torch.int32, device=q.device)
        workspace_cache["h100_union_ids"] = union_ids_buf
    union_masks_buf = workspace_cache.get("h100_union_masks")
    if (
        union_masks_buf is None
        or union_masks_buf.numel() < union_needed
        or union_masks_buf.device != q.device
    ):
        union_masks_buf = torch.empty(
            (union_needed,), dtype=torch.int32, device=q.device
        )
        workspace_cache["h100_union_masks"] = union_masks_buf
    union_counts_buf = workspace_cache.get("h100_union_counts")
    if (
        union_counts_buf is None
        or union_counts_buf.numel() < groups_per_chunk
        or union_counts_buf.device != q.device
    ):
        union_counts_buf = torch.empty(
            (groups_per_chunk,), dtype=torch.int32, device=q.device
        )
        workspace_cache["h100_union_counts"] = union_counts_buf
    positions_1d = positions[0] if positions.ndim == 2 else positions
    has_gate = gate is not None
    gate_3d = gate.view(rows, num_q_heads, head_dim) if has_gate else out
    min_tail = max(16, group_size + compress_ratio - 1)
    tail_width = 1 << (min_tail - 1).bit_length()
    for g_start in range(0, num_groups, groups_per_chunk):
        g_end = min(g_start + groups_per_chunk, num_groups)
        chunk_groups = g_end - g_start
        bitmap = bitmap_buf[: chunk_groups * max_blocks].view(chunk_groups, max_blocks)
        union_ids = union_ids_buf[: chunk_groups * max_union].view(
            chunk_groups, max_union
        )
        union_masks = union_masks_buf[: chunk_groups * max_union].view(
            chunk_groups, max_union
        )
        union_counts = union_counts_buf[:chunk_groups]
        g_starts = group_starts[g_start:g_end]
        g_lens = group_lens[g_start:g_end]
        g_reqs = group_reqs[g_start:g_end]
        launch_triton(
            _kernels()["qsa_group_union_mark"],
            (chunk_groups, group_size),
            (
                block_indices,
                positions_1d,
                g_starts,
                g_lens,
                bitmap,
                block_indices.stride(0),
                bitmap.stride(0),
                max_blocks,
            ),
            key=(block_topk, compress_ratio, group_size),
            kwargs=dict(
                BLOCK_TOPK=block_topk,
                COMPRESS_RATIO=compress_ratio,
                num_warps=4,
            ),
        )
        launch_triton(
            _kernels()["qsa_group_union_compact"],
            (chunk_groups,),
            (
                bitmap,
                union_ids,
                union_masks,
                union_counts,
                bitmap.stride(0),
                union_ids.stride(0),
                max_blocks,
            ),
            key=(256,),
            kwargs=dict(TILE_B=256, num_warps=4),
        )
        launch_triton(
            _kernels()["qsa_grouped_sparse_gqa"],
            (chunk_groups, num_kv_heads),
            (
                q,
                k_cache,
                v_cache,
                union_ids,
                union_masks,
                union_counts,
                g_starts,
                g_lens,
                g_reqs,
                positions_1d,
                block_table,
                out,
                gate_3d,
                scale,
                q.stride(0),
                q.stride(1),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                union_ids.stride(0),
                block_table.stride(0),
                out.stride(0),
                out.stride(1),
                gate_3d.stride(0),
                gate_3d.stride(1),
                num_blocks,
                block_table.shape[0],
                block_table.shape[1],
            ),
            key=(
                compress_ratio,
                page_size,
                head_group,
                head_dim,
                group_size,
                has_gate,
                tail_width,
            ),
            kwargs=dict(
                COMPRESS_RATIO=compress_ratio,
                PAGE_SIZE=page_size,
                GROUP_SIZE=head_group,
                HEAD_DIM=head_dim,
                G=group_size,
                BLOCKS_PER_TILE=8,
                NUM_STAGES=3,
                HAS_GATE=has_gate,
                TAIL_W=tail_width,
                num_warps=4,
            ),
        )
    return out


def gdn_fused_gather_conv_prep(
    qkv,
    a,
    b,
    phase,
    conv_weight,
    a_log,
    dt_bias,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_state_pool=None,
    conv_read_pool=None,
):
    """Fuse GDN row gather, causal conv1d, Q/K L2-norm, and gate prep."""
    import torch

    num_seqs = len(phase.lengths)
    total_tokens = int(sum(phase.lengths))
    max_len = max(phase.lengths, default=0)
    dtype = qkv.dtype
    device = qkv.device
    q = torch.empty((total_tokens, num_k_heads, head_k_dim), dtype=dtype, device=device)
    k = torch.empty((total_tokens, num_k_heads, head_k_dim), dtype=dtype, device=device)
    v = torch.empty((total_tokens, num_v_heads, head_v_dim), dtype=dtype, device=device)
    g = torch.empty((total_tokens, num_v_heads), dtype=torch.float32, device=device)
    beta = torch.empty((total_tokens, num_v_heads), dtype=torch.float32, device=device)
    if total_tokens == 0:
        return q, k, v, g, beta
    has_rows = not phase.contiguous_from_zero
    has_read = conv_state_pool is not None and phase.read_slots is not None
    write_state = conv_state_pool is not None and phase.write_slots is not None
    block_t = 32
    max_tiles = (max_len + block_t - 1) // block_t
    rows_arg = phase.rows if has_rows else phase.cu_seqlens
    state_arg = conv_state_pool if (has_read or write_state) else qkv
    if has_read and conv_read_pool is not None:
        rstate_arg = conv_read_pool
        read_slots_arg = torch.arange(num_seqs, dtype=torch.int64, device=device)
        rstate_strides = conv_read_pool.stride()
    else:
        rstate_arg = state_arg
        read_slots_arg = phase.read_slots if has_read else phase.cu_seqlens
        rstate_strides = (
            conv_state_pool.stride() if (has_read or write_state) else (0, 0, 0)
        )
    slots_arg = phase.write_slots if write_state else phase.cu_seqlens
    state_strides = (
        conv_state_pool.stride() if (has_read or write_state) else (0, 0, 0)
    )
    launch_triton(
        _kernels()["gdn_fused_gather_conv_prep"],
        (num_seqs, max_tiles, num_k_heads + num_v_heads),
        (
            qkv,
            a,
            b,
            rows_arg,
            phase.cu_seqlens,
            conv_weight,
            a_log,
            dt_bias,
            q,
            k,
            v,
            g,
            beta,
            state_arg,
            rstate_arg,
            read_slots_arg,
            slots_arg,
            qkv.stride(0),
            a.stride(0),
            b.stride(0),
            q.stride(0),
            k.stride(0),
            v.stride(0),
            state_strides[0],
            state_strides[1],
            state_strides[2],
            rstate_strides[0],
            rstate_strides[1],
            rstate_strides[2],
        ),
        key=(
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            block_t,
            has_rows,
            has_read,
            write_state,
        ),
        kwargs=dict(
            H_K=num_k_heads,
            H_V=num_v_heads,
            K_DIM=head_k_dim,
            V_DIM=head_v_dim,
            BLOCK_T=block_t,
            HAS_ROWS=has_rows,
            HAS_READ=has_read,
            WRITE_STATE=write_state,
            num_warps=4,
        ),
    )
    return q, k, v, g, beta


def gdn_scatter_gated_norm(core, rows, z, weight, eps: float, out):
    """Scatter GDN core outputs, apply per-head RMSNorm, and sigmoid-gate by z."""
    count, heads, width = core.shape
    if count == 0:
        return out
    core_2d = core.reshape(count, heads * width)
    z_2d = z.view(z.shape[0], heads * width)
    heads_per_block = 16 if heads >= 16 else heads
    warps = 8 if heads_per_block >= 16 else 4
    has_rows = rows is not None
    rows_arg = rows if has_rows else core_2d
    pdl = pdl_enabled(core.device, count)
    launch_triton(
        _kernels()["gdn_scatter_gated_norm"],
        (count, (heads + heads_per_block - 1) // heads_per_block),
        (
            core_2d,
            rows_arg,
            z_2d,
            weight,
            out,
            core_2d.stride(0),
            z_2d.stride(0),
            out.stride(0),
            eps,
        ),
        key=(heads, width, heads_per_block, has_rows, warps, pdl),
        kwargs=dict(
            HEADS=heads,
            D=width,
            HEADS_PER_BLOCK=heads_per_block,
            HAS_ROWS=has_rows,
            PDL=pdl,
            num_warps=warps,
            launch_pdl=pdl,
        ),
    )
    return out


def gdn_suffix1_readonly(
    qkv,
    a,
    b,
    phase,
    conv_weight,
    conv_state_pool,
    a_log,
    dt_bias,
    gdn_state_pool,
    z,
    norm_weight,
    out,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
):
    """Run read-only 1-token GDN conv, recurrence, and gated norm without state copy."""
    num_seqs = len(phase.lengths)
    if num_seqs == 0:
        return out
    has_rows = not phase.contiguous_from_zero
    rows_arg = phase.rows if has_rows else phase.read_slots
    z_2d = z.view(z.shape[0], num_v_heads * head_v_dim)
    scale = head_k_dim**-0.5
    cs_slot, cs_t, cs_c = conv_state_pool.stride()
    launch_triton(
        _kernels()["gdn_suffix1_readonly"],
        (num_seqs * num_v_heads,),
        (
            qkv,
            a,
            b,
            rows_arg,
            phase.read_slots,
            conv_weight,
            conv_state_pool,
            a_log,
            dt_bias,
            gdn_state_pool,
            z_2d,
            norm_weight,
            out,
            qkv.stride(0),
            a.stride(0),
            b.stride(0),
            z_2d.stride(0),
            out.stride(0),
            cs_slot,
            cs_t,
            cs_c,
            gdn_state_pool.stride(0),
            scale,
            eps,
        ),
        key=(num_k_heads, num_v_heads, head_k_dim, head_v_dim, has_rows, False, True),
        kwargs=dict(
            H_K=num_k_heads,
            H_V=num_v_heads,
            K_DIM=head_k_dim,
            V_DIM=head_v_dim,
            BV=16,
            HAS_ROWS=has_rows,
            WRITE_STATE=False,
            WRITE_OUT=True,
            num_warps=4,
        ),
    )
    return out


def gdn_decode_fused(
    qkv,
    a,
    b,
    phase,
    conv_weight,
    conv_state_pool,
    a_log,
    dt_bias,
    gdn_state_pool,
    z,
    norm_weight,
    out,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
):
    """Run in-place 1-token GDN decode conv, recurrence, gated norm, and conv shift."""
    num_seqs = len(phase.lengths)
    if num_seqs == 0:
        return out
    has_rows = not phase.contiguous_from_zero
    rows_arg = phase.rows if has_rows else phase.write_slots
    z_2d = z.view(z.shape[0], num_v_heads * head_v_dim)
    scale = head_k_dim**-0.5
    cs_slot, cs_t, cs_c = conv_state_pool.stride()
    write_out = bool(phase.output)
    launch_triton(
        _kernels()["gdn_suffix1_readonly"],
        (num_seqs * num_v_heads,),
        (
            qkv,
            a,
            b,
            rows_arg,
            phase.write_slots,
            conv_weight,
            conv_state_pool,
            a_log,
            dt_bias,
            gdn_state_pool,
            z_2d,
            norm_weight,
            out,
            qkv.stride(0),
            a.stride(0),
            b.stride(0),
            z_2d.stride(0),
            out.stride(0),
            cs_slot,
            cs_t,
            cs_c,
            gdn_state_pool.stride(0),
            scale,
            eps,
        ),
        key=(
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            has_rows,
            True,
            write_out,
        ),
        kwargs=dict(
            H_K=num_k_heads,
            H_V=num_v_heads,
            K_DIM=head_k_dim,
            V_DIM=head_v_dim,
            BV=16,
            HAS_ROWS=has_rows,
            WRITE_STATE=True,
            WRITE_OUT=write_out,
            num_warps=4,
        ),
    )
    channels = qkv.shape[1]
    block_c = 256
    launch_triton(
        _kernels()["gdn_conv_state_shift"],
        (num_seqs, (channels + block_c - 1) // block_c),
        (
            qkv,
            rows_arg,
            phase.write_slots,
            conv_state_pool,
            qkv.stride(0),
            cs_slot,
            cs_t,
            cs_c,
        ),
        key=(channels, block_c, has_rows),
        kwargs=dict(
            C=channels,
            BLOCK_C=block_c,
            HAS_ROWS=has_rows,
            num_warps=4,
        ),
    )
    return out


def gdn_decode_conv_silu(qkv, phase, conv_weight, conv_state_pool):
    """Run in-place 1-token GDN causal conv1d + SiLU and shift conv_state."""
    import torch

    num_seqs = len(phase.lengths)
    channels = qkv.shape[1]
    mixed = torch.empty((num_seqs, channels), dtype=qkv.dtype, device=qkv.device)
    if num_seqs == 0:
        return mixed
    has_rows = not phase.contiguous_from_zero
    rows_arg = phase.rows if has_rows else phase.write_slots
    cs_slot, cs_t, cs_c = conv_state_pool.stride()
    block_c = 256
    launch_triton(
        _kernels()["gdn_decode_conv_silu"],
        (num_seqs, (channels + block_c - 1) // block_c),
        (
            qkv,
            rows_arg,
            phase.write_slots,
            conv_weight,
            conv_state_pool,
            mixed,
            qkv.stride(0),
            mixed.stride(0),
            cs_slot,
            cs_t,
            cs_c,
        ),
        key=(channels, block_c, has_rows),
        kwargs=dict(
            C=channels,
            BLOCK_C=block_c,
            HAS_ROWS=has_rows,
            num_warps=4,
        ),
    )
    return mixed


def qsa_store_nvfp4_cache(cache, slot_mapping, rows) -> None:
    """Pack post-RoPE K or V as NVFP4 E2M1 nibbles plus per-16 E4M3 scales."""
    if not slot_mapping.numel():
        return
    launch_triton(
        _kernels()["store_nvfp4"],
        (slot_mapping.numel(), rows.shape[1]),
        (
            cache,
            slot_mapping,
            rows,
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            rows.stride(0),
            rows.stride(1),
            rows.stride(2),
            cache.shape[0],
        ),
        key=(cache.shape[1], rows.shape[2]),
        kwargs=dict(
            PAGE_SIZE=cache.shape[1],
            HEAD_DIM=rows.shape[2],
            num_warps=4,
        ),
    )
