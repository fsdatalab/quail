"""Fused Triton kernels for Qwen4's hyper-connections and n-gram layer.

Each function runs its Triton kernel on a GPU and the same arithmetic
in torch elsewhere; the torch path is the reference the tests compare.
"""

from quail.backends.quail.executor.attention import launch_triton

_KERNELS = {}
MIX_ROWS = 64
MIX_COLUMNS = 128
MIX_DEPTH = 64
CONV_CHANNELS = 1024


def _kernels() -> dict:
    """Compile the Qwen4 Triton kernels on first use inside a GPU process."""
    if _KERNELS:
        return _KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def hc_inject_norm(
        x_ptr, y_ptr, inject_ptr, w_ptr, xn_ptr, stride_x, stride_y,
        stride_inject, stride_xn, eps, STREAMS: tl.constexpr, H: tl.constexpr,
        INJECT: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, H)
        if INJECT:
            y = tl.load(y_ptr + row * stride_y + offs).to(tl.float32)
        for s in tl.static_range(STREAMS):
            x = tl.load(x_ptr + row * stride_x + s * H + offs).to(tl.float32)
            if INJECT:
                weight = tl.load(inject_ptr + row * stride_inject + s)
                x = (x + y * weight).to(tl.bfloat16).to(tl.float32)
                tl.store(x_ptr + row * stride_x + s * H + offs, x.to(tl.bfloat16))
            scale = 1.0 + tl.load(w_ptr + s * H + offs).to(tl.float32)
            normed = x * tl.math.rsqrt(tl.sum(x * x, axis=0) / H + eps) * scale
            tl.store(xn_ptr + row * stride_xn + s * H + offs,
                     normed.to(tl.bfloat16))

    @triton.jit
    def hc_mix(
        p_ptr, xn_ptr, up_ptr, out_ptr, inject_ptr, rows, stride_p, stride_xn,
        stride_up, stride_out, stride_inject, STREAMS: tl.constexpr,
        H: tl.constexpr, RANK: tl.constexpr, INJECT: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        column_block = tl.program_id(1)
        row_offs = (row_block * BM + tl.arange(0, BM)).to(tl.int64)
        column_offs = column_block * BN + tl.arange(0, BN)
        row_mask = row_offs < rows
        total = tl.zeros((BM, BN), dtype=tl.float32)
        for s in tl.static_range(STREAMS):
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in tl.static_range(0, RANK, BK):
                offs_k = k0 + tl.arange(0, BK)
                a = tl.load(p_ptr + row_offs[:, None] * stride_p + offs_k[None, :],
                            mask=row_mask[:, None], other=0.0).to(tl.float32)
                a = a / STREAMS
                a = (a * tl.sigmoid(a)).to(tl.bfloat16)
                b = tl.load(up_ptr + (s * H + column_offs)[:, None] * stride_up
                            + offs_k[None, :])
                acc += tl.dot(a, tl.trans(b))
            mix = tl.sigmoid(acc.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            xn = tl.load(xn_ptr + row_offs[:, None] * stride_xn
                         + (s * H + column_offs)[None, :], mask=row_mask[:, None],
                         other=0.0)
            total += (mix.to(tl.float32) * xn.to(tl.float32)).to(
                tl.bfloat16).to(tl.float32)
            if INJECT:
                if column_block == 0:
                    gate = tl.load(p_ptr + row_offs * stride_p + RANK + s,
                                   mask=row_mask, other=0.0).to(tl.float32)
                    tl.store(inject_ptr + row_offs * stride_inject + s,
                             2.0 * tl.sigmoid(gate / STREAMS), mask=row_mask)
        tl.store(out_ptr + row_offs[:, None] * stride_out + column_offs[None, :],
                 (total / STREAMS).to(tl.bfloat16), mask=row_mask[:, None])

    @triton.jit
    def ngram_embed(
        ids_ptr, prev1_ptr, prev2_ptr, mult_ptr, vocab_ptr, offset_ptr,
        table_ptr, scale_ptr, out_ptr, stride_table, stride_out,
        HEADS: tl.constexpr, HEADS_PER_NGRAM: tl.constexpr, DIM: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        heads = tl.arange(0, HEADS)
        dims = tl.arange(0, DIM)
        current = tl.load(ids_ptr + row).to(tl.int64)
        prev1 = tl.load(prev1_ptr + row).to(tl.int64)
        prev2 = tl.load(prev2_ptr + row).to(tl.int64)
        bigram = (current * tl.load(mult_ptr)) ^ (prev1 * tl.load(mult_ptr + 1))
        trigram = bigram ^ (prev2 * tl.load(mult_ptr + 2))
        mixed = tl.where(heads < HEADS_PER_NGRAM, bigram, trigram)
        vocab = tl.load(vocab_ptr + heads)
        index = mixed % vocab
        index = tl.where(index < 0, index + vocab, index) + tl.load(offset_ptr + heads)
        values = tl.load(table_ptr + index[:, None] * stride_table + dims[None, :])
        scale = tl.load(scale_ptr).to(tl.float32)
        tl.store(out_ptr + row * stride_out + heads[:, None] * DIM + dims[None, :],
                 (values.to(tl.float32) * scale).to(tl.bfloat16))

    @triton.jit
    def ngram_gate(
        kv_ptr, x_ptr, wk_ptr, wq_ptr, wc_ptr, g_ptr, gn_ptr, stride_kv,
        stride_x, stride_g, eps, gate_scale, STREAMS: tl.constexpr,
        H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, H)
        value = tl.load(kv_ptr + row * stride_kv + STREAMS * H + offs).to(tl.float32)
        for s in tl.static_range(STREAMS):
            key = tl.load(kv_ptr + row * stride_kv + s * H + offs).to(tl.float32)
            key = (key * tl.math.rsqrt(tl.sum(key * key, axis=0) / H + eps)
                   * (1.0 + tl.load(wk_ptr + s * H + offs).to(tl.float32)))
            query = tl.load(x_ptr + row * stride_x + s * H + offs).to(tl.float32)
            query = (query * tl.math.rsqrt(tl.sum(query * query, axis=0) / H + eps)
                     * (1.0 + tl.load(wq_ptr + s * H + offs).to(tl.float32)))
            product = (key.to(tl.bfloat16).to(tl.float32)
                       * query.to(tl.bfloat16).to(tl.float32))
            gate = tl.sum(product.to(tl.bfloat16).to(tl.float32), axis=0)
            gate = gate.to(tl.bfloat16).to(tl.float32) * gate_scale
            root = tl.sqrt(tl.maximum(tl.abs(gate), 1e-6))
            gate = tl.where(gate > 0, root, tl.where(gate < 0, -root, 0.0))
            gated = (tl.sigmoid(gate) * value).to(tl.bfloat16).to(tl.float32)
            normed = (gated * tl.math.rsqrt(tl.sum(gated * gated, axis=0) / H + eps)
                      * (1.0 + tl.load(wc_ptr + s * H + offs).to(tl.float32)))
            tl.store(g_ptr + row * stride_g + s * H + offs, gated.to(tl.bfloat16))
            tl.store(gn_ptr + row * stride_g + s * H + offs, normed.to(tl.bfloat16))

    @triton.jit
    def ngram_conv(
        gn_ptr, g_ptr, w_ptr, history_ptr, start_ptr, seq_ptr, out_ptr,
        out_rows_ptr, stride_g, stride_history_seq, stride_history_col,
        stride_out, WIDTH: tl.constexpr, CHANNELS: tl.constexpr,
        TAPS: tl.constexpr, DILATION: tl.constexpr,
        HAS_HISTORY: tl.constexpr, BC: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BC + tl.arange(0, BC)
        position = row - tl.load(start_ptr + row)
        seq = tl.load(seq_ptr + row).to(tl.int64)
        total = tl.zeros((BC,), dtype=tl.float32)
        for tap in tl.static_range(TAPS):
            back = (TAPS - 1 - tap) * DILATION
            weight = tl.load(w_ptr + offs * TAPS + tap).to(tl.float32)
            if back == 0:
                value = tl.load(gn_ptr + row * stride_g + offs).to(tl.float32)
            else:
                inside = position >= back
                value = tl.load(gn_ptr + (row - back) * stride_g + offs,
                                mask=inside & (offs < CHANNELS), other=0.0)
                value = value.to(tl.float32)
                if HAS_HISTORY:
                    column = WIDTH + position - back
                    past = tl.load(history_ptr + seq * stride_history_seq
                                   + column * stride_history_col + offs,
                                   mask=(position < back) & (column >= 0),
                                   other=0.0)
                    value = tl.where(inside, value, past.to(tl.float32))
            total += weight * value
        silu = total / (1.0 + tl.exp(-total))
        gated = tl.load(g_ptr + row * stride_g + offs).to(tl.float32)
        out_row = tl.load(out_rows_ptr + row).to(tl.int64)
        tl.store(out_ptr + out_row * stride_out + offs,
                 (gated + silu.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16))

    _KERNELS.update(hc_inject_norm=hc_inject_norm, hc_mix=hc_mix,
                    ngram_embed=ngram_embed, ngram_gate=ngram_gate,
                    ngram_conv=ngram_conv)
    return _KERNELS


def _group_norm(torch, x, weight, eps, groups):
    """Gemma-style RMSNorm over each of groups equal slices of the last dim."""
    shape = x.shape
    x = x.float().reshape(*shape[:-1], groups, -1)
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (normed.reshape(shape) * (1.0 + weight.float())).to(torch.bfloat16)


def hc_inject_norm(x, weight, eps, streams, y=None, inject=None):
    """Add y times each stream's inject weight to x in place, then norm x.

    Args:
        x: (rows, streams * hidden) bf16 residual streams, updated in place
            when y is given.
        weight: (streams * hidden) norm weight, applied as 1 + weight.
        eps: The norm's epsilon.
        streams: The number of hyper-connection streams.
        y: Optional (rows, hidden) output of the sublayer before.
        inject: (rows, streams) fp32 weights y enters each stream with.

    Returns:
        (rows, streams * hidden) bf16 normed streams.
    """
    import torch

    rows, width = x.shape
    if y is not None and not x.is_cuda:
        x.copy_((x.float() + (y.float().unsqueeze(1) * inject.unsqueeze(-1))
                 .reshape(rows, width)).to(x.dtype))
    if not x.is_cuda:
        return _group_norm(torch, x, weight, eps, streams)
    normed = torch.empty_like(x)
    if rows == 0:
        return normed
    has_y = y is not None
    launch_triton(
        _kernels()["hc_inject_norm"], (rows,),
        (x, y if has_y else x, inject if has_y else x, weight, normed,
         x.stride(0), y.stride(0) if has_y else 0,
         inject.stride(0) if has_y else 0, normed.stride(0), eps),
        key=(width, streams, has_y),
        kwargs=dict(STREAMS=streams, H=width // streams, INJECT=has_y,
                    num_warps=8))
    return normed


def hc_mix(normed, projected, up, streams, rank, inject=True):
    """Mix the normed streams into one sublayer input.

    Args:
        normed: (rows, streams * hidden) output of hc_inject_norm.
        projected: (rows, rank [+ streams]) normed times the down
            projection, then the inject projection when inject is True.
        up: (streams * hidden, rank) up projection.
        streams: The number of hyper-connection streams.
        rank: The low rank of the mix.
        inject: Whether to return the inject weights.

    Returns:
        (rows, hidden) bf16 mixed input, and (rows, streams) fp32 inject
        weights or None.
    """
    import torch

    rows, width = normed.shape
    hidden = width // streams
    weights = (torch.empty((rows, streams), dtype=torch.float32,
                           device=normed.device) if inject else None)
    if not normed.is_cuda:
        low = projected[:, :rank].float() / streams
        low = (low * torch.sigmoid(low)).to(torch.bfloat16)
        mix = torch.sigmoid((low @ up.T).float()).to(torch.bfloat16)
        products = (mix.float() * normed.float()).to(torch.bfloat16)
        mixed = products.float().reshape(rows, streams, hidden).sum(1) / streams
        if inject:
            weights.copy_(2.0 * torch.sigmoid(
                projected[:, rank:rank + streams].float() / streams))
        return mixed.to(torch.bfloat16), weights
    mixed = torch.empty((rows, hidden), dtype=torch.bfloat16, device=normed.device)
    if rows == 0:
        return mixed, weights
    grid = ((rows + MIX_ROWS - 1) // MIX_ROWS, hidden // MIX_COLUMNS)
    launch_triton(
        _kernels()["hc_mix"], grid,
        (projected, normed, up, mixed, weights if inject else mixed, rows,
         projected.stride(0), normed.stride(0), up.stride(0), mixed.stride(0),
         weights.stride(0) if inject else 0),
        key=(streams, hidden, rank, inject),
        kwargs=dict(STREAMS=streams, H=hidden, RANK=rank, INJECT=inject,
                    BM=MIX_ROWS, BN=MIX_COLUMNS, BK=MIX_DEPTH, num_warps=4,
                    num_stages=2))
    return mixed, weights


def ngram_embed(ids, prev1, prev2, multipliers, vocab_sizes, offsets, table,
                scale, heads_per_ngram):
    """Hash each row's bigram and trigram and read their table rows.

    Args:
        ids: (rows,) token ids.
        prev1: (rows,) the token before each row, or the reset token.
        prev2: (rows,) the token two before each row, or the reset token.
        multipliers: (3,) int64 hash multipliers.
        vocab_sizes: (heads,) int64 rows of each hash head's table part.
        offsets: (heads,) int64 first row of each head's part.
        table: (table rows, dim) fp8 table.
        scale: (1,) the table's dequantization scale.
        heads_per_ngram: Hash heads per n-gram length.

    Returns:
        (rows, heads * dim) bf16 embeddings, the bigram heads first.
    """
    import torch

    rows, (heads, dim) = ids.shape[0], (vocab_sizes.shape[0], table.shape[1])
    if not ids.is_cuda:
        current, one, two = ids.long(), prev1.long(), prev2.long()
        bigram = current * multipliers[0] ^ one * multipliers[1]
        trigram = bigram ^ two * multipliers[2]
        mixed = torch.where(
            torch.arange(heads) < heads_per_ngram, bigram[:, None], trigram[:, None])
        index = torch.remainder(mixed, vocab_sizes) + offsets
        values = table[index].float() * scale.float()
        return values.to(torch.bfloat16).reshape(rows, heads * dim)
    out = torch.empty((rows, heads * dim), dtype=torch.bfloat16, device=ids.device)
    if rows == 0:
        return out
    launch_triton(
        _kernels()["ngram_embed"], (rows,),
        (ids, prev1, prev2, multipliers, vocab_sizes, offsets, table, scale,
         out, table.stride(0), out.stride(0)),
        key=(heads, heads_per_ngram, dim),
        kwargs=dict(HEADS=heads, HEADS_PER_NGRAM=heads_per_ngram, DIM=dim,
                    num_warps=4))
    return out


def ngram_gate(kv, x, key_weight, query_weight, conv_weight, eps, streams):
    """Gate the value by each stream's key-query match, then norm the result.

    Args:
        kv: (rows, streams * hidden + hidden) key projections, then value.
        x: (rows, streams * hidden) residual streams.
        key_weight: Norm weight of the keys.
        query_weight: Norm weight of the streams as queries.
        conv_weight: Norm weight of the gated values.
        eps: The norms' epsilon.
        streams: The number of hyper-connection streams.

    Returns:
        (rows, streams * hidden) gated values and their norm, bf16.
    """
    import torch

    rows, width = x.shape
    hidden = width // streams
    if not x.is_cuda:
        key = _group_norm(torch, kv[:, :width], key_weight, eps, streams)
        query = _group_norm(torch, x, query_weight, eps, streams)
        products = (key.float() * query.float()).to(torch.bfloat16)
        gate = products.float().reshape(rows, streams, hidden).sum(-1, keepdim=True)
        gate = gate.to(torch.bfloat16).float() / hidden ** 0.5
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        value = kv[:, width:].float().unsqueeze(1)
        gated = (torch.sigmoid(gate) * value).to(torch.bfloat16).reshape(rows, width)
        return gated, _group_norm(torch, gated, conv_weight, eps, streams)
    gated = torch.empty_like(x)
    normed = torch.empty_like(x)
    if rows == 0:
        return gated, normed
    launch_triton(
        _kernels()["ngram_gate"], (rows,),
        (kv, x, key_weight, query_weight, conv_weight, gated, normed,
         kv.stride(0), x.stride(0), gated.stride(0), eps, hidden ** -0.5),
        key=(streams, hidden),
        kwargs=dict(STREAMS=streams, H=hidden, num_warps=8))
    return gated, normed


def ngram_conv(normed, gated, weight, history, starts, sequences, out, out_rows,
               dilation):
    """Add each row's gated value and its dilated causal convolution to out.

    Args:
        normed: (rows, channels) convolution input, sequences back to back.
        gated: (rows, channels) gated values added beside the convolution.
        weight: (channels, taps) filter; the last tap is the current row.
        history: (sequences, width, channels) input columns before each
            sequence, oldest first, or None to start from zero.
        starts: (rows,) int64 first row of each row's sequence.
        sequences: (rows,) int64 sequence of each row.
        out: (chunk rows, channels) tensor the sum is written to.
        out_rows: (rows,) int64 row of out each row writes.
        dilation: Rows between taps.
    """
    import torch

    rows, channels = normed.shape
    taps = weight.shape[1]
    width = (taps - 1) * dilation
    if rows == 0:
        return
    if not normed.is_cuda:
        position = torch.arange(rows) - starts
        total = torch.zeros((rows, channels), dtype=torch.float32)
        for tap in range(taps):
            back = (taps - 1 - tap) * dilation
            source = (torch.arange(rows) - back).clamp_min(0)
            value = normed[source].float()
            inside = (position >= back).unsqueeze(1)
            past = torch.zeros_like(value)
            if history is not None:
                column = (width + position - back).clamp(0, width - 1)
                past = history[sequences, column].float()
                past[(width + position - back) < 0] = 0.0
            total += weight[:, tap].float() * torch.where(inside, value, past)
        silu = (total * torch.sigmoid(total)).to(torch.bfloat16).float()
        out[out_rows] = (gated.float() + silu).to(out.dtype)
        return
    has_history = history is not None
    launch_triton(
        _kernels()["ngram_conv"], (rows, channels // CONV_CHANNELS),
        (normed, gated, weight, history if has_history else normed, starts,
         sequences, out, out_rows, normed.stride(0),
         history.stride(0) if has_history else 0,
         history.stride(1) if has_history else 0, out.stride(0)),
        key=(channels, taps, dilation, has_history),
        kwargs=dict(WIDTH=width, CHANNELS=channels, TAPS=taps,
                    DILATION=dilation, HAS_HISTORY=has_history,
                    BC=CONV_CHANNELS, num_warps=4))
