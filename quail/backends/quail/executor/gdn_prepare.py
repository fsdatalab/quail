"""Fused convolution and gate preparation for fresh Gated DeltaNet sequences."""

import torch
import triton
import triton.language as tl

from quail.backends.quail.executor.attention import launch_triton


@triton.jit
def _prepare(x, weight, a, b, log_a, bias, starts, q, k, v, decay, beta,
             n, sx, sa, sb, hk: tl.constexpr, hv: tl.constexpr, rows: tl.constexpr):
    """Four-tap SiLU convolution, head normalization and recurrent gates."""
    t = tl.program_id(0) * rows + tl.arange(0, rows)
    t64 = t.to(tl.int64)
    head = tl.program_id(1)
    d = tl.arange(0, 128)
    offset = head * 128 + d
    first = tl.load(starts + t64, t < n, other=0)
    acc = tl.full((rows, 128), 0.0, tl.float32)
    for i in tl.static_range(4):
        position = t + i - 3
        in_sequence = (position >= first) & (t < n)
        col = tl.load(x + position.to(tl.int64)[:, None] * sx + offset[None, :],
                      in_sequence[:, None], 0.).to(tl.float32)
        w = tl.load(weight + offset * 4 + i).to(tl.float32)
        acc += col * w[None, :]
    y = (acc / (1.0 + tl.exp(-acc))).to(tl.bfloat16)
    if head < 2 * hk:
        z = y.to(tl.float32)
        inv = 1.0 / tl.sqrt(tl.sum(z * z, axis=1) + 1e-6)
        index = (t64[:, None] * hk + head % hk) * 128 + d[None, :]
        normed = (z * inv[:, None]).to(tl.bfloat16)
        if head < hk:
            tl.store(q + index, normed, (t < n)[:, None])
        else:
            tl.store(k + index, normed, (t < n)[:, None])
    else:
        h = head - 2 * hk
        index_v = (t64[:, None] * hv + h) * 128 + d[None, :]
        tl.store(v + index_v, y, (t < n)[:, None])
        u = tl.load(a + t64 * sa + h, t < n, 0.).to(tl.float32)
        r = tl.load(b + t64 * sb + h, t < n, 0.).to(tl.float32)
        u += tl.load(bias + h).to(tl.float32)
        sp = tl.where(u > 0, u + tl.log(1.0 + tl.exp(-u)), tl.log(1.0 + tl.exp(u)))
        g = -tl.exp(tl.load(log_a + h).to(tl.float32)) * tl.where(u <= 20, sp, u)
        tl.store(decay + t64 * hv + h, tl.exp(g), t < n)
        tl.store(beta + t64 * hv + h, tl.sigmoid(r), t < n)


def prepare(x, weight, a, b, log_a, bias, starts, hk, hv, rows):
    """Prepare a fresh packed batch with no checkpoint writes."""
    n = len(x)
    q = x.new_empty((n, hk, 128))
    k = torch.empty_like(q)
    v = x.new_empty((n, hv, 128))
    decay = x.new_empty((n, hv), dtype=torch.float32)
    beta = torch.empty_like(decay)
    launch_triton(
        _prepare, (triton.cdiv(n, rows), 2 * hk + hv),
        (x, weight, a, b, log_a, bias, starts, q, k, v, decay, beta,
         n, x.stride(0), a.stride(0), b.stride(0)),
        key=(hk, hv, rows),
        kwargs=dict(hk=hk, hv=hv, rows=rows, num_warps=4))
    return q, k, v, decay, beta
