"""Fused qk_norm_rope and qkv_norm_rope Triton kernels against reference math."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")


def _rms_norm_heads(values, weight, eps: float):
    normed = values * torch.rsqrt(values.pow(2).mean(dim=-1, keepdim=True) + eps)
    return normed if weight is None else normed * weight.float()


def _apply_neox_rope(values, cos, sin):
    half = values.shape[-1] // 2
    first, second = values[..., :half], values[..., half:]
    out_first = first * cos[:, None, :] - second * sin[:, None, :]
    out_second = second * cos[:, None, :] + first * sin[:, None, :]
    return torch.cat((out_first, out_second), dim=-1)


def _reference_qkv(qkv, positions, cos_sin_cache, q_weight, k_weight, *,
                   num_q_heads: int, num_kv_heads: int, head_dim: int,
                   eps: float):
    rows = qkv.shape[0]
    half = head_dim // 2
    q_width = num_q_heads * head_dim
    k_width = num_kv_heads * head_dim
    q_raw = qkv[:, :q_width].view(rows, num_q_heads, head_dim).float()
    k_raw = qkv[:, q_width:q_width + k_width].view(
        rows, num_kv_heads, head_dim).float()
    v_raw = qkv[:, q_width + k_width:].view(rows, num_kv_heads, head_dim).float()
    cos = cos_sin_cache[positions, :half].float()
    sin = cos_sin_cache[positions, half:].float()
    q_out = _apply_neox_rope(_rms_norm_heads(q_raw, q_weight, eps), cos, sin)
    k_out = _apply_neox_rope(_rms_norm_heads(k_raw, k_weight, eps), cos, sin)
    v_out = _rms_norm_heads(v_raw, None, eps)
    return (
        q_out.to(torch.bfloat16).reshape(rows, q_width),
        k_out.to(torch.bfloat16).reshape(rows, k_width),
        v_out.to(torch.bfloat16).reshape(rows, k_width),
    )


def test_qk_and_qkv_norm_rope_match_reference_for_non_power_of_two_head_counts():
    from quail.backends.quail.executor.attention import Engine

    torch.manual_seed(0)
    rows = 19
    eps = 1e-6
    for num_q_heads, num_kv_heads, head_dim in (
        (40, 8, 128),
        (24, 6, 128),
        (32, 8, 128),
        (1, 1, 128),
        (15, 3, 256),
    ):
        qkv = torch.randn(
            rows, (num_q_heads + 2 * num_kv_heads) * head_dim,
            device="cuda", dtype=torch.bfloat16)
        positions = torch.randint(0, 64, (rows,), device="cuda", dtype=torch.int64)
        angles = torch.randn(64, head_dim // 2, device="cuda", dtype=torch.float32)
        cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(
            torch.bfloat16)
        q_weight = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
        k_weight = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)

        expected_q, expected_k, expected_v = _reference_qkv(
            qkv, positions, cos_sin_cache, q_weight, k_weight,
            num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
            head_dim=head_dim, eps=eps)

        engine = Engine.__new__(Engine)
        engine.torch = torch
        engine.num_q_heads = num_q_heads
        engine.num_kv_heads = num_kv_heads
        engine.head_dim = head_dim
        engine.rotary = SimpleNamespace(cos_sin_cache=cos_sin_cache)
        attn = SimpleNamespace(
            q_norm=SimpleNamespace(weight=q_weight, variance_epsilon=eps),
            k_norm=SimpleNamespace(weight=k_weight, variance_epsilon=eps))

        actual_q, actual_k = engine.custom_qk_norm_rope(qkv, positions, attn)
        torch.testing.assert_close(actual_q, expected_q, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(actual_k, expected_k, rtol=1e-2, atol=1e-2)

        actual_q, actual_k = engine.qk_norm_rope_heads(
            qkv, positions, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
            head_dim=head_dim, q_weight=q_weight, k_weight=k_weight, eps=eps,
            cos_sin_cache=cos_sin_cache)
        torch.testing.assert_close(actual_q, expected_q, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(actual_k, expected_k, rtol=1e-2, atol=1e-2)

        actual_q, actual_k, actual_v = engine.qkv_norm_rope_heads(
            qkv, positions, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
            head_dim=head_dim, q_weight=q_weight, k_weight=k_weight, eps=eps,
            cos_sin_cache=cos_sin_cache)
        torch.testing.assert_close(actual_q, expected_q, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(actual_k, expected_k, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(actual_v, expected_v, rtol=1e-2, atol=1e-2)
