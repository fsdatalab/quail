"""Attention version and FP8 GEMM dispatch without a GPU."""

import sys
from types import ModuleType, SimpleNamespace

from helpers.fakes import named

from quail.backends.quail.executor.attention import (
    Engine,
    flash_attention_version,
)


def check_attention_dispatch_preserves_each_device_path(
        monkeypatch, capability, head_dim, page_tokens, max_q, backend,
        version):
    calls = []

    def fake_attention(*args, **kwargs):
        calls.append(("fa", kwargs))
        return "fa-out", None

    def fake_flashinfer(self, query, keys, values, metadata, **kwargs):
        calls.append(("flashinfer", metadata))
        return "flashinfer-out"

    def fake_triton(self, query, keys, values, cu_q, max_q, used, max_used,
                    table, **kwargs):
        calls.append(("triton", dict(block_table=table, seqused_k=used)))
        return "triton-out"

    flash = ModuleType("vllm.vllm_flash_attn")
    flash.flash_attn_varlen_func = fake_attention
    monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn", flash)
    monkeypatch.setattr(Engine, "_flashinfer_paged", fake_flashinfer)
    monkeypatch.setattr(Engine, "triton_paged", fake_triton)
    engine = Engine.__new__(Engine)
    engine.fa_version = flash_attention_version(capability)
    metadata = object()
    query = SimpleNamespace(shape=(4, 16, head_dim))
    keys = SimpleNamespace(shape=(64, page_tokens, 4, head_dim))
    result = engine._paged(
        query, keys, keys, "cu", max_q, "used", 32,
        SimpleNamespace(shape=(4, 1)), causal=True, softmax_scale=1.0,
        metadata=metadata)
    assert result == f"{backend}-out"
    actual, args = calls.pop()
    assert actual == backend
    if backend == "flashinfer":
        assert args is metadata
        return
    assert args["block_table"].shape == (4, 1)
    assert args["seqused_k"] == "used"
    if backend == "fa":
        assert args["fa_version"] == version


def test_attention_dispatch_preserves_each_device_path(monkeypatch):
    for capability, head_dim, page_tokens, max_q, backend, version in [
        ((9, 0), 128, 16, 8, "fa", 3),
        ((10, 0), 512, 128, 8, "flashinfer", None),
        ((10, 0), 256, 128, 32, "fa", 4),
        ((10, 0), 256, 128, 16, "triton", None),
        ((10, 0), 256, 128, 1, "triton", None),
        ((10, 0), 256, 16, 1, "fa", 4),
    ]:
        named(
            f"capability={capability} head_dim={head_dim} "
            f"page_tokens={page_tokens} max_q={max_q} "
            f"backend={backend} version={version}",
            check_attention_dispatch_preserves_each_device_path,
            monkeypatch=monkeypatch, capability=capability, head_dim=head_dim,
            page_tokens=page_tokens, max_q=max_q, backend=backend,
            version=version)


def test_the_gated_delta_rule_passes_bounds_flashinfer_takes_on_each_gpu(
        monkeypatch):
    import torch

    from quail.backends.quail.executor.gdn import _flashinfer_delta_rule

    class CudaRows(torch.Tensor):
        is_cuda = True

    seen = []
    prefill = ModuleType("flashinfer.gdn_prefill")
    prefill.chunk_gated_delta_rule = (
        lambda **kwargs: seen.append(kwargs["cu_seqlens"].dtype) or "out")
    monkeypatch.setitem(sys.modules, "flashinfer", ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.gdn_prefill", prefill)
    cpu_rows = torch.zeros(4, 1, 2)
    rows = cpu_rows.as_subclass(CudaRows)
    bounds = torch.tensor([0, 4], dtype=torch.int32)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for capability in ((9, 0), (10, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability",
                            lambda *_, capability=capability: capability)
        _flashinfer_delta_rule(rows, rows, rows, rows[..., 0], rows[..., 0],
                               None, bounds, False)
    # CPU tensors on a GPU host must not ask CUDA for the CPU's capability
    monkeypatch.setattr(
        torch.cuda, "get_device_capability",
        lambda device=None: (_ for _ in ()).throw(ValueError(device)))
    _flashinfer_delta_rule(
        cpu_rows, cpu_rows, cpu_rows, cpu_rows[..., 0], cpu_rows[..., 0],
        None, bounds, False)
    # H100's context-parallel kernel takes int64, B200's int32
    assert seen == [torch.int64, torch.int32, torch.int64]


def test_qk_norm_rope_pads_non_power_of_two_head_counts():
    import torch

    calls = []

    class FakeKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((self.name, grid, kwargs))

            return launch

    engine = Engine.__new__(Engine)
    engine.torch = torch
    engine._kernels = {"qk": FakeKernel("qk"), "qkv": FakeKernel("qkv")}
    engine.head_dim = 128
    engine.rotary = SimpleNamespace(cos_sin_cache=torch.zeros(8, 128))

    for num_q_heads, num_kv_heads, qh_pow2, kh_pow2 in [
        (40, 8, 64, 8),
        (24, 6, 32, 8),
        (32, 8, 32, 8),
        (1, 1, 1, 1),
    ]:
        engine.num_q_heads = num_q_heads
        engine.num_kv_heads = num_kv_heads
        qkv = torch.zeros(3, (num_q_heads + 2 * num_kv_heads) * 128,
                          dtype=torch.bfloat16)
        positions = torch.zeros(3, dtype=torch.int64)
        attn = SimpleNamespace(
            q_norm=SimpleNamespace(weight=torch.ones(128),
                                   variance_epsilon=1e-6),
            k_norm=SimpleNamespace(weight=torch.ones(128),
                                   variance_epsilon=1e-6))

        engine.custom_qk_norm_rope(qkv, positions, attn)
        engine.qk_norm_rope_heads(
            qkv, positions, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
            head_dim=128, q_weight=attn.q_norm.weight,
            k_weight=attn.k_norm.weight, eps=1e-6,
            cos_sin_cache=engine.rotary.cos_sin_cache)
        engine.qkv_norm_rope_heads(
            qkv, positions, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
            head_dim=128, q_weight=attn.q_norm.weight,
            k_weight=attn.k_norm.weight, eps=1e-6,
            cos_sin_cache=engine.rotary.cos_sin_cache)

        for expected_name in ("qk", "qk", "qkv"):
            name, grid, kwargs = calls.pop(0)
            assert name == expected_name
            assert grid == (3,)
            assert kwargs["QH"] == num_q_heads
            assert kwargs["KH"] == num_kv_heads
            assert kwargs["QH_POW2"] == qh_pow2
            assert kwargs["KH_POW2"] == kh_pow2
