"""Qwen4's fused GPU kernels against their torch paths, at the model's sizes."""

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")

STREAMS, HIDDEN, RANK = 4, 2048, 256


def _random(*shape, scale=1.0, generator=None):
    return (torch.randn(*shape, generator=generator) * scale).to(torch.bfloat16)


def _close(gpu, cpu, tolerance):
    difference = (gpu.float().cpu() - cpu.float()).abs().max().item()
    assert difference <= tolerance, difference


@pytest.mark.parametrize("rows", [1, 77, 300])
def test_a_hyper_connection_mixes_and_injects_as_its_torch_path(rows):
    from quail.backends.quail.executor.models.qwen4_kernels import (
        hc_inject_norm,
        hc_mix,
    )

    generator = torch.Generator().manual_seed(rows)
    width = STREAMS * HIDDEN
    x = _random(rows, width, generator=generator)
    y = _random(rows, HIDDEN, generator=generator)
    inject = torch.rand(rows, STREAMS, generator=generator) * 2
    weight = _random(width, scale=0.1, generator=generator)
    projection = _random(RANK + STREAMS, width, scale=0.02, generator=generator)
    up = _random(width, RANK, scale=0.1, generator=generator)

    cpu_x = x.clone()
    cpu_normed = hc_inject_norm(cpu_x, weight, 1e-6, STREAMS, y, inject)
    cpu_mixed, cpu_weights = hc_mix(cpu_normed, cpu_normed @ projection.T, up,
                                    STREAMS, RANK)
    gpu_x = x.cuda()
    gpu_normed = hc_inject_norm(gpu_x, weight.cuda(), 1e-6, STREAMS, y.cuda(),
                                inject.cuda())
    gpu_mixed, gpu_weights = hc_mix(gpu_normed, gpu_normed @ projection.cuda().T,
                                    up.cuda(), STREAMS, RANK)

    _close(gpu_x, cpu_x, 0.07)
    _close(gpu_normed, cpu_normed, 0.07)
    _close(gpu_mixed, cpu_mixed, 0.07)
    _close(gpu_weights, cpu_weights, 4e-3)


@pytest.mark.parametrize("history", [False, True])
def test_the_ngram_layer_kernels_match_their_torch_paths(history):
    from quail.backends.quail.executor.models.qwen4_kernels import (
        ngram_conv,
        ngram_embed,
        ngram_gate,
    )

    generator = torch.Generator().manual_seed(int(history))
    rows, width, heads, dim = 41, STREAMS * HIDDEN, 16, 128
    vocab_sizes = torch.tensor([10_007 + 2 * head for head in range(heads)])
    offsets = torch.cumsum(vocab_sizes, 0) - vocab_sizes
    table = torch.randn(int(vocab_sizes.sum()), dim,
                        generator=generator).to(torch.float8_e4m3fn)
    multipliers = torch.tensor([4_611_686_018_427_387_847, 3_074_457_345_618_258_603,
                                1_537_228_672_809_129_301])
    ids = torch.randint(0, 248_320, (rows,), generator=generator)
    prev1 = torch.randint(0, 248_320, (rows,), generator=generator)
    prev2 = torch.randint(0, 248_320, (rows,), generator=generator)
    scale = torch.tensor([0.25], dtype=torch.bfloat16)
    kv = _random(rows, width + HIDDEN, generator=generator)
    x = _random(rows, width, generator=generator)
    norms = [_random(width, scale=0.1, generator=generator) for _ in range(3)]
    weight = _random(width, 4, scale=0.3, generator=generator)
    lengths = torch.tensor([30, 1, 10])
    sequences = torch.repeat_interleave(torch.arange(3), lengths)
    starts = (torch.cumsum(lengths, 0) - lengths)[sequences]
    past = _random(3, 9, width, generator=generator) if history else None
    out_rows = torch.randperm(rows, generator=generator)

    cpu_embedded = ngram_embed(ids, prev1, prev2, multipliers, vocab_sizes,
                               offsets, table, scale, 8)
    cpu_gated, cpu_normed = ngram_gate(kv, x, *norms, 1e-6, STREAMS)
    cpu_out = torch.zeros(rows, width, dtype=torch.bfloat16)
    ngram_conv(cpu_normed, cpu_gated, weight, past, starts, sequences, cpu_out,
               out_rows, 3)

    def cuda(tensor):
        return None if tensor is None else tensor.cuda()

    gpu_embedded = ngram_embed(*map(cuda, (ids, prev1, prev2, multipliers,
                                           vocab_sizes, offsets)), table,
                               cuda(scale), 8)
    gpu_gated, gpu_normed = ngram_gate(cuda(kv), cuda(x), *map(cuda, norms),
                                       1e-6, STREAMS)
    gpu_out = torch.zeros(rows, width, dtype=torch.bfloat16, device="cuda")
    ngram_conv(cpu_normed.cuda(), cpu_gated.cuda(), cuda(weight), cuda(past),
               cuda(starts), cuda(sequences), gpu_out, cuda(out_rows), 3)

    _close(gpu_embedded, cpu_embedded, 0.0)
    _close(gpu_gated, cpu_gated, 0.07)
    _close(gpu_normed, cpu_normed, 0.07)
    _close(gpu_out, cpu_out, 0.07)
