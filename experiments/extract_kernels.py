"""Candidate extraction kernels for matched, on-device benchmarks."""

import torch
import triton

from quail.backends.quail.executor.gdn_prepare import prepare
from quail.backends.quail.executor.masked_argmax import masked_argmax


def swiglu(x, weight):
    """Project both halves and retain only the gated result."""
    from quack.gemm_interface import gemm_act

    return gemm_act(
        x,
        weight.T,
        activation="swiglu",
        store_preact=False,
        concat_layout=("B",),
        tuned=False,
    )[1]


def install_swiglu():
    from quail.backends.quail.executor.models.qwen3_5 import Qwen35Pipeline

    def mlp(self, layer, x):
        act = swiglu(x, layer.gate_up_proj.weight)
        return self._linear(act, layer.down_proj)

    Qwen35Pipeline._mlp = mlp


@torch.inference_mode()
def benchmark():
    import xgrammar as xgr
    from torch.nn.functional import linear
    from vllm.third_party.flash_linear_attention.ops import fused_post_conv_prep

    from quail.backends.quail.executor import gdn
    from quail.backends.quail.executor.models.lfm3_kernels import sequence_starts
    from quail.backends.quail.executor.models.qwen3_5_kernels import silu_mul

    torch.manual_seed(407)
    records = []

    def random(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    def timing(op):
        return triton.testing.do_bench(op, warmup=10, rep=60, quantiles=[0.5, 0.1, 0.9])

    def compare(name, base, variants):
        expected = base()
        for key, op in {"reference": base, **variants}.items():
            result = dict(case=name, kernel=key)
            try:
                actual = op()
                assert len(actual) == len(expected)
                result["max_error"] = [
                    (a.float() - b.float()).abs().max().item()
                    for a, b in zip(actual, expected, strict=True)
                ]
                result["unequal"] = [
                    (a != b).count_nonzero().item()
                    for a, b in zip(actual, expected, strict=True)
                ]
                result["ms"] = timing(op)
            except Exception as error:
                result["error"] = str(error)[-600:]
            print(result, flush=True)
            records.append(result)

    for n in (1, 16, 256):
        width = 248320
        logits = random(n, width)
        mask = torch.randint(
            -(2**31), 2**31 - 1, (n, width // 32), device="cuda", dtype=torch.int32
        )
        logits[0, 31:33] = 9
        logits[0, -1] = 9
        mask[0, -1] = -1
        mask[0, 0:2] = -1
        if n > 1:
            mask[1] = 0

        def ref():
            y = logits.float()
            xgr.apply_token_bitmask_inplace(y, mask, backend="triton")
            return (y.argmax(-1),)

        compare(
            f"mask-{n}",
            ref,
            {
                str(size): lambda size=size: (masked_argmax(logits, mask, size),)
                for size in (2048, 4096, 8192)
            },
        )
    for hv, hidden, ffn in ((32, 2560, 18432), (48, 5120, 34816)):
        hk = 16
        c = (2 * hk + hv) * 128
        for n in (512, 8192, 24576):
            lengths = (1, 2, 3, 129, n - 135)
            starts = sequence_starts(torch, lengths, "cuda")
            bounds = torch.tensor(
                [0, *lengths], device="cuda", dtype=torch.int32
            ).cumsum(0, dtype=torch.int32)
            phase = gdn.GdnPhase(torch.arange(n, device="cuda"), bounds, lengths)
            x = random(n, c + hv * 128)[:, :c]
            w = random(c, 4)
            b, a = random(n, hv * 2).chunk(2, -1)
            log_a, bias = random(hv).float(), random(hv)

            def ref_prepare():
                mixed = gdn.causal_conv_kernel(x, w, phase, None)[0]
                return fused_post_conv_prep(
                    conv_output=mixed,
                    a=a,
                    b=b,
                    A_log=log_a,
                    dt_bias=bias,
                    num_k_heads=hk,
                    head_k_dim=128,
                    head_v_dim=128,
                    apply_l2norm=True,
                    output_g_exp=True,
                )

            compare(
                f"prepare-{hv}-{n}",
                ref_prepare,
                {
                    str(r): lambda r=r: prepare(
                        x, w, a, b, log_a, bias, starts, hk, hv, r
                    )
                    for r in (4, 8, 16, 32)
                },
            )
            x = random(n, hidden)
            w = random(ffn, hidden) / hidden**0.5
            compare(
                f"swiglu-{hv}-{n}",
                lambda: (silu_mul(linear(x, w)),),
                {"quack": lambda: (swiglu(x, w),)},
            )
    return records
