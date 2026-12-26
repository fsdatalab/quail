"""CPU unit tests for Qwen4 MoE config, spec, PLE, HC, and QSA forward pass."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from quail.backends.quail.backend import QuailBackend
from quail.backends.quail.executor.cuda_graphs import (
    PiecewiseBuffers,
    PiecewiseGraphs,
)
from quail.backends.quail.executor.gdn import GdnPhase
from quail.backends.quail.executor.model_loading import engine_args
from quail.backends.quail.executor.models import qwen4
from quail.backends.quail.executor.models.qwen4 import Qwen4Pipeline
from quail.baselines.vllm import stock_vllm_backend
from quail.common import budgets
from quail.specs import B200, H100_SXM, MODELS, QWEN4_35B_A3B_FP8, ModelSpec
from quail.specs.files import tokenizer_file_in

torch = pytest.importorskip("torch")
F = torch.nn.functional


def test_qwen4_spec_is_registered_and_accepted_by_quail_and_vllm():
    assert MODELS["qwen4-35b-a3b-fp8"] == QWEN4_35B_A3B_FP8
    assert QWEN4_35B_A3B_FP8.arch == "qwen4"
    assert QWEN4_35B_A3B_FP8.hf_name == "Qwen/Qwen4-35B-A3B-FP8"
    assert QuailBackend().supports(QWEN4_35B_A3B_FP8, H100_SXM, 1).supported
    assert QuailBackend().supports(QWEN4_35B_A3B_FP8, B200, 1).supported
    assert stock_vllm_backend().supports(QWEN4_35B_A3B_FP8, H100_SXM, 1).supported
    assert stock_vllm_backend().supports(QWEN4_35B_A3B_FP8, B200, 1).supported
    graphs = PiecewiseGraphs.for_specs(None, QWEN4_35B_A3B_FP8, H100_SXM)
    assert graphs is not None
    assert graphs.token_buckets[0] == 1
    assert graphs.token_buckets[-1] == 4_096
    assert budgets.graph_memory_bytes(QWEN4_35B_A3B_FP8, H100_SXM) > 0
    budget = budgets.chunk_budget(QWEN4_35B_A3B_FP8, H100_SXM)
    full_pages, sliding_pages = budgets.arena_pages(
        QWEN4_35B_A3B_FP8, H100_SXM, budget
    )
    assert full_pages > 0
    assert sliding_pages == 0
    slots = budgets.checkpoint_slots(
        QWEN4_35B_A3B_FP8, H100_SXM, budget, full_pages
    )
    assert slots > 0


def test_qwen4_with_nvfp4_experts_requires_fp4_tensor_cores():
    model = MODELS["qwen4-35b-a3b-nvfp4"]
    assert QuailBackend().supports(model, B200, 1).supported
    assert not QuailBackend().supports(model, H100_SXM, 1).supported
    assert stock_vllm_backend().supports(model, B200, 1).supported
    assert not stock_vllm_backend().supports(model, H100_SXM, 1).supported


def test_tokenizer_compat_fallback_and_qwen4_engine_args(tmp_path):
    compat = tmp_path / "tokenizer-compat"
    compat.mkdir()
    compat_file = compat / "tokenizer.json"
    compat_file.write_text("{}")
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "text_config": {"dtype": "bfloat16"},
            }
        )
    )
    assert tokenizer_file_in(tmp_path) == str(compat_file)
    args = engine_args(tmp_path)
    assert args["tokenizer"] == str(compat)
    assert "dtype" not in args


HIDDEN = 8
STREAMS = 4
HYPER_HIDDEN = HIDDEN * STREAMS
HC_LOWRANK = 4
Q_HEADS = 4
KV_HEADS = 2
HEAD_DIM = 8
ROTARY_DIM = 4
GDN_KEY_HEADS = 2
GDN_VALUE_HEADS = 2
GDN_DIM = 4
CONV_DIM = 2 * GDN_KEY_HEADS * GDN_DIM + GDN_VALUE_HEADS * GDN_DIM
VALUE_DIM = GDN_VALUE_HEADS * GDN_DIM
IDX_HEADS = 2
IDX_KV_HEADS = 1
IDX_HEAD_DIM = 8
COMPRESS_RATIO = 4
BLOCK_TOPK = 2
TOKEN_TOPK = BLOCK_TOPK * COMPRESS_RATIO
NGRAM_SIZE = 3
HEADS_PER_NGRAM = 2
NGRAM_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM
PLE_EMBED_DIM = 8
PLE_HEAD_DIM = PLE_EMBED_DIM // NGRAM_HEADS
PLE_CONV_K = 4
EOS_ID = 0
PAGE_TOKENS = 8


def _linear(in_dim, out_dim):
    module = torch.nn.Linear(in_dim, out_dim, bias=False).to(torch.bfloat16)
    torch.nn.init.normal_(module.weight, std=0.15)
    module.quant_method = SimpleNamespace(
        apply=lambda m, x, bias: F.linear(x, m.weight, bias)
    )
    return module


def _gemma_norm(x, weight, eps=1e-6):
    xf = x.float()
    rrms = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * rrms * (1.0 + weight.float())).to(x.dtype)


class _RotaryCallable:
    def __init__(self, max_positions=64):
        inv = 1.0 / (10000.0 ** (torch.arange(0, ROTARY_DIM, 2).float() / ROTARY_DIM))
        angles = torch.arange(max_positions).float()[:, None] * inv[None, :]
        self.cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(
            torch.bfloat16
        )
        self.rotary_dim = ROTARY_DIM
        self.is_neox_style = True

    def __call__(self, positions, q, k):
        rows = q.shape[0]
        half = ROTARY_DIM // 2
        c = self.cos_sin_cache[positions.long(), :half].float().unsqueeze(1)
        s = self.cos_sin_cache[positions.long(), half:].float().unsqueeze(1)

        def rot(t, heads):
            t3 = t.view(rows, heads, HEAD_DIM)
            x1, x2 = t3[..., :half].float(), t3[..., half:ROTARY_DIM].float()
            r1 = (x1 * c - x2 * s).to(t.dtype)
            r2 = (x2 * c + x1 * s).to(t.dtype)
            return torch.cat((r1, r2, t3[..., ROTARY_DIM:]), dim=-1).view(rows, -1)

        return rot(q, Q_HEADS), rot(k, KV_HEADS)


class _FakeArena:
    def __init__(self, num_layers, num_pages, page_tokens, num_state_slots):
        self.num_pages = num_pages
        self.page_tokens = page_tokens
        self.num_state_slots = num_state_slots
        self.sliding_layers = frozenset()
        self.has_sliding = False
        self.k = [
            torch.zeros(
                num_pages * page_tokens, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16
            )
            for _ in range(num_layers)
        ]
        self.v = [
            torch.zeros(
                num_pages * page_tokens, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16
            )
            for _ in range(num_layers)
        ]
        self.gdn_state = torch.zeros(num_state_slots, num_layers, VALUE_DIM)
        self.conv_state = torch.zeros(num_state_slots, num_layers, 3, CONV_DIM)

    def paged_kv(self, layer):
        shape = (self.num_pages, self.page_tokens, KV_HEADS, HEAD_DIM)
        return self.k[layer].view(shape), self.v[layer].view(shape)


class _FakeEngine:
    def __init__(self, arena, **kwargs):
        self.torch = torch
        self.arena = arena
        self.num_kv_heads = kwargs.get("num_kv_heads", KV_HEADS)
        self.head_dim = kwargs.get("head_dim", HEAD_DIM)

    def write_kv(self, k3, v3, meta, *, copy_tail=True):
        if meta.get("kv_written", False):
            return
        layer = meta["layer"]
        u = meta["unified"]
        tail_src, tail_dst = u.get("tail_src"), u.get("tail_dst")
        if copy_tail and tail_src is not None and tail_src.numel() > 0:
            live_t = tail_dst >= 0
            ts, td = tail_src[live_t], tail_dst[live_t]
            self.arena.k[layer][td] = self.arena.k[layer][ts]
            self.arena.v[layer][td] = self.arena.v[layer][ts]
        live = u["dst"] >= 0
        self.arena.k[layer][u["dst"][live]] = k3[u["src"][live]]
        self.arena.v[layer][u["dst"][live]] = v3[u["src"][live]]

    def attention_unified(self, q3, k3, v3, meta, *, softmax_scale=None):
        self.write_kv(k3, v3, meta)
        layer = meta["layer"]
        kp, vp = self.arena.paged_kv(layer)
        u = meta["unified"]
        cu = u["cu_q"].tolist()
        table = u["table"]
        used = u["used"].tolist()
        group = Q_HEADS // KV_HEADS
        scale = HEAD_DIM**-0.5 if softmax_scale is None else softmax_scale
        out = torch.zeros_like(q3)
        for req in range(len(cu) - 1):
            start, end = cu[req], cu[req + 1]
            qlen = end - start
            seen = used[req]
            keys = kp[table[req].long()].reshape(-1, KV_HEADS, HEAD_DIM)[:seen]
            vals = vp[table[req].long()].reshape(-1, KV_HEADS, HEAD_DIM)[:seen]
            k_rep = keys.repeat_interleave(group, dim=1)
            v_rep = vals.repeat_interleave(group, dim=1)
            for j in range(qlen):
                vis = seen - qlen + j + 1
                scores = torch.einsum(
                    "hd,khd->hk", q3[start + j].float(), k_rep[:vis].float()
                ) * scale
                weights = torch.softmax(scores, dim=-1)
                out[start + j] = torch.einsum(
                    "hk,khd->hd", weights, v_rep[:vis].float()
                ).to(q3.dtype)
        meta["layer"] += 1
        return out.reshape(q3.shape[0], -1)


def _fake_gdn_core(_spec, tensors, phases, arena, slot):
    qkv = tensors["qkv"]
    b = tensors["b"]
    a = tensors["a"]
    out = torch.zeros(
        (qkv.shape[0], GDN_VALUE_HEADS, GDN_DIM), dtype=qkv.dtype, device=qkv.device
    )
    for phase in phases:
        cu = phase.cu_seqlens.tolist()
        for req in range(len(cu) - 1):
            start, end = cu[req], cu[req + 1]
            rows = (
                torch.arange(start, end)
                if phase.contiguous_from_zero
                else phase.rows[start:end]
            )
            state = (
                torch.zeros(VALUE_DIM)
                if phase.read_slots is None
                else arena.gdn_state[int(phase.read_slots[req].item()), slot].clone()
            )
            vals = qkv.index_select(0, rows)[:, 2 * GDN_KEY_HEADS * GDN_DIM:].float()
            gates = torch.sigmoid(
                b.index_select(0, rows).float() + a.index_select(0, rows).float()
            )
            step_outs = []
            for j in range(len(rows)):
                state = 0.8 * state + vals[j]
                step_outs.append(
                    (state.view(GDN_VALUE_HEADS, GDN_DIM) * gates[j].unsqueeze(-1)).to(
                        qkv.dtype
                    )
                )
            if phase.output:
                out.index_copy_(0, rows, torch.stack(step_outs, dim=0))
            if phase.write_slots is not None:
                arena.gdn_state[int(phase.write_slots[req].item()), slot] = state
    return out


def _make_hc(use_combine=True):
    norm_w = (torch.randn(HYPER_HIDDEN) * 0.1).to(torch.bfloat16)
    hc = SimpleNamespace(
        num_streams=STREAMS,
        hc_lowrank=HC_LOWRANK,
        hidden_size=HIDDEN,
        hyper_hidden_size=HYPER_HIDDEN,
        rms_norm_eps=1e-6,
        use_combine=use_combine,
        pad_size=0,
        hc_norm=SimpleNamespace(weight=norm_w),
        input_mix_weight_up=_linear(HC_LOWRANK, HYPER_HIDDEN),
    )
    if use_combine:
        hc.input_mix_weight_down_block_inject = _linear(
            HYPER_HIDDEN, HC_LOWRANK + STREAMS
        )
    else:
        hc.input_mix_weight_down = _linear(HYPER_HIDDEN, HC_LOWRANK)
    return hc


def _make_moe():
    shared = SimpleNamespace(
        gate_up_proj=_linear(HIDDEN, 2 * HIDDEN),
        down_proj=_linear(HIDDEN, HIDDEN),
        act_fn=lambda x: (F.silu(x[:, :HIDDEN].float()) * x[:, HIDDEN:].float()).to(
            x.dtype
        ),
    )
    routed_lin = _linear(HIDDEN, HIDDEN)
    return SimpleNamespace(
        shared_expert=shared,
        shared_expert_gate=_linear(HIDDEN, 1),
        experts=lambda hidden_states, router_logits: F.linear(
            hidden_states, routed_lin.weight
        ),
    )


def _make_ple():
    sizes = [11, 13, 17, 19]
    offsets = [0, 11, 24, 41]
    total_vocab = sum(sizes)
    host_weight = (
        torch.randn(total_vocab, PLE_HEAD_DIM) * 0.5
    ).to(torch.float8_e4m3fn)
    weight_scale = torch.tensor([0.25], dtype=torch.float32)
    table = SimpleNamespace(
        host_weight=host_weight,
        uva_weight=None,
        weight_scale=weight_scale,
    )
    ple_emb = SimpleNamespace(
        ngram_size=NGRAM_SIZE,
        heads_per_ngram=HEADS_PER_NGRAM,
        ngram_heads=NGRAM_HEADS,
        head_dim=PLE_HEAD_DIM,
        eos_token_id=EOS_ID,
        layer_multipliers=torch.tensor([3, 7, 11], dtype=torch.long),
        ngram_heads_vocab_sizes=torch.tensor(sizes, dtype=torch.long),
        ngram_heads_offsets=torch.tensor(offsets, dtype=torch.long),
        ngram_embedding=table,
    )
    conv_w = (torch.randn(HYPER_HIDDEN, 1, PLE_CONV_K) * 0.1).to(torch.bfloat16)
    return SimpleNamespace(
        hidden_size=HIDDEN,
        num_streams=STREAMS,
        hc_hidden_size=HYPER_HIDDEN,
        conv_kernel_size=PLE_CONV_K,
        short_conv_dilation=NGRAM_SIZE,
        conv_state_len=(PLE_CONV_K - 1) * NGRAM_SIZE,
        ple_embedding=ple_emb,
        kv_proj=_linear(PLE_EMBED_DIM, HYPER_HIDDEN + HIDDEN),
        norm_key=SimpleNamespace(
            weight=(torch.randn(HYPER_HIDDEN) * 0.1).to(torch.bfloat16),
            variance_epsilon=1e-6,
        ),
        norm_query=SimpleNamespace(
            weight=(torch.randn(HYPER_HIDDEN) * 0.1).to(torch.bfloat16),
            variance_epsilon=1e-6,
        ),
        norm_conv=SimpleNamespace(
            weight=(torch.randn(HYPER_HIDDEN) * 0.1).to(torch.bfloat16),
            variance_epsilon=1e-6,
        ),
        conv1d=SimpleNamespace(weight=conv_w),
    )


def _make_gdn_layer(with_ple=False):
    gdn = SimpleNamespace(
        in_proj_qkvz=_linear(HIDDEN, CONV_DIM + VALUE_DIM),
        in_proj_ba=_linear(HIDDEN, 2 * GDN_VALUE_HEADS),
        conv1d=SimpleNamespace(
            weight=torch.randn(CONV_DIM, 1, 4, dtype=torch.bfloat16), bias=None
        ),
        A_log=None,
        dt_bias=None,
        norm=lambda core, z: (core.float() * torch.sigmoid(z.float())).to(core.dtype),
        out_proj=_linear(VALUE_DIM, HIDDEN),
        conv_dim=CONV_DIM,
        value_dim=VALUE_DIM,
    )
    return SimpleNamespace(
        ple=_make_ple() if with_ple else None,
        linear_attn=gdn,
        mlp=_make_moe(),
        attn_hyper_connection=_make_hc(True),
        mlp_hyper_connection=_make_hc(True),
    )


def _make_qsa_layer():
    q_size = Q_HEADS * HEAD_DIM
    kv_size = KV_HEADS * HEAD_DIM
    q_norm_w = (torch.randn(HEAD_DIM) * 0.1).to(torch.bfloat16)
    k_norm_w = (torch.randn(HEAD_DIM) * 0.1).to(torch.bfloat16)
    idx_q_w = (torch.randn(IDX_HEAD_DIM) * 0.1).to(torch.bfloat16)
    idx_k_w = (torch.randn(IDX_HEAD_DIM) * 0.1).to(torch.bfloat16)
    indexer = SimpleNamespace(
        index_num_heads=IDX_HEADS,
        index_kv_heads=IDX_KV_HEADS,
        index_head_dim=IDX_HEAD_DIM,
        token_topk=TOKEN_TOPK,
        compress_ratio=COMPRESS_RATIO,
        block_topk=BLOCK_TOPK,
        index_qk_proj=_linear(HIDDEN, (IDX_HEADS + IDX_KV_HEADS) * IDX_HEAD_DIM),
        q_layernorm=SimpleNamespace(weight=idx_q_w, variance_epsilon=1e-6),
        k_layernorm=SimpleNamespace(weight=idx_k_w, variance_epsilon=1e-6),
    )
    attn = SimpleNamespace(
        num_heads=Q_HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        q_size=q_size,
        kv_size=kv_size,
        scaling=HEAD_DIM**-0.5,
        qkv_proj=_linear(HIDDEN, 2 * q_size + 2 * kv_size),
        o_proj=_linear(q_size, HIDDEN),
        q_norm=lambda x: _gemma_norm(x, q_norm_w),
        k_norm=lambda x: _gemma_norm(x, k_norm_w),
        rotary_emb=_RotaryCallable(),
        indexer=indexer,
    )
    return SimpleNamespace(
        ple=None,
        self_attn=attn,
        mlp=_make_moe(),
        attn_hyper_connection=_make_hc(True),
        mlp_hyper_connection=_make_hc(True),
    )


def _build_synthetic_model():
    torch.manual_seed(42)
    embed = torch.nn.Embedding(32, HIDDEN).to(torch.bfloat16)
    torch.nn.init.normal_(embed.weight, std=0.2)
    layers = [
        _make_gdn_layer(with_ple=False),
        _make_gdn_layer(with_ple=True),
        _make_gdn_layer(with_ple=False),
        _make_qsa_layer(),
    ]
    final_mixer = _make_hc(use_combine=False)
    text_model = SimpleNamespace(
        embed_tokens=embed,
        layers=layers,
        hyper_connection_mixer=final_mixer,
    )
    return SimpleNamespace(
        language_model=SimpleNamespace(model=text_model),
        visual=None,
        quail_vllm_config=None,
    )


def _reference_single_sequence(model, token_ids):
    """Independent single-sequence PyTorch reference matching Qwen4 math."""
    text = model.language_model.model
    seq_len = len(token_ids)
    ids = torch.tensor(token_ids, dtype=torch.long)
    positions = torch.arange(seq_len, dtype=torch.long)
    hidden = torch.cat([text.embed_tokens(ids)] * STREAMS, dim=-1)

    def hc_mix(hc, h):
        xn = _gemma_norm(
            h.unflatten(-1, (STREAMS, HIDDEN)),
            hc.hc_norm.weight.view(STREAMS, HIDDEN),
            hc.rms_norm_eps,
        ).flatten(-2)
        if hc.use_combine:
            di = F.linear(xn, hc.input_mix_weight_down_block_inject.weight)
            lr, inj = di.split([HC_LOWRANK, STREAMS], dim=-1)
        else:
            lr = F.linear(xn, hc.input_mix_weight_down.weight)
            inj = None
        lr = F.silu(lr.float() / STREAMS).to(h.dtype)
        gate = torch.sigmoid(F.linear(lr, hc.input_mix_weight_up.weight).float())
        mixed = (
            gate.unflatten(-1, (STREAMS, HIDDEN))
            * xn.float().unflatten(-1, (STREAMS, HIDDEN))
        ).mean(dim=-2)
        return mixed.to(h.dtype), inj

    def hc_combine(h, block, inj):
        res = h.float().unflatten(-1, (STREAMS, HIDDEN))
        w = 2.0 * torch.sigmoid(inj.float() / STREAMS)
        return (res + block.float().unsqueeze(-2) * w.unsqueeze(-1)).flatten(-2).to(
            h.dtype
        )

    for layer in text.layers:
        if layer.ple is not None:
            ple = layer.ple
            emb = ple.ple_embedding
            table = emb.ngram_embedding
            ngram_rows = []
            for j in range(seq_len):
                crossed = False
                hist = [ids[j]]
                for shift in range(1, NGRAM_SIZE):
                    cand = ids[j - shift] if j - shift >= 0 else torch.tensor(EOS_ID)
                    if crossed:
                        cand = torch.tensor(EOS_ID)
                    elif int(cand.item()) == EOS_ID:
                        crossed = True
                    hist.append(cand)
                parts = []
                for ng in range(2, NGRAM_SIZE + 1):
                    mixed = hist[0] * emb.layer_multipliers[0]
                    for s in range(1, ng):
                        mixed = torch.bitwise_xor(
                            mixed, hist[s] * emb.layer_multipliers[s]
                        )
                    lo = (ng - 2) * HEADS_PER_NGRAM
                    hi = lo + HEADS_PER_NGRAM
                    idx_h = (
                        torch.remainder(mixed, emb.ngram_heads_vocab_sizes[lo:hi])
                        + emb.ngram_heads_offsets[lo:hi]
                    )
                    parts.append(idx_h)
                ngram_rows.append(torch.cat(parts))
            ngram_ids = torch.stack(ngram_rows, dim=0)
            ple_vecs = (
                table.host_weight[ngram_ids].to(torch.bfloat16)
                * table.weight_scale.to(torch.bfloat16)
            ).flatten(-2)
            kv = F.linear(ple_vecs, ple.kv_proj.weight)
            key, val = kv.split([HYPER_HIDDEN, HIDDEN], dim=-1)
            kn = _gemma_norm(
                key.view(seq_len, STREAMS, HIDDEN),
                ple.norm_key.weight.view(STREAMS, HIDDEN),
            )
            qn = _gemma_norm(
                hidden.view(seq_len, STREAMS, HIDDEN),
                ple.norm_query.weight.view(STREAMS, HIDDEN),
            )
            dot = (
                (kn.float() * qn.float())
                .to(torch.bfloat16)
                .float()
                .sum(dim=-1, keepdim=True)
                .to(torch.bfloat16)
                .float()
            )
            d = (dot / math.sqrt(float(HIDDEN))).to(torch.bfloat16).float()
            sign = torch.where(d < 0, -1.0, torch.where(d > 0, 1.0, 0.0))
            g = torch.sigmoid(
                sign * torch.sqrt(torch.clamp(d.abs(), min=1e-6)).to(torch.bfloat16)
            ).to(torch.bfloat16).float()
            gated = (
                (g * val.unsqueeze(1).float()).to(torch.bfloat16).reshape(seq_len, -1)
            )
            conv_in = _gemma_norm(
                gated.view(seq_len, STREAMS, HIDDEN),
                ple.norm_conv.weight.view(STREAMS, HIDDEN),
            ).reshape(seq_len, -1)
            conv_w = ple.conv1d.weight.squeeze(1)
            pad = torch.zeros(ple.conv_state_len, HYPER_HIDDEN, dtype=torch.bfloat16)
            win = torch.cat((pad, conv_in), dim=0)
            acc = torch.zeros(seq_len, HYPER_HIDDEN, dtype=torch.float32)
            for tap in range(PLE_CONV_K):
                off = tap * NGRAM_SIZE
                acc += win[off:off + seq_len].float() * conv_w[:, tap].float()
            conv_y = F.silu(acc.to(torch.bfloat16).float()).to(torch.bfloat16)
            ple_sum = (gated + conv_y).to(torch.bfloat16)
            hidden = (hidden.float() + ple_sum.float()).to(torch.bfloat16)

        x, inj = hc_mix(layer.attn_hyper_connection, hidden)
        if hasattr(layer, "linear_attn"):
            m = layer.linear_attn
            mixed = F.linear(x, m.in_proj_qkvz.weight)
            ba = F.linear(x, m.in_proj_ba.weight)
            qkv, z = mixed.split([CONV_DIM, VALUE_DIM], dim=-1)
            b, a = ba.chunk(2, dim=-1)
            state = torch.zeros(VALUE_DIM)
            vals = qkv[:, 2 * GDN_KEY_HEADS * GDN_DIM:].float()
            gates = torch.sigmoid(b.float() + a.float())
            steps = []
            for j in range(seq_len):
                state = 0.8 * state + vals[j]
                steps.append(
                    (state.view(GDN_VALUE_HEADS, GDN_DIM) * gates[j].unsqueeze(-1)).to(
                        x.dtype
                    )
                )
            core = torch.stack(steps, dim=0)
            gated = m.norm(core.reshape(-1, GDN_DIM), z.reshape(-1, GDN_DIM)).reshape(
                seq_len, -1
            )
            attn_out = F.linear(gated, m.out_proj.weight)
        else:
            a = layer.self_attn
            qkv = F.linear(x, a.qkv_proj.weight)
            qg, k, v = qkv.split([2 * a.q_size, a.kv_size, a.kv_size], dim=-1)
            q, gate = qg.view(seq_len, Q_HEADS, 2 * HEAD_DIM).chunk(2, dim=-1)
            q = a.q_norm(q)
            k = a.k_norm(k.view(seq_len, KV_HEADS, HEAD_DIM))
            q, k = a.rotary_emb(
                positions, q.reshape(seq_len, -1), k.reshape(seq_len, -1)
            )
            q3 = q.view(seq_len, Q_HEADS, HEAD_DIM)
            k3 = k.view(seq_len, KV_HEADS, HEAD_DIM)
            v3 = v.view(seq_len, KV_HEADS, HEAD_DIM)
            idx_qk = F.linear(x, a.indexer.index_qk_proj.weight)
            iq_raw, ik_raw = idx_qk.split(
                [IDX_HEADS * IDX_HEAD_DIM, IDX_KV_HEADS * IDX_HEAD_DIM], dim=-1
            )
            iq_norm = _gemma_norm(
                iq_raw.view(seq_len, IDX_HEADS, IDX_HEAD_DIM),
                a.indexer.q_layernorm.weight,
            )
            iq = qwen4._apply_partial_rope_cpu(a.rotary_emb, positions, iq_norm).float()
            num_blocks = seq_len // COMPRESS_RATIO
            comp_keys = []
            for blk in range(num_blocks):
                pooled = (
                    ik_raw[blk * COMPRESS_RATIO:(blk + 1) * COMPRESS_RATIO]
                    .float()
                    .mean(dim=0)
                    .to(x.dtype)
                )
                kn = _gemma_norm(pooled, a.indexer.k_layernorm.weight).view(1, 1, -1)
                kr = qwen4._apply_partial_rope_cpu(
                    a.rotary_emb,
                    torch.tensor([blk * COMPRESS_RATIO]),
                    kn,
                )
                comp_keys.append(kr.view(-1))
            comp_k = (
                torch.stack(comp_keys, dim=0).float()
                if comp_keys
                else torch.empty(0, IDX_HEAD_DIM)
            )
            group = Q_HEADS // KV_HEADS
            k_rep = k3.repeat_interleave(group, dim=1)
            v_rep = v3.repeat_interleave(group, dim=1)
            out = torch.zeros_like(q3)
            for j in range(seq_len):
                vis_blocks = (j + 1) // COMPRESS_RATIO
                if seq_len <= TOKEN_TOPK + COMPRESS_RATIO - 1:
                    sel = list(range(j + 1))
                else:
                    sel = []
                    if vis_blocks > 0:
                        dots = torch.einsum("hd,bd->bh", iq[j], comp_k[:vis_blocks])
                        scores = torch.relu(dots).sum(dim=-1)
                        k_sel = min(BLOCK_TOPK, vis_blocks)
                        top = torch.topk(
                            scores, k_sel, largest=True, sorted=False
                        ).indices
                        for b_id in top.tolist():
                            start_tok = b_id * COMPRESS_RATIO
                            sel.extend(range(start_tok, start_tok + COMPRESS_RATIO))
                    sel.extend(range(vis_blocks * COMPRESS_RATIO, j + 1))
                sel_t = torch.tensor(sel, dtype=torch.long)
                scores = torch.einsum(
                    "hd,khd->hk", q3[j].float(), k_rep[sel_t].float()
                ) * a.scaling
                weights = torch.softmax(scores, dim=-1)
                out[j] = torch.einsum("hk,khd->hd", weights, v_rep[sel_t].float()).to(
                    q3.dtype
                )
            gated = (
                out.reshape(seq_len, -1) * torch.sigmoid(gate.reshape(seq_len, -1))
            ).to(x.dtype)
            attn_out = F.linear(gated, a.o_proj.weight)
        hidden = hc_combine(hidden, attn_out, inj)

        x, inj = hc_mix(layer.mlp_hyper_connection, hidden)
        mlp = layer.mlp
        gu = F.linear(x, mlp.shared_expert.gate_up_proj.weight)
        shared = F.linear(
            mlp.shared_expert.act_fn(gu), mlp.shared_expert.down_proj.weight
        )
        sg = F.linear(x, mlp.shared_expert_gate.weight)
        routed = mlp.experts(x, x)
        mlp_out = (routed.float() + torch.sigmoid(sg.float()) * shared.float()).to(
            x.dtype
        )
        hidden = hc_combine(hidden, mlp_out, inj)

    final_x, _ = hc_mix(text.hyper_connection_mixer, hidden)
    return final_x


def test_qwen4_pipeline_matches_reference_for_short_long_and_chunked_suffix(
    monkeypatch,
):
    monkeypatch.setattr(qwen4, "gdn_core", _fake_gdn_core)
    model = _build_synthetic_model()
    spec = ModelSpec(
        name="synthetic-qwen4",
        params=1_000,
        layers=4,
        hidden=HIDDEN,
        num_q_heads=Q_HEADS,
        num_kv_heads=KV_HEADS,
        d_head=HEAD_DIM,
        ffn_width=HIDDEN,
        w_bytes=2.0,
        arch="qwen4",
        layer_kinds=(
            "gated_delta_net",
            "gated_delta_net",
            "gated_delta_net",
            "full_attention",
        ),
        gdn_key_heads=GDN_KEY_HEADS,
        gdn_value_heads=GDN_VALUE_HEADS,
        gdn_key_dim=GDN_DIM,
        gdn_value_dim=GDN_DIM,
        attn_output_gate=True,
        conv_width=4,
    )

    # 1. Short sequence (<= QSA budget: 6 tokens) and long sequence (> QSA budget:
    #    18 tokens, including an EOS reset token inside the sequence).
    for tokens in (
        [5, 12, 3, 9, 14, 7],
        [4, 9, 2, 11, 6, 0, 15, 8, 3, 19, 1, 13, 7, 22, 5, 10, 17, 2],
    ):
        seq_len = len(tokens)
        num_pages = (seq_len + PAGE_TOKENS - 1) // PAGE_TOKENS + 2
        arena = _FakeArena(4, num_pages, PAGE_TOKENS, num_state_slots=4)
        pipe = Qwen4Pipeline(model, arena, spec=spec, engine_class=_FakeEngine)
        rows = torch.arange(seq_len, dtype=torch.long)
        phase = GdnPhase(
            rows=rows,
            cu_seqlens=torch.tensor([0, seq_len], dtype=torch.int32),
            lengths=(seq_len,),
            read_slots=None,
            write_slots=torch.tensor([0], dtype=torch.long),
            contiguous_from_zero=True,
        )
        page_ids = list(range((seq_len + PAGE_TOKENS - 1) // PAGE_TOKENS))
        chunk = SimpleNamespace(
            input_ids=torch.tensor(tokens, dtype=torch.long),
            positions=rows,
            tokens=seq_len,
            final_indices=rows,
            attention_mode="unified",
            meta={
                "layer": 0,
                "gdn": [phase],
                "unified": {
                    "src": rows,
                    "dst": rows,
                    "tail_src": None,
                    "tail_dst": None,
                    "cu_q": torch.tensor([0, seq_len], dtype=torch.int32),
                    "max_q": seq_len,
                    "table": torch.tensor([page_ids], dtype=torch.int32),
                    "used": torch.tensor([seq_len], dtype=torch.int32),
                    "max_used": seq_len,
                    "causal": True,
                },
            },
        )
        actual = pipe.forward_chunk(chunk)
        expected = _reference_single_sequence(model, tokens)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    # 2. Chunked document prefix (10 tokens, mid-page end) followed by two
    #    independent suffixes (6 tokens each, total 16 > QSA budget) reading
    #    the same document checkpoint without overwriting it.
    doc = [4, 9, 2, 11, 6, 15, 8, 3, 19, 1]
    suf1 = [13, 7, 22, 5, 10, 17]
    suf2 = [25, 2, 14, 18, 6, 9]
    arena = _FakeArena(4, num_pages=10, page_tokens=PAGE_TOKENS, num_state_slots=4)
    pipe = Qwen4Pipeline(model, arena, spec=spec, engine_class=_FakeEngine)

    doc_rows = torch.arange(len(doc), dtype=torch.long)
    doc_chunk = SimpleNamespace(
        input_ids=torch.tensor(doc, dtype=torch.long),
        positions=doc_rows,
        tokens=len(doc),
        final_indices=torch.tensor([len(doc) - 1], dtype=torch.long),
        attention_mode="unified",
        meta={
            "layer": 0,
            "gdn": [
                GdnPhase(
                    rows=doc_rows,
                    cu_seqlens=torch.tensor([0, len(doc)], dtype=torch.int32),
                    lengths=(len(doc),),
                    read_slots=None,
                    write_slots=torch.tensor([0], dtype=torch.long),
                    contiguous_from_zero=True,
                )
            ],
            "unified": {
                "src": doc_rows,
                "dst": doc_rows,
                "tail_src": None,
                "tail_dst": None,
                "cu_q": torch.tensor([0, len(doc)], dtype=torch.int32),
                "max_q": len(doc),
                "table": torch.tensor([[0, 1]], dtype=torch.int32),
                "used": torch.tensor([len(doc)], dtype=torch.int32),
                "max_used": len(doc),
                "causal": True,
            },
        },
    )
    pipe.forward_chunk(doc_chunk)

    # Doc occupies page 0 (tokens 0..7) and page 1 offsets 0..1 (tokens 8..9).
    # Suffix 1 copies page 1 offsets 0..1 to page 2 and writes tokens 10..15.
    # Suffix 2 copies page 1 offsets 0..1 to page 3 and writes tokens 10..15.
    suf_tokens = suf1 + suf2
    suf_rows = torch.arange(len(suf_tokens), dtype=torch.long)
    suf_positions = torch.tensor(
        list(range(len(doc), len(doc) + len(suf1)))
        + list(range(len(doc), len(doc) + len(suf2))),
        dtype=torch.long,
    )
    suf_dst = torch.tensor(
        [2 * PAGE_TOKENS + 2 + i for i in range(len(suf1))]
        + [3 * PAGE_TOKENS + 2 + i for i in range(len(suf2))],
        dtype=torch.long,
    )
    tail_src = torch.tensor([8, 9, 8, 9], dtype=torch.long)
    tail_dst = torch.tensor(
        [2 * PAGE_TOKENS, 2 * PAGE_TOKENS + 1, 3 * PAGE_TOKENS, 3 * PAGE_TOKENS + 1],
        dtype=torch.long,
    )
    cu_suf = torch.tensor([0, len(suf1), len(suf_tokens)], dtype=torch.int32)
    used_suf = torch.tensor(
        [len(doc) + len(suf1), len(doc) + len(suf2)], dtype=torch.int32
    )
    suf_chunk = SimpleNamespace(
        input_ids=torch.tensor(suf_tokens, dtype=torch.long),
        positions=suf_positions,
        tokens=len(suf_tokens),
        final_indices=torch.tensor(
            [len(suf1) - 1, len(suf_tokens) - 1], dtype=torch.long
        ),
        attention_mode="unified",
        meta={
            "layer": 0,
            "gdn": [
                GdnPhase(
                    rows=suf_rows,
                    cu_seqlens=cu_suf,
                    lengths=(len(suf1), len(suf2)),
                    read_slots=torch.tensor([0, 0], dtype=torch.long),
                    write_slots=None,
                    contiguous_from_zero=True,
                )
            ],
            "unified": {
                "src": suf_rows,
                "dst": suf_dst,
                "tail_src": tail_src,
                "tail_dst": tail_dst,
                "cu_q": cu_suf,
                "max_q": len(suf1),
                "table": torch.tensor([[0, 2], [0, 3]], dtype=torch.int32),
                "used": used_suf,
                "max_used": len(doc) + len(suf1),
                "causal": True,
            },
        },
    )
    actual_suf = pipe.forward_chunk(suf_chunk)
    expected_1 = _reference_single_sequence(model, doc + suf1)[-1]
    expected_2 = _reference_single_sequence(model, doc + suf2)[-1]
    torch.testing.assert_close(actual_suf[0], expected_1, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(actual_suf[1], expected_2, rtol=1e-2, atol=1e-2)

    # 3. Single chunk containing BOTH a contiguous_from_zero prefix phase AND a
    #    trailing suffix phase (as pack_chunk emits for a fresh prefix + suffix).
    arena2 = _FakeArena(4, num_pages=6, page_tokens=PAGE_TOKENS, num_state_slots=4)
    pipe2 = Qwen4Pipeline(model, arena2, spec=spec, engine_class=_FakeEngine)
    full_seq = doc + suf1
    p_len = len(doc)
    s_len = len(suf1)
    total_len = len(full_seq)
    p_rows = torch.arange(p_len, dtype=torch.long)
    s_rows = torch.arange(p_len, total_len, dtype=torch.long)
    both_chunk = SimpleNamespace(
        input_ids=torch.tensor(full_seq, dtype=torch.long),
        positions=torch.arange(total_len, dtype=torch.long),
        tokens=total_len,
        final_indices=torch.tensor([total_len - 1], dtype=torch.long),
        attention_mode="unified",
        meta={
            "layer": 0,
            "gdn": [
                GdnPhase(
                    rows=p_rows,
                    cu_seqlens=torch.tensor([0, p_len], dtype=torch.int32),
                    lengths=(p_len,),
                    read_slots=None,
                    write_slots=torch.tensor([0], dtype=torch.long),
                    contiguous_from_zero=True,
                ),
                GdnPhase(
                    rows=s_rows,
                    cu_seqlens=torch.tensor([0, s_len], dtype=torch.int32),
                    lengths=(s_len,),
                    read_slots=torch.tensor([0], dtype=torch.long),
                    write_slots=None,
                    contiguous_from_zero=False,
                ),
            ],
            "unified": {
                "src": torch.arange(total_len, dtype=torch.long),
                "dst": torch.arange(total_len, dtype=torch.long),
                "tail_src": None,
                "tail_dst": None,
                "cu_q": torch.tensor([0, total_len], dtype=torch.int32),
                "max_q": total_len,
                "table": torch.tensor([[0, 1]], dtype=torch.int32),
                "used": torch.tensor([total_len], dtype=torch.int32),
                "max_used": total_len,
                "causal": True,
            },
        },
    )
    actual_both = pipe2.forward_chunk(both_chunk)
    torch.testing.assert_close(actual_both[0], expected_1, rtol=1e-2, atol=1e-2)


def test_qwen4_piecewise_pieces_and_mixers_match_eager_with_padding(monkeypatch):
    monkeypatch.setattr(qwen4, "gdn_core", _fake_gdn_core)
    model = _build_synthetic_model()
    spec = ModelSpec(
        name="synthetic-qwen4",
        params=1_000,
        layers=4,
        hidden=HIDDEN,
        num_q_heads=Q_HEADS,
        num_kv_heads=KV_HEADS,
        d_head=HEAD_DIM,
        ffn_width=HIDDEN,
        w_bytes=2.0,
        arch="qwen4",
        layer_kinds=(
            "gated_delta_net",
            "gated_delta_net",
            "gated_delta_net",
            "full_attention",
        ),
        gdn_key_heads=GDN_KEY_HEADS,
        gdn_value_heads=GDN_VALUE_HEADS,
        gdn_key_dim=GDN_DIM,
        gdn_value_dim=GDN_DIM,
        attn_output_gate=True,
        conv_width=4,
    )
    tokens = [4, 9, 2, 11, 6, 0, 15, 8, 3, 19, 1, 13, 7, 22, 5, 10, 17, 2]
    seq_len = len(tokens)
    num_pages = (seq_len + PAGE_TOKENS - 1) // PAGE_TOKENS + 2
    rows = torch.arange(seq_len, dtype=torch.long)
    page_ids = list(range((seq_len + PAGE_TOKENS - 1) // PAGE_TOKENS))

    def make_chunk():
        phase = GdnPhase(
            rows=rows,
            cu_seqlens=torch.tensor([0, seq_len], dtype=torch.int32),
            lengths=(seq_len,),
            read_slots=None,
            write_slots=torch.tensor([0], dtype=torch.long),
            contiguous_from_zero=True,
        )
        return SimpleNamespace(
            input_ids=torch.tensor(tokens, dtype=torch.long),
            positions=rows,
            tokens=seq_len,
            final_indices=rows,
            attention_mode="unified",
            meta={
                "layer": 0,
                "gdn": [phase],
                "unified": {
                    "src": rows,
                    "dst": rows,
                    "tail_src": None,
                    "tail_dst": None,
                    "cu_q": torch.tensor([0, seq_len], dtype=torch.int32),
                    "max_q": seq_len,
                    "table": torch.tensor([page_ids], dtype=torch.int32),
                    "used": torch.tensor([seq_len], dtype=torch.int32),
                    "max_used": seq_len,
                    "causal": True,
                },
            },
        )

    arena_eager = _FakeArena(4, num_pages, PAGE_TOKENS, num_state_slots=4)
    pipe_eager = Qwen4Pipeline(model, arena_eager, spec=spec, engine_class=_FakeEngine)
    with torch.inference_mode():
        eager_out = pipe_eager.forward_chunk(make_chunk())

        arena_pw = _FakeArena(4, num_pages, PAGE_TOKENS, num_state_slots=4)
        pipe_pw = Qwen4Pipeline(model, arena_pw, spec=spec, engine_class=_FakeEngine)
        chunk_pw = make_chunk()
        buffers = PiecewiseBuffers(pipe_pw, seq_len + 6, device="cpu")
        buffers.copy(chunk_pw)
        chunk_pw.meta["kv_written"] = True
        pipe_pw.prepare_graph_chunk(chunk_pw)
        buffers.piece(pipe_pw, 0)
        for index in range(len(pipe_pw.layers)):
            buffers.mixer(pipe_pw, index, chunk_pw)
            buffers.piece(pipe_pw, index + 1)
        pw_out = buffers.output.index_select(0, chunk_pw.final_indices)
    torch.testing.assert_close(pw_out, eager_out, rtol=1e-2, atol=1e-2)


def test_qwen4_decode_graph_preconditions_reject_unsupported_chunks():
    class CudaTensor(torch.Tensor):
        is_cuda = True

    model = _build_synthetic_model()
    for layer in model.language_model.model.layers:
        if hasattr(layer, "linear_attn"):
            m = layer.linear_attn
            m.A_log = torch.zeros(GDN_VALUE_HEADS)
            m.dt_bias = torch.zeros(GDN_VALUE_HEADS)
            m.norm = SimpleNamespace(
                weight=torch.ones(GDN_DIM), eps=1e-6, activation="sigmoid"
            )
        if getattr(layer, "ple", None) is not None:
            layer.ple.ple_embedding.ngram_embedding.uva_weight = torch.zeros(1)
    spec = ModelSpec(
        name="synthetic-qwen4-gdn128",
        params=1_000,
        layers=4,
        hidden=HIDDEN,
        num_q_heads=Q_HEADS,
        num_kv_heads=KV_HEADS,
        d_head=HEAD_DIM,
        ffn_width=HIDDEN,
        w_bytes=2.0,
        arch="qwen4",
        layer_kinds=(
            "gated_delta_net",
            "gated_delta_net",
            "gated_delta_net",
            "full_attention",
        ),
        gdn_key_heads=GDN_KEY_HEADS,
        gdn_value_heads=GDN_VALUE_HEADS,
        gdn_key_dim=128,
        gdn_value_dim=GDN_DIM,
        attn_output_gate=True,
        conv_width=4,
    )
    arena = _FakeArena(4, num_pages=4, page_tokens=PAGE_TOKENS, num_state_slots=4)
    pipe = Qwen4Pipeline(model, arena, spec=spec, engine_class=_FakeEngine)
    graphs = PiecewiseGraphs(pipe, token_buckets=(64,), memory_bytes=1024)
    graphs.storage = arena.k
    graphs.pool = (0, 1)
    graphs.graphs = [object()]
    pipe.piecewise_graphs = graphs

    def make_decode_chunk(**overrides):
        n = 4
        phase = GdnPhase(
            rows=torch.arange(n, dtype=torch.long),
            cu_seqlens=torch.arange(n + 1, dtype=torch.int32),
            lengths=(1,) * n,
            read_slots=torch.arange(n, dtype=torch.long),
            write_slots=torch.arange(n, dtype=torch.long),
            output=True,
            contiguous_from_zero=True,
            state_rows=torch.arange(1, n + 1, dtype=torch.long),
            write_slots_i32=torch.arange(n, dtype=torch.int32),
            same_unique_slots=overrides.get("same_unique_slots", True),
        )
        unified = {
            "src": torch.arange(n, dtype=torch.long),
            "dst": torch.arange(n, dtype=torch.long),
            "tail_src": None,
            "tail_dst": None,
            "cu_q": torch.arange(n + 1, dtype=torch.int32),
            "max_q": 1,
            "table": torch.zeros((n, 2), dtype=torch.int32),
            "used": torch.ones(n, dtype=torch.int32),
            "max_used": 1,
            "causal": overrides.get("causal", True),
        }
        meta = {"layer": 0, "gdn": [phase], "unified": unified}
        if overrides.get("shared") is not None:
            meta["shared"] = overrides["shared"]
        return SimpleNamespace(
            input_ids=torch.zeros(n, dtype=torch.long).as_subclass(CudaTensor),
            positions=torch.arange(n, dtype=torch.long),
            tokens=n,
            final_indices=torch.arange(n, dtype=torch.long),
            attention_mode="unified",
            meta=meta,
        )

    assert pipe._can_use_decode_graph(make_decode_chunk()) is not None
    assert pipe._can_use_decode_graph(make_decode_chunk(shared={})) is None
    assert pipe._can_use_decode_graph(make_decode_chunk(causal=False)) is None
    assert (
        pipe._can_use_decode_graph(make_decode_chunk(same_unique_slots=False)) is None
    )

    graphs.storage = []
    assert pipe._can_use_decode_graph(make_decode_chunk()) is None
    graphs.storage = arena.k

    gdn_mixer = pipe.layers[0].linear_attn
    gdn_mixer.conv1d.bias = torch.zeros(CONV_DIM)
    assert pipe._can_use_decode_graph(make_decode_chunk()) is None
    gdn_mixer.conv1d.bias = None

    gdn_mixer.norm.activation = "silu"
    assert pipe._can_use_decode_graph(make_decode_chunk()) is None
    gdn_mixer.norm.activation = "sigmoid"
    saved_conv = arena.conv_state
    arena.conv_state = None
    assert pipe._can_use_decode_graph(make_decode_chunk()) is None
    arena.conv_state = saved_conv
    assert pipe._can_use_decode_graph(make_decode_chunk()) is not None


def test_gdn_core_triton_fallback_casts_bf16_state_to_float32(monkeypatch):
    import sys

    from quail.backends.quail.executor import gdn

    spec = SimpleNamespace(
        gdn_key_heads=2,
        gdn_value_heads=2,
        gdn_key_dim=4,
        gdn_value_dim=4,
    )
    conv_dim = 2 * 2 * 4 + 2 * 4
    rows = 2
    arena = SimpleNamespace(
        gdn_state=torch.ones((2, 1, 2, 4, 4), dtype=torch.bfloat16),
        conv_state=torch.zeros((2, 1, 3, conv_dim), dtype=torch.bfloat16),
    )
    phase = GdnPhase(
        rows=torch.arange(rows, dtype=torch.long),
        cu_seqlens=torch.tensor([0, rows], dtype=torch.int32),
        lengths=(rows,),
        read_slots=torch.tensor([0], dtype=torch.long),
        write_slots=torch.tensor([1], dtype=torch.long),
        output=True,
        contiguous_from_zero=True,
        contiguous_span=(0, rows),
    )
    seen_dtypes = []

    def fake_conv(x, weight, phase, history, bias, **kwargs):
        return x, torch.zeros((1, 3, conv_dim), dtype=x.dtype)

    def fake_prep(conv_output, a, b, A_log, dt_bias, **kwargs):
        q = torch.zeros((rows, 2, 4), dtype=torch.bfloat16)
        k = torch.zeros((rows, 2, 4), dtype=torch.bfloat16)
        v = torch.zeros((rows, 2, 4), dtype=torch.bfloat16)
        g_t = torch.zeros((rows, 2), dtype=torch.float32)
        b_t = torch.zeros((rows, 2), dtype=torch.float32)
        return q, k, v, g_t, b_t

    def fake_delta(q, k, v, g_t, beta, state, cu, scale, *, output_final_state, **kw):
        seen_dtypes.append(state.dtype)
        return torch.zeros((rows, 2, 4), dtype=torch.bfloat16), state + 1.0

    monkeypatch.setattr(gdn, "causal_conv_kernel", fake_conv)
    monkeypatch.setattr(gdn, "gated_delta_kernel", fake_delta)
    monkeypatch.setattr(gdn, "gdn_prefill_backend", lambda: "triton")
    monkeypatch.setitem(
        sys.modules,
        "vllm.third_party.flash_linear_attention.ops",
        SimpleNamespace(fused_post_conv_prep=fake_prep),
    )
    tensors = {
        "qkv": torch.zeros((rows, conv_dim), dtype=torch.bfloat16),
        "b": torch.zeros((rows, 2), dtype=torch.bfloat16),
        "a": torch.zeros((rows, 2), dtype=torch.bfloat16),
        "conv_weight": torch.zeros((conv_dim, 4), dtype=torch.bfloat16),
        "conv_bias": None,
        "A_log": torch.zeros(2),
        "dt_bias": torch.zeros(2),
    }
    gdn.gdn_core(spec, tensors, [phase], arena, 0)
    assert seen_dtypes == [torch.float32]
    assert arena.gdn_state.dtype == torch.bfloat16
    assert torch.all(arena.gdn_state[1, 0] == 2.0)


def test_gated_delta_kernel_casts_bf16_initial_state_to_float32(monkeypatch):
    import sys

    from quail.backends.quail.executor import gdn

    seen_dtypes = []

    def fake_chunk(q, k, v, g, beta, *, initial_state, cu_seqlens, **kwargs):
        seen_dtypes.append(initial_state.dtype)
        return torch.zeros_like(v), initial_state

    monkeypatch.setattr(gdn, "gdn_prefill_backend", lambda: "triton")
    monkeypatch.setitem(
        sys.modules,
        "vllm.third_party.flash_linear_attention.ops",
        SimpleNamespace(chunk_gated_delta_rule=fake_chunk),
    )
    q = torch.zeros((2, 2, 4), dtype=torch.bfloat16)
    k = torch.zeros((2, 2, 4), dtype=torch.bfloat16)
    v = torch.zeros((2, 2, 4), dtype=torch.bfloat16)
    g_t = torch.zeros((2, 2), dtype=torch.float32)
    beta = torch.zeros((2, 2), dtype=torch.float32)
    state = torch.ones((1, 2, 4, 4), dtype=torch.bfloat16)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    gdn.gated_delta_kernel(
        q, k, v, g_t, beta, state, cu, 0.5, output_final_state=False
    )
    assert seen_dtypes == [torch.float32]


def test_sm90_pool_delta_rule_avoids_pool_scratch_allocation(monkeypatch):
    import sys

    from quail.backends.quail.executor import gdn

    calls = []

    def fake_flashinfer_chunk(q, k, v, g, beta, **kwargs):
        calls.append(kwargs)
        return torch.zeros_like(v), None

    monkeypatch.setitem(
        sys.modules,
        "flashinfer.gdn_prefill",
        SimpleNamespace(chunk_gated_delta_rule=fake_flashinfer_chunk),
    )
    monkeypatch.setattr(gdn, "_device_capability", lambda _t: (9, 0))
    spec = SimpleNamespace(
        gdn_key_heads=2,
        gdn_value_heads=2,
        gdn_key_dim=4,
        gdn_value_dim=4,
    )
    rows = 4
    q = torch.zeros((rows, 2, 4), dtype=torch.bfloat16)
    k = torch.zeros((rows, 2, 4), dtype=torch.bfloat16)
    v = torch.zeros((rows, 2, 4), dtype=torch.bfloat16)
    g_t = torch.zeros((rows, 2), dtype=torch.float32)
    beta = torch.zeros((rows, 2), dtype=torch.float32)
    arena = SimpleNamespace(
        gdn_state=torch.zeros((8, 1, 2, 4, 4), dtype=torch.bfloat16),
    )
    read_only = GdnPhase(
        rows=torch.arange(rows, dtype=torch.long),
        cu_seqlens=torch.tensor([0, 2, 4], dtype=torch.int32),
        lengths=(2, 2),
        read_slots=torch.tensor([0, 1], dtype=torch.long),
        read_slots_i32=torch.tensor([0, 1], dtype=torch.int32),
        write_slots=None,
        output=True,
        contiguous_from_zero=True,
    )
    gdn._pool_delta_rule(spec, q, k, v, g_t, beta, arena, read_only, 0)
    assert len(calls) == 1
    assert calls[0]["output_final_state"] is True
    assert calls[0]["output_state"] is not None
    assert calls[0]["output_state_indices"].tolist() == [-1, -1]
    assert calls[0]["state_indices"].tolist() == [0, 1]

    calls.clear()
    transient = GdnPhase(
        rows=torch.arange(rows, dtype=torch.long),
        cu_seqlens=torch.tensor([0, 2, 4], dtype=torch.int32),
        lengths=(2, 2),
        read_slots=None,
        write_slots=None,
        output=True,
        contiguous_from_zero=True,
    )
    gdn._pool_delta_rule(spec, q, k, v, g_t, beta, arena, transient, 0)
    assert len(calls) == 1
    assert calls[0]["output_final_state"] is True
    assert calls[0]["output_state"] is not None
    assert calls[0]["state_indices"].tolist() == [-1, -1]
    assert calls[0]["output_state_indices"].tolist() == [-1, -1]


def test_qwen4_arch_invalidation_and_cute_cache_scoping(monkeypatch, tmp_path):
    import os

    from quail.specs.files import scope_cute_dsl_cache

    model = _build_synthetic_model()
    spec = ModelSpec(
        name="synthetic-qwen4",
        params=1_000,
        layers=4,
        hidden=HIDDEN,
        num_q_heads=Q_HEADS,
        num_kv_heads=KV_HEADS,
        d_head=HEAD_DIM,
        ffn_width=HIDDEN,
        w_bytes=2.0,
        arch="qwen4",
        layer_kinds=(
            "gated_delta_net",
            "gated_delta_net",
            "gated_delta_net",
            "full_attention",
        ),
        gdn_key_heads=GDN_KEY_HEADS,
        gdn_value_heads=GDN_VALUE_HEADS,
        gdn_key_dim=GDN_DIM,
        gdn_value_dim=GDN_DIM,
        attn_output_gate=True,
        conv_width=4,
    )
    arena = _FakeArena(4, num_pages=4, page_tokens=PAGE_TOKENS, num_state_slots=4)
    pipe = Qwen4Pipeline(model, arena, spec=spec, engine_class=_FakeEngine)

    class _CudaWeight:
        is_cuda = True
        device = "cuda:0"

    pipe.embed = SimpleNamespace(weight=_CudaWeight())
    for cap, expected in [((9, 0), False), ((10, 0), True), ((12, 0), False)]:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d, c=cap: c)
        pipe._detect_device_arch()
        assert pipe._is_blackwell is expected

    synced = []
    pipe._ple_stream = SimpleNamespace(synchronize=lambda: synced.append("ple"))
    pipe._shared_stream = SimpleNamespace(synchronize=lambda: synced.append("shared"))
    pipe._decode_buffers = {"ids": torch.zeros(1)}
    pipe.qsa_raw_k = [torch.zeros(1)]
    pipe.qsa_compressed_k = [torch.zeros(1)]
    pipe._qsa_pages = 4
    pipe.ple_conv_state = {1: torch.zeros(1)}
    pipe.ple_ngram_context = {1: torch.zeros(1)}
    pipe._ple_state_slots = 4
    pipe._graph_ple_prefetched = {1: (torch.zeros(1), None)}
    pipe._qsa_select_workspace["logits_buf"] = torch.zeros(1)
    pipe._qsa_primts_workspace["buf"] = torch.zeros(1)
    pipe.invalidate_decode_graphs()
    assert synced == ["ple", "shared"]
    assert pipe._decode_buffers is None
    assert pipe.qsa_raw_k == []
    assert pipe.qsa_compressed_k == []
    assert pipe._qsa_pages == -1
    assert pipe.ple_conv_state == {}
    assert pipe.ple_ngram_context == {}
    assert pipe._ple_state_slots == -1
    assert pipe._graph_ple_prefetched == {}
    assert pipe._qsa_select_workspace == {}
    assert pipe._qsa_primts_workspace == {}

    monkeypatch.setenv("FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", str(tmp_path))
    first = scope_cute_dsl_cache("b200")
    second = scope_cute_dsl_cache("b200")
    assert first == second == str(tmp_path / "b200")
    assert os.environ["FLASH_ATTENTION_CUTE_DSL_CACHE_DIR"] == str(tmp_path / "b200")


