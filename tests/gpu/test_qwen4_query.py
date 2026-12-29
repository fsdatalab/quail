"""Qwen4 graph replay after a full chunk of prefill."""

import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")


@pytest.mark.parametrize("model", ["qwen4-35b-a3b-fp8", "qwen4-35b-a3b-nvfp4"])
def test_qwen4_classifies_a_document_across_a_full_chunk_and_a_replay(model):
    import quail

    device = "b200" if torch.cuda.get_device_capability()[0] == 10 else "h100-sxm"
    if model.endswith("-nvfp4") and device != "b200":
        pytest.skip("NVFP4 needs a B200")
    config = quail.EngineConfig(model=model, device=device)
    body = " paper" * 33150 + "\nThe final color is blue."
    table = pa.table({"id": [1], "body": [body]})
    with quail.Session(config) as session:
        session.register("papers", quail.DocumentProvider.from_table(
            table, id_col="id"))
        result = session.sql(
            "SELECT AI.CLASSIFY(PROMPT('What is the final color? {0}', p.body), "
            "ARRAY['red', 'blue']) AS color FROM papers p"
        ).run()
        assert result.collect().to_pylist() == [{"color": "blue"}]


def test_qwen4_decode_graphs_replay_across_multi_round_map_generation():
    import quail

    device = "b200" if torch.cuda.get_device_capability()[0] == 10 else "h100-sxm"
    config = quail.EngineConfig(model="qwen4-35b-a3b-fp8", device=device)
    rows = [f"Product {i}: the catalog SKU is SKU{i}99." for i in range(4)]
    table = pa.table({"id": list(range(len(rows))), "body": rows})
    with quail.Session(config) as session:
        session.register("items", quail.DocumentProvider.from_table(
            table, id_col="id"))
        result = session.sql(
            "SELECT i.id, AI.MAP(i.body, 'Reply with only the catalog SKU.', 16) "
            "AS sku FROM items i ORDER BY i.id"
        ).run()
        out = result.collect().to_pylist()
        assert len(out) == len(rows)
        for index, row in enumerate(out):
            assert f"sku{index}99" in row["sku"].lower()


def _poison_cuda_allocator():
    for num_elems in (256_000, 2_000_000, 16_000_000):
        junk = torch.full(
            (num_elems,), float("nan"), dtype=torch.float32, device="cuda"
        )
        del junk


def test_qwen4_ple_conv_phase_matches_cpu_with_aliased_slots():
    from quail.backends.quail.executor.gdn import GdnPhase
    from quail.backends.quail.executor.models.qwen4 import _ple_conv_phase_cpu
    from quail.backends.quail.executor.models.qwen4_kernels import ple_conv_phase

    torch.manual_seed(11)
    channels, kernel_size, dilation = 512, 4, 2
    state_len = (kernel_size - 1) * dilation
    conv_input = torch.randn(6, channels, dtype=torch.bfloat16)
    gated_cpu = torch.randn(6, channels, dtype=torch.bfloat16)
    outer = torch.randn(6, channels, dtype=torch.bfloat16)
    state_cpu = torch.randn(3, channels, state_len, dtype=torch.bfloat16)
    weight = torch.randn(channels, kernel_size, dtype=torch.bfloat16) * 0.1
    cu_cpu = torch.tensor([0, 3, 6], dtype=torch.int32)
    # Sequence 0 reads slot 0 and writes slot 0 while sequence 1 reads slot 0
    # and writes slot 1, so concurrent in-place writeback would race without snapshot.
    read_cpu = torch.tensor([0, 0], dtype=torch.int64)
    write_cpu = torch.tensor([0, 1], dtype=torch.int64)
    phase_cpu = GdnPhase(
        rows=None,
        cu_seqlens=cu_cpu,
        lengths=(3, 3),
        read_slots=read_cpu,
        write_slots=write_cpu,
        output=True,
        contiguous_from_zero=True,
        same_unique_slots=False,
        moves_in_place=False,
    )
    gated_gpu = gated_cpu.cuda()
    state_gpu = state_cpu.cuda()
    phase_gpu = GdnPhase(
        rows=None,
        cu_seqlens=cu_cpu.cuda(),
        lengths=(3, 3),
        read_slots=read_cpu.cuda(),
        write_slots=write_cpu.cuda(),
        output=True,
        contiguous_from_zero=True,
        same_unique_slots=False,
        moves_in_place=False,
    )
    _ple_conv_phase_cpu(
        conv_input, gated_cpu, outer, state_cpu, weight, phase_cpu, dilation=dilation
    )
    ple_conv_phase(
        conv_input.cuda(),
        gated_gpu,
        outer.cuda(),
        state_gpu,
        weight.cuda(),
        phase_gpu,
        dilation=dilation,
    )
    assert not torch.isnan(gated_gpu).any()
    assert not torch.isnan(state_gpu).any()
    torch.testing.assert_close(gated_gpu.cpu(), gated_cpu, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state_gpu.cpu(), state_cpu, rtol=0, atol=0)


def _reference_qsa_attention(
    q, k_cache, v_cache, block_indices, positions, block_table, token_to_req,
    *, gate, compress_ratio, scale,
):
    rows, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    head_group = num_q_heads // num_kv_heads
    out = torch.zeros_like(q)
    for row in range(rows):
        req = int(token_to_req[row].item())
        if req < 0:
            continue
        seq_end = int(positions[row].item()) + 1
        vis_blocks = seq_end // compress_ratio
        pages = block_table[req].long()
        keys = k_cache[pages].reshape(-1, num_kv_heads, head_dim)
        vals = v_cache[pages].reshape(-1, num_kv_heads, head_dim)
        selected = []
        for blk in block_indices[row].tolist():
            if 0 <= blk < vis_blocks:
                base = blk * compress_ratio
                selected.extend(range(base, base + compress_ratio))
        selected.extend(range(vis_blocks * compress_ratio, seq_end))
        sel_t = torch.tensor(selected, dtype=torch.long, device=q.device)
        k_sel = keys.index_select(0, sel_t).repeat_interleave(head_group, dim=1).float()
        v_sel = vals.index_select(0, sel_t).repeat_interleave(head_group, dim=1).float()
        scores = torch.einsum("hd,khd->hk", q[row].float(), k_sel) * scale
        weights = torch.softmax(scores, dim=-1)
        attn_out = torch.einsum("hk,khd->hd", weights, v_sel).to(q.dtype)
        if gate is not None:
            sig = torch.sigmoid(gate[row].float()).to(q.dtype)
            attn_out = (attn_out.float() * sig.float()).to(q.dtype)
        out[row] = attn_out
    return out


def test_qwen4_qsa_kernels_match_reference_under_nan_poisoned_allocator(monkeypatch):
    from quail.backends.quail.executor.models import qwen4_kernels

    torch.manual_seed(17)
    _poison_cuda_allocator()
    num_pages, page_size, num_kv_heads, num_q_heads, head_dim = 4, 128, 2, 16, 128
    compress_ratio, block_topk = 4, 16
    scale = head_dim**-0.5
    k_cache = torch.randn(
        (num_pages, page_size, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device="cuda",
    ) * 0.25
    v_cache = torch.randn_like(k_cache) * 0.25
    table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device="cuda")

    for active_rows, total_rows in ((5, 8), (269, 272)):
        _poison_cuda_allocator()
        q = torch.randn(
            (total_rows, num_q_heads, head_dim), dtype=torch.bfloat16, device="cuda"
        ) * 0.25
        gate = torch.randn_like(q) * 0.25
        positions = torch.zeros(total_rows, dtype=torch.int64, device="cuda")
        positions[:active_rows] = torch.arange(
            200, 200 + active_rows, dtype=torch.int64, device="cuda"
        )
        token_to_req = torch.full((total_rows,), -1, dtype=torch.int32, device="cuda")
        token_to_req[:active_rows] = 0
        block_indices = torch.full(
            (total_rows, block_topk), -1, dtype=torch.int32, device="cuda"
        )
        for row in range(active_rows):
            vis = int((positions[row].item() + 1) // compress_ratio)
            block_indices[row] = torch.arange(
                vis - block_topk, vis, dtype=torch.int32, device="cuda"
            )
        ws = {}
        actual = qwen4_kernels.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            block_indices,
            positions,
            table,
            token_to_req,
            gate=gate,
            compress_ratio=compress_ratio,
            softmax_scale=scale,
            workspace_cache=ws,
        )
        expected = _reference_qsa_attention(
            q,
            k_cache,
            v_cache,
            block_indices,
            positions,
            table,
            token_to_req,
            gate=gate,
            compress_ratio=compress_ratio,
            scale=scale,
        )
        assert not torch.isnan(actual[:active_rows]).any()
        torch.testing.assert_close(
            actual[:active_rows], expected[:active_rows], rtol=2e-2, atol=2e-2
        )

    # Exercise both group_size=8 and group_size=16 (TAIL_W=32) with forced chunking.
    monkeypatch.setattr(qwen4_kernels, "_MAX_GROUPED_BITMAP_BYTES", 4096)
    for group_size in (8, 16):
        _poison_cuda_allocator()
        rows = group_size * 2 + 3
        q = torch.randn(
            (rows, num_q_heads, head_dim), dtype=torch.bfloat16, device="cuda"
        ) * 0.25
        gate = torch.randn_like(q) * 0.25
        positions = torch.arange(201, 201 + rows, dtype=torch.int64, device="cuda")
        token_to_req = torch.zeros(rows, dtype=torch.int32, device="cuda")
        block_indices = torch.empty(
            (rows, block_topk), dtype=torch.int32, device="cuda"
        )
        for row in range(rows):
            vis = int((positions[row].item() + 1) // compress_ratio)
            block_indices[row] = torch.arange(
                vis - block_topk, vis, dtype=torch.int32, device="cuda"
            )
        cu_cpu = torch.tensor([0, rows], dtype=torch.int32)
        ws = {}
        actual = qwen4_kernels.qsa_grouped_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            block_indices,
            positions,
            table,
            cu_cpu,
            gate=gate,
            compress_ratio=compress_ratio,
            max_seq_len=int(positions[-1].item()) + 1,
            softmax_scale=scale,
            workspace_cache=ws,
            group_size=group_size,
        )
        expected = _reference_qsa_attention(
            q,
            k_cache,
            v_cache,
            block_indices,
            positions,
            table,
            token_to_req,
            gate=gate,
            compress_ratio=compress_ratio,
            scale=scale,
        )
        assert not torch.isnan(actual).any()
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def test_qwen4_gdn_decode_bf16_state_nan_poisoned_and_slot_zero_untouched():
    from quail.backends.quail.executor.gdn import GdnPhase, gdn_decode_step
    from quail.backends.quail.executor.models.qwen4_kernels import gdn_decode_fused

    torch.manual_seed(23)
    _poison_cuda_allocator()
    num_k_heads, num_v_heads, head_k, head_v = 4, 8, 64, 64
    conv_dim = 2 * num_k_heads * head_k + num_v_heads * head_v
    active, padded = 3, 7
    scale = head_k**-0.5

    # 1. gdn_decode_step with bfloat16 state pool and slot-0 sentinel for padded rows.
    state_rows_pool = torch.zeros(
        (active + 1, num_v_heads, head_v, head_k), dtype=torch.bfloat16, device="cuda"
    )
    state_rows_pool[1:] = torch.randn_like(state_rows_pool[1:]) * 0.1
    conv_out = (
        torch.randn((padded, conv_dim), dtype=torch.bfloat16, device="cuda") * 0.2
    )
    a = torch.randn((padded, num_v_heads), dtype=torch.bfloat16, device="cuda") * 0.1
    b = torch.randn((padded, num_v_heads), dtype=torch.bfloat16, device="cuda") * 0.1
    a_log = torch.randn(num_v_heads, dtype=torch.float32, device="cuda") * 0.1
    dt_bias = torch.randn(num_v_heads, dtype=torch.float32, device="cuda") * 0.1
    state_rows = torch.tensor([1, 2, 3, 0, 0, 0, 0], dtype=torch.int64, device="cuda")
    out = torch.full(
        (padded, num_v_heads, head_v), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    gdn_decode_step(
        conv_out,
        a,
        b,
        a_log,
        dt_bias,
        state_rows_pool,
        state_rows,
        out,
        num_key_heads=num_k_heads,
        scale=scale,
    )
    assert not torch.isnan(out).any()
    assert not torch.isnan(state_rows_pool).any()
    assert torch.count_nonzero(state_rows_pool[0]).item() == 0
    assert torch.count_nonzero(out[active:]).item() == 0

    # 2. gdn_decode_fused with bfloat16 state pool and -1 write_slots for padded rows.
    _poison_cuda_allocator()
    conv_w = torch.randn((conv_dim, 4), dtype=torch.bfloat16, device="cuda") * 0.1
    conv_pool = (
        torch.randn((active, 3, conv_dim), dtype=torch.bfloat16, device="cuda") * 0.1
    )
    gdn_pool = torch.randn(
        (active, num_v_heads, head_v, head_k), dtype=torch.bfloat16, device="cuda"
    ) * 0.1
    z = (
        torch.randn(
            (padded, num_v_heads * head_v), dtype=torch.bfloat16, device="cuda"
        )
        * 0.2
    )
    norm_w = torch.ones(head_v, dtype=torch.bfloat16, device="cuda")
    fused_out = torch.full(
        (padded, num_v_heads * head_v),
        float("nan"),
        dtype=torch.bfloat16,
        device="cuda",
    )
    write_slots = torch.tensor(
        [0, 1, 2, -1, -1, -1, -1], dtype=torch.int64, device="cuda"
    )
    phase = GdnPhase(
        rows=None,
        cu_seqlens=torch.arange(padded + 1, dtype=torch.int32, device="cuda"),
        lengths=(1,) * padded,
        read_slots=write_slots,
        write_slots=write_slots,
        output=True,
        contiguous_from_zero=True,
        state_rows=state_rows,
        write_slots_i32=write_slots.to(torch.int32),
        same_unique_slots=True,
    )
    gdn_decode_fused(
        conv_out,
        a,
        b,
        phase,
        conv_w,
        conv_pool,
        a_log,
        dt_bias,
        gdn_pool,
        z,
        norm_w,
        fused_out,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k,
        head_v_dim=head_v,
        eps=1e-6,
    )
    assert not torch.isnan(fused_out[:active]).any()
    assert not torch.isnan(gdn_pool).any()
    assert not torch.isnan(conv_pool).any()


def test_qwen4_decode_graph_nan_poisoned_unaligned_and_ascending_bucket_replay():
    from types import SimpleNamespace

    from quail.api.execute import _BACKEND_STATE
    from quail.backends.quail.executor.arena import KVArena
    from quail.backends.quail.executor.cuda_graphs import PiecewiseGraphs
    from quail.backends.quail.executor.gdn import GdnPhase
    from quail.backends.quail.executor.model_loading import load_model
    from quail.backends.quail.executor.models import build_pipeline
    from quail.backends.quail.worker import _close_workers
    from quail.common import budgets
    from quail.specs import B200, H100_SXM, MODELS

    _BACKEND_STATE.close()
    _close_workers()
    torch.cuda.empty_cache()

    spec = MODELS["qwen4-35b-a3b-fp8"]
    device = B200 if torch.cuda.get_device_capability()[0] == 10 else H100_SXM
    budget = budgets.chunk_budget(spec, device)
    num_seqs = 65
    state_layers = len(spec.state_layers)
    model = None
    arena = None
    pipeline = None
    graphs = None
    try:
        model = load_model(
            spec.hf_name,
            revision=spec.revision,
            answer_token_ids=[0],
            max_batched_tokens=budget,
            moe_backend=spec.moe_backend,
            text_only=spec.vision_tower,
            images=False,
        )
        arena = KVArena(
            num_layers=spec.layers,
            num_pages=256,
            page_tokens=device.page_tokens,
            num_kv_heads=spec.num_kv_heads,
            d_head=spec.d_head,
            dtype=torch.bfloat16,
            layer_kv=spec.kv_shapes,
            gdn_state_dtype=torch.bfloat16,
            num_state_slots=128,
            gdn_state_shape=(
                state_layers,
                spec.gdn_value_heads,
                spec.gdn_value_dim,
                spec.gdn_key_dim,
            ),
            conv_state_shape=(
                state_layers,
                spec.conv_width - 1,
                spec.conv_state_channels,
            ),
        )
        for tensor in arena.k:
            tensor.zero_()
        for tensor in arena.v:
            tensor.zero_()
        pipeline = build_pipeline(spec, model, arena)
        graphs = PiecewiseGraphs.for_specs(pipeline, spec, device)
        assert graphs is not None
        pipeline.piecewise_graphs = graphs
        graphs.prepare()

        def make_decode_chunk(count):
            slots = torch.arange(count, dtype=torch.int64, device="cuda")
            pages = slots + 1
            phase = GdnPhase(
                rows=slots,
                cu_seqlens=torch.arange(
                    count + 1, dtype=torch.int32, device="cuda"
                ),
                lengths=(1,) * count,
                read_slots=slots,
                write_slots=slots,
                output=True,
                contiguous_from_zero=True,
                contiguous_span=(0, count),
                state_rows=slots + 1,
                write_slots_i32=slots.to(torch.int32),
                same_unique_slots=True,
            )
            dst = pages * device.page_tokens + 1
            table = pages.to(torch.int32).unsqueeze(1)
            return SimpleNamespace(
                input_ids=torch.arange(
                    100, 100 + count, dtype=torch.int64, device="cuda"
                ),
                positions=torch.ones(count, dtype=torch.int64, device="cuda"),
                tokens=count,
                final_indices=slots,
                attention_mode="unified",
                meta={
                    "layer": 0,
                    "gdn": [phase],
                    "unified": {
                        "src": slots,
                        "dst": dst,
                        "tail_src": None,
                        "tail_dst": None,
                        "cu_q": torch.arange(
                            count + 1, dtype=torch.int32, device="cuda"
                        ),
                        "max_q": 1,
                        "table": table,
                        "used": torch.full(
                            (count,), 2, dtype=torch.int32, device="cuda"
                        ),
                        "max_used": 2,
                        "causal": True,
                    },
                },
            )

        pipeline._ensure_ple_state("cuda")
        pipeline._ensure_qsa_cache("cuda")
        snapshot_gdn = arena.gdn_state.clone()
        snapshot_conv = arena.conv_state.clone()
        snapshot_ple_conv = {
            k: v.clone() for k, v in pipeline.ple_conv_state.items()
        }
        snapshot_ple_ctx = {
            k: v.clone() for k, v in pipeline.ple_ngram_context.items()
        }

        def restore_state():
            for tensor in arena.k:
                tensor.zero_()
            for tensor in arena.v:
                tensor.zero_()
            arena.gdn_state.copy_(snapshot_gdn)
            arena.conv_state.copy_(snapshot_conv)
            for k, v in snapshot_ple_conv.items():
                pipeline.ple_conv_state[k].copy_(v)
            for k, v in snapshot_ple_ctx.items():
                pipeline.ple_ngram_context[k].copy_(v)

        restore_state()
        eager_by_bucket = {
            64: pipeline.forward_chunk(make_decode_chunk(64)),
        }
        restore_state()
        eager_by_bucket[128] = pipeline.forward_chunk(make_decode_chunk(128))

        pre_ascend_five = None
        for count in (1, 3, 5, 7, 64, num_seqs, 128, 5):
            bucket = 64 if count <= 64 else 128
            _poison_cuda_allocator()
            restore_state()
            graph_out = pipeline.forward_decode_graph(
                make_decode_chunk(count), graphs
            )
            assert graph_out is not None
            assert not torch.isnan(graph_out).any()
            assert torch.count_nonzero(arena.gdn_state_rows[0]).item() == 0
            ref_out = eager_by_bucket[bucket][:count]
            cos = torch.nn.functional.cosine_similarity(
                graph_out.float(), ref_out.float(), dim=-1
            ).min().item()
            if count == bucket:
                torch.testing.assert_close(
                    graph_out, ref_out, rtol=1e-2, atol=1e-2
                )
            else:
                assert cos > 0.999, f"count={count} min_cos={cos:.6f}"
            if count == 5:
                if pre_ascend_five is None:
                    pre_ascend_five = graph_out.clone()
                else:
                    torch.testing.assert_close(
                        graph_out, pre_ascend_five, rtol=0.0, atol=0.0
                    )
    finally:
        import gc

        from vllm.config import get_current_vllm_config

        if graphs is not None:
            graphs.invalidate()
        try:
            get_current_vllm_config().compilation_config.static_forward_context.clear()
        except Exception:
            pass
        graphs = None
        pipeline = None
        arena = None
        model = None
        gc.collect()
        torch.cuda.empty_cache()


