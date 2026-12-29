"""Piecewise padding never reaches a token mixer or KV."""

from types import SimpleNamespace

import pytest
from helpers.fakes import named

from quail.backends.quail.executor.cuda_graphs import (
    CapturedPieces,
    KVWriteBuffers,
    PiecewiseBuffers,
    PiecewiseGraphs,
)
from quail.backends.quail.executor.models.qwen3 import Qwen3Pipeline
from quail.common.budgets import graph_memory_bytes, graph_token_buckets
from quail.specs import (
    H100_SXM,
    LFM2_2_6B_BF16,
    QWEN3_4B_FP8,
    QWEN3_5_2B_SAE_BF16,
    QWEN3_5_4B_BF16,
    QWEN3_6_35B_A3B_FP8,
)

torch = pytest.importorskip("torch")


def chunk(num_tokens=5):
    return SimpleNamespace(
        input_ids=torch.arange(12, 12 + num_tokens),
        positions=torch.arange(num_tokens), tokens=num_tokens,
        final_indices=torch.tensor([num_tokens - 1]), attention_mode="tree",
        meta={"layer": 0, "kv_src": torch.arange(num_tokens),
              "kv_dst": torch.arange(num_tokens), "unified": None})


def pipeline():
    model = Qwen3Pipeline.__new__(Qwen3Pipeline)
    model.engine = SimpleNamespace(
        torch=torch, num_q_heads=2, num_kv_heads=1, head_dim=2,
        arena=SimpleNamespace(k=[], page_tokens=16, has_sliding=False),
        quant=lambda q: (q.clone(), torch.ones(q.shape[0], 1)))
    model.final_norm = SimpleNamespace(weight=torch.zeros(4))
    model.forward_chunk = lambda chunk: "eager"
    return model


def test_dense_models_capture_the_stock_vllm_sizes_and_other_models_stay_eager():
    for model in [QWEN3_4B_FP8, QWEN3_5_4B_BF16]:
        buckets = graph_token_buckets(model, H100_SXM)
        assert len(buckets) == 81, model.name
        assert buckets[0] == 1, model.name
        assert buckets[-1] == 8_192, model.name
        # padding stays under 256 tokens
        for n in range(1, buckets[-1] + 1):
            assert next(b for b in buckets if b >= n) - n < 256, model.name
        assert graph_memory_bytes(model, H100_SXM) == (
            2 * buckets[-1] * model.act_per_token), model.name

    # experts, SAE readouts, and LFM2 keep the eager path
    for model in [QWEN3_6_35B_A3B_FP8, QWEN3_5_2B_SAE_BF16, LFM2_2_6B_BF16]:
        assert PiecewiseGraphs.for_specs(None, model, H100_SXM) is None, model.name
        assert graph_memory_bytes(model, H100_SXM) == 0, model.name


def check_padding_never_reaches_attention(mode):
    model = pipeline()
    buffers = PiecewiseBuffers(model, 8, device="cpu")
    source = chunk()
    source.attention_mode = mode
    buffers.copy(source)
    assert buffers.ids.tolist() == [12, 13, 14, 15, 16, 0, 0, 0]
    def attention(q, k, v, received, *, output):
        assert received is source
        assert q.shape[0] == k.shape[0] == v.shape[0] == source.tokens
        assert output[0].data_ptr() == buffers.o_in.data_ptr()
        assert output[1].data_ptr() == buffers.o_scale.data_ptr()
        output[0].fill_(7)
        output[1].fill_(2)

    model.engine.attention = attention
    buffers.mixer(model, 0, source)
    assert (buffers.o_in[:5] == 7).all()
    assert (buffers.o_in[5:] == 0).all()
    assert buffers.q.data_ptr() != buffers.o_in.data_ptr()
    source = chunk(2)
    buffers.copy(source)
    assert buffers.ids.tolist() == [12, 13, 0, 0, 0, 0, 0, 0]
    assert buffers.positions.tolist() == [0, 1, 0, 0, 0, 0, 0, 0]
    buffers.mixer(model, 0, source)


def test_padding_never_reaches_attention_and_buckets_share_the_largest_buckets_rows():
    for mode in ["tree", "unified"]:
        named(f"mode={mode}", check_padding_never_reaches_attention, mode=mode)

    # smaller buckets share the largest bucket's rows but not its scales
    model = pipeline()
    largest = PiecewiseBuffers(model, 8, device="cpu")
    small = PiecewiseBuffers(model, 3, device="cpu", storage=largest)
    for name in ("ids", "positions", "residual", "output", "q", "k", "v", "o_in"):
        assert getattr(small, name).data_ptr() == getattr(largest, name).data_ptr()
        assert getattr(small, name).shape[0] == 3
    for name, mapping in small.writes.meta.items():
        assert mapping.data_ptr() == largest.writes.meta[name].data_ptr()
    assert small.o_scale.data_ptr() != largest.o_scale.data_ptr()
    small.copy(chunk(2))
    assert largest.ids[:3].tolist() == [12, 13, 0]
    with pytest.raises(ValueError, match="at least num_tokens"):
        PiecewiseBuffers(model, 9, device="cpu", storage=largest)


def test_a_smaller_replay_clears_writes_beyond_its_bucket():
    model = pipeline()
    large = PiecewiseBuffers(model, 8, device="cpu")
    small = PiecewiseBuffers(model, 2, device="cpu", storage=large)
    large.copy(chunk(8))
    small.copy(chunk(2))
    large.copy(chunk(5))
    assert large.writes.meta["dst"].tolist() == [0, 1, 2, 3, 4, -1, -1, -1]


def test_captured_kv_mappings_mask_padding_and_keep_partial_page_order():
    from quail.backends.quail.executor.attention import Engine

    engine = Engine.__new__(Engine)
    keys = [torch.zeros(16, 1, 2), torch.zeros(16, 1, 2)]
    values = [torch.zeros_like(k) for k in keys]
    engine.arena = SimpleNamespace(
        sliding_layers={1}, layer_kv=lambda layer: (keys[layer], values[layer]))

    def scatter(k, v, src, dst, layer):
        live = dst >= 0
        keys[layer][dst[live]] = k[src[live]]
        values[layer][dst[live]] = v[src[live]]

    engine.kv_row_scatter = scatter
    full = KVWriteBuffers(torch, 3, 16, device="cpu")
    sliding = KVWriteBuffers(torch, 3, 16, device="cpu")
    mapping = dict(src=torch.tensor([0]), dst=torch.tensor([2]),
                   tail_src=torch.tensor([2]), tail_dst=torch.tensor([7]))
    full.copy(mapping)
    sliding.copy(dict(mapping, dst=torch.tensor([4]), tail_src=torch.tensor([4])))
    meta = dict(layer=0, unified=dict(full.meta, sliding=sliding.meta))
    k, v = torch.full((3, 1, 2), 5.0), torch.full((3, 1, 2), 9.0)
    for layer, row in ((0, 2), (1, 4)):
        meta["layer"] = layer
        engine.write_kv(k, v, meta)
        assert (keys[layer][[row, 7]] == 5).all()
        assert (values[layer][[row, 7]] == 9).all()
        assert keys[layer].count_nonzero() == 4
    meta["layer"] = 0
    keys[0].zero_()
    engine.write_kv(k, v, meta, copy_tail=False)
    assert (keys[0][2] == 5).all()
    assert not keys[0][7].count_nonzero()
    full.copy(None)
    assert not full.has_tails
    assert (full.meta["dst"] == -1).all()
    assert (full.meta["tail_dst"] == -1).all()
    assert not full.supports(dict(mapping, tail_dst=torch.arange(49)))
    meta.update(layer=1, kv_written=True)
    keys[1].zero_()
    engine.write_kv(k, v, meta)
    assert not keys[1].count_nonzero()


def check_unsupported_batches_fall_back(unsupported):
    model = pipeline()
    graphs = PiecewiseGraphs(model, token_buckets=(8,), memory_bytes=1024)
    graphs.storage = model.engine.arena.k
    graphs.graphs = [CapturedPieces(PiecewiseBuffers(model, 8, device="cpu"), [])]
    source = chunk()
    assert graphs.supports(source)
    match unsupported:
        case "large":
            source.tokens = 9
        case "empty":
            source.tokens = 0
        case "disabled":
            graphs.enabled = False
        case "hook":
            model.forward_hook = lambda: None
        case "canvas":
            source.meta["canvas"] = object()
        case "uncaptured":
            graphs.graphs.clear()
        case "arena":
            model.engine.arena.k = []
        case "writes":
            source.meta["kv_dst"] = torch.arange(9)
    assert graphs.forward(source) == "eager"
    assert graphs.replays == 0


def test_graphs_replay_supported_batches_and_fall_back_on_the_rest():
    for unsupported in ["large", "disabled", "canvas", "writes"]:
        named(f"unsupported={unsupported}", check_unsupported_batches_fall_back,
              unsupported=unsupported)

    # shared reads and prefill chunks are supported
    model = pipeline()
    graphs = PiecewiseGraphs(model, token_buckets=(8,), memory_bytes=1024)
    graphs.storage = model.engine.arena.k
    graphs.graphs = [CapturedPieces(PiecewiseBuffers(model, 8, device="cpu"), [])]
    source = chunk()
    source.meta.update(max_a=1000, reads={"nodes": object(), "max_used": 100000})
    assert graphs.supports(source)
    source.attention_mode = "unified"
    assert graphs.supports(source)

    # a replay returns output storage of its own
    model = pipeline()
    buffers = PiecewiseBuffers(model, 8, device="cpu")
    buffers.output.copy_(torch.arange(32).reshape(8, 4))
    model.engine.attention = lambda q, k, v, chunk, **kw: None
    graphs = PiecewiseGraphs(model, token_buckets=(8,), memory_bytes=1024)
    graphs.storage = model.engine.arena.k
    graphs.graphs = [CapturedPieces(buffers, [
        SimpleNamespace(replay=lambda: None), SimpleNamespace(replay=lambda: None)])]
    actual = graphs.forward(chunk())
    expected = buffers.output[[4]].clone()
    buffers.output.zero_()
    assert actual.equal(expected)
    assert graphs.replays == graphs.passes == 1


def test_a_pass_captures_within_reserve_and_reuses_captured_bucket_past_it():
    model = pipeline()
    model.engine.attention = lambda q, k, v, chunk, **kw: None
    graphs = PiecewiseGraphs(model, token_buckets=(1, 2, 4, 8), memory_bytes=1000)
    graphs.storage = model.engine.arena.k
    large = PiecewiseBuffers(model, 8, device="cpu")
    graphs.graphs = [CapturedPieces(PiecewiseBuffers(
        model, n, device="cpu", storage=large), None) for n in (1, 2, 4)]
    graphs.graphs.append(CapturedPieces(large, [SimpleNamespace(replay=lambda: None)]))
    graphs.captured_bytes, graphs.growth_bytes, graphs.token_bytes = 600, 200, 10.0
    captured = []
    replayed = []

    def capture(pieces):
        captured.append(pieces.buffers.num_tokens)
        size = pieces.buffers.num_tokens
        pieces.graphs = [SimpleNamespace(
            replay=lambda size=size: replayed.append(size))]
        graphs.captured_bytes += 300

    graphs.capture = capture
    for num_tokens in (3, 3, 2, 1):
        graphs.forward(chunk(num_tokens))
    # 600 + 300 leaves no room for another capture, so smaller chunks reuse bucket 4
    assert captured == [4]
    assert replayed == [4, 4, 4, 4]
    assert graphs.replays == 4
    assert graphs.passes == 4

    # when tails are required and no captured bucket has tail_graphs, fall back eagerly
    tail_chunk = chunk(2)
    tail_chunk.attention_mode = "unified"
    tail_chunk.meta["unified"] = dict(
        src=torch.arange(2), dst=torch.arange(2),
        tail_src=torch.tensor([0]), tail_dst=torch.tensor([1]))
    assert graphs.forward(tail_chunk) == "eager"
    assert graphs.replays == 4
    assert graphs.passes == 5


def test_decode_graph_dispatch_shares_supports_gate_reserve_and_invalidation():
    model = pipeline()
    decode_calls = []
    invalidated = []
    model.invalidate_decode_graphs = lambda: invalidated.append(True)

    def forward_decode_graph(source, graphs):
        decode_calls.append(source.tokens)
        return "decode-graph"

    model.forward_decode_graph = forward_decode_graph
    graphs = PiecewiseGraphs(model, token_buckets=(8,), memory_bytes=1000)
    graphs.storage = model.engine.arena.k
    graphs.graphs = [CapturedPieces(PiecewiseBuffers(model, 8, device="cpu"), [
        SimpleNamespace(replay=lambda: None)])]

    assert graphs.forward(chunk(4)) == "decode-graph"
    assert decode_calls == [4]
    assert graphs.replays == 1

    # storage mismatch, disabled flag, and forward hook all block decode graphs
    graphs.storage = []
    assert graphs.forward(chunk(4)) == "eager"
    graphs.storage = model.engine.arena.k
    graphs.enabled = False
    assert graphs.forward(chunk(4)) == "eager"
    graphs.enabled = True
    model.forward_hook = lambda: None
    assert graphs.forward(chunk(4)) == "eager"
    model.forward_hook = None
    assert decode_calls == [4]

    # capture_full_graph enforces reserve before allocating buffers
    graphs.captured_bytes, graphs.growth_bytes, graphs.token_bytes = 900, 50, 1.0
    prepared = []
    assert graphs.capture_full_graph(
        (8, False, 64), 8, lambda: prepared.append(True), extra_bytes=200) is None
    assert prepared == []

    # invalidation clears full graphs, reserve counters, and pipeline decode buffers
    graphs._full_graphs[(8, False, 64)] = SimpleNamespace(replay=lambda: None)
    graphs.invalidate()
    assert graphs._full_graphs == {}
    assert graphs.captured_bytes == 0
    assert graphs.buffer_bytes == 0
    assert invalidated == [True]

    # capture_full_graph returns None when pool or stream is uninitialized
    assert graphs.pool is None and graphs.stream is None
    assert (
        graphs.capture_full_graph((8, False, 64), 8, lambda: prepared.append(1))
        is None
    )
    assert prepared == []


def test_piecewise_capture_masks_writes_before_capture_stream_waits_on_current():
    from contextlib import nullcontext

    events = []
    model = pipeline()
    model.layers = [object()]
    model.forward_context = lambda _n: nullcontext()
    current_stream = SimpleNamespace(
        wait_stream=lambda _s: events.append("current_wait")
    )
    capture_stream = SimpleNamespace(
        wait_stream=lambda _s: events.append("capture_wait"),
        synchronize=lambda: events.append("sync"),
    )
    fake_cuda = SimpleNamespace(
        current_stream=lambda: current_stream,
        stream=lambda _s: nullcontext(),
        CUDAGraph=lambda: SimpleNamespace(replay=lambda: None),
        graph=lambda _g, pool, stream: nullcontext(),
        memory_allocated=lambda: 0,
        memory_snapshot=lambda: [],
    )
    model.engine.torch = SimpleNamespace(
        cuda=fake_cuda,
        inference_mode=lambda: nullcontext(),
    )
    buffers = SimpleNamespace(
        num_tokens=4,
        writes=SimpleNamespace(copy=lambda _m: events.append("mask_writes")),
        sliding_writes=SimpleNamespace(copy=lambda _m: events.append("mask_sliding")),
        piece=lambda _p, index, copy_tail=False: events.append(f"piece_{index}"),
    )
    graphs = PiecewiseGraphs(model, token_buckets=(4,), memory_bytes=1024)
    graphs.pool = object()
    graphs.stream = capture_stream
    captured = CapturedPieces(buffers, None)
    graphs.capture(captured)
    assert events[:4] == [
        "mask_writes",
        "mask_sliding",
        "capture_wait",
        "piece_0",
    ]


