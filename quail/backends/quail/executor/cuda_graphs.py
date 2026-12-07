import time
from dataclasses import dataclass

from quail.common.budgets import graph_memory_bytes, graph_token_buckets
from quail.progress import logger


def chunk_writes(chunk):
    if chunk.attention_mode == "tree":
        return dict(src=chunk.meta["kv_src"], dst=chunk.meta["kv_dst"],
                    tail_src=None, tail_dst=None)
    return chunk.meta["unified"]


class KVWriteBuffers:
    def __init__(self, torch, num_tokens, page_tokens, *, device, storage=None):
        self.meta = {}
        self.has_tails = False
        self._state = (storage._state if storage is not None
                       else {"src": 0, "dst": 0, "tail_src": 0, "tail_dst": 0})
        for name in ("src", "dst", "tail_src", "tail_dst"):
            count = num_tokens * (page_tokens if name.startswith("tail_") else 1)
            if storage is not None:
                self.meta[name] = storage.meta[name][:count]
                continue
            self.meta[name] = torch.full(
                (count,), -1 if name.endswith("dst") else 0,
                dtype=torch.int64, device=device)

    def supports(self, writes):
        return writes is None or all(
            writes[name] is None or writes[name].numel() <= target.numel()
            for name, target in self.meta.items())

    def copy(self, writes):
        self.has_tails = (writes is not None and writes["tail_src"] is not None
                          and writes["tail_src"].numel() > 0)
        for name, target in self.meta.items():
            if (name.startswith("tail_") and not self.has_tails
                    and not self._state[name]):
                continue
            source = writes[name] if writes is not None else None
            count = 0 if source is None else source.numel()
            previous = min(self._state[name], target.numel())
            if count:
                target[:count].copy_(source)
            if previous > count:
                target[count:previous].fill_(-1 if name.endswith("dst") else 0)
            self._state[name] = count


class PiecewiseBuffers:
    def __init__(self, pipeline, num_tokens, *, device="cuda", storage=None):
        engine = pipeline.engine
        torch = engine.torch
        self.num_tokens = num_tokens
        self.copy_tail = False
        if storage is not None and storage.num_tokens < num_tokens:
            raise ValueError("storage must hold at least num_tokens rows")
        if storage is None:
            final_norm = getattr(pipeline, "final_norm", None)
            width = (final_norm.weight.numel() if final_norm is not None
                     else pipeline.spec.hidden)
            ids = torch.zeros(num_tokens, dtype=torch.int64, device=device)
            residual = torch.zeros((num_tokens, width), dtype=torch.bfloat16,
                                   device=device)
            rows = dict(ids=ids, positions=torch.zeros_like(ids),
                        residual=residual, output=torch.empty_like(residual),
                        **pipeline.boundary(num_tokens, device))
        else:
            rows = {name: tensor[:num_tokens]
                    for name, tensor in storage.rows.items()}
        self.rows = rows
        for name, tensor in (rows | pipeline.bucket_boundary(
                num_tokens, device)).items():
            setattr(self, name, tensor)
        page_tokens = engine.arena.page_tokens
        self.writes = KVWriteBuffers(
            torch, num_tokens, page_tokens, device=device,
            storage=None if storage is None else storage.writes)
        self.sliding_writes = (KVWriteBuffers(
            torch, num_tokens, page_tokens, device=device,
            storage=None if storage is None else storage.sliding_writes)
            if engine.arena.has_sliding else None)
        self.kv_meta = dict(layer=0, unified=dict(self.writes.meta))
        if self.sliding_writes is not None:
            self.kv_meta["unified"]["sliding"] = self.sliding_writes.meta

    @property
    def has_tails(self):
        return (self.writes.has_tails
                or (self.sliding_writes is not None and self.sliding_writes.has_tails))

    def supports(self, chunk):
        writes = chunk_writes(chunk)
        return (self.writes.supports(writes)
                and (self.sliding_writes is None or self.sliding_writes.supports(
                    writes.get("sliding") or writes if writes is not None else None)))

    def copy(self, chunk):
        self.ids.zero_()
        self.positions.zero_()
        self.ids[:chunk.tokens].copy_(chunk.input_ids)
        rotary = getattr(chunk, "rotary", None)
        self.positions[:chunk.tokens].copy_(
            chunk.positions if rotary is None else rotary)
        writes = chunk_writes(chunk)
        self.writes.copy(writes)
        if self.sliding_writes is not None:
            self.sliding_writes.copy(
                writes.get("sliding") or writes if writes is not None else None)

    def write_kv(self, engine, k, v, layer):
        self.kv_meta["layer"] = layer
        engine.write_kv(
            k.view(self.num_tokens, engine.num_kv_heads, engine.head_dim),
            v.view(self.num_tokens, engine.num_kv_heads, engine.head_dim),
            self.kv_meta, copy_tail=self.copy_tail)

    def piece(self, pipeline, index, *, copy_tail=None):
        self.copy_tail = self.has_tails if copy_tail is None else copy_tail
        pipeline.piece(index, self)

    def mixer(self, pipeline, index, chunk):
        chunk.meta["layer"] = index
        pipeline.mixer(index, self, chunk)


@dataclass
class CapturedPieces:
    buffers: PiecewiseBuffers
    graphs: list | None
    tail_graphs: list | None = None

    def forward(self, pipeline, chunk):
        self.buffers.copy(chunk)
        graphs = (self.tail_graphs if self.buffers.has_tails
                  and self.tail_graphs is not None else self.graphs)
        chunk.meta["layer"] = 0
        previous = chunk.meta.get("kv_written")
        chunk.meta["kv_written"] = True
        try:
            prepare = getattr(pipeline, "prepare_graph_chunk", None)
            if prepare is not None:
                prepare(chunk)
            with pipeline.forward_context(self.buffers.num_tokens):
                graphs[0].replay()
                for index, graph in enumerate(graphs[1:]):
                    self.buffers.mixer(pipeline, index, chunk)
                    graph.replay()
            return self.buffers.output.index_select(0, chunk.final_indices)
        finally:
            if previous is None:
                chunk.meta.pop("kv_written")
            else:
                chunk.meta["kv_written"] = previous


_PRECAPTURE_BUCKETS = (4096, 2048, 1024, 512, 256, 192, 128, 64, 16)
_TILE_ROUND_MAX_TOKENS = 256
_TILE_ROUND_STEP = 64


class PiecewiseGraphs:
    def __init__(self, pipeline, *, token_buckets, memory_bytes):
        if (not isinstance(token_buckets, tuple) or not token_buckets
                or any(type(n) is not int or n < 1 for n in token_buckets)
                or any(a >= b for a, b in zip(token_buckets, token_buckets[1:]))):
            raise ValueError("token_buckets must be increasing positive integers")
        self.pipeline = pipeline
        self.token_buckets = token_buckets
        self.memory_bytes = memory_bytes
        self.enabled = True
        self.graphs = []
        self.storage = None
        self.replays = 0
        self.passes = 0
        self.capture_s = 0.0
        self.captured_bytes = 0
        self.buffer_bytes = 0
        self.growth_bytes = 0
        self.token_bytes = 0.0
        self.pool = None
        self.stream = None

    @classmethod
    def for_specs(cls, pipeline, model, device):
        buckets = graph_token_buckets(model, device)
        if not buckets:
            return None
        return cls(pipeline, token_buckets=buckets,
                   memory_bytes=graph_memory_bytes(model, device))

    def invalidate(self):
        self.graphs.clear()
        self.storage = None
        self.pool = None
        self.stream = None

    def prepare(self):
        engine = self.pipeline.engine
        if not self.enabled or (self.graphs and self.storage is engine.arena.k):
            return False
        self.invalidate()
        torch = engine.torch
        self.capture_s = 0.0
        before = torch.cuda.memory_allocated()
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        storage = None
        for num_tokens in reversed(self.token_buckets):
            buffers = PiecewiseBuffers(self.pipeline, num_tokens, storage=storage)
            storage = storage or buffers
            self.graphs.append(CapturedPieces(buffers, None))
        self.graphs.reverse()
        self.buffer_bytes = torch.cuda.memory_allocated() - before
        self.storage = engine.arena.k
        self.capture(self.graphs[-1])
        if self.captured_bytes > self.memory_bytes:
            self.invalidate()
            raise RuntimeError(
                f"graphs allocated {self.captured_bytes} bytes, "
                f"exceeding their {self.memory_bytes}-byte reserve")
        self.token_bytes = ((self.captured_bytes - self.buffer_bytes)
                            / self.token_buckets[-1])
        self.growth_bytes = (self.memory_bytes - self.captured_bytes) // 8
        by_tokens = {item.buffers.num_tokens: item for item in self.graphs}
        for size in _PRECAPTURE_BUCKETS:
            target = by_tokens.get(size)
            if target is not None and target.graphs is None:
                if not self.capture_within_reserve(target):
                    continue
        return True

    def capture_within_reserve(self, captured, *, copy_tail=False):
        scaled = captured.buffers.num_tokens * self.token_bytes
        if self.captured_bytes + scaled + self.growth_bytes > self.memory_bytes:
            return False
        before = self.captured_bytes
        if copy_tail:
            self.capture(captured, copy_tail=True)
        else:
            self.capture(captured)
        self.growth_bytes = max(self.growth_bytes,
                                self.captured_bytes - before - scaled)
        if self.captured_bytes > self.memory_bytes:
            logger.warning("CUDA graphs: %.0f MiB exceeds the %.0f MiB reserve; "
                           "smaller buckets run eagerly",
                           self.captured_bytes / 2**20, self.memory_bytes / 2**20)
        return True

    def capture(self, captured, *, copy_tail=False):
        engine = self.pipeline.engine
        torch = engine.torch
        buffers = captured.buffers
        started = time.perf_counter()
        stream = self.stream
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
        try:
            buffers.writes.copy(None)
            if buffers.sliding_writes is not None:
                buffers.sliding_writes.copy(None)
            num_pieces = len(self.pipeline.layers) + 1
            with (torch.cuda.stream(stream), torch.inference_mode(),
                  self.pipeline.forward_context(buffers.num_tokens)):
                for index in range(num_pieces):
                    buffers.piece(self.pipeline, index, copy_tail=copy_tail)
                graphs = []
                for index in range(num_pieces):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                        buffers.piece(self.pipeline, index, copy_tail=copy_tail)
                    graphs.append(graph)
            current.wait_stream(stream)
            stream.synchronize()
            self.captured_bytes = self.buffer_bytes + sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot()
                if tuple(segment["segment_pool_id"]) == self.pool)
        except Exception:
            self.invalidate()
            raise
        if copy_tail:
            captured.tail_graphs = graphs
        else:
            captured.graphs = graphs
        seconds = time.perf_counter() - started
        self.capture_s += seconds
        logger.info("CUDA graphs: captured %d tokens%s in %.1f s, using "
                    "%.0f of %.0f MiB", buffers.num_tokens,
                    " (tails)" if copy_tail else "", seconds,
                    self.captured_bytes / 2**20, self.memory_bytes / 2**20)

    def supports(self, chunk):
        if (not self.enabled or not self.graphs
                or self.storage is not self.pipeline.engine.arena.k
                or not 0 < chunk.tokens <= self.token_buckets[-1]
                or chunk.meta.get("canvas") is not None
                or self.pipeline.forward_hook is not None):
            return False
        return next(c.buffers for c in self.graphs
                    if c.buffers.num_tokens >= chunk.tokens).supports(chunk)

    def _select_bucket(self, chunk):
        first = next(c for c in self.graphs
                     if c.buffers.num_tokens >= chunk.tokens)
        if first.graphs is not None:
            return first
        if len(self.graphs) > 16 and chunk.tokens <= _TILE_ROUND_MAX_TOKENS:
            ceiling = max(16, ((chunk.tokens + _TILE_ROUND_STEP - 1)
                               // _TILE_ROUND_STEP) * _TILE_ROUND_STEP)
            ready = next((c for c in self.graphs
                          if chunk.tokens <= c.buffers.num_tokens <= ceiling
                          and c.graphs is not None
                          and c.buffers.supports(chunk)), None)
            if ready is not None:
                return ready
        return first

    def forward(self, chunk):
        self.passes += 1
        if self.supports(chunk):
            captured = self._select_bucket(chunk)
            if (captured.graphs is not None
                    or self.capture_within_reserve(captured)):
                writes = chunk_writes(chunk)
                needs_tails = (
                    writes is not None and (
                        (writes["tail_src"] is not None
                         and writes["tail_src"].numel() > 0)
                        or (writes.get("sliding") is not None
                            and writes["sliding"]["tail_src"] is not None
                            and writes["sliding"]["tail_src"].numel() > 0)
                    )
                )
                if (not needs_tails or captured.tail_graphs is not None
                        or self.capture_within_reserve(captured, copy_tail=True)):
                    self.replays += 1
                    return captured.forward(self.pipeline, chunk)
        return self.pipeline.forward_chunk(chunk)
