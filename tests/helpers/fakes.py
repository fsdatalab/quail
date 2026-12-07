"""CPU fakes the executor tests share: a page arena, a planted model, graphs.

Token ids encode what a suffix is: a document packs [DOC + d] * length,
filter stage s asks [QUESTION + s], partner i streams [PARTNER + i] *
length, and the join frame is [FRAME] * length.
"""

import json
import threading
import time
import traceback
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import _quail_native
import numpy as np
import pyarrow as pa

from quail.backends.quail.executor import chunk as chunk_mod
from quail.backends.quail.executor.arena import KVArena
from quail.backends.quail.executor.models.base import ModelPipeline
from quail.backends.quail.executor.pages import PageArena
from quail.backends.quail.graph import (
    answer_region,
    payload_tables,
    region_report,
    serve_region,
)
from quail.common.tokens import token_table
from quail.execution.finished import finished_rows, hinted_tables, region_hint
from quail.execution.runner import compute_subgraph
from quail.execution.stages import plain
from quail.physical import (
    PhysicalGraph,
    Scan,
)
from quail.progress import answer_sink, progress_sink

DOC = 1000
QUESTION = 2000
PARTNER = 3000
FRAME = 4000


def named(case, check, *args, **options):
    """Run a check, naming the case in any failure."""
    try:
        check(*args, **options)
    except AssertionError as error:
        raise AssertionError(f"{case}: {error}") from error


def bare_arena(arena, pages):
    """Give a tensor-free KVArena the accounting of a single-pool arena."""
    arena.accounting = PageArena(pages, 16)
    arena.sliding = None
    arena.window = 0
    arena.sliding_layers = frozenset()
    arena.pinned = False
    arena._rows = {}
    arena._capacity_rows = {}
    arena._stale_rows = set()
    arena._sliding_rows = {}
    arena._base = {}
    arena._sliding_start = {}
    arena._holds = {}
    arena._reading = {}
    arena._deferred = set()
    arena._window_floor = {}
    arena._trimmed = set()
    arena._refresh_rows = lambda *args: None
    arena.reset_stats()
    arena.trace_files = []
    return arena


def cpu_staging(monkeypatch):
    """Stage packed chunks as plain CPU tensors; returns torch."""
    import torch

    def staged(torch_, data, dtype, pinned=True):
        if isinstance(data, np.ndarray) or torch.is_tensor(data):
            return torch.as_tensor(data, dtype=dtype)
        return torch.tensor(data, dtype=dtype)

    def token_parts(torch_, sequences, total, pinned=True, staging=None):
        ids = [int(t) for seq in sequences for part in chunk_mod._token_parts(seq)
               for t in part]
        assert len(ids) == total
        return torch.tensor(ids, dtype=torch.int64)

    monkeypatch.setattr(chunk_mod, "_staged", staged)
    monkeypatch.setattr(chunk_mod, "_staged_token_parts", token_parts)
    return torch


def fake_pipeline(**attributes):
    """A ModelPipeline with the contract's defaults and the given overrides."""
    pipeline = ModelPipeline()
    for name, value in attributes.items():
        setattr(pipeline, name, value)
    return pipeline


def cpu_arena(pages):
    arena = bare_arena(KVArena.__new__(KVArena), pages)

    def allocate(key, tokens, capacity_tokens=None, base_tokens=None,
                 sliding_tokens=None, borrow=None):
        borrowed = (arena.accounting.shared_pages(*borrow) if borrow else ())
        got = arena.accounting.alloc(key, tokens, capacity_tokens,
                                     borrowed=borrowed)
        if got is not None:
            arena._rows[key] = None
            arena._capacity_rows[key] = None
            arena._base[key] = tokens if base_tokens is None else base_tokens
            arena._sliding_start[key] = 0
        return got

    arena.alloc = allocate
    return arena




def fake_torch():
    return SimpleNamespace(
        inference_mode=nullcontext,
        cuda=SimpleNamespace(
            Event=lambda **kw: SimpleNamespace(
                record=lambda: None, elapsed_time=lambda other: 2.0),
            synchronize=lambda: None,
            max_memory_allocated=lambda: 0, reset_peak_memory_stats=lambda: None))


def fake_pack(torch, arena, specs, **kw):
    def own_rows(spec):
        own = spec.get("canvas")
        return len(kw.get("canvas", ())) if own is None else np.shape(own)[-1]

    tokens = sum(
        (len(spec["prefix"]) if spec["prefix"] is not None else 0)
        + sum(len(suffix) + own_rows(spec) for suffix in spec["suffixes"])
        for spec in specs)

    # one row per suffix, every row of a suffix read whole, or every
    # row of the canvas after it
    def canvas_rows(spec):
        own = spec.get("canvas")
        return len(kw.get("canvas") or ()) if own is None else own_rows(spec)

    rows_per_answer = tuple(
        int(spec["read_rows"][index]) if spec.get("read_rows") is not None
        else int(np.sum(spec["read_mask"])) if spec.get("read_mask") is not None
        else (canvas_rows(spec) or len(suffix)) if spec.get("read_all_rows")
        else 1
        for spec in specs for index, suffix in enumerate(spec["suffixes"]))
    if all(rows == 1 for rows in rows_per_answer):
        rows_per_answer = None
    else:
        rows_per_answer = np.asarray(rows_per_answer, dtype=np.int64)
    meta = {}
    if arena.num_state_slots:
        from quail.backends.quail.executor.gdn import plan_phases

        groups, offset = [], 0
        for spec in specs:
            fresh = spec["prefix"] is not None
            prefix_end = offset + (len(spec["prefix"]) if fresh else 0)
            lengths = np.asarray([len(s) for s in spec["suffixes"]])
            ends = prefix_end + np.cumsum(lengths)
            kept = spec.get("write_suffix_tokens", 0)
            groups.append(dict(
                key=spec["key"], fresh=fresh, f=spec["f"], row0=offset,
                prefix_end=prefix_end, start=spec.get("start", 0),
                kept=kept, keeps=bool(kept),
                suffix_spans=(ends - lengths, ends),
                borrow_key=spec.get("borrow_key"),
                share_points=spec.get("share_points", ())))
            offset = int(ends[-1])
        meta["gdn"] = plan_phases(
            arena, groups, lambda name, values, dtype: np.asarray(values))
    return SimpleNamespace(specs=specs, tokens=tokens, layout=[], temporary_keys=(),
                           fresh_keys=(), rows_per_answer=rows_per_answer,
                           meta=meta)








def plain_arena(pages=64):
    import torch

    return KVArena(
        num_layers=1,
        num_pages=pages,
        page_tokens=16,
        num_kv_heads=1,
        d_head=2,
        dtype=torch.float32,
        device="cpu",
    )


def fake_readout(**attributes):
    """A readout with the base class's defaults and the given attributes."""
    return SimpleNamespace(**{
        "trailing_rows": 1, "normalize": False, "dtype": None,
        "submit": lambda value, rows_per_answer=None: value,
        "result": lambda value: value, **attributes})


def run_graph(state, payload, graph) -> dict:
    """Run a graph on one executor state, as a region on one GPU runs.

    The graph is one stage, which a thread serves as a worker.

    Args:
        state: The executor's state: its "gpu", runtimes, device, and documents.
        payload: The query's runtime payload, without its stages.
        graph: The region's graph.
    """
    # the region sends each scan's document ids, so a scan built
    # without its count takes it from the documents
    graph = PhysicalGraph(tuple(
        node.replace(num_documents=len(state["documents"][node.alias]))
        if isinstance(node, Scan) else node for node in graph.nodes), graph.root)
    payload = {
        **payload, "gpu_timing": state.get("gpu_timing", False),
        "stages": json.loads(_quail_native.region_stages(graph.to_json(), 1))}
    return run_on_threads([state], payload, graph, state["device"])


def region_tables(payload: dict) -> list:
    """Return a payload's documents, texts, and columns as named tables."""
    tables = []
    for alias, documents in payload.get("documents", {}).items():
        tables.append((f"documents:{alias}", token_table(documents)))
    for alias, texts in payload.get("texts", {}).items():
        tables.append((f"texts:{alias}", pa.table({"text": texts})))
    for alias, columns in payload.get("columns", {}).items():
        tables.append((f"columns:{alias}", columns))
    for alias, rows in payload.get("source_rows", {}).items():
        tables.append((f"source_rows:{alias}", rows))
    return tables


def run_on_workers(workers, payload, graph, device) -> dict:
    """Run a hand-built region's stages on workers and report the run.

    A test that builds a graph without a query runs it here: the
    region's rows go to the FinishedRows the test reports to, and the
    workers ask the test's hint.

    Args:
        workers: The ``_quail_native.Workers`` to run on.
        payload: The query's runtime payload, with its stages.
        graph: The region's graph.
        device: The GPUs' device spec.
    """
    compute = compute_subgraph(graph)
    rows = finished_rows()
    wanted = None if rows is None else [
        (node.node_id, port.name) for node in compute.nodes
        for port in node.outputs if rows.wants(node.node_id, port.name)]
    sinks = (progress_sink(), answer_sink())
    region = json.dumps({
        "query": {name: value for name, value in payload.items()
                  if name not in ("documents", "texts", "columns",
                                  "source_rows")},
        "wanted": wanted, "hinted": hinted_tables(),
        "listening": [sink is not None for sink in sinks]}, default=plain)
    started = time.perf_counter()
    ran = workers.run_region(
        region, region_tables(payload), compute.to_json(),
        json.dumps(payload["stages"]),
        lambda table: None if rows is None else rows.report(table),
        partial(answer_region, region_hint(), sinks))
    return region_report(graph, ran, time.perf_counter() - started, device,
                         gpus=len(workers.paths),
                         gpu_timing=payload.get("gpu_timing", False))


def run_on_threads(states, payload, graph, device) -> dict:
    """Run a region's stages on workers that each serve a GPU on a thread.

    Each thread answers the region as a worker process does, with the
    executor state given for that GPU.

    Args:
        states: Per GPU, the executor's state, as ``run_graph`` takes it.
        payload: The query's runtime payload.
        graph: The region's graph.
        device: The GPUs' device spec.
    """
    workers = _quail_native.Workers(len(states))
    try:
        for state, path in zip(states, workers.paths, strict=True):
            threading.Thread(target=_serve,
                             args=(state, payload, graph, str(path)),
                             daemon=True).start()
        workers.connect()
        return run_on_workers(workers, payload, graph, device)
    finally:
        workers.close()


def _serve(state, payload, graph, path):
    """Serve each region Quail begins until it closes the connection."""
    end = _quail_native.WorkerEnd(path)
    while (message := end.next()) is not None:
        try:
            region = json.loads(message[1])
            # the documents, texts, and columns the region sent replace
            # the state's own, as a worker process reads them
            sent = {name: found for name, found
                    in payload_tables(message[2]).items() if found}
            serve_region({**state, **sent}, payload, graph, end,
                         region["wanted"], region["hinted"])
        except Exception:
            end.fail(traceback.format_exc())
