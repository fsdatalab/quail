"""Booting a GPU for a query, reusing it, and releasing it for another model."""

import contextlib
import gc
import sys
import types
import weakref
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
from helpers.sessions import TOKENIZER

from quail.backends.base import GpuContext
from quail.backends.quail import worker
from quail.backends.quail.executor.chunk import InputStaging
from quail.backends.quail.executor.memory import memory_report
from quail.backends.quail.worker import LoadedGpu
from quail.builtins import built_in_registry
from quail.specs import H100_SXM, MODELS


def install_fake_torch(monkeypatch):
    functional = types.ModuleType("torch.nn.functional")
    functional.linear = lambda a, b: a
    nn = types.ModuleType("torch.nn")
    nn.functional = functional
    torch = types.ModuleType("torch")
    torch.nn = nn
    torch.bfloat16 = "bfloat16"
    torch.ones = lambda *args, **kwargs: SimpleNamespace()
    torch.inference_mode = contextlib.nullcontext
    torch.cuda = SimpleNamespace(mem_get_info=lambda: (40 * 2**30, 80 * 2**30),
                                 current_blas_handle=lambda: 1,
                                 memory_allocated=lambda: 8 * 2**30,
                                 max_memory_allocated=lambda: 20 * 2**30,
                                 reset_peak_memory_stats=lambda: None,
                                 synchronize=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", functional)


@pytest.mark.parametrize("device", ["cuda:0", "cpu"])
def test_arena_resize_releases_pools_before_rebuild_and_retry(monkeypatch, device):
    install_fake_torch(monkeypatch)
    torch = sys.modules["torch"]
    torch.float32 = "float32"
    events = []
    live = weakref.WeakSet()

    class Tensor:
        def __init__(self):
            live.add(self)

        def split(self, sizes):
            return [Tensor() for _ in sizes]

        def view(self, shape):
            return self

        def __getitem__(self, key):
            return Tensor()

    def empty_cache():
        assert not live
        events.append("flush")

    def empty(*args, **kwargs):
        events.append("kv")
        return Tensor()

    torch.cuda.empty_cache = empty_cache
    torch.empty = empty
    torch.zeros = lambda *args, **kwargs: Tensor()
    arena = worker.KVArena(1, 8, 16, 1, 2, device=device, num_state_slots=2,
                           gdn_state_shape=(2,), conv_state_shape=(1,))
    events.clear()
    arena.resize(8, num_state_slots=2)
    assert events == []

    def fail(*args, **kwargs):
        raise MemoryError("state allocation failed")

    torch.zeros = fail
    with pytest.raises(MemoryError, match="state allocation failed") as error:
        arena.resize(4, num_state_slots=3)
    expected = ["flush", "kv"] if device == "cuda:0" else ["kv"]
    assert events == expected
    assert not live, error.traceback
    assert arena.num_pages == arena.num_state_slots == 0

    torch.zeros = lambda *args, **kwargs: Tensor()
    arena.resize(4, num_state_slots=3)
    assert events == expected * 2
    assert arena.num_pages == 4 and arena.num_state_slots == 3
    assert arena.gdn_state is not None and arena.conv_state is not None


@pytest.fixture
def booted(monkeypatch):
    install_fake_torch(monkeypatch)
    monkeypatch.setattr(worker, "set_gpu_index", lambda index: None)
    monkeypatch.setattr(worker, "say", lambda message: None)
    for name in ("load_model", "AnswerRows", "KVArena", "AsyncAnswers"):
        monkeypatch.setattr(worker, name, lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(worker, "build_pipeline",
                        lambda *a, **k: SimpleNamespace(piecewise_graphs=None))
    monkeypatch.setattr(worker, "KVArena", lambda *a, **k: SimpleNamespace(
        k=[], v=[], gdn_state=None, conv_state=None, num_pages=0))
    monkeypatch.setattr(worker, "warm_kernels",
                        lambda *a, **k: {"tier": "compiled"})
    monkeypatch.setattr(worker.PiecewiseGraphs, "for_specs", lambda *a: None)


ENVELOPE = {
    "backend": "quail", "model": "qwen3-4b-fp8", "device": "h100-sxm",
    "gpus": 1,
    "settings": {"chunk_tokens": 8192, "true_ids": [1], "false_ids": [2]},
}
SETUP = {"model": asdict(MODELS["qwen3-4b-fp8"]), "device": asdict(H100_SXM),
         "backend": "quail", "gpus": 1, "model_path": str(TOKENIZER),
         "writes_answers": False,
         **ENVELOPE["settings"]}


def test_a_worker_reuses_its_model_and_an_arena_resize_releases_pieces_that_write_kv(
        booted, monkeypatch):
    state = worker.WorkerState(0, registry=built_in_registry())

    assert worker._boot_worker(state, SETUP)["kind"] == "cold"
    gpu = state.gpu
    assert memory_report(gpu)["memory_bytes"] == {
        "weights": 8 * 2**30, "kv": 0, "state": 0,
        "other": 12 * 2**30, "peak": 20 * 2**30}

    execution = gpu.execution
    loaded = execution.loaded_model
    loaded.label_readout = object()
    readout = loaded.label_readout
    staging = loaded.input_staging = InputStaging(gpu.torch)
    buffers = staging.buffers
    buffers["tokens"] = object()
    query = execution.query
    query.async_scores = SimpleNamespace(rows=query.answer_rows)
    query.gpu_timing = True
    old_query = weakref.ref(query)
    del query

    assert worker._boot_worker(state, SETUP)["kind"] == "warm"
    assert old_query() is None
    assert execution.query.loaded_model is loaded
    assert execution.query.async_answers is gpu.async_ans
    assert execution.query.async_scores is None
    assert execution.query.gpu_timing is False
    assert loaded.label_readout is readout
    assert loaded.input_staging is staging
    assert staging.buffers is buffers and "tokens" in buffers
    assert state.gpu is gpu
    resized = []
    gpu.arena = SimpleNamespace(
        k=[], v=[], gdn_state=None, conv_state=None,
        resize=lambda *pages, **kw: resized.append((pages, kw)))
    gpu.bind_query([1], [2], 4096, arena_pages=(8, 2), writes_answers=True)
    assert resized == [((8, 2), {"free_resident": True})]
    execution.bind_loaded_model(model=object(), arena=gpu.arena,
                                pipeline=gpu.pipeline)
    assert execution.loaded_model is not loaded
    assert execution.loaded_model.label_readout is None
    assert execution.loaded_model.input_staging is None
    with pytest.raises(RuntimeError, match="no bound query"):
        execution.query
    replacement = weakref.ref(execution.loaded_model)
    execution.close()
    assert replacement() is None

    # an arena resize releases the pieces that write KV
    calls = []
    gpu = LoadedGpu.__new__(LoadedGpu)
    gpu.torch = sys.modules["torch"]
    monkeypatch.setattr(gpu.torch.cuda, "synchronize",
                        lambda: calls.append("synchronize"))
    gpu.pipeline = SimpleNamespace(piecewise_graphs=SimpleNamespace(
        invalidate=lambda: calls.append("invalidate")))
    gpu.arena = SimpleNamespace(
        num_pages=8, num_sliding_pages=0, k=[], v=[], gdn_state=None,
        conv_state=None, resize=lambda *a, **kw: calls.append("resize"))
    gpu.model = gpu.F = None
    gpu.decision_head = None
    # a dense model keeps no checkpoint slots, so resize gets no state pool
    gpu.spec = MODELS["qwen3-4b-fp8"]
    gpu.device = H100_SXM
    gpu.execution = SimpleNamespace(bind_query=lambda **kw: None)
    gpu.bind_query([1], [2], 32, arena_pages=(8, 0), writes_answers=True)
    assert calls == ["resize"]
    calls.clear()
    gpu.bind_query([1], [2], 32, arena_pages=(16, 0), writes_answers=True)
    assert calls == ["synchronize", "invalidate", "resize"]

    # changing state slots with unchanged KV pages also rebuilds arena.k
    calls.clear()
    gpu.spec = MODELS["qwen4-35b-a3b-fp8"]
    gpu.arena.num_pages = 8
    gpu.arena.num_sliding_pages = 0
    gpu.arena.num_state_slots = 1
    gpu.bind_query([1], [2], 32, arena_pages=(8, 0), writes_answers=True)
    assert calls == ["synchronize", "invalidate", "resize"]


def test_a_worker_captures_cuda_graphs_only_for_a_plan_that_writes_answers(
        booted, monkeypatch):
    events = []
    arena = SimpleNamespace(
        k=[], v=[], gdn_state=None, conv_state=None, num_pages=0,
        num_sliding_pages=0)

    def resize(num_pages, num_sliding_pages, **kw):
        events.append(("resize", num_pages))
        arena.num_pages, arena.num_sliding_pages = num_pages, num_sliding_pages

    arena.resize = resize
    monkeypatch.setattr(worker, "KVArena", lambda *a, **k: arena)
    captured = []

    def prepare():
        if captured:
            return False
        captured.append(arena.num_pages)
        events.append(("capture", arena.num_pages))
        return True

    def invalidate():
        if captured:
            events.append(("release", captured.pop()))

    graphs = SimpleNamespace(prepare=prepare, invalidate=invalidate)
    monkeypatch.setattr(worker.PiecewiseGraphs, "for_specs", lambda *a: graphs)
    state = worker.WorkerState(0, registry=built_in_registry())
    # the planner gives a plan without AI.MAP or AI.EXTRACT the graph memory
    scores = {**SETUP, "arena_pages": [120, 0], "writes_answers": False}
    writes = {**SETUP, "arena_pages": [100, 0], "writes_answers": True}

    boot = worker._boot_worker(state, scores)
    assert (boot["kind"], boot["warm_tier"]) == ("cold", "compiled")
    assert events == [("resize", 120)]

    # a later plan with AI.MAP shrinks the arena, then captures before it runs
    events.clear()
    assert worker._boot_worker(state, writes)["warm_tier"] == "graphs"
    assert events == [("resize", 100), ("capture", 100)]

    # the graphs stay for the next plan that writes answers
    events.clear()
    assert "warm_tier" not in worker._boot_worker(state, writes)
    assert events == [("resize", 100)]

    # a plan without one releases them before its arena takes their memory
    events.clear()
    assert "warm_tier" not in worker._boot_worker(state, scores)
    assert events == [("release", 100), ("resize", 120)]

    # even at an unchanged arena size, as under a KV pool cap
    worker._boot_worker(state, writes)
    events.clear()
    worker._boot_worker(state, {**scores, "arena_pages": [100, 0]})
    assert events == [("release", 100), ("resize", 100)]


def test_a_failed_boot_releases_the_gpu_and_a_cold_boot_stays_out_of_collections(
        booted, monkeypatch):
    calls = []
    monkeypatch.setattr(worker, "release_models",
                        lambda state: calls.append(("release", sorted(state))))
    registry = built_in_registry()
    backend = registry.backend("quail")
    context = GpuContext(
        gpu_index=0, gpus=1, model=registry.model(ENVELOPE["model"]),
        device=registry.device(ENVELOPE["device"]), query_settings={})

    def fail(*args, **kwargs):
        raise RuntimeError("warm failed")

    monkeypatch.setattr(worker.LoadedGpu, "warm", fail)
    with pytest.raises(RuntimeError, match="warm failed"):
        worker._boot_gpu(None, backend, context, 100, [1], [2],
                         writes_answers=False)
    assert calls == [("release", ["gpu"])]

    monkeypatch.setattr(worker.LoadedGpu, "warm",
                        lambda self, writes_answers: (0.0, None))
    gpu, boot = worker._boot_gpu(None, backend, context, 100, [1], [2],
                                 writes_answers=False)
    assert boot["kind"] == "cold"
    again, boot = worker._boot_gpu(gpu, backend, context, 100, [1], [2],
                                   writes_answers=False)
    assert again is gpu and boot["kind"] == "warm"
    assert calls == [("release", ["gpu"])]

    # a cold boot leaves the loaded objects out of later collections
    gc.unfreeze()
    try:
        gpu, _ = worker._boot_gpu(None, backend, context, 100, [1], [2],
                                  writes_answers=False)
        # a full collection inside a query skips the loaded model's objects
        assert not any(found is gpu for found in gc.get_objects())
    finally:
        gc.unfreeze()


def test_workers_reload_when_the_model_revision_or_device_spec_changes():
    model = MODELS["qwen3-4b-fp8"]
    revised = replace(model, revision="another-revision")
    device = replace(H100_SXM, mem_bytes=H100_SXM.mem_bytes / 2)
    backend = built_in_registry().backend("quail")
    try:
        first = backend.workers(model, H100_SXM, 1)
        assert backend.workers(replace(model), H100_SXM, 1) is first
        second = backend.workers(revised, H100_SXM, 1)
        assert not first.alive()
        assert backend.workers(revised, device, 1) is not second
        assert not second.alive()
    finally:
        worker._close_workers()


def test_a_loaded_gpu_rejects_a_different_revision_of_the_same_model(booted):
    state = worker.WorkerState(0, built_in_registry())
    worker._boot_worker(state, SETUP)
    revised = {**SETUP["model"], "revision": "another-revision"}
    with pytest.raises(ValueError, match="cannot change the configuration"):
        worker._boot_worker(state, {**SETUP, "model": revised})
