"""Sequence lifetimes at the GPU page and recurrent checkpoint boundary."""

import pytest
from helpers.fakes import cpu_staging, fake_readout
from helpers.kv_checker import Run, Setup, chain, make_arena

from quail.backends.quail.executor import chunk
from quail.backends.quail.executor.stage_executor import StageExecutor
from quail.backends.quail.executor.stages import Stage


def test_prefill_resumes_from_a_shared_checkpoint_at_a_chunk_boundary(monkeypatch):
    cpu_staging(monkeypatch)
    documents = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 7, 8]]
    run = Run(Setup("unified", budget=4, page_tokens=4, state_slots=5),
              {chain(document + [9]): i for i, document in enumerate(documents)})
    stage = Stage(suffixes=[[9]], readout=fake_readout())
    every, _, fresh = StageExecutor(
        run.torch, run.arena, run.pipeline, [stage], documents, run.setup.budget,
        prefix_tree=run.tree(documents), attention_mode="unified").run()
    assert every == [{0: [0], 1: [1]}]
    assert fresh == 10


def test_a_failed_upload_releases_temporary_suffix_pages(monkeypatch):
    cpu_staging(monkeypatch)

    def fail(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(chunk, "_staged_token_parts", fail)
    run = Run(Setup("unified", pages=5, page_tokens=4), {})
    stage = Stage(suffixes=[[1], [2]], readout=fake_readout())
    with pytest.raises(MemoryError):
        StageExecutor(run.torch, run.arena, run.pipeline, [stage], [[3, 4]], 8,
                      attention_mode="unified").run()
    assert run.arena.free_pages == run.arena.num_pages


def test_dropping_a_queued_reader_makes_a_retained_prefix_evictable():
    arena = make_arena(Setup("unified", pages=1, page_tokens=4, state_slots=1))
    key, other = ("d", 0), ("d", 1)
    assert arena.acquire(key) is None
    writer, _ = arena.acquire(key, 4)
    arena.record_checkpoint(key, 4)
    arena.release(writer, 4)
    queued, cached = arena.acquire(key)
    assert cached == 4
    assert arena.acquire(other, 4) is None
    arena.release(queued)
    writer, cached = arena.acquire(other, 4)
    assert cached == 0
    assert arena.acquire(key) is None
    assert arena.evicted_keys == 1
    arena.release(writer)
    assert arena.free_pages == 1
    assert arena.accounting.free_slots == [0]


@pytest.mark.parametrize("keep_tokens", [0, 8])
def test_a_parent_finishing_before_its_readers_preserves_pages_and_state(keep_tokens):
    arena = make_arena(Setup("unified", pages=4, sliding_pages=4, window=4,
                             page_tokens=4, state_slots=3))
    key = ("d", 0)
    writer, cached = arena.acquire(key, 12, tokens=8, share_points=(4,))
    assert cached == 0
    arena.record_checkpoint(key, 8)
    slot = arena.shared_state(key, 4)
    queued, _ = arena.acquire(key, shared=8)
    reading, _ = arena.acquire(key, shared=4)
    child, shared = arena.acquire(("d", 1), 8, parent=(reading, 4))
    assert shared == 4
    shared_page = arena.owned_pages(key)[0]
    arena.release(writer, keep_tokens)
    arena.release(queued)
    arena.trim_window(key)
    assert arena.sliding_start(key) == 0
    assert arena.shared_state(key, 4) == slot
    assert arena.acquire(("d", 2), 4) is None
    with pytest.raises(ValueError, match="live sequence handle"):
        arena.evict(key)
    arena.release(reading)
    assert arena.owned_pages(child.key)[0] == shared_page
    assert arena.page_holds()[shared_page] == 1 + bool(keep_tokens)
    if keep_tokens:
        reader, cached = arena.acquire(key)
        assert cached == keep_tokens
        assert arena.sliding_start(key) == 4
        arena.release(reader)
        arena.evict(key)
    assert arena.acquire(key) is None
    arena.release(child)
    assert arena.free_pages == 4
    assert not arena.page_holds().any()
    assert sorted(arena.accounting.free_slots) == list(range(3))
    with pytest.raises(ValueError, match="no longer live"):
        arena.release(reading)


def test_a_failed_acquisition_preserves_the_requested_prefix_and_checkpoint():
    arena = make_arena(Setup("unified", pages=3, page_tokens=4, state_slots=3))
    key, other = ("d", 0), ("d", 1)
    for entry in (key, other):
        writer, cached = arena.acquire(entry, 4)
        assert cached == 0
        arena.record_checkpoint(entry, 4)
        arena.release(writer, 4)
    pages = arena.owned_pages(key)
    slot = arena.shared_state(key, 4)
    assert arena.acquire(key, 12, extension=True, share_points=(1, 2)) is None
    assert arena.retained_keys() == [key]
    assert arena.owned_pages(key) == pages
    assert arena.shared_state(key, 4) == slot
    assert arena.free_pages == len(arena.accounting.free_slots) == 2
    writer, cached = arena.acquire(key, 4)
    assert cached == 4
    assert arena.extend(writer, 12)
    assert arena.prefix_tokens(key) == 4
    assert not arena.extend(writer, 16)
    arena.release(writer, 4)
    assert arena.free_pages == 2
    arena.evict(key)


def test_a_child_can_borrow_directly_from_a_writer_until_it_finishes():
    arena = make_arena(Setup("unified", pages=3, page_tokens=4, state_slots=2))
    parent, _ = arena.acquire(("d", 0), 4)
    arena.record_checkpoint(parent.key, 4)
    slot = arena.shared_state(parent.key, 4)
    child, cached = arena.acquire(("d", 1), 8, parent=(parent, 4))
    assert cached == 4
    arena.release(parent)
    assert arena.acquire(("d", 2), 4) is None
    assert arena.shared_state(parent.key, 4) == slot
    arena.release(child)
    assert arena.free_pages == 3
    assert sorted(arena.accounting.free_slots) == [0, 1]
