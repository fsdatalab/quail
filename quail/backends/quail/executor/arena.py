"""Paged KV tensors, sequence handles, and page accounting."""

import math
from dataclasses import dataclass, field

import numpy as np

from quail.backends.quail.executor.pages import PageArena, _evict_event
from quail.progress import answer_sink


@dataclass(eq=False, frozen=True, slots=True)
class SequenceHandle:
    """One outstanding use of a sequence."""

    key: object
    tokens: int | None

    @property
    def writer(self):
        return self.tokens is None


@dataclass(slots=True)
class _Sequence:
    handles: set[SequenceHandle] = field(default_factory=set)
    writing: bool = False
    retention: tuple | None = None
    parent: SequenceHandle | None = None


class KVArena:
    """The tensor backing for the arena, plus the accounting in pages.py.

    Per-layer K and V pools of shape (num_pages, page_tokens, num_kv_heads,
    d_head). Torch is imported when the tensor pools are created.

    layer_kv gives each layer its own (num_kv_heads, d_head) when the layers
    differ, as Gemma 4's sliding and full-attention layers do.

    Sliding layers (sliding_layers, with sliding_window tokens behind
    each row) keep a second, smaller pool of num_sliding_pages. A key
    holds pages in both: its whole prefix on the every-token pool, and
    on the sliding pool only the rows from its window origin on. The
    origin is the window's start below base_tokens (the document the
    key may be rewound to), rounded down to a page. A fresh key takes
    sliding pages for its whole prefix during its one pass, since the
    prefix rows attend to each other; trim_window then releases the
    pages before the origin. Page counts the schedulers see are in
    every-token pages, with sliding pages converted at the pools' size
    ratio, so a count that fits admits in both pools.
    """

    def __init__(self, num_layers: int, num_pages: int, page_tokens: int,
                 num_kv_heads: int, d_head: int, dtype=None, device="cuda",
                 layer_kv=None, sliding_layers=(), sliding_window=0,
                 num_sliding_pages=0, num_state_slots=0, gdn_state_shape=None,
                 conv_state_shape=None):
        import torch
        self.torch = torch
        self.dtype = dtype or torch.bfloat16
        self.device = device
        self.pinned = str(device).startswith("cuda")
        shapes = ([(num_kv_heads, d_head)] * num_layers if layer_kv is None
                  else [tuple(shape) for shape in layer_kv])
        if len(shapes) != num_layers:
            raise ValueError(
                f"layer_kv names {len(shapes)} layers, the arena has "
                f"{num_layers}")
        self.shapes = shapes
        self.sliding_layers = (frozenset(sliding_layers) if sliding_window
                               else frozenset())
        self.window = sliding_window if self.sliding_layers else 0
        if self.sliding_layers and num_sliding_pages <= 0:
            raise ValueError("sliding layers need a sliding pool")
        if num_state_slots and not (gdn_state_shape and conv_state_shape):
            raise ValueError("checkpoint slots need the state shapes")
        self.gdn_state_shape = gdn_state_shape
        self.conv_state_shape = conv_state_shape
        self._build(num_pages, page_tokens, num_sliding_pages, num_state_slots)
        self.reset_stats()
        self.trace_files = []

    def bind_answers(self, group, keys):
        """Bind the answer slots to the full-attention layout."""
        from quail.backends.quail.executor.groups import (
            SlidingAttentionGroup,
            StateGroup,
        )

        self.answer_group = group
        self.answer_keys = keys
        self.sliding_group = (SlidingAttentionGroup(self, keys)
                              if self.has_sliding else None)
        self.state_group = StateGroup(self, keys) if self.num_state_slots else None

    def answer_replays(self, rows):
        """Return token spans needed to restore accepted answer state."""
        return (self.state_group.replays(rows)
                if rows is not None and self.num_state_slots else [])

    def _build(self, num_pages, page_tokens, num_sliding_pages, num_state_slots=0):
        torch = self.torch
        self.accounting = PageArena(num_pages, page_tokens, num_state_slots)
        self.sliding = (PageArena(num_sliding_pages, page_tokens)
                        if self.sliding_layers else None)
        shapes = [
            ((num_sliding_pages if layer in self.sliding_layers else num_pages)
             * page_tokens, heads, dim)
            for layer, (heads, dim) in enumerate(self.shapes)]
        sizes = [math.prod(shape) for shape in shapes]
        storage = torch.empty(2 * sum(sizes), dtype=self.dtype, device=self.device)
        parts = storage.split([size for size in sizes for _ in range(2)])
        self.k = [part.view(shape) for part, shape in zip(parts[::2], shapes)]
        self.v = [part.view(shape) for part, shape in zip(parts[1::2], shapes)]
        self.gdn_state = self.gdn_state_rows = self.conv_state = None
        if num_state_slots:
            self.gdn_state_rows = torch.zeros(
                (num_state_slots + 1, *self.gdn_state_shape),
                dtype=torch.float32, device=self.device)
            self.gdn_state = self.gdn_state_rows[1:]
            self.conv_state = torch.zeros(
                (num_state_slots, *self.conv_state_shape),
                dtype=self.dtype, device=self.device)
        self._rows = {}
        self._capacity_rows = {}
        self._stale_rows = set()
        self._sliding_rows = {}
        self._base = {}
        self._sliding_start = {}
        self._sequences = {}
        self._window_floor = {}
        self._trimmed = set()

    def resize(self, num_pages: int, num_sliding_pages: int = 0, *,
               free_resident: bool = False, num_state_slots: int = 0) -> None:
        """Rebuild the pools at new sizes.

        Nothing survives a rebuild; free_resident frees every resident
        key first, and without it a resident key is an error.
        """
        if free_resident:
            self.free_all()
        if self.accounting.owned:
            raise RuntimeError("the arena holds keys; free them before resizing")
        if (num_pages, num_sliding_pages, num_state_slots) == (
                self.num_pages, self.num_sliding_pages, self.num_state_slots):
            return
        page_tokens = self.page_tokens
        self.k = self.v = None
        self.gdn_state = self.gdn_state_rows = self.conv_state = None
        self._build(num_pages, page_tokens, num_sliding_pages, num_state_slots)


    @property
    def num_state_slots(self) -> int:
        return self.accounting.num_slots

    def checkpoint_slot(self, key):
        """The key's checkpoint slot, evicting retained keys to free one.

        Returns None when live handles protect every remaining slot.
        Evicting a retained key frees its KV pages and its slot
        together.
        """
        slot = self.accounting.alloc_slot(key)
        if slot is None:
            self._evict_until(lambda: bool(self.accounting.free_slots))
            slot = self.accounting.alloc_slot(key)
        return slot

    def has_checkpoint(self, key) -> bool:
        return key in self.accounting.slots

    def extension_slot(self, key):
        """The key's second checkpoint slot, evicting retained keys to free one."""
        slot = self.accounting.alloc_extension(key)
        if slot is None:
            self._evict_until(lambda: bool(self.accounting.free_slots))
            slot = self.accounting.alloc_extension(key)
        return slot

    def share_slot(self, key, tokens: int):
        """The slot for the key's state after `tokens` tokens, evicting if short.

        Returns None when live handles protect every remaining slot.
        """
        slot = self.accounting.alloc_share(key, tokens)
        if slot is None:
            self._evict_until(lambda: bool(self.accounting.free_slots))
            slot = self.accounting.alloc_share(key, tokens)
        return slot

    def shared_state(self, key, tokens: int):
        """The slot holding the key's state after `tokens` tokens, or None.

        The document-end checkpoint serves the key's own length.
        """
        slot = self.accounting.share_slots.get((key, tokens))
        if slot is None and self.accounting.slot_tokens.get(key) == tokens:
            slot = self.accounting.slots.get(key)
        return slot

    def record_extension(self, key, tokens: int) -> None:
        """Note that the key's second checkpoint covers `tokens` tokens."""
        self.accounting.ext_tokens[key] = tokens

    def extension(self, key):
        """The key's second checkpoint as (slot, tokens), or None."""
        slot = self.accounting.ext_slots.get(key)
        tokens = self.accounting.ext_tokens.get(key)
        return None if slot is None or tokens is None else (slot, tokens)

    def record_checkpoint(self, key, tokens: int) -> None:
        """Note that the key's checkpoint covers its first `tokens` tokens."""
        self.accounting.slot_tokens[key] = tokens

    def checkpoint_tokens(self, key) -> int:
        """Tokens the key's checkpoint covers; 0 when it has none."""
        return self.accounting.slot_tokens.get(key, 0)

    def reset_stats(self):
        import time

        self.memory_trace_started = time.perf_counter()
        self.evicted_keys = 0
        self.evicted_pages = 0
        self.evicted_prefix_tokens = 0
        self.memory_trace = []
        self.events = []

    def write_trace_files(self) -> None:
        """Write the trace files queries left, then forget them."""
        import json

        for path, payload in self.trace_files:
            with open(path, "w") as file:
                file.write(json.dumps(payload))
        self.trace_files = []

    def log_event(self, kind: str, **detail) -> None:
        """Record what the engine did, with the time it did it."""
        import time

        self.events.append((round(time.perf_counter(), 4), kind, detail))

    def sample_memory(self, tokens: int = 0, groups: int = 0) -> None:
        """Append the arena's occupancy and the device's memory use.

        Called after each forward pass; the rows are
        (seconds, pages in use, retained pages, resident keys,
        checkpoint slots in use, device MiB in use, torch MiB allocated,
        tokens in the chunk, groups in the chunk, keys evicted so far).
        """
        import time

        torch = getattr(self, "torch", None)
        if torch is None or not torch.cuda.is_available():
            return
        free, total = torch.cuda.mem_get_info()
        accounting = self.accounting
        self.memory_trace.append((
            round(time.perf_counter(), 4),
            accounting.num_pages - len(accounting.free),
            accounting.retained_pages,
            len(accounting.owned),
            accounting.num_slots - len(accounting.free_slots),
            round((total - free) / 2**20, 1),
            round(torch.cuda.memory_allocated() / 2**20, 1),
            tokens, groups, self.evicted_keys))


    @property
    def has_sliding(self) -> bool:
        return self.sliding is not None

    def origin(self, base_tokens: int) -> int:
        """The logical row a key's sliding pages start at once trimmed."""
        if not self.window or base_tokens <= self.window:
            return 0
        return (base_tokens - self.window) // self.page_tokens * self.page_tokens

    def sliding_start(self, key) -> int:
        """The logical row of the key's first sliding page."""
        return self._sliding_start[key]

    def _keep_window(self, key, shared: int) -> None:
        """Keep the key's sliding rows a borrower of `shared` tokens reads.

        trim_window never drops rows from the window origin below
        `shared` on.
        """
        row = self.origin(shared)
        self._window_floor[key] = min(self._window_floor.get(key, row), row)

    def trim_window(self, key) -> int:
        """Release a key's sliding pages before its window origin.

        Rows a borrower still reads for a shared prefix stay. Returns the
        pages freed, in every-token pages.
        """
        if self.sliding is None:
            return 0
        self._trimmed.add(key)
        origin = min(self.origin(self._base[key]),
                     self._window_floor.get(key, self._base[key]))
        start = self._sliding_start[key]
        if origin <= start:
            return 0
        before = self.free_pages
        drop = (origin - start) // self.page_tokens
        self.sliding.drop_leading(key, drop)
        self.sliding.tokens[key] -= origin - start
        self._sliding_start[key] = origin
        self._refresh_rows(key)
        return self.free_pages - before

    def _lift_floor(self, key) -> None:
        """Trim a completed window after the final reader releases it."""
        if self._window_floor.pop(key, None) is not None and key in self._trimmed:
            self.trim_window(key)


    def _alloc(self, key, tokens: int, capacity_tokens: int | None = None,
               base_tokens: int | None = None, sliding_tokens=None,
               borrow=None):
        """Pages for a fresh key in both pools, or None when either is short.

        sliding_tokens sizes the sliding pages when they differ from
        capacity_tokens, as a temporary's do. borrow is (parent key,
        shared tokens): the key reads the parent's pages for its first
        `shared tokens`, a whole number of pages. On the sliding pool
        it reads the parent's pages from the window origin below the
        shared prefix, so the parent must still hold them (see
        trim_window).
        """
        capacity = tokens if capacity_tokens is None else capacity_tokens
        borrowed, borrowed_s, start_s = self._borrow_plan(borrow)
        pages = self.accounting.alloc(key, tokens, capacity, borrowed=borrowed)
        if pages is None:
            return None
        if self.sliding is not None:
            want = capacity if sliding_tokens is None else sliding_tokens
            got = self.sliding.alloc(key, min(tokens, want) - start_s,
                                     want - start_s, borrowed=borrowed_s)
            if got is None:
                self.accounting.free_key(key)
                return None
        self._base[key] = tokens if base_tokens is None else base_tokens
        self._sliding_start[key] = start_s
        self._refresh_rows(key, tokens)
        return pages

    def can_borrow(self, parent, shared: int) -> bool:
        """Whether a fresh key may borrow the parent's first `shared` tokens.

        The sliding pool must still hold the parent's rows from the
        window origin below the shared prefix: a parent that borrowed
        most of its own prefix never had them, and a trimmed one
        dropped them.
        """
        if (parent not in self.accounting.owned
                or shared > self.accounting.tokens[parent]):
            return False
        if self.sliding is None:
            return True
        return self._sliding_start[parent] <= self.origin(shared)

    def _borrow_plan(self, borrow):
        """The pages a borrow takes from each pool, and the sliding start.

        Returns (full pool pages, sliding pool pages, sliding start).
        The sliding start is the window origin below the shared
        tokens: the rows a sliding layer reads before the key's own.
        """
        if borrow is None:
            return [], [], 0
        parent, shared = borrow
        borrowed = self.accounting.shared_pages(parent, shared)
        if self.sliding is None:
            return borrowed, [], 0
        start = self.origin(shared)
        parent_start = self._sliding_start[parent]
        if parent_start > start:
            raise ValueError(
                f"{parent!r} trimmed its window past row {start}; "
                f"a child sharing {shared} tokens needs it")
        borrowed_s = self.sliding.shared_pages(
            parent, shared - parent_start, start - parent_start)
        return borrowed, borrowed_s, start

    def _page_rows(self, arena, key, tokens):
        pages = np.asarray(arena.table_pages(key), dtype=np.int64)
        rows = (pages[:, None] * self.page_tokens
                + np.arange(self.page_tokens, dtype=np.int64))
        return self.torch.from_numpy(rows.reshape(-1)[:tokens])

    def _refresh_rows(self, key, logical_tokens=None):
        self._stale_rows.discard(key)
        logical = (self.accounting.tokens[key]
                   if logical_tokens is None else logical_tokens)
        capacity = len(self.accounting.table_pages(key)) * self.page_tokens
        cap = self._capacity_rows.get(key)
        if cap is None or cap.numel() != capacity:
            cap = self._page_rows(self.accounting, key, capacity)
        self._capacity_rows[key] = cap
        self._rows[key] = cap[:logical]
        if self.sliding is not None:
            capacity_s = len(self.sliding.table_pages(key)) * self.page_tokens
            self._sliding_rows[key] = self._page_rows(self.sliding, key, capacity_s)

    def _retain(self, key, tokens: int, priority=None):
        """Rewind a prefix and make it available for a later operator.

        Retention decisions are keyed by (alias, document), so only
        such pairs may be retained; score and temporary keys cannot.
        A key never rewinds below the base its window was anchored at.
        """
        self.accounting.rewind(key, tokens)
        if self.sliding is not None:
            self.sliding.rewind(key, tokens - self._sliding_start[key])
        self._refresh_rows(key, tokens)
        self.accounting.drop_extension(key)
        self.accounting.retain(key, priority)
        cap = self.accounting.retention_cap_pages
        if cap is not None:
            self.evict_retained(max(0, self.accounting.retained_pages - cap))

    def evict_retained(self, pages_needed: int) -> tuple:
        """Evict retained prefixes in planned reuse priority order.

        Stops once pages_needed have come free, counted in every-token
        pages. Returns the evicted keys.
        """
        start = self.free_pages
        return self._evict_until(
            lambda: self.free_pages - start >= pages_needed)

    def _evict_until(self, satisfied, *, exclude=()) -> tuple:
        """Evict retained prefixes in priority order until satisfied() holds.

        Live handles protect their keys from victim selection.
        """
        keys = []
        keep = self._sequences.keys() | set(exclude) if exclude else self._sequences
        while not satisfied():
            victim = self.accounting.pop_retained_victim(keep=keep)
            if victim is None:
                break
            keys.append(victim[0])
            self.evict(victim[0])
        return tuple(keys)

    def _evict_for_pages(self, need, need_sliding):
        """Evict retained prefixes until both pools have the pages."""
        self._evict_until(lambda: (
            self.accounting.free_pages >= need
            and (self.sliding is None
                 or self.sliding.free_pages >= need_sliding)))

    def evict(self, key, *, report=True):
        """Free one retained prefix, record the lost KV, and report it.

        When an answer sink is listening, it is called with kind
        ``evict``, the alias, the document index, and the prefix
        length in tokens. Keys that are not an alias and a document
        index are not reported.
        """
        if key in self._sequences:
            raise ValueError(f"{key!r} has a live sequence handle")
        prefix_tokens = self.accounting.tokens[key]
        pages = self._free_key(key)
        if not report:
            return pages
        self.log_event("evict", pages=pages, tokens=prefix_tokens)
        self.evicted_keys += 1
        self.evicted_pages += pages
        self.evicted_prefix_tokens += prefix_tokens
        sink = answer_sink()
        if sink is not None:
            event = _evict_event(key, prefix_tokens)
            if event is not None:
                sink(event)
        return pages

    def _handle(self, key, tokens=None):
        handle = SequenceHandle(key, tokens)
        sequence = self._sequences.get(key)
        if sequence is None:
            sequence = self._sequences[key] = _Sequence()
        sequence.handles.add(handle)
        if handle.writer:
            sequence.writing = True
        return handle

    def _check(self, handle, *, writer=False):
        key = handle.key
        sequence = self._sequences.get(key)
        if sequence is None or handle not in sequence.handles:
            raise ValueError("the sequence handle is no longer live in the arena")
        if writer and not handle.writer:
            raise ValueError("growing a sequence requires its writer")
        return key

    def extend(self, handle, capacity):
        """Grow a writer's capacity while preserving its prefix length."""
        key = self._check(handle, writer=True)
        need, need_s = self._growth(key, capacity)
        self._evict_for_pages(need, need_s)
        if (need > self.accounting.free_pages
                or (self.has_sliding and need_s > self.sliding.free_pages)):
            return False
        self._grow(key, capacity)
        return True

    def _growth(self, key, capacity):
        need = max(0, self.pages_needed(capacity) - len(self.owned_pages(key)))
        need_s = (max(0, self.pages_needed(capacity - self._sliding_start[key])
                      - len(self.owned_sliding_pages(key)))
                  if self.has_sliding else 0)
        return need, need_s

    def _grow(self, key, capacity):
        self.accounting.grow(key, capacity)
        if self.has_sliding:
            self.sliding.grow(key, capacity - self._sliding_start[key])
        self._refresh_rows(key)

    def extend_pages(self, handles):
        """Give each answer writer one more page in a single allocation."""
        keys = [self._check(handle, writer=True) for handle in handles]
        need_sliding = len(keys) if self.sliding is not None else 0
        self._evict_for_pages(len(keys), need_sliding)
        if (len(keys) > self.accounting.free_pages
                or (self.sliding is not None
                    and need_sliding > self.sliding.free_pages)):
            return None
        added = self.accounting.grow_pages(keys)
        if self.sliding is not None:
            self.sliding.grow_pages(keys)
        self._stale_rows.update(keys)
        return added

    def acquire(self, key, capacity=None, *, tokens=None, parent=None, shared=None,
                extension=False, share_points=()):
        """Return a handle and reusable prefix length, or None when unavailable.

        Omit capacity to read retained KV without allocating on a miss.
        A queued borrower can request a shared length from its scheduled parent.
        Pass a reader as parent to end the read after prefill. Passing the
        parent writer keeps its state until the child writer finishes.
        """
        accounting = self.accounting
        cached = self.retained_tokens(key)
        if shared is not None:
            if capacity is not None or parent is not None or tokens is not None:
                raise ValueError("a shared prefix reader takes no writer capacity")
            if shared < 0 or shared % self.page_tokens:
                raise ValueError("a borrowed prefix is a whole number of pages")
            if not self.can_borrow(key, shared):
                return None
            if self.has_sliding:
                self._keep_window(key, shared)
            return self._handle(key, shared), shared
        if capacity is None:
            if cached is None:
                return None
            return self._handle(key, cached), cached
        sequence = self._sequences.get(key)
        if sequence and (sequence.writing or sequence.retention is not None):
            return None
        tokens = (cached or capacity) if tokens is None else tokens
        if not 0 <= tokens <= capacity or (cached and tokens < cached):
            raise ValueError("capacity must cover the document and cached prefix")
        borrow = None
        if parent is not None:
            if key in accounting.owned:
                raise ValueError("only a fresh sequence can borrow parent pages")
            handle, shared = parent
            borrow = self._check(handle), shared
            if (not 0 <= shared <= tokens or not self.can_borrow(*borrow)
                    or (handle.tokens is not None and shared > handle.tokens)):
                raise ValueError("parent cannot supply the requested prefix")
        if key in accounting.owned:
            need, need_s = self._growth(key, capacity)
        else:
            borrowed, borrowed_s, start_s = self._borrow_plan(borrow)
            need = self.pages_needed(capacity) - len(borrowed)
            need_s = (self.pages_needed(capacity - start_s) - len(borrowed_s)
                      if self.has_sliding else 0)
        slots = 0
        if self.num_state_slots:
            share_points = tuple(dict.fromkeys(share_points))
            slots = (int(key not in accounting.slots)
                     + int(extension and key not in accounting.ext_slots)
                     + sum((key, point) not in accounting.share_slots
                           for point in share_points))

        def available():
            return (accounting.free_pages >= need
                    and len(accounting.free_slots) >= slots
                    and (self.sliding is None
                         or self.sliding.free_pages >= need_s))

        if not available():
            self._evict_until(available, exclude=(key,))
            if not available():
                return None
        if key in accounting.owned:
            accounting.forget_retained(key)
            accounting.tokens[key] = tokens
            if self.has_sliding:
                self.sliding.tokens[key] = tokens - self._sliding_start[key]
            self._grow(key, capacity)
        elif self._alloc(key, tokens, capacity, borrow=borrow) is None:
            return None
        if self.num_state_slots:
            accounting.alloc_slot(key)
            if extension:
                accounting.alloc_extension(key)
            for point in share_points:
                accounting.alloc_share(key, point)
        writer = self._handle(key)
        if parent is not None and handle.writer:
            reader, _ = self.acquire(handle.key, shared=shared)
            self._sequences[key].parent = reader
        return writer, cached or (borrow[1] if borrow else 0)

    def alloc_temporary(self, tokens: int, sliding_tokens: int | None = None):
        key = object()
        pages = self._alloc(key, tokens, base_tokens=0, sliding_tokens=sliding_tokens)
        return None if pages is None else self._handle(key)

    def release(self, handle, keep_tokens=0, *, priority=None):
        """End one use and apply the writer's decision after the last reader."""
        key = self._check(handle)
        sequence = self._sequences[key]
        if handle.writer:
            if keep_tokens:
                if not (isinstance(key, tuple) and len(key) == 2):
                    raise TypeError("retained keys must be (alias, document) pairs")
                if not (self.accounting.borrowed_tokens(key) <= keep_tokens
                        <= len(self.owned_pages(key)) * self.page_tokens):
                    raise ValueError("retention exceeds the sequence capacity")
                if self.has_sliding and keep_tokens < self._base[key]:
                    raise ValueError("retention would truncate the sliding window")
            sequence.writing = False
            sequence.retention = keep_tokens, priority
            if sequence.parent is not None:
                self.release(sequence.parent)
                sequence.parent = None
        elif keep_tokens or priority is not None:
            raise ValueError("only the writer may retain a prefix")
        sequence.handles.remove(handle)
        if self.has_sliding and len(sequence.handles) == int(sequence.writing):
            self._lift_floor(key)
        if sequence.handles:
            return
        del self._sequences[key]
        if sequence.retention is not None:
            tokens, priority = sequence.retention
            if tokens:
                self._retain(key, tokens, priority)
            else:
                self._free_key(key)

    def free_all(self) -> None:
        """Release the arena at the query boundary."""
        self._sequences.clear()
        for key in self.resident_keys():
            self._free_key(key)

    def _free_key(self, key):
        self._window_floor.pop(key, None)
        self._trimmed.discard(key)
        self._rows.pop(key)
        self._capacity_rows.pop(key)
        self._stale_rows.discard(key)
        self._sliding_rows.pop(key, None)
        self._base.pop(key, None)
        self._sliding_start.pop(key, None)
        if self.sliding is not None:
            self.sliding.free_key(key)
        return self.accounting.free_key(key)


    @property
    def page_tokens(self) -> int:
        return self.accounting.page_tokens

    @property
    def num_pages(self) -> int:
        return self.accounting.num_pages

    @property
    def num_sliding_pages(self) -> int:
        return 0 if self.sliding is None else self.sliding.num_pages

    @property
    def free_pages(self) -> int:
        """Free pages in every-token pages: the tighter pool decides."""
        free = self.accounting.free_pages
        if self.sliding is None:
            return free
        return min(free, self.sliding.free_pages * self.accounting.num_pages
                   // self.sliding.num_pages)

    def page_cost(self, tokens: int, base_tokens: int | None = None) -> int:
        """Pages a key of `tokens` rows takes, in every-token pages.

        base_tokens prices the trimmed key: only the rows from its
        window origin on sit on the sliding pool. Without it the key is
        priced untrimmed, as a fresh key is admitted.
        """
        pages = self.accounting.pages_needed(tokens)
        if self.sliding is None:
            return pages
        origin = 0 if base_tokens is None else self.origin(base_tokens)
        pages_s = self.sliding.pages_needed(max(0, tokens - origin))
        return max(pages, self._as_every_token_pages(pages_s))

    def growth_cost(self, key, capacity_tokens: int) -> int:
        """Return the extra capacity in every-token pages."""
        need, need_s = self._growth(key, capacity_tokens)
        if not self.has_sliding:
            return need
        return max(need, self._as_every_token_pages(need_s))

    def _as_every_token_pages(self, sliding_pages: int) -> int:
        """Sliding pages converted at the pools' size ratio, rounded up."""
        return -(-sliding_pages * self.accounting.num_pages
                 // self.sliding.num_pages)

    @property
    def retained_pages(self) -> int:
        return self.accounting.retained_pages

    @property
    def retained_prefix_tokens(self) -> int:
        return self.accounting.retained_prefix_tokens

    @property
    def retention_cap_pages(self):
        return self.accounting.retention_cap_pages

    @retention_cap_pages.setter
    def retention_cap_pages(self, pages) -> None:
        self.accounting.retention_cap_pages = pages

    def pages_needed(self, tokens: int) -> int:
        return self.accounting.pages_needed(tokens)

    def configure_retention(self, policy, cap_pages: int) -> None:
        """Set the eviction priority rule and the retained-page cap."""
        self.accounting.configure_retention(policy, cap_pages)

    def is_resident(self, key) -> bool:
        return key in self.accounting.owned

    def prefix_tokens(self, key) -> int:
        """The tokens a resident key's KV holds before any suffix."""
        return self.accounting.tokens[key]

    def resident_keys(self) -> list:
        """Every key holding pages, in allocation order."""
        return list(self.accounting.owned)

    def retained_tokens(self, key):
        """Return the reusable document length, or None on a miss."""
        return self.accounting.retained.get(key)

    def retained_keys(self) -> list:
        """Every key whose KV is kept for a later operator."""
        return list(self.accounting.retained)

    def page_holds(self):
        """Return the number of live references to each full-pool page."""
        return self.accounting.holds

    def owned_pages(self, key) -> list:
        """The page ids a resident key's block table reads, in logical order.

        Borrowed pages come first, then the key's own.
        """
        return self.accounting.table_pages(key)

    def owned_sliding_pages(self, key) -> list:
        """The sliding-pool page ids a key's block table reads, in logical order.

        Borrowed pages come first, then the key's own.
        """
        return self.sliding.table_pages(key)

    def capacity_rows(self, key):
        """Row index tensor (CPU) over every row in the key's pages."""
        if key in self._stale_rows:
            self._refresh_rows(key)
        return self._capacity_rows[key]

    def capacity_rows_sliding(self, key):
        """Row index tensor (CPU) over every row in the key's sliding pages."""
        return self._sliding_rows[key]


    def layer_kv(self, layer: int):
        """Flat K and V pools of one layer, shape (rows, num_kv_heads, d_head)."""
        return self.k[layer], self.v[layer]

    def paged_kv(self, layer: int):
        """Pools as (num_pages, page_tokens, num_kv_heads, d_head), for attention."""
        num_kv_heads, d = self.k[layer].shape[-2], self.k[layer].shape[-1]
        shape = (-1, self.page_tokens, num_kv_heads, d)
        return self.k[layer].view(shape), self.v[layer].view(shape)

    def block_table(self, keys, pad_to=None):
        """Block table and seqused_k for groups reading these documents' KV.

        Built flat on the host and staged through pinned memory.
        """
        pages = [self.accounting.table_pages(k) for k in keys]
        table = self.block_table_rows(pages, pad_to=pad_to)
        torch = self.torch
        used = torch.tensor([self.accounting.tokens[k] for k in keys],
                            dtype=torch.int32, pin_memory=self.pinned) \
            .to(self.device, non_blocking=self.pinned)
        return table, used

    def block_table_rows(self, pages, pad_to=None):
        """A block table from explicit physical page rows."""
        torch = self.torch
        width = max(len(p) for p in pages)
        if pad_to:
            width = max(width, pad_to)
        flat = []
        for p in pages:
            flat.extend(p)
            flat.extend([0] * (width - len(p)))
        table = torch.tensor(flat, dtype=torch.int32,
                             pin_memory=self.pinned).view(len(pages), width) \
            .to(self.device, non_blocking=self.pinned)
        return table
