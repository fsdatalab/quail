"""Layer-group page layouts for answer decoding."""

from dataclasses import replace

import numpy as np

from quail.backends.quail.executor.chunk import DecodeRows, decode_groups


class SlidingAttentionGroup:
    """Sliding-pool decode tables with each document's retained window origin."""

    def __init__(self, arena, keys):
        self.arena = arena
        self.keys = keys

    def decode(self, rows):
        """Build sliding reads and writes without full-pool page identities."""
        slots, inverse = np.unique(rows.slots, return_inverse=True)
        pages = [self.arena.owned_sliding_pages(self.keys[slot]) for slot in slots]
        starts = np.array([self.arena.sliding_start(self.keys[slot])
                           for slot in slots], dtype=np.int64)
        table = np.zeros((len(slots), max(map(len, pages))), dtype=np.int32)
        for index, owned in enumerate(pages):
            table[index, :len(owned)] = owned
        table = table[inverse]
        positions = rows.positions - starts[inverse]
        page_tokens = self.arena.page_tokens
        write_rows = (table[np.arange(len(rows)), positions // page_tokens]
                      .astype(np.int64) * page_tokens + positions % page_tokens)
        return replace(rows, write_rows=write_rows, own_table=table,
                       own_lengths=positions + 1)


class StateGroup:
    """Checkpoint metadata for committed tokens and speculative suffixes."""

    def __init__(self, arena, keys):
        self.arena = arena
        self.keys = keys

    def replays(self, rows):
        """Return accepted draft spans not yet present in the extension state."""
        if rows is None:
            return []
        spans = []
        for begin in rows.sequence_offsets[:-1]:
            slot = rows.slots[begin]
            key = self.keys[slot]
            extension = self.arena.extension(key)
            start = (extension[1] if extension is not None
                     else self.arena.checkpoint_tokens(key))
            end = int(rows.positions[begin])
            if start < end:
                spans.append((int(slot), start, end))
            elif start != end:
                raise ValueError("answer state is past its next token")
        return spans

    def decode(self, rows, row0):
        """Describe state reads, committing the chosen input but not draft tokens."""
        groups = []
        offsets = rows.sequence_offsets
        for begin, end in zip(offsets[:-1], offsets[1:]):
            groups.append(dict(
                key=self.keys[rows.slots[begin]], fresh=False, start=0,
                f=int(rows.positions[begin]), row0=row0 + begin,
                prefix_end=row0 + begin, row1=row0 + end,
                suffix_spans=(np.array([row0 + begin]), np.array([row0 + end])),
                kept=int(end - begin) if rows.advance[begin] else 1))
        return groups


class FullAttentionGroup:
    """Full-attention page tables and borrowed-prefix reads by answer slot."""

    def __init__(self, num_slots, page_tokens):
        self.page_tokens = page_tokens
        self.pages = np.zeros((num_slots, 1), dtype=np.int32)
        self.num_pages = np.zeros(num_slots, dtype=np.int64)
        self.parent = np.arange(num_slots, dtype=np.int64)
        self.borrowed = np.zeros(num_slots, dtype=np.int64)
        self.lead = np.zeros(num_slots, dtype=np.int64)
        self.prefix_pages = np.zeros(num_slots, dtype=np.int64)
        self.had_borrow = np.zeros(num_slots, dtype=bool)
        self.has_multi_level = False
        self.generation = 0
        self._tree_cache_key = None
        self._tree_cache = None

    def start(self, document, pages, parent, shared_tokens):
        """Bind a branch to its pages and borrowed document prefix."""
        self.set_pages(document, pages)
        self.parent[document] = document
        self.borrowed[document] = 0
        self.lead[document] = 0
        if parent is not None and shared_tokens:
            if (self.borrowed[parent] > 0 or self.had_borrow[parent]
                    or (self.lead[parent] > 0
                        and self.lead[parent] != shared_tokens)):
                self.has_multi_level = True
            self.parent[document] = parent
            self.borrowed[document] = shared_tokens
            self.lead[parent] = max(self.lead[parent], shared_tokens)
            shared_pages = shared_tokens // self.page_tokens
            self.prefix_pages[document] = shared_pages
            self.prefix_pages[parent] = max(
                self.prefix_pages[parent], shared_pages)
            self.had_borrow[document] = True

    def set_pages(self, document, pages):
        """Update one slot's table after allocation or growth."""
        pages = np.asarray(pages, dtype=np.int32)
        if len(pages) > self.pages.shape[1]:
            wider = np.zeros((len(self.parent), len(pages)), dtype=np.int32)
            wider[:, :self.pages.shape[1]] = self.pages
            self.pages = wider
        self.pages[document, :len(pages)] = pages
        self.num_pages[document] = len(pages)
        self.prefix_pages[document] = 0
        self.had_borrow[document] = False
        self.generation += 1

    def add_pages(self, documents, pages) -> None:
        """Append one page to each listed slot's table."""
        width = int(self.num_pages[documents].max()) + 1
        if width > self.pages.shape[1]:
            wider = np.zeros((len(self.parent), width), dtype=np.int32)
            wider[:, :self.pages.shape[1]] = self.pages
            self.pages = wider
        self.pages[documents, self.num_pages[documents]] = pages
        self.num_pages[documents] += 1

    def detach(self, document):
        """Forget sharing identities after a branch is evicted."""
        children = np.flatnonzero(self.parent == document)
        self.parent[children] = children
        self.borrowed[children] = 0
        self.parent[document] = document
        self.borrowed[document] = 0
        self.prefix_pages[document] = 0
        self.had_borrow[document] = False
        self.lead.fill(0)
        np.maximum.at(self.lead, self.parent, self.borrowed)
        self.generation += 1
        return np.union1d(children, [document])

    def _multi_level_segments(self, running):
        """Build or reuse compressed physical-page radix tree segments."""
        cache_key = (running.tobytes(), self.generation)
        if cache_key == self._tree_cache_key:
            return self._tree_cache
        unique_slots, first_indices, inverse = np.unique(
            running, return_index=True, return_inverse=True)
        active = [
            slot_index for slot_index, slot in enumerate(unique_slots.tolist())
            if self.prefix_pages[slot] > 0
        ]
        if len(active) < 2:
            self._tree_cache_key = cache_key
            self._tree_cache = None
            return None
        prefixes = [
            tuple(self.pages[
                unique_slots[slot_index],
                :min(int(self.prefix_pages[unique_slots[slot_index]]),
                     int(self.num_pages[unique_slots[slot_index]]))
            ].tolist())
            for slot_index in active
        ]
        order = sorted(range(len(active)), key=prefixes.__getitem__)
        sorted_slots = [active[i] for i in order]
        sorted_prefixes = [prefixes[i] for i in order]
        num_active = len(sorted_prefixes)
        lcps = [0] * num_active
        for i in range(num_active - 1):
            left = sorted_prefixes[i]
            right = sorted_prefixes[i + 1]
            limit = min(len(left), len(right))
            common = 0
            while common < limit and left[common] == right[common]:
                common += 1
            lcps[i] = common
        segments = []
        stack = [(0, 0)]
        for i, height in enumerate(lcps):
            last_left = i
            while stack[-1][1] > height:
                left, depth = stack.pop()
                last_left = left
                parent_depth = max(stack[-1][1], height)
                segments.append((left, i, parent_depth, depth))
            if stack[-1][1] < height:
                stack.append((last_left, height))
        if not segments:
            self._tree_cache_key = cache_key
            self._tree_cache = None
            return None
        has_drafts = len(unique_slots) < len(running)
        if has_drafts:
            row_order = np.argsort(inverse, kind="stable")
            counts = np.bincount(inverse, minlength=len(unique_slots))
            offsets = np.r_[0, np.cumsum(counts)]
            slot_rows = [
                row_order[offsets[i]:offsets[i + 1]]
                for i in range(len(unique_slots))
            ]
        slot_skip = np.zeros(len(unique_slots), dtype=np.int64)
        max_seg_pages = max(
            depth - parent_depth for _, _, parent_depth, depth in segments)
        shared_table = np.zeros((len(segments), max_seg_pages), dtype=np.int32)
        shared_used = np.empty(len(segments), dtype=np.int32)
        shared_cu = np.empty(len(segments) + 1, dtype=np.int32)
        shared_cu[0] = 0
        row_parts = []
        for seg_index, (left, right, parent_depth, depth) in enumerate(segments):
            seg_pages = depth - parent_depth
            rep_slot = unique_slots[sorted_slots[left]]
            shared_table[seg_index, :seg_pages] = self.pages[
                rep_slot, parent_depth:depth]
            shared_used[seg_index] = seg_pages * self.page_tokens
            member_slots = sorted_slots[left:right + 1]
            for slot_index in member_slots:
                if depth > slot_skip[slot_index]:
                    slot_skip[slot_index] = depth
            if has_drafts:
                member_rows = np.concatenate([
                    slot_rows[slot_index] for slot_index in member_slots])
            else:
                member_rows = first_indices[member_slots]
            row_parts.append(member_rows)
            shared_cu[seg_index + 1] = shared_cu[seg_index] + len(member_rows)
        result = (
            slot_skip[inverse],
            np.concatenate(row_parts).astype(np.int64),
            shared_cu,
            shared_table,
            shared_used,
        )
        self._tree_cache_key = cache_key
        self._tree_cache = result
        return result

    def rows(self, running, positions, share):
        """Build scatter rows and private and shared attention reads."""
        page = positions // self.page_tokens
        if (page >= self.num_pages[running]).any():
            raise AssertionError("an answer's row is past its pages")
        width = int(self.num_pages[running].max())
        table = self.pages[running, :width]
        index = np.arange(len(running))
        write_rows = (table[index, page].astype(np.int64)
                      * self.page_tokens + positions % self.page_tokens)
        rows = DecodeRows(positions=positions, write_rows=write_rows,
                          page_table=table, slots=running)
        if not share:
            return rows
        if not self.has_multi_level:
            groups, shared = decode_groups(
                running, self.parent, self.borrowed, self.lead)
            together = shared > 0
            if not together.any():
                return rows
            skip = np.where(together, shared // self.page_tokens, 0)
            own_width = int((self.num_pages[running] - skip).max())
            columns = skip[:, None] + np.arange(own_width)
            rows.own_table = np.where(
                columns < self.num_pages[running][:, None],
                table[index[:, None], np.minimum(columns, width - 1)], 0
            ).astype(np.int32)
            rows.own_lengths = positions + 1 - np.where(together, shared, 0)
            member = np.flatnonzero(together)
            order = member[np.argsort(groups[member], kind="stable")]
            starts = np.flatnonzero(np.r_[True, np.diff(groups[order]) != 0])
            rows.shared_rows = order
            rows.shared_cu = np.r_[starts, len(order)].astype(np.int32)
            firsts = order[starts]
            most = int((shared[firsts] // self.page_tokens).max())
            rows.shared_table = table[firsts, :most].astype(np.int32)
            rows.shared_used = shared[firsts].astype(np.int32)
            return rows
        tree = self._multi_level_segments(running)
        if tree is None:
            return rows
        skip, shared_rows, shared_cu, shared_table, shared_used = tree
        if (skip > page).any():
            raise AssertionError("shared prefix exceeds answer position")
        own_width = int((self.num_pages[running] - skip).max())
        columns = skip[:, None] + np.arange(own_width)
        rows.own_table = np.where(
            columns < self.num_pages[running][:, None],
            table[index[:, None], np.minimum(columns, width - 1)], 0
        ).astype(np.int32)
        rows.own_lengths = positions + 1 - skip * self.page_tokens
        rows.shared_rows = shared_rows
        rows.shared_cu = shared_cu
        rows.shared_table = shared_table
        rows.shared_used = shared_used
        return rows

