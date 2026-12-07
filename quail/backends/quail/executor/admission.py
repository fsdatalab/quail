from bisect import bisect_right
from collections import Counter, deque
from dataclasses import dataclass

import numpy as np


class OwnRequests(list):
    def __init__(self, lengths):
        super().__init__(range(len(lengths)))
        self.lengths = np.asarray(lengths, dtype=np.int64)


class OversizedDocumentError(ValueError):
    def __init__(self, anchor: int, reason: str):
        super().__init__(f"document {anchor}: {reason}")
        self.anchor = anchor
        self.reason = reason


def pages_for(tokens: int, page_tokens: int) -> int:
    return -(-tokens // page_tokens)


_DONE = -2


def partner_pages(page_cost, page_tokens, prefix_tokens, frame_tokens,
                  suffix_rows):
    return page_cost((prefix_tokens + frame_tokens) % page_tokens
                     + suffix_rows, 0)


class Borrowing:
    WAIT = "wait"

    def __init__(self, n, tree=None, can_borrow=None):
        self.tree_parent = [None] * n if tree is None else list(tree.parent)
        self.tree_shared = [0] * n if tree is None else list(tree.shared)
        self.tree = tree
        self.can_borrow = can_borrow
        self.admitted = set()
        self.skipped = set()
        self.prefilling = set()
        self.chosen = {}
        self.borrowed_tokens = 0

    @property
    def order(self):
        return None if self.tree is None else self.tree.order

    def detach(self, document):
        self.tree_parent[document] = None
        self.tree_shared[document] = 0

    def skip(self, document):
        self.skipped.add(document)

    def borrowers(self):
        counts = [0] * len(self.tree_parent)
        for parent in self.tree_parent:
            if parent is not None:
                counts[parent] += 1
        return counts

    def decide(self, document, chunk):
        parent = self.tree_parent[document]
        if parent is None or parent in self.skipped:
            return None
        if parent not in self.admitted or parent in self.prefilling:
            return self.WAIT
        if self.can_borrow is not None and not self.can_borrow(
                document, parent, parent in chunk):
            return None
        return parent, self.tree_shared[document]

    def record(self, document, choice):
        self.admitted.add(document)
        if choice is not None:
            self.chosen[document] = choice
            self.borrowed_tokens += choice[1]

    def parent(self, document):
        return self.chosen.get(document, (None, 0))[0]

    def shared(self, document):
        return self.chosen.get(document, (None, 0))[1]


DROP = object()
SKIP = object()


@dataclass(frozen=True)
class Settlement:
    kind: str
    anchor: int
    survived: bool


@dataclass(frozen=True)
class AdmissionReport:
    settlements: tuple[Settlement, ...] = ()
    transitions: tuple[tuple[int, int, bool], ...] = ()


def _stop_counts(group) -> Counter:
    if group is None:
        return Counter()
    return Counter(group if isinstance(group, tuple) else (group,))


class JoinAdmission:
    def __init__(self, prefix_tokens, stage_suffixes, chunk_budget,
                 arena_pages, page_tokens, frame_tokens=None,
                 resident=None, anchor_partners=None, temporary_suffix_pages=False,
                 answer_dtype=None, frame_canvas_tokens=0, page_cost=None,
                 tree=None, can_borrow=None, advance=None,
                 frame_writes=None, limit=None, survival=None, extra_tokens=None,
                 stop_groups=None, stop_width=1, reserve=None, dependencies=None,
                 gated=(), num_key_survivors=1, skip=None,
                 chunked_prefill=False, start_stages=None, one_stage=False):
        k = len(stage_suffixes)
        self.answer_dtypes = (list(answer_dtype) if isinstance(answer_dtype, list)
                              else [answer_dtype] * k)
        if len(self.answer_dtypes) != k:
            raise ValueError("answer_dtype must match stage_suffixes")
        self.dependencies = dict(dependencies or {})
        self.dependents = {}
        self.waiting = deque()
        self._released = set()
        self._counted = set()
        for anchor, (parent, stage) in self.dependencies.items():
            self.dependents.setdefault((parent, stage), []).append(anchor)
        self.advance = advance
        self.skip = skip
        self.limit = limit
        self.survival = survival
        self.survivors = 0
        n = len(prefix_tokens)
        self.groups = None if stop_groups is None else [
            _stop_counts(group) for group in stop_groups]
        if self.groups is not None and len(self.groups) != n:
            raise ValueError("stop_groups must match prefix_tokens")
        self._group_width = max(1, int(stop_width))
        self._group_busy = {}
        self._group_done = set()
        self._group_survivors = {}
        self._num_key_survivors = max(1, int(num_key_survivors))
        self._group_members = {}
        self._skipped = []
        self._dead = 0
        self.borrowing = Borrowing(n, tree, can_borrow)
        self.page_cost = page_cost or (
            lambda tokens, base_tokens=None: pages_for(tokens, page_tokens))
        self._answer_counts = [{} for _ in stage_suffixes]
        self.temporary_suffix_pages = temporary_suffix_pages
        self._page_cums = {}
        self._page_reserve = 0
        self.prefix = []
        self.stages = [np.asarray(s, dtype=np.int64) for s in stage_suffixes]
        self.frames = (list(frame_tokens) if frame_tokens
                       else [0] * len(self.stages))
        if len(self.frames) != len(self.stages):
            raise ValueError("frame_tokens must match stage_suffixes")
        writes = ([True] * len(self.stages) if frame_writes is None
                  else list(frame_writes))
        if len(writes) != len(self.stages):
            raise ValueError("frame_writes must match stage_suffixes")
        self.frame_writes = writes
        self.frame_rows = [f + frame_canvas_tokens if f and write else 0
                           for f, write in zip(self.frames, writes)]
        if not self.stages:
            raise ValueError("a join needs at least one stage")
        self.chunk_budget = chunk_budget
        self.arena_pages = arena_pages
        self.page_tokens = page_tokens
        k = len(self.stages)
        self._cum = []
        for j, (lens, frame) in enumerate(zip(self.stages, self.frame_rows)):
            self._cum.append(np.concatenate(([0], np.cumsum(lens))))
            longest = int(lens.max()) if len(lens) else 0
            if len(lens) and frame + longest > chunk_budget:
                raise ValueError(
                    f"stage {j}: a {frame + longest}-token partner "
                    f"exceeds the {chunk_budget}-token chunk budget "
                    f"(suffixes are atomic)")
        self._extra = max(self.frame_rows)
        if extra_tokens is not None:
            self._extra = max(self._extra, extra_tokens)
        self._lists = []
        self._cums = []
        self._lazy = []
        self.gated = frozenset(gated)
        self._waiting = []
        self._page_cost = []
        self._carried = []
        self._first = []
        self._min_fresh = float("inf")
        self._zero_cost = 0
        self.pending = deque()
        self.ready = deque()
        self._stage = []
        self._next = []
        self._true = []
        self._settled = []
        self.in_flight = 0
        self.blocked_pages = 0
        self.reserve = reserve
        self.answers = [dict() for _ in range(k)]
        self.chunked_prefill = chunked_prefill
        self.one_stage = one_stage
        self._starts = []
        self._prefill = {}
        self._prefilled = []
        self.prefills = []
        resident = dict(resident or {})
        anchor_partners = dict(anchor_partners or {})
        self._dependent_pages = np.zeros(n, dtype=np.int64)
        for a, (parent, _) in self.dependencies.items():
            pages = self.page_cost(prefix_tokens[a] - self.borrowing.tree_shared[a]
                                   + self._extra)
            self._dependent_pages[parent] = max(self._dependent_pages[parent], pages)
        starts = [0] * n if start_stages is None else list(start_stages)
        for a, prefix in enumerate(prefix_tokens):
            self._register(prefix, resident.get(a), anchor_partners.get(a),
                           starts[a])
        n = len(self.prefix)
        fresh_order = self.borrowing.order or range(n)
        self.pending.extend(a for a in range(n)
                            if a in resident and self._stage[a] == -1)
        self.pending.extend(a for a in fresh_order
                            if a not in resident and self._stage[a] == -1
                            and a not in self.dependencies)
        for a in resident:
            self.borrowing.detach(a)
        if self.groups is not None:
            for a in self.pending:
                for group in self.groups[a]:
                    self._group_members.setdefault(group, set()).add(a)

    def num_partners(self, a, j):
        lst = self._lists[a][j]
        return len(self.stages[j]) if lst is None else len(lst)

    def _enter(self, a, j, decided=False):
        k = len(self.stages)
        ask = self._lazy[a]
        while True:
            self._stage[a] = j
            self._next[a] = 0
            if ask is not None and j in self.gated and not decided:
                self._waiting.append(a)
                return None
            decided = False
            lst = None if ask is None else ask(j)
            if lst is DROP:
                self._stage[a] = _DONE
                return "dropped"
            if lst is SKIP:
                self._true[a][j] = True
                if j + 1 == k:
                    self._stage[a] = _DONE
                    self.survivors += 1
                    return "finished"
                j += 1
                continue
            if ask is not None:
                self._lists[a][j], self._cums[a][j] = self._partner_list(
                    a, j, lst)
            if self.num_partners(a, j):
                return None
            self._stage[a] = _DONE
            return "finished" if j + 1 == k else "dropped"

    def _partner_list(self, a, j, lst):
        if lst is None:
            return None, None
        lengths = lst.lengths if isinstance(lst, OwnRequests) else None
        lst = np.asarray(lst, dtype=np.int64)
        if lengths is None:
            invalid = (lst < 0) | (lst >= len(self.stages[j]))
            if invalid.any():
                i = lst[invalid][0]
                raise ValueError(
                    f"anchor {a} stage {j}: partner {i} is out of range")
            lengths = self.stages[j][lst]
        return lst, np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))

    def _cum_of(self, a, j):
        return self._cum[j] if self._lists[a][j] is None else self._cums[a][j]

    def partner_indices(self, a, j, start, end):
        lst = self._lists[a][j]
        return range(start, end) if lst is None else lst[start:end]

    def _register(self, prefix, resident_pages, partners, start=0):
        a = len(self.prefix)
        k = len(self.stages)
        self._starts.append(start)
        j = self.dependencies.get(a, (None, start))[1]
        lazy = None
        skipped = False
        if partners is None:
            lists = [None] * k
            cums = [None] * k
        elif callable(partners):
            lazy = partners
            lists = [None] * k
            cums = [None] * k
            first = None if a in self.dependencies else partners(j)
            while first is SKIP and j + 1 < k:
                j += 1
                first = partners(j)
            self._starts[a] = j
            skipped = first is SKIP
            if first is DROP or skipped:
                first = []
            lists[j], cums[j] = self._partner_list(a, j, first)
        else:
            if len(partners) != k:
                raise ValueError(
                    f"anchor {a}: partner lists for {len(partners)} stages, "
                    f"the join has {k}")
            lists, cums = [], []
            for stage, lst in enumerate(partners):
                lst, cum = self._partner_list(a, stage, lst)
                lists.append(lst)
                cums.append(cum)
        self._lazy.append(lazy)
        need = self.page_cost(prefix + self._extra)
        shared = self.borrowing.tree_shared[a] if a in self.dependencies else 0
        fresh = prefix - shared
        reserve = self._dependent_pages[a]
        if resident_pages is not None:
            need = max(0, need - resident_pages)
        elif self.page_cost(fresh + self._extra) + reserve > self.arena_pages:
            raise OversizedDocumentError(a, (
                f"its {fresh}-token prefix needs "
                f"{self.page_cost(fresh + self._extra) + reserve} KV pages, "
                f"more than the {self.arena_pages} pages of the whole arena"))
        cum = self._cum[j] if lists[j] is None else cums[j]
        if resident_pages is None and len(cum) > 1 and not self.chunked_prefill:
            first = self.frame_rows[j] + int(cum[1] - cum[0])
            if fresh + first > self.chunk_budget:
                raise OversizedDocumentError(a, (
                    f"its {fresh}-token prefix and {first}-token first request "
                    f"exceed the {self.chunk_budget}-token forward pass without "
                    f"chunked prefill"))
        carried = 0 if resident_pages is not None else prefix
        self.prefix.append(prefix)
        self._lists.append(lists)
        self._cums.append(cums)
        self._page_cost.append(need)
        self._carried.append(carried)
        self._stage.append(-1)
        self._next.append(0)
        self._true.append([stage < j or skipped for stage in range(k)])
        if self.num_partners(a, j) == 0:
            self._first.append(0)
            self._stage[a] = _DONE
            self.survivors += int(skipped)
            self._settled.append(Settlement(
                "finished" if k == 1 or skipped else "dropped", a, skipped))
            self.borrowing.skip(a)
            return a
        first = self.frame_rows[j] + self._suffix(a, j, 0)
        if self.temporary_suffix_pages:
            largest = max(
                (self._suffix_page_cost(a, j, i)
                 for j in range(k) if lazy is None or j == 0
                 for i in range(self.num_partners(a, j))),
                default=0,
            )
            if lazy is not None:
                largest = max([largest] + [
                    partner_pages(self.page_cost, self.page_tokens, prefix,
                                  self.frames[j], int(self.stages[j].max()))
                    for j in range(1, k) if len(self.stages[j])])
            needed = self.page_cost(fresh + self._extra) + largest + reserve
            if needed > self.arena_pages:
                raise ValueError("anchor and one suffix exceed the KV arena")
            self._page_reserve = max(self._page_reserve, largest)
        self._first.append(first)
        least = max(0, carried - self.borrowing.tree_shared[a]) + first
        if self.chunked_prefill and least > self.chunk_budget:
            least = 1
        self._min_fresh = min(self._min_fresh, least)
        if not need:
            self._zero_cost += 1
        return a

    def take_prefills(self):
        prefills, self.prefills = self.prefills, []
        return prefills

    def _continue_prefills(self, room):
        for a in list(self._prefill):
            if not room:
                break
            room = self._prefill_piece(a, room)
        return room

    def _prefill_piece(self, a, room):
        start = self._prefill[a]
        end = min(self.prefix[a], start + room)
        self.prefills.append((a, start, end))
        if end == self.prefix[a]:
            del self._prefill[a]
            self._prefilled.append(a)
        else:
            self._prefill[a] = end
        return room - (end - start)

    def _suffix(self, a, j, i):
        cum = self._cum_of(a, j)
        return cum[i + 1] - cum[i]

    def take_settled(self):
        events = []
        while self._settled:
            pending, self._settled = self._settled, []
            for event in pending:
                self._settle_group(event.anchor, event.survived)
            events.extend(pending)
        return events

    def _first_cost(self, a, j, i):
        return self._suffix(a, j, i) + (self.frame_rows[j] if i == 0 else 0)

    def _suffix_page_cost(self, a, j, i):
        return partner_pages(self.page_cost, self.page_tokens, self.prefix[a],
                             self.frames[j], self._suffix(a, j, i))

    def _take(self, a, j, i, room, page_room):
        cum = self._cum_of(a, j)
        frame = self.frame_rows[j] if i == 0 else 0
        end = bisect_right(cum, cum[i] + room - frame) - 1
        pages = 0
        if self.temporary_suffix_pages:
            key = (a, j)
            if key not in self._page_cums:
                costs = [0]
                for index in range(self.num_partners(a, j)):
                    costs.append(costs[-1] + self._suffix_page_cost(a, j, index))
                self._page_cums[key] = costs
            costs = self._page_cums[key]
            end = min(end, bisect_right(costs, costs[i] + page_room) - 1)
            pages = costs[end] - costs[i]
        return end, frame + cum[end] - cum[i], pages

    def _launch(self, a, j, end):
        self._next[a] = end
        if (a, j) in self.dependents:
            released = set(self.dependents[(a, j)]) - self._released
            self.waiting.extend(sorted(released))
            self._released.update(released)
        self.in_flight += 1
        return end < self.num_partners(a, j)

    def next_chunk(self, free_pages, room=None):
        self.blocked_pages = 0
        for a in self._prefilled:
            self.borrowing.prefilling.discard(a)
            self.ready.append(a)
        self._prefilled = []
        limited = self.limit_reached()
        if limited and not self.dependencies and not self._cut_streams():
            return []
        room = self.chunk_budget if room is None else room
        groups = []
        continued = []
        deferred = []
        temporary_pages = 0
        for _ in range(len(self.ready)):
            if room == 0:
                break
            a = self.ready.popleft()
            j, i = self._stage[a], self._next[a]
            if limited and not i:
                deferred.append(a)
                continue
            if self._first_cost(a, j, i) > room:
                deferred.append(a)
                continue
            end, tokens, pages = self._take(a, j, i, room, free_pages)
            if end == i:
                self.blocked_pages = self._suffix_page_cost(a, j, i) - free_pages
                self.ready.appendleft(a)
                break
            free_pages -= pages
            temporary_pages += pages
            groups.append((a, j, i, end, False))
            room -= tokens
            if self._launch(a, j, end):
                continued.append(a)
        if not limited:
            room = self._continue_prefills(room)
        held = []
        blocked = False
        admitted = set()
        paced = self.limit is not None and self.survival is not None
        expected_rows = self._live() if paced else 0
        held_waiting = []
        while (self.waiting or self.pending) and room >= self._min_fresh:
            dependency = None
            if self.waiting:
                a = self.waiting.popleft()
                if self._stage[a] == _DONE:
                    continue
                dependency = self.dependencies[a]
                j = dependency[1]
                if self._stage[a] == -1:
                    settled = self._enter(a, j, decided=True)
                    if settled is not None:
                        self._stage[a] = _DONE
                        self._settled.append(Settlement(settled, a, False))
                        self._skipped.append(a)
                        continue
                    self._first[a] = self._first_cost(a, j, 0)
            else:
                if limited or (paced and self.survivors
                               + expected_rows * self.survival >= self.limit):
                    break
                a = self.pending.popleft()
                if self._stage[a] == _DONE:
                    self._dead -= 1
                    continue
                if self.skip is not None and self.skip(a):
                    self._skip_queued(a)
                    continue
                j = self._starts[a]
            hold = held_waiting if dependency is not None else held
            if self.groups is not None and self.groups[a] and not any(
                    self._group_busy.get(group, 0) < self._group_width
                    for group in self.groups[a] if group not in self._group_done):
                hold.append(a)
                continue
            borrow = self.borrowing.decide(a, admitted)
            if borrow == Borrowing.WAIT:
                hold.append(a)
                continue
            need = (self._page_cost[a] if borrow is None
                    else self.page_cost(self.prefix[a] - borrow[1] + self._extra))
            if blocked and need:
                hold.append(a)
                if not self._zero_cost:
                    break
                continue
            required = need + max(0, self._page_reserve - temporary_pages)
            if a < len(self._dependent_pages):
                required += self._dependent_pages[a]
            if required > free_pages:
                blocked = True
                self.blocked_pages = required - free_pages
                hold.append(a)
                if not self._zero_cost:
                    break
                continue
            carried = (self._carried[a] if borrow is None
                       else self.prefix[a] - borrow[1])
            long = self.chunked_prefill and carried + self._first[a] > self.chunk_budget
            if long and not room:
                hold.append(a)
                continue
            if carried + self._first[a] > room and not long:
                hold.append(a)
                continue
            if long:
                end = tokens = pages = 0
            else:
                end, tokens, pages = self._take(
                    a, j, 0, room - carried, free_pages - need)
                if end == 0:
                    hold.append(a)
                    self.blocked_pages = (
                        need + self._suffix_page_cost(a, j, 0) - free_pages)
                    break
            if self.reserve is not None and not self.reserve(
                    a, borrow, self.chunk_budget - room):
                hold.append(a)
                break
            temporary_pages += pages
            free_pages -= need + pages
            if not self._page_cost[a]:
                self._zero_cost -= 1
            self._stage[a] = j
            admitted.add(a)
            expected_rows += int(dependency is None)
            if self.groups is not None:
                for group in self.groups[a]:
                    self._group_busy[group] = self._group_busy.get(group, 0) + 1
                    self._group_members.get(group, set()).discard(a)
            self.borrowing.record(a, borrow)
            if long:
                self._prefill[a] = self.prefix[a] - carried
                self.borrowing.prefilling.add(a)
                room = self._prefill_piece(a, room)
                continue
            groups.append((a, j, 0, end, carried > 0))
            room -= carried + tokens
            if self._launch(a, j, end):
                continued.append(a)
        self.pending.extendleft(reversed(held))
        self.waiting.extendleft(reversed(held_waiting))
        self.ready.extendleft(reversed(continued))
        self.ready.extendleft(reversed(deferred))
        return groups


    def stage_of(self, a) -> int:
        return self._stage[a]

    def report(self, a, j, start, end, bits):
        dtype = self.answer_dtypes[j]
        if dtype is None:
            row = self.answers[j].setdefault(a, [])
            received = len(row)
        else:
            if a not in self.answers[j]:
                self.answers[j][a] = np.empty(self.num_partners(a, j), dtype=dtype)
            row = self.answers[j][a]
            received = self._answer_counts[j].get(a, 0)
        if received != start or len(bits) != end - start:
            raise AssertionError(
                f"anchor {a} stage {j}: answers for partners "
                f"{start}:{end} arrived with {received} recorded")
        if dtype is None:
            row.extend(bits)
        else:
            row[start:end] = bits
            self._answer_counts[j][a] = end
        self.in_flight -= 1
        k = len(self.stages)
        num_partners = self.num_partners(a, j)
        complete = end == num_partners
        if self.advance is not None:
            if complete:
                self._true[a][j] = bool(self.advance(a, j, row))
        elif (any(bits) if dtype is None else np.any(bits)):
            self._true[a][j] = True
        settlements = []
        transitions = []
        dependent = a in self.dependencies
        last = dependent or self.one_stage or j == k - 1
        if not last and j == self._stage[a]:
            if self._true[a][j] and self._next[a] == num_partners:
                transitions.append((a, j, True))
                settled = self._enter(a, j + 1)
                if settled is None:
                    self.ready.append(a)
                else:
                    settlements.append(Settlement(
                        settled, a, bool(self._true[a][-1])))
            elif complete and not self._true[a][j]:
                self._stage[a] = _DONE
                transitions.append((a, j, False))
                settlements.append(Settlement("dropped", a, False))
        if last and complete:
            self._stage[a] = _DONE
            self._count_survivor(self.dependencies[a][0] if dependent else a)
            survived = bool(self._true[a][j])
            transitions.append((a, j, survived))
            settlements.append(Settlement("finished", a, survived))
        for settlement in settlements:
            self._settle_group(settlement.anchor, settlement.survived)
        return AdmissionReport(tuple(settlements), tuple(transitions))

    def decide_waiting(self, prepare):
        settlements = []
        while self._waiting:
            waiting, self._waiting = self._waiting, []
            stages = {}
            for a in waiting:
                stages.setdefault(self._stage[a], []).append(a)
            for j, anchors in sorted(stages.items()):
                prepare(j, anchors)
            left = set()
            for a in waiting:
                settled = self._enter(a, self._stage[a], decided=True)
                if settled is not None:
                    left.add(a)
                    settlements.append(Settlement(
                        settled, a, bool(self._true[a][-1])))
            if left:
                self.ready = deque(a for a in self.ready if a not in left)
        for settlement in settlements:
            self._settle_group(settlement.anchor, settlement.survived)
        return settlements

    def _settle_group(self, a, survived):
        for stage in range(len(self.stages)):
            for dependent in self.dependents.get((a, stage), ()):
                if self._stage[dependent] != -1 or dependent in self._released:
                    continue
                self._stage[dependent] = _DONE
                self._skipped.append(dependent)
                self._settled.append(Settlement("dropped", dependent, False))
        if self.groups is None:
            return
        finished = []
        for group, copies in self.groups[a].items():
            busy = self._group_busy.get(group, 0) - 1
            if busy > 0:
                self._group_busy[group] = busy
            else:
                self._group_busy.pop(group, None)
            if not survived or group in self._group_done:
                continue
            survivors = self._group_survivors.get(group, 0) + copies
            self._group_survivors[group] = survivors
            if survivors >= self._num_key_survivors:
                self._group_done.add(group)
                finished.append(group)
        candidates = set()
        for group in finished:
            candidates.update(self._group_members.pop(group, ()))
        skipped = sorted(b for b in candidates
                         if all(group in self._group_done for group in self.groups[b]))
        for b in skipped:
            for group in self.groups[b]:
                self._group_members.get(group, set()).discard(b)
            self._stage[b] = _DONE
            if not self._page_cost[b]:
                self._zero_cost -= 1
        self._dead += len(skipped)
        self._skipped.extend(skipped)

    def _skip_queued(self, a):
        self._stage[a] = _DONE
        if not self._page_cost[a]:
            self._zero_cost -= 1
        if self.groups is not None:
            for group in self.groups[a]:
                self._group_members.get(group, set()).discard(a)
        self._skipped.append(a)

    def take_skipped(self):
        skipped, self._skipped = self._skipped, []
        return skipped

    def _live(self) -> int:
        return sum(1 for a, stage in enumerate(self._stage)
                   if stage >= 0 and a not in self.dependencies)

    def _count_survivor(self, document) -> None:
        if (self._stage[document] != _DONE or not self._true[document][-1]
                or document in self._counted):
            return
        if all(self._stage[a] == _DONE for stage in range(len(self.stages))
               for a in self.dependents.get((document, stage), ())):
            self._counted.add(document)
            self.survivors += 1

    def _cut_streams(self) -> bool:
        return any(self._next[a] and self._stage[a] != _DONE for a in self.ready)

    def limit_reached(self) -> bool:
        return self.limit is not None and self.survivors >= self.limit

    def drain(self):
        out = [a for a in self.ready if self._stage[a] != _DONE]
        out.extend(a for a in self.pending if self._stage[a] != -1)
        out.extend((*self._prefill, *self._prefilled))
        self._prefill.clear()
        self._prefilled = []
        self.prefills = []
        for a in out:
            self._stage[a] = _DONE
        for a in self.waiting:
            self._stage[a] = _DONE
        self.ready.clear()
        self.pending.clear()
        self.waiting.clear()
        self._dead = 0
        return out


    def done(self):
        if self.limit_reached():
            return (not self.in_flight and not self._settled
                    and not self._cut_streams()
                    and all(self._stage[a] == _DONE for a in self.waiting))
        return len(self.pending) == self._dead and not self.ready \
            and not self._prefill and not self._prefilled \
            and not self.in_flight and not self._settled \
            and all(self._stage[a] == _DONE for a in self.waiting)
