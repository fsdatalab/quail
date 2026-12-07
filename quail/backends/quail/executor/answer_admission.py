import numpy as np

from quail.backends.quail.executor.answer_curves import AnswerCurves
from quail.backends.quail.executor.chunk import decode_groups
from quail.common.work import Work

PRICE_STEPS = 24


def allocate_headroom(risk, budget):
    return _allocate(risk, budget)[0]


def _hull_pages(values, first):
    hull = []
    for i, value in enumerate(values.tolist()):
        while len(hull) >= 2:
            (a, risk_a), (b, risk_b) = hull[-2], hull[-1]
            if (risk_b - risk_a) * (i - a) < (value - risk_a) * (b - a):
                break
            hull.pop()
        hull.append((i, value))
    return [first + i for i, _ in hull]


def _allocate(risk, budget, price=None):
    risk = np.asarray(risk, dtype=float)
    budget = max(0, int(budget))
    chosen = np.argmin(risk, axis=1)
    if int(chosen.sum()) <= budget:
        return chosen, price
    pages = np.arange(risk.shape[1])
    rows = np.arange(len(risk))
    high = float(np.max(risk[:, 0] - risk[rows, chosen]))
    floor = high * 1e-12

    def choose(at):
        return np.argmin(risk + at * pages, axis=1)

    upper = lower = None
    if price is not None and floor < price < high:
        at = price
        trial = choose(at)
        if int(trial.sum()) > budget:
            low, upper = at, trial
            while at < high:
                at = min(high, 2 * at)
                trial = choose(at)
                if int(trial.sum()) <= budget:
                    high, lower = at, trial
                    break
                low, upper = at, trial
        else:
            high, lower = at, trial
            while at > floor:
                at = max(floor, at / 2)
                trial = choose(at)
                if int(trial.sum()) > budget:
                    low, upper = at, trial
                    break
                high, lower = at, trial
    if upper is None:
        low = floor
        upper = choose(low)
        if int(upper.sum()) <= budget:
            chosen, upper, high = upper, None, low
    if upper is not None:
        if lower is None:
            lower = np.zeros_like(upper)
        for _ in range(PRICE_STEPS):
            unsettled = np.flatnonzero(upper > lower)
            if len(unsettled) == 1:
                (row,) = unsettled
                room = budget - int(lower.sum()) + int(lower[row])
                first, last = int(lower[row]), int(upper[row])
                hull = _hull_pages(risk[row, first:last + 1], first)
                lower[row] = max(j for j in hull if j <= room)
                break
            if not len(unsettled):
                break
            width = int(upper[unsettled].max()) + 1
            middle = float(np.sqrt(low * high))
            trial = np.argmin(risk[unsettled, :width] + middle * pages[:width], axis=1)
            used = int(lower.sum()) - int(lower[unsettled].sum()) + int(trial.sum())
            if used > budget:
                low = middle
                upper[unsettled] = trial
            else:
                high = middle
                lower[unsettled] = trial
                if used == budget:
                    break
        chosen = lower
    left = budget - int(chosen.sum())
    while left > 0:
        steps = (pages > chosen[:, None]) & (pages <= chosen[:, None] + left)
        reachable = np.where(steps, risk, np.inf)
        target = np.argmin(reachable, axis=1)
        saved = risk[rows, chosen] - reachable[rows, target]
        row = int(np.argmax(saved))
        if not saved[row] > 0:
            break
        left -= int(target[row] - chosen[row])
        chosen[row] = target[row]
    return chosen, high


def admission_cost(held_risk, held_pages, candidate_risk, budget, price=None):
    risk = np.concatenate((held_risk, candidate_risk))
    chosen, _ = _allocate(risk, budget, price)
    before = held_risk[np.arange(len(held_risk)), held_pages].sum()
    after = risk[np.arange(len(risk)), chosen].sum()
    least = np.min(candidate_risk, axis=1).sum()
    return max(0.0, float(after - before - least)), chosen


class HeadroomAdmission:
    def __init__(self, decoder, prefix_lengths, capacity_extra, dependencies,
                 shared, page_cost, decode_cost=None, page_holds=None, *,
                 choose_headroom=True, chunk_tokens=0, bucket_answers=30,
                 trace=False):
        self.decoder = decoder
        self.prefix = np.asarray(prefix_lengths, dtype=np.int64)
        self.parent = np.arange(len(self.prefix))
        for anchor, (parent, _) in dependencies.items():
            self.parent[anchor] = parent
        self.prompt_pages = np.array([
            page_cost(int(prefix) + capacity_extra - shared[anchor])
            if anchor in dependencies else 0
            for anchor, prefix in enumerate(self.prefix)])
        page_tokens = decoder.page_tokens
        start_tokens = min(page_tokens, int(decoder.limits.max()) - 1)
        self.prompt = self.prefix + capacity_extra - start_tokens
        self.capacity = -(-(self.prefix + capacity_extra) // page_tokens) * page_tokens
        self.decode_cost = decode_cost
        self.page_holds = page_holds
        borrowed = np.where(self.parent == np.arange(len(self.prefix)), 0, shared)
        self.lead = np.zeros(len(self.prefix), dtype=np.int64)
        np.maximum.at(self.lead, self.parent, borrowed)
        self.choose_headroom = choose_headroom and decode_cost is not None
        order = np.argsort(self.parent, kind="stable")
        self.child_order = order
        self.child_start = np.searchsorted(self.parent[order],
                                           np.arange(len(self.prefix) + 1))
        self.chunk_tokens = chunk_tokens
        self.curves = decoder.answer_curves = AnswerCurves(
            decoder, self.prefix, bucket_answers)
        self.width = self.curves.width
        self.committed = np.zeros(len(self.prefix), dtype=bool)
        self.stages = np.full(len(self.prefix), -1)
        self.unplaced = set()
        self.fixed_pages = 0
        self.reach = np.zeros(len(self.prefix), dtype=np.int64)
        self.headroom_pages = 0
        self.replay_pages = 0
        grid = -(-(self.width - 1) // page_tokens) + 1
        self.held_slots = np.zeros(0, dtype=np.int64)
        self.held_risk = np.zeros((0, grid))
        self.held_base = np.zeros(0, dtype=np.int64)
        self.held_pages = np.zeros(0, dtype=np.int64)
        self.held_budget = None
        self.price = None
        self._decision = None
        self.work = Work()
        self._expected = np.zeros(len(decoder.limits))
        self._added = {}
        self._candidate = None
        self._refreshes = 0
        self.traced = trace
        self.trace = []
        self.granted = []
        self.granted_at = []
        self.partial_admissions = 0

    def refresh(self, stages, replays=(), replay_pages=0, free_pages=None):
        self.stages = stages
        self.replay_pages = int(replay_pages)
        self._refreshes += 1
        writing = np.flatnonzero(self.decoder.map >= 0)
        running = writing[~self.decoder.paused[writing]]
        self.curves.update(writing)
        self.unplaced = {b for b in self.unplaced if stages[b] == -1}
        self.fixed_pages = int(sum(int(self.prompt_pages[b]) for b in self.unplaced))
        self._decision = None
        self._candidate = None
        self._added = {}
        if self.choose_headroom:
            self._expected = self.curves.whole.sum(axis=1)
            self._refresh_work(writing, replays)
            self._hold_running(running, free_pages)
            if self.traced:
                self._record(running)
        self.headroom_pages = self.fixed_pages + int(self._remaining(running).sum())

    def eviction_order(self):
        policy = None if self.decode_cost is None else self.decode_cost.recompute_cost
        holds = None if self.page_holds is None else self.page_holds()
        self.curves.update()
        return self.decoder.eviction_order(policy, holds,
                                           remaining=self._remaining_tokens())

    def _remaining_tokens(self):
        decoder = self.decoder
        remaining = np.zeros(len(self.prefix))
        running = self._running()
        if not len(running):
            return remaining
        curves = self.curves.buckets[self.curves.slot_row[running]]
        tails = np.cumsum(curves[:, ::-1], axis=1)[:, ::-1]
        written = decoder.written[decoder.map[running], running]
        index = np.minimum(written, self.width - 1)
        rows = np.arange(len(running))
        survived = curves[rows, index]
        remaining[running] = np.divide(tails[rows, index], survived,
                                       out=np.zeros(len(running)), where=survived > 0)
        return remaining

    def _refresh_work(self, writing, replays):
        cost = self.decode_cost
        self.work = Work()
        if cost is None:
            return
        decoder = self.decoder
        running = decoder.running(writing)
        counts = decoder.row_counts(running)
        offsets = (np.arange(int(counts.sum()))
                   - np.repeat(np.cumsum(counts) - counts, counts))
        slots = np.repeat(running, counts)
        contexts = decoder.origin[slots] + decoder.fed[slots] + offsets + 1
        if replays:
            replay = np.asarray(replays)
            slots = np.r_[slots, replay[:, 0]]
            contexts = np.r_[contexts, replay[:, 2] + 1]
        groups, shared = (decode_groups(slots, decoder.kv.parent, decoder.kv.borrowed,
                                        decoder.kv.lead)
                          if decoder.share else (None, None))
        self.work = cost.row_work(contexts, groups, shared).total()

    def _added_work(self, members):
        if members not in self._added:
            decoder = self.decoder
            slots = self._answer_slots(members)
            maps = self.curves.slot_map[slots]
            slots = slots[(decoder.lengths[maps, slots] < 0) & ~decoder.paused[slots]]
            expected = self._expected[self.curves.slot_map[slots]]
            work = Work()
            if len(slots) and self.decode_cost is not None:
                covered = np.zeros(len(slots), dtype=np.int64)
                if decoder.share:
                    document = self.parent[members[0]]
                    children = self._children(document)
                    running = (decoder.map[children] >= 0) & ~decoder.paused[children]
                    covered[0 if running.any() else 1:] = self.lead[document]
                work = self.decode_cost.row_work(
                    self.prompt[slots] + expected / 2, covered=covered).total()
            self._added[members] = (float(expected.sum()), work)
        return self._added[members]

    def _remaining(self, slots):
        page_tokens = self.decoder.page_tokens
        held = self.decoder.kv.num_pages[slots] * page_tokens
        return np.maximum(0, -(-(self.reach[slots] - held) // page_tokens))

    def _running(self):
        decoder = self.decoder
        return np.flatnonzero((decoder.map >= 0) & ~decoder.paused)

    def _available(self, slots):
        decoder = self.decoder
        return (decoder.kv.num_pages[slots] * decoder.page_tokens
                - decoder.origin[slots])

    def _children(self, anchor):
        return self.child_order[self.child_start[anchor]:self.child_start[anchor + 1]]

    def _answer_slots(self, members):
        slots = np.asarray(members, dtype=np.int64)
        return slots[self.curves.slot_map[slots] >= 0]

    def _waiting_members(self, anchor):
        return (anchor, *(b for b in self._children(self.parent[anchor]).tolist()
                          if b != anchor and not self.committed[b]
                          and self.stages[b] == -1))

    def order_waiting(self, waiting):
        if len(waiting) < 2 or self.curves.buckets is None:
            return
        anchors = np.fromiter(waiting, dtype=np.int64, count=len(waiting))
        _, inverse = np.unique(self.parent[anchors], return_inverse=True)
        first = np.full(inverse.max() + 1, len(anchors))
        np.minimum.at(first, inverse, np.arange(len(anchors)))
        rows = self.curves.slot_row[anchors]
        expected = np.where(rows >= 0, self.curves.buckets[rows].sum(axis=1), 0.0)
        order = np.lexsort((-expected, first[inverse]))
        waiting.clear()
        waiting.extend(anchors[order].tolist())

    def _hold_running(self, running, free_pages):
        decoder = self.decoder
        maps = decoder.map[running]
        self.held_slots = running
        self.held_risk = self._risk(running, maps, decoder.written[maps, running],
                                    self._available(running), decoder.origin[running])
        self.held_base = decoder.kv.num_pages[running].astype(np.int64)
        if free_pages is None:
            self._hold(np.argmin(self.held_risk, axis=1), None)
        else:
            budget = free_pages - self.fixed_pages - self.replay_pages
            self._hold(self._allocate_held(budget), budget)

    def _allocate_held(self, budget):
        chosen, self.price = _allocate(self.held_risk, budget, self.price)
        return chosen

    def _hold(self, chosen, budget):
        self.held_pages = np.asarray(chosen, dtype=np.int64)
        self.held_budget = budget
        self.reach[self.held_slots] = ((self.held_base + self.held_pages)
                                       * self.decoder.page_tokens)

    def _risk(self, slots, maps, written, available, origin):
        page_tokens = self.decoder.page_tokens
        limits = self.decoder.limits[maps][:, None]
        pages = np.arange(-(-(self.width - 1) // page_tokens) + 1)
        held = np.minimum(limits, available[:, None])
        flat = self.curves.buckets.reshape(-1)
        base = (self.curves.slot_row[slots] * self.width)[:, None]
        reach = np.minimum(limits, held + 1 + pages * page_tokens)
        survived = flat[base + np.minimum(limits, written[:, None])]
        overrun = np.divide(flat[base + reach], survived, out=np.zeros(reach.shape),
                            where=survived > 0)
        tokens = origin[:, None] + np.minimum(limits, held + pages * page_tokens)
        recover = self.decode_cost.replay_seconds(self.work, tokens,
                                                  self.chunk_tokens)
        risk = overrun * recover
        risk[pages > -(-limits // page_tokens)] = np.inf
        return risk

    def _record(self, running):
        rows = self.curves.slot_row[running]
        remaining = self._remaining(running)
        num_answers = np.bincount(rows, minlength=len(self.curves.buckets))
        pages = np.bincount(rows, weights=remaining, minlength=len(self.curves.buckets))
        for row in np.flatnonzero(num_answers).tolist():
            self.trace.append((self._refreshes, row // self.curves.num_buckets,
                               row % self.curves.num_buckets, int(num_answers[row]),
                               float(pages[row] / num_answers[row])))

    def _admission_risk(self, members):
        if self._candidate is not None and self._candidate[0] == members:
            _, slots, risk = self._candidate
        else:
            slots = self._answer_slots(members)
            risk = self._risk(
                slots, self.curves.slot_map[slots],
                np.zeros(len(slots), dtype=np.int64),
                self.capacity[slots] - self.prompt[slots], self.prompt[slots])
            self._candidate = (members, slots, risk)
        return slots, risk

    def allows(self, anchor, free_pages, prompt_pages):
        if self.committed[anchor]:
            return True
        self._decision = None
        group = self._waiting_members(anchor)
        choices = (group, (anchor,)) if len(group) > 1 else (group,)
        if not self.choose_headroom:
            room = free_pages - self.headroom_pages - self.replay_pages
            for members in choices:
                if room >= prompt_pages + self._branch_pages(members):
                    self._decision = (anchor, members)
                    return True
            return False
        budget = free_pages - self.fixed_pages - self.replay_pages
        held = None
        for members in choices:
            need = prompt_pages + self._branch_pages(members)
            if need > budget:
                continue
            if self.held_budget != budget:
                self._hold(self._allocate_held(budget), budget)
                self.headroom_pages = self.fixed_pages + int(self.held_pages.sum())
            _, risk = self._admission_risk(members)
            expected, added = self._added_work(members)
            base = self.work if self.work.tokens else added
            gain = self.decode_cost.gain(base, added, expected)
            if held is None:
                held = self._held_bound()
            if self._least_extra(held, risk, budget - need) > gain * (1 + 1e-9):
                continue
            extra, chosen = admission_cost(self.held_risk, self.held_pages, risk,
                                           budget - need, self.price)
            if extra <= gain * (1 + 1e-9):
                self._decision = (anchor, members, budget - need, chosen)
                return True
        return False

    def _held_bound(self):
        rows = np.arange(len(self.held_risk))
        before = float(self.held_risk[rows, self.held_pages].sum())
        if not self.price:
            return 0.0, before
        pages = np.arange(self.held_risk.shape[1])
        return float(np.min(self.held_risk + self.price * pages, axis=1).sum()), before

    def _least_extra(self, held, risk, budget):
        if not self.price:
            return 0.0
        bound, before = held
        pages = np.arange(risk.shape[1])
        candidate = float(np.min(risk + self.price * pages, axis=1).sum())
        least = float(np.min(risk, axis=1).sum())
        return bound + candidate - self.price * budget - before - least

    def _branch_pages(self, members):
        return int(sum(int(self.prompt_pages[b]) for b in members[1:]))

    def admit(self, anchor):
        if anchor in self.unplaced:
            self.unplaced.discard(anchor)
            pages = int(self.prompt_pages[anchor])
            self.headroom_pages -= pages
            self.fixed_pages -= pages
            return
        decision = self._decision
        members = (decision[1] if decision is not None and decision[0] == anchor
                   else (anchor,))
        self.partial_admissions += len(members) < len(self._waiting_members(anchor))
        self.committed[list(members)] = True
        slots = self._answer_slots(members)
        if self.choose_headroom:
            self._hold_admitted(members, slots)
        self._decision = None
        granted = ((self.reach[slots] - self.capacity[slots])
                   // self.decoder.page_tokens).clip(0)
        self.work = self.work + self._added_work(members)[1]
        self._candidate = None
        self.granted.extend(granted.tolist())
        self.granted_at.extend(zip([self._refreshes] * len(slots),
                                   self.curves.slot_bucket[slots].tolist(),
                                   granted.tolist()))
        branch_pages = self._branch_pages(members)
        self.unplaced.update(members[1:])
        self.fixed_pages += branch_pages
        if self.choose_headroom:
            self.headroom_pages = self.fixed_pages + int(self.held_pages.sum())
        else:
            self.headroom_pages += int(granted.sum()) + branch_pages

    def _hold_admitted(self, members, slots):
        _, risk = self._admission_risk(members)
        decision = self._decision
        self.held_slots = np.r_[self.held_slots, slots]
        self.held_risk = np.concatenate((self.held_risk, risk))
        self.held_base = np.r_[self.held_base,
                               self.capacity[slots] // self.decoder.page_tokens]
        if decision is not None and decision[1] == members:
            self._hold(decision[3], decision[2])
        else:
            self._hold(np.r_[self.held_pages, np.zeros(len(slots), np.int64)], None)

    def waits(self):
        decoder = self.decoder
        evicted = decoder.paused & (decoder.map >= 0)
        return bool(len(decoder.running()) or evicted.any())
