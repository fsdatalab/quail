import heapq

import numpy as np


class PageArena:
    def __init__(self, num_pages: int, page_tokens: int, num_slots: int = 0):
        self.num_pages = num_pages
        self.page_tokens = page_tokens
        self.num_slots = num_slots
        self.free_slots = list(range(num_slots - 1, -1, -1))
        self.slots = {}
        self.slot_tokens = {}
        self.ext_slots = {}
        self.ext_tokens = {}
        self.share_slots = {}
        self.free = list(range(num_pages - 1, -1, -1))
        self.owned = {}
        self.borrowed = {}
        self.holds = np.zeros(num_pages, dtype=np.int32)
        self.tokens = {}
        self.pinned = set()
        self.retained = {}
        self._retained_heap = []
        self._retained_versions = {}
        self._retention_version = 0
        self.retention_policy = None
        self.retention_cap_pages = None

    def pages_needed(self, tokens: int) -> int:
        return -(-tokens // self.page_tokens)

    def alloc(self, key, tokens: int, capacity_tokens: int | None = None,
              borrowed=()):
        if key in self.owned:
            raise KeyError(f"{key!r} already resident")
        capacity_tokens = tokens if capacity_tokens is None else capacity_tokens
        if capacity_tokens < tokens:
            raise ValueError("capacity_tokens must cover logical tokens")
        borrowed = list(borrowed)
        if len(borrowed) * self.page_tokens > tokens:
            raise ValueError("a key cannot borrow past its own tokens")
        need = self.pages_needed(capacity_tokens) - len(borrowed)
        if need > len(self.free):
            return None
        pages = [self.free.pop() for _ in range(need)]
        self.owned[key] = pages
        self.borrowed[key] = borrowed
        self.tokens[key] = tokens
        self.holds[borrowed + pages] += 1
        return pages

    def shared_pages(self, parent, shared: int, start: int = 0) -> list:
        if (shared - start) % self.page_tokens or start % self.page_tokens:
            raise ValueError("a borrowed prefix is a whole number of pages")
        if parent not in self.owned:
            raise KeyError(f"borrow parent {parent!r} is not resident")
        if shared > self.tokens[parent]:
            raise ValueError(f"{parent!r} holds fewer tokens than borrowed")
        first = start // self.page_tokens
        return self.table_pages(parent)[first:shared // self.page_tokens]

    def drop_leading(self, key, pages: int) -> int:
        borrowed = self.borrowed[key]
        from_borrowed = min(pages, len(borrowed))
        dropped = borrowed[:from_borrowed] + self.owned[key][:pages - from_borrowed]
        self.borrowed[key] = borrowed[from_borrowed:]
        self.owned[key] = self.owned[key][pages - from_borrowed:]
        return self.release_pages(dropped)

    def table_pages(self, key) -> list:
        return self.borrowed[key] + self.owned[key]

    def borrowed_tokens(self, key) -> int:
        return len(self.borrowed[key]) * self.page_tokens

    def release_pages(self, pages) -> int:
        pages = np.asarray(pages, dtype=np.int64)
        self.holds[pages] -= 1
        freed = pages[self.holds[pages] == 0]
        self.free.extend(freed.tolist())
        return len(freed)

    def alloc_slot(self, key):
        if key not in self.owned:
            raise KeyError(key)
        if key in self.slots:
            return self.slots[key]
        if not self.free_slots:
            return None
        self.slots[key] = self.free_slots.pop()
        return self.slots[key]

    def alloc_extension(self, key):
        if key not in self.owned:
            raise KeyError(key)
        if key in self.ext_slots:
            return self.ext_slots[key]
        if not self.free_slots:
            return None
        self.ext_slots[key] = self.free_slots.pop()
        return self.ext_slots[key]

    def alloc_share(self, key, tokens: int):
        if key not in self.owned:
            raise KeyError(key)
        point = (key, tokens)
        if point in self.share_slots:
            return self.share_slots[point]
        if not self.free_slots:
            return None
        self.share_slots[point] = self.free_slots.pop()
        return self.share_slots[point]

    def drop_extension(self, key) -> None:
        slot = self.ext_slots.pop(key, None)
        self.ext_tokens.pop(key, None)
        if slot is not None:
            self.free_slots.append(slot)

    def free_key(self, key) -> int:
        slot = self.slots.pop(key, None)
        self.slot_tokens.pop(key, None)
        self.drop_extension(key)
        for point in [p for p in self.share_slots if p[0] == key]:
            self.free_slots.append(self.share_slots.pop(point))
        if slot is not None:
            self.free_slots.append(slot)
        pages = self.owned.pop(key)
        borrowed = self.borrowed.pop(key)
        self.tokens.pop(key)
        self.pinned.discard(key)
        self._forget_retained(key)
        return self.release_pages(borrowed + pages)

    def pin(self, key) -> None:
        if key not in self.owned:
            raise KeyError(key)
        self._forget_retained(key)
        self.pinned.add(key)

    def _forget_retained(self, key):
        self.retained.pop(key, None)
        self._retained_versions.pop(key, None)

    def retain(self, key, priority=None) -> None:
        if key not in self.owned:
            raise KeyError(key)
        self.pinned.discard(key)
        prefix_tokens = self.tokens[key]
        self._forget_retained(key)
        pages = self._pages_alone(key)
        self.retained[key] = prefix_tokens
        self._retention_version += 1
        version = self._retention_version
        self._retained_versions[key] = version
        if priority is None:
            priority = (self.retention_policy.priority(
                key, prefix_tokens, max(1, pages))
                if self.retention_policy
                else (prefix_tokens / max(1, pages),))
        heapq.heappush(
            self._retained_heap,
            (priority, version, key, prefix_tokens),
        )

    def configure_retention(self, policy, cap_pages: int) -> None:
        if not 0 <= cap_pages <= self.num_pages:
            raise ValueError("retention capacity must fit inside the arena")
        self.retention_policy = policy
        self.retention_cap_pages = cap_pages
        keys = list(self.retained)
        self._retained_heap.clear()
        for key in keys:
            self.retain(key)

    def pop_retained_victim(self, keep=frozenset()):
        passed = []
        victim = None
        while self._retained_heap:
            entry = heapq.heappop(self._retained_heap)
            _, version, key, prefix_tokens = entry
            if self._retained_versions.get(key) != version:
                continue
            if key in keep:
                passed.append(entry)
                continue
            victim = key, self._pages_alone(key), prefix_tokens
            self._forget_retained(key)
            break
        for entry in passed:
            heapq.heappush(self._retained_heap, entry)
        return victim

    def rewind(self, key, tokens: int) -> int:
        if key not in self.owned:
            raise KeyError(key)
        borrowed = self.borrowed_tokens(key)
        capacity = borrowed + len(self.owned[key]) * self.page_tokens
        if tokens < borrowed or tokens > capacity:
            raise ValueError("rewind tokens leave the resident capacity")
        keep = self.pages_needed(tokens) - len(self.borrowed[key])
        released = self.owned[key][keep:]
        self.owned[key] = self.owned[key][:keep]
        self.tokens[key] = tokens
        freed = self.release_pages(released)
        if key in self.retained:
            self.retain(key)
        return freed

    def grow(self, key, capacity_tokens: int) -> int | None:
        if key not in self.owned:
            raise KeyError(key)
        need = (self.pages_needed(capacity_tokens) - len(self.borrowed[key])
                - len(self.owned[key]))
        if need <= 0:
            return 0
        if need > len(self.free):
            return None
        added = [self.free.pop() for _ in range(need)]
        self.owned[key].extend(added)
        self.holds[added] += 1
        return need

    def grow_pages(self, keys) -> list | None:
        if len(keys) > len(self.free):
            return None
        added = self.free[len(self.free) - len(keys):][::-1]
        del self.free[len(self.free) - len(keys):]
        for key, page in zip(keys, added):
            self.owned[key].append(page)
        self.holds[added] += 1
        return added

    def row_indices(self, key, tokens=None):
        rows = []
        left = self.tokens[key] if tokens is None else tokens
        for p in self.table_pages(key):
            take = min(left, self.page_tokens)
            base = p * self.page_tokens
            rows.extend(range(base, base + take))
            left -= take
        return rows

    @property
    def free_pages(self) -> int:
        return len(self.free)

    @property
    def resident_tokens(self) -> int:
        return sum(self.tokens.values())

    def _pages_alone(self, key) -> int:
        return int((self.holds[self.table_pages(key)] == 1).sum())

    @property
    def retained_pages(self) -> int:
        return sum(self._pages_alone(key) for key in self.retained)

    @property
    def retained_prefix_tokens(self) -> int:
        return sum(self.tokens[key] for key in self.retained)


def _evict_event(key, prefix_tokens):
    if not (isinstance(key, tuple) and len(key) == 2):
        return None
    alias, document = key
    if not isinstance(alias, str):
        return None
    try:
        document = int(document)
    except (TypeError, ValueError):
        return None
    return {"kind": "evict", "alias": alias, "document": document,
            "tokens": int(prefix_tokens)}
