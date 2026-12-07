import numpy as np


class ReadoutGroups:
    def __init__(self, torch, stages):
        self.torch = torch
        self.shared_readout = all(stage.readout is stages[0].readout
                                  for stage in stages)
        groups = []
        self.group_key = []
        self.readout_of = []
        self.read_all_of = []
        for stage in stages:
            key = (id(stage.readout),
                   False if self.shared_readout else stage.read_all_rows)
            if key not in groups:
                groups.append(key)
                self.readout_of.append(stage.readout)
                self.read_all_of.append(stage.read_all_rows)
            self.group_key.append(groups.index(key))

    def __len__(self) -> int:
        return len(self.readout_of)

    def results(self, handles) -> list:
        values = [None] * len(self.readout_of)
        for key, handle in handles:
            values[key] = self.readout_of[key].result(handle)
        return values

    def _select_rows(self, normed, spans_j):
        index = np.concatenate([np.arange(start, end, dtype=np.int64)
                                for start, end in spans_j])
        if hasattr(normed, "index_select"):
            return normed.index_select(
                0, self.torch.from_numpy(index).to(normed.device, non_blocking=True))
        return [normed[r] for r in index]

    def submit(self, normed, entries, rows_per_answer):
        if self.shared_readout:
            readout = self.readout_of[0]
            if rows_per_answer is None:
                return [(0, readout.submit(normed))]
            return [(0, readout.submit(normed, rows_per_answer=rows_per_answer))]
        spans = [[] for _ in self.readout_of]
        counts = [[] for _ in self.readout_of]
        boundaries = (None if rows_per_answer is None else np.cumsum(rows_per_answer))
        row = answer = 0
        for j, rows in entries:
            key = self.group_key[j]
            spans[key].append((row, row + rows))
            row += rows
            if boundaries is not None:
                end = int(np.searchsorted(boundaries, row)) + 1
                if self.read_all_of[key]:
                    counts[key].append(rows_per_answer[answer:end])
                answer = end
        handles = []
        for key, spans_key in enumerate(spans):
            if not spans_key:
                continue
            readout = self.readout_of[key]
            selected = self._select_rows(normed, spans_key)
            if not counts[key]:
                handles.append((key, readout.submit(selected)))
            else:
                lengths = counts[key]
                lengths = lengths[0] if len(lengths) == 1 else np.concatenate(lengths)
                handles.append((key, readout.submit(selected, rows_per_answer=lengths)))
        return handles
