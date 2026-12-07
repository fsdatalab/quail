from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from quail.backends.quail.executor.admission import DROP, SKIP


@dataclass
class StageRequests:
    suffixes: Any
    write_suffix_tokens: int | None = None
    read_rows: list[int] | None = None
    discard: int = 0
    questions: tuple = ()

    def __post_init__(self):
        from quail.backends.quail.executor.chunk import Suffixes

        self.suffixes = Suffixes.of(self.suffixes)


@dataclass
class Stage:
    DROP = DROP
    SKIP = SKIP

    suffixes: Any
    readout: Any
    frame: list = field(default_factory=list)
    requests: Callable | None = None
    prepare: Callable | None = None
    decide: Callable | None = None
    read_all_rows: bool = False
    read_rows: Any = None
    single: bool = False
    rewind: bool = False
    append: bool = False
    label: str = ""
    paths: list | None = None
    read_mask: Any = None
    canvas: Callable | None = None
    canvas_rows: int = 0
    suffix_tokens: int = 0
    answer_tokens: int = 0
    answer_index: int = 0
    answer_dependencies: tuple[int, ...] = ()
    questions: tuple = ()
    question_slots: tuple = (0,)
    state_reads: Callable | None = None

    def __post_init__(self):
        if self.own_suffixes:
            if self.suffix_tokens < 1:
                raise ValueError("a stage whose suffixes come from a callback "
                                 "names its most tokens in suffix_tokens")
            if (self.requests is not None or self.paths is not None
                    or self.read_rows is not None or self.canvas is not None):
                raise ValueError("a stage whose suffixes come from a callback "
                                 "takes no requests, paths, read_rows, or canvas")
            return
        trailing = 1 if self.readout is None else self.readout.trailing_rows
        if self.read_rows is None and trailing > 1:
            self.read_rows = [trailing] * len(self.suffixes)
            self.read_all_rows = True

    @property
    def own_suffixes(self) -> bool:
        return callable(self.suffixes)


def shared_preamble_tokens(question_ids) -> int:
    if len(question_ids) < 2:
        return 0
    p = 0
    while all(len(q) > p and q[p] == question_ids[0][p]
              for q in question_ids):
        p += 1
    return p


def filter_stages(question_ids, readout, frames=True) -> list:
    p = shared_preamble_tokens(question_ids) if frames else 0
    frame = list(question_ids[0][:p])
    stages = []
    for index, question in enumerate(question_ids):
        tail = list(question[p:])
        if not tail:
            raise ValueError(
                f"stage {index} question has no tokens beyond the shared "
                f"preamble ({p} tokens)")
        stages.append(Stage(suffixes=[tail], readout=readout, frame=frame,
                            single=True, label=f"filter stage {index}"))
    return stages


def frame_writes(stages) -> list:
    writes = []
    previous = None
    for stage in stages:
        frame = list(stage.frame)
        writes.append(bool(frame) and frame != previous)
        previous = frame
    return writes


def _advance_stage(stages, a, j, row):
    stage = stages[j]
    if stage.decide is None:
        return bool(any(row) if stage.readout.dtype is None else np.any(row))
    return bool(stage.decide(a, row))


def question_ends(questions, slots=(0,)) -> np.ndarray:
    mask = np.zeros(int(sum(questions)), dtype=bool)
    ends = np.cumsum(questions) - 1
    if slots and isinstance(slots[0], tuple):
        for end, own in zip(ends, slots):
            mask[end + np.asarray(own, dtype=np.int64)] = True
        return mask
    for slot in slots:
        mask[ends + slot] = True
    return mask


def state_share_points(parents, shared, limit=None):
    counts = [{} for _ in parents]
    for parent, count in zip(parents, shared):
        if parent is not None and count:
            counts[parent][count] = counts[parent].get(count, 0) + 1
    points = []
    for found in counts:
        keep = sorted(found, key=lambda n: (-found[n] * n, n))
        points.append(tuple(sorted(keep if limit is None else keep[:limit])))
    return points


@dataclass
class PendingAnswers:
    groups: list
    handles: list
    values: list | None = None
    positions: np.ndarray | None = None
    at: int = 0
    step: int = 0
