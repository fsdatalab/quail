from dataclasses import dataclass, field

from quail.backends.quail.executor.model_operator import gpu_seconds, input_staging
from quail.backends.quail.executor.stages import Stage


def split_passes(state: int, members, lengths, header: int, set_size: int,
                 budget: int) -> list[list]:
    passes, current, used = [], [], state
    for member in members:
        tokens = int(lengths[member])
        if state + tokens > budget:
            raise ValueError(
                f"a join question of {tokens} tokens does not fit one "
                f"{budget}-token chunk with its {state}-token state")
        if current and (len(current) == set_size
                        or used + header + tokens > budget):
            passes.append(current)
            current, used = [], state
        used += tokens + (header if current else 0)
        current.append(member)
    if current:
        passes.append(current)
    return passes


def group_passes(state: int, questions, header, set_size: int, budget: int) -> list:
    passes = split_passes(state, range(len(questions)),
                          [len(question) for question in questions], len(header),
                          set_size, budget)
    out = []
    for members in passes:
        suffix, shape = [], []
        for index, member in enumerate(members):
            question = (list(header) if index else []) + list(questions[member])
            suffix += question
            shape.append(len(question))
        out.append((members, suffix, tuple(shape)))
    return out


@dataclass
class Passes:
    stages: list = field(default_factory=list)
    states: list = field(default_factory=list)
    suffix_tokens: list = field(default_factory=list)
    owners: list = field(default_factory=list)
    requests: list | None = None
    stop_groups: list | None = None
    values: list = field(default_factory=list)
    tokens: int = 0
    gpu_s: float = 0.0
    chunks: int = 0
    spans: list = field(default_factory=list)


def own_stage(state, readout, label: str, passes: Passes) -> Stage:
    return Stage(suffixes=passes.requests.__getitem__,
                 suffix_tokens=state.chunk_tokens, readout=readout,
                 decide=lambda _, row: True, label=label)


def run_passes(state, stages, passes: Passes, *, label: str, limit=None,
               num_key_survivors=1) -> Passes:
    from quail.backends.quail.executor.stage_executor import StageExecutor

    passes.values = [None] * len(passes.states)
    if not passes.states:
        return passes
    loaded = state.loaded_model
    answers, spans, _ = StageExecutor(
        state.torch, loaded.arena, loaded.pipeline, stages, passes.states,
        state.chunk_tokens, staging=input_staging(state), limit=limit,
        paged=False, unit="passes", label=label, default_attention="unified",
        stop_groups=passes.stop_groups, gpu_timing=state.gpu_timing,
        num_key_survivors=num_key_survivors, start_stages=passes.stages).run()
    for anchor, (j, length) in enumerate(zip(passes.stages, passes.suffix_tokens)):
        row = answers[j].get(anchor)
        if row is not None:
            passes.values[anchor] = row[0]
            passes.tokens += len(passes.states[anchor]) + length
    passes.spans = spans
    passes.gpu_s, passes.chunks = gpu_seconds(spans), len(spans)
    return passes
