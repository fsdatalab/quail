import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from itertools import groupby
from typing import Any, ClassVar

from quail.backends.quail.executor.chunk import InputStaging
from quail.backends.quail.executor.stages import Stage, frame_writes
from quail.backends.quail.executor.state import QueryExecutionState
from quail.common.expressions import effective_selectivity
from quail.common.tokens import prefix_tree
from quail.physical import AiFilter, AiJoin, Filter, ValueType
from quail.progress import detail


def shared_prefix_tree(name, prefixes, arena):
    started = time.perf_counter()
    tree = prefix_tree(prefixes, arena.page_tokens)
    detail(f"prefix sharing for {name}: {len(prefixes):,} documents reuse "
           f"{tree.shared_tokens:,} tokens of earlier documents "
           f"(found in {time.perf_counter() - started:.2f} s)")
    return tree


def input_staging(state: QueryExecutionState):
    if state.loaded_model.input_staging is None:
        state.loaded_model.input_staging = InputStaging(state.torch)
    return state.loaded_model.input_staging


def prior_inputs(node, operators, inputs):
    by_node = {member.node_id: operator for operator in operators
               for member in operator.nodes}
    priors, prior_tables = [], []
    for port in node.inputs:
        if port.value_type is ValueType.ROWS:
            if port.source.node_id in by_node:
                priors.append((by_node[port.source.node_id], port.source))
            else:
                prior_tables.append(inputs[port.name])
    return priors, prior_tables


def join_prior_rows(rows, alias, priors, prior_tables):
    prior_results = (operator.results()[port.node_id].outputs[port.port]
                     for operator, port in priors)
    for prior in (*prior_tables, *prior_results):
        rows = rows.joined(prior, alias)
    return rows


class ModelOperator(ABC):
    stages: Sequence[Stage] = ()
    nodes: Sequence = ()
    tested_columns: tuple = ()
    combine: ClassVar[bool] = False
    precondition_gate = None
    appended_tokens = 0
    frame_tokens = 0
    attention = None
    answer_limits = ()
    answer_dependencies = ()
    pushed = 0

    @classmethod
    def build(cls, region, nodes, chain):
        raise NotImplementedError(f"{cls.__name__} is not built by a region")

    @classmethod
    def alone(cls, region, operators, table, settings):
        return settings

    @staticmethod
    def prepare_group(operators):
        pass

    def layout(self, region):
        return None

    def execution_context(self):
        return nullcontext()

    def push(self, documents) -> None:
        self.pushed += len(documents)

    def settle(self, document, survived: bool, row) -> None:
        pass

    def answered(self, anchor, stage, start, end, answers) -> bool:
        return False

    def take_finished(self) -> list:
        return []

    def finish_input(self) -> None:
        pass

    @abstractmethod
    def read_answers(self, every) -> int | None:
        pass

    @abstractmethod
    def close(self, tokens, spans, stats, offset) -> dict:
        pass

    @abstractmethod
    def results(self) -> dict:
        pass

    @abstractmethod
    def keep_results(self, results) -> None:
        pass


class ColumnOperator:
    @property
    def column_sources(self) -> dict:
        return {column: (index, field)
                for index, node in enumerate(self.nodes)
                for field, column in enumerate(
                    node.spec.output_columns[len(node.spec.aliases):])}

    @property
    def tested_columns(self) -> tuple[str, ...]:
        return tuple(self.column_sources)

    def tested_values(self, column, positions):
        index, field = self.column_sources[column]
        return self.column_values(index, positions)[field]

    @abstractmethod
    def column_values(self, index, positions) -> tuple:
        pass


class SingleNodeOperator(ModelOperator):
    node = None
    result_value = None

    @property
    def nodes(self) -> tuple:
        return () if self.node is None else (self.node,)

    @abstractmethod
    def result(self, tokens, gpu_s, chunks, stats) -> Any:
        pass

    def close(self, tokens, spans, stats, offset) -> dict:
        self.result_value = self.result(
            tokens, gpu_seconds(spans), len(spans), stats)
        return self.results()

    def results(self) -> dict:
        return {self.node.node_id: self.result_value}

    def keep_results(self, results) -> None:
        self.result_value = results[self.node.node_id]


def operator_label(word: str, nodes) -> str:
    names = [node.spec.name for node in nodes]
    head, dot, _ = names[0].partition(".")
    if dot and all(name.startswith(head + ".") for name in names):
        word, names = f"{word} {head}:", [name[len(head) + 1:] for name in names]
    shown = ", ".join(names[:3])
    if len(names) > 3:
        shown += f" and {len(names) - 3} more"
    return f"{word} {shown}"


def _prepare(gates, prepare):
    def prepared(keys):
        for gate in gates:
            keys = gate.decide(keys)
        if prepare is not None:
            prepare(keys)

    return prepared


def _gate(stage, gates) -> None:
    asked = stage.suffixes if stage.own_suffixes else stage.requests

    def gated(key):
        for condition in gates:
            verdict = condition.gate(key)
            if verdict is not None:
                return verdict
        return None if asked is None else asked(key)

    if stage.own_suffixes:
        stage.suffixes = gated
    else:
        stage.requests = gated


def gated_stages(operators, gate=None) -> list:
    for implementation, group in groupby(operators, type):
        implementation.prepare_group(list(group))
    stages = []
    pending = []
    dependencies = []
    for operator in operators[1:]:
        if operator.stages and not operator.stages[0].rewind:
            operator.stages = [replace(operator.stages[0], rewind=True),
                               *operator.stages[1:]]
    for operator in operators:
        if not operator.stages:
            pending.append(operator)
            dependencies.extend(operator.answer_dependencies)
            continue
        first = operator.stages[0]
        precondition = operator.precondition_gate
        own = () if precondition is None else (precondition,)
        gates = (tuple(pending) + ((gate,) if gate is not None and stages else ())
                 + own)
        dependencies.extend(precondition.answer_dependencies if own else ())
        if pending or own:
            first.answer_dependencies = tuple(dict.fromkeys(dependencies))
            dependencies = []
        if gates:
            _gate(first, gates)
            first.prepare = _prepare(gates, first.prepare)
            pending = []
        for later in operator.stages[1:] if own else ():
            _gate(later, own)
        stages.extend(operator.stages)
    if pending and stages:
        def finish(key, gates=tuple(pending)):
            for gate in gates:
                if gate.gate(key) is Stage.DROP:
                    return Stage.DROP
            return Stage.SKIP

        terminal = Stage(suffixes=[], readout=stages[-1].readout, requests=finish,
                         answer_dependencies=tuple(dict.fromkeys(dependencies)),
                         prepare=_prepare(tuple(pending), None))
        operators[-1].stages = [terminal]
        stages.append(terminal)
    writes = frame_writes(stages)
    for operator, (low, high) in zip(operators, stage_slices(operators)):
        operator.frame_tokens = (len(stages[low].frame)
                                 if low < high and writes[low] else 0)
    return stages


def stage_slices(operators) -> list:
    offset = 0
    slices = []
    for operator in operators:
        slices.append((offset, offset + len(operator.stages)))
        offset += len(operator.stages)
    return slices


def close_operators(operators, every, spans, tokens, stats, closed=None) -> dict:
    slices = stage_slices(operators)
    own = [operator.read_answers(every[low:high])
           for operator, (low, high) in zip(operators, slices)]
    staged = [index for index, operator in enumerate(operators) if operator.stages]
    remainder = tokens - sum(own[index] or 0 for index in staged[1:])
    results = {}
    for index, (operator, (low, high)) in enumerate(zip(operators, slices)):
        found = operator.close(
            remainder if staged and index == staged[0] else (own[index] or 0),
            stage_spans(spans, low, high),
            stats if staged and index == staged[0] else {},
            low)
        if closed is not None:
            found = closed(results, found)
            operator.keep_results(found)
        results.update(found)
    return results


def survival(operators) -> float:
    fraction = 1.0
    for operator in operators:
        for node in operator.nodes:
            if isinstance(node, (AiFilter, AiJoin, Filter)):
                fraction *= effective_selectivity(node.selectivity)
    return fraction


def execution_prefix_tree(node, documents, arena):
    if not node.share_prefixes:
        return None
    return shared_prefix_tree(node.document_aliases[0], documents, arena)


def stage_spans(spans, low, high) -> list:
    narrowed = []
    for by_stage, tokens, start, end in spans:
        rows = {j: n for j, n in by_stage.items() if low <= j < high}
        if rows:
            narrowed.append((rows, tokens, start, end))
    return narrowed


def gpu_seconds(spans) -> float:
    return sum(
        start.elapsed_time(end) * min(1.0, sum(rows.values()) / tokens)
        for rows, tokens, start, end in spans if tokens) / 1000.0


def settle_documents(arena, keys, prefixes, keep_kv: bool, budget: int,
                     dependencies=()):
    if keep_kv and arena.retention_cap_pages is None:
        arena.retention_cap_pages = max(
            0, arena.num_pages - arena.pages_needed(2 * budget))

    def settled(anchor, survived, row):
        key = keys[anchor]
        if not arena.is_resident(key):
            return
        if survived and keep_kv and anchor not in dependencies:
            arena.retain(key, len(prefixes[anchor]))
        else:
            arena.free_key(key)

    return settled
