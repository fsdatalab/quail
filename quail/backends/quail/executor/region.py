from contextlib import ExitStack
from dataclasses import dataclass
from itertools import groupby
from typing import Any

import numpy as np

from quail.backends.quail.executor.map_decoder import map_decoder
from quail.backends.quail.executor.model_operator import (
    close_operators,
    execution_prefix_tree,
    gated_stages,
    input_staging,
    settle_documents,
    stage_slices,
    survival,
)
from quail.backends.quail.executor.operators.filter import PreconditionGate
from quail.backends.quail.executor.stages import Stage
from quail.common.tokens import DocumentKeys, DocumentPrefixes
from quail.execution.answer_stops import answer_stop
from quail.execution.finished import (
    finished_rows,
    hinted,
    hinted_out,
    hinting,
    region_hint,
    report,
)
from quail.execution.ids import id_positions
from quail.execution.precondition import (
    asks_one_table,
    is_preconditioned,
    preconditioned,
    present_documents,
)
from quail.execution.rows import Rows
from quail.physical import AiFilter, AiJoin


@dataclass
class RegionDocuments:
    prefixes: Any
    keys: Any
    tree: Any = None


@dataclass
class ChainRun:
    label: str = ""
    limit: int | None = None
    attention: str | None = None
    paged: bool = True
    stop_groups: Any = None
    num_key_survivors: int = 1
    skip: Any = None


def _chain_label(nodes) -> str:
    kinds = [node.type_name.rsplit("ai_", 1)[-1] for node in nodes]
    steps = [kind if (count := len(list(group))) == 1 else f"{kind} ×{count}"
             for kind, group in groupby(kinds)]
    alias = (nodes[0].document_aliases or ("",))[0]
    return f"{' → '.join(steps)} over {alias}"


def pipeline_rows(first, inputs):
    alias = first.document_aliases[0]
    anchor_port = next((port.name for port in first.inputs
                        if port.source.port == f"rows:{alias}"), None)
    return (inputs[first.node_id][anchor_port] if anchor_port is not None
            else next(iter(inputs[first.node_id].values())))


def pipeline_ids(first, inputs) -> np.ndarray:
    alias = first.document_aliases[0]
    source = pipeline_rows(first, inputs)
    return id_positions(source.ids[alias] if isinstance(source, Rows) else source)


class RegionExecution:
    def __init__(self, model, context):
        self.model = model
        self.context = context
        self.nodes = ()
        self.read = {}
        self.inputs = {}
        self.operators = []
        self.executor = None
        self._ids = None
        self._answered = []

    @property
    def query(self):
        return self.model.query

    @property
    def documents(self) -> dict:
        return self.context.state["documents"]

    @property
    def one_family(self) -> bool:
        return all(node.type_name == self.nodes[0].type_name for node in self.nodes)

    def node_inputs(self, node) -> dict:
        return self.inputs[node.node_id]

    def document_ids(self) -> np.ndarray:
        if self._ids is None:
            self._ids = pipeline_ids(self.nodes[0], self.inputs)
        return self._ids

    def preconditioned(self, node, rows):
        (port,) = node.inputs
        return preconditioned(node, {port.name: rows}, self.context,
                              runtime_answers=True)

    def _with_unasked_rows(self, node, result, results):
        inputs = {
            port.name: (results[port.source.node_id].outputs[port.source.port]
                        if port.source.node_id in results
                        else self.read[node.node_id][port.name])
            for port in node.inputs}
        found = preconditioned(node, inputs, self.context, runtime_answers=True)
        return result if found is None else found.expanded(result)

    def run(self, nodes, inputs) -> dict:
        from quail.backends.quail.executor.pipeline import SetChain

        query = self.query
        if query is not None:
            query.gpu_timing = bool(self.context.state.get("gpu_timing", False))
            if (query.loaded_model.pipeline.whole_sequences
                    and nodes[0].document_aliases):
                return SetChain(query, nodes, inputs, self.context).execute()
        self.nodes, self._ids = tuple(nodes), None
        self.read = self.inputs = inputs
        if len(nodes) > 1 and asks_one_table(nodes):
            self.inputs = present_documents(nodes, inputs, self.context)
        self.operators = self._chain(self.nodes)
        if not any(operator.stages for operator in self.operators):
            return self._run_answered()
        return self._run_stages()

    def _chain(self, nodes) -> list:
        types = self.model.operator_types

        def group_key(node):
            alone = not types[node.type_name].combine or is_preconditioned(node)
            return (node.type_name, node.node_id if alone else None)

        operators = []
        for _, group in groupby(nodes, group_key):
            members = list(group)
            operator = types[members[0].type_name].build(
                self, members, tuple(operators))
            if len(nodes) > 1 and is_preconditioned(members[0]):
                operator.precondition_gate = PreconditionGate.build(
                    self, members[0], tuple(operators))
            operators.append(operator)
        return operators

    def _table(self) -> RegionDocuments:
        own = self.operators[0].layout(self)
        if own is not None:
            return own
        first = self.nodes[0]
        alias, ids = first.document_aliases[0], self.document_ids()
        prefixes = DocumentPrefixes(first.document_head, self.documents[alias], ids)
        return RegionDocuments(prefixes, DocumentKeys(alias, ids),
                               execution_prefix_tree(first, prefixes,
                                                     self.query.loaded_model.arena))

    def _run_answered(self) -> dict:
        operators = self.operators
        own = operators[0].layout(self)
        operators[0].push(np.arange(len(
            own.prefixes if own is not None else self.document_ids())))
        results = {}
        for operator in operators:
            operator.finish_input()
            found = operator.close(0, [], {}, 0)
            if len(self.nodes) > 1:
                found = self._closed(results, found)
                operator.keep_results(found)
            results.update(found)
        return results

    def send_finished(self, operator) -> None:
        report(operator.take_finished())

    def _chain_run(self, table) -> ChainRun:
        operators = self.operators
        settings = ChainRun(
            label=_chain_label(self.nodes),
            limit=self.context.state.get("filter_limit"),
            attention=self._attention())
        if self.one_family:
            settings = type(operators[0]).alone(self, operators, table, settings)
        return settings

    def _attention(self) -> str | None:
        first = self.nodes[0]
        if isinstance(first, (AiFilter, AiJoin)) and first.attention:
            return first.attention
        asking = sum(1 for operator in self.operators if operator.stages)
        return "unified" if asking > 1 else None

    def _run_stages(self) -> dict:
        table = self._table()
        return self.run_operators(self.operators, table, self._chain_run(table),
                                  keep_kv=self._keep_kv(),
                                  closed=self._closed if len(self.nodes) > 1 else None)

    def run_operators(self, operators, table, settings=None, *,
                      keep_kv=False, closed=None) -> dict:
        from quail.backends.quail.executor.operators.map import branch_operators
        from quail.backends.quail.executor.stage_executor import StageExecutor

        state = self.query
        settings = settings or ChainRun()
        prefixes, keys, tree = table.prefixes, table.keys, table.tree
        operators = branch_operators(operators)
        stages = gated_stages(operators, HintGate() if hinting() else None)
        dependencies = {}
        for operator, (low, _) in zip(operators, stage_slices(operators)):
            if operator.answer_limits:
                prefixes, keys, tree, added = operator.branch_inputs(
                    prefixes, keys, tree, state.loaded_model.arena.page_tokens, low)
                dependencies.update(added)
        pipeline = state.loaded_model.pipeline
        paged = settings.paged
        if pipeline.whole_sequences:
            if keep_kv:
                raise ValueError("a set-attention model keeps no document KV")
            paged, tree = False, None
        paged = paged or pipeline.needs_pages
        if keep_kv and not paged:
            raise ValueError("retaining document KV requires arena writes")
        owner = next((operator for operator in operators
                      if getattr(operator, "settles_kv", False)), None)
        settled = (owner.settle_kv if owner is not None else settle_documents(
            state.loaded_model.arena, keys, prefixes, keep_kv, state.chunk_tokens,
            dependencies))
        decoder = self._decoder(operators, len(prefixes))
        stats = {}
        skip = settings.skip or hinted_out(keys)
        self._routes = _Routes(operators)
        self._answered = []
        with ExitStack() as resources:
            for operator in operators:
                resources.enter_context(operator.execution_context())
            self.executor = StageExecutor(
                state.torch, state.loaded_model.arena, pipeline, stages, prefixes,
                state.chunk_tokens, anchor_keys=keys, on_settled=settled,
                staging=input_staging(state),
                attention_mode=next((operator.attention for operator in operators
                                     if operator.attention), settings.attention),
                prefix_tree=tree, stats=stats, limit=settings.limit,
                survival=survival(operators),
                paged=paged, label=settings.label, on_chunk=self._on_chunk,
                on_answers=(None if finished_rows() is None else self._on_answers),
                stop_groups=settings.stop_groups,
                appended_tokens=max(operator.appended_tokens
                                    for operator in operators) or None,
                gpu_timing=state.gpu_timing, decoder=decoder,
                dependencies=dependencies,
                knee_rows=getattr(state, "knee_rows", 0),
                decode_cost=getattr(state, "decode_cost", None),
                num_key_survivors=settings.num_key_survivors, skip=skip,
                retains_kv=keep_kv or owner is not None)
            operators[0].push(np.arange(len(table.prefixes)))
            operators[0].finish_input()
            every, spans, tokens = self.executor.run()
        for operator in operators[1:]:
            operator.finish_input()
        return close_operators(operators, every, spans, tokens, stats, closed)

    def _closed(self, results, closed) -> dict:
        nodes = {node.node_id: node for node in self.nodes}
        found = {}
        for node_id, result in closed.items():
            found[node_id] = self._with_unasked_rows(
                nodes[node_id], result, {**results, **found})
            self.context.hold_answers(found[node_id].outputs)
        return found

    def _keep_kv(self) -> bool:
        last = max(index for index, node in enumerate(self.nodes)
                   if node.backend is not None)
        return self.nodes[last].keep_kv

    def _decoder(self, operators, num_anchors):
        limits = [limit for operator in operators for limit in operator.answer_limits]
        if not limits:
            return None
        expected_tokens = [expected for operator in operators
                           if operator.answer_limits
                           for expected in operator.expected_answer_tokens]
        decoder = map_decoder(self.query, limits, num_anchors, expected_tokens)
        for operator in operators:
            if operator.answer_limits:
                operator.decoder = decoder
                for q, node in enumerate(operator.nodes):
                    stop = answer_stop(node, region_hint())
                    if stop is not None:
                        decoder.answer_stops[operator.first + q] = stop
        return decoder

    def _on_answers(self, anchor, stage, start, end, answers) -> None:
        routes = self._routes
        index = routes.owner[stage]
        operator = routes.operators[index]
        if operator.answered(anchor, stage - routes.slices[index][0], start, end,
                             answers) and operator not in self._answered:
            self._answered.append(operator)

    def _on_chunk(self, transitions) -> None:
        routes, answers = self._routes, self.executor.sched.answers
        touched, self._answered = self._answered, []
        for anchor, stage, passed in transitions:
            index = routes.owner[stage]
            low, high = routes.slices[index]
            if passed and low <= self.executor.sched.stage_of(anchor) < high:
                continue
            operator = routes.operators[index]
            operator.settle(anchor, passed, answers[stage].get(anchor, []))
            if operator not in touched:
                touched.append(operator)
            if passed and index + 1 < len(routes.operators):
                routes.operators[index + 1].push([anchor])
        for operator in touched:
            self.send_finished(operator)


class HintGate:
    answer_dependencies = ()

    def gate(self, key):
        return Stage.DROP if hinted(key) else None

    def decide(self, keys) -> list:
        return [key for key in keys if not hinted(key)]


class _Routes:
    def __init__(self, operators):
        self.operators = operators
        self.slices = stage_slices(operators)
        self.owner = [index for index, (low, high) in enumerate(self.slices)
                      for _ in range(low, high)]


def region_of(model, context) -> RegionExecution:
    region = context.state.get("region")
    if region is None or region.model is not model:
        region = context.state["region"] = RegionExecution(model, context)
    return region
