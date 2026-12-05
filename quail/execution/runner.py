"""Generic execution for typed physical graphs."""

from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Protocol

from quail.common.pairs import columns_key
from quail.execution.deduplicate import MODEL_NODES, deduplicate
from quail.execution.finished import renumbered, report_outputs
from quail.execution.metrics import NodeMetrics, NodeResult, RunResult
from quail.execution.precondition import (
    is_preconditioned,
    preconditioned,
    present_join_inputs,
    reads_null_documents,
)
from quail.execution.rows import Rows
from quail.physical import (
    AiClassify,
    AiExtract,
    AiFilter,
    AiMap,
    AiSaeFeatures,
    ExecutionLocation,
    PhysicalGraph,
    PhysicalNode,
    PortRef,
)


class NodeRuntime(Protocol):
    """Runtime implementation for one physical node type."""

    def execute(
        self,
        node: PhysicalNode,
        inputs: Mapping[str, Any],
        context: "ExecutionContext",
    ) -> NodeResult: ...


class ExecutionObserver(Protocol):
    """Observe node results without changing plan values."""

    name: str

    def after_node(self, node: PhysicalNode, result: NodeResult) -> None: ...

    def report(self) -> Mapping[str, Any]: ...


@dataclass
class ExecutionContext:
    """State shared while one physical graph runs."""

    runtimes: Mapping[str, NodeRuntime]
    model_execution: Any = None
    sources: Mapping[str, Any] = field(default_factory=dict)
    model_result: Callable[
        [PhysicalNode, NodeResult, "ExecutionContext"], None,
    ] | None = None
    state: dict[str, Any] = field(default_factory=dict)
    observers: tuple[ExecutionObserver, ...] = ()
    functions: Mapping[str, Callable[..., Any]] = field(default_factory=dict)
    run_pipeline: Callable[..., Mapping[str, "NodeResult"]] | None = None
    deduplicate: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

def _check_ports(node, result) -> None:
    expected = {output.name for output in node.outputs}
    missing = expected - set(result.outputs)
    extra = set(result.outputs) - expected
    if missing or extra:
        raise ValueError(
            f"runtime {node.runtime_key!r} returned wrong ports "
            f"for {node.node_id!r}; "
            f"missing={sorted(missing)}, extra={sorted(extra)}")


def _answers(values: Mapping[tuple[str, str], Any]) -> dict[str, Rows]:
    """Return the rows that hold each value column of the outputs so far.

    A precondition reads an earlier node's answer from those rows, by document
    id, instead of from a copy every node between them carries.
    """
    found = {}
    for value in values.values():
        if isinstance(value, Rows):
            for name in value.column_names:
                found[name] = value
    return found


class GenericRunner:
    """Graph runner that executes operators after their inputs are ready.

    Compatible graph paths run together once their external inputs are ready.
    Each document advances through the path while its KV remains resident.
    """

    def run(
        self,
        graph: PhysicalGraph,
        context: ExecutionContext,
        initial_outputs: Mapping[PortRef, Any] | None = None,
        initial_metrics: Mapping[str, NodeMetrics] | None = None,
    ) -> RunResult:
        graph.validate(runtime_keys=set(context.runtimes))
        values: dict[tuple[str, str], Any] = {
            (ref.node_id, ref.port): value
            for ref, value in (initial_outputs or {}).items()
        }
        node_results: dict[str, NodeResult] = {}

        def record(node, result, started=None):
            if started is not None and result.metrics.wall_s == 0.0:
                result = replace(result, metrics=replace(
                    result.metrics, wall_s=time.perf_counter() - started))
            _check_ports(node, result)
            for port, value in result.outputs.items():
                values[(node.node_id, port)] = value
            node_results[node.node_id] = result
            for observer in context.observers:
                observer.after_node(node, result)
            report_outputs(node, result)

        completed = tuple(dict.fromkeys(ref.node_id for ref in (initial_outputs or ())))
        pipelines = graph.pipelines(completed) if context.run_pipeline else {}
        for pipeline in list(pipelines.values()):
            if len(pipeline) > 1 and (any(
                    reads_null_documents(member, context) for member in pipeline)
                    or not _gates_preconditions(pipeline, graph, context)):
                for member in pipeline:
                    if isinstance(member, MODEL_NODES):
                        pipelines[member.node_id] = (member,)
                    else:
                        pipelines.pop(member.node_id, None)
        ordered = graph.topological_nodes()
        late = _without_early_stops(ordered, pipelines)
        ordered = [late.get(node.node_id, node) for node in ordered]
        pipelines = {
            node_id: tuple(late.get(member.node_id, member) for member in pipeline)
            for node_id, pipeline in pipelines.items()}
        for node in ordered:
            pipeline = pipelines.get(node.node_id)
            if pipeline is not None:
                if node is not pipeline[-1]:
                    continue
                inside = {member.node_id for member in pipeline}
                inputs = {
                    member.node_id: {
                        port.name: values[(port.source.node_id,
                                           port.source.port)]
                        for port in member.inputs
                        if port.source.node_id not in inside}
                    for member in pipeline}
                for member in pipeline:
                    inputs[member.node_id] = present_join_inputs(
                        member, inputs[member.node_id], context)
                gated = len(pipeline) > 1 and any(
                    is_preconditioned(member) for member in pipeline)
                precondition = None if gated else preconditioned(
                    node,
                    inputs[node.node_id],
                    context,
                    runtime_answers=True,
                    answers=_answers(values),
                )
                if precondition is not None:
                    inputs[node.node_id] = precondition.inputs(inputs[node.node_id])
                deduplicated = None if gated else deduplicate(
                    graph, pipeline, inputs, context)
                started = time.perf_counter()
                with _renumbered(precondition, deduplicated):
                    results = context.run_pipeline(
                        pipeline,
                        inputs if deduplicated is None else deduplicated.inputs,
                        context)
                if deduplicated is not None:
                    results = deduplicated.expanded(results)
                if precondition is not None:
                    expanded = precondition.expanded(results[node.node_id])
                    results = {**results, node.node_id: expanded}
                if gated:
                    results = _with_unasked_rows(pipeline, inputs, results, values,
                                                 context)
                for index, member in enumerate(pipeline):
                    record(member, results[member.node_id],
                           started if index == 0 else None)
                continue
            supplied = {
                output.name: values[(node.node_id, output.name)]
                for output in node.outputs
                if (node.node_id, output.name) in values
            }
            if supplied:
                expected = {output.name for output in node.outputs}
                if set(supplied) != expected:
                    raise ValueError(
                        f"initial outputs for {node.node_id!r} are partial"
                    )
                result = NodeResult(
                    supplied,
                    (initial_metrics or {}).get(node.node_id, NodeMetrics()),
                )
            else:
                inputs = {
                    input_port.name: values[
                        (input_port.source.node_id, input_port.source.port)
                    ]
                    for input_port in node.inputs
                }
                inputs = present_join_inputs(node, inputs, context)
                precondition = preconditioned(
                    node, inputs, context, answers=_answers(values))
                if precondition is not None:
                    inputs = precondition.inputs(inputs)
                deduplicated = deduplicate(
                    graph, (node,), {node.node_id: inputs}, context)
                started = time.perf_counter()
                with _renumbered(precondition, deduplicated):
                    result = context.runtimes[node.runtime_key].execute(
                        node,
                        inputs if deduplicated is None
                        else deduplicated.inputs[node.node_id],
                        context)
                if deduplicated is not None:
                    result = deduplicated.expanded(
                        {node.node_id: result})[node.node_id]
                if precondition is not None:
                    result = precondition.expanded(result)
                record(node, result, started)
                continue
            record(node, result)

        root = (graph.root.node_id, graph.root.port)
        metrics = NodeMetrics()
        for node in graph.topological_nodes():
            metrics = metrics + node_results[node.node_id].metrics
        return RunResult(values[root], node_results, metrics)


def _answer_columns(node) -> tuple[str, ...]:
    """The answer columns a model node computes that a later precondition can read."""
    if isinstance(node, AiFilter):
        return () if node.answer is None else (node.answer,)
    if isinstance(node, (AiClassify, AiExtract, AiMap, AiSaeFeatures)):
        return tuple(node.spec.output_columns[len(node.spec.aliases):])
    return ()


def _gates_preconditions(pipeline, graph, context) -> bool:
    """Whether a pipeline asks each preconditioned member only where it holds.

    The model must not ask a pass group's questions together, each
    column a precondition or alternative reads must be its table's or an
    earlier member's answer, and every term of a member's OR must run in
    the pipeline.
    """
    if not any(is_preconditioned(member) for member in pipeline):
        return True
    if not context.model_execution.gates_preconditions:
        return False
    inside = {member.node_id for member in pipeline}
    elsewhere = {getattr(node, "disjunction", None) for node in graph.nodes
                 if node.node_id not in inside}
    answered = set()
    for member in pipeline:
        disjunction = getattr(member, "disjunction", None)
        if disjunction is not None and disjunction in elsewhere:
            return False
        conditions = [condition for condition in (
            getattr(member, "precondition", None),
            getattr(member, "alternative", None)) if condition is not None]
        if conditions:
            alias = (member.alias if isinstance(member, AiFilter)
                     else member.spec.aliases[0])
            columns = context.sources.get(columns_key(alias))
            held = answered | set(() if columns is None else columns.column_names)
            if any(reference.column not in held for condition in conditions
                   for reference in condition.references):
                return False
        answered.update(_answer_columns(member))
    return True


def _with_unasked_rows(pipeline, inputs, results, values, context) -> dict:
    """Give each preconditioned member's unasked rows a NULL answer, in order.

    A member reads the rows of the members before it, so each precondition
    is evaluated over the rows its member read.
    """
    results = dict(results)
    for member in pipeline:
        if not is_preconditioned(member):
            continue
        read = {port.name: (results[port.source.node_id].outputs[port.source.port]
                            if port.source.node_id in results
                            else inputs[member.node_id][port.name])
                for port in member.inputs}
        answers = _answers({**values, **{
            (node_id, port): value for node_id, result in results.items()
            for port, value in result.outputs.items()}})
        precondition = preconditioned(member, read, context, runtime_answers=True,
                                      answers=answers)
        results[member.node_id] = precondition.expanded(results[member.node_id])
    return results


def _without_early_stops(ordered, pipelines) -> dict:
    """Return node id -> a filter without its stop key, where it would stop too soon.

    A key stops once a document passes the last filter that carries the
    key. A filter before it stops the key at the same point only when
    the two run in one pipeline, which counts the documents that pass
    its last filter.
    """
    last = {node.alias: node.node_id for node in ordered
            if isinstance(node, AiFilter) and node.stop_key}
    return {
        node.node_id: node.replace(stop_key=())
        for node in ordered
        if isinstance(node, AiFilter) and node.stop_key
        and last[node.alias] != node.node_id
        and last[node.alias] not in {
            member.node_id for member in pipelines.get(node.node_id, ())}}


def _renumbered(precondition, deduplicated):
    """Report a node's rows over the region's rows while it runs.

    A precondition keeps the region's ids, so the rows a node finishes go on at
    once, unless its result adds rows the node never reported. A
    deduplicated node's rows go to every copy of their key documents.
    Any other report waits for the node's expanded result.
    """
    if precondition is not None and not precondition.reports_as_run():
        return renumbered()
    if deduplicated is not None:
        return renumbered(deduplicated.reported)
    return nullcontext()


def compute_subgraph(graph: PhysicalGraph) -> PhysicalGraph:
    """Return model nodes and the input nodes they read."""
    by_id = {node.node_id: node for node in graph.nodes}
    selected = {
        node.node_id for node in graph.nodes
        if node.location is ExecutionLocation.GPU_EXECUTOR
        or node.backend is not None
    }

    def include_inputs(node_id: str) -> None:
        for input_port in by_id[node_id].inputs:
            source_id = input_port.source.node_id
            if source_id not in selected:
                selected.add(source_id)
                include_inputs(source_id)

    for node_id in tuple(selected):
        include_inputs(node_id)
    nodes = tuple(
        node for node in graph.topological_nodes()
        if node.node_id in selected
    )
    if not nodes:
        raise ValueError("physical graph has no compute operation")
    root_node = nodes[-1]
    return PhysicalGraph(
        nodes,
        PortRef(root_node.node_id, root_node.outputs[0].name),
    )
