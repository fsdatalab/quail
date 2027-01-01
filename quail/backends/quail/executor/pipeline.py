"""Run a chain's steps under set attention, as passes.

Under set attention every forward-pass sequence is one pass: a state,
then the questions asked of it. A chain's GPU steps are pass groups
(PackSetPasses), joins, and classifications of a join's pairs; each
asks its passes in a GPU loop of its own once the step before it has
answered, since a step asks only the rows the steps before it kept.
"""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from quail.backends.quail.executor.operators.filter import (
    filter_result,
    filter_stop_groups,
)
from quail.backends.quail.executor.operators.join import set_joins, upstream_join
from quail.backends.quail.executor.operators.set_classify import (
    SetLabels,
    classify_result,
    joined_labels,
    score_result,
)
from quail.backends.quail.executor.operators.set_extract import (
    SetReads,
    found_reads,
    read_result,
    read_texts,
)
from quail.backends.quail.executor.pass_groups import PassGroup, node_question
from quail.backends.quail.executor.region import pipeline_ids, pipeline_rows
from quail.common.tokens import DocumentPrefixes
from quail.execution.finished import report_outputs
from quail.execution.ids import id_positions
from quail.execution.metrics import NodeResult
from quail.execution.precondition import is_preconditioned, may_ask, preconditioned
from quail.execution.rows import Rows
from quail.execution.runtimes.filter import FilterRuntime
from quail.physical import (
    AiClassify,
    AiExtract,
    AiFilter,
    AiJoin,
    AiScore,
    Filter,
    ValueType,
)


def _kind(node) -> str:
    """The kind of step a node is in a set-attention pipeline."""
    if isinstance(node, AiFilter):
        return "filter"
    if isinstance(node, AiClassify):
        return "label" if node.spec.partner is None else "joined"
    if isinstance(node, AiExtract):
        return "extract"
    if isinstance(node, AiScore):
        return "score"
    if isinstance(node, AiJoin):
        return "join"
    if isinstance(node, Filter) and len(node.aliases) == 1:
        return "condition"
    raise ValueError(f"a set-attention pipeline does not run {node.type_name!r}")


def _node_inputs(node, results, inputs) -> dict:
    """A node's input values: from the pipeline's results, else from outside it."""
    return {port.name: (results[port.source.node_id].outputs[port.source.port]
                        if port.source.node_id in results
                        else inputs[node.node_id][port.name])
            for port in node.inputs}


PACKED = ("filter", "score", "label", "extract")


def _positions(ids, chosen) -> np.ndarray:
    """The positions in ids of the chosen document ids."""
    order = np.argsort(ids, kind="stable")
    return np.sort(order[np.searchsorted(ids[order], chosen)])


def _join_run(nodes, index) -> list:
    """The consecutive joins starting at nodes[index]."""
    run = []
    for node in nodes[index:]:
        if _kind(node) != "join":
            break
        run.append(node)
    return run


def set_steps(state, nodes, ids, prefixes, ask, *, texts=None, inputs=None,
              context=None, report=True):
    """Run a pipeline's steps under set attention, in order.

    The operators of one pass group (PackSetPasses) are asked in one
    pass per document when the pipeline reaches the group's first
    operator. Each step then reads its answers for the rows still kept:
    a filter keeps the rows it passes, a condition the rows it accepts,
    and a score, a classification, or an extraction answers every kept
    row. Each node's rows are reported as soon as its result is built.
    A question asked of a row that a filter of the same group removes is
    answered and then dropped, so packing decides which rows each step
    reads the same way as running the steps apart. The answers can
    differ: d1 lets the state read a lone question but not the questions
    of a packed pass. A join's anchors are the rows kept so far, and the
    classifications of its pairs follow it.

    In a pipeline of several nodes, a group asks only the rows some
    member's precondition may accept, and each member reads its answers
    only for the rows its precondition accepts, once the steps before it
    have answered. Its result holds every other row it keeps, with a
    NULL answer.

    Args:
        state: The query's execution state.
        nodes: The pipeline's nodes, in order.
        ids: The document ids the pipeline reads.
        prefixes: Per position in ids, the prompt head and document tokens.
        ask: What asks the model: group(pass group, kept positions),
            joins(nodes, anchor ids), and joined(node, join), returning
            GroupAnswers, the JoinOperator, or the NodeResult.
        texts: The table's texts by document id, for extractions.
        inputs: Per node id, its input values from outside the pipeline.
        context: The execution context, for conditions and joins.
        report: Whether to hold answers and report outputs as each node finishes.

    Returns:
        Node id -> NodeResult.
    """
    ids = np.asarray(ids, dtype=np.int64)
    alias = nodes[0].document_aliases[0]
    kept = np.arange(len(ids))
    results, groups, join, inputs = {}, {}, None, inputs or {}
    model_spec = state.loaded_model.model_spec
    gated = context is not None and len(nodes) > 1
    for index, node in enumerate(nodes):
        kind = _kind(node)
        if kind in PACKED:
            if node.pass_group not in groups:
                members = [member for member in nodes if _kind(member) in PACKED
                           and member.pass_group == node.pass_group]
                may = kept[_may_ask(members, alias, ids[kept], context)
                           ] if gated else kept
                group = ask.group(node.pass_group, may)
                groups[node.pass_group] = (members, group, may[group.positions])
            members, group, answered = groups[node.pass_group]
            found = preconditioned(node, _node_inputs(node, results, inputs),
                                   context) if gated else None
            reads = kept if found is None else np.intersect1d(kept, _positions(
                ids, id_positions(found.rows.ids[alias].filter(
                    pc.fill_null(found.asked, False)))))
            at = np.searchsorted(answered, reads)
            hit = at < len(answered)
            hit[hit] = answered[at[hit]] == reads[hit]
            asked, values = reads[hit], group.answers[members.index(node)][at[hit]]
            lead = node is members[0]
            cost = dict(tokens=group.tokens if lead else 0,
                        gpu_s=group.gpu_s if lead else 0.0,
                        chunks=group.chunks if lead else 0)
            if kind == "filter":
                passed = (values > 0) != node.negated
                priors = () if node.answer is None else [
                    value for port, value in zip(
                        node.inputs, _node_inputs(node, results, inputs).values())
                    if port.value_type is ValueType.ROWS]
                results[node.node_id] = filter_result(
                    node, passed, cost["tokens"], ids[asked],
                    gpu_s=cost["gpu_s"], chunks=cost["chunks"], priors=priors)
                kept = _settled(
                    node, found, results, ids,
                    asked if node.answer is not None else asked[passed],
                    context, report=report)
                continue
            suffix_tokens = group.suffix_tokens[members.index(node)]
            priors = [] if kind == "extract" else [
                value for port, value in zip(
                    node.inputs, _node_inputs(node, results, inputs).values())
                if port.value_type is ValueType.ROWS]
            if kind == "score":
                results[node.node_id] = score_result(node, ids[asked], values,
                                                     priors, cost, suffix_tokens)
            elif kind == "label":
                labels = SetLabels(
                    np.asarray(node.spec.labels, dtype=object)[values.argmax(-1)],
                    values, suffix_tokens=suffix_tokens, **cost)
                results[node.node_id] = classify_result(node, ids[asked], labels,
                                                        priors)
            else:
                if texts is None:
                    raise ValueError(f"AI.EXTRACT reads the text of {alias!r}, "
                                     f"which was not loaded")
                read, keep = found_reads(values, model_spec.read_found)
                answers, characters = read_texts(
                    values, keep, [prefixes[int(p)] for p in asked],
                    [texts[int(ids[p])] for p in asked],
                    len(node.spec.prompt_token_parts[0]),
                    state.loaded_model.tokenizer.token_bytes())
                results[node.node_id] = read_result(node, ids[asked], SetReads(
                    answers, characters, list(read), suffix_tokens=suffix_tokens,
                    **cost))
            kept = _settled(node, found, results, ids, asked, context,
                            report=report)
            continue
        if kind == "condition":
            results[node.node_id] = FilterRuntime().execute(
                node, _node_inputs(node, results, inputs), context)
            if report:
                report_outputs(node, results[node.node_id])
        elif kind == "join":
            if index and _kind(nodes[index - 1]) == "join":
                continue
            run = _join_run(nodes, index)
            join = ask.joins(run, ids[kept])
            for member in run:
                results[member.node_id] = join.results()[member.node_id]
                if report:
                    report_outputs(member, results[member.node_id])
            node = run[-1]
        else:
            results[node.node_id] = ask.joined(node, join)
            if report:
                report_outputs(node, results[node.node_id])
            continue
        rows = results[node.node_id].outputs.get(f"rows:{alias}")
        if rows is not None:
            kept = _positions(ids, id_positions(rows.ids[alias]))
    return results


def _may_ask(members, alias: str, documents, context) -> np.ndarray:
    """Whether some member of a pass group may ask about each document."""
    rows = Rows({alias: pa.array(documents, pa.int32())})
    may = np.zeros(len(documents), bool)
    for member in members:
        may |= may_ask(member, rows, context).to_numpy(zero_copy_only=False)
    return may


def _settled(node, found, results, ids, kept, context, *, report=True) -> np.ndarray:
    """Finish a packed node's result; return the positions the node keeps.

    Args:
        node: The node.
        found: Its Preconditioned, or None for a node that asks every row.
        results: Node id -> NodeResult; the node's is over the rows asked.
        ids: The document ids the pipeline reads.
        kept: The positions the node keeps of the rows it asked.
        context: The execution context, or None.
        report: Whether to hold answers and report outputs immediately.
    """
    if found is not None:
        results[node.node_id] = found.expanded(results[node.node_id])
        alias = node.document_aliases[0]
        rows = results[node.node_id].outputs[f"rows:{alias}"]
        kept = _positions(ids, id_positions(rows.ids[alias]))
    if report:
        if context is not None:
            context.hold_answers(results[node.node_id].outputs)
        report_outputs(node, results[node.node_id])
    return kept


class _WindowAsk:
    """Shift SetChain pass groups onto a document window with remaining LIMIT."""

    def __init__(self, chain, offset, limit):
        self.chain = chain
        self.offset = offset
        self.limit = limit

    def group(self, pass_group, kept):
        group = self.chain.groups[pass_group]
        prefixes = [self.chain.prefixes[self.offset + int(p)] for p in kept]
        if group is not self.chain.ending:
            return group.ask(prefixes)
        return group.ask(prefixes, limit=self.limit,
                         num_key_survivors=self.chain.num_key_survivors)


def _merge_window_results(nodes, parts, context):
    """Concatenate windowed NodeResults per node and publish once."""
    merged = {}
    for node in nodes:
        node_parts = [part[node.node_id] for part in parts]
        outputs = {}
        for port in node_parts[0].outputs:
            values = [item.outputs[port] for item in node_parts]
            outputs[port] = (Rows.concat(values) if isinstance(values[0], Rows)
                             else pa.concat_tables(values))
        metrics = node_parts[0].metrics
        for item in node_parts[1:]:
            metrics = metrics + item.metrics
        result = NodeResult(outputs, metrics)
        merged[node.node_id] = result
        if context is not None:
            context.hold_answers(outputs)
        report_outputs(node, result)
    return merged


class SetChain:
    """A chain under set attention: each step's passes in a GPU loop of its own.

    Each step reports its nodes' rows as it finishes.

    Args:
        state: The query's execution state.
        nodes: The chain's nodes, in order.
        inputs: Per node id, its input values from outside the chain.
        context: The execution context.
    """

    def __init__(self, state, nodes, inputs, context):
        self.state = state
        self.nodes = tuple(nodes)
        self.inputs = inputs
        self.context = context
        first = nodes[0]
        alias = first.document_aliases[0]
        self.ids = pipeline_ids(first, inputs)
        head = next((node.document_head for node in nodes
                     if _kind(node) in PACKED), ())
        self.prefixes = DocumentPrefixes(head, context.state["documents"][alias],
                                         self.ids)
        self.texts = context.state.get("texts", {}).get(alias)
        self.groups = {}
        for node in nodes:
            if _kind(node) in PACKED and node.pass_group not in self.groups:
                members = [member for member in nodes if _kind(member) in PACKED
                           and member.pass_group == node.pass_group]
                if state.loaded_model.model_spec.is_decider:
                    from quail.backends.quail.executor.decider import DeciderGroup

                    self.groups[node.pass_group] = DeciderGroup(state, members)
                else:
                    self.groups[node.pass_group] = PassGroup(
                        state, [node_question(member) for member in members],
                        self.prefixes, f"pass group ({len(members)} questions)")
        last = self.nodes[-1]
        ending = (self.groups.get(last.pass_group) if _kind(last) in PACKED
                  else None)
        gated = ending is not None and len(nodes) > 1 and any(
            is_preconditioned(node) for node in nodes
            if _kind(node) in PACKED and node.pass_group == last.pass_group)
        self.ending = (
            ending
            if ending is not None
            and (not isinstance(ending, PassGroup) or len(ending.passes) == 1)
            and not gated
            else None
        )
        first_filter = next(
            (node for node in nodes
             if isinstance(node, AiFilter) and node.answer is None),
            None,
        )
        self.stop_groups = (None if first_filter is None or self.ending is None
                            else filter_stop_groups(
                                context.state, first_filter,
                                pipeline_rows(first, inputs)
                                if first_filter is first else self.ids))
        self.num_key_survivors = (1 if first_filter is None
                                  else first_filter.num_key_survivors)

    def group(self, pass_group, kept):
        """Ask a pass group of the kept documents; return its GroupAnswers."""
        group = self.groups[pass_group]
        prefixes = [self.prefixes[int(p)] for p in kept]
        if group is not self.ending:
            return group.ask(prefixes)
        return group.ask(prefixes, None if self.stop_groups is None
                         else [self.stop_groups[int(p)] for p in kept],
                         limit=self.context.state.get("filter_limit"),
                         num_key_survivors=self.num_key_survivors)

    def joins(self, nodes, anchor_ids):
        """Ask a group of joins of the anchors; return their JoinOperator."""
        join = upstream_join(self.state, nodes, anchor_ids, (), self.inputs,
                             self.context)
        set_joins(self.state, join)
        return join

    def joined(self, node, join):
        """Classify a join's kept pairs; return the NodeResult."""
        return joined_labels(self.state, node, join)

    def _window_inputs(self, offset, end):
        indices = np.arange(offset, end)
        total = len(self.ids)
        return {
            node_id: {
                port: (value.take(indices)
                       if isinstance(value, Rows) and len(value) == total
                       else value)
                for port, value in ports.items()
            }
            for node_id, ports in self.inputs.items()
        }

    def execute(self) -> dict:
        """Run the chain's steps; return node id -> NodeResult."""
        limit = self.context.state.get("filter_limit")
        if (limit is not None and limit > 0
                and self.state.loaded_model.model_spec.is_decider
                and len(self.groups) > 1 and self.stop_groups is None
                and all(_kind(node) != "join" and not is_preconditioned(node)
                        for node in self.nodes)):
            window = max(limit * 4, 32)
            total = len(self.ids)
            if total > window:
                alias = self.nodes[0].document_aliases[0]
                last_id = self.nodes[-1].node_id
                offset, found, parts = 0, 0, []
                while offset < total and found < limit:
                    end = min(total, offset + window)
                    part = set_steps(
                        self.state, self.nodes, self.ids[offset:end],
                        [self.prefixes[i] for i in range(offset, end)],
                        _WindowAsk(self, offset, limit - found),
                        texts=self.texts, inputs=self._window_inputs(offset, end),
                        context=self.context, report=False)
                    parts.append(part)
                    rows = part[last_id].outputs.get(f"rows:{alias}")
                    found += len(rows) if rows is not None else 0
                    offset = end
                    window = min(total - offset, window * 2) if offset < total else 0
                return _merge_window_results(self.nodes, parts, self.context)
        return set_steps(self.state, self.nodes, self.ids, self.prefixes, self,
                         texts=self.texts, inputs=self.inputs,
                         context=self.context)
