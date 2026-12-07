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
    return {port.name: (results[port.source.node_id].outputs[port.source.port]
                        if port.source.node_id in results
                        else inputs[node.node_id][port.name])
            for port in node.inputs}


PACKED = ("filter", "score", "label", "extract")


def _positions(ids, chosen) -> np.ndarray:
    order = np.argsort(ids, kind="stable")
    return np.sort(order[np.searchsorted(ids[order], chosen)])


def _join_run(nodes, index) -> list:
    run = []
    for node in nodes[index:]:
        if _kind(node) != "join":
            break
        run.append(node)
    return run


def set_steps(state, nodes, ids, prefixes, ask, *, texts=None, inputs=None,
              context=None):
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
                passed = values > 0
                results[node.node_id] = filter_result(
                    node, dict(enumerate([int(bit)] for bit in passed)),
                    cost["tokens"], ids[asked], gpu_s=cost["gpu_s"],
                    chunks=cost["chunks"])
                kept = _settled(node, found, results, ids, asked[passed], context)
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
            kept = _settled(node, found, results, ids, asked, context)
            continue
        if kind == "condition":
            results[node.node_id] = FilterRuntime().execute(
                node, _node_inputs(node, results, inputs), context)
        elif kind == "join":
            if index and _kind(nodes[index - 1]) == "join":
                continue
            run = _join_run(nodes, index)
            join = ask.joins(run, ids[kept])
            for member in run:
                results[member.node_id] = join.results()[member.node_id]
                report_outputs(member, results[member.node_id])
            node = run[-1]
        else:
            results[node.node_id] = ask.joined(node, join)
            report_outputs(node, results[node.node_id])
            continue
        rows = results[node.node_id].outputs.get(f"rows:{alias}")
        if rows is not None:
            kept = _positions(ids, id_positions(rows.ids[alias]))
    return results


def _may_ask(members, alias: str, documents, context) -> np.ndarray:
    rows = Rows({alias: pa.array(documents, pa.int32())})
    may = np.zeros(len(documents), bool)
    for member in members:
        may |= may_ask(member, rows, context).to_numpy(zero_copy_only=False)
    return may


def _settled(node, found, results, ids, kept, context) -> np.ndarray:
    if found is not None:
        results[node.node_id] = found.expanded(results[node.node_id])
        alias = node.document_aliases[0]
        rows = results[node.node_id].outputs[f"rows:{alias}"]
        kept = _positions(ids, id_positions(rows.ids[alias]))
    if context is not None:
        context.hold_answers(results[node.node_id].outputs)
    report_outputs(node, results[node.node_id])
    return kept


class SetChain:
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
                self.groups[node.pass_group] = PassGroup(
                    state, [node_question(member) for member in members],
                    self.prefixes, f"pass group ({len(members)} questions)")
        last = self.nodes[-1]
        ending = (self.groups.get(last.pass_group) if _kind(last) in PACKED
                  else None)
        gated = len(nodes) > 1 and any(
            is_preconditioned(node) for node in nodes
            if _kind(node) in PACKED and node.pass_group == last.pass_group)
        self.ending = (ending if ending and len(ending.passes) == 1 and not gated
                       else None)
        first_filter = next((node for node in nodes if isinstance(node, AiFilter)),
                            None)
        self.stop_groups = (None if first_filter is None or self.ending is None
                            else filter_stop_groups(
                                context.state, first_filter,
                                pipeline_rows(first, inputs)
                                if first_filter is first else self.ids))
        self.num_key_survivors = (1 if first_filter is None
                                  else first_filter.num_key_survivors)

    def group(self, pass_group, kept):
        group = self.groups[pass_group]
        prefixes = [self.prefixes[int(p)] for p in kept]
        if group is not self.ending:
            return group.ask(prefixes)
        return group.ask(prefixes, None if self.stop_groups is None
                         else [self.stop_groups[int(p)] for p in kept],
                         limit=self.context.state.get("filter_limit"),
                         num_key_survivors=self.num_key_survivors)

    def joins(self, nodes, anchor_ids):
        join = upstream_join(self.state, nodes, anchor_ids, (), self.inputs,
                             self.context)
        set_joins(self.state, join)
        return join

    def joined(self, node, join):
        return joined_labels(self.state, node, join)

    def execute(self) -> dict:
        return set_steps(self.state, self.nodes, self.ids, self.prefixes, self,
                         texts=self.texts, inputs=self.inputs,
                         context=self.context)
