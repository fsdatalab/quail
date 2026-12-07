from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from quail.backends.quail.executor.model_loading import full_output_head
from quail.backends.quail.executor.operators.join import (
    JoinQuestions,
    join_passes,
)
from quail.backends.quail.executor.pass_groups import (
    option_columns,
    option_probabilities,
)
from quail.backends.quail.executor.readout import AsyncPassReadout
from quail.backends.quail.executor.set_passes import own_stage, run_passes
from quail.backends.quail.reranker import (
    classify_outputs,
    probability_column,
    score_rows,
    scored_batch,
)
from quail.common.expressions import PROBABILITIES_SUFFIX
from quail.execution.metrics import NodeMetrics, NodeResult
from quail.progress import answer_sink


@dataclass
class SetLabels:
    labels: np.ndarray
    probabilities: np.ndarray
    tokens: int = 0
    gpu_s: float = 0.0
    chunks: int = 0
    suffix_tokens: int = 0


def labeled_result(node, rows, values, priors=(), value_type=None,
                   probabilities=None, **metrics) -> NodeResult:
    spec = node.spec
    scored = score_rows(rows, spec.aliases, spec.name, values, value_type)
    if probabilities is not None:
        scored = scored.with_column(spec.name + PROBABILITIES_SUFFIX,
                                    probability_column(spec.labels, probabilities))
    for prior in priors:
        scored = scored.joined(prior, spec.aliases[0])
    sink = answer_sink()
    if sink is not None and len(rows):
        sink(scored_batch(node, rows, values))
    metrics["extension"] = {"output": spec.name, "aliases": list(spec.aliases),
                            **metrics.get("extension", {})}
    return NodeResult(classify_outputs(node, scored), NodeMetrics(**metrics))


def classify_result(node, ids, labels: SetLabels, priors) -> NodeResult:
    spec = node.spec
    labeled = [index for index, label in enumerate(labels.labels)
               if label is not None]
    return labeled_result(
        node, np.asarray([[ids[index]] for index in labeled],
                         dtype=np.int32).reshape(-1, 1),
        [labels.labels[index] for index in labeled], priors, pa.string(),
        labels.probabilities[labeled] if spec.probabilities else None,
        input_rows=len(ids), output_rows=len(labeled),
        evaluated_documents=len(labeled), fresh_tokens=labels.tokens,
        gpu_s=labels.gpu_s, chunks=labels.chunks,
        extension={"input_rows": len(ids), "suffix_tokens": labels.suffix_tokens})


def score_result(node, ids, scores, priors, cost, suffix_tokens) -> NodeResult:
    return labeled_result(
        node, np.asarray(ids, dtype=np.int32).reshape(-1, 1), scores, priors,
        input_rows=len(ids), output_rows=len(ids), evaluated_documents=len(ids),
        fresh_tokens=cost["tokens"], gpu_s=cost["gpu_s"], chunks=cost["chunks"],
        extension={"input_rows": len(ids), "suffix_tokens": suffix_tokens})


def joined_labels(state, node, join) -> NodeResult:
    spec = node.spec
    (join_node,) = [member for member in join.nodes if node.classifies_join(member)]
    answer = join.results()[join_node.node_id].outputs[
        f"join_answers:{join_node.written_position}"]
    position_of = {int(document): index for index, document in enumerate(join.ids)}
    kept = {}
    for local, row in answer["rows"].items():
        members = (None if answer["anchor_partners"] is None
                   else answer["anchor_partners"][local])
        members = range(len(row)) if members is None else members
        chosen = [int(member) for member, bit in zip(members, row) if bit]
        if chosen:
            kept[position_of[int(answer["anchor_index"][local])]] = chosen
    _, tail = spec.prompt_token_parts
    questions = JoinQuestions(
        partners=(spec.partner,),
        label_token_ids=((spec.partner, spec.join_layout[1]),),
        tail_token_ids=tuple(tail), separator_tokens=spec.separator_tokens,
        frame_token_ids=spec.join_layout[0],
        question_header_token_ids=spec.question_header_token_ids,
        anchor=spec.anchor, document_ends=node.document_ends)
    targets = sorted({token for ids in spec.label_token_ids for token in ids})
    torch = state.torch
    model_spec = state.loaded_model.model_spec
    passes = join_passes(questions, join.inputs["prefixes"], sorted(kept), kept.get,
                         join.inputs["partner_documents"], model_spec.set_size,
                         state.chunk_tokens)
    passes.stages = [0] * len(passes.states)
    readout = AsyncPassReadout(torch, torch.nn.functional,
                               full_output_head(state.loaded_model.model), targets,
                               None)
    label = f"classify {spec.name}"
    run_passes(state, [own_stage(state, readout, label, passes)], passes,
               label=label)
    rows = np.zeros((0, 2), dtype=np.int32)
    values = np.zeros(0, dtype=object)
    if passes.states:
        logits = np.concatenate([np.asarray(value, dtype=np.float64)
                                 for value in passes.values])
        chosen = option_probabilities(
            logits, option_columns(spec.label_token_ids, targets),
            model_spec.answer_temperature).argmax(-1)
        anchors = sorted(kept)
        counts = np.array([len(kept[anchor]) for anchor in anchors])
        tuples = answer["partner_index"]
        partners = np.array([int(tuples[member][0]) for anchor in anchors
                             for member in kept[anchor]], dtype=np.int64)
        rows = np.stack((np.repeat(np.asarray(join.ids, dtype=np.int64)[anchors],
                                   counts), partners), -1).astype(np.int32)
        values = np.asarray(spec.labels, dtype=object)[chosen]
    return labeled_result(
        node, rows, list(values), value_type=pa.string(),
        input_rows=len(rows), output_rows=len(rows),
        evaluated_document_pairs=len(rows), fresh_tokens=passes.tokens,
        gpu_s=passes.gpu_s, chunks=passes.chunks,
        extension={"input_rows": len(rows)})
