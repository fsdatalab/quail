from dataclasses import replace

import numpy as np
import pyarrow as pa
from pyarrow import compute as pc

from quail.backends.quail.executor.model_operator import (
    ColumnOperator,
    SingleNodeOperator,
    join_prior_rows,
    prior_inputs,
)
from quail.backends.quail.executor.readout import AsyncScores
from quail.backends.quail.executor.stages import Stage
from quail.backends.quail.reranker import (
    classify_outputs,
    probability_column,
    score_rows,
    scored_batch,
)
from quail.common.expressions import PROBABILITIES_SUFFIX
from quail.common.pairs import RowGroups
from quail.common.selection import document_positions
from quail.common.tokens import concat_tokens
from quail.execution.finished import (
    finished_rows,
    finished_table,
    hinting,
    keeps,
)
from quail.execution.ids import id_positions
from quail.execution.metrics import NodeMetrics, NodeResult
from quail.execution.result import true_answer_rows
from quail.execution.rows import rows_of
from quail.execution.types import join_answers_table
from quail.physical import ClassifySpec, ValueType
from quail.progress import answer_sink
from quail.specs.base import CANVAS_ENTROPY_NATS, CANVAS_SEED


def _ids(value, alias: str) -> np.ndarray:
    if isinstance(value, pa.Table):
        value = value.column(alias)
    return id_positions(value)


def value_type(spec) -> pa.DataType:
    return pa.string() if isinstance(spec, ClassifySpec) else pa.float64()


def scored_outputs(node, scored, priors) -> dict:
    for alias, prior in priors.items():
        scored = scored.joined(prior, alias)
    if isinstance(node.spec, ClassifySpec):
        return classify_outputs(node, scored.filter(
            pc.is_valid(scored.column(node.spec.name))))
    return {node.rows_port: scored}


def finished_scores(node, rows, values, probabilities=None) -> list:
    if not len(rows) or finished_rows() is None:
        return []
    scored = scored_rows(node, rows, values, probabilities)
    if isinstance(node.spec, ClassifySpec):
        scored = scored.filter(pc.is_valid(scored.column(node.spec.name)))
    return [finished_table(node.node_id, node.rows_port, scored.table())]


def scored_rows(node, rows, values, probabilities=None):
    spec = node.spec
    scored = score_rows(rows, spec.aliases, spec.name, values, value_type(spec))
    if isinstance(spec, ClassifySpec) and spec.probabilities:
        scored = scored.with_column(
            spec.name + PROBABILITIES_SUFFIX, probability_column(
                spec.labels,
                np.full((len(rows), len(spec.labels)), np.nan)
                if probabilities is None else probabilities))
    return scored


def scored_result(node, rows, values, priors, *, fresh_tokens, cached_tokens=0,
                  suffix_tokens=0, borrowed_tokens=0, pack_s=0.0, gpu_s=0.0,
                  chunks=0, probabilities=None) -> NodeResult:
    spec = node.spec
    count = len(rows)
    outputs = scored_outputs(node, scored_rows(node, rows, values, probabilities),
                             priors)
    output = outputs[node.rows_port]
    return NodeResult(outputs, NodeMetrics(
        input_rows=count,
        output_rows=(output.num_rows if isinstance(spec, ClassifySpec) else count),
        evaluated_documents=count if len(spec.aliases) == 1 else 0,
        evaluated_document_pairs=count if len(spec.aliases) == 2 else 0,
        fresh_tokens=fresh_tokens, cached_tokens=cached_tokens,
        gpu_s=gpu_s, chunks=chunks,
        extension={
            "output": spec.name, "aliases": list(spec.aliases),
            "input_rows": len(output),
            "borrowed_prefix_tokens": borrowed_tokens,
            **({"suffix_tokens": suffix_tokens, "pack_s": pack_s}
               if isinstance(spec, ClassifySpec) else {}),
        }))


def score_readout(state) -> AsyncScores:
    if state.score_readout is not None:
        return state.score_readout
    answer_rows = state.answer_rows
    async_scores = state.async_scores
    if async_scores is None or async_scores.rows is not answer_rows:
        async_scores = AsyncScores(
            state.torch, answer_rows,
            state.loaded_model.model_spec.answer_temperature)
        state.async_scores = async_scores
    return async_scores


def _send(node, rows, values) -> None:
    sink = answer_sink()
    if sink is not None and len(rows):
        sink(scored_batch(node, rows, values))


class ScoreOperator(ColumnOperator, SingleNodeOperator):
    @classmethod
    def build(cls, region, nodes, chain):
        node = nodes[0]
        if node.spec is None:
            raise ValueError("AI.SCORE needs a score specification")
        if len(node.spec.aliases) == 1:
            return cls(region, node, chain)
        return PairScoreOperator(region, node, chain)

    def __init__(self, region, node, chain):
        spec = node.spec
        if len(spec.arguments) != 1 or len(spec.prompt_token_parts) != 2:
            raise ValueError("AI.SCORE needs tokenized prompt parts")
        head, tail = spec.prompt_token_parts
        if not tail:
            raise ValueError("AI.SCORE needs a question after the document")
        state = region.query
        self.node = node
        self.ids = region.document_ids()
        self.priors, self.prior_tables = prior_inputs(
            node, chain, region.node_inputs(node))
        self.rows = np.asarray(self.ids, dtype=np.int32).reshape(-1, 1)
        self.scores = np.full(len(self.rows), np.nan, dtype=np.float32)
        self.sent = np.zeros(len(self.rows), dtype=bool)
        self.finished = []
        documents = region.documents[spec.aliases[0]]
        self.document_tokens = len(head) + np.asarray(
            [len(documents[document_id]) for document_id in self.ids],
            dtype=np.int64)
        pipeline = state.loaded_model.pipeline
        question = list(tail)
        self.draw_tokens = 0
        self.extended = 0
        readout = score_readout(state)
        if spec.draws > 1 and pipeline.canvas_ids:
            self._draw(state, question, readout)
            return
        self.read_tokens = len(question)
        scores = self.scores

        def keep(anchor, row):
            scores[anchor] = float(row[0])
            return True

        self.stages = [Stage(suffixes=[question], readout=readout,
                             decide=keep, single=True,
                             label=f"score {spec.name}")]

    def _draw(self, state, question, readout) -> None:
        spec = self.node.spec
        vocab = state.loaded_model.model_spec.vocab
        width = len(state.loaded_model.pipeline.canvas_ids)
        more = spec.draws - 1
        scores, ids = self.scores, self.ids
        position = document_positions(ids)
        first = np.zeros(len(ids), dtype=np.float64)

        def canvas(anchor, draw):
            rng = np.random.default_rng((CANVAS_SEED, int(ids[anchor]), draw))
            return rng.integers(0, vocab, width)

        def settle(anchor, row):
            p = float(row[0])
            first[anchor] = p
            q = min(max(p, 1e-12), 1 - 1e-12)
            if -(q * np.log(q) + (1 - q) * np.log(1 - q)) <= CANVAS_ENTROPY_NATS:
                scores[anchor] = p
            return True

        def average(anchor, row):
            self.extended += 1
            scores[anchor] = (first[anchor] + float(np.sum(row))) / spec.draws
            return True

        self.read_tokens = len(question) + width
        self.draw_tokens = more * self.read_tokens
        self.stages = [
            Stage(suffixes=[question], readout=readout,
                  decide=settle, single=True, label=f"score {spec.name}",
                  canvas=lambda anchor: canvas(anchor, 0), canvas_rows=width),
            Stage(suffixes=[question] * more, readout=readout,
                  decide=average,
                  requests=lambda key: (None if np.isnan(scores[position[key[1]]])
                                        else Stage.SKIP),
                  label=f"score {spec.name} draws",
                  canvas=lambda anchor: np.stack(
                      [canvas(anchor, draw) for draw in range(1, spec.draws)]),
                  canvas_rows=width),
        ]

    def column_values(self, index, positions) -> tuple:
        return (pa.array(self.scores[np.asarray(positions, dtype=np.int64)],
                         pa.float64()),)

    def settle(self, document, survived, row):
        self.finished.append(document)

    def _answered(self) -> np.ndarray:
        return ~np.isnan(self.scores)

    def _question_tokens(self) -> int:
        return (int(self._answered().sum())
                * self.read_tokens
                + self.extended * self.draw_tokens)

    def take_finished(self):
        finished, self.finished = self.finished, []
        positions = sorted({position for position in finished
                            if not self.sent[position]
                            and not np.isnan(self.scores[position])})
        if not positions:
            return []
        self.sent[positions] = True
        rows, values = self.rows[positions], self.scores[positions].tolist()
        _send(self.node, rows, values)
        if self.priors or finished_rows() is None:
            return []
        scored = join_prior_rows(scored_rows(self.node, rows, values),
                                 self.node.spec.aliases[0], (), self.prior_tables)
        return [finished_table(self.node.node_id, self.node.rows_port,
                               scored.table())]

    def read_answers(self, every) -> int:
        rest = np.flatnonzero(~self.sent & self._answered())
        self.sent[rest] = True
        _send(self.node, self.rows[rest], self.scores[rest].tolist())
        return self._question_tokens()

    def result(self, fresh_tokens, gpu_s, chunks, stats) -> NodeResult:
        asked = self._answered()
        total = int(self.document_tokens[asked].sum()) + self._question_tokens()
        found = scored_result(
            self.node, self.rows[asked], self.scores[asked], {},
            fresh_tokens=fresh_tokens,
            cached_tokens=max(0, total - fresh_tokens),
            borrowed_tokens=stats.get("borrowed_tokens", 0),
            pack_s=stats.get("pack_s", 0.0), gpu_s=gpu_s, chunks=chunks)
        port = self.node.rows_port
        rows = join_prior_rows(found.outputs[port], self.node.spec.aliases[0],
                               self.priors, self.prior_tables)
        return NodeResult({port: rows}, found.metrics)


class PairScoreOperator(SingleNodeOperator):
    attention = "tree"

    @classmethod
    def alone(cls, region, operators, table, settings):
        return replace(settings, label=f"score {operators[0].node.spec.name}",
                       limit=None, attention=None)

    def __init__(self, region, node, chain):
        spec = node.spec
        parts = spec.prompt_token_parts
        if len(spec.arguments) != 2 or len(parts) != 3:
            raise ValueError("AI.SCORE needs one prompt argument per document relation")
        state = region.query
        left, right = spec.aliases
        self.node = node
        self.ids = region.document_ids()
        self.position = document_positions(self.ids)
        inputs = region.node_inputs(node)
        self.priors, _ = prior_inputs(node, chain, inputs)
        self.prior_tables = {}
        pairs = None
        for port in node.inputs:
            if port.value_type is ValueType.PAIRS:
                pairs = inputs[port.name]
            elif port.value_type is ValueType.JOIN_ANSWERS:
                pairs = true_answer_rows(join_answers_table(inputs[port.name]))
            elif port.name in inputs and port.source.port.startswith("rows:"):
                alias = port.source.port.split(":", 1)[1]
                self.prior_tables[alias] = rows_of(inputs[port.name], alias)
        self.candidates = np.unique(id_positions(self.prior_tables[right].ids[right]))
        self.allowed = None
        if pairs is not None:
            known = np.isin(_ids(pairs, right), self.candidates)
            self.allowed = RowGroups(
                _ids(pairs, left)[known],
                np.searchsorted(self.candidates, _ids(pairs, right)[known]))
        documents = region.documents
        self.left_tokens = len(parts[0]) + np.asarray(
            [len(documents[left][document_id]) for document_id in self.ids],
            dtype=np.int64)
        causal = state.loaded_model.pipeline.mask == "causal"
        frame = list(parts[1]) if causal else []
        suffixes = [concat_tokens(() if causal else parts[1],
                                  documents[right][document_id], parts[2])
                    for document_id in self.candidates]
        self.frame_length = len(parts[1]) if causal else 0
        self.suffix_lengths = np.asarray([len(suffix) for suffix in suffixes],
                                         dtype=np.int64)
        self.partners = {}
        self.scores = {}
        self.sent = {}
        self.finished = []
        self.stages = [] if not len(self.candidates) else [Stage(
            suffixes=suffixes, readout=score_readout(state), frame=frame,
            requests=lambda key: self._partners(self.position[key[1]]),
            decide=lambda anchor, row: True, label=f"score {spec.name}")]

    def _partners(self, anchor) -> np.ndarray:
        found = self.partners.get(anchor)
        if found is None:
            right = self.node.spec.aliases[1]
            found = (np.arange(len(self.candidates)) if self.allowed is None
                     else np.sort(np.asarray(
                         self.allowed.get(int(self.ids[anchor])), dtype=np.int64)))
            if hinting():
                found = found[np.fromiter(
                    (keeps(right, int(self.candidates[index])) for index in found),
                    dtype=bool, count=len(found))]
            self.partners[anchor] = found
            self.scores[anchor] = np.full(len(found), np.nan, dtype=np.float32)
            self.sent[anchor] = np.zeros(len(found), dtype=bool)
        return found

    def _fill(self, anchor, start, answers) -> None:
        if len(answers):
            self._partners(anchor)
            self.scores[anchor][start:start + len(answers)] = np.asarray(
                answers, dtype=np.float32)

    def settle(self, document, survived, row):
        if document in self.scores and np.isnan(self.scores[document]).any():
            self._fill(document, 0, row)
        self.finished.append(document)

    def answered(self, anchor, stage, start, end, answers):
        self._fill(anchor, start, answers)
        self.finished.append(anchor)
        return True

    def _take(self, anchors):
        rows, values = [], []
        for anchor in anchors:
            if anchor not in self.scores:
                continue
            ready = ~self.sent[anchor] & ~np.isnan(self.scores[anchor])
            self.sent[anchor] |= ready
            partners = self.candidates[self.partners[anchor][ready]]
            rows.append(np.column_stack(
                (np.full(len(partners), self.ids[anchor]), partners)))
            values.extend(self.scores[anchor][ready].tolist())
        rows = (np.concatenate(rows) if rows else np.empty((0, 2))).astype(np.int32)
        return rows.reshape(-1, 2), values

    def take_finished(self):
        finished, self.finished = self.finished, []
        rows, values = self._take(sorted(set(finished)))
        _send(self.node, rows, values)
        if self.priors:
            return []
        return finished_scores(self.node, rows, values)

    def read_answers(self, every) -> int:
        for answers in every[:1]:
            for anchor, row in answers.items():
                if anchor not in self.scores or np.isnan(self.scores[anchor]).any():
                    self._fill(anchor, 0, row)
        _send(self.node, *self._take(sorted(self.scores)))
        return sum(self.frame_length + int(self.suffix_lengths[
            self.partners[anchor][~np.isnan(scores)]].sum())
            for anchor, scores in self.scores.items() if len(scores))

    def result(self, fresh_tokens, gpu_s, chunks, stats) -> NodeResult:
        left = self.node.spec.aliases[0]
        rows, values, total = [], [], 0
        for anchor in sorted(self.scores):
            asked = ~np.isnan(self.scores[anchor])
            partners = self.partners[anchor][asked]
            if not len(partners):
                continue
            rows.append(np.column_stack(
                (np.full(len(partners), self.ids[anchor]), self.candidates[partners])))
            values.extend(self.scores[anchor][asked].tolist())
            total += int(self.left_tokens[anchor] + self.frame_length
                         + self.suffix_lengths[partners].sum())
        rows = (np.concatenate(rows) if rows else np.empty((0, 2))).astype(np.int32)
        found = scored_result(
            self.node, rows.reshape(-1, 2), values, self.prior_tables,
            fresh_tokens=fresh_tokens, cached_tokens=max(0, total - fresh_tokens),
            borrowed_tokens=stats.get("borrowed_tokens", 0),
            pack_s=stats.get("pack_s", 0.0), gpu_s=gpu_s, chunks=chunks)
        port = self.node.rows_port
        return NodeResult(
            {port: join_prior_rows(found.outputs[port], left, self.priors, ())},
            found.metrics)
