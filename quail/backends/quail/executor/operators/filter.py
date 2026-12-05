"""Run AI filters and conditions on computed columns."""

from dataclasses import replace

import numpy as np
import pyarrow as pa
from pyarrow import compute as pc

from quail.backends.quail.executor.model_operator import (
    SingleNodeOperator,
    join_prior_rows,
    prior_inputs,
)
from quail.backends.quail.executor.stages import Stage, filter_stages
from quail.common.expressions import accepts
from quail.common.pairs import COPIES, columns_key
from quail.common.selection import equality_keys
from quail.execution.finished import finished_rows, finished_table
from quail.execution.ids import document_ids as arrow_ids
from quail.execution.ids import id_positions
from quail.execution.metrics import NodeMetrics, NodeResult
from quail.execution.result import filter_answer_table
from quail.execution.rows import Rows
from quail.execution.runtimes.filter import filter_scores, tested_table
from quail.physical import AiFilter
from quail.progress import answer_sink

NAN_KEY = ("NaN",)


class FilterOperator(SingleNodeOperator):
    """One AI filter's stage, its answers, and its result table."""

    @classmethod
    def build(cls, region, nodes, chain):
        """Build one filter over the chain's documents."""
        query = region.query
        node = nodes[0]
        pipeline = query.loaded_model.pipeline
        found = cls(node, region.document_ids(), query.async_answers,
                    len(pipeline.canvas_ids), frames=pipeline.mask == "causal")
        if getattr(node, "answer", None) is not None:
            found.priors, found.prior_tables = prior_inputs(
                node, chain, region.node_inputs(node))
        return found

    @classmethod
    def alone(cls, region, operators, table, settings):
        """Filters alone keep each stop key group's documents apart.

        One filter writes no KV unless the plan asks; several share
        the document's KV between their questions.
        """
        from quail.backends.quail.executor.region import pipeline_rows

        node = operators[0].node
        return replace(
            settings, label=f"filter ({len(operators)} predicates)",
            attention=node.attention or "unified",
            paged=node.arena_writes or len(operators) > 1,
            stop_groups=filter_stop_groups(
                region.context.state, node,
                pipeline_rows(node, region.inputs)),
            num_key_survivors=node.num_key_survivors)

    def __init__(self, node, ids, async_answers, canvas_tokens=0, frames=True):
        self.node = node
        self.ids = ids
        self.canvas_tokens = canvas_tokens
        self.frames = frames
        self.stages = filter_stages(
            [list(node.question_token_ids)],
            async_answers, frames)
        self._keep_answer()
        self.answers = {}
        self.finished = []
        self.priors, self.prior_tables = [], []

    @property
    def tested_columns(self) -> tuple:
        """The filter's answer column, when it returns one."""
        answer = getattr(self.node, "answer", None)
        return () if answer is None else (answer,)

    def tested_values(self, column, positions):
        """Read the filter's answers at positions, NULL where it was not asked."""
        return pa.array([bool(self.answers[position][0])
                         if position in self.answers else None
                         for position in positions], pa.bool_())

    @staticmethod
    def prepare_group(operators):
        """Retain the common question preamble across consecutive filters.

        A filter that may skip a document does not write the preamble for
        the filters after it, so they each write their whole question.
        """
        frames = operators[0].frames and all(
            operator.precondition_gate is None for operator in operators[:-1])
        stages = filter_stages(
            [operator.node.question_token_ids for operator in operators],
            operators[0].stages[0].readout, frames)
        for operator, stage in zip(operators, stages):
            operator.stages = [stage]
            operator._keep_answer()

    def _keep_answer(self):
        """Advance a document on the answer the filter keeps: no when negated.

        A filter that returns its answer keeps every document, so the next
        operator asks about each from the same KV; a gated filter also
        keeps each document its gate keeps. Either records the answer as it
        lands, for a later operator's precondition or term of its OR.
        """
        node, gate = self.node, self.precondition_gate
        answer = getattr(node, "answer", None)
        if answer is None and gate is None:
            if node.negated:
                self.stages[0].decide = lambda _, row: not any(row)
            return

        def keep(anchor, row):
            passed = bool(row[0]) != node.negated
            self.answers[anchor] = [int(passed)]
            return passed or answer is not None or gate.keeps(self.ids[anchor])

        self.stages[0].decide = keep

    def settle(self, document, survived, row):
        self.finished.append((document, survived, bool(row[0]) if len(row) else None))

    def take_finished(self):
        """Report the settled documents to the answer sink; return the passed.

        The sink receives ``{"kind": "filter", "node", "alias", "stages",
        "documents"}``, where ``documents`` lists ``[document id, stage,
        passed]`` per document. The documents that passed are the rows
        of the filter's rows port. A filter that returns its answer keeps
        every document, with its answer. A filter that leaves its OR
        undecided returns no rows, which its whole result gives.
        """
        finished, self.finished = self.finished, []
        if getattr(self.node, "answer", None) is not None:
            return self._answered_rows(finished)
        sink = answer_sink()
        gated = self.precondition_gate is not None
        documents = [[int(self.ids[document]), 0,
                      answer != self.node.negated if gated else survived]
                     for document, survived, answer in finished
                     if not gated or answer is not None]
        if sink is not None and documents:
            sink({"kind": "filter", "node": self.node.node_id,
                  "alias": self.node.alias, "stages": 1, "documents": documents})
        if self.node.disjunction is not None and not self.node.closes_disjunction:
            return []
        passed = [document for document, survived, _ in finished if survived]
        return passed_rows(self.node, self.node.alias,
                           [self.ids[document] for document in passed])

    def _answered_rows(self, finished) -> list:
        """The finished rows of settled documents, with the filter's answer.

        Each row carries the columns of the rows the filter reads. A
        filter whose rows carry the columns of an operator before it in
        the chain reports its rows with its result instead.
        """
        answered = [(document, answer) for document, _, answer in finished
                    if answer is not None]
        if not answered or self.priors or finished_rows() is None:
            return []
        positions = np.asarray([self.ids[document] for document, _ in answered],
                               dtype=np.int64)
        order = np.argsort(positions, kind="stable")
        values = pa.array([answered[index][1] for index in order], pa.bool_())
        alias = self.node.alias
        rows = Rows({alias: arrow_ids(positions[order])}).with_column(
            self.node.answer, values)
        rows = join_prior_rows(rows, alias, (), self.prior_tables)
        return [finished_table(self.node.node_id, f"rows:{alias}", rows.table())]

    def read_answers(self, every) -> int | None:
        """Record filter answers and leave token accounting to the region."""
        for stage in every:
            for document, row in stage.items():
                self.answers[document] = [int(bool(row[0]) != self.node.negated)]
        return len(self.answers) * (len(self.stages[0].suffixes[0])
                                    + self.frame_tokens
                                    + self.canvas_tokens)

    def result(self, tokens, gpu_s, chunks, stats) -> NodeResult:
        found = filter_result(
            self.node, self.answers, tokens, self.ids, gpu_s=gpu_s,
            chunks=chunks, borrowed_tokens=stats.get("borrowed_tokens", 0),
            pack_s=stats.get("pack_s", 0.0))
        if getattr(self.node, "answer", None) is None:
            return found
        alias = self.node.alias
        local = np.fromiter(self.answers, dtype=np.int64, count=len(self.answers))
        positions = np.asarray(self.ids, dtype=np.int64)[local]
        order = np.argsort(positions, kind="stable")
        values = np.fromiter((bool(row[0]) for row in self.answers.values()),
                             dtype=bool, count=len(self.answers))[order]
        rows = Rows({alias: arrow_ids(positions[order])}).with_column(
            self.node.answer, pa.array(values, pa.bool_()))
        rows = join_prior_rows(rows, alias, self.priors, self.prior_tables)
        return NodeResult({**found.outputs, f"rows:{alias}": rows}, found.metrics)


class ConditionGate(SingleNodeOperator):
    """A chain's condition that drops documents whose tested values fail.

    A value is a settled column-operator result, such as a label, an
    extracted answer or span, or a map answer, or a source column of
    the table; the region then skips the document's later stages and
    frees its KV.
    """

    stages = ()

    @classmethod
    def build(cls, region, nodes, chain):
        """Bind a condition to the operators computing its columns and the table."""
        node = nodes[0]
        source_id = node.inputs[0].source.node_id
        source = next(operator for operator in reversed(chain)
                      if any(member.node_id == source_id
                             for member in operator.nodes))
        return cls(node, _producers(node.tested_columns, chain), source,
                   region.context.sources.get(columns_key(node.aliases[0])),
                   region.document_ids)

    def __init__(self, node, producers, source, columns, document_ids=None):
        self.node = node
        self.document_ids = document_ids
        self.finished = []
        self.producers = producers
        self.source = source
        self.columns = columns
        self.positions = {
            id(operator): {document: index
                           for index, document in enumerate(operator.ids)}
            for operator in producers.values()}
        self.accepted = {}
        self.decided = {}

    @property
    def answer_dependencies(self):
        """The decoder answer streams the tested columns wait for."""
        return tuple(dict.fromkeys(
            operator.first + operator.column_sources[name][0]
            for name, operator in self.producers.items()
            if operator.answer_limits))

    def read(self, name: str, documents):
        """Return a tested column's values for documents, by document id."""
        operator = self.producers.get(name)
        if operator is not None:
            positions = self.positions[id(operator)]
            return operator.tested_values(name, [positions[document]
                                                 for document in documents])
        if self.columns is None or name not in self.columns.column_names:
            raise KeyError(f"{self.node.node_id!r} reads {name!r}, which no "
                           f"operator computes and the scan does not hold")
        if len(documents) == 1:
            return self.columns.column(name).slice(documents[0], 1)
        return pc.take(self.columns.column(name), pa.array(documents, pa.int64()))

    def decide(self, keys):
        """Test the documents of keys together; return the keys kept.

        The region calls this with the documents entering the next
        stage in one chunk, so the condition runs once per chunk; gate
        then answers each document from the saved decision.
        """
        if not keys:
            return keys
        documents = [key[1] for key in keys]
        values = {column: self.read(column, documents)
                  for column in self.node.tested_columns}
        kept = accepts(self.node.predicate, pa.table(values))
        kept = kept.to_numpy(zero_copy_only=False).tolist()
        self.decided.update(zip(keys, kept))
        return [key for key, keep in zip(keys, kept) if keep]

    def gate(self, key):
        kept = self.decided.pop(key, None)
        if kept is not None:
            return None if kept else Stage.DROP
        values = {column: self.read(column, [key[1]])
                  for column in self.node.tested_columns}
        token = tuple(_hashable(found[0].as_py()) for found in values.values())
        if token not in self.accepted:
            self.accepted[token] = bool(
                accepts(self.node.predicate, pa.table(values))[0].as_py())
        return None if self.accepted[token] else Stage.DROP

    def settle(self, document, survived, row):
        if survived:
            self.finished.append(document)

    def take_finished(self):
        """Return the documents that passed the condition as its last stage."""
        finished, self.finished = self.finished, []
        if not finished or self.document_ids is None:
            return []
        ids = self.document_ids()
        return passed_rows(self.node, self.node.aliases[0],
                           [ids[document] for document in finished])

    def read_answers(self, every):
        return None

    def result(self, tokens, gpu_s, chunks, stats) -> NodeResult:
        source = self.node.inputs[0].source
        rows = self.source.results()[source.node_id].outputs[source.port]
        if all(name in rows.column_names for name in self.node.tested_columns):
            return filter_scores(self.node, rows)
        return filter_scores(self.node, rows, tested_table(
            self.node, rows, lambda name, ids: self.read(name, ids.to_pylist())))


class PreconditionGate(ConditionGate):
    """A preconditioned node's test, asked as each document enters its stages.

    The model is asked where the precondition is TRUE and, for a
    short-circuit term of an OR, no earlier term passed. An AI filter
    that drops rows keeps a document whatever the model answers while
    its OR stays undecided, or once a term of the OR passed it: the OR's
    alternative or an earlier AI filter. It drops an unasked document it
    does not keep. Any other node skips an unasked document's stages, and
    the document goes on to the next operator with its KV.
    """

    @classmethod
    def build(cls, region, node, chain):
        """Bind a node's conditions to the operators before it and the table."""
        alias = node.alias if isinstance(node, AiFilter) else node.spec.aliases[0]
        disjunction = getattr(node, "disjunction", None)
        terms = tuple(operator for operator in chain
                      if disjunction is not None and any(
                          getattr(member, "disjunction", None) == disjunction
                          for member in operator.nodes))
        return cls(node, _producers(_condition_columns(node), chain),
                   region.context.sources.get(columns_key(alias)), terms)

    def __init__(self, node, producers, columns, terms):
        super().__init__(node, producers, None, columns)
        self.terms = terms
        self.positions.update({
            id(term): {document: index for index, document in enumerate(term.ids)}
            for term in terms})

    def decide(self, keys):
        """Decide the documents of keys together; return the keys asked."""
        verdicts = self._verdicts([key[1] for key in keys])
        self.decided.update(zip(keys, verdicts))
        return [key for key, verdict in zip(keys, verdicts) if verdict is None]

    def gate(self, key):
        if key in self.decided:
            return self.decided.pop(key)
        return self._verdicts([key[1]])[0]

    def keeps(self, document) -> bool:
        """Whether the node keeps the document whatever the model answers."""
        node = self.node
        if (not isinstance(node, AiFilter) or node.answer is not None
                or node.disjunction is not None and not node.closes_disjunction):
            return True
        return self._earlier([document])[0] or self._holds(
            node.alternative, [document], False)[0]

    def _verdicts(self, documents) -> list:
        """None for each document the model is asked about, else SKIP or DROP."""
        asked = self._holds(self.node.precondition, documents, True)
        if getattr(self.node, "short_circuit", False):
            asked = [ask and not earlier for ask, earlier
                     in zip(asked, self._earlier(documents))]
        return [None if ask else Stage.SKIP if self.keeps(document) else Stage.DROP
                for ask, document in zip(asked, documents)]

    def _earlier(self, documents) -> list:
        """Whether a term of the OR before this node passed each document."""
        if not self.terms:
            return [False] * len(documents)
        alternative = self._holds(self.node.alternative, documents, False)
        return [passed or any(
                    term.answers.get(self.positions[id(term)][document]) == [1]
                    for term in self.terms)
                for passed, document in zip(alternative, documents)]

    def _holds(self, condition, documents, default) -> list:
        """Whether condition is TRUE for each document; default without one."""
        if condition is None:
            return [default] * len(documents)
        names = dict.fromkeys(reference.column for reference in condition.references)
        values = {name: self.read(name, documents) for name in names}
        if len(documents) != 1:
            return [bool(found) for found in
                    accepts(condition, pa.table(values)).to_pylist()]
        token = (id(condition), *(_hashable(found[0].as_py())
                                  for found in values.values()))
        if token not in self.accepted:
            self.accepted[token] = bool(
                accepts(condition, pa.table(values))[0].as_py())
        return [self.accepted[token]]


def _condition_columns(node) -> tuple:
    """The columns a node's precondition and alternative read, once each."""
    conditions = (getattr(node, "precondition", None),
                  getattr(node, "alternative", None))
    return tuple(dict.fromkeys(
        reference.column for condition in conditions if condition is not None
        for reference in condition.references))


def _producers(names, chain) -> dict:
    """Map each column name to the last operator of chain that computes it."""
    producers = {}
    for name in names:
        operator = next((operator for operator in reversed(chain)
                         if name in operator.tested_columns), None)
        if operator is not None:
            producers[name] = operator
    return producers


def _hashable(value):
    """Return a struct as sorted pairs and a list as a tuple, so a gate can cache."""
    if isinstance(value, dict):
        return tuple(sorted((key, _hashable(item)) for key, item in value.items()))
    if isinstance(value, list):
        return tuple(_hashable(item) for item in value)
    return value


def passed_rows(node, alias, document_ids) -> list:
    """The finished rows of documents that passed a filter, by their ids."""
    if not len(document_ids) or finished_rows() is None:
        return []
    ids = arrow_ids(np.sort(np.asarray(document_ids, dtype=np.int64)))
    return [finished_table(node.node_id, f"rows:{alias}", Rows({alias: ids}).table())]


def filter_result(node, answers, tokens, document_ids,
                  gpu_s: float = 0.0, chunks: int = 0,
                  borrowed_tokens: int = 0, pack_s: float = 0.0) -> NodeResult:
    """Build a filter result using global document IDs and execution metrics.

    Args:
        node: Physical filter node.
        answers: Mapping from local document index to Boolean stage answers.
        tokens: Fresh tokens processed by the model.
        document_ids: Global document IDs in local index order.
        gpu_s: Forward-pass GPU seconds.
        chunks: Number of timed forward passes.
        borrowed_tokens: Prefix tokens read from another document's KV.
        pack_s: Host seconds spent building forward chunks.

    Returns:
        A NodeResult containing surviving IDs, filter answers, and metrics.
        The filter answers are a filter_answer_table, one row per answer.
    """
    local = np.fromiter(answers, dtype=np.int64, count=len(answers))
    passed = np.fromiter((len(row) == 1 and all(row) for row in answers.values()),
                         dtype=bool, count=len(answers))
    positions = np.asarray(document_ids, dtype=np.int64)
    survivors = arrow_ids(np.sort(positions[local[passed]]))
    lengths = np.fromiter((len(row) for row in answers.values()),
                          dtype=np.int64, count=len(answers))
    answered = np.repeat(positions[local], lengths)
    values = (np.concatenate([np.asarray(row, dtype=bool)
                              for row in answers.values()])
              if len(answers) else np.zeros(0, dtype=bool))
    return NodeResult(
        outputs={
            f"rows:{node.alias}": Rows({node.alias: survivors}),
            f"filter_answers:{node.alias}": filter_answer_table(
                node.alias, answered,
                np.full(len(answered), node.written_position), values),
        },
        metrics=NodeMetrics(
            input_rows=len(document_ids),
            output_rows=len(survivors),
            evaluated_documents=len(answers),
            fresh_tokens=tokens,
            gpu_s=gpu_s,
            chunks=chunks,
            extension={
                **({"borrowed_prefix_tokens": borrowed_tokens}
                   if borrowed_tokens else {}),
                **({"pack_s": round(pack_s, 3)} if pack_s else {}),
            },
        ),
    )


class StopKeyGroups:
    """Number each document's stop key group.

    Documents with equal values in an AI filter's ``stop_key`` columns
    share a group number; the scheduler reads one document of a group at
    a time and skips the rest once the node's num_key_survivors survive.
    A number, once given, stays the same for later calls.

    Args:
        node: The AiFilter, with a stop key.
        columns: The alias's value table, one row per document.
    """

    def __init__(self, node, columns):
        if columns is None:
            raise KeyError(
                f"the stop key of {node.alias!r} needs its value columns")
        self.node = node
        self.columns = columns
        self.numbers = {}

    def of(self, document_ids, copies=None) -> list:
        """Return each document's group number.

        A deduplicated document stands for its copies, which may sit in
        several groups: its entry is then a tuple with each copy's group.

        Args:
            document_ids: The documents' positions in the value table.
            copies: Per document, the positions of the documents it
                stands for, as an Arrow list array; None when each
                stands for itself.
        """
        if copies is None:
            return self._numbers(arrow_ids(document_ids))
        if isinstance(copies, pa.ChunkedArray):
            copies = copies.combine_chunks()
        groups = self._numbers(arrow_ids(copies.flatten()))
        offsets = copies.offsets.to_numpy()
        return [tuple(groups[start:end]) for start, end in zip(offsets, offsets[1:])]

    def _numbers(self, positions) -> list:
        """The group number of each position's stop key values."""
        values = [equality_keys(self.columns.column(name).take(positions),
                                nan_equal=True).to_pylist()
                  for name in self.node.stop_key]
        keys = (tuple(NAN_KEY if value != value else value for value in row)
                for row in zip(*values))
        return [self.numbers.setdefault(key, len(self.numbers)) for key in keys]


def stop_keys(state, node) -> StopKeyGroups | None:
    """The stop key groups of an AI filter, or None without a stop key.

    Args:
        state: The query's runtime state, with the value columns.
        node: The AiFilter.
    """
    if not node.stop_key:
        return None
    return StopKeyGroups(node, state.get("columns", {}).get(node.alias))


def filter_stop_groups(state, node, rows) -> list | None:
    """Each document's stop key group for a filter over the given rows.

    Args:
        state: The query's runtime state, with the value columns.
        node: The AiFilter.
        rows: The documents it reads, as Rows or ids. Deduplicated Rows
            carry a COPIES column for a stop key.
    """
    keys = stop_keys(state, node)
    if keys is None:
        return None
    copies = (rows.column(COPIES) if isinstance(rows, Rows)
              and COPIES in rows.column_names else None)
    return keys.of(id_positions(rows), copies)
