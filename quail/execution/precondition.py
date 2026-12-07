from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from quail.common.expressions import accepts
from quail.common.pairs import NULL_DOCUMENT, columns_key
from quail.execution.metrics import NodeResult
from quail.execution.rows import Rows, rows_of
from quail.physical import (
    AiClassify,
    AiExtract,
    AiFilter,
    AiJoin,
    AiMap,
    AiSaeFeatures,
    AiScore,
    Filter,
    ValueType,
)

DOCUMENT_NODES = (AiFilter, AiClassify, AiExtract, AiMap, AiSaeFeatures, AiScore)


@dataclass
class Preconditioned:
    node: object
    port: str
    rows: Rows
    asked: pa.Array
    passes: pa.Array

    def inputs(self, inputs: dict) -> dict:
        asked = self.rows.filter(self.asked)
        if not isinstance(inputs[self.port], Rows):
            return {**inputs, self.port: asked.ids[asked.aliases[0]]}
        return {**inputs, self.port: asked}

    def kept(self) -> pa.Array:
        node = self.node
        if (isinstance(node, AiFilter) and node.answer is None
                and (node.disjunction is None or node.closes_disjunction)):
            return self.passes
        return pa.array(np.ones(self.rows.num_rows, bool))

    def reports_as_run(self) -> bool:
        if isinstance(self.node, AiJoin):
            return False
        if not isinstance(self.node, AiFilter):
            return True
        if self.node.answer is not None:
            return self.node.disjunction is None
        return self.node.disjunction is None or self.node.closes_disjunction

    def expanded(self, result: NodeResult) -> NodeResult:
        if isinstance(self.node, AiFilter):
            if self.node.answer is not None:
                return self._answered(result)
            if self.node.disjunction is None or self.node.closes_disjunction:
                return self._filtered(result)
            return self._undecided(result)
        port = self.node.rows_port
        answered = result.outputs[port]
        alias = self.node.spec.aliases[0]
        positions = pc.index_in(self.rows.ids[alias],
                                value_set=answered.ids[alias])
        kept = pc.or_(pc.invert(self.asked), pc.is_valid(positions))
        rows = self.rows
        for name in answered.column_names:
            if name not in rows.column_names:
                rows = rows.with_column(name, pc.take(answered.column(name), positions))
        rows = rows.filter(kept)
        metrics = replace(result.metrics, input_rows=self.rows.num_rows,
                          output_rows=rows.num_rows)
        return NodeResult({**result.outputs, port: rows}, metrics)


    def _answered(self, result: NodeResult) -> NodeResult:
        alias = self.node.alias
        port = f"rows:{alias}"
        found = result.outputs[port]
        if isinstance(found, Rows) and self.node.answer in found.column_names:
            positions = pc.index_in(self.rows.ids[alias], value_set=found.ids[alias])
            rows = self.rows
            for name in found.column_names:
                if name not in rows.column_names:
                    rows = rows.with_column(
                        name, pc.take(found.column(name), positions))
            metrics = replace(result.metrics, input_rows=self.rows.num_rows,
                              output_rows=rows.num_rows)
            return NodeResult({**result.outputs, port: rows}, metrics)
        survivors = result.outputs[port].ids[alias] if isinstance(
            result.outputs[port], Rows) else result.outputs[port]
        passed = pc.is_in(self.rows.ids[alias], value_set=survivors)
        unasked = pa.nulls(self.rows.num_rows, pa.bool_())
        answers = pc.if_else(self.asked, passed, unasked)
        rows = self.rows.with_column(self.node.answer, answers)
        metrics = replace(result.metrics, input_rows=self.rows.num_rows,
                          output_rows=rows.num_rows)
        return NodeResult({**result.outputs, port: rows}, metrics)

    def _undecided(self, result: NodeResult) -> NodeResult:
        alias = self.node.alias
        port = f"rows:{alias}"
        survivors = result.outputs[port].ids[alias] if isinstance(
            result.outputs[port], Rows) else result.outputs[port]
        passed = pc.is_in(self.rows.ids[alias], value_set=survivors)
        decided = pc.or_(self.passes, pc.and_(self.asked, passed))
        name = self.node.disjunction
        values = self.rows.values
        if name in values.column_names:
            values = values.drop_columns([name])
        rows = Rows(self.rows.ids, values.append_column(name, decided))
        metrics = replace(result.metrics, input_rows=self.rows.num_rows,
                          output_rows=rows.num_rows)
        return NodeResult({**result.outputs, port: rows}, metrics)

    def _filtered(self, result: NodeResult) -> NodeResult:
        alias = self.node.alias
        port = f"rows:{alias}"
        survivors = result.outputs[port].ids[alias] if isinstance(
            result.outputs[port], Rows) else result.outputs[port]
        passed = pc.is_in(self.rows.ids[alias], value_set=survivors)
        kept = pc.or_(pc.and_(self.asked, passed), self.passes)
        rows = Rows({alias: self.rows.ids[alias]}).filter(kept)
        metrics = replace(result.metrics, input_rows=self.rows.num_rows,
                          output_rows=rows.num_rows)
        return NodeResult({**result.outputs, port: rows}, metrics)


@dataclass
class NullPairs:
    node: object
    present: dict
    unasked: Rows

    def inputs(self, inputs: dict) -> dict:
        return {**inputs, **self.present}

    def reports_as_run(self) -> bool:
        return True

    def expanded(self, result: NodeResult) -> NodeResult:
        port = self.node.rows_port
        answered = result.outputs[port]
        unasked = Rows({alias: self.unasked.ids[alias] for alias in answered.aliases})
        for name in answered.column_names:
            carried = (self.unasked.column(name) if name in self.unasked.column_names
                       else pa.nulls(unasked.num_rows, answered.column(name).type))
            unasked = unasked.with_column(name, carried)
        rows = Rows.concat([answered, unasked])
        metrics = replace(result.metrics, output_rows=rows.num_rows)
        return NodeResult({**result.outputs, port: rows}, metrics)


def _null_pairs(node, inputs: dict, context) -> NullPairs | None:
    if isinstance(node, (AiFilter, AiJoin)) or not isinstance(node, DOCUMENT_NODES):
        return None
    ports = [port for port in node.inputs if port.value_type is ValueType.ROWS]
    sides = [inputs.get(port.name) for port in ports]
    if len(sides) != 2 or not all(
            isinstance(side, Rows) and len(side.aliases) == 1 for side in sides):
        return None
    absent = []
    for side in sides:
        (alias,) = side.aliases
        columns = context.sources.get(columns_key(alias))
        absent.append(
            np.zeros(side.num_rows, bool)
            if columns is None or NULL_DOCUMENT not in columns.column_names
            else pc.take(columns.column(NULL_DOCUMENT), side.ids[alias]).to_numpy(
                zero_copy_only=False).astype(bool))
    if not absent[0].any() and not absent[1].any():
        return None
    pairs_port = next((port for port in node.inputs
                       if port.value_type is ValueType.PAIRS), None)
    if pairs_port is None:
        left = np.repeat(np.arange(sides[0].num_rows), sides[1].num_rows)
        right = np.tile(np.arange(sides[1].num_rows), sides[0].num_rows)
    else:
        table = inputs[pairs_port.name]
        positions = []
        for side in sides:
            (alias,) = side.aliases
            ids = side.ids[alias]
            positions.append(pc.index_in(table.column(alias).cast(ids.type),
                                          value_set=ids))
        read = pc.and_(pc.is_valid(positions[0]), pc.is_valid(positions[1]))
        table = table.filter(read)
        left, right = (position.filter(read).to_numpy(zero_copy_only=False)
                       for position in positions)
    unasked = absent[0][left] | absent[1][right]
    first, second = sides[0].take(left[unasked]), sides[1].take(right[unasked])
    pairs = Rows({**first.ids, **second.ids})
    for carried in (first, second):
        for name in carried.column_names:
            pairs = pairs.with_column(name, carried.column(name))
    present = {port.name: side.filter(pa.array(~mask))
               for port, side, mask in zip(ports, sides, absent)}
    if pairs_port is not None:
        present[pairs_port.name] = table.filter(pa.array(~unasked))
    return NullPairs(node, present, pairs)


def is_preconditioned(node) -> bool:
    return any(getattr(node, name, None) is not None
               for name in ("precondition", "alternative", "disjunction"))


def condition_columns(node) -> tuple:
    conditions = (getattr(node, "precondition", None),
                  getattr(node, "alternative", None))
    return tuple(dict.fromkeys(
        reference.column for condition in conditions if condition is not None
        for reference in condition.references))


def verdict_columns(pipeline, rows: Rows, alias: str, context) -> pa.Table | None:
    found = pa.table({"_": pa.nulls(rows.num_rows)})
    for position, node in enumerate(pipeline):
        if not is_preconditioned(node):
            continue
        if _document_alias(node) != alias:
            return None
        (port,) = node.inputs
        if _reads_outside(node, rows, alias, context) and not any(
                getattr(earlier, "disjunction", None) == node.disjunction
                for earlier in pipeline[:position] if node.disjunction is not None):
            verdict = preconditioned(node, {port.name: rows}, context,
                                     runtime_answers=True)
            found = found.append_column(f"{position}:asked", verdict.asked)
            found = found.append_column(f"{position}:kept", verdict.kept())
            continue
        conditions = [condition for condition in (node.precondition, getattr(
            node, "alternative", None)) if condition is not None]
        read = _read(node, rows, alias, context, conditions, missing=True)
        for name in read.column_names:
            found = found.append_column(f"{position}:{name}", read.column(name))
        earlier = earlier_terms(node, rows, alias, context)
        if earlier is not None:
            found = found.append_column(f"{position}:earlier", earlier)
    return found.drop_columns(["_"])


def may_ask(node, rows: Rows, context) -> pa.Array:
    alias = _document_alias(node)
    (port,) = node.inputs
    undecided = node if _reads_outside(node, rows, alias, context) else node.replace(
        precondition=None, **({"alternative": None} if isinstance(node, AiFilter)
                              else {}))
    found = preconditioned(undecided, {port.name: rows}, context, runtime_answers=True)
    if found is None:
        return pa.array(np.ones(rows.num_rows, bool))
    return pc.fill_null(found.asked, False)


def _reads_outside(node, rows: Rows, alias: str, context) -> bool:
    columns = context.sources.get(columns_key(alias))
    held = () if columns is None else columns.column_names
    return all(name in rows.column_names or name in context.answers or name in held
               for name in condition_columns(node))


def _document_alias(node) -> str | None:
    if isinstance(node, AiFilter):
        return node.alias
    if isinstance(node, DOCUMENT_NODES) and len(node.spec.aliases) == 1:
        return node.spec.aliases[0]
    return None


def reads_null_documents(node, context) -> bool:
    aliases = [_document_alias(node)]
    if aliases == [None] and isinstance(node, DOCUMENT_NODES) and not isinstance(
            node, AiFilter):
        aliases = node.spec.aliases
    return any(
        alias is not None
        and (columns := context.sources.get(columns_key(alias))) is not None
        and NULL_DOCUMENT in columns.column_names
        for alias in aliases)


def asks_one_table(pipeline) -> bool:
    aliases = {tuple(node.aliases) if isinstance(node, Filter)
               else (_document_alias(node),) for node in pipeline}
    return len(aliases) == 1 and len(next(iter(aliases))) == 1 and None not in next(
        iter(aliases))


def present_documents(pipeline, inputs: dict, context) -> dict:
    first = pipeline[0]
    alias = _document_alias(first)
    columns = context.sources.get(columns_key(alias))
    if columns is None or NULL_DOCUMENT not in columns.column_names:
        return inputs
    found = dict(inputs[first.node_id])
    for name, value in found.items():
        rows = rows_of(value, alias)
        present = pc.invert(pc.take(columns.column(NULL_DOCUMENT), rows.ids[alias]))
        kept = rows.filter(present)
        found[name] = kept if isinstance(value, Rows) else kept.ids[alias]
    return {**inputs, first.node_id: found}


def present_join_inputs(node, inputs: dict, context) -> dict:
    if not isinstance(node, AiJoin):
        return inputs
    anti = not bool(node.keeps(True))
    found = dict(inputs)
    for port in node.inputs:
        value = inputs.get(port.name)
        named = port.source.port.partition(":")
        if value is None or named[0] not in ("rows", "pairs"):
            continue
        aliases = value.aliases if isinstance(value, Rows) else (named[2],)
        for alias in aliases:
            columns = context.sources.get(columns_key(alias))
            if (columns is None or NULL_DOCUMENT not in columns.column_names
                    or (anti and alias == node.anchor)):
                continue
            rows = rows_of(found[port.name], alias)
            present = pc.invert(pc.take(columns.column(NULL_DOCUMENT), rows.ids[alias]))
            kept = rows.filter(present)
            found[port.name] = kept if isinstance(value, Rows) else kept.ids[alias]
    return found


def preconditioned(
    node,
    inputs: dict,
    context,
    *,
    runtime_answers: bool = False,
) -> Preconditioned | NullPairs | None:
    if (pairs := _null_pairs(node, inputs, context)) is not None:
        return pairs
    precondition = getattr(node, "precondition", None)
    alternative = getattr(node, "alternative", None)
    answer = None if runtime_answers else getattr(node, "answer", None)
    disjunction = getattr(node, "disjunction", None)
    absent = _document_alias(node) is not None and reads_null_documents(node, context)
    if (precondition is None and alternative is None and answer is None
            and disjunction is None and not absent):
        return None
    (port,) = [port.name for port in node.inputs]
    alias = node.alias if isinstance(node, AiFilter) else node.spec.aliases[0]
    rows = rows_of(inputs[port], alias)
    read = _read(
        node,
        rows,
        alias,
        context,
        [condition for condition in (precondition, alternative)
         if condition is not None],
    )
    everyone = pa.array([True] * rows.num_rows, pa.bool_())
    asked = everyone if precondition is None else accepts(precondition, read)
    passes = (pc.invert(everyone) if alternative is None
              else pc.fill_null(accepts(alternative, read), False))
    earlier = earlier_terms(node, rows, alias, context)
    if earlier is not None:
        passes = pc.or_(passes, earlier)
    if getattr(node, "short_circuit", False):
        asked = pc.and_(pc.fill_null(asked, False), pc.invert(passes))
    if absent:
        null_documents = context.sources[columns_key(alias)].column(NULL_DOCUMENT)
        present = pc.invert(pc.take(null_documents, rows.ids[alias]))
        asked = pc.and_(pc.fill_null(asked, False), present)
    return Preconditioned(node, port, rows, asked, passes)


def earlier_terms(node, rows: Rows, alias: str, context) -> pa.Array | None:
    name = getattr(node, "disjunction", None)
    if name is None:
        return None
    if name in rows.column_names:
        return pc.fill_null(rows.column(name), False).combine_chunks()
    held = context.answers.get(name)
    if held is None or alias not in held.aliases:
        return None
    positions = pc.index_in(rows.ids[alias], value_set=held.ids[alias])
    return pc.fill_null(pc.take(held.column(name), positions), False).combine_chunks()


def _read(node, rows: Rows, alias: str, context, conditions, *,
          missing: bool = False) -> pa.Table:
    names = {ref.column for condition in conditions
             for ref in condition.references}
    read = rows.values.select([name for name in rows.column_names if name in names])
    for name in sorted(names - set(read.column_names)):
        answered = context.answers.get(name)
        if answered is None or alias not in answered.aliases:
            continue
        positions = pc.index_in(rows.ids[alias], value_set=answered.ids[alias])
        read = read.append_column(name, pc.take(answered.column(name), positions))
    columns = context.sources.get(columns_key(alias))
    held = () if columns is None else columns.column_names
    for name in sorted(names - set(read.column_names)):
        if name in held:
            read = read.append_column(
                name, pc.take(columns.column(name), rows.ids[alias]))
        elif not missing:
            raise KeyError(
                f"{node.node_id!r} reads {name!r} for its precondition, which "
                f"no node returned and {alias!r}'s columns do not hold")
    return read if read.column_names else pa.table({"_": pa.nulls(rows.num_rows)})
