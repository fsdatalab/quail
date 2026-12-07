from __future__ import annotations

import _quail_native
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from quail.common.expressions import accepts
from quail.common.selection import equality_keys

COLUMNS_PREFIX = "columns:"
FIRST_DOCUMENT = "__first_document"
NULL_DOCUMENT = _quail_native.NULL_DOCUMENT
COPIES = "__copies"
FILTER_BATCH_PAIRS = 1 << 20


def pair_keys(anchors, partners):
    keys = pc.add(pc.shift_left(anchors.cast(pa.int64()), 32),
                  partners.cast(pa.int64()))
    return keys.combine_chunks() if isinstance(keys, pa.ChunkedArray) else keys


def columns_key(alias: str) -> str:
    return f"{COLUMNS_PREFIX}{alias}"


def pair_table(left_alias: str, left_keys, right_alias: str,
               right_keys) -> pa.Table:
    left, right = _join_key_tables(left_keys, right_keys)
    names = left.column_names
    left = left.append_column("left", pa.array(range(len(left)), pa.int32()))
    right = right.append_column("right", pa.array(range(len(right)), pa.int32()))
    joined = left.join(right, keys=names, join_type="inner")
    return joined.select(["left", "right"]).sort_by(
        [("left", "ascending"), ("right", "ascending")]).rename_columns(
            [left_alias, right_alias])


def join_pairs(left_alias: str, left_keys, right_alias: str, right_keys, *,
               join_filter=None, values=None) -> pa.Table:
    if join_filter is None:
        return pair_table(left_alias, left_keys, right_alias, right_keys)
    if left_keys:
        candidates = pair_table(left_alias, left_keys, right_alias, right_keys)
        batches = (candidates.slice(start, FILTER_BATCH_PAIRS)
                   for start in range(0, candidates.num_rows, FILTER_BATCH_PAIRS))
    else:
        batches = _cross_pairs(left_alias, values[left_alias].num_rows,
                               right_alias, values[right_alias].num_rows)
    kept = []
    for batch in batches:
        columns = {f"{ref.alias}.{ref.column}": pc.take(
            values[ref.alias].column(ref.column), batch.column(ref.alias))
            for ref in join_filter.references}
        passes = accepts(join_filter, pa.table(columns), qualified=True)
        kept.append(batch.filter(passes))
    if not kept:
        return pa.table({left_alias: pa.array([], pa.int32()),
                         right_alias: pa.array([], pa.int32())})
    return pa.concat_tables(kept).combine_chunks()


def _cross_pairs(left_alias: str, num_left: int, right_alias: str, num_right: int):
    block = max(1, FILTER_BATCH_PAIRS // max(1, num_right))
    right = np.arange(num_right, dtype=np.int32)
    for start in range(0, num_left, block):
        left = np.arange(start, min(start + block, num_left), dtype=np.int32)
        yield pa.table({left_alias: np.repeat(left, num_right),
                        right_alias: np.tile(right, len(left))})


def _join_key_tables(left_keys, right_keys) -> tuple[pa.Table, pa.Table]:
    if len(left_keys) != len(right_keys) or not left_keys:
        raise ValueError("a join needs one key column per side "
                         "and at least one equality")
    names = [f"key{index}" for index in range(len(left_keys))]
    columns = [_join_key_columns(left, right)
               for left, right in zip(left_keys, right_keys)]
    return tuple(pa.Table.from_arrays([pair[side] for pair in columns], names=names)
                 for side in (0, 1))


def _join_key_columns(left, right):
    left, right = (equality_keys(column, nan_equal=True) for column in (left, right))
    types = (left.type, right.type)
    if (any(pa.types.is_integer(kind) for kind in types)
            and any(pa.types.is_floating(kind) for kind in types)):
        return _integral_join_key(left), _integral_join_key(right)
    if pa.uint64() in types and any(pa.types.is_signed_integer(kind) for kind in types):
        kind = pa.decimal128(20, 0)
        return left.cast(kind), right.cast(kind)
    schema = pa.unify_schemas([pa.schema([("key", kind)]) for kind in types],
                              promote_options="permissive")
    kind = schema.field(0).type
    kind = pa.bool_() if pa.types.is_null(kind) else kind
    return left.cast(kind), right.cast(kind)


def _integral_join_key(column):
    if pa.types.is_floating(column.type):
        integral = pc.equal(column, pc.floor(column))
        in_range = pc.and_kleene(pc.greater_equal(column, float(-2**63)),
                                 pc.less(column, float(2**64)))
        column = pc.if_else(pc.and_kleene(integral, in_range), column, None)
    return column.cast(pa.decimal128(20, 0))


def pair_ids_table(left_alias: str, right_alias: str, pairs) -> pa.Table:
    rows = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    return pa.table({
        left_alias: pa.array(rows[:, 0], type=pa.int32()),
        right_alias: pa.array(rows[:, 1], type=pa.int32()),
    })


def pair_partner(anchor: str, partners) -> str:
    if len(partners) != 1:
        raise ValueError(
            f"a join over pairs relates the anchor {anchor!r} to one "
            f"partner, not {list(partners)}")
    return partners[0]


class RowGroups:
    def __init__(self, keys, rows):
        keys = np.asarray(keys, dtype=np.int64)
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
        if not len(keys):
            starts = np.empty(0, dtype=np.int64)
        self.keys = sorted_keys[starts]
        self.offsets = np.r_[starts, len(keys)]
        self.rows = np.asarray(rows, dtype=np.int64)[order]

    def get(self, key, default=()):
        position = np.searchsorted(self.keys, key)
        if position == len(self.keys) or self.keys[position] != key:
            return default
        return self.rows[self.offsets[position]:self.offsets[position + 1]]

    def take(self, keys):
        keys = np.asarray(keys, dtype=np.int64)
        positions = np.searchsorted(self.keys, keys)
        valid = positions < len(self.keys)
        positions, keys = positions[valid], keys[valid]
        positions = positions[self.keys[positions] == keys]
        starts = self.offsets[positions]
        counts = self.offsets[positions + 1] - starts
        ends = np.cumsum(counts)
        indices = np.repeat(starts - ends + counts, counts)
        indices += np.arange(ends[-1] if len(ends) else 0)
        return self.rows[indices]


def partner_map(pairs: pa.Table, anchor_alias: str,
                partner_alias: str) -> RowGroups:
    return RowGroups(pairs.column(anchor_alias).to_numpy(),
                     pairs.column(partner_alias).to_numpy())


def members_by_partner(members, position: int) -> RowGroups:
    keys = np.asarray(members, dtype=np.int64)[:, position] if len(members) else ()
    return RowGroups(keys, np.arange(len(members)))


def allowed_members(rows, by_partner: RowGroups, anchor) -> np.ndarray:
    return np.sort(by_partner.take(rows.get(int(anchor), ())))
