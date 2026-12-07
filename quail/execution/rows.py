from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from quail.execution.ids import document_ids
from quail.execution.result import document_index_table


@dataclass(frozen=True)
class Rows:
    ids: Mapping[str, pa.Array]
    values: pa.Table = field(default_factory=lambda: pa.table({}))

    def __post_init__(self) -> None:
        ids = {alias: document_ids(value) for alias, value in self.ids.items()}
        if not ids:
            raise ValueError("rows name at least one table")
        lengths = {len(value) for value in ids.values()}
        if len(lengths) != 1:
            raise ValueError("every alias names one document per row")
        (length,) = lengths
        values = self.values
        if values.num_columns == 0 and values.num_rows != length:
            values = pa.table({}).slice(0, 0) if length == 0 else _empty(length)
        if values.num_rows != length:
            raise ValueError(
                f"{values.num_rows} value rows for {length} id rows")
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "values", values)

    @property
    def aliases(self) -> tuple[str, ...]:
        return tuple(self.ids)

    @property
    def num_rows(self) -> int:
        return len(next(iter(self.ids.values())))

    def __len__(self) -> int:
        return self.num_rows

    @property
    def column_names(self) -> list[str]:
        return self.values.column_names

    def column(self, name: str) -> pa.ChunkedArray:
        return self.values.column(name)

    def filter(self, mask) -> Rows:
        return Rows({alias: pc.filter(ids, mask) for alias, ids in self.ids.items()},
                    self.values.filter(mask))

    def take(self, indices) -> Rows:
        if not isinstance(indices, (pa.Array, pa.ChunkedArray)):
            indices = pa.array(np.asarray(indices))
        indices = indices.cast(pa.int64())
        return Rows({alias: pc.take(ids, indices) for alias, ids in self.ids.items()},
                    self.values.take(indices))

    def with_column(self, name: str, array) -> Rows:
        return Rows(self.ids, self.values.append_column(name, array))

    def joined(self, prior: Rows, alias: str) -> Rows:
        if not prior.column_names:
            return self
        positions = pc.index_in(self.ids[alias], value_set=prior.ids[alias])
        rows = self
        for name in prior.column_names:
            rows = rows.with_column(name, pc.take(prior.column(name), positions))
        return rows

    def table(self) -> pa.Table:
        table = document_index_table(self.ids, "rows")
        for name in self.values.column_names:
            table = table.append_column(self.values.schema.field(name),
                                        self.values.column(name))
        return table

    def to_pydict(self) -> dict:
        return self.table().to_pydict()

    @classmethod
    def concat(cls, parts: Iterable[Rows]) -> Rows:
        parts = list(parts)
        if not parts:
            raise ValueError("no rows to concatenate")
        return cls({alias: pa.concat_arrays([part.ids[alias] for part in parts])
                    for alias in parts[0].aliases},
                   pa.concat_tables([part.values for part in parts]))


def extraction_rows(alias, name, span_name, document_ids, answers, spans) -> Rows:
    valid = np.fromiter((span is not None for span in spans), dtype=bool,
                        count=len(spans))
    bounds = np.zeros((len(spans), 2), dtype=np.int32)
    bounds[valid] = np.asarray([span for span in spans if span is not None],
                               dtype=np.int32).reshape(-1, 2)
    span_array = pa.StructArray.from_arrays(
        [pa.array(bounds[:, 0]), pa.array(bounds[:, 1])],
        names=["start", "end"], mask=pa.array(~valid))
    return Rows({alias: document_ids},
                pa.table({name: pa.array(answers, pa.string()), span_name: span_array}))


def as_table(value):
    return value.table() if isinstance(value, Rows) else value


def rows_of(value, alias: str) -> Rows:
    return value if isinstance(value, Rows) else Rows({alias: value})


def _empty(length: int) -> pa.Table:
    return pa.table({"_": pa.nulls(length)}).drop_columns(["_"])
