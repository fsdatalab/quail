from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import pyarrow as pa

from quail.common.pairs import FIRST_DOCUMENT
from quail.execution.types import output_table


class _Region(threading.local):
    rows = None
    held = False
    translate = None
    hint = None
    tables = {}
    keep = {}
    first = {}


_REGION = _Region()


def finished_rows():
    return None if _REGION.held else _REGION.rows


@contextlib.contextmanager
def reporting(rows, hint=None, tables: dict | None = None,
              first: dict | None = None):
    region = _REGION
    previous = (region.rows, region.hint, region.tables, region.keep,
                region.first)
    held = set() if hint is None else set(hint.tables())
    region.rows, region.hint, region.keep = rows, hint, {}
    region.first = first or {}
    region.tables = {alias: table for alias, table in (tables or {}).items()
                     if table in held}
    try:
        yield rows
    finally:
        (region.rows, region.hint, region.tables, region.keep,
         region.first) = previous


@contextlib.contextmanager
def renumbered(translate=None):
    region = _REGION
    previous = (region.held, region.translate)
    if translate is None:
        region.held = True
    else:
        region.translate = _composed(region.translate, translate)
    try:
        yield
    finally:
        region.held, region.translate = previous


def _composed(outer, inner):
    if outer is None:
        return inner
    return lambda table: (None if (found := inner(table)) is None
                          else outer(found))


def _translated(table: pa.Table) -> pa.Table | None:
    translate = _REGION.translate
    return table if translate is None else translate(table)


def report(tables: Iterable[pa.Table]) -> None:
    rows = finished_rows()
    if rows is None:
        return
    for table in tables:
        table = _translated(table)
        if table is not None:
            rows.report(table)


def report_outputs(node, result) -> None:
    rows = finished_rows()
    if rows is None:
        return
    ports = {port.name: port for port in node.outputs}
    for name, value in result.outputs.items():
        if rows.wants(node.node_id, name):
            table = _translated(finished_table(
                node.node_id, name, output_table(node, ports[name], value)))
            if table is not None:
                rows.report(table)


def finished_table(node_id: str, port: str, table: pa.Table) -> pa.Table:
    metadata = {**(table.schema.metadata or {}),
                b"quail.node": node_id.encode(), b"quail.port": port.encode()}
    return table.replace_schema_metadata(metadata)


def region_hint():
    return _REGION.hint


def hinted_tables() -> dict | None:
    return None if _REGION.hint is None else dict(_REGION.tables)


def first_rows(columns: dict, aliases) -> dict:
    return {alias: columns[alias].column(FIRST_DOCUMENT).to_numpy()
            for alias in aliases if alias in columns}


def keeps(alias, document: int) -> bool:
    region = _REGION
    table = region.tables.get(alias) if isinstance(alias, str) else None
    if table is None:
        return True
    generation = region.hint.generation()
    found = region.keep.get(alias)
    if found is None or found[0] != generation:
        keep = np.asarray(region.hint.keep(table), dtype=bool)
        first = region.first.get(alias)
        if first is not None:
            any_copy = np.zeros(len(keep), dtype=bool)
            np.logical_or.at(any_copy, first, keep)
            keep = any_copy[first]
        found = region.keep[alias] = (generation, keep)
    return bool(found[1][document])


def hinting() -> bool:
    return bool(_REGION.tables)


def hinted(key) -> bool:
    return (isinstance(key, tuple) and len(key) == 2
            and not keeps(key[0], int(key[1])))


def hinted_out(keys: Sequence) -> Callable[[int], bool] | None:
    if not hinting():
        return None
    return lambda anchor: hinted(keys[anchor])
