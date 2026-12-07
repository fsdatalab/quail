import base64
import json
from contextlib import closing

import _quail_native
import pyarrow as pa
from pyarrow import compute as pc

from quail.catalog import (
    INPUT_SEPARATOR,
    Catalog,
    MemoryTableProvider,
    ScanRequest,
    table_name,
)


def input_scans(facts: dict, catalog) -> dict:
    return {scan["provider"]: scan for scan in facts["scans"]
            if scan["provider"] not in catalog}


def scan_schema(scan: dict) -> pa.Schema:
    return pa.ipc.read_schema(pa.py_buffer(base64.b64decode(scan["schema_ipc"])))


def source_rows(catalog, name: str, table) -> pa.Array | None:
    base = table_name(name)
    if table is None or INPUT_SEPARATOR not in name or base not in catalog:
        return None
    provider = catalog.get(base)
    id_col = getattr(provider, "id_col", "")
    if not id_col or id_col not in table.column_names:
        return None
    with closing(provider.scan(ScanRequest(columns=(id_col,)))) as reader:
        ids = reader.read_all().column(id_col)
    return pc.index_in(table.column(id_col), value_set=ids).cast(pa.int32())


def region_query(session, operators: str, *, tables: dict | None = None,
                 keep_order: bool = False, **options):
    from quail.api.query import RegionQuery

    scans = input_scans(json.loads(_quail_native.region_facts(operators)),
                        session.catalog)
    if not scans:
        return RegionQuery(session, operators, **options)
    providers = dict(session.catalog.providers)
    rows = {}
    for name, scan in scans.items():
        if tables is not None and name in tables:
            table = tables[name]
            found = source_rows(session.catalog, name, table)
            if found is not None and keep_order:
                rows[name] = found
            elif found is not None:
                order = pc.sort_indices(found)
                table, rows[name] = table.take(order), pc.take(found, order)
        else:
            table = scan_schema(scan).empty_table()
        providers[name] = MemoryTableProvider(table, id_col="",
                                              identity=f"input:{name}")
    catalog = Catalog(providers)
    query = RegionQuery(session, operators, catalog=catalog, **options)
    query.source_rows = rows
    return query
