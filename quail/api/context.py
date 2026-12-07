from __future__ import annotations

import json
import os
from collections.abc import Callable

import pyarrow as pa

from quail.api.compile import DATAFUSION_DIALECTS, compile_message
from quail.api.engine import Engine, engine_description
from quail.catalog import (
    ArrowDatasetProvider,
    MemoryTableProvider,
    ScanRequest,
    TableProvider,
)
from quail.common.expressions import CompileError


def ipc_bytes(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


def local_files(provider: TableProvider) -> list[str] | None:
    if not getattr(provider, "file_format", ""):
        return None
    dataset = provider.dataset
    if dataset.filesystem.type_name != "local":
        return None
    files = [os.path.abspath(path) for path in dataset.files]
    return files if files == sorted(files) else None


def as_provider(table, id_col: str = "") -> TableProvider:
    import pyarrow.dataset as ds

    if hasattr(table, "scan") and hasattr(table, "content_identity"):
        return table
    if isinstance(table, ds.Dataset):
        return ArrowDatasetProvider(table, id_col)
    if not isinstance(table, pa.Table) and hasattr(table, "__arrow_c_stream__"):
        table = pa.table(table)
    if isinstance(table, pa.Table):
        if id_col and id_col not in table.column_names:
            raise CompileError(
                f"id column {id_col!r} not in table schema {tuple(table.column_names)}")
        return MemoryTableProvider(table, id_col)
    raise TypeError(
        "register takes a TableProvider, a pyarrow Table, Dataset, or "
        "RecordBatchReader, an object with __arrow_c_stream__, or a "
        f"datafusion-python table; got {type(table).__name__}")


def register_provider(datafusion, name: str, provider: TableProvider) -> None:
    id_column = getattr(provider, "id_col", None) or None
    identity = provider.content_identity()
    schema = ipc_bytes(provider.schema().empty_table())
    if isinstance(provider, MemoryTableProvider):
        datafusion.register_batches(name, provider.table, id_column, identity)
        return
    files = local_files(provider)
    if files is not None:
        datafusion.register_files(name, provider.file_format, files, schema,
                                  id_column, identity)
        return

    def scan(columns: list[str]) -> pa.RecordBatchReader:
        return provider.scan(ScanRequest(columns=tuple(columns)))

    datafusion.register(name, schema, scan, id_column, identity)


class SessionContext:
    def __init__(self, session, physical_executor: Callable | None = None, *,
                 order: str | None = None, run_query: Callable | None = None,
                 workers=None):
        from _quail_native import NativeSession

        self.session = session
        if workers is None:
            engine = Engine(session, physical_executor, order=order,
                            run_query=run_query)
            self._native = NativeSession(engine, session.planner, session.datafusion)
        else:
            description = engine_description(Engine(session, order=order))
            self._native = NativeSession.on_workers(
                workers, json.dumps(description), session.planner, session.datafusion)

    def register(self, name: str, table, id_col: str = "") -> None:
        self.session.register(name, table, id_col)

    def sql(self, text: str, dialect: str = "snowflake") -> pa.Table:
        try:
            return self._native.sql(text, DATAFUSION_DIALECTS[dialect])
        except RuntimeError as error:
            raise RuntimeError(compile_message(error, text)) from None

    def when_ready(self, ready: Callable | None) -> None:
        self._native.when_ready(ready)

    def take_regions(self) -> list:
        return self._native.take_regions()

    def region_plans(self, text: str) -> list[dict]:
        from quail.common.expressions import CompileError

        model = self.session.model
        try:
            derived, _ = self._native.region_plans(text, tuple(model.turn),
                                                 model.prompt_layout)
        except RuntimeError as error:
            raise CompileError(compile_message(error, text)) from None
        regions = []
        for found, message, _ in derived:
            if message is not None:
                raise CompileError(message)
            regions.append(json.loads(found))
        return regions

    def explain(self, text: str, dialect: str = "snowflake") -> str:
        try:
            return self._native.explain(text, DATAFUSION_DIALECTS[dialect])
        except RuntimeError as error:
            raise RuntimeError(compile_message(error, text)) from None
