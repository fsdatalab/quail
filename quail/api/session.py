"""Register tables and run queries, here or on Quail Server."""

from __future__ import annotations

import os
from dataclasses import replace
from functools import cached_property
from threading import RLock

import _quail_native

from quail.api.compile import SQLDialect, compile_message
from quail.api.config import EngineConfig, resolve_model
from quail.api.context import as_provider, register_provider
from quail.api.query import QueryLike
from quail.builtins import built_in_registry
from quail.catalog import (
    ADBC,
    ODBC,
    ArrowDatasetProvider,
    Catalog,
    Iceberg,
    attach_statement,
)
from quail.common.expressions import CompileError
from quail.common.tokens import Tokenizer
from quail.extensions import ExtensionRegistry
from quail.physical.plan import Refusal, RefusalError
from quail.specs.files import resolve_model_path


class Session:
    """Register tables and run queries, here or on Quail Server.

    Without ``endpoint`` every query runs in this process. With one,
    such as ``grpc://127.0.0.1:8642``, ``register`` uploads each table
    to the server over Arrow Flight, ``attach`` has the server open the
    database, ``sql`` returns a query that
    ``submit()`` sends there, and ``get_run`` reattaches to a submitted
    query by id. The query API is the same either way.
    """

    def __init__(self, config: EngineConfig, *,
                 tokenizer: str | os.PathLike | None = None,
                 registry: ExtensionRegistry | None = None,
                 endpoint: str | None = None):
        self.registry = registry or built_in_registry()
        model = resolve_model(config.model, self.registry.models)
        if isinstance(model, Refusal):
            raise RefusalError(model)
        if config.decider_attention is not None:
            if not model.is_decider:
                raise ValueError("decider_attention requires a Decider model")
            if config.decider_attention not in ("native", "two_block"):
                raise ValueError(
                    "decider_attention must be native or two_block")
            model = replace(model, decider_attention=config.decider_attention)
        if config.image_max_pixels is not None:
            if not model.image_max_pixels:
                raise ValueError("image_max_pixels requires a vision model")
            floor = max(1, model.image_min_pixels)
            if config.image_max_pixels < floor:
                raise ValueError(
                    f"image_max_pixels must be at least {floor}, "
                    f"got {config.image_max_pixels}")
            cap = min(config.image_max_pixels, model.image_max_pixels)
            model = replace(model, image_cap_pixels=cap)
        self.config = config
        self.model = model
        self.device = self.registry.device(config.device)
        try:
            backend = self.registry.backend(config.backend)
        except ValueError as error:
            raise RefusalError(Refusal(
                reasons=(str(error),),
                constraint="unknown_backend",
                needed=1,
                available=0,
                unit="backends",
            )) from error
        support = backend.supports(model, self.device, config.gpus)
        if not support.supported:
            raise RefusalError(Refusal(
                reasons=(support.reason or
                         "unsupported backend configuration",),
                constraint="unsupported_backend_configuration",
                needed=1,
                available=0,
                unit="configurations",
            ))
        self.catalog = Catalog()
        self._tokenizer_directory = tokenizer
        self._tokenizer = None
        self._planner = None
        self._tokenizer_lock = RLock()
        self._remote = None
        self.datafusion = None
        if endpoint is not None:
            from quail.remote.client import RemoteConnection

            self._remote = RemoteConnection(endpoint)
        else:
            self.datafusion = _quail_native.DataFusionContext()

    @property
    def endpoint(self) -> str | None:
        """The Quail Server this session submits to, or None."""
        return None if self._remote is None else self._remote.client.endpoint

    def close(self):
        """Release the local tables and their database connections.

        Closing a remote session drops the tables it registered. The
        server keeps the attached databases and every submitted query,
        and a submitted query still reads the session's tables.
        """
        if self._remote is not None:
            self._remote.close()
        self.datafusion = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def register(self, name: str, table, id_col: str = "") -> None:
        """Register a table under ``name``.

        Args:
            name: The table's name in SQL.
            table: A ``TableProvider``, such as ``DocumentProvider``
                returns; a pyarrow Table, Dataset, or RecordBatchReader;
                any object with ``__arrow_c_stream__``; or a
                datafusion-python table, any object with
                ``__datafusion_table_provider__``.
            id_col: The column that identifies each row of a table that
                is not a ``TableProvider``; Quail numbers the rows
                without one.

        A remote session uploads the table's rows to the server, where
        only the session's queries read them.
        """
        if isinstance(table, ADBC | ODBC | Iceberg):
            raise TypeError(
                "register takes a table; attach a database or catalog with "
                "Session.attach")
        if hasattr(table, "__datafusion_table_provider__"):
            if self._remote is None:
                self.datafusion.register_foreign(name, table)
                return
            reader = _quail_native.DataFusionContext()
            reader.register_foreign(name, table)
            table = reader.read(name)
        provider = as_provider(table, id_col)
        self.catalog.register(name, provider)
        try:
            if self._remote is not None:
                self._remote.register(name, provider)
            else:
                register_provider(self.datafusion, name, provider)
        except Exception:
            del self.catalog.providers[name]
            raise

    def attach(self, name: str, database: ADBC | ODBC | Iceberg) -> None:
        """Attach a database or Iceberg catalog under ``name``.

        Use ``shop.reviews`` or ``shop.sales.reviews`` for a database, or
        ``lake.namespace.table`` for an Iceberg catalog. Quail opens each
        table when a query names it. In a remote session the server opens
        the database or catalog, with the server's drivers, files, and
        network.

        Args:
            name: The database or catalog name in SQL.
            database: A ``quail.ADBC``, ``quail.ODBC``, or ``quail.Iceberg``.
        """
        statement = attach_statement(name, database)
        if self._remote is None:
            try:
                self.datafusion.attach(statement)
            except RuntimeError as error:
                raise RuntimeError(compile_message(error, statement)) from None
            return
        try:
            self.sql(statement).collect()
        except CompileError as error:
            raise RuntimeError(str(error)) from None

    def register_parquet(self, name: str, path: str, id_col: str = "") -> None:
        """Register the Parquet file or folder at ``path``.

        ``id_col`` is as ``register`` has it. DataFusion reads local
        files itself; a remote session uploads the rows.
        """
        self._register_files(name, path, "parquet", id_col)

    def register_json(self, name: str, path: str, id_col: str = "") -> None:
        """Register the newline-delimited JSON file or folder at ``path``.

        ``id_col`` is as ``register`` has it.
        """
        self._register_files(name, path, "json", id_col)

    def register_csv(self, name: str, path: str, id_col: str = "") -> None:
        """Register the CSV file or folder at ``path``.

        The first line of each file names its columns. ``id_col`` is as
        ``register`` has it.
        """
        self._register_files(name, path, "csv", id_col)

    def _register_files(self, name: str, path: str, file_format: str,
                        id_col: str) -> None:
        import pyarrow.dataset as ds

        dataset = ds.dataset(os.fspath(path), format=file_format)
        if id_col and id_col not in dataset.schema.names:
            raise CompileError(
                f"id column {id_col!r} not in {path!r}, whose columns are "
                f"{tuple(dataset.schema.names)}")
        self.register(name, ArrowDatasetProvider(dataset, id_col, file_format))

    def sql(self, text: str, order: str | None = None,
            dialect: SQLDialect | str = SQLDialect.SNOWFLAKE) -> QueryLike:
        """Compile SQL locally or prepare it for remote execution.

        Returns:
            A ``Query`` that this process plans and runs, or a
            ``RemoteQuery`` the server plans when ``schema``,
            ``collect()``, ``explain()``, or ``submit()`` runs.

        Raises:
            CompileError: The SQL does not plan locally.
            ValueError: ``order`` is given on a remote session; the
                server chooses each query's order.
        """
        if self._remote is not None:
            from quail.remote.client import RemoteQuery

            if order is not None:
                raise ValueError("a remote session does not take order")
            return RemoteQuery(self, text, dialect=SQLDialect(dialect).value)
        from quail.api.query import Query

        query = Query(self, text, SQLDialect(dialect).value, order=order)
        query.bound_whole()
        return query

    def get_run(self, query_id: str):
        """Return the run of a query the server already has, by its id."""
        if self._remote is None:
            raise RuntimeError(
                "get_run() needs a Session with an endpoint; a local "
                "session has no saved query records")
        return self._remote.run(query_id)

    @cached_property
    def tokenizer_file(self) -> str:
        """Return the path of the model's ``tokenizer.json``."""
        from quail.specs.files import tokenizer_file_in

        directory = self._tokenizer_directory or resolve_model_path(
            self.model.hf_name, self.model.revision, include_weights=False)
        return tokenizer_file_in(directory)

    @property
    def planner(self):
        """Return the Rust planner of this session's regions, made when first used.

        It tokenizes with the session's ``tokenizer.json`` and keeps the
        token stores of the tables its queries read whole.
        """
        with self._tokenizer_lock:
            if self._planner is None:
                self._planner = _quail_native.NativePlanner.from_tokenizer(
                    self.tokenizer)
            return self._planner

    @property
    def tokenizer(self):
        """Return the model's tokenizer, loading it when first used.

        It reads the ``tokenizer.json`` in the directory the session was
        given, or else the model's. The encoder's ``decode`` attribute
        returns a token id list's text as bytes; the planner uses it to
        find the word each label token starts.
        """
        with self._tokenizer_lock:
            if self._tokenizer is None:
                self._tokenizer = Tokenizer(self.tokenizer_file)
            return self._tokenizer
