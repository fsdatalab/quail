"""Register tables and run queries, here or on Quail Server."""

from __future__ import annotations

import os

import _quail_native

from quail.api.compile import SQLDialect
from quail.api.config import EngineConfig, resolve_model
from quail.api.context import as_provider, register_provider
from quail.api.query import QueryLike
from quail.builtins import built_in_registry
from quail.catalog import ADBC, ODBC, ArrowDatasetProvider, Catalog
from quail.common.expressions import CompileError
from quail.common.tokens import Tokenizer
from quail.extensions import ExtensionRegistry
from quail.physical.plan import Refusal, RefusalError
from quail.specs.files import resolve_model_path


class Session:
    """Register tables and run queries, here or on Quail Server.

    Without ``endpoint`` every query runs in this process. With one,
    such as ``grpc://127.0.0.1:8642``, ``register`` uploads each table
    to the server over Arrow Flight, ``sql`` returns a query that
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
        self._remote = None
        self.datafusion = None
        if endpoint is not None:
            from quail.remote.client import RemoteConnection

            self._remote = RemoteConnection(endpoint)
        else:
            self.datafusion = _quail_native.DataFusionContext()
            _ = self.tokenizer

    @property
    def endpoint(self) -> str | None:
        """The Quail Server this session submits to, or None."""
        return None if self._remote is None else self._remote.client.endpoint

    def close(self):
        """Release the local tables and their database connections.

        Closing a remote session closes its connection only; the
        server keeps its tables and every submitted query.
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
            table: An ``ADBC`` or ``ODBC`` table, a ``TableProvider``, a PyArrow
                Table, Dataset, or RecordBatchReader, or an object with
                ``__arrow_c_stream__`` or ``__datafusion_table_provider__``.
            id_col: The column that identifies each row of a table that
                is not a ``TableProvider``; Quail numbers the rows
                without one.

        Each query of a local session reads a database table's current
        rows. A remote session uploads the table's rows to the server.
        """
        database = isinstance(table, ADBC | ODBC)
        if database and table.table is None:
            raise ValueError(
                "register reads one table: name it with table=, or attach "
                "the whole database with Session.attach")
        if database or hasattr(table, "__datafusion_table_provider__"):
            reader = (self.datafusion if self._remote is None
                      else _quail_native.DataFusionContext())
            if database:
                reader.register_database(name, table, id_col or None)
            else:
                reader.register_foreign(name, table)
            if self._remote is not None:
                self._remote.register(
                    name, as_provider(reader.read(name), id_col))
            return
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

    def attach(self, name: str, database: ADBC | ODBC) -> None:
        """Attach a database, so SQL reads any of its tables.

        SQL names a table as ``name.schema.table``, such as
        ``shop.public.reviews``. Each query reads the table's current
        columns and rows.

        Args:
            name: The database's name in SQL.
            database: A ``quail.ADBC`` or ``quail.ODBC`` without ``table``.

        Raises:
            ValueError: ``database`` names a table, or the session has
                an endpoint; a remote session registers each table.
        """
        if database.table is not None:
            raise ValueError("attach reads every table: omit table=")
        if self._remote is not None:
            raise ValueError(
                "a remote session cannot attach a database; register each table")
        self.datafusion.attach_database(name, database)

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
        """Compile SQL locally or prepare it for remote submission.

        Returns:
            A ``Query`` that this process plans and runs, or a
            ``RemoteQuery`` the server compiles when the session has an
            endpoint.

        Raises:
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

    @property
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
        if getattr(self, "_planner", None) is None:
            self._planner = _quail_native.NativePlanner(self.tokenizer_file)
        return self._planner

    @property
    def tokenizer(self):
        """Return the model's tokenizer, loading it when first used.

        It reads the ``tokenizer.json`` in the directory the session was
        given, or else the model's. The encoder's ``decode`` attribute
        returns a token id list's text as bytes; the planner uses it to
        find the word each label token starts.
        """
        if self._tokenizer is None:
            from quail.specs.files import tokenizer_file_in

            directory = self._tokenizer_directory or resolve_model_path(
                self.model.hf_name, self.model.revision, include_weights=False)
            self._tokenizer = Tokenizer(tokenizer_file_in(directory))
        return self._tokenizer
