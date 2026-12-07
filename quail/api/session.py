from __future__ import annotations

import os

import _quail_native

from quail.api.compile import SQLDialect
from quail.api.config import EngineConfig, resolve_model
from quail.api.context import as_provider, register_provider
from quail.api.query import QueryLike
from quail.builtins import built_in_registry
from quail.catalog import ArrowDatasetProvider, Catalog
from quail.common.expressions import CompileError
from quail.common.tokens import Tokenizer
from quail.extensions import ExtensionRegistry
from quail.physical.plan import Refusal, RefusalError
from quail.specs.files import resolve_model_path


class Session:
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
        return None if self._remote is None else self._remote.client.endpoint

    def close(self):
        if self._remote is not None:
            self._remote.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def register(self, name: str, table, id_col: str = "") -> None:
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

    def register_parquet(self, name: str, path: str, id_col: str = "") -> None:
        self._register_files(name, path, "parquet", id_col)

    def register_json(self, name: str, path: str, id_col: str = "") -> None:
        self._register_files(name, path, "json", id_col)

    def register_csv(self, name: str, path: str, id_col: str = "") -> None:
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
        if self._remote is None:
            raise RuntimeError(
                "get_run() needs a Session with an endpoint; a local "
                "session has no saved query records")
        return self._remote.run(query_id)

    @property
    def tokenizer_file(self) -> str:
        from quail.specs.files import tokenizer_file_in

        directory = self._tokenizer_directory or resolve_model_path(
            self.model.hf_name, self.model.revision, include_weights=False)
        return tokenizer_file_in(directory)

    @property
    def planner(self):
        if getattr(self, "_planner", None) is None:
            self._planner = _quail_native.NativePlanner(self.tokenizer_file)
        return self._planner

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from quail.specs.files import tokenizer_file_in

            directory = self._tokenizer_directory or resolve_model_path(
                self.model.hf_name, self.model.revision, include_weights=False)
            self._tokenizer = Tokenizer(tokenizer_file_in(directory))
        return self._tokenizer
