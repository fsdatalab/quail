"""Table providers and the session catalog."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import pyarrow as pa

from quail.common.expressions import CompileError

INPUT_SEPARATOR = "@"


@dataclass(frozen=True, kw_only=True)
class ADBC:
    """A database that ``Session.attach`` reads through an ADBC driver.

    Args:
        uri: The database address or a connection profile such as
            ``profile://shop.toml``.
        driver: The driver's name, or the path of its shared library.
        db_kwargs: The driver's other options, such as ``username``.

    Raises:
        ValueError: Neither ``driver`` nor the scheme of ``uri`` names
            a driver.
    """

    uri: str | None = field(default=None, repr=False)
    driver: str | None = None
    db_kwargs: dict[str, str] | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.driver is None and ":" not in (self.uri or ""):
            raise ValueError(
                "ADBC takes a driver, or a uri whose scheme names one, such "
                "as postgresql://localhost/shop")


@dataclass(frozen=True)
class ODBC:
    """A database that ``Session.attach`` reads through an ODBC driver.

    Args:
        connection_string: The ODBC connection string, as
            ``pyodbc.connect`` takes it.
    """

    connection_string: str = field(repr=False)


ICEBERG_CATALOG_TYPES = ("rest", "glue", "s3tables", "hms", "sql")


@dataclass(frozen=True, kw_only=True)
class Iceberg:
    """An Apache Iceberg catalog that ``Session.attach`` reads.

    Args:
        type: The catalog type: ``rest``, ``glue``, ``s3tables``, ``hms``,
            or ``sql``.
        uri: The catalog address, such as a REST endpoint or SQLite URI.
        warehouse: The warehouse location or identifier.
        properties: Catalog and object-storage properties passed to
            iceberg-rust, such as ``token`` or ``s3.region``. SQL catalogs
            require ``{"sql.allow-catalog-init": "true"}`` because the driver
            can create or migrate catalog tables during attachment.

    Raises:
        ValueError: ``type`` is not a supported Iceberg catalog type, or a
            required ``uri`` is missing.
    """

    type: str = "rest"
    uri: str | None = field(default=None, repr=False)
    warehouse: str | None = field(default=None, repr=False)
    properties: dict[str, str] | None = field(default=None, repr=False)

    def __post_init__(self):
        kind = self.type.strip().lower()
        if kind not in ICEBERG_CATALOG_TYPES:
            supported = ", ".join(ICEBERG_CATALOG_TYPES)
            raise ValueError(
                f"Unsupported Iceberg catalog type {self.type!r}; "
                f"expected one of: {supported}")
        props = self.properties or {}
        if kind in ("rest", "hms", "sql") and not (self.uri or props.get("uri")):
            raise ValueError(f"Iceberg {kind} catalog requires a uri")


def attach_statement(name: str, database: ADBC | ODBC | Iceberg) -> str:
    """Return the ``ATTACH`` statement that attaches ``database`` as ``name``."""
    def quoted(text: str, mark: str = "'") -> str:
        return mark + text.replace(mark, mark * 2) + mark

    if isinstance(database, ODBC):
        uri, options = database.connection_string, {"type": "odbc"}
    elif isinstance(database, Iceberg):
        uri = database.uri or ""
        options = {str(key): str(value)
                   for key, value in (database.properties or {}).items()}
        if database.warehouse is not None:
            options["warehouse"] = database.warehouse
        options["type"] = f"iceberg_{database.type.strip().lower()}"
    else:
        uri, options = database.uri or "", dict(database.db_kwargs or {})
        if database.driver is not None:
            options["type"] = database.driver
    listed = ", ".join(f"{quoted(option, chr(34))} {quoted(value)}"
                       for option, value in options.items())
    return (f"ATTACH {quoted(uri)} AS {quoted(name, chr(34))}"
            + (f" ({listed})" if listed else ""))


def table_name(provider: str) -> str:
    """Return the registered table a scanned provider reads."""
    return provider.split(INPUT_SEPARATOR, 1)[0]


@dataclass(frozen=True)
class ScanRequest:
    """Columns and ordinary restrictions requested from a table."""

    columns: tuple[str, ...]
    filter: Any = None
    limit: int | None = None
    batch_rows: int = 65_536


@dataclass(frozen=True)
class TableStatistics:
    """Statistics available without reading table values."""

    num_rows: int | None = None
    num_bytes: int | None = None


class TableProvider(Protocol):
    """Source of bounded Arrow record batches."""

    id_col: str

    @property
    def columns(self) -> tuple[str, ...]: ...

    def schema(self) -> pa.Schema: ...

    def content_identity(self) -> str: ...

    def statistics(self) -> TableStatistics: ...

    def scan(self, request: ScanRequest) -> pa.RecordBatchReader: ...


def _check_request(schema: pa.Schema, request: ScanRequest) -> None:
    missing = [name for name in request.columns
               if name not in schema.names]
    if missing:
        raise CompileError(
            f"columns {missing} not in schema {tuple(schema.names)}")
    if request.limit is not None and request.limit < 0:
        raise ValueError("scan limit cannot be negative")
    if request.batch_rows <= 0:
        raise ValueError("scan batch_rows must be positive")


def _table_reader(table: pa.Table, batch_rows: int) -> pa.RecordBatchReader:
    return pa.RecordBatchReader.from_batches(
        table.schema, table.to_batches(max_chunksize=batch_rows)
    )


@dataclass(frozen=True)
class ArrowDatasetProvider:
    """Table provider backed by a PyArrow dataset.

    ``file_format`` is "parquet", "arrow", "json", or "csv" when the
    dataset reads every row of its files and nothing else, so DataFusion
    can read the files itself; empty otherwise.
    """

    dataset: Any
    id_col: str
    file_format: str = ""

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self.dataset.schema.names)

    def schema(self) -> pa.Schema:
        return self.dataset.schema

    def content_identity(self) -> str:
        return f"arrow:{id(self.dataset)}"

    def statistics(self) -> TableStatistics:
        return TableStatistics(num_rows=int(self.dataset.count_rows()))

    def scan(self, request: ScanRequest) -> pa.RecordBatchReader:
        _check_request(self.dataset.schema, request)
        scanner = self.dataset.scanner(
            columns=list(request.columns),
            filter=request.filter,
            batch_size=request.batch_rows,
        )
        if request.limit is None:
            return scanner.to_reader()
        return _table_reader(scanner.head(request.limit), request.batch_rows)


@dataclass(frozen=True)
class HuggingFaceProvider:
    """Table provider backed by a Hugging Face dataset."""

    dataset_name: str
    id_col: str
    split: str = "train"
    config: str = ""
    arrow_schema: pa.Schema = field(
        default_factory=lambda: pa.schema([])
    )
    revision: str = ""

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self.arrow_schema.names)

    def schema(self) -> pa.Schema:
        return self.arrow_schema

    def content_identity(self) -> str:
        value = repr((
            self.dataset_name,
            self.config,
            self.split,
            str(self.arrow_schema),
            self.revision,
        )).encode("utf-8")
        return "hf:" + hashlib.sha256(value).hexdigest()

    def statistics(self) -> TableStatistics:
        from datasets import load_dataset_builder

        builder = load_dataset_builder(
            self.dataset_name, self.config or None,
            revision=self.revision or None,
        )
        split = (builder.info.splits or {}).get(self.split)
        count = None if split is None else int(split.num_examples)
        num_bytes = None if split is None else int(split.num_bytes)
        return TableStatistics(count, num_bytes)

    def scan(self, request: ScanRequest) -> pa.RecordBatchReader:
        _check_request(self.arrow_schema, request)
        from datasets import load_dataset

        dataset = load_dataset(
            self.dataset_name,
            self.config or None,
            split=self.split,
            revision=self.revision or None,
        )
        table = dataset.data.table.select(request.columns)
        if request.filter is not None:
            raise ValueError(
                "Hugging Face provider does not support filter pushdown")
        if request.limit is not None:
            table = table.slice(0, request.limit)
        return _table_reader(table, request.batch_rows)


@dataclass(frozen=True)
class MemoryTableProvider:
    """Table provider backed by one in memory Arrow table."""

    table: pa.Table
    id_col: str
    identity: str = "memory"

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self.table.schema.names)

    def schema(self) -> pa.Schema:
        return self.table.schema

    def content_identity(self) -> str:
        return f"{self.identity}:{id(self.table)}"

    def statistics(self) -> TableStatistics:
        return TableStatistics(self.table.num_rows, self.table.nbytes)

    def scan(self, request: ScanRequest) -> pa.RecordBatchReader:
        _check_request(self.table.schema, request)
        if request.filter is not None:
            raise ValueError(
                "memory provider does not support filter pushdown")
        table = self.table.select(request.columns)
        if request.limit is not None:
            table = table.slice(0, request.limit)
        return _table_reader(table, request.batch_rows)


class DocumentProvider:
    """Factories for built in table providers."""

    @classmethod
    def from_dataset(cls, dataset, id_col: str) -> ArrowDatasetProvider:
        """Create a provider for an Arrow dataset."""
        import pyarrow.dataset as ds

        if not isinstance(dataset, ds.Dataset):
            raise TypeError(
                "dataset must be a pyarrow.dataset.Dataset, got "
                f"{type(dataset).__name__}")
        columns = tuple(dataset.schema.names)
        if id_col not in columns:
            raise CompileError(
                f"id column {id_col!r} not in dataset schema {columns}")
        return ArrowDatasetProvider(dataset, id_col)

    @classmethod
    def from_parquet(
        cls, path: str | Sequence[str], id_col: str
    ) -> ArrowDatasetProvider:
        """Create a provider for a Parquet file or directory."""
        import pyarrow.dataset as ds

        dataset = ds.dataset(path, format="parquet")
        return replace(cls.from_dataset(dataset, id_col=id_col),
                       file_format="parquet")

    @classmethod
    def from_ipc(cls, path: str, id_col: str) -> ArrowDatasetProvider:
        """Create a provider for an Arrow IPC file."""
        import pyarrow.dataset as ds

        return replace(cls.from_dataset(ds.dataset(path, format="ipc"), id_col),
                       file_format="arrow")

    @classmethod
    def from_hf(
        cls,
        dataset: str,
        id_col: str,
        split: str = "train",
        config: str = "",
        revision: str = "",
    ) -> HuggingFaceProvider:
        """Create a provider for a Hugging Face dataset.

        Args:
            dataset: The dataset repository name.
            id_col: The column that identifies each document.
            split: The split to read.
            config: The dataset configuration, when it has more than one.
            revision: A dataset commit hash. Empty reads the current head;
                a remote Session needs a fixed revision and resolves the
                head to one at registration.
        """
        from datasets import load_dataset_builder

        builder = load_dataset_builder(dataset, config or None,
                                       revision=revision or None)
        features = builder.info.features
        schema = getattr(features, "arrow_schema", None)
        if schema is None:
            schema = pa.schema([
                pa.field(name, pa.string()) for name in features
            ])
        columns = tuple(schema.names)
        if id_col not in columns:
            raise CompileError(
                f"id column {id_col!r} not in dataset features {columns}")
        return HuggingFaceProvider(
            dataset_name=dataset,
            id_col=id_col,
            split=split,
            config=config,
            arrow_schema=schema,
            revision=revision,
        )

    @classmethod
    def from_table(
        cls, table: pa.Table, id_col: str, identity: str = "memory"
    ) -> MemoryTableProvider:
        """Create a provider for an in memory Arrow table."""
        if id_col not in table.schema.names:
            raise CompileError(
                f"id column {id_col!r} not in table schema "
                f"{tuple(table.schema.names)}")
        return MemoryTableProvider(table, id_col, identity)


@dataclass
class Catalog:
    providers: dict[str, TableProvider] = field(default_factory=dict)

    def register(self, name: str, provider: TableProvider) -> None:
        if INPUT_SEPARATOR in name:
            raise CompileError(
                f"table name {name!r} has {INPUT_SEPARATOR!r}, which Quail keeps "
                "for the inputs of model regions")
        if name in self.providers:
            raise CompileError(f"provider {name!r} is already registered")
        self.providers[name] = provider

    def get(self, name: str) -> TableProvider:
        if name not in self.providers:
            raise CompileError(
                f"unknown provider {name!r}; registered: "
                f"{sorted(self.providers)}")
        return self.providers[name]

    def __contains__(self, name: str) -> bool:
        return name in self.providers
