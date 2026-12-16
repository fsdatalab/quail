"""Registered tables and their providers."""

from .providers import (
    ADBC,
    INPUT_SEPARATOR,
    ODBC,
    ArrowDatasetProvider,
    Catalog,
    DocumentProvider,
    HuggingFaceProvider,
    MemoryTableProvider,
    ScanRequest,
    TableProvider,
    TableStatistics,
    table_name,
)

__all__ = [
    "ADBC",
    "INPUT_SEPARATOR",
    "ODBC",
    "ArrowDatasetProvider",
    "Catalog",
    "DocumentProvider",
    "HuggingFaceProvider",
    "MemoryTableProvider",
    "ScanRequest",
    "TableProvider",
    "TableStatistics",
    "table_name",
]
