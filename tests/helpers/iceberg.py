"""Local Iceberg REST catalog test fixture backed by PyIceberg SqlCatalog."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import pyarrow as pa
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.exceptions import NoSuchNamespaceError, NoSuchTableError
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.transforms import IdentityTransform
from pyiceberg.types import DateType, DoubleType, LongType, NestedField, StringType


class LocalIcebergRestCatalog:
    """In-process Iceberg REST catalog backed by a local PyIceberg SqlCatalog."""

    def __init__(self, root: Path, catalog_name: str = "lake"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.catalog_name = catalog_name
        self.db_path = self.root / "catalog.db"
        self.warehouse = self.root / "warehouse"
        self.warehouse.mkdir(exist_ok=True)
        self.catalog = SqlCatalog(
            catalog_name,
            **{
                "uri": f"sqlite:///{self.db_path}",
                "warehouse": f"file://{self.warehouse}",
            },
        )
        self.load_table_calls = 0
        self.table_credentials: dict = {}
        self._server = self._start_server()

    @property
    def uri(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    @property
    def warehouse_uri(self) -> str:
        return f"file://{self.warehouse}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def create_reviews_table(
        self,
        namespace: str,
        name: str,
        batches: list[pa.Table],
    ):
        """Create a day-partitioned reviews table and append ``batches``."""
        self.catalog.create_namespace_if_not_exists(namespace)
        schema = Schema(
            NestedField(1, "id", StringType(), required=False),
            NestedField(2, "day", DateType(), required=False),
            NestedField(3, "rating", LongType(), required=False),
            NestedField(4, "body", StringType(), required=False),
        )
        spec = PartitionSpec(
            PartitionField(
                source_id=2,
                field_id=1000,
                transform=IdentityTransform(),
                name="day",
            )
        )
        table = self.catalog.create_table(
            f"{namespace}.{name}", schema=schema, partition_spec=spec
        )
        for batch in batches:
            table.append(batch)
        return table

    def create_simple_table(self, namespace: str, name: str, data: pa.Table):
        """Create an unpartitioned table from an Arrow table."""
        self.catalog.create_namespace_if_not_exists(namespace)
        table = self.catalog.create_table(f"{namespace}.{name}", schema=data.schema)
        table.append(data)
        return table

    def add_column_and_append(
        self,
        namespace: str,
        name: str,
        column: str,
        data: pa.Table,
    ):
        """Evolve the table schema by adding ``column`` and append ``data``."""
        table = self.catalog.load_table(f"{namespace}.{name}")
        with table.update_schema() as update:
            update.add_column(column, StringType())
        table = self.catalog.load_table(f"{namespace}.{name}")
        table.append(data)
        return table

    def _start_server(self) -> ThreadingHTTPServer:
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def _send_json(self, status: int, payload: dict) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _not_found(self, kind: str, message: str) -> None:
                self._send_json(
                    404,
                    {"error": {"message": message, "type": kind, "code": 404}},
                )

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                parts = [unquote(p) for p in path.strip("/").split("/") if p]
                if parts == ["v1", "config"]:
                    self._send_json(200, {"defaults": {}, "overrides": {}})
                    return
                if parts == ["v1", "namespaces"]:
                    namespaces = [list(ns) for ns in fixture.catalog.list_namespaces()]
                    self._send_json(200, {"namespaces": namespaces})
                    return
                is_ns = parts[:2] == ["v1", "namespaces"]
                if is_ns and len(parts) == 4 and parts[3] == "tables":
                    try:
                        tables = fixture.catalog.list_tables(parts[2])
                    except NoSuchNamespaceError as error:
                        self._not_found("NoSuchNamespaceException", str(error))
                        return
                    identifiers = [
                        {"namespace": list(ident[:-1]), "name": ident[-1]}
                        for ident in tables
                    ]
                    self._send_json(200, {"identifiers": identifiers})
                    return
                if is_ns and len(parts) == 5 and parts[3] == "tables":
                    fixture.load_table_calls += 1
                    try:
                        table = fixture.catalog.load_table((parts[2], parts[4]))
                    except (NoSuchTableError, NoSuchNamespaceError) as error:
                        self._not_found("NoSuchTableException", str(error))
                        return
                    self._send_json(
                        200,
                        {
                            **fixture.table_credentials,
                            "metadata-location": table.metadata_location,
                            "metadata": table.metadata.model_dump(
                                mode="json", by_alias=True
                            ),
                        },
                    )
                    return
                self._not_found("NotFoundException", f"Unknown path: {path}")

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server


__all__ = ["DateType", "DoubleType", "LocalIcebergRestCatalog", "LongType"]
