"""Local Iceberg v2 SQLite catalog fixture builder for CPU tests."""

from __future__ import annotations

import datetime
import json
import sqlite3
import struct
import uuid
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

_EPOCH = datetime.date(1970, 1, 1)
_AVRO_SYNC = b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10"


def _zigzag(value: int) -> bytes:
    encoded = (value << 1) ^ (value >> 63)
    out = bytearray()
    while (encoded & ~0x7F) != 0:
        out.append((encoded & 0x7F) | 0x80)
        encoded >>= 7
    out.append(encoded & 0x7F)
    return bytes(out)


def _avro_bytes(data: bytes) -> bytes:
    return _zigzag(len(data)) + data


def _avro_str(text: str) -> bytes:
    return _avro_bytes(text.encode("utf-8"))


def _avro_bool(value: bool) -> bytes:
    return b"\x01" if value else b"\x00"


def _avro_union(index: int, payload: bytes = b"") -> bytes:
    return _zigzag(index) + payload


def _avro_array(items: list[bytes]) -> bytes:
    if not items:
        return b"\x00"
    return _zigzag(len(items)) + b"".join(items) + b"\x00"


def _avro_map(items: dict[str, bytes]) -> bytes:
    if not items:
        return b"\x00"
    body = b"".join(_avro_str(k) + _avro_bytes(v) for k, v in items.items())
    return _zigzag(len(items)) + body + b"\x00"


def _write_avro_ocf(
    path: Path,
    schema: dict[str, Any],
    records: list[bytes],
    metadata: dict[str, str] | None = None,
) -> bytes:
    header_meta: dict[str, bytes] = {
        "avro.schema": json.dumps(schema).encode("utf-8"),
        "avro.codec": b"null",
    }
    for key, value in (metadata or {}).items():
        header_meta[key] = value.encode("utf-8")
    out = bytearray(b"Obj\x01")
    out.extend(_avro_map(header_meta))
    out.extend(_AVRO_SYNC)
    if records:
        block = b"".join(records)
        out.extend(_zigzag(len(records)))
        out.extend(_zigzag(len(block)))
        out.extend(block)
        out.extend(_AVRO_SYNC)
    raw = bytes(out)
    path.write_bytes(raw)
    return raw


def _iceberg_type(arrow_type: pa.DataType) -> tuple[str, str]:
    if pa.types.is_int32(arrow_type):
        return "int", "int"
    if pa.types.is_int64(arrow_type):
        return "long", "long"
    if pa.types.is_float64(arrow_type):
        return "double", "double"
    if pa.types.is_boolean(arrow_type):
        return "boolean", "boolean"
    if pa.types.is_date32(arrow_type):
        return "date", "int"
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return "string", "string"
    raise TypeError(f"Unsupported test column type: {arrow_type}")


def _encode_bound(value: Any, iceberg_type: str) -> bytes:
    if iceberg_type == "int":
        return struct.pack("<i", int(value))
    if iceberg_type == "long":
        return struct.pack("<q", int(value))
    if iceberg_type == "double":
        return struct.pack("<d", float(value))
    if iceberg_type == "boolean":
        return b"\x01" if value else b"\x00"
    if iceberg_type == "date":
        days = (value - _EPOCH).days if isinstance(value, datetime.date) else int(value)
        return struct.pack("<i", days)
    if iceberg_type == "string":
        return str(value).encode("utf-8")
    raise TypeError(f"Unsupported bound type: {iceberg_type}")


def _encode_partition_value(value: Any, avro_type: str) -> bytes:
    if value is None:
        return _avro_union(0)
    if avro_type in ("int", "long"):
        int_val = (
            (value - _EPOCH).days if isinstance(value, datetime.date) else int(value)
        )
        return _avro_union(1, _zigzag(int_val))
    if avro_type == "string":
        return _avro_union(1, _avro_str(str(value)))
    if avro_type == "boolean":
        return _avro_union(1, _avro_bool(bool(value)))
    raise TypeError(f"Unsupported partition Avro type: {avro_type}")


def _with_field_ids(table: pa.Table, field_ids: list[int] | None = None) -> pa.Table:
    ids = field_ids if field_ids is not None else list(range(1, len(table.schema) + 1))
    fields = [
        field.with_metadata({b"PARQUET:field_id": str(field_id).encode("ascii")})
        for field, field_id in zip(table.schema, ids, strict=True)
    ]
    return table.cast(pa.schema(fields))


def _kv_array(entries: list[tuple[int, bytes]], val_is_bytes: bool) -> bytes:
    encoded = [
        _zigzag(key) + (_avro_bytes(val) if val_is_bytes else _zigzag(val))
        for key, val in entries
    ]
    return _avro_union(1, _avro_array(encoded))


def _manifest_schema(partition_fields: list[dict[str, Any]]) -> dict[str, Any]:
    i64_map = {
        "type": "array",
        "logicalType": "map",
        "items": {
            "type": "record",
            "name": "k117_v118",
            "fields": [
                {"name": "key", "type": "int", "field-id": 117},
                {"name": "value", "type": "long", "field-id": 118},
            ],
        },
    }
    bytes_map = {
        "type": "array",
        "logicalType": "map",
        "items": {
            "type": "record",
            "name": "k125_v126",
            "fields": [
                {"name": "key", "type": "int", "field-id": 125},
                {"name": "value", "type": "bytes", "field-id": 126},
            ],
        },
    }
    return {
        "type": "record",
        "name": "manifest_entry",
        "fields": [
            {"name": "status", "type": "int", "field-id": 0},
            {"name": "snapshot_id", "type": ["null", "long"], "field-id": 1},
            {"name": "sequence_number", "type": ["null", "long"], "field-id": 3},
            {"name": "file_sequence_number", "type": ["null", "long"], "field-id": 4},
            {
                "name": "data_file",
                "field-id": 2,
                "type": {
                    "type": "record",
                    "name": "r2",
                    "fields": [
                        {"name": "content", "type": "int", "field-id": 134},
                        {"name": "file_path", "type": "string", "field-id": 100},
                        {"name": "file_format", "type": "string", "field-id": 101},
                        {
                            "name": "partition",
                            "field-id": 102,
                            "type": {
                                "type": "record",
                                "name": "r102",
                                "fields": partition_fields,
                            },
                        },
                        {"name": "record_count", "type": "long", "field-id": 103},
                        {"name": "file_size_in_bytes", "type": "long", "field-id": 104},
                        {
                            "name": "value_counts",
                            "type": ["null", i64_map],
                            "field-id": 109,
                        },
                        {
                            "name": "null_value_counts",
                            "type": ["null", i64_map],
                            "field-id": 110,
                        },
                        {
                            "name": "lower_bounds",
                            "type": ["null", bytes_map],
                            "field-id": 125,
                        },
                        {
                            "name": "upper_bounds",
                            "type": ["null", bytes_map],
                            "field-id": 128,
                        },
                    ],
                },
            },
        ],
    }


def _manifest_list_schema() -> dict[str, Any]:
    return {
        "type": "record",
        "name": "manifest_file",
        "fields": [
            {"name": "manifest_path", "type": "string", "field-id": 500},
            {"name": "manifest_length", "type": "long", "field-id": 501},
            {"name": "partition_spec_id", "type": "int", "field-id": 502},
            {"name": "content", "type": "int", "field-id": 517},
            {"name": "sequence_number", "type": "long", "field-id": 515},
            {"name": "min_sequence_number", "type": "long", "field-id": 516},
            {"name": "added_snapshot_id", "type": "long", "field-id": 503},
            {"name": "added_files_count", "type": "int", "field-id": 504},
            {"name": "existing_files_count", "type": "int", "field-id": 505},
            {"name": "deleted_files_count", "type": "int", "field-id": 506},
            {"name": "added_rows_count", "type": "long", "field-id": 512},
            {"name": "existing_rows_count", "type": "long", "field-id": 513},
            {"name": "deleted_rows_count", "type": "long", "field-id": 514},
            {
                "name": "partitions",
                "field-id": 507,
                "type": [
                    "null",
                    {
                        "type": "array",
                        "items": {
                            "type": "record",
                            "name": "r508",
                            "fields": [
                                {
                                    "name": "contains_null",
                                    "type": "boolean",
                                    "field-id": 509,
                                },
                                {
                                    "name": "contains_nan",
                                    "type": ["null", "boolean"],
                                    "field-id": 518,
                                },
                                {
                                    "name": "lower_bound",
                                    "type": ["null", "bytes"],
                                    "field-id": 510,
                                },
                                {
                                    "name": "upper_bound",
                                    "type": ["null", "bytes"],
                                    "field-id": 511,
                                },
                            ],
                        },
                    },
                ],
            },
        ],
    }


class LocalIcebergCatalog:
    """A local SQLite-backed Iceberg v2 catalog with Parquet data files."""

    def __init__(self, root: Path, catalog_name: str = "lake"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.catalog_name = catalog_name
        self.db_path = self.root / "catalog.db"
        self.warehouse = self.root / "warehouse"
        self.warehouse.mkdir(exist_ok=True)
        self._manifest_records: dict[tuple[str, str, int], list[bytes]] = {}
        self._init_db()

    @property
    def uri(self) -> str:
        return f"sqlite://{self.db_path}"

    @property
    def warehouse_uri(self) -> str:
        return f"file://{self.warehouse}"

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS iceberg_tables (
                    catalog_name VARCHAR(255) NOT NULL,
                    table_namespace VARCHAR(255) NOT NULL,
                    table_name VARCHAR(255) NOT NULL,
                    metadata_location VARCHAR(1000),
                    previous_metadata_location VARCHAR(1000),
                    iceberg_type VARCHAR(5),
                    PRIMARY KEY (catalog_name, table_namespace, table_name)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS iceberg_namespace_properties (
                    catalog_name VARCHAR(255) NOT NULL,
                    namespace VARCHAR(255) NOT NULL,
                    property_key VARCHAR(255),
                    property_value VARCHAR(1000),
                    PRIMARY KEY (catalog_name, namespace, property_key)
                )
            """)

    def create_namespace(self, namespace: str) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO iceberg_namespace_properties
                (catalog_name, namespace, property_key, property_value)
                VALUES (?, ?, ?, ?)
                """,
                (self.catalog_name, namespace, "exists", "true"),
            )

    def create_table(
        self,
        namespace: str,
        name: str,
        batches: list[pa.Table],
        *,
        partition_by: str | None = None,
        row_group_size: int | None = None,
        bare_paths: bool = False,
        snapshot_id: int = 1001,
        timestamp_ms: int = 1_700_000_000_000,
    ) -> dict[str, Any]:
        """Write Parquet files and commit a v2 Iceberg table into SQLite."""
        self.create_namespace(namespace)
        table_dir = self.warehouse / namespace.replace(".", "/") / name
        data_dir = table_dir / "data"
        meta_dir = table_dir / "metadata"
        data_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)

        schema = batches[0].schema
        iceberg_fields = []
        type_map: dict[int, tuple[str, str]] = {}
        for index, field in enumerate(schema):
            field_id = index + 1
            ic_type, avro_type = _iceberg_type(field.type)
            type_map[field_id] = (ic_type, avro_type)
            iceberg_fields.append({
                "id": field_id,
                "name": field.name,
                "required": not field.nullable,
                "type": ic_type,
            })

        iceberg_schema = {
            "type": "struct",
            "schema-id": 0,
            "fields": iceberg_fields,
        }
        partition_fields_spec: list[dict[str, Any]] = []
        if partition_by is not None:
            partition_col_index = schema.get_field_index(partition_by)
            source_id = partition_col_index + 1
            partition_fields_spec.append({
                "source-id": source_id,
                "field-id": 1000,
                "name": partition_by,
                "transform": "identity",
            })

        partition_spec = {"spec-id": 0, "fields": partition_fields_spec}

        def fmt_path(path: Path) -> str:
            return str(path) if bare_paths else f"file://{path}"

        ml_record, total_rows, data_files = self._write_manifest_files(
            data_dir=data_dir,
            meta_dir=meta_dir,
            batches=batches,
            iceberg_schema=iceberg_schema,
            partition_fields_spec=partition_fields_spec,
            snapshot_id=snapshot_id,
            sequence_number=1,
            file_prefix="part",
            row_group_size=row_group_size,
            fmt_path=fmt_path,
        )

        manifest_list_path = meta_dir / f"snap-{snapshot_id}.avro"
        _write_avro_ocf(
            manifest_list_path,
            _manifest_list_schema(),
            [ml_record],
            metadata={
                "snapshot-id": str(snapshot_id),
                "sequence-number": "1",
                "format-version": "2",
            },
        )

        metadata = {
            "format-version": 2,
            "table-uuid": str(uuid.uuid4()),
            "location": fmt_path(table_dir),
            "last-sequence-number": 1,
            "last-updated-ms": timestamp_ms,
            "last-column-id": len(schema),
            "current-schema-id": 0,
            "schemas": [iceberg_schema],
            "default-spec-id": 0,
            "partition-specs": [partition_spec],
            "last-partition-id": 1000 if partition_by is not None else 999,
            "default-sort-order-id": 0,
            "sort-orders": [{"order-id": 0, "fields": []}],
            "properties": {},
            "current-snapshot-id": snapshot_id,
            "refs": {
                "main": {"snapshot-id": snapshot_id, "type": "branch"},
            },
            "snapshots": [
                {
                    "sequence-number": 1,
                    "snapshot-id": snapshot_id,
                    "timestamp-ms": timestamp_ms,
                    "summary": {
                        "operation": "append",
                        "added-data-files": str(len(batches)),
                        "added-records": str(total_rows),
                        "total-data-files": str(len(batches)),
                        "total-records": str(total_rows),
                    },
                    "manifest-list": fmt_path(manifest_list_path),
                    "schema-id": 0,
                }
            ],
            "snapshot-log": [
                {"timestamp-ms": timestamp_ms, "snapshot-id": snapshot_id}
            ],
            "metadata-log": [],
        }

        metadata_path = meta_dir / "v1.metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self._manifest_records[(namespace, name, snapshot_id)] = [ml_record]

        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO iceberg_tables
                (catalog_name, table_namespace, table_name,
                 metadata_location, previous_metadata_location, iceberg_type)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    self.catalog_name,
                    namespace,
                    name,
                    fmt_path(metadata_path),
                    None,
                    "TABLE",
                ),
            )
        return {
            "metadata_path": metadata_path,
            "data_files": data_files,
            "snapshot_id": snapshot_id,
        }

    def _write_manifest_files(
        self,
        *,
        data_dir: Path,
        meta_dir: Path,
        batches: list[pa.Table],
        iceberg_schema: dict[str, Any],
        partition_fields_spec: list[dict[str, Any]],
        snapshot_id: int,
        sequence_number: int,
        file_prefix: str,
        row_group_size: int | None,
        fmt_path,
    ) -> tuple[bytes, int, list[Path]]:
        schema = batches[0].schema
        id_by_name = {f["name"]: f["id"] for f in iceberg_schema["fields"]}
        type_map: dict[int, tuple[str, str]] = {}
        field_ids = []
        for field in schema:
            field_id = id_by_name[field.name]
            field_ids.append(field_id)
            type_map[field_id] = _iceberg_type(field.type)

        partition_avro_fields: list[dict[str, Any]] = []
        partition_col_index: int | None = None
        if partition_fields_spec:
            pf = partition_fields_spec[0]
            partition_col_index = schema.get_field_index(pf["name"])
            ic_type, avro_type = type_map[pf["source-id"]]
            avro_field_type: Any = (
                {"type": "int", "logicalType": "date"}
                if ic_type == "date"
                else avro_type
            )
            partition_avro_fields.append({
                "name": pf["name"],
                "type": ["null", avro_field_type],
                "field-id": pf["field-id"],
            })

        manifest_entries: list[bytes] = []
        total_rows = 0
        part_values: list[Any] = []
        data_files: list[Path] = []
        for file_index, table in enumerate(batches):
            tagged = _with_field_ids(table, field_ids)
            data_path = data_dir / f"{file_prefix}-{file_index:04d}.parquet"
            pq.write_table(tagged, data_path, row_group_size=row_group_size)
            data_files.append(data_path)
            file_size = data_path.stat().st_size
            num_rows = tagged.num_rows
            total_rows += num_rows

            value_counts: list[tuple[int, int]] = []
            null_counts: list[tuple[int, int]] = []
            lower_bounds: list[tuple[int, bytes]] = []
            upper_bounds: list[tuple[int, bytes]] = []
            for col_index, field_id in enumerate(field_ids):
                ic_type, _ = type_map[field_id]
                column = table.column(col_index)
                value_counts.append((field_id, num_rows))
                null_counts.append((field_id, column.null_count))
                non_null = [v for v in column.to_pylist() if v is not None]
                if non_null:
                    low = _encode_bound(min(non_null), ic_type)
                    high = _encode_bound(max(non_null), ic_type)
                    lower_bounds.append((field_id, low))
                    upper_bounds.append((field_id, high))

            part_payload = b""
            if partition_col_index is not None:
                part_val = table.column(partition_col_index)[0].as_py()
                part_values.append(part_val)
                _, avro_type = type_map[field_ids[partition_col_index]]
                part_payload = _encode_partition_value(part_val, avro_type)

            entry = bytearray()
            entry.extend(_zigzag(1))  # status = ADDED
            entry.extend(_avro_union(1, _zigzag(snapshot_id)))
            entry.extend(_avro_union(1, _zigzag(sequence_number)))
            entry.extend(_avro_union(1, _zigzag(sequence_number)))
            entry.extend(_zigzag(0))  # content = DATA
            entry.extend(_avro_str(fmt_path(data_path)))
            entry.extend(_avro_str("PARQUET"))
            entry.extend(part_payload)
            entry.extend(_zigzag(num_rows))
            entry.extend(_zigzag(file_size))
            entry.extend(_kv_array(value_counts, False))
            entry.extend(_kv_array(null_counts, False))
            entry.extend(_kv_array(lower_bounds, True))
            entry.extend(_kv_array(upper_bounds, True))
            manifest_entries.append(bytes(entry))

        manifest_path = meta_dir / f"manifest-{snapshot_id}.avro"
        manifest_raw = _write_avro_ocf(
            manifest_path,
            _manifest_schema(partition_avro_fields),
            manifest_entries,
            metadata={
                "schema": json.dumps(iceberg_schema),
                "schema-id": str(iceberg_schema["schema-id"]),
                "partition-spec": json.dumps(partition_fields_spec),
                "partition-spec-id": "0",
                "format-version": "2",
                "content": "data",
            },
        )

        part_summaries_payload = _avro_union(0)
        if partition_col_index is not None and part_values:
            ic_type, _ = type_map[field_ids[partition_col_index]]
            non_null_parts = [v for v in part_values if v is not None]
            summary = bytearray()
            summary.extend(_avro_bool(any(v is None for v in part_values)))
            summary.extend(_avro_union(1, _avro_bool(False)))
            if non_null_parts:
                low_part = _encode_bound(min(non_null_parts), ic_type)
                high_part = _encode_bound(max(non_null_parts), ic_type)
                summary.extend(_avro_union(1, _avro_bytes(low_part)))
                summary.extend(_avro_union(1, _avro_bytes(high_part)))
            else:
                summary.extend(_avro_union(0))
                summary.extend(_avro_union(0))
            part_summaries_payload = _avro_union(1, _avro_array([bytes(summary)]))

        ml_record = bytearray()
        ml_record.extend(_avro_str(fmt_path(manifest_path)))
        ml_record.extend(_zigzag(len(manifest_raw)))
        ml_record.extend(_zigzag(0))  # partition_spec_id
        ml_record.extend(_zigzag(0))  # content = DATA
        ml_record.extend(_zigzag(sequence_number))
        ml_record.extend(_zigzag(sequence_number))
        ml_record.extend(_zigzag(snapshot_id))
        ml_record.extend(_zigzag(len(batches)))
        ml_record.extend(_zigzag(0))
        ml_record.extend(_zigzag(0))
        ml_record.extend(_zigzag(total_rows))
        ml_record.extend(_zigzag(0))
        ml_record.extend(_zigzag(0))
        ml_record.extend(part_summaries_payload)
        return bytes(ml_record), total_rows, data_files

    def _load_metadata(self, namespace: str, name: str) -> tuple[Path, dict[str, Any]]:
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                """
                SELECT metadata_location FROM iceberg_tables
                WHERE catalog_name = ? AND table_namespace = ? AND table_name = ?
                """,
                (self.catalog_name, namespace, name),
            ).fetchone()
        assert row is not None, f"Table {namespace}.{name} not found in SQLite"
        location = row[0]
        path = Path(location.removeprefix("file://"))
        return path, json.loads(path.read_text(encoding="utf-8"))

    def _save_metadata(
        self,
        namespace: str,
        name: str,
        previous_path: Path,
        metadata: dict[str, Any],
        *,
        bare_paths: bool = False,
    ) -> Path:
        meta_dir = previous_path.parent
        version = len(metadata.get("metadata-log", [])) + 2
        next_path = meta_dir / f"v{version}.metadata.json"
        fmt_prev = str(previous_path) if bare_paths else f"file://{previous_path}"
        fmt_next = str(next_path) if bare_paths else f"file://{next_path}"
        metadata.setdefault("metadata-log", []).append({
            "timestamp-ms": metadata["last-updated-ms"],
            "metadata-file": fmt_prev,
        })
        next_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                UPDATE iceberg_tables
                SET metadata_location = ?, previous_metadata_location = ?
                WHERE catalog_name = ? AND table_namespace = ? AND table_name = ?
                """,
                (fmt_next, fmt_prev, self.catalog_name, namespace, name),
            )
        return next_path

    def append_snapshot(
        self,
        namespace: str,
        name: str,
        batches: list[pa.Table],
        *,
        snapshot_id: int,
        timestamp_ms: int,
        branch: str = "main",
        parent_snapshot_id: int | None = None,
        replace: bool = False,
        row_group_size: int | None = None,
    ) -> dict[str, Any]:
        """Commit a new snapshot (optionally evolving schema or targeting a branch)."""
        previous_path, metadata = self._load_metadata(namespace, name)
        table_dir = previous_path.parent.parent
        data_dir = table_dir / "data"
        meta_dir = table_dir / "metadata"
        bare_paths = not str(metadata["location"]).startswith("file://")

        def fmt_path(path: Path) -> str:
            return str(path) if bare_paths else f"file://{path}"

        current_schema = next(
            s for s in metadata["schemas"]
            if s["schema-id"] == metadata["current-schema-id"]
        )
        known_ids = {f["name"]: f["id"] for f in current_schema["fields"]}
        arrow_schema = batches[0].schema
        if [f["name"] for f in current_schema["fields"]] == list(arrow_schema.names):
            schema_obj = current_schema
        else:
            next_col_id = metadata["last-column-id"]
            new_fields = []
            for field in arrow_schema:
                field_id = known_ids.get(field.name)
                if field_id is None:
                    next_col_id += 1
                    field_id = next_col_id
                ic_type, _ = _iceberg_type(field.type)
                new_fields.append({
                    "id": field_id,
                    "name": field.name,
                    "required": not field.nullable,
                    "type": ic_type,
                })
            next_schema_id = max(s["schema-id"] for s in metadata["schemas"]) + 1
            schema_obj = {
                "type": "struct",
                "schema-id": next_schema_id,
                "fields": new_fields,
            }
            metadata["schemas"].append(schema_obj)
            metadata["last-column-id"] = next_col_id
            if branch == "main":
                metadata["current-schema-id"] = next_schema_id

        seq = metadata["last-sequence-number"] + 1
        metadata["last-sequence-number"] = seq
        metadata["last-updated-ms"] = timestamp_ms
        if parent_snapshot_id is None:
            ref = metadata["refs"].get(branch)
            parent_snapshot_id = (
                ref["snapshot-id"] if ref else metadata["current-snapshot-id"]
            )

        partition_fields_spec = metadata["partition-specs"][0]["fields"]
        ml_record, added_rows, data_files = self._write_manifest_files(
            data_dir=data_dir,
            meta_dir=meta_dir,
            batches=batches,
            iceberg_schema=schema_obj,
            partition_fields_spec=partition_fields_spec,
            snapshot_id=snapshot_id,
            sequence_number=seq,
            file_prefix=f"snap-{snapshot_id}",
            row_group_size=row_group_size,
            fmt_path=fmt_path,
        )

        if replace or parent_snapshot_id is None:
            records = [ml_record]
            total_rows = added_rows
        else:
            parent_key = (namespace, name, parent_snapshot_id)
            parent_records = self._manifest_records[parent_key]
            records = [*parent_records, ml_record]
            parent_snap = next(
                s for s in metadata["snapshots"]
                if s["snapshot-id"] == parent_snapshot_id
            )
            total_rows = int(parent_snap["summary"]["total-records"]) + added_rows

        manifest_list_path = meta_dir / f"snap-{snapshot_id}.avro"
        _write_avro_ocf(
            manifest_list_path,
            _manifest_list_schema(),
            records,
            metadata={
                "snapshot-id": str(snapshot_id),
                "parent-snapshot-id": str(parent_snapshot_id or ""),
                "sequence-number": str(seq),
                "format-version": "2",
            },
        )
        self._manifest_records[(namespace, name, snapshot_id)] = records

        snap_entry: dict[str, Any] = {
            "sequence-number": seq,
            "snapshot-id": snapshot_id,
            "timestamp-ms": timestamp_ms,
            "summary": {
                "operation": "append",
                "added-data-files": str(len(batches)),
                "added-records": str(added_rows),
                "total-data-files": str(len(records)),
                "total-records": str(total_rows),
            },
            "manifest-list": fmt_path(manifest_list_path),
            "schema-id": schema_obj["schema-id"],
        }
        if parent_snapshot_id is not None:
            snap_entry["parent-snapshot-id"] = parent_snapshot_id
        metadata["snapshots"].append(snap_entry)
        metadata["refs"][branch] = {"snapshot-id": snapshot_id, "type": "branch"}
        if branch == "main":
            metadata["current-snapshot-id"] = snapshot_id
            metadata["snapshot-log"].append({
                "timestamp-ms": timestamp_ms,
                "snapshot-id": snapshot_id,
            })

        next_path = self._save_metadata(
            namespace, name, previous_path, metadata, bare_paths=bare_paths
        )
        return {
            "metadata_path": next_path,
            "data_files": data_files,
            "snapshot_id": snapshot_id,
        }

    def create_ref(
        self,
        namespace: str,
        name: str,
        ref_name: str,
        snapshot_id: int,
        *,
        ref_type: str = "tag",
    ) -> None:
        """Create a tag or branch pointing to ``snapshot_id``."""
        previous_path, metadata = self._load_metadata(namespace, name)
        bare_paths = not str(metadata["location"]).startswith("file://")
        metadata["refs"][ref_name] = {"snapshot-id": snapshot_id, "type": ref_type}
        metadata["last-updated-ms"] = metadata["last-updated-ms"] + 1
        self._save_metadata(
            namespace, name, previous_path, metadata, bare_paths=bare_paths
        )
