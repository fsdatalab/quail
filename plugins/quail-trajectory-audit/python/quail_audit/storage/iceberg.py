"""Apache Iceberg v2 trace warehouse with partitioned ZSTD Parquet and O(1) fetch."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from quail_audit.storage.kv import AuditKVStore
from quail_audit.storage.schema import CANONICAL_SCHEMAS, empty_table

PARTITION_COLUMNS: dict[str, tuple[str, ...]] = {
    "runs": (),
    "trajectories": ("run_id", "checkpoint_step"),
    "steps": ("run_id", "checkpoint_step"),
    "tool_calls": ("run_id", "checkpoint_step"),
    "tool_results": ("run_id", "checkpoint_step"),
    "findings": ("run_id", "checkpoint_step"),
    "human_labels": (),
}

SORT_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "runs": [("run_id", "ascending")],
    "trajectories": [("task_id", "ascending"), ("trajectory_id", "ascending")],
    "steps": [
        ("task_id", "ascending"),
        ("trajectory_id", "ascending"),
        ("step_number", "ascending"),
    ],
    "tool_calls": [
        ("task_id", "ascending"),
        ("trajectory_id", "ascending"),
        ("step_number", "ascending"),
    ],
    "tool_results": [("trajectory_id", "ascending"), ("tool_call_id", "ascending")],
    "findings": [("trajectory_id", "ascending"), ("step_number", "ascending")],
    "human_labels": [("query_id", "ascending"), ("item_id", "ascending")],
}

CONTEXT_VIEW_SQL: dict[str, str] = {
    "step_windows": """
        CREATE OR REPLACE VIEW step_windows AS
        WITH ordered AS (
            SELECT
                s.step_id,
                s.trajectory_id,
                s.run_id,
                s.checkpoint_step,
                s.task_id,
                s.step_number,
                s.role,
                s.thinking,
                s.content,
                s.tokens,
                s.think_tokens,
                s.mean_entropy,
                s.line_rep_ratio,
                s.stage_hint,
                s.window_sha256,
                LAG(s.content) OVER (
                    PARTITION BY s.trajectory_id ORDER BY s.step_number
                ) AS previous_content
            FROM steps s
        )
        SELECT
            o.step_id,
            o.trajectory_id,
            o.run_id,
            o.checkpoint_step,
            o.task_id,
            o.step_number,
            o.role,
            o.tokens,
            o.think_tokens,
            o.mean_entropy,
            o.line_rep_ratio,
            o.stage_hint,
            o.window_sha256,
            CONCAT(
                'Prev: ', LEFT(COALESCE(o.previous_content, ''), 1200),
                '\nThink: ', LEFT(COALESCE(o.thinking, ''), 1500),
                '\nReply: ', LEFT(COALESCE(o.content, ''), 1500)
            ) AS window_text
        FROM ordered o
    """,
    "edit_sequences": """
        CREATE OR REPLACE VIEW edit_sequences AS
        SELECT
            tc.tool_call_id,
            tc.trajectory_id,
            tc.run_id,
            tc.checkpoint_step,
            tc.task_id,
            tc.step_number,
            tc.tool_name,
            tc.target_path,
            tc.command,
            tc.command_signature,
            tc.command_signature_hash,
            COALESCE(tr.is_error, FALSE) AS is_error,
            COALESCE(tr.exit_code, 0) AS exit_code,
            RIGHT(COALESCE(tr.output, ''), 1000) AS output_tail,
            CONCAT(
                'Tool: ', tc.tool_name, ' path=', COALESCE(tc.target_path, ''),
                '\nCmd: ', LEFT(COALESCE(tc.command, ''), 600),
                '\nResult: ', RIGHT(COALESCE(tr.output, ''), 800)
            ) AS edit_text
        FROM tool_calls tc
        LEFT JOIN tool_results tr
          ON tc.tool_call_id = tr.tool_call_id
        WHERE tc.stage_hint = 'execution'
    """,
    "verification_turns": """
        CREATE OR REPLACE VIEW verification_turns AS
        WITH last_step AS (
            SELECT
                s.trajectory_id,
                s.step_number,
                s.content,
                s.thinking,
                s.window_sha256,
                ROW_NUMBER() OVER (
                    PARTITION BY s.trajectory_id ORDER BY s.step_number DESC
                ) AS rev_rank
            FROM steps s
            WHERE s.role = 'assistant'
        ),
        last_verify AS (
            SELECT
                tc.trajectory_id,
                tc.command,
                tr.exit_code,
                tr.output,
                ROW_NUMBER() OVER (
                    PARTITION BY tc.trajectory_id ORDER BY tc.step_number DESC
                ) AS rev_rank
            FROM tool_calls tc
            LEFT JOIN tool_results tr ON tc.tool_call_id = tr.tool_call_id
            WHERE tc.stage_hint = 'verification'
        )
        SELECT
            t.trajectory_id,
            t.run_id,
            t.checkpoint_step,
            t.task_id,
            t.reward,
            t.stop_reason,
            t.gen_tests_correct,
            t.pred_passes_gen_test,
            COALESCE(ls.window_sha256, t.trajectory_id) AS window_sha256,
            CONCAT(
                'Task: ', t.task_id, ' reward=', CAST(t.reward AS VARCHAR),
                '\nLastVerifyCmd: ', LEFT(COALESCE(lv.command, 'NONE'), 500),
                '\nVerifyOutput: ', RIGHT(COALESCE(lv.output, 'NONE'), 1500),
                '\nFinalAssistant: ', LEFT(COALESCE(ls.content, ''), 1500)
            ) AS verification_text
        FROM trajectories t
        LEFT JOIN last_step ls
          ON t.trajectory_id = ls.trajectory_id AND ls.rev_rank = 1
        LEFT JOIN last_verify lv
          ON t.trajectory_id = lv.trajectory_id AND lv.rev_rank = 1
    """,
    "checkpoint_pairs": """
        CREATE OR REPLACE VIEW checkpoint_pairs AS
        WITH ranked AS (
            SELECT
                t.trajectory_id,
                t.run_id,
                t.task_id,
                t.checkpoint_step,
                t.reward,
                t.total_tokens,
                t.num_steps,
                t.num_search_calls,
                t.num_edit_calls,
                t.num_verify_calls,
                t.stop_reason,
                ROW_NUMBER() OVER (
                    PARTITION BY t.run_id, t.task_id, t.checkpoint_step
                    ORDER BY t.trajectory_id
                ) AS sample_rank
            FROM trajectories t
        )
        SELECT
            a.run_id,
            a.task_id,
            a.checkpoint_step AS ckpt_a,
            b.checkpoint_step AS ckpt_b,
            a.trajectory_id AS traj_a,
            b.trajectory_id AS traj_b,
            a.reward AS reward_a,
            b.reward AS reward_b,
            CASE
                WHEN a.reward < 0.5 AND b.reward >= 0.5 THEN '0->1'
                WHEN a.reward >= 0.5 AND b.reward < 0.5 THEN '1->0'
                WHEN a.reward >= 0.5 AND b.reward >= 0.5 THEN '1->1'
                ELSE '0->0'
            END AS transition,
            b.total_tokens - a.total_tokens AS delta_tokens,
            b.num_search_calls - a.num_search_calls AS delta_searches,
            b.num_edit_calls - a.num_edit_calls AS delta_edits,
            CONCAT(
                'Task ', a.task_id,
                ' | Ckpt ', CAST(a.checkpoint_step AS VARCHAR),
                ': reward=', CAST(a.reward AS VARCHAR),
                ', tokens=', CAST(a.total_tokens AS VARCHAR),
                ', searches=', CAST(a.num_search_calls AS VARCHAR),
                ', edits=', CAST(a.num_edit_calls AS VARCHAR),
                ', stop=', COALESCE(a.stop_reason, ''),
                ' | Ckpt ', CAST(b.checkpoint_step AS VARCHAR),
                ': reward=', CAST(b.reward AS VARCHAR),
                ', tokens=', CAST(b.total_tokens AS VARCHAR),
                ', searches=', CAST(b.num_search_calls AS VARCHAR),
                ', edits=', CAST(b.num_edit_calls AS VARCHAR),
                ', stop=', COALESCE(b.stop_reason, '')
            ) AS pair_summary
        FROM ranked a
        JOIN ranked b
          ON a.run_id = b.run_id
         AND a.task_id = b.task_id
         AND a.checkpoint_step < b.checkpoint_step
         AND a.sample_rank = 1
         AND b.sample_rank = 1
    """,
}


def _arrow_type_to_iceberg(arrow_type: pa.DataType) -> str:
    if pa.types.is_int32(arrow_type):
        return "int"
    if pa.types.is_int64(arrow_type):
        return "long"
    if pa.types.is_float64(arrow_type):
        return "double"
    if pa.types.is_boolean(arrow_type):
        return "boolean"
    if pa.types.is_timestamp(arrow_type):
        return "timestamptz"
    return "string"


def _iceberg_schema_json(schema: pa.Schema) -> dict[str, Any]:
    return {
        "type": "struct",
        "schema-id": 0,
        "fields": [
            {
                "id": index + 1,
                "name": field.name,
                "required": not field.nullable,
                "type": _arrow_type_to_iceberg(field.type),
            }
            for index, field in enumerate(schema)
        ],
    }


@dataclass
class AppendReport:
    """Summary of one Iceberg commit."""

    snapshot_id: str
    table_counts: dict[str, int]
    files_written: int
    bytes_written: int
    elapsed_seconds: float


class IcebergTraceWarehouse:
    """Local/object-store Apache Iceberg v2 warehouse for canonical RL trace tables."""

    def __init__(
        self,
        warehouse_dir: str | Path,
        kv: AuditKVStore | None = None,
        *,
        row_group_size: int = 16_384,
        compact_threshold: int = 100,
    ) -> None:
        self.root = Path(warehouse_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.kv = kv or AuditKVStore(self.root / ".kv")
        self._owns_kv = kv is None
        self.row_group_size = row_group_size
        self.compact_threshold = compact_threshold
        self._catalog_db = self.root / "iceberg_catalog.sqlite"
        self._init_catalog()

    def close(self) -> None:
        if self._owns_kv:
            self.kv.close()

    def __enter__(self) -> IcebergTraceWarehouse:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _init_catalog(self) -> None:
        with sqlite3.connect(self._catalog_db) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS iceberg_tables ("
                "  table_name TEXT PRIMARY KEY,"
                "  table_uuid TEXT NOT NULL,"
                "  metadata_location TEXT NOT NULL,"
                "  current_snapshot_id INTEGER NOT NULL,"
                "  num_files INTEGER NOT NULL,"
                "  num_rows INTEGER NOT NULL,"
                "  updated_at REAL NOT NULL"
                ")"
            )
            conn.commit()
        for table_name in CANONICAL_SCHEMAS:
            self._ensure_table(table_name)

    def _ensure_table(self, table_name: str) -> None:
        table_dir = self.root / table_name
        (table_dir / "data").mkdir(parents=True, exist_ok=True)
        (table_dir / "metadata").mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._catalog_db) as conn:
            exists = conn.execute(
                "SELECT 1 FROM iceberg_tables WHERE table_name = ?",
                (table_name,),
            ).fetchone()
            if exists:
                return
            table_uuid = str(uuid.uuid4())
            meta_path = table_dir / "metadata" / "v1.metadata.json"
            schema = CANONICAL_SCHEMAS[table_name]
            metadata = {
                "format-version": 2,
                "table-uuid": table_uuid,
                "location": str(table_dir),
                "last-sequence-number": 0,
                "last-updated-ms": int(time.time() * 1000),
                "last-column-id": len(schema),
                "current-schema-id": 0,
                "schemas": [_iceberg_schema_json(schema)],
                "default-spec-id": 0,
                "partition-specs": [
                    {
                        "spec-id": 0,
                        "fields": [
                            {
                                "source-id": schema.get_field_index(col) + 1,
                                "field-id": 1000 + index,
                                "name": col,
                                "transform": "identity",
                            }
                            for index, col in enumerate(PARTITION_COLUMNS[table_name])
                        ],
                    }
                ],
                "current-snapshot-id": -1,
                "snapshots": [],
                "data-files": [],
            }
            meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            conn.execute(
                "INSERT INTO iceberg_tables VALUES (?, ?, ?, ?, ?, ?, ?)",
                (table_name, table_uuid, str(meta_path), -1, 0, 0, time.time()),
            )
            conn.commit()

    def _read_metadata(self, table_name: str) -> tuple[Path, dict[str, Any]]:
        with sqlite3.connect(self._catalog_db) as conn:
            row = conn.execute(
                "SELECT metadata_location FROM iceberg_tables WHERE table_name = ?",
                (table_name,),
            ).fetchone()
        assert row is not None
        meta_path = Path(row[0])
        return meta_path, json.loads(meta_path.read_text(encoding="utf-8"))

    def snapshot_id(self) -> str:
        """Return a combined deterministic snapshot ID across all Iceberg tables."""
        with sqlite3.connect(self._catalog_db) as conn:
            rows = conn.execute(
                "SELECT table_name, current_snapshot_id, num_rows "
                "FROM iceberg_tables ORDER BY table_name"
            ).fetchall()
        raw = "|".join(f"{name}:{snap}:{count}" for name, snap, count in rows)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def table_stats(self) -> dict[str, dict[str, Any]]:
        with sqlite3.connect(self._catalog_db) as conn:
            rows = conn.execute(
                "SELECT table_name, current_snapshot_id, num_files, num_rows "
                "FROM iceberg_tables ORDER BY table_name"
            ).fetchall()
        return {
            name: {
                "snapshot_id": snap,
                "num_files": num_files,
                "num_rows": num_rows,
            }
            for name, snap, num_files, num_rows in rows
        }

    def data_files(self, table_name: str) -> list[str]:
        _, metadata = self._read_metadata(table_name)
        return [entry["file-path"] for entry in metadata.get("data-files", [])]

    def append_tables(
        self,
        tables: dict[str, pa.Table],
        *,
        index_trajectories: bool = True,
    ) -> AppendReport:
        """Atomically append Arrow tables as partitioned ZSTD Parquet Iceberg snapshots."""
        started = time.perf_counter()
        counts: dict[str, int] = {}
        files_written = 0
        bytes_written = 0
        traj_locations: dict[str, dict[str, Any]] = {}

        for table_name, table in tables.items():
            if table_name not in CANONICAL_SCHEMAS or table.num_rows == 0:
                counts[table_name] = 0
                continue
            cast_table = _align_to_schema(table, CANONICAL_SCHEMAS[table_name])
            written_entries, loc_map = self._write_table_snapshot(
                table_name, cast_table, index_trajectories=index_trajectories
            )
            counts[table_name] = cast_table.num_rows
            files_written += len(written_entries)
            bytes_written += sum(
                entry["file-size-in-bytes"] for entry in written_entries
            )
            for traj_id, info in loc_map.items():
                traj_locations.setdefault(traj_id, {}).update(info)

        if traj_locations:
            merged: dict[str, dict[str, Any]] = {}
            for traj_id, info in traj_locations.items():
                existing = self.kv.get_trajectory_location(traj_id) or {}
                existing.update(info)
                merged[traj_id] = existing
            self.kv.put_trajectory_locations(merged)

        return AppendReport(
            snapshot_id=self.snapshot_id(),
            table_counts=counts,
            files_written=files_written,
            bytes_written=bytes_written,
            elapsed_seconds=time.perf_counter() - started,
        )

    def _write_table_snapshot(
        self,
        table_name: str,
        table: pa.Table,
        *,
        index_trajectories: bool,
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        meta_path, metadata = self._read_metadata(table_name)
        part_cols = PARTITION_COLUMNS[table_name]
        sort_cols = SORT_COLUMNS[table_name]
        table_dir = self.root / table_name / "data"

        partitions = _split_partitions(table, part_cols)
        new_entries: list[dict[str, Any]] = []
        loc_map: dict[str, dict[str, Any]] = {}

        for part_values, part_table in partitions:
            if sort_cols:
                part_table = part_table.sort_by(sort_cols)
            sub_dir = table_dir
            for col, val in zip(part_cols, part_values):
                safe = str(val if val is not None else "null").replace("/", "_")
                sub_dir = sub_dir / f"{col}={safe}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            file_path = sub_dir / f"part-{uuid.uuid4().hex[:12]}.parquet"
            pq.write_table(
                part_table,
                file_path,
                compression="zstd",
                row_group_size=self.row_group_size,
                write_statistics=True,
            )
            file_size = file_path.stat().st_size
            entry = {
                "file-path": str(file_path),
                "file-format": "PARQUET",
                "record-count": part_table.num_rows,
                "file-size-in-bytes": file_size,
                "partition": {col: val for col, val in zip(part_cols, part_values)},
            }
            new_entries.append(entry)

            if index_trajectories and table_name in (
                "trajectories",
                "steps",
                "tool_calls",
                "tool_results",
            ):
                _index_parquet_file(
                    table_name, file_path, part_table, self.row_group_size, loc_map
                )

        seq_num = int(metadata["last-sequence-number"]) + 1
        snap_id = int(time.time() * 1_000_000) + seq_num
        metadata["last-sequence-number"] = seq_num
        metadata["last-updated-ms"] = int(time.time() * 1000)
        metadata["current-snapshot-id"] = snap_id
        metadata["data-files"].extend(new_entries)
        metadata["snapshots"].append(
            {
                "sequence-number": seq_num,
                "snapshot-id": snap_id,
                "timestamp-ms": metadata["last-updated-ms"],
                "summary": {
                    "operation": "append",
                    "added-data-files": str(len(new_entries)),
                    "added-records": str(table.num_rows),
                },
            }
        )
        next_meta = meta_path.parent / f"v{seq_num + 1}.metadata.json"
        next_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        total_files = len(metadata["data-files"])
        total_rows = sum(item["record-count"] for item in metadata["data-files"])
        with sqlite3.connect(self._catalog_db) as conn:
            conn.execute(
                "UPDATE iceberg_tables SET metadata_location = ?, "
                "current_snapshot_id = ?, num_files = ?, num_rows = ?, updated_at = ? "
                "WHERE table_name = ?",
                (
                    str(next_meta),
                    snap_id,
                    total_files,
                    total_rows,
                    time.time(),
                    table_name,
                ),
            )
            conn.commit()

        return new_entries, loc_map

    def compact_if_needed(self) -> dict[str, int]:
        """Compact tables whose small-file count exceeds compact_threshold."""
        compacted: dict[str, int] = {}
        for table_name in CANONICAL_SCHEMAS:
            files = self.data_files(table_name)
            if len(files) <= self.compact_threshold:
                continue
            combined = ds.dataset(files, format="parquet").to_table()
            meta_path, metadata = self._read_metadata(table_name)
            metadata["data-files"] = []
            meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            written, _ = self._write_table_snapshot(
                table_name, combined, index_trajectories=True
            )
            for old_file in files:
                Path(old_file).unlink(missing_ok=True)
            compacted[table_name] = len(files) - len(written)
        return compacted

    def fetch_trajectory(self, trajectory_id: str) -> dict[str, Any] | None:
        """O(1) point fetch of one trajectory and its steps/tools via KV index."""
        loc = self.kv.get_trajectory_location(trajectory_id)
        if loc is None:
            return None
        traj_row = _read_indexed_rows(loc.get("trajectories"), trajectory_id)
        if not traj_row:
            return None
        steps = _read_indexed_rows(loc.get("steps"), trajectory_id)
        tool_calls = _read_indexed_rows(loc.get("tool_calls"), trajectory_id)
        tool_results = _read_indexed_rows(loc.get("tool_results"), trajectory_id)
        results_by_id = {row["tool_call_id"]: row for row in tool_results}
        calls_by_step: dict[int, list[dict[str, Any]]] = {}
        for call in tool_calls:
            merged_call = dict(call)
            res = results_by_id.get(call["tool_call_id"])
            if res is not None:
                merged_call["exit_code"] = res["exit_code"]
                merged_call["is_error"] = res["is_error"]
                merged_call["output"] = res["output"]
                merged_call["output_chars"] = res["output_chars"]
                merged_call["duration_seconds"] = res["duration_seconds"]
            calls_by_step.setdefault(int(call["step_number"]), []).append(merged_call)
        enriched_steps = []
        for step in sorted(steps, key=lambda s: int(s["step_number"])):
            item = dict(step)
            item["tool_calls"] = calls_by_step.get(int(step["step_number"]), [])
            if item.get("timestamp") is not None:
                item["timestamp"] = str(item["timestamp"])
            enriched_steps.append(item)
        header = dict(traj_row[0])
        if header.get("started_at") is not None:
            header["started_at"] = str(header["started_at"])
        header["steps"] = enriched_steps
        return header

    def register_datafusion(self, ctx: Any) -> None:
        """Register all canonical Iceberg tables and views into a DataFusion context."""
        for table_name, schema in CANONICAL_SCHEMAS.items():
            files = self.data_files(table_name)
            if files:
                dataset = ds.dataset(files, format="parquet", schema=schema)
                ctx.register_dataset(table_name, dataset)
            else:
                empty_batch = pa.RecordBatch.from_arrays(
                    [pa.array([], type=field.type) for field in schema],
                    schema=schema,
                )
                ctx.register_record_batches(table_name, [[empty_batch]])
        for view_sql in CONTEXT_VIEW_SQL.values():
            ctx.sql(view_sql).collect()

    def register_quail(self, session: Any) -> None:
        """Register all canonical Iceberg tables and context views in a Quail Session."""
        import quail

        id_columns = {
            "runs": "run_id",
            "trajectories": "trajectory_id",
            "steps": "step_id",
            "tool_calls": "tool_call_id",
            "tool_results": "tool_call_id",
            "findings": "finding_id",
            "human_labels": "item_id",
        }
        for table_name, schema in CANONICAL_SCHEMAS.items():
            files = self.data_files(table_name)
            if files:
                provider = quail.DocumentProvider.from_parquet(
                    files, id_col=id_columns[table_name]
                )
            else:
                provider = quail.DocumentProvider.from_table(
                    empty_table(table_name), id_col=id_columns[table_name]
                )
            session.register(table_name, provider)
        for view_sql in CONTEXT_VIEW_SQL.values():
            session.sql(view_sql).run()


def _align_to_schema(table: pa.Table, schema: pa.Schema) -> pa.Table:
    arrays = []
    num_rows = table.num_rows
    for field in schema:
        if field.name in table.schema.names:
            col = table[field.name]
            if col.type != field.type:
                col = pc.cast(col, field.type, safe=False)
            arrays.append(col)
        else:
            arrays.append(pa.nulls(num_rows, type=field.type))
    return pa.Table.from_arrays(arrays, schema=schema)


def _split_partitions(
    table: pa.Table, part_cols: tuple[str, ...]
) -> list[tuple[tuple[Any, ...], pa.Table]]:
    if not part_cols or table.num_rows == 0:
        return [((), table)]
    keys = [table[col].to_pylist() for col in part_cols]
    groups: dict[tuple[Any, ...], list[int]] = {}
    for row_index in range(table.num_rows):
        key = tuple(col_vals[row_index] for col_vals in keys)
        groups.setdefault(key, []).append(row_index)
    return [
        (key, table.take(pa.array(indices, type=pa.int32())))
        for key, indices in groups.items()
    ]


def _index_parquet_file(
    table_name: str,
    file_path: Path,
    table: pa.Table,
    row_group_size: int,
    loc_map: dict[str, dict[str, Any]],
) -> None:
    ids = table["trajectory_id"].to_pylist()
    if not ids:
        return
    index = 0
    total = len(ids)
    while index < total:
        traj_id = ids[index]
        start = index
        while index < total and ids[index] == traj_id:
            index += 1
        end = index
        first_rg = start // row_group_size
        last_rg = (end - 1) // row_group_size
        loc_map.setdefault(traj_id, {})[table_name] = {
            "file": str(file_path),
            "row_groups": list(range(first_rg, last_rg + 1)),
            "start_row": start - first_rg * row_group_size,
            "count": end - start,
        }


def _read_indexed_rows(
    pointer: dict[str, Any] | None, trajectory_id: str
) -> list[dict[str, Any]]:
    if not pointer:
        return []
    parquet = pq.ParquetFile(pointer["file"])
    table = parquet.read_row_groups(pointer["row_groups"])
    sliced = table.slice(pointer["start_row"], pointer["count"])
    if sliced.num_rows > 0 and sliced["trajectory_id"][0].as_py() == trajectory_id:
        return sliced.to_pylist()
    mask = pc.equal(table["trajectory_id"], trajectory_id)
    return table.filter(mask).to_pylist()
