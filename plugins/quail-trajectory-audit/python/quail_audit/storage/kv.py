"""Embedded KV store backed by SlateDB (Rust/PyO3) with WAL SQLite fallback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.ipc as ipc


def _try_import_slatedb():
    try:
        import slatedb_ext  # type: ignore[import-not-found]
        return slatedb_ext
    except ImportError:
        return None


@dataclass
class CacheStats:
    """Observed hit and miss counts across cache namespaces."""

    ai_hits: int = 0
    ai_misses: int = 0
    agg_hits: int = 0
    agg_misses: int = 0
    index_hits: int = 0
    index_misses: int = 0

    def to_dict(self) -> dict[str, Any]:
        ai_total = self.ai_hits + self.ai_misses
        agg_total = self.agg_hits + self.agg_misses
        return {
            "ai_hits": self.ai_hits,
            "ai_misses": self.ai_misses,
            "ai_hit_rate": self.ai_hits / ai_total if ai_total else 0.0,
            "agg_hits": self.agg_hits,
            "agg_misses": self.agg_misses,
            "agg_hit_rate": self.agg_hits / agg_total if agg_total else 0.0,
            "index_hits": self.index_hits,
            "index_misses": self.index_misses,
        }


class _SqliteBackend:
    """Zero-compile WAL + mmap SQLite KV backend mirroring SlateDB byte API."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA temp_store=MEMORY")
        self._conn.execute("PRAGMA mmap_size=268435456")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS kv ("
            "  k BLOB PRIMARY KEY,"
            "  v BLOB NOT NULL"
            ") WITHOUT ROWID"
        )
        self._conn.commit()

    def get(self, key: bytes) -> bytes | None:
        row = self._conn.execute(
            "SELECT v FROM kv WHERE k = ?", (key,)
        ).fetchone()
        return bytes(row[0]) if row is not None else None

    def get_many(self, keys: list[bytes]) -> dict[bytes, bytes]:
        if not keys:
            return {}
        found: dict[bytes, bytes] = {}
        chunk_size = 500
        for start in range(0, len(keys), chunk_size):
            chunk = keys[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT k, v FROM kv WHERE k IN ({placeholders})", chunk
            ).fetchall()
            for key_bytes, value_bytes in rows:
                found[bytes(key_bytes)] = bytes(value_bytes)
        return found

    def put(self, key: bytes, value: bytes) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)", (key, value)
        )
        self._conn.commit()

    def put_many(self, items: list[tuple[bytes, bytes]]) -> None:
        if not items:
            return
        self._conn.executemany(
            "INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)", items
        )
        self._conn.commit()

    def scan_prefix(self, prefix: bytes) -> list[tuple[bytes, bytes]]:
        upper = prefix[:-1] + bytes([prefix[-1] + 1]) if prefix else b"\xff"
        rows = self._conn.execute(
            "SELECT k, v FROM kv WHERE k >= ? AND k < ? ORDER BY k",
            (prefix, upper),
        ).fetchall()
        return [(bytes(k), bytes(v)) for k, v in rows]

    def close(self) -> None:
        self._conn.close()


class AuditKVStore:
    """Content-addressed cache, O(1) trajectory index, watermarks, and labels.

    Uses embedded SlateDB (`slatedb_ext`) when compiled, falling back to WAL
    memory-mapped SQLite with identical key namespaces.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        object_store_url: str | None = None,
        prefer_slatedb: bool = True,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.stats = CacheStats()
        ext = _try_import_slatedb() if prefer_slatedb else None
        if ext is not None:
            store_url = object_store_url or f"file://{self.root / 'slatedb'}"
            self._backend = ext.SlateKv.open(
                store_url, str(self.root / "slatedb_cache")
            )
            self.backend_name = "slatedb"
        else:
            self._backend = _SqliteBackend(self.root / "audit_kv.sqlite")
            self.backend_name = "sqlite-wal"

    def close(self) -> None:
        self._backend.close()

    def __enter__(self) -> AuditKVStore:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @staticmethod
    def ai_key(
        window_hash: str, model_id: str, prompt_hash: str, params_hash: str = ""
    ) -> bytes:
        raw = f"ai:{model_id}:{prompt_hash}:{params_hash}:{window_hash}"
        return raw.encode("utf-8")

    def get_ai_answers(
        self,
        window_hashes: list[str],
        model_id: str,
        prompt_hash: str,
        params_hash: str = "",
    ) -> dict[str, Any]:
        unique_hashes = list(dict.fromkeys(window_hashes))
        keys = [
            self.ai_key(window_hash, model_id, prompt_hash, params_hash)
            for window_hash in unique_hashes
        ]
        raw = self._backend.get_many(keys)
        results: dict[str, Any] = {}
        for window_hash, key in zip(unique_hashes, keys):
            blob = raw.get(key)
            if blob is not None:
                results[window_hash] = json.loads(blob.decode("utf-8"))
        row_hits = sum(1 for h in window_hashes if h in results)
        self.stats.ai_hits += row_hits
        self.stats.ai_misses += len(window_hashes) - row_hits
        return results

    def put_ai_answers(
        self,
        answers: dict[str, Any],
        model_id: str,
        prompt_hash: str,
        params_hash: str = "",
    ) -> None:
        items = [
            (
                self.ai_key(window_hash, model_id, prompt_hash, params_hash),
                json.dumps(value, separators=(",", ":")).encode("utf-8"),
            )
            for window_hash, value in answers.items()
        ]
        self._backend.put_many(items)

    @staticmethod
    def agg_key(snapshot_id: str, sql_hash: str, params_hash: str = "") -> bytes:
        return f"agg:{snapshot_id}:{sql_hash}:{params_hash}".encode("utf-8")

    def get_aggregate(
        self, snapshot_id: str, sql_hash: str, params_hash: str = ""
    ) -> pa.Table | None:
        blob = self._backend.get(self.agg_key(snapshot_id, sql_hash, params_hash))
        if blob is None:
            self.stats.agg_misses += 1
            return None
        self.stats.agg_hits += 1
        decompressed = zlib.decompress(blob)
        reader = ipc.open_stream(decompressed)
        return reader.read_all()

    def put_aggregate(
        self,
        snapshot_id: str,
        sql_hash: str,
        table: pa.Table,
        params_hash: str = "",
    ) -> None:
        sink = pa.BufferOutputStream()
        with ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        compressed = zlib.compress(sink.getvalue().to_pybytes(), level=1)
        self._backend.put(
            self.agg_key(snapshot_id, sql_hash, params_hash), compressed
        )

    def put_trajectory_locations(
        self, locations: dict[str, dict[str, Any]]
    ) -> None:
        items = [
            (
                f"tidx:{trajectory_id}".encode("utf-8"),
                json.dumps(meta, separators=(",", ":")).encode("utf-8"),
            )
            for trajectory_id, meta in locations.items()
        ]
        self._backend.put_many(items)

    def get_trajectory_location(self, trajectory_id: str) -> dict[str, Any] | None:
        blob = self._backend.get(f"tidx:{trajectory_id}".encode("utf-8"))
        if blob is None:
            self.stats.index_misses += 1
            return None
        self.stats.index_hits += 1
        return json.loads(blob.decode("utf-8"))

    def get_watermark(self, source_uri: str, file_path: str) -> dict[str, Any] | None:
        key = f"wm:{hashlib.sha256(f'{source_uri}|{file_path}'.encode()).hexdigest()}".encode()
        blob = self._backend.get(key)
        return json.loads(blob.decode("utf-8")) if blob is not None else None

    def put_watermark(
        self, source_uri: str, file_path: str, etag: str, size_bytes: int
    ) -> None:
        key = f"wm:{hashlib.sha256(f'{source_uri}|{file_path}'.encode()).hexdigest()}".encode()
        payload = {
            "source_uri": source_uri,
            "file_path": file_path,
            "etag": etag,
            "size_bytes": size_bytes,
            "ingested_at": time.time(),
        }
        self._backend.put(key, json.dumps(payload, separators=(",", ":")).encode())

    def put_human_label(
        self,
        query_id: str,
        item_id: str,
        trajectory_id: str,
        human_label: str,
        notes: str = "",
    ) -> dict[str, Any]:
        record = {
            "item_id": item_id,
            "query_id": query_id,
            "trajectory_id": trajectory_id,
            "human_label": human_label,
            "notes": notes,
            "labeled_at": datetime.now(timezone.utc).isoformat(),
        }
        key = f"lbl:{query_id}:{item_id}".encode("utf-8")
        self._backend.put(key, json.dumps(record, separators=(",", ":")).encode())
        return record

    def list_human_labels(self, query_id: str | None = None) -> list[dict[str, Any]]:
        prefix = f"lbl:{query_id}:".encode("utf-8") if query_id else b"lbl:"
        return [
            json.loads(value.decode("utf-8"))
            for _, value in self._backend.scan_prefix(prefix)
        ]

    def put_layout(self, name: str, layout: dict[str, Any]) -> None:
        self._backend.put(
            f"layout:{name}".encode("utf-8"),
            json.dumps(layout, separators=(",", ":")).encode("utf-8"),
        )

    def get_layout(self, name: str) -> dict[str, Any] | None:
        blob = self._backend.get(f"layout:{name}".encode("utf-8"))
        return json.loads(blob.decode("utf-8")) if blob is not None else None
