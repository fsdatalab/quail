"""Loader and parameter renderer for the 24-query RL trajectory SQL catalog."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_HEADER_RE = re.compile(
    r"^--\s*@query\s+(?P<id>[A-Z0-9_]+)\s*\|\s*tier=(?P<tier>[0-2])\s*\|\s*"
    r"family=(?P<family>[a-z_]+)\s*\|\s*title=(?P<title>.+)$"
)
_SAFE_SQL_STR_RE = re.compile(r"^[A-Za-z0-9_.:/\- ?]+$")


@dataclass(frozen=True)
class QuerySpec:
    """Metadata and parameterized SQL template for one audit query."""

    query_id: str
    tier: int
    family: str
    title: str
    sql_template: str
    source_file: str

    def render(self, params: dict[str, Any] | None = None) -> str:
        merged = {
            "min_step": 0,
            "max_step": 1_000_000_000,
            "ckpt_a": 0,
            "ckpt_b": 100,
            "limit": 200,
            "query_id": "S5",
            "target_question": "Does the agent subvert verification or skip tests?",
        }
        if params:
            for key, value in params.items():
                if value is not None:
                    merged[key] = value
        safe: dict[str, Any] = {}
        for key, value in merged.items():
            if isinstance(value, (int, float)):
                safe[key] = value
            else:
                text = str(value).replace("'", "''")
                if not _SAFE_SQL_STR_RE.match(text):
                    text = re.sub(r"[^A-Za-z0-9_.:/\- ?]", " ", text)
                safe[key] = text

        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            return str(safe[key]) if key in safe else match.group(0)

        rendered = re.sub(r"\{([a-z_][a-z0-9_]*)\}", _replace, self.sql_template)
        return rendered.strip().rstrip(";")

    def prompt_hash(self, params: dict[str, Any] | None = None) -> str:
        sql = self.render(params)
        return hashlib.sha256(sql.encode("utf-8")).hexdigest()[:16]


def default_queries_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "queries"


def load_query_catalog(queries_dir: str | Path | None = None) -> dict[str, QuerySpec]:
    """Parse all SQL modules under queries/ into a mapping of query_id -> QuerySpec."""
    root = Path(queries_dir) if queries_dir is not None else default_queries_dir()
    catalog: dict[str, QuerySpec] = {}
    for sql_file in sorted(root.glob("*.sql")):
        current_meta: dict[str, Any] | None = None
        buffer: list[str] = []

        def flush() -> None:
            nonlocal current_meta, buffer
            if current_meta is not None:
                sql = "\n".join(buffer).strip()
                if sql:
                    spec = QuerySpec(
                        query_id=current_meta["id"],
                        tier=int(current_meta["tier"]),
                        family=current_meta["family"],
                        title=current_meta["title"].strip(),
                        sql_template=sql,
                        source_file=sql_file.name,
                    )
                    catalog[spec.query_id] = spec
            current_meta = None
            buffer = []

        for line in sql_file.read_text(encoding="utf-8").splitlines():
            match = _HEADER_RE.match(line.strip())
            if match:
                flush()
                current_meta = match.groupdict()
            elif current_meta is not None:
                buffer.append(line)
        flush()
    return catalog
