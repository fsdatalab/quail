"""Store agent traces in the ATIF format as Parquet tables, and restore them.

ATIF is the Agent Trajectory Interchange Format, version 2.0:
https://atif.harborframework.com/spec/v2.0
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SUFFIXES = (".atif.jsonl", ".atif-e.jsonl", "trajectory.json")
TIME = pa.timestamp("us", tz="UTC")
TOKENS = pa.list_(pa.int64())
KEYS = {"file": pa.string(), "line": pa.int64()}

COLUMNS = {
    "trajectories": {
        "trajectory_id": ("/trajectory_id", pa.string()),
        "session_id": ("/session_id", pa.string()),
        "title": ("/trajectory/title", pa.string()),
        "status": ("/trajectory/status", pa.string()),
        "agent_name": ("/trajectory/agent/name", pa.string()),
        "agent_version": ("/trajectory/agent/version", pa.string()),
        "model_name": ("/trajectory/agent/model/name", pa.string()),
        "system_instructions": (
            "/trajectory/agent/system_instructions", pa.string()),
        "parent_trajectory_id": ("/trajectory/parent_trajectory_id", pa.string()),
        "parent_reason": ("/trajectory/parent_reason", pa.string()),
        "start_time": ("/trajectory/start_time", TIME),
        "end_time": ("/trajectory/end_time", TIME),
        "step_count": ("/trajectory/step_count", pa.int64()),
        "total_input_tokens": (
            "/trajectory/final_metrics/total_input_tokens", pa.int64()),
        "total_output_tokens": (
            "/trajectory/final_metrics/total_output_tokens", pa.int64()),
        "total_cost_usd": (
            "/trajectory/final_metrics/total_cost_usd", pa.float64()),
    },
    "steps": {
        "trajectory_id": ("/trajectory_id", pa.string()),
        "session_id": ("/session_id", pa.string()),
        "step_id": ("/step/step_id", pa.int64()),
        "source": ("/step/source", pa.string()),
        "agent_name": ("/step/agent_name", pa.string()),
        "model_name": ("/step/model/name", pa.string()),
        "original_trajectory_id": ("/step/original_trajectory_id", pa.string()),
        "start_time": ("/step/start_time", TIME),
        "end_time": ("/step/end_time", TIME),
        "stop_reason": ("/step/stop_reason", pa.string()),
        "input_tokens": ("/step/metrics/input_tokens", pa.int64()),
        "output_tokens": ("/step/metrics/output_tokens", pa.int64()),
        "cache_read_tokens": ("/step/metrics/cache_read_tokens", pa.int64()),
        "reasoning_tokens": ("/step/metrics/reasoning_tokens", pa.int64()),
        "cost_usd": ("/step/metrics/cost_usd", pa.float64()),
        "prompt_token_ids": ("/step/metrics/prompt_token_ids", TOKENS),
        "completion_token_ids": ("/step/metrics/completion_token_ids", TOKENS),
        "logprobs": ("/step/metrics/logprobs", pa.list_(pa.float64())),
        "compaction_summary": ("/step/compaction/summary", pa.string()),
    },
    "actions": {
        "action_id": ("/action_id", pa.string()),
        "type": ("/type", pa.string()),
        "name": ("/name", pa.string()),
        "errored": ("/errored", pa.bool_()),
        "start_time": ("/start_time", TIME),
        "end_time": ("/end_time", TIME),
        "canonical_type": ("/canonical/type", pa.string()),
        "exit_code": ("/canonical/shell_command/exit_code", pa.int64()),
    },
}
TEXTS = {
    "trajectories": {},
    "steps": {
        "content_text": re.compile(r"/step/content/\d+/text"),
        "content_reasoning": re.compile(r"/step/content/\d+/reasoning/text"),
    },
    "actions": {"output_text": re.compile(r"/output/\d+/text")},
}
PARENTS = {"trajectory_id": pa.string(), "step_id": pa.int64()}
FIELD_KEYS = KEYS | PARENTS | {"action_index": pa.int64(), "action_id": pa.string()}
SCHEMAS = {
    name: pa.schema(
        KEYS
        | (PARENTS | {"action_index": pa.int64()} if name == "actions" else {})
        | {column: found[1] for column, found in columns.items()}
        | {column: pa.string() for column in TEXTS[name]})
    for name, columns in COLUMNS.items()
} | {"fields": pa.schema(FIELD_KEYS | {
    "path": pa.string(), "type": pa.string(), "value": pa.string()})}
RECORD_TABLES = {"trajectory": "trajectories", "step": "steps"}
ROW_GROUP_ROWS = {"trajectories": 512, "steps": 512, "actions": 512,
                  "fields": 65_536}
BUFFERED_ROWS = 200_000


def import_atif(source: str | Path, directory: str | Path) -> dict[str, Path]:
    """Write the ATIF traces at ``source`` as Parquet tables.

    The tables are ``trajectories``, ``steps``, and ``actions``, and
    ``fields``, which holds one row for each value without a column. The
    ``atif`` package reads the files, upgrades ATIF v1 files, and combines
    event logs.

    Args:
        source: An ATIF file, or a folder to search for ``*.atif.jsonl``,
            ``*.atif-e.jsonl``, and ``*trajectory.json`` files. Of files
            that differ only in the suffix, Quail reads the first kind.
        directory: The folder to write, one Parquet file for each table.

    Returns:
        Each table's Parquet file, by table name.

    Raises:
        FileNotFoundError: ``source`` holds no ATIF file.
    """
    source, directory = Path(source), Path(directory)
    files = _files(source)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {name: directory / f"{name}.parquet" for name in SCHEMAS}
    rows = {name: [] for name in SCHEMAS}

    def flush():
        for name, found in rows.items():
            writers[name].write_table(
                pa.Table.from_pylist(found, SCHEMAS[name]), ROW_GROUP_ROWS[name])
            found.clear()

    with ExitStack() as stack:
        writers = {
            name: stack.enter_context(pq.ParquetWriter(
                path, SCHEMAS[name], compression="zstd", compression_level=9))
            for name, path in paths.items()}
        for name, path in files.items():
            for line, record in enumerate(_records(path), 1):
                _add_record(rows, {"file": name, "line": line}, record)
            if sum(map(len, rows.values())) > BUFFERED_ROWS:
                flush()
        flush()
    return paths


def export_atif(directory: str | Path, target: str | Path) -> list[Path]:
    """Write tables from ``import_atif`` as ATIF v2.0 files.

    Args:
        directory: The folder ``import_atif`` wrote.
        target: The folder to write, one ``.atif.jsonl`` file for each file
            that ``import_atif`` read.

    Returns:
        The files written.

    Raises:
        ValueError: A file's name leaves ``target``.
    """
    tables = {}
    for name, schema in SCHEMAS.items():
        table = pq.read_table(Path(directory) / f"{name}.parquet")
        tables[name] = table.cast(pa.schema(
            (field.name, pa.timestamp("us") if field.type == TIME else field.type)
            for field in schema)).to_pylist()
    records, texts = {}, {}
    for name, columns in COLUMNS.items():
        for row in tables[name]:
            key = (row["file"], row["line"], row.get("action_index"))
            texts[key] = row
            records[key] = {
                pointer: _json_value(row[column])
                for column, (pointer, _) in columns.items()
                if row[column] is not None}
            if name != "actions":
                records[key]["/type"] = "step" if name == "steps" else "trajectory"
    for row in tables["fields"]:
        key = (row["file"], row["line"], row["action_index"])
        records.setdefault(key, {})[row["path"]] = _field_value(row, texts.get(key))
    files = {}
    for file, line, action in sorted(
            records, key=lambda key: (*key[:2], -1 if key[2] is None else key[2])):
        value = _nested(records[file, line, action])
        if action is None:
            files.setdefault(file, []).append(value)
        else:
            files[file][-1]["step"].setdefault("actions", []).append(value)
    root = Path(target).resolve()
    written = []
    for file, lines in files.items():
        path = (root / f"{_stem(file)}.atif.jsonl").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"file {file!r} leaves {root}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as out:
            out.writelines(
                json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
        written.append(path)
    return written


def _stem(file: str) -> str:
    for suffix in (*SUFFIXES[:2], ".json", ".jsonl"):
        if file.endswith(suffix):
            return file.removesuffix(suffix)
    return file


def _files(source: Path) -> dict[str, Path]:
    """Return the ATIF files at ``source`` by name, one for each stem."""
    if source.is_file():
        return {source.name: source}
    stems = {}
    for suffix in SUFFIXES:
        for path in sorted(source.rglob(f"*{suffix}")):
            name = path.relative_to(source).as_posix()
            stems.setdefault(_stem(name), (name, path))
    if not stems:
        raise FileNotFoundError(f"no ATIF file in {str(source)!r}")
    return dict(stems[stem] for stem in sorted(stems))


def _records(path: Path) -> Iterator[dict]:
    """Yield the records of one ATIF file as v2.0 trajectories."""
    import atif

    if atif.detect_format(path).kind == "v2_trajectories":
        yield from atif.iter_raw_records(path, unknown="preserve")
    else:
        document = atif.dumps(atif.load_trajectories(path))
        yield from map(json.loads, document.splitlines())


def _add_record(rows: dict, keys: dict, record: dict) -> None:
    table = RECORD_TABLES.get(record.get("type"))
    parents = {"trajectory_id": record.get("trajectory_id")}
    actions = []
    if table is not None:
        record = {name: value for name, value in record.items() if name != "type"}
    if table == "steps":
        step = dict(record["step"])
        parents["step_id"] = step.get("step_id")
        if step.get("actions"):
            actions = step.pop("actions")
        record["step"] = step
    _add_values(rows, table, keys, parents, record)
    for index, action in enumerate(actions):
        _add_values(rows, "actions", keys | parents | {"action_index": index},
                    {"action_id": action.get("action_id")}, action)


def _add_values(rows: dict, table: str | None, keys: dict, parents: dict,
                value: dict) -> None:
    """Add a record's or an action's row, and a field for each value left."""
    columns = {pointer: (column, kind) for column, (pointer, kind)
               in COLUMNS.get(table, {}).items()}
    whole = {pointer for pointer, (_, kind) in columns.items()
             if pa.types.is_list(kind)}
    row, texts = dict(keys), {}
    for path, leaf in _leaves(value, whole):
        if path in columns:
            column, kind = columns[path]
            row[column], exact = _column_value(leaf, kind)
            if exact:
                continue
        text = next((column for column, pattern in TEXTS.get(table, {}).items()
                     if isinstance(leaf, str) and pattern.fullmatch(path)), None)
        if text is None:
            kind, stored = _field(leaf)
        else:
            parts = texts.setdefault(text, [])
            start = sum(map(len, parts)) + 2 * len(parts)
            parts.append(leaf)
            kind, stored = "slice", f"{text}:{start}:{start + len(leaf)}"
        rows["fields"].append(keys | parents | {
            "path": path, "type": kind, "value": stored})
    if table is not None:
        rows[table].append(
            row | {column: "\n\n".join(parts) for column, parts in texts.items()})


def _leaves(value, whole: set, path: str = "") -> Iterator[tuple[str, object]]:
    """Yield each scalar and empty container, by its JSON Pointer."""
    if not isinstance(value, dict | list) or not value or path in whole:
        yield path, value
        return
    if isinstance(value, dict) and all(map(str.isdigit, value)):
        yield path, {}
    items = value.items() if isinstance(value, dict) else enumerate(value)
    for key, item in items:
        name = str(key).replace("~", "~0").replace("/", "~1")
        yield from _leaves(item, whole, f"{path}/{name}")


def _nested(values: dict[str, object]) -> dict:
    """Return the JSON object whose leaves are ``values``."""
    objects = {path for path, value in values.items() if value == {}}
    root = {}
    for path, value in values.items():
        *names, last = path.split("/")[1:]
        parent = root
        for name in names:
            parent = parent.setdefault(name, {})
        parent[last] = value

    def lists(value, path):
        if not isinstance(value, dict):
            return value
        found = {name: lists(item, f"{path}/{name}") for name, item in value.items()}
        if found and all(map(str.isdigit, found)) and path not in objects:
            return [found[name] for name in sorted(found, key=int)]
        return {name.replace("~1", "/").replace("~0", "~"): item
                for name, item in found.items()}

    return lists(root, "")


def _column_value(value, kind: pa.DataType) -> tuple[object, bool]:
    """Return ``value`` as a column holds it, and whether nothing is lost."""
    if pa.types.is_timestamp(kind):
        try:
            time = datetime.fromisoformat(value)
        except (TypeError, ValueError):
            return None, False
        if time.tzinfo is None:
            return None, False
        time = time.astimezone(UTC).replace(tzinfo=None)
        return time, _json_value(time) == value
    try:
        stored = pa.scalar(value, kind).as_py()
    except (pa.ArrowException, TypeError, OverflowError):
        return None, False
    return stored, value is not None and stored == value


def _json_value(value):
    if not isinstance(value, datetime):
        return value
    unit = ("seconds" if not value.microsecond
            else "microseconds" if value.microsecond % 1000 else "milliseconds")
    return value.isoformat(timespec=unit) + "Z"


def _field(value) -> tuple[str, str | None]:
    if isinstance(value, str):
        return "string", value
    if isinstance(value, dict | list):
        return ("object" if isinstance(value, dict) else "array"), None
    if value is None:
        return "null", None
    return ("boolean" if isinstance(value, bool) else "number"), json.dumps(value)


def _field_value(row: dict, texts: dict | None):
    kind, value = row["type"], row["value"]
    if kind == "slice":
        column, start, end = value.split(":")
        return texts[column][int(start):int(end)]
    if kind in ("boolean", "number"):
        return json.loads(value)
    return {"string": value, "object": {}, "array": [], "null": None}[kind]
