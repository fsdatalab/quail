"""Store the test split as a table of steps and append one result row.

    python bench_tables.py parquet-unsorted-3     25 Parquet files in sample order, zstd level 3
    python bench_tables.py parquet-unsorted-19    the same files at zstd level 19
    python bench_tables.py vortex-unsorted-default   25 Vortex files, default encodings
    python bench_tables.py vortex-unsorted-compact   25 Vortex files, compact encodings
    python bench_tables.py vortex-sorted-compact     one sorted Vortex file per harness
    python bench_tables.py iceberg-sorted-19      Iceberg table (pyiceberg, SQLite catalog), zstd level 19

Each trace becomes one header row (step_idx -1) and one row per step. The
frequent step fields get typed columns; nested objects are compact JSON
strings in separate columns. `keys` holds the key order of the step, `style`
the JSON style, and `raw` the whole trace when no style reproduces the bytes,
so every trace rebuilds byte-exactly.

Vortex is a columnar file format with BtrBlocks-style cascading encodings
(FSST, FastLanes, ALP, dictionary, run-end); its compact mode favors size.

The Iceberg table is partitioned by harness and sorted by model, task,
trace_id, and step_idx. An Iceberg table stores its rows in Parquet files, so
the run also reports the Parquet data bytes and the metadata bytes apart.
All bytes under the table directory count, the SQLite catalog included.
Speeds are raw bytes per CPU-second of the writing or reading processes.
"""

import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby

import corpus
import pyarrow as pa
import pyarrow.parquet as pq
import shredcodec

TYPED = {
    "source": str,
    "step_id": int,
    "timestamp": str,
    "model_name": str,
    "message": str,
    "reasoning_content": str,
}
NESTED = ("tool_calls", "observation", "metrics", "extra")
SORT = ("harness", "model", "task", "trace_id", "step_idx")
SCHEMA = pa.schema(
    [(name, pa.string()) for name in ("trace_id", "harness", "model", "task")]
    + [
        ("step_idx", pa.int32()),
        ("keys", pa.string()),
        ("source", pa.string()),
        ("step_id", pa.int64()),
    ]
    + [
        (name, pa.string())
        for name in (
            "timestamp",
            "model_name",
            "content_type",
            "tool_name",
            "message",
            "reasoning_content",
            "tool_calls_json",
            "observation_json",
            "metrics_json",
            "extra_json",
            "other_json",
            "header_json",
        )
    ]
    + [("style", pa.int32()), ("raw", pa.binary())]
)


def _utf8(text):
    try:
        text.encode()
    except UnicodeEncodeError:
        return False
    return True


def _json(value):
    text = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    return text if _utf8(text) else json.dumps(value, separators=(",", ":"))


def to_rows(row, raw):
    """Return the header row and the step rows of one trace."""
    base = {
        "trace_id": row["id"],
        "harness": row["harness"],
        "model": row["model"],
        "task": f"{row['bench']}/{row['task']}",
    }
    obj, style = shredcodec.parse(raw)
    steps = obj.get("steps") if isinstance(obj, dict) else None
    if not isinstance(steps, list) or not all(isinstance(step, dict) for step in steps):
        return [{**base, "step_idx": -1, "style": shredcodec.RAW, "raw": raw}]
    header = {key: None if key == "steps" else value for key, value in obj.items()}
    rows = [{**base, "step_idx": -1, "style": style, "header_json": _json(header)}]
    for index, step in enumerate(steps):
        out = {**base, "step_idx": index, "keys": _json(list(step))}
        other = {}
        for key, value in step.items():
            if value is None:
                continue
            if (
                key in TYPED
                and type(value) is TYPED[key]
                and (TYPED[key] is int or _utf8(value))
            ):
                out[key] = value
            elif key in NESTED:
                out[key + "_json"] = _json(value)
            else:
                other[key] = value
        if other:
            out["other_json"] = _json(other)
        message, calls = step.get("message"), step.get("tool_calls")
        out["content_type"] = (
            "none"
            if message is None
            else "text"
            if isinstance(message, str)
            else "parts"
        )
        if (
            isinstance(calls, list)
            and calls
            and isinstance(calls[0], dict)
            and isinstance(calls[0].get("function_name"), str)
        ):
            out["tool_name"] = (
                calls[0]["function_name"] if _utf8(calls[0]["function_name"]) else None
            )
        rows.append(out)
    return rows


def rebuild(records):
    """Return the exact trace bytes from its rows, sorted by step_idx."""
    head = records[0]
    if head["style"] == shredcodec.RAW:
        return head["raw"]
    obj = json.loads(head["header_json"])
    steps = []
    for record in records[1:]:
        other = json.loads(record["other_json"]) if record["other_json"] else {}
        step = {}
        for key in json.loads(record["keys"]):
            if key in other:
                step[key] = other[key]
            elif key in TYPED:
                step[key] = record[key]
            elif key in NESTED and record[key + "_json"] is not None:
                step[key] = json.loads(record[key + "_json"])
            else:
                step[key] = None
        steps.append(step)
    obj["steps"] = steps
    return shredcodec.dump(obj, head["style"])


def to_table(rows):
    """Return (Arrow table, {trace_id: SHA-1 of the raw bytes}, raw bytes) for index rows."""
    records, digests, raw_bytes = [], {}, 0
    for row, raw in corpus.read(rows):
        records += to_rows(row, raw)
        digests[row["id"]] = hashlib.sha1(raw).hexdigest()
        raw_bytes += len(raw)
    return pa.Table.from_pylist(records, schema=SCHEMA), digests, raw_bytes


def verify(table, digests):
    """Count the traces of an Arrow table that rebuild byte-exactly."""
    records = sorted(
        table.to_pylist(), key=lambda record: (record["trace_id"], record["step_idx"])
    )
    exact = 0
    for trace_id, group in groupby(records, key=lambda record: record["trace_id"]):
        exact += hashlib.sha1(rebuild(list(group))).hexdigest() == digests[trace_id]
    return exact


def write_file(table, path, method):
    """Write an Arrow table as one Parquet or Vortex file."""
    if method.startswith("vortex"):
        import vortex

        options = vortex.io.VortexWriteOptions
        (options.compact() if method.endswith("compact") else options.default()).write(
            table, path
        )
    else:
        level = int(method.rsplit("-", 1)[1])
        pq.write_table(table, path, compression="zstd", compression_level=level)


def read_file(path, method):
    """Read one Parquet or Vortex file as an Arrow table."""
    if method.startswith("vortex"):
        import vortex

        return vortex.open(path).scan().read_all().to_arrow_table()
    return pq.read_table(path)


def file_part(job):
    """Write and verify one file; return (raw, exact, write CPU seconds, read CPU seconds)."""
    path, rows, method = job
    table, digests, raw_bytes = to_table(rows)
    if "-sorted" in method:
        table = table.sort_by([(name, "ascending") for name in SORT])
    start = time.process_time()
    write_file(table, path, method)
    middle = time.process_time()
    exact = verify(read_file(path, method), digests)
    return raw_bytes, exact, middle - start, time.process_time() - middle


def files(directory, rows, method):
    """Write the split as files: 400 traces each in sample order, or one sorted file per harness."""
    suffix = "vortex" if method.startswith("vortex") else "parquet"
    if "-sorted" in method:
        rows = sorted(rows, key=lambda row: row["harness"])
        parts = [
            list(group) for _, group in groupby(rows, key=lambda row: row["harness"])
        ]
    else:
        parts = [rows[i : i + 400] for i in range(0, len(rows), 400)]
    jobs = [
        (f"{directory}/part-{n:04d}.{suffix}", part, method)
        for n, part in enumerate(parts)
    ]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(file_part, jobs))
    return [sum(column) for column in zip(*results)]


def iceberg(directory, rows):
    from pyiceberg.catalog.sql import SqlCatalog
    from pyiceberg.expressions import EqualTo
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.schema import Schema
    from pyiceberg.table.sorting import SortField, SortOrder
    from pyiceberg.transforms import IdentityTransform
    from pyiceberg.types import (
        BinaryType,
        IntegerType,
        LongType,
        NestedField,
        StringType,
    )

    kinds = {
        pa.string(): StringType(),
        pa.int32(): IntegerType(),
        pa.int64(): LongType(),
        pa.binary(): BinaryType(),
    }
    schema = Schema(
        *[
            NestedField(n, field.name, kinds[field.type], required=False)
            for n, field in enumerate(SCHEMA, 1)
        ]
    )
    column = {field.name: n for n, field in enumerate(SCHEMA, 1)}
    catalog = SqlCatalog(
        "local",
        uri=f"sqlite:///{directory}/catalog.db",
        warehouse=f"file://{directory}/warehouse",
    )
    catalog.create_namespace("traces")
    table = catalog.create_table(
        "traces.steps",
        schema=schema,
        partition_spec=PartitionSpec(
            PartitionField(column["harness"], 1000, IdentityTransform(), "harness")
        ),
        sort_order=SortOrder(
            *[
                SortField(column[name], IdentityTransform())
                for name in ("model", "task", "trace_id", "step_idx")
            ]
        ),
        properties={
            "write.parquet.compression-codec": "zstd",
            "write.parquet.compression-level": "19",
        },
    )
    rows = sorted(rows, key=lambda row: row["harness"])
    by_harness = [
        list(group) for _, group in groupby(rows, key=lambda row: row["harness"])
    ]
    raw_bytes = exact = 0
    write_seconds = read_seconds = 0.0
    for start in range(0, len(by_harness), 4):
        batch = [row for group in by_harness[start : start + 4] for row in group]
        arrow, digests, size = to_table(batch)
        raw_bytes += size
        arrow = arrow.sort_by([(name, "ascending") for name in SORT])
        begin = time.process_time()
        table.append(arrow.cast(table.schema().as_arrow()))
        write_seconds += time.process_time() - begin
        del arrow
        for group in by_harness[start : start + 4]:
            begin = time.process_time()
            back = table.scan(
                row_filter=EqualTo("harness", group[0]["harness"])
            ).to_arrow()
            exact += verify(back, digests)
            read_seconds += time.process_time() - begin
    return raw_bytes, exact, write_seconds, read_seconds


def column_sizes(directory):
    """Return (rows, {column: compressed bytes}) over the Parquet data files."""
    columns, num_rows = {}, 0
    for folder, _, names in os.walk(directory):
        for name in names:
            if not name.endswith(".parquet") or "/metadata" in folder:
                continue
            meta = pq.ParquetFile(os.path.join(folder, name)).metadata
            num_rows += meta.num_rows
            for group in range(meta.num_row_groups):
                for index in range(meta.num_columns):
                    chunk = meta.row_group(group).column(index)
                    columns[chunk.path_in_schema] = (
                        columns.get(chunk.path_in_schema, 0)
                        + chunk.total_compressed_size
                    )
    return num_rows, columns


def measure(method, limit=None):
    """Run one table method and return its result row."""
    rows = corpus.index(corpus.SPLIT)[:limit]
    directory = f"{corpus.RESULTS}/tables/{method}"
    shutil.rmtree(directory, ignore_errors=True)
    os.makedirs(directory)
    if not method.startswith("iceberg"):
        raw_bytes, exact, write_seconds, read_seconds = files(directory, rows, method)
    else:
        raw_bytes, exact, write_seconds, read_seconds = iceberg(directory, rows)
    sizes = {"data": 0, "metadata": 0}
    for folder, _, names in os.walk(directory):
        for name in names:
            path = os.path.join(folder, name)
            sizes[
                "data"
                if name.endswith((".parquet", ".vortex")) and "/metadata" not in folder
                else "metadata"
            ] += os.path.getsize(path)
    row = {
        "method": method,
        "traces": len(rows),
        "raw": raw_bytes,
        "packed": sum(sizes.values()),
        "data_bytes": sizes["data"],
        "metadata_bytes": sizes["metadata"],
        "exact": exact,
        "compress_seconds": write_seconds,
        "decompress_seconds": read_seconds,
    }
    row["rows"], row["columns"] = column_sizes(directory)
    shutil.rmtree(directory)
    return row


def main():
    row = measure(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
    with open(f"{corpus.RESULTS}/tables.jsonl", "a") as out:
        out.write(json.dumps(row) + "\n")
    print(row, "ratio", round(row["raw"] / row["packed"], 2))


if __name__ == "__main__":
    main()
