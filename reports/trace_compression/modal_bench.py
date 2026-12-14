"""Run the test-split benchmarks on Modal, one core per per-trace job.

    modal run modal_bench.py::upload
    modal run --detach modal_bench.py::run --run-id <id> 2>&1 | tee <log>
    modal volume get quail-results /trace-compression/<id> <folder>
    TRACE_RESULTS=<folder>/<id> python report.py

`upload` copies the test shards and the assets from $TRACE_DATA to the volume
`trace-compression-data`. `run` fans every per-trace method out over slices of
100 traces, starts the corpus, table, history, and field jobs, prints each
function call id, and writes the result files to the volume `quail-results`
under `/trace-compression/<id>`. Pass `--methods a,b` to run a subset and
`--long-jobs ""` to skip the single-container jobs.

Each per-trace job runs on one reserved core, so speeds are single-thread.
"""

import io
import json
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
PER_TRACE = (
    "tracecodec-ppmd,tracecodec-zstd,tracecodec-ppmd-no-assets,ppmd-raw,shred-ppmd,"
    "shred-zstd,zstd-3,zstd-19,zstd-19-long,zstd-19-dict-112k,zstd-19-dict-1m,"
    "zstd-19-dict-4m,xz-9e,brotli-11,tracecodec-ppmd-small-assets"
)
LONG = (
    "corpus:concat-zstd-3,corpus:concat-zstd-19-long,corpus:concat-xz-9e,"
    "corpus:sorted-zstd-19-long,corpus:sorted-zstd-3-long,corpus:sorted-zstd-19-w31,"
    "corpus:frames-zstd-19-long,corpus:tracecodec-corpus,corpus:tracecodec-corpus-zstd,"
    "corpus:tracecodec-corpus-assets,corpus:shred-corpus-zstd,table:parquet-unsorted-3,"
    "table:parquet-unsorted-19,table:iceberg-sorted-19,table:vortex-unsorted-default,"
    "table:vortex-unsorted-compact,table:vortex-sorted-compact,history,fields"
)
SLICE = 100

app = modal.App("quail-milestone1")
data = modal.Volume.from_name("trace-compression-data", create_if_missing=True)
results = modal.Volume.from_name("quail-results")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(
        "zstandard==0.26.0",
        "pyppmd==1.3.3",
        "brotli==1.2.1",
        "pyarrow==26.0.1",
        "pyiceberg[sql-sqlite]==0.12.0",
        "vortex-data==0.97.0",
    )
    .env(
        {
            "TRACE_DATA": "/data",
            "TRACE_RESULTS": "/tmp/results",
            "PYTHONPATH": "/root/tc",
        }
    )
    .add_local_dir(HERE, "/root/tc", ignore=["__pycache__", "*.sh", "*.md"])
)
common = {"image": image, "volumes": {"/data": data}, "timeout": 4 * 3600}


@app.function(cpu=1, memory=6144, max_containers=300, **common)
def per_trace(method, start):
    """Run one per-trace method on one slice of the test split, sorted by task."""
    import corpus

    import bench

    rows = sorted(corpus.index("test"), key=lambda row: (row["bench"], row["task"]))
    return bench.run((method, rows[start : start + SLICE]))


@app.function(cpu=8, memory=32768, **common)
def long_job(name):
    """Run one corpus, table, history, or field job and return its result."""
    os.makedirs("/tmp/results", exist_ok=True)
    kind, _, method = name.partition(":")
    if kind == "corpus":
        import bench_corpus

        return bench_corpus.measure(method)
    if kind == "table":
        import bench_tables

        return bench_tables.measure(method)
    if kind == "history":
        import history

        return history.measure(20)
    import fields

    return fields.measure()


@app.local_entrypoint()
def upload(assets_only: bool = False):
    """Copy the test shards and the assets to the data volume."""
    root = os.environ["TRACE_DATA"]
    with data.batch_upload(force=True) as batch:
        batch.put_directory(f"{root}/assets", "/assets")
        if not assets_only:
            for name in sorted(os.listdir(f"{root}/shards")):
                if name.startswith("test-"):
                    batch.put_file(f"{root}/shards/{name}", f"/shards/{name}")


@app.local_entrypoint()
def run(
    run_id: str, methods: str = PER_TRACE, long_jobs: str = LONG, traces: int = 10000
):
    """Start every job, print the call ids, and save the results to the results volume."""
    long_calls = {name: long_job.spawn(name) for name in long_jobs.split(",") if name}
    for name, call in long_calls.items():
        print(f"{name} {call.object_id}", flush=True)
    names = [name for name in methods.split(",") if name]
    jobs = [(name, start) for name in names for start in range(0, traces, SLICE)]
    files = {}
    by_method = {name: [] for name in names}
    assets = dict.fromkeys(names, 0)
    outcomes = per_trace.starmap(jobs, return_exceptions=True)
    for (name, start), outcome in zip(jobs, outcomes):
        if isinstance(outcome, Exception):
            print(f"FAILED {name} {start}: {outcome!r}"[:300], flush=True)
            continue
        by_method[name] += outcome[0]
        assets[name] = outcome[1]
    for name, rows in by_method.items():
        meta = {"method": name, "asset_bytes": assets[name], "traces": len(rows)}
        files[f"{name}.jsonl"] = "".join(
            json.dumps(row) + "\n" for row in [meta] + rows
        )
        raw, packed = sum(r["raw"] for r in rows), sum(r["packed"] for r in rows)
        print(
            f"{name:28} ratio {raw / packed:6.2f} packed {packed} "
            f"compress {raw / 1e6 / sum(r['compress_seconds'] for r in rows):7.1f} MB/s "
            f"decompress {raw / 1e6 / sum(r['decompress_seconds'] for r in rows):7.1f} MB/s "
            f"exact {sum(r['exact'] for r in rows)}/{len(rows)}",
            flush=True,
        )
    save(run_id, files)
    lines = {"corpus": [], "table": []}
    files = {}
    for name, call in long_calls.items():
        result = call.get()
        print(name, json.dumps(result)[:400], flush=True)
        kind = name.partition(":")[0]
        if kind in lines:
            lines[kind].append(json.dumps(result) + "\n")
        else:
            files[f"{kind}.json"] = json.dumps(result)
        files.update(
            {
                f"{k}s.jsonl" if k == "table" else f"{k}.jsonl": "".join(v)
                for k, v in lines.items()
                if v
            }
        )
        save(run_id, files)


def save(run_id, files):
    """Write result files to quail-results:/trace-compression/<run_id>."""
    with results.batch_upload(force=True) as batch:
        for name, text in files.items():
            batch.put_file(
                io.BytesIO(text.encode()), f"/trace-compression/{run_id}/{name}"
            )
