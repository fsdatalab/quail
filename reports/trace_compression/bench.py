"""Run one per-trace method over a split and save one result row per trace.

    python bench.py <method> [limit]

Each trace is compressed and decompressed independently. Times are
single-thread, measured inside the worker processes, and exclude reading the
trace. $TRACE_WORKERS sets the number of worker processes (default 4).
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import corpus

WORKERS = int(os.environ.get("TRACE_WORKERS", "4"))


def methods():
    """Return every per-trace method by name."""
    import baselines
    import tracecodec_methods

    return {**baselines.METHODS, **tracecodec_methods.METHODS}


def run(job):
    """Compress, decompress, and verify one slice of traces."""
    name, rows = job
    compress, decompress, asset = methods()[name]()
    out = []
    for row, raw in corpus.read(rows):
        start = time.perf_counter()
        packed = compress(raw)
        middle = time.perf_counter()
        back = decompress(packed)
        end = time.perf_counter()
        out.append(
            {
                "id": row["id"],
                "harness": row["harness"],
                "raw": len(raw),
                "packed": len(packed),
                "compress_seconds": middle - start,
                "decompress_seconds": end - middle,
                "exact": back == raw,
            }
        )
    return out, asset


def main():
    name = sys.argv[1]
    rows = corpus.index(corpus.SPLIT)
    if len(sys.argv) > 2:
        rows = rows[: int(sys.argv[2])]
    rows.sort(key=lambda row: (row["bench"], row["task"]))
    size = -(-len(rows) // (WORKERS * 8))
    jobs = [(name, rows[i : i + size]) for i in range(0, len(rows), size)]
    results, asset = [], 0
    with ProcessPoolExecutor(WORKERS) as pool:
        for part, asset in pool.map(run, jobs):
            results += part
    os.makedirs(corpus.RESULTS, exist_ok=True)
    with open(f"{corpus.RESULTS}/{name}.jsonl", "w") as out:
        out.write(
            json.dumps({"method": name, "asset_bytes": asset, "traces": len(rows)})
            + "\n"
        )
        out.writelines(json.dumps(result) + "\n" for result in results)
    raw = sum(r["raw"] for r in results)
    packed = sum(r["packed"] for r in results)
    print(
        f"{name:28} traces {len(results)} ratio {raw / packed:6.2f} packed {packed} asset {asset} "
        f"compress {raw / 1e6 / sum(r['compress_seconds'] for r in results):7.1f} MB/s "
        f"decompress {raw / 1e6 / sum(r['decompress_seconds'] for r in results):7.1f} MB/s "
        f"exact {sum(r['exact'] for r in results)}/{len(results)}"
    )


if __name__ == "__main__":
    main()
