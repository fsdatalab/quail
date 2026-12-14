"""Read traces from the shards that fetch.py writes under $TRACE_DATA.

Benchmarks read the split named by $TRACE_SPLIT (default: test) and write
under $TRACE_RESULTS (default: $TRACE_DATA/results).
"""

import glob
import json
import os

import zstandard

DATA = os.environ.get("TRACE_DATA", "data")
SPLIT = os.environ.get("TRACE_SPLIT", "test")
RESULTS = os.environ.get("TRACE_RESULTS") or (
    f"{DATA}/results" if SPLIT == "test" else f"{DATA}/results-{SPLIT}"
)


def index(split):
    """Return one row per trace of a split: id, harness, model, task, and shard position."""
    rows = []
    for path in sorted(glob.glob(f"{DATA}/shards/{split}-*.jsonl")):
        with open(path) as lines:
            for line in lines:
                row = json.loads(line)
                row["shard"] = path[:-6] + ".bin"
                rows.append(row)
    return rows


def read(rows):
    """Yield (row, raw trace bytes) for each index row."""
    decompressor = zstandard.ZstdDecompressor()
    for row in rows:
        with open(row["shard"], "rb") as shard:
            shard.seek(row["offset"])
            yield row, decompressor.decompress(shard.read(row["length"]))
