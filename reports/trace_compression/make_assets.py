"""Build every shared asset from the train split.

    python make_assets.py lines [min_share]   tracecodec line assets, one cluster per task
    python make_assets.py zstd                zstd dictionaries of 112 KB, 1 MB, and 4 MB

Only train traces are read. The zstd dictionaries train on one random 128 KB
chunk from each of 6,000 train traces. The parameter search returned a 50 KB
dictionary for the 4 MB target, so the 4 MB dictionary uses fixed parameters.
"""

import collections
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import corpus
import tracecodec
import zstandard


def build(group):
    """Build one cluster from the train traces of a task."""
    return tracecodec.build_cluster(lambda: (raw for _, raw in corpus.read(group)))


def _configure(min_share):
    tracecodec.MIN_SHARE = min_share


def lines(min_share):
    by_task = collections.defaultdict(list)
    for row in corpus.index("train"):
        by_task[(row["bench"], row["task"])].append(row)
    groups = sorted(by_task.values(), key=len, reverse=True)
    name = f"{corpus.DATA}/assets/lines" + (f"-{min_share}" if min_share else "")
    with ProcessPoolExecutor(4, initializer=_configure, initargs=(min_share,)) as pool:
        tracecodec.save_assets(name, list(pool.map(build, groups)))
    print(
        name,
        sum(os.path.getsize(os.path.join(name, f)) for f in os.listdir(name)),
        "bytes",
    )


def zstd():
    random.seed(0)
    rows = random.sample(corpus.index("train"), 6000)
    rows.sort(key=lambda row: (row["shard"], row["offset"]))
    samples = []
    for _, raw in corpus.read(rows):
        start = random.randrange(max(1, len(raw) - (128 << 10)))
        samples.append(raw[start : start + (128 << 10)])
    for name, size in (("112k", 112 << 10), ("1m", 1 << 20), ("4m", 4 << 20)):
        search = {"k": 1024, "f": 26} if name == "4m" else {"steps": 4, "threads": 4}
        dictionary = zstandard.train_dictionary(size, samples, d=8, level=19, **search)
        with open(f"{corpus.DATA}/assets/zstd-{name}.dict", "wb") as out:
            out.write(dictionary.as_bytes())
        print(name, len(dictionary.as_bytes()), "bytes")


if __name__ == "__main__":
    os.makedirs(f"{corpus.DATA}/assets", exist_ok=True)
    if sys.argv[1] == "lines":
        lines(float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
    else:
        zstd()
