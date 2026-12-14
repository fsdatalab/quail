"""Sample 100k Harness Leaderboard trajectories and download them into shards.

    python fetch.py

The trajectories live in the public Hugging Face bucket
`harness-hub/harness-leaderboard` as `runs/<run>/<benchmark>/<trial>/agent/trajectory.json`.
The script reads the per-run indexes, keeps trials that are not reused copies,
samples 100k stratified by harness, splits 90/10 by the SHA-1 of the trace ID
within each harness, and writes `$TRACE_DATA/shards/<split>-<n>.bin` (one zstd-3
frame per trace) with a `.jsonl` index beside each shard.
"""

import collections
import gzip
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import zstandard
from corpus import DATA
from huggingface_hub import HfApi

BUCKET = "harness-hub/harness-leaderboard"
SAMPLE = 100_000
SHARD_TRACES = 400
api = HfApi()


def catalogue():
    """Return one row per trial that is not a reused copy, from the finished-run indexes."""
    files = [
        f
        for f in api.list_bucket_tree(BUCKET, prefix="index/finished", recursive=False)
        if f.type == "file"
    ]
    local = [
        (f.path, f"{DATA}/index/finished/{os.path.basename(f.path)}") for f in files
    ]
    api.download_bucket_files(BUCKET, local)
    rows = []
    for _, path in local:
        with gzip.open(path) as handle:
            entries = json.load(handle)["files"]
        model = next(
            (v[1].get("model") for k, v in entries.items() if k.endswith("/run.json")),
            None,
        )
        for key, value in entries.items():
            name = key.rsplit("/", 1)[1]
            if (
                not (name.startswith("trials-") and name.endswith(".jsonl"))
                or "reused" in name
            ):
                continue
            for trial in value[1]:
                if trial.get("reused_from") is None:
                    rows.append(
                        {
                            "id": trial["id"],
                            "harness": trial["harness"],
                            "model": model,
                            "bench": trial["benchmark"],
                            "task": trial["trial"].rsplit("__", 1)[0],
                            "run": trial["run_id"],
                            "path": f"runs/{trial['run_id']}/{trial['benchmark']}/{trial['trial']}/agent/trajectory.json",
                        }
                    )
    return rows


def sizes(rows):
    """Keep the rows whose trajectory file exists, with its size."""
    by_path = {row["path"]: row for row in rows}
    paths = list(by_path)

    def info(batch):
        for attempt in range(6):
            try:
                return [
                    (i.path, i.size) for i in api.get_bucket_paths_info(BUCKET, batch)
                ]
            except Exception:
                time.sleep(2**attempt)
        raise RuntimeError("bucket listing failed")

    found = []
    with ThreadPoolExecutor(8) as pool:
        for result in pool.map(
            info, [paths[i : i + 500] for i in range(0, len(paths), 500)]
        ):
            found += [
                {**by_path[path], "size": size} for path, size in result if size > 0
            ]
    return found


def sample(rows):
    """Sample stratified by harness and mark the first 10% of each harness as test."""
    by_harness = collections.defaultdict(list)
    for row in rows:
        row["key"] = hashlib.sha1(row["id"].encode()).hexdigest()
        by_harness[row["harness"]].append(row)
    fraction = SAMPLE / len(rows)
    out = []
    for group in by_harness.values():
        group.sort(key=lambda row: row["key"])
        keep = group[: round(len(group) * fraction)]
        num_test = round(len(keep) * 0.1)
        for position, row in enumerate(keep):
            row["split"] = "test" if position < num_test else "train"
        out += keep
    out.sort(key=lambda row: (row["split"], row["key"]))
    return out


def download(rows):
    """Write the shards of one split, skipping the shards already present."""
    compressor = zstandard.ZstdCompressor(level=3)
    tmp = f"{DATA}/tmp_download"
    for number in range(0, len(rows), SHARD_TRACES):
        name = f"{DATA}/shards/{rows[0]['split']}-{number // SHARD_TRACES:04d}"
        if os.path.exists(name + ".jsonl"):
            continue
        batch = rows[number : number + SHARD_TRACES]
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        api.download_bucket_files(
            BUCKET, [(row["path"], f"{tmp}/{n}.json") for n, row in enumerate(batch)]
        )
        lines = []
        with open(name + ".bin", "wb") as shard:
            for n, row in enumerate(batch):
                with open(f"{tmp}/{n}.json", "rb") as handle:
                    raw = handle.read()
                frame = compressor.compress(raw)
                lines.append(
                    {
                        **{
                            k: row[k]
                            for k in ("id", "harness", "model", "task", "bench", "run")
                        },
                        "offset": shard.tell(),
                        "length": len(frame),
                        "raw": len(raw),
                    }
                )
                shard.write(frame)
        with open(name + ".jsonl.tmp", "w") as out:
            out.writelines(json.dumps(line) + "\n" for line in lines)
        os.rename(name + ".jsonl.tmp", name + ".jsonl")


def main():
    os.makedirs(f"{DATA}/shards", exist_ok=True)
    os.makedirs(f"{DATA}/index/finished", exist_ok=True)
    chosen = f"{DATA}/index/sample.json"
    if not os.path.exists(chosen):
        with open(chosen, "w") as out:
            json.dump(sample(sizes(catalogue())), out)
    with open(chosen) as handle:
        rows = json.load(handle)
    for split in ("test", "train"):
        download([row for row in rows if row["split"] == split])


if __name__ == "__main__":
    main()
