"""Compress the whole test split as one artifact and append one result row.

    python bench_corpus.py <method>

Methods:
    concat-zstd-3, concat-zstd-19-long, concat-xz-9e
        one stream over the traces in sample order (SHA-1 of the trace ID).
    sorted-zstd-19-long
        one stream over the traces sorted by benchmark, task, harness, and ID.
    tracecodec-corpus
        one tracecodec frame per task: line dedupe across the traces of the
        task, then PPMd. Reading one trace decodes the frame of its task.
    tracecodec-corpus-assets
        the same frames, deduped against the train line assets too.

Each run is single-thread, writes the artifact to disk, decodes it, and
compares the SHA-256 of the decoded traces with the input.
"""

import hashlib
import json
import lzma
import os
import sys
import time
from itertools import groupby

import corpus
import pyppmd
import tracecodec
import zstandard

LONG = zstandard.ZstdCompressionParameters.from_level(
    19, window_log=27, enable_ldm=True
)
GROUP_PPMD = {**tracecodec.PPMD, "mem_size": 1 << 30}


def stream(rows, path, compressor, opener):
    """Compress the traces as one stream; return (raw bytes, digest, compress seconds, decompress seconds)."""
    digest, raw_bytes, seconds = hashlib.sha256(), 0, 0.0
    with open(path, "wb") as out:
        for _, raw in corpus.read(rows):
            digest.update(raw)
            raw_bytes += len(raw)
            start = time.perf_counter()
            out.write(compressor.compress(raw))
            seconds += time.perf_counter() - start
        start = time.perf_counter()
        out.write(compressor.flush())
        seconds += time.perf_counter() - start
    check, decompress_seconds = hashlib.sha256(), 0.0
    with opener(path) as reader:
        while True:
            start = time.perf_counter()
            chunk = reader.read(1 << 24)
            decompress_seconds += time.perf_counter() - start
            if not chunk:
                break
            check.update(chunk)
    return (
        raw_bytes,
        digest.hexdigest() == check.hexdigest(),
        seconds,
        decompress_seconds,
    )


def zstd_opener(path):
    return zstandard.ZstdDecompressor(max_window_size=1 << 27).stream_reader(
        open(path, "rb"), closefd=True
    )


def compress_group(raws, assets):
    """Compress the traces of one task as one frame."""
    escaped = all(b"\\n\n" not in raw for raw in raws)
    per_trace = [tracecodec._split(raw, escaped) for raw in raws]
    lines = [line for trace_lines in per_trace for line in trace_lines]
    number = tracecodec._route(lines) if assets else 0
    ops, literals = tracecodec._dedupe(lines, *tracecodec._cluster(number))
    counts = [len(trace_lines) for trace_lines in per_trace]
    head = tracecodec._varints(
        [int(escaped), number, len(per_trace)] + counts + [len(ops)] + ops
    )
    return pyppmd.compress(head + b"\n".join(literals), **GROUP_PPMD)


def decompress_group(blob):
    """Return the traces of one frame."""
    body = pyppmd.decompress(blob, **GROUP_PPMD)
    (escaped, number, num_traces), position = tracecodec._read_varints(body, 0, 3)
    counts, position = tracecodec._read_varints(body, position, num_traces)
    (num_ops,), position = tracecodec._read_varints(body, position, 1)
    ops, position = tracecodec._read_varints(body, position, num_ops)
    lines = tracecodec._undedupe(
        ops, body[position:].split(b"\n"), tracecodec._cluster(number)[0]
    )
    raws, start = [], 0
    for count in counts:
        raws.append(tracecodec._join(lines[start : start + count], escaped))
        start += count
    return raws


def groups(rows, path, assets):
    """Write one frame per task; return the same tuple as stream()."""
    raw_bytes, compress_seconds, decompress_seconds, exact = 0, 0.0, 0.0, True
    with open(path, "wb") as out:
        for _, group in groupby(rows, key=lambda row: (row["bench"], row["task"])):
            raws = [raw for _, raw in corpus.read(list(group))]
            raw_bytes += sum(map(len, raws))
            start = time.perf_counter()
            blob = compress_group(raws, assets)
            middle = time.perf_counter()
            exact &= decompress_group(blob) == raws
            decompress_seconds += time.perf_counter() - middle
            compress_seconds += middle - start
            out.write(len(blob).to_bytes(8, "little") + blob)
    return raw_bytes, exact, compress_seconds, decompress_seconds


def measure(method, limit=None):
    """Run one corpus method and return its result row."""
    rows = corpus.index(corpus.SPLIT)[:limit]
    by_task = sorted(
        rows, key=lambda row: (row["bench"], row["task"], row["harness"], row["id"])
    )
    os.makedirs(f"{corpus.RESULTS}/corpus", exist_ok=True)
    path = f"{corpus.RESULTS}/corpus/{method}.bin"
    if method == "concat-zstd-3":
        result = stream(
            rows, path, zstandard.ZstdCompressor(level=3).compressobj(), zstd_opener
        )
    elif method == "concat-zstd-19-long":
        result = stream(
            rows,
            path,
            zstandard.ZstdCompressor(compression_params=LONG).compressobj(),
            zstd_opener,
        )
    elif method == "sorted-zstd-19-long":
        result = stream(
            by_task,
            path,
            zstandard.ZstdCompressor(compression_params=LONG).compressobj(),
            zstd_opener,
        )
    elif method == "concat-xz-9e":
        result = stream(
            rows, path, lzma.LZMACompressor(preset=9 | lzma.PRESET_EXTREME), lzma.open
        )
    elif method == "tracecodec-corpus":
        result = groups(by_task, path, assets=False)
    else:
        tracecodec.load_assets(f"{corpus.DATA}/assets/lines")
        result = groups(by_task, path, assets=True)
    raw_bytes, exact, compress_seconds, decompress_seconds = result
    row = {
        "method": method,
        "traces": len(rows),
        "raw": raw_bytes,
        "packed": os.path.getsize(path),
        "exact": exact,
        "compress_seconds": compress_seconds,
        "decompress_seconds": decompress_seconds,
    }
    os.remove(path)
    return row


def main():
    row = measure(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
    with open(f"{corpus.RESULTS}/corpus.jsonl", "a") as out:
        out.write(json.dumps(row) + "\n")
    print(row, "ratio", round(row["raw"] / row["packed"], 2))


if __name__ == "__main__":
    main()
