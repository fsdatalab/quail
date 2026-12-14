"""Compress the whole test split as one artifact and append one result row.

    python bench_corpus.py <method>

Methods:
    concat-zstd-3, concat-zstd-19-long, concat-xz-9e
        one stream over the traces in sample order (SHA-1 of the trace ID).
    sorted-zstd-19-long
        one stream over the traces sorted by benchmark, task, harness, and ID.
    sorted-zstd-3-long, sorted-zstd-19-w31
        the sorted stream at level 3 with the long window, and at level 19
        with a 2 GB window.
    frames-zstd-19-long
        one zstd 19 (long window) frame per task, with no line dedupe.
    tracecodec-corpus
        one tracecodec frame per task: line dedupe across the traces of the
        task, then PPMd. Reading one trace decodes the frame of its task.
    tracecodec-corpus-assets
        the same frames, deduped against the train line assets too.
    tracecodec-corpus-zstd
        the tracecodec-corpus frames with zstd 19 (long window) in place of PPMd.
    shred-corpus-zstd
        typed columns per trace (shredcodec), line dedupe of the string values
        across the traces of the task, then zstd 19 (long window).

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
import shredcodec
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
    return zstandard.ZstdDecompressor(max_window_size=1 << 31).stream_reader(
        open(path, "rb"), closefd=True
    )


def backend(body, zstd):
    if zstd:
        return zstandard.ZstdCompressor(compression_params=LONG).compress(body)
    return pyppmd.compress(body, **GROUP_PPMD)


def unbackend(blob, zstd):
    if zstd:
        return zstandard.ZstdDecompressor(max_window_size=1 << 27).decompress(blob)
    return pyppmd.decompress(blob, **GROUP_PPMD)


def shred_group(raws):
    """Compress the traces of one task as typed columns plus deduped string lines."""
    sides, counts, lines = [], [], []
    for raw in raws:
        obj, style = shredcodec.parse(raw)
        if style == shredcodec.RAW:
            side, text = [], raw
        else:
            side, strings = shredcodec._shred(obj)
            text = b"\n".join(strings)
        trace_lines = text.split(b"\n")
        lines += trace_lines
        counts += [style, len(trace_lines)] + [len(part) for part in side]
        sides += side
    ops, literals = tracecodec._dedupe(lines, [], {})
    head = tracecodec._varints([len(raws)] + counts + [len(ops)] + ops)
    return backend(head + b"".join(sides) + b"\n".join(literals), True)


def unshred_group(blob):
    """Return the traces of one shred_group() frame."""
    body = unbackend(blob, True)
    (num_traces,), position = tracecodec._read_varints(body, 0, 1)
    traces = []
    for _ in range(num_traces):
        (style, num_lines), position = tracecodec._read_varints(body, position, 2)
        sizes = []
        if style != shredcodec.RAW:
            sizes, position = tracecodec._read_varints(body, position, 4)
        traces.append((style, num_lines, sizes))
    (num_ops,), position = tracecodec._read_varints(body, position, 1)
    ops, position = tracecodec._read_varints(body, position, num_ops)
    sides = []
    for _, _, sizes in traces:
        side = []
        for size in sizes:
            side.append(body[position : position + size])
            position += size
        sides.append(side)
    lines = tracecodec._undedupe(ops, body[position:].split(b"\n"), [])
    raws, start = [], 0
    for (style, num_lines, _), side in zip(traces, sides):
        text = b"\n".join(lines[start : start + num_lines])
        start += num_lines
        if style == shredcodec.RAW:
            raws.append(text)
        else:
            obj = shredcodec._unshred(shredcodec._pack(side, text), gap=1)
            raws.append(shredcodec.dump(obj, style))
    return raws


def compress_group(raws, assets, zstd=False):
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
    return backend(head + b"\n".join(literals), zstd)


def decompress_group(blob, zstd=False):
    """Return the traces of one frame."""
    body = unbackend(blob, zstd)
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


def plain_group(raws):
    """Compress the traces of one task as one zstd frame."""
    return backend(
        tracecodec._varints([len(raws)] + list(map(len, raws))) + b"".join(raws), True
    )


def unplain_group(blob):
    """Return the traces of one plain_group() frame."""
    body = unbackend(blob, True)
    (num_traces,), position = tracecodec._read_varints(body, 0, 1)
    sizes, position = tracecodec._read_varints(body, position, num_traces)
    raws = []
    for size in sizes:
        raws.append(body[position : position + size])
        position += size
    return raws


def groups(rows, path, assets, zstd=False, shred=False, plain=False):
    """Write one frame per task; return the same tuple as stream()."""
    raw_bytes, compress_seconds, decompress_seconds, exact = 0, 0.0, 0.0, True
    with open(path, "wb") as out:
        for _, group in groupby(rows, key=lambda row: (row["bench"], row["task"])):
            raws = [raw for _, raw in corpus.read(list(group))]
            raw_bytes += sum(map(len, raws))
            start = time.perf_counter()
            if plain:
                blob = plain_group(raws)
            elif shred:
                blob = shred_group(raws)
            else:
                blob = compress_group(raws, assets, zstd)
            middle = time.perf_counter()
            if plain:
                back = unplain_group(blob)
            elif shred:
                back = unshred_group(blob)
            else:
                back = decompress_group(blob, zstd)
            exact &= back == raws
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
    elif method in ("sorted-zstd-3-long", "sorted-zstd-19-w31"):
        level, window = (3, 27) if method.endswith("3-long") else (19, 31)
        params = zstandard.ZstdCompressionParameters.from_level(
            level, window_log=window, enable_ldm=True
        )
        compressor = zstandard.ZstdCompressor(compression_params=params)
        result = stream(by_task, path, compressor.compressobj(), zstd_opener)
    elif method == "frames-zstd-19-long":
        result = groups(by_task, path, assets=False, plain=True)
    elif method == "tracecodec-corpus":
        result = groups(by_task, path, assets=False)
    elif method == "tracecodec-corpus-zstd":
        result = groups(by_task, path, assets=False, zstd=True)
    elif method == "shred-corpus-zstd":
        result = groups(by_task, path, assets=False, shred=True)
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
