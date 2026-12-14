"""Lossless codec for JSON agent traces: line dedupe against shared lines, then PPMd.

    build_assets(train_traces, directory)   optional, once, from training traces
    load_assets(directory)                  optional, before compress or decompress
    blob = compress(raw)
    raw = decompress(blob)

compress() never parses the JSON. It splits the bytes into lines at real
newlines and at escaped newlines (the two bytes backslash, n) inside strings.
A run of lines that already occurred, earlier in the trace or in the shared
lines of the trace's cluster, becomes a reference. PPMd (order 16) or zstd
compresses the references and the remaining lines.

A cluster is a group of training traces that share text, such as the traces of
one task or one repository. build_assets() keeps the lines that occur in two
or more traces of a cluster (raise MIN_SHARE for smaller assets). compress()
picks the cluster by matching lines, so a trace needs no label. Without assets
the codec is PPMd over the split lines.

PPMd decodes at a few MB/s, about 100 times slower than zstd. Pass
backend="zstd" for fast decoding at a lower ratio.
"""

import collections
import os
import zlib
from itertools import islice

import pyppmd
import zstandard

MIN_LINE = 16
PPMD = {"max_order": 16, "mem_size": 128 << 20, "variant": "I"}
ZSTD = zstandard.ZstdCompressionParameters.from_level(
    19, window_log=27, enable_ldm=True
)
SIGNATURE_LINES = 1000
MIN_VOTES = 3
CLUSTER_BYTES = 64 << 20
MIN_SHARE = 0.0
ESCAPED, ZSTD_BACKEND = 1, 2

_directory = None
_router = {}
_clusters = collections.OrderedDict()


def _split(raw, escaped):
    return (raw.replace(b"\\n", b"\\n\n") if escaped else raw).split(b"\n")


def _join(lines, escaped):
    raw = b"\n".join(lines)
    return raw.replace(b"\\n\n", b"\\n") if escaped else raw


def _varints(values):
    out = bytearray()
    for value in values:
        while value > 127:
            out.append((value & 127) | 128)
            value >>= 7
        out.append(value)
    return bytes(out)


def _read_varints(data, position, count):
    values = []
    while len(values) < count:
        value = shift = 0
        while True:
            byte = data[position]
            position += 1
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                break
        values.append(value)
    return values, position


def _dedupe(lines, base, table):
    """Return (ops, literals).

    ops repeats three numbers: literal count, zigzag start delta, run length.
    """
    num_base = len(base)
    local = {}
    ops, literals = [], []
    start = run = pending = previous_end = 0
    for position, line in enumerate(lines):
        expected = start + run
        if (
            run
            and expected < num_base + position
            and (base[expected] if expected < num_base else lines[expected - num_base])
            == line
        ):
            run += 1
        else:
            if run:
                delta = start - previous_end
                ops += [pending, (delta << 1) ^ (delta >> 63), run]
                previous_end, pending, run = start + run, 0, 0
            hit = None
            if len(line) >= MIN_LINE:
                hit = local.get(line)
                if hit is None:
                    hit = table.get(line)
            if hit is None:
                literals.append(line)
                pending += 1
            else:
                start, run = hit, 1
        if len(line) >= MIN_LINE:
            local[line] = num_base + position
    if run:
        delta = start - previous_end
        ops += [pending, (delta << 1) ^ (delta >> 63), run]
        pending = 0
    ops.append(pending)
    return ops, literals


def _undedupe(ops, literals, base):
    num_base = len(base)
    literals = iter(literals)
    lines = []
    previous_end = 0
    for index in range(0, len(ops) - 1, 3):
        lines.extend(islice(literals, ops[index]))
        zigzag = ops[index + 1]
        start = previous_end + ((zigzag >> 1) ^ -(zigzag & 1))
        previous_end = start + ops[index + 2]
        for position in range(start, previous_end):
            lines.append(
                base[position] if position < num_base else lines[position - num_base]
            )
    lines.extend(islice(literals, ops[-1]))
    return lines


def load_assets(directory):
    """Use the shared lines that build_assets() wrote to directory."""
    global _directory
    _directory = directory
    _clusters.clear()
    _router.clear()
    with open(os.path.join(directory, "router.bin"), "rb") as handle:
        data = handle.read()
    for offset in range(0, len(data), 6):
        _router[int.from_bytes(data[offset : offset + 4], "little")] = int.from_bytes(
            data[offset + 4 : offset + 6], "little"
        )


def _cluster(number):
    """Return (lines, line -> index) of a cluster; cluster 0 is empty."""
    if number == 0:
        return [], {}
    if number not in _clusters:
        with open(os.path.join(_directory, f"{number}.lines.zst"), "rb") as handle:
            lines = (
                zstandard.ZstdDecompressor()
                .decompress(handle.read(), max_output_size=1 << 31)
                .split(b"\n")
            )
        _clusters[number] = (
            lines,
            {line: index for index, line in enumerate(lines) if len(line) >= MIN_LINE},
        )
        if len(_clusters) > 4:
            _clusters.popitem(last=False)
    _clusters.move_to_end(number)
    return _clusters[number]


def _route(lines):
    votes = collections.Counter(
        _router.get(zlib.crc32(line)) for line in lines if len(line) >= MIN_LINE
    )
    del votes[None]
    best = votes.most_common(1)
    return best[0][0] if best and best[0][1] >= MIN_VOTES else 0


def compress(raw, backend="ppmd"):
    """Compress one trace. The result decodes without any other trace."""
    escaped = b"\\n\n" not in raw
    lines = _split(raw, escaped)
    number = _route(lines) if _router else 0
    ops, literals = _dedupe(lines, *_cluster(number))
    body = _varints([len(ops)] + ops) + b"\n".join(literals)
    if backend == "zstd":
        packed = zstandard.ZstdCompressor(compression_params=ZSTD).compress(body)
    else:
        packed = pyppmd.compress(body, **PPMD)
    flags = (ESCAPED if escaped else 0) | (ZSTD_BACKEND if backend == "zstd" else 0)
    return _varints([flags, number, len(body)]) + packed


def decompress(blob):
    """Return the exact bytes that compress() received."""
    (flags, number, size), position = _read_varints(blob, 0, 3)
    if flags & ZSTD_BACKEND:
        body = zstandard.ZstdDecompressor().decompress(
            blob[position:], max_output_size=max(size, 1)
        )
    else:
        body = pyppmd.decompress(blob[position:], **PPMD)
    (num_ops,), position = _read_varints(body, 0, 1)
    ops, position = _read_varints(body, position, num_ops)
    lines = _undedupe(ops, body[position:].split(b"\n"), _cluster(number)[0])
    return _join(lines, flags & ESCAPED)


def build_cluster(traces):
    """Return (zstd-compressed shared lines, signature lines) of one cluster.

    Args:
        traces: a function that returns an iterator over the raw traces; it runs twice.
    """
    count = collections.Counter()
    num_traces = 0
    for raw in traces():
        count.update(set(_split(raw, True)))
        num_traces += 1
    floor = max(2, int(MIN_SHARE * num_traces))
    common = {
        line for line, traces_with_line in count.items() if traces_with_line >= floor
    }
    long_lines = collections.Counter(
        {line: n for line, n in count.items() if len(line) >= MIN_LINE}
    )
    signature = [line for line, _ in long_lines.most_common(SIGNATURE_LINES)]
    del count, long_lines
    lines, done, size, after_new = [], set(), 0, False
    for raw in traces():
        for line in _split(raw, True):
            after_new = line in common and (
                line not in done if len(line) >= MIN_LINE else after_new
            )
            if after_new:
                done.add(line)
                lines.append(line)
                size += len(line) + 1
        if size > CLUSTER_BYTES:
            break
    packed = zstandard.ZstdCompressor(compression_params=ZSTD).compress(
        b"\n".join(lines)
    )
    return packed, signature


def save_assets(directory, clusters):
    """Write cluster files and the router from a list of build_cluster() results."""
    os.makedirs(directory, exist_ok=True)
    owners = collections.Counter(
        line for _, signature in clusters for line in set(signature)
    )
    router = bytearray()
    for number, (packed, signature) in enumerate(clusters, start=1):
        with open(os.path.join(directory, f"{number}.lines.zst"), "wb") as out:
            out.write(packed)
        for line in signature:
            if owners[line] == 1:
                router += zlib.crc32(line).to_bytes(4, "little") + number.to_bytes(
                    2, "little"
                )
    with open(os.path.join(directory, "router.bin"), "wb") as out:
        out.write(router)


def build_assets(train_traces, directory):
    """Build the shared lines from {cluster name: list of raw training traces}."""
    save_assets(
        directory,
        [
            build_cluster(lambda group=group: iter(group))
            for group in train_traces.values()
        ],
    )
