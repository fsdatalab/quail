"""Print the result tables as markdown from the files that the benchmarks saved.

    python report.py > tables.md

Every ratio is total raw bytes over total stored bytes of the test split.
Speeds are raw megabytes per second of one thread.
"""

import ast
import collections
import glob
import json
import os

import corpus

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS_FRAME = ["backend", "unbackend", "compress_group", "decompress_group", "groups"]
TABLE = ["_utf8", "_json", "to_rows", "rebuild", "to_table", "write_file", "read_file"]
CODE = {
    "tracecodec": [("tracecodec.py", None)],
    "shred": [("shredcodec.py", None)],
    "tracecodec-corpus": [("tracecodec.py", None), ("bench_corpus.py", CORPUS_FRAME)],
    "shred-corpus": [
        ("shredcodec.py", None),
        ("tracecodec.py", ["_dedupe", "_undedupe", "_varints", "_read_varints"]),
        (
            "bench_corpus.py",
            ["backend", "unbackend", "shred_group", "unshred_group", "groups"],
        ),
    ],
    "frames": [
        (
            "bench_corpus.py",
            ["backend", "unbackend", "plain_group", "unplain_group", "groups"],
        )
    ],
    "parquet": [("bench_tables.py", TABLE), ("shredcodec.py", ["dump", "parse"])],
    "vortex": [("bench_tables.py", TABLE), ("shredcodec.py", ["dump", "parse"])],
    "iceberg": [
        ("bench_tables.py", TABLE + ["iceberg"]),
        ("shredcodec.py", ["dump", "parse"]),
    ],
}
BREAKDOWN = ["zstd-19", "ppmd-raw", "shred-ppmd", "tracecodec-zstd", "tracecodec-ppmd"]


def lines_of_code(name, functions=None):
    """Count the lines of a file, or of some of its functions, that are code.

    Blank lines, comments, and docstrings do not count.
    """
    with open(os.path.join(HERE, name)) as handle:
        source = handle.read()
    tree = ast.parse(source)
    skip, keep = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            if ast.get_docstring(node) is not None:
                skip.update(range(node.body[0].lineno, node.body[0].end_lineno + 1))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and functions and node.name in functions:
            keep.update(range(node.lineno, node.end_lineno + 1))
    return sum(
        1
        for number, line in enumerate(source.split("\n"), 1)
        if line.strip()
        and not line.strip().startswith("#")
        and number not in skip
        and (functions is None or number in keep)
    )


def code_size(method):
    for prefix, files in sorted(CODE.items(), key=lambda item: -len(item[0])):
        if method.startswith(prefix):
            return sum(lines_of_code(name, functions) for name, functions in files)
    return 1


def per_trace():
    """Return {method: (meta, rows)} from the per-trace result files."""
    out = {}
    for path in glob.glob(f"{corpus.RESULTS}/*.jsonl"):
        if os.path.basename(path) in ("corpus.jsonl", "tables.jsonl"):
            continue
        with open(path) as handle:
            meta, *rows = [json.loads(line) for line in handle]
        out[meta["method"]] = meta, rows
    return out


def jsonl(name):
    path = f"{corpus.RESULTS}/{name}"
    if not os.path.exists(path):
        return []
    with open(path) as handle:
        latest = {}
        for line in handle:
            row = json.loads(line)
            latest[row["method"]] = row
    return list(latest.values())


def line(method, mode, raw, packed, asset, compress_seconds, decompress_seconds, exact):
    return (
        f"| {method} | {mode} | {raw / packed:.2f} | {packed:,} | {asset:,} | {raw / 1e6 / compress_seconds:.1f} | "
        f"{raw / 1e6 / decompress_seconds:.1f} | {exact} | {code_size(method)} |"
    )


def main():
    traces = per_trace()
    print(
        "| method | mode | ratio | compressed bytes | asset bytes | compress MB/s | decompress MB/s | byte-exact | LOC |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    table = []
    for method, (meta, rows) in traces.items():
        raw, packed = sum(r["raw"] for r in rows), sum(r["packed"] for r in rows)
        exact = (
            "yes"
            if all(r["exact"] for r in rows)
            else f"{sum(r['exact'] for r in rows)}/{len(rows)}"
        )
        table.append(
            (
                raw / packed,
                line(
                    method,
                    "per-trace",
                    raw,
                    packed,
                    meta["asset_bytes"],
                    sum(r["compress_seconds"] for r in rows),
                    sum(r["decompress_seconds"] for r in rows),
                    exact,
                ),
            )
        )
    assets = (
        traces["tracecodec-ppmd"][0]["asset_bytes"]
        if "tracecodec-ppmd" in traces
        else 0
    )
    for mode, name in (("corpus", "corpus.jsonl"), ("table", "tables.jsonl")):
        for row in jsonl(name):
            exact = (
                "yes"
                if row["exact"] in (True, row["traces"])
                else f"{row['exact']}/{row['traces']}"
            )
            table.append(
                (
                    row["raw"] / row["packed"],
                    line(
                        row["method"],
                        mode,
                        row["raw"],
                        row["packed"],
                        assets if row["method"].endswith("-assets") else 0,
                        row["compress_seconds"],
                        row["decompress_seconds"],
                        exact,
                    ),
                )
            )
    for _, text in sorted(table):
        print(text)

    print("\n| harness | traces | raw MB | " + " | ".join(BREAKDOWN) + " |")
    print("|---|---|---|" + "---|" * len(BREAKDOWN))
    by_harness = collections.defaultdict(
        lambda: collections.defaultdict(lambda: [0, 0, 0])
    )
    for method in BREAKDOWN:
        for r in traces.get(method, ({}, []))[1]:
            cell = by_harness[r["harness"]][method]
            cell[0] += r["raw"]
            cell[1] += r["packed"]
            cell[2] += 1
    for harness, cells in sorted(
        by_harness.items(),
        key=lambda item: -item[1][BREAKDOWN[0]][0] / max(1, item[1][BREAKDOWN[0]][1]),
    ):
        first = cells[BREAKDOWN[0]]
        print(
            f"| {harness} | {first[2]} | {first[0] / 1e6:.0f} | "
            + " | ".join(
                f"{cells[m][0] / cells[m][1]:.2f}" if cells[m][1] else ""
                for m in BREAKDOWN
            )
            + " |"
        )

    for row in jsonl("tables.jsonl"):
        print(
            f"\n{row['method']}: data files {row['data_bytes']:,} bytes, metadata {row['metadata_bytes']:,} bytes"
        )

    for row in jsonl("tables.jsonl"):
        if not row["method"].startswith("iceberg"):
            continue
        total, num_rows = sum(row["columns"].values()), row["rows"]
        print(f"\nIceberg data files: {num_rows:,} rows")
        print("\n| column | compressed bytes | share | bits per row |")
        print("|---|---|---|---|")
        for column, size in sorted(row["columns"].items(), key=lambda item: -item[1]):
            print(
                f"| {column} | {size:,} | {size / total:.2%} | {size * 8 / num_rows:.1f} |"
            )

    path = f"{corpus.RESULTS}/fields.json"
    if os.path.exists(path):
        with open(path) as handle:
            fields = json.load(handle)["fields"]
        raw, packed = sum(f["raw"] for f in fields), sum(f["packed"] for f in fields)
        print(
            "\n| field | share of raw bytes | unmatched after line dedupe | share of compressed bytes |"
        )
        print("|---|---|---|---|")
        for f in fields[:12]:
            print(
                f"| {f['field']} | {f['raw'] / raw:.1%} | {f['unmatched'] / f['raw']:.1%} | {f['packed'] / packed:.1%} |"
            )

    path = f"{corpus.RESULTS}/history.json"
    if os.path.exists(path):
        with open(path) as handle:
            h = json.load(handle)
        print(
            f"\nhistory: {h['traces']} traces ({h['skipped']} skipped), ATIF {h['atif']:,} bytes, "
            f"per-call spans {h['spans']:,} bytes, expansion {h['spans'] / h['atif']:.1f}x"
        )
        print(
            "\n| method on per-call spans | compressed bytes | ratio | compress MB/s |"
        )
        print("|---|---|---|---|")
        for name, seconds in h["seconds"].items():
            size = h["spans " + name]
            print(
                f"| {name} | {size:,} | {h['spans'] / size:.0f} | {h['spans'] / 1e6 / seconds:.0f} |"
            )
        for name in ("atif zstd-19-long", "atif tracecodec-ppmd"):
            print(
                f"| {name} (history removed first) | {h[name]:,} | {h['spans'] / h[name]:.0f} | |"
            )


if __name__ == "__main__":
    main()
