"""Attribute raw and compressed bytes to JSON fields on every tenth trace of the split.

    python fields.py

A pretty-printed ATIF trace puts one string value on each physical line, so the
key that opens a physical line names the field of every byte on it. For each
field the script reports its share of raw bytes, the share of its bytes that
tracecodec leaves unmatched (not in the task assets and not earlier in the
trace), and the PPMd size of the unmatched lines of the field compressed
separately. Separate compression is an attribution, not the codec's output:
the codec compresses all fields in one stream.
"""

import collections
import json
import re

import corpus
import pyppmd
import tracecodec

KEY = re.compile(rb'^\s*"([^"]+)": "')


def main():
    tracecodec.load_assets(f"{corpus.DATA}/assets/lines")
    rows = sorted(
        corpus.index(corpus.SPLIT), key=lambda row: (row["bench"], row["task"])
    )[::10]
    raw_bytes, unmatched_bytes, unmatched = (
        collections.Counter(),
        collections.Counter(),
        collections.defaultdict(list),
    )
    for _, raw in corpus.read(rows):
        _, table = tracecodec._cluster(tracecodec._route(tracecodec._split(raw, True)))
        seen = set()
        for physical in raw.split(b"\n"):
            match = KEY.match(physical)
            key = match.group(1).decode() if match else "(structure, numbers, booleans)"
            for line in physical.replace(b"\\n", b"\\n\n").split(b"\n"):
                raw_bytes[key] += len(line) + 1
                if len(line) < tracecodec.MIN_LINE or (
                    line not in seen and line not in table
                ):
                    unmatched_bytes[key] += len(line) + 1
                    unmatched[key].append(line)
                seen.add(line)
    packed = {
        key: len(pyppmd.compress(b"\n".join(lines), **tracecodec.PPMD))
        for key, lines in unmatched.items()
    }
    result = {
        "traces": len(rows),
        "fields": [
            {
                "field": key,
                "raw": raw_bytes[key],
                "unmatched": unmatched_bytes[key],
                "packed": size,
            }
            for key, size in sorted(packed.items(), key=lambda item: -item[1])
        ],
    }
    with open(f"{corpus.RESULTS}/fields.json", "w") as out:
        json.dump(result, out, indent=1)
    total_raw, total_packed = sum(raw_bytes.values()), sum(packed.values())
    for field in result["fields"][:15]:
        print(
            f"{field['field']:32} raw {field['raw'] / total_raw:6.1%} unmatched {field['unmatched'] / field['raw']:6.1%} "
            f"output {field['packed'] / total_packed:6.1%}"
        )


if __name__ == "__main__":
    main()
