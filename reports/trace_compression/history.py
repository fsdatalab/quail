"""Measure what per-call message history adds to a trace and how well it compresses.

    python history.py [every]

An ATIF trace stores each step once. A production tracer stores one span per
model call, and each span repeats the whole conversation so far. The script
rebuilds that form from every `every`-th trace of the split (default 50): one
JSON line per agent step, with `input` holding the chat messages of all
earlier steps and `output` the new assistant message. The system prompt and
the tool schemas are not in ATIF, so real spans repeat more than the rebuilt
spans do.

Each rebuilt trace is one blob, compressed independently by every method. A
trace whose rebuilt form exceeds 512 MB is skipped and counted.
"""

import json
import os
import sys
import time

import corpus
import shredcodec
import tracecodec
import zstandard

LIMIT = 512 << 20
LONG = zstandard.ZstdCompressionParameters.from_level(
    19, window_log=27, enable_ldm=True
)


def messages(step, dumps):
    """Return the serialized chat messages that one ATIF step adds to the conversation."""
    if step.get("source") != "agent":
        return [dumps({"role": step.get("source"), "content": step.get("message")})]
    assistant = {"role": "assistant", "content": step.get("message")}
    if step.get("reasoning_content") is not None:
        assistant["reasoning_content"] = step["reasoning_content"]
    calls = step.get("tool_calls") or []
    if calls:
        assistant["tool_calls"] = [
            {
                "id": call.get("tool_call_id"),
                "type": "function",
                "function": {
                    "name": call.get("function_name"),
                    "arguments": dumps(call.get("arguments")),
                },
            }
            for call in calls
        ]
    out = [dumps(assistant)]
    for result in (step.get("observation") or {}).get("results") or []:
        out.append(
            dumps(
                {
                    "role": "tool",
                    "tool_call_id": result.get("source_call_id"),
                    "content": result.get("content"),
                }
            )
        )
    return out


def spans(raw):
    """Return the per-call form of a trace as bytes, or None when it is too large or not canonical ATIF."""
    obj, style = shredcodec.parse(raw)
    if style == shredcodec.RAW or not isinstance(obj.get("steps"), list):
        return None

    def dumps(value):
        return json.dumps(value, ensure_ascii=not style & 1)

    history, lines, size = [], [], 0
    for index, step in enumerate(obj["steps"]):
        new = messages(step, dumps)
        if step.get("source") == "agent":
            head = dumps(
                {
                    "trace_id": obj.get("session_id"),
                    "span_id": index,
                    "model": step.get("model_name"),
                    "start_time": step.get("timestamp"),
                    "metrics": step.get("metrics"),
                }
            )
            line = (
                f'{head[:-1]}, "input": [{", ".join(history)}], "output": {new[0]}}}\n'
            )
            lines.append(line)
            size += len(line)
            if size > LIMIT:
                return None
        history += new
    return "".join(lines).encode("utf-8", "surrogatepass")


def main():
    every = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    rows = sorted(
        corpus.index(corpus.SPLIT), key=lambda row: (row["harness"], row["id"])
    )[::every]
    tracecodec.load_assets(f"{corpus.DATA}/assets/lines")
    methods = {
        "zstd-3": zstandard.ZstdCompressor(level=3).compress,
        "zstd-19-long": zstandard.ZstdCompressor(compression_params=LONG).compress,
        "tracecodec-zstd": lambda blob: tracecodec.compress(blob, backend="zstd"),
        "tracecodec-ppmd": tracecodec.compress,
    }
    total = {
        "traces": 0,
        "skipped": 0,
        "atif": 0,
        "spans": 0,
        "atif tracecodec-ppmd": 0,
        "atif zstd-19-long": 0,
    }
    seconds = dict.fromkeys(methods, 0.0)
    for _, raw in corpus.read(rows):
        blob = spans(raw)
        if blob is None:
            total["skipped"] += 1
            continue
        total["traces"] += 1
        total["atif"] += len(raw)
        total["spans"] += len(blob)
        total["atif tracecodec-ppmd"] += len(tracecodec.compress(raw))
        total["atif zstd-19-long"] += len(methods["zstd-19-long"](raw))
        for name, compress in methods.items():
            start = time.perf_counter()
            packed = compress(blob)
            seconds[name] += time.perf_counter() - start
            total["spans " + name] = total.get("spans " + name, 0) + len(packed)
            if name == "tracecodec-ppmd" and tracecodec.decompress(packed) != blob:
                raise ValueError("round trip failed")
    total["seconds"] = seconds
    os.makedirs(corpus.RESULTS, exist_ok=True)
    with open(f"{corpus.RESULTS}/history.json", "w") as out:
        json.dump(total, out, indent=1)
    print(json.dumps(total, indent=1))
    print("expansion", round(total["spans"] / total["atif"], 1))
    for name in methods:
        print(f"{name:18} on spans: x{total['spans'] / total['spans ' + name]:8.1f}")


if __name__ == "__main__":
    main()
