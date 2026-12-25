"""Audit the document and question groups Quail packed for a mixed SQL query."""

import os
from collections import Counter
from pathlib import Path


def install():
    """Collect counts only during the untimed verification query."""
    from quail.backends.quail.executor import chunk, locate

    original = chunk.pack_chunk
    trace = Path(os.environ["QUAIL_DECIDER_BATCHES"])

    def pack(torch, arena, groups, *args, **kwargs):
        result = original(torch, arena, groups, *args, **kwargs)
        if trace.exists():
            with trace.open("a") as out:
                for group in groups:
                    prefix = "fresh" if group["prefix"] is not None else "cached"
                    print(prefix, len(group["suffixes"]), file=out)
        return result

    chunk.pack_chunk = locate.pack_chunk = pack


def verify(session, sql, mode, docs):
    """Check a replay against distinct input and surviving documents."""
    trace = Path(os.environ["QUAIL_DECIDER_BATCHES"])
    trace.touch()
    rows = session.sql(sql).collect()
    documents = len(set(docs.values()))
    survivors = len({docs[key] for key in rows.column(0).to_pylist()})
    counts = Counter(trace.read_text().splitlines())
    trace.unlink()
    if mode == "native":
        expected = Counter({"fresh 1": documents, "fresh 2": survivors})
    else:
        expected = Counter({"fresh 0": documents, "cached 1": documents,
                            "cached 2": survivors})
    if counts != expected:
        raise AssertionError(f"Expected {expected}, packed {counts}")
    print("Verified batches", counts, flush=True)
    return dict(counts)
