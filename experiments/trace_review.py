"""Blind trace extraction answers and score reviewer decisions.

    uv run --no-sync python -m experiments.trace_review RUN_ID review
    uv run --no-sync python -m experiments.trace_review RUN_ID review \
        --labels decisions.txt

Run with a volume run id and an output directory. Review each Parquet
row against its document and question. A null candidate means no evidence.
Accept only verbatim evidence answering the question, allowing harmless
boundary differences. Mark every correct candidate, or "-" for none.

Pass --labels with one line per row, e.g. "approval 0 AC" for candidates A
and C at index 0. The score counts each method once per document and field.
An invalid or incomplete response always fails, even for a correct null.
Use a separate output directory for each run.
"""

import argparse
import io
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from string import ascii_uppercase

import modal
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.cells.trace_extract import NATIVE


def blind(inputs, outputs, methods):
    """Shuffle unique candidate texts per question, retaining the method key."""
    for name, data in inputs.items():
        for field, question in data["questions"].items():
            for index, (row_id, text) in enumerate(data["documents"].items()):
                answers = {m: outputs[name, m]["answers"][row_id][field]
                           for m in methods}
                choices = list(dict.fromkeys(answers.values()))
                random.Random(f"377/{field}/{row_id}").shuffle(choices)
                key = {}
                for method, value in answers.items():
                    invalid = outputs[name, method].get("invalid", {})
                    valid = field not in invalid.get(row_id, {})
                    key[method] = ascii_uppercase[choices.index(value)], valid
                yield ({"query": name, "field": field, "index": index,
                        "id": row_id, "question": question, "document": text,
                        "choices": choices}, key)


def judgments(cases, labels):
    """Reject duplicate, missing, unknown or ambiguous judgments."""
    decisions = {}
    for line in labels.splitlines():
        field, index, correct = line.split()
        row = field, int(index)
        if row in decisions:
            raise ValueError(f"Duplicate judgment for {row}")
        decisions[row] = correct
    for case, key in cases:
        row = case["field"], case["index"]
        if row not in decisions:
            raise ValueError(f"Missing judgment for {row}")
        correct = decisions.pop(row)
        letters = ascii_uppercase[:len(case["choices"])]
        if correct != "-" and not set(correct) <= set(letters):
            raise ValueError(f"Unknown candidate for {row}")
        accepted = [case["choices"][i] for i, letter in enumerate(letters)
                    if letter in correct]
        if None in accepted and len(accepted) > 1:
            raise ValueError(f"Both null and an answer accepted for {row}")
        for method, (letter, valid) in key.items():
            answer = case["choices"][ascii_uppercase.index(letter)]
            yield {"query": case["query"], "field": case["field"], "id": case["id"],
                   "method": method, "answer": answer, "valid": valid,
                   "correct": valid and letter in correct}
    if decisions:
        raise ValueError(f"Unexpected judgments: {list(decisions)}")


def score(rows):
    """Count correct evidence separately from correct abstentions."""
    counts = defaultdict(dict)
    for row in rows:
        result = counts[row["field"]].setdefault(row["method"], {
            "total": 0, "correct": 0, "quotes": 0, "correct_quotes": 0})
        result["total"] += 1
        result["correct"] += int(row["correct"])
        if row["answer"] is not None:
            result["quotes"] += 1
            result["correct_quotes"] += int(row["correct"])
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    volume = modal.Volume.from_name("quail-results")
    root = f"trace_extract/{args.run_id}"

    def read(name):
        return json.loads(b"".join(volume.read_file(f"{root}/{name}.json")))

    inputs = read("inputs")
    root += "/native"
    available = {Path(entry.path).name for entry in volume.listdir(root)}
    methods = tuple(model for model in NATIVE.values() if model in available)
    if not methods:
        raise ValueError(f"No Quail model results in {root}")
    with ThreadPoolExecutor(4) as pool:
        jobs = {(name, m): pool.submit(read, f"{m}/{name}")
                for name in inputs for m in methods}
        outputs = {key: job.result() for key, job in jobs.items()}
    cases = list(blind(inputs, outputs, methods))
    if args.labels:
        for field in {c["field"] for c, _ in cases}:
            saved = pq.read_table(args.directory / f"{field}.parquet")
            if saved.to_pylist() != [c for c, _ in cases if c["field"] == field]:
                raise ValueError(f"{field} changed since the review")
        labels = args.labels.read_text()
        rows = list(judgments(cases, labels))
        summary = score(rows)
        reviewed = io.BytesIO()
        pq.write_table(pa.Table.from_pylist(rows), reviewed)
        reviewed.seek(0)
        print(json.dumps(summary, indent=2))
        with volume.batch_upload() as upload:
            upload.put_file(reviewed, f"{root}/reviewed.parquet")
            upload.put_file(io.BytesIO(labels.encode()), f"{root}/labels.txt")
            upload.put_file(io.BytesIO(json.dumps(summary).encode()),
                            f"{root}/scores.json")
    else:
        args.directory.mkdir(parents=True, exist_ok=True)
        for field in sorted({c["field"] for c, _ in cases}):
            table = pa.Table.from_pylist([c for c, _ in cases if c["field"] == field])
            pq.write_table(table, args.directory / f"{field}.parquet")


if __name__ == "__main__":
    main()
