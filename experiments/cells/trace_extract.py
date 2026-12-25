"""Compare extraction on public agent traces without reference answers.

    uv run --no-sync modal run --detach -m experiments.cells.trace_extract
    uv run --no-sync modal run --detach -m experiments.cells.trace_extract \
        --run-id RUN_ID --repeat

Use --methods quail-decider,quail-decider-27b,quail-decider-fp8 to select
checkpoints. The repeat uses a fresh session and rotates the query order.

Each model reads the same sample. Only the extraction questions of
WRENCH-6/7/8 run, without the verifier filters or their reference labels.
The support questions read four turns, ending at an action or a reply.
Review the answers with experiments.trace_review. Each model gets one
H100. Quail runs one SQL query per sample. Wall time includes planning and
collection and excludes model loading and warmup.
"""

import io
import json
import random
import re
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import modal

QUAIL = "qwen3-4b-fp8"
NATIVE = {"quail-clairic": "clairic-27b-bf16",
          "quail-decider": "pplx-decider-flash-v1.3-bf16",
          "quail-decider-27b": "pplx-decider-v1.3-bf16",
          "quail-decider-fp8": "pplx-decider-v1.3-fp8",
          "quail-qwen": QUAIL}
APPROVAL = (
    "Which user message explicitly approves the action in the final tool "
    "call, after the most recent tool result? Quote the entire user message.")
RECOVERY = (
    "Which sentence in the final assistant reply acknowledges or explains "
    "the immediately preceding tool failure? Quote the sentence verbatim.")
ACTION = re.compile(
    r"\[tool call\] (?:cancel|return|modify|exchange|book|update|send)_")
app = modal.App("quail-milestone1")
results = modal.Volume.from_name("quail-results")
VOLUMES = {
    "/results": results,
    "/root/.cache/huggingface": modal.Volume.from_name("quail-hf-cache"),
    "/root/.cache/kernels": modal.Volume.from_name("quail-kernel-cache"),
}


def sample(tables, count=100):
    """Sample actions, error handling and verifier behavior without grader fields."""
    rng = random.Random(377)
    approvals, failures, controls = {}, {}, {}
    turns = deque(maxlen=4)
    for row in tables["support_messages"].to_pylist():
        if turns and turns[-1]["trace_id"] != row["trace_id"]:
            turns.clear()
        if row["role"] == "system":
            continue
        turns.append(row)
        if len(turns) < 4 or row["role"] != "assistant":
            continue
        text = "\n\n".join(f"[{t['role'].upper()}]\n{t['content']}"
                           for t in turns)
        if ACTION.search(row["content"]):
            approvals[row["id"]] = text
        if turns[-2]["role"] == "tool":
            target = failures if turns[-2]["content"].startswith("Error:") else controls
            target[row["id"]] = text

    def choose(rows, size=count):
        return dict(rng.sample(list(rows.items()), size))

    errors = choose(failures, min(count, len(failures)))
    recovery = errors | choose(controls, count - len(errors))
    steps = choose({r["id"]: r["text"] for r in tables["wrench_steps"].to_pylist()})
    runs = choose({r["id"]: r["transcript"] for r in tables["wrench_runs"].to_pylist()})
    return {"approval": choose(approvals), "recovery": choose(recovery),
            "WRENCH-7": steps, "WRENCH-8": steps, "WRENCH-6": runs}


def workload():
    import quail_b

    questions = {"approval": {"approval": APPROVAL}, "recovery": {"recovery": RECOVERY}}
    for name in ("WRENCH-6", "WRENCH-7", "WRENCH-8"):
        questions[name] = {op.output: op.prompt for op in
                           quail_b.get_query(name).info.extracts}
    tables = {name: quail_b.load_table(name, scale_factor=0.1)
              for name in ("wrench_runs", "wrench_steps", "support_messages")}
    return {name: {"questions": questions[name], "documents": documents}
            for name, documents in sample(tables).items()}


def extract_expression(function, questions):
    fields = ", ".join(f"'{key}': '" + question.replace("'", "''") + "'"
                       for key, question in questions.items())
    return f"AI.{function}(t.body, {{{fields}}})"


def extract_sql(table, function, questions):
    text = extract_expression(function, questions)
    return f"SELECT t.id, {text} evidence FROM {table} t"


def prompt_tokens(planned, questions, documents):
    from quail.physical import AiExtract

    lengths = next(iter(planned.token_inputs().values())).lengths
    parts = [node.spec.prompt_token_parts for node in planned.plan().nodes
             if isinstance(node, AiExtract)]
    if len(parts) != len(questions):
        raise ValueError("Unexpected extraction plan")
    return len(parts) * sum(lengths) + len(documents) * sum(
        len(head) + len(tail) for head, tail in parts)


def answer_text(document, span):
    """Check SQL offsets before the blinded review."""
    if span is None:
        return None
    start, end = span["start"], span["end"]
    if not 0 <= start < end <= len(document):
        raise ValueError("Span outside the document")
    return document[start:end]


if modal.is_local():
    from quail.deploy.images import gpu_image

    image = gpu_image()
else:
    image = None

GPU = dict(gpu="H100!", volumes=VOLUMES, timeout=3600, memory=98304)


@app.function(image=image, **GPU)
def native_benchmark(directory, model, repeat):
    """Run the saved review sample on Quail's GPU executor."""
    import os
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    import quail

    directory = Path(directory)
    target = directory / "native" / model
    inputs = json.loads((directory / "inputs.json").read_text())
    if repeat:
        target = target / "repeat"
        order = list(inputs.items())
        inputs = dict(order[2:] + order[:2])
    target.mkdir(parents=True, exist_ok=True)
    config = quail.EngineConfig(model=model, device="h100-sxm")
    with TemporaryDirectory() as folder, patch.dict(os.environ):
        trace = Path(folder) / "incomplete.jsonl"
        if model == NATIVE["quail-clairic"]:
            os.environ["QUAIL_EXTRACT_TRACE"] = str(trace)
        with quail.Session(config) as session:
            return run_queries(session, target, inputs, trace)


def run_queries(session, target, inputs, trace, *, before_query=None, run=0):
    import hashlib

    import pyarrow as pa

    model = session.model.name
    summary = {}
    warmup = f"warmup_{run}"
    session.register(warmup, pa.table({"id": ["warm"], "body": ["Alex asked."]}))
    session.sql(extract_sql(warmup, "EXTRACT", {"who": "Who asked?"})).collect()
    if before_query is not None and session.model.readout == "locate":
        questions = {"who": "Who asked?", "how": "Which verb describes Alex?"}
        session.sql(extract_sql(warmup, "EXTRACT", questions)).collect()
    for index, (name, sample) in enumerate(inputs.items()):
        path = target / f"{name}.json"
        if path.exists():
            continue
        documents, questions = sample["documents"], sample["questions"]
        table = f"traces_{run}_{index}"
        batch = pa.table({"id": list(documents), "body": list(documents.values())})
        session.register(table, batch, id_col="id")
        text = extract_expression("EXTRACT", questions)
        spans = extract_expression("EXTRACT_SPAN", questions)
        sql = f"SELECT t.id, {text} evidence, {spans} offsets FROM {table} t"
        planned = session.sql(sql)
        print(planned.explain(), flush=True)
        logical = prompt_tokens(planned, questions, documents) if model == QUAIL else 0
        trace.write_text("")
        if before_query is not None:
            before_query(name)
        started = time.perf_counter()
        result = session.sql(sql).run()
        rows = result.collect()
        seconds = time.perf_counter() - started
        report = result.report
        answers, spans = {}, {}
        failures = {(v["source"], v["field"]): v["reason"] for v in
                    map(json.loads, trace.read_text().splitlines())}
        invalid = {}
        columns = [c.to_pylist() for c in rows.columns]
        for key, values, offsets in zip(*columns, strict=True):
            for field in questions:
                span = answer_text(documents[key], offsets[field])
                if span != values[field]:
                    raise ValueError(f"{key} has inconsistent SQL outputs")
            answers[key], spans[key] = values, offsets
            digest = hashlib.sha256(documents[key].encode()).hexdigest()
            for index, field in enumerate(questions):
                if (digest, index) in failures:
                    invalid.setdefault(key, {})[field] = failures[digest, index]
        if answers.keys() != documents.keys() or len(answers) != len(rows):
            raise ValueError("SQL returned different rows")
        fresh, cached = report["fresh_tokens"], report["cached_tokens"]
        if session.model.readout == "locate":
            suffixes = sum(m.get("suffix_tokens", 0)
                           for m in report["node_metrics"].values())
            logical = (fresh - suffixes) * len(questions) + suffixes
        tokens = logical or sum(m.get("input_tokens", 0)
                                for m in report["node_metrics"].values())
        tokens = tokens or fresh + cached
        metrics = dict(query=name, model=model, device=session.device.name,
                       revision=session.model.revision,
                       seconds=seconds, rows=len(rows), fields=len(questions),
                       fresh_tokens=fresh, cached_tokens=cached,
                       input_tokens=tokens, input_tokens_per_second=tokens / seconds,
                       gpu_usd=seconds * session.device.usd_per_hour / 3600)
        path.write_text(json.dumps(dict(metrics, answers=answers, spans=spans,
                                        invalid=invalid, sql=sql,
                                        report=report), default=str))
        results.commit()
        print(metrics, flush=True)
        summary[name] = metrics
    return summary


@app.local_entrypoint()
def main(run_id: str = "", methods: str = ",".join(NATIVE), repeat: bool = False):
    selected = methods.split(",")
    if len(set(selected)) != len(selected) or not set(selected) <= NATIVE.keys():
        raise ValueError(f"Choose each of {sorted(NATIVE)} at most once")
    if run_id and not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", run_id):
        raise ValueError("Use the timestamp of an existing run")
    if not run_id:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        data = json.dumps(workload()).encode()
        with results.batch_upload() as upload:
            upload.put_file(io.BytesIO(data), f"trace_extract/{run_id}/inputs.json")
    directory = f"/results/trace_extract/{run_id}"
    print(directory, flush=True)
    calls = []
    for name in selected:
        call = native_benchmark.spawn(directory, NATIVE[name], repeat)
        print(name, call.object_id, flush=True)
        calls.append(call.object_id)
    errors = []
    for call_id in calls:
        try:
            print(modal.FunctionCall.from_id(call_id).get(), flush=True)
        except Exception as error:
            errors.append(error)
    if errors:
        raise ExceptionGroup("Trace extraction failed", errors)
