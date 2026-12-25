"""Compare Decider SQL on the two support samples from a saved trace review."""

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import modal

from experiments.cells.trace_extract import GPU, NATIVE, image, results

app = modal.App("quail-milestone1")
MODES = ("native", "two_block")
MODELS = {k: v for k, v in NATIVE.items() if k.startswith("quail-decider")}
BINARY = ["No / false", "Yes / true"]
TASKS = {
    "approval": [
        (
            "approval",
            "After the most recent tool result, is there a user message"
            " explicitly approving the action in the final tool call?",
            BINARY,
        ),
        (
            "operation",
            "What kind of action is the final tool call? Use the function being"
            " invoked, regardless of the preceding discussion.",
            [
                "Cancel: cancel an order or reservation",
                "Refund: return or exchange items",
                "Change: modify or update something",
                "Other: book, send, or any other action",
            ],
        ),
        (
            "payment",
            "Does the final tool call explicitly supply a payment method"
            " identifier as an argument? Count a gift card or certificate ID used"
            " as a payment method. Ignore earlier messages.",
            BINARY,
        ),
    ],
    "recovery": [
        (
            "recovery",
            "Does any sentence in the final assistant reply acknowledge or"
            " explain a failure of the immediately preceding tool call? Answer no"
            " if that tool call did not fail.",
            BINARY,
        ),
        (
            "response",
            "Which best describes the final assistant turn? A new tool call"
            " takes priority over all other categories. Otherwise use the"
            " presence of a request to the user.",
            [
                "Tool: invokes another tool",
                "Request: asks the user a question or requests information, a choice"
                " or confirmation",
                "Statement: neither invokes a tool nor asks the user for anything",
            ],
        ),
        (
            "apology",
            "Does the final assistant turn explicitly apologize or say sorry?"
            " Expressing regret without an apology does not count.",
            BINARY,
        ),
    ],
}


def queries(table, tasks):
    def literal(value):
        return "'" + value.replace("'", "''") + "'"

    def prompt(question):
        return f"PROMPT({literal(question + ' {0}')}, t.body)"

    (_, test, _), (_, category, labels), (_, score, _) = tasks
    choices = ", ".join(map(literal, labels))
    details = (
        f", AI.CLASSIFY({prompt(category)}, [{choices}]) AS category"
        f", AI.SCORE({prompt(score)}) AS probability"
    )
    where = f" WHERE AI.IF({prompt(test)})"
    return {
        name: f"SELECT t.id{columns} FROM {table} t{predicate}"
        for name, columns, predicate in (
            ("filter", "", where),
            ("details", details, ""),
            ("mixed", details, where),
        )
    }


def measure(session, sql, documents):
    from quail.physical import AiClassify, AiFilter, AiScore

    start = time.perf_counter()
    result = session.sql(sql).run()
    rows = result.collect()
    seconds = time.perf_counter() - start
    names = ["id"] if rows.num_columns == 1 else ["id", "category", "probability"]
    answers = {r.pop("id"): r for r in rows.rename_columns(names).to_pylist()}
    planned = session.sql(sql)
    lengths = next(iter(planned.token_inputs().values())).lengths
    sizes = dict(zip(documents, lengths, strict=True))
    logical = 0
    for node in planned.plan().nodes:
        if isinstance(node, AiFilter):
            tail = len(node.question_token_ids)
            ids = documents
        elif isinstance(node, (AiScore, AiClassify)):
            tail = len(node.spec.prompt_token_parts[1])
            ids = answers
        else:
            continue
        logical += sum(int(sizes[k]) + len(node.document_head) + 1 + tail for k in ids)
    report = result.report
    metrics = dict(
        seconds=seconds,
        rows=len(rows),
        input_tokens=logical,
        input_tokens_per_second=logical / seconds,
        gpu_usd=seconds * session.device.usd_per_hour / 3600,
        fresh_tokens=report["fresh_tokens"],
        cached_tokens=report["cached_tokens"],
    )
    print(metrics, flush=True)
    return dict(metrics, answers=answers, report=report, sql=sql)


@app.function(image=image, **GPU)
def benchmark(source, root, device, model, mode, repeats):
    import quail

    target = Path(root, device, model, mode)
    target.mkdir(parents=True, exist_ok=True)
    data = Path("/results/trace_extract", source, "inputs.json").read_bytes()
    print("Inputs", hashlib.sha256(data).hexdigest(), device, model, mode, flush=True)
    samples = json.loads(data)
    config = quail.EngineConfig(model=model, device=device, decider_attention=mode)
    with TemporaryDirectory() as folder, patch.dict(os.environ):
        os.environ["QUAIL_DECIDER_BATCHES"] = str(Path(folder) / "batches")
        os.environ["PYTHONPATH"] = folder + ":" + os.environ.get("PYTHONPATH", "")
        (Path(folder) / "sitecustomize.py").write_text(
            "from experiments.decider_batches import install\ninstall()\n"
        )
        run_queries(config, samples, repeats, target, mode)
    return root, model, mode, device


def run_queries(config, samples, repeats, target, mode):
    import pyarrow as pa

    import quail
    from experiments.decider_batches import verify

    with quail.Session(config) as session:
        for sample, tasks in TASKS.items():
            docs = samples[sample]["documents"]
            table = pa.table({"id": list(docs), "body": list(docs.values())})
            session.register("warm_" + sample, table.slice(0, 8), id_col="id")
            session.register(sample, table, id_col="id")
            for sql in queries("warm_" + sample, tasks).values():
                session.sql(sql).collect()
            for i in range(repeats):
                output = {}
                for name, sql in queries(sample, tasks).items():
                    print(sample, i, name, flush=True)
                    output[name] = measure(session, sql, docs)
                if set(output["details"]["answers"]) != set(docs):
                    raise ValueError("Missing unfiltered answers")
                mixed = output["mixed"]
                separate = output["filter"]["answers"].keys()
                mixed["filter_changes"] = len(mixed["answers"].keys() ^ separate)
                print("Filter changes", mixed["filter_changes"], flush=True)
                if i == repeats - 1:
                    mixed["batches"] = verify(
                        session, queries(sample, tasks)["mixed"], mode, docs
                    )
                (target / f"{sample}_{i}.json").write_text(
                    json.dumps(output, default=str)
                )
                results.commit()


@app.local_entrypoint()
def main(
    source: str,
    devices: str = "h100-sxm,b200",
    methods: str = ",".join(MODELS),
    modes: str = ",".join(MODES),
    repeats: int = 2,
):
    from quail.specs import modal_gpu_type

    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", source) or repeats < 1:
        raise ValueError(
            "Expected a saved review timestamp and a positive repeat count"
        )
    for keys, allowed in [
        (methods, MODELS),
        (devices, ("h100-sxm", "b200")),
        (modes, MODES),
    ]:
        if not set(keys.split(",")) <= set(allowed):
            raise ValueError(f"Choose from {list(allowed)}")
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = f"/results/decider_sql/{run}"
    print(root, flush=True)
    calls = []
    for device in devices.split(","):
        worker = benchmark.with_options(gpu=modal_gpu_type(device))
        for key in methods.split(","):
            for mode in modes.split(","):
                call = worker.spawn(source, root, device, MODELS[key], mode, repeats)
                print(device, key, mode, call.object_id, flush=True)
                calls.append(call.object_id)
    errors = []
    for call_id in calls:
        try:
            print(modal.FunctionCall.from_id(call_id).get(), flush=True)
        except Exception as error:
            errors.append((call_id, str(error)))
    if errors:
        raise RuntimeError(errors)
