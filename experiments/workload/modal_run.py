"""Time the connector workload on one Modal H100.

    uv run --no-sync modal run -m experiments.workload.modal_run \
      --queries refund_requests,ticket_routing --warm-runs 3

Each query runs once cold and ``--warm-runs`` times warm in a new
session. The timer covers ``session.sql(text).run().collect()``. Model
startup and connector attachment are reported apart. Every call appends
its wall seconds to ``results/workload/gpu_ledger.jsonl`` and saves its
measurements beside the ledger. A call is refused once the ledger
reaches the budget.
"""

import json
import time
from pathlib import Path

import modal

from experiments.workload.workload import DEVICE, WORKLOAD
from quail.deploy.images import gpu_image
from quail.specs import modal_gpu_type

BUDGET_SECONDS = 2700
RESULTS = Path("results/workload")
LEDGER = RESULTS / "gpu_ledger.jsonl"
REMOTE = "/opt/workload"

app = modal.App("quail-milestone1")
image = gpu_image(("tests/helpers", f"{REMOTE}/tests/helpers")
                  ).add_local_python_source("experiments")
volumes = {
    "/root/.cache/huggingface": modal.Volume.from_name(
        "quail-hf-cache", create_if_missing=True),
    "/root/.cache/kernels": modal.Volume.from_name(
        "quail-kernel-cache", create_if_missing=True),
}


@app.function(image=image, gpu=modal_gpu_type(DEVICE), memory=32768,
              timeout=BUDGET_SECONDS, scaledown_window=2, max_containers=1,
              volumes=volumes)
def measure_remote(workload: dict, names: list[str], warm_runs: int) -> dict:
    """Measure the named queries, or every query, and return the timings."""
    from experiments.workload.workload import measure

    started = time.perf_counter()
    measured = measure(workload, names, warm_runs, tests=f"{REMOTE}/tests")
    measured["gpu_seconds"] = time.perf_counter() - started
    volumes["/root/.cache/kernels"].commit()
    return measured


def spent_seconds() -> float:
    """Return the GPU seconds the ledger holds."""
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(line)["gpu_seconds"]
               for line in LEDGER.read_text().splitlines() if line.strip())


@app.local_entrypoint()
def main(queries: str = "", warm_runs: int = 5):
    names = [name.strip() for name in queries.split(",") if name.strip()]
    workload = json.loads(WORKLOAD.read_text())
    known = workload["queries"]
    if unknown := set(names) - set(known):
        raise SystemExit(f"unknown queries {sorted(unknown)}; known: {list(known)}")
    remaining = int(BUDGET_SECONDS - spent_seconds())
    if remaining <= 0:
        raise SystemExit(f"GPU budget of {BUDGET_SECONDS} s is spent")
    RESULTS.mkdir(parents=True, exist_ok=True)
    started = time.time()
    call = measure_remote.with_options(timeout=remaining).spawn(
        workload, names, warm_runs)
    print(f"function call id: {call.object_id}", flush=True)
    try:
        measured = call.get()
    except BaseException:
        call.cancel()
        raise
    finally:
        seconds = time.time() - started
        with LEDGER.open("a") as ledger:
            ledger.write(json.dumps({"call": call.object_id, "queries": names,
                                     "gpu_seconds": round(seconds, 1)}) + "\n")
        print(f"GPU seconds used: {spent_seconds():.0f} of {BUDGET_SECONDS}")
    path = RESULTS / f"{call.object_id}.json"
    path.write_text(json.dumps(measured, indent=1))
    print(f"saved {path}")
