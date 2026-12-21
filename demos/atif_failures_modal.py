"""Run the ATIF failures demo on a Modal H100 GPU.

uv run modal run --detach demos/atif_failures_modal.py \
  2>&1 | tee /tmp/quail-atif-failures.log
"""

from __future__ import annotations

import uuid
from pathlib import Path

import modal

from quail.deploy.images import gpu_image

app = modal.App("quail-milestone1")
results_volume = modal.Volume.from_name("quail-results", create_if_missing=True)
hf_cache = modal.Volume.from_name("quail-hf-cache", create_if_missing=True)
kernel_cache = modal.Volume.from_name("quail-kernel-cache", create_if_missing=True)

image = gpu_image(packages=("tzdata",)).add_local_python_source("demos")

RESULTS_DIR = Path("/vol/results/demos/atif-failures")


@app.function(image=image, timeout=3_600, memory=16_384,
              volumes={"/vol/results": results_volume,
                       "/root/.cache/huggingface": hf_cache})
def prepare() -> str:
    """Write the ATIF files and import them as tables."""
    from demos.atif_failures import prepare as run_prepare

    directory = RESULTS_DIR / uuid.uuid4().hex
    run_prepare(directory)
    results_volume.commit()
    print(f"result volume path: {directory}", flush=True)
    return str(directory)


@app.function(image=image, gpu="H100!", timeout=3_600, memory=65_536,
              volumes={"/vol/results": results_volume,
                       "/root/.cache/huggingface": hf_cache,
                       "/root/.cache/kernels": kernel_cache})
def evaluate(directory: str) -> dict:
    """Run the queries on a Modal GPU and save the summary."""
    from demos.atif_failures import evaluate as run_evaluate

    results_volume.reload()
    summary = run_evaluate(Path(directory))
    results_volume.commit()
    return summary


@app.local_entrypoint()
def main():
    """Find the failures in the Arena sessions."""
    import json

    call = prepare.spawn()
    print(f"function call id (prepare): {call.object_id}", flush=True)
    directory = call.get()
    call = evaluate.spawn(directory)
    print(f"function call id (evaluate): {call.object_id}", flush=True)
    print(json.dumps(call.get(), indent=2, default=str))
