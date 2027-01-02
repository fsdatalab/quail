"""Run the Apache Iceberg sales call benchmark on a Modal H100 GPU.

uv run --no-sync modal run --detach demos/iceberg_sales_benchmark_modal.py \
  2>&1 | tee /tmp/quail-iceberg-sales.log
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import modal

from quail.deploy.images import gpu_image

app = modal.App("quail-milestone1")
results_volume = modal.Volume.from_name("quail-results", create_if_missing=True)
hf_cache = modal.Volume.from_name("quail-hf-cache", create_if_missing=True)
kernel_cache = modal.Volume.from_name("quail-kernel-cache", create_if_missing=True)

image = gpu_image().add_local_python_source("demos")

RESULTS_DIR = Path("/vol/results/demos/iceberg-sales")


@app.function(
    image=image,
    gpu="H100!",
    timeout=1_800,
    memory=98_304,
    volumes={
        "/vol/results": results_volume,
        "/root/.cache/huggingface": hf_cache,
        "/root/.cache/kernels": kernel_cache,
    },
)
def benchmark(model: str = "qwen4-35b-a3b-fp8", device: str = "h100-sxm") -> dict:
    """Run the Iceberg sales call benchmark on one Modal H100 and save report.json."""
    from demos.iceberg_sales_benchmark import run

    run_id = uuid.uuid4().hex[:12]
    directory = RESULTS_DIR / run_id
    report = run(directory, model=model, device=device)
    report["volume_path"] = str(directory)
    (directory / "report.json").write_text(json.dumps(report, indent=2))
    results_volume.commit()
    print(f"result volume path: {directory}", flush=True)
    return report


@app.local_entrypoint()
def main(model: str = "qwen4-35b-a3b-fp8", device: str = "h100-sxm"):
    """Spawn the Modal H100 benchmark and print the function call ID and report."""
    call = benchmark.spawn(model=model, device=device)
    print(f"function call id: {call.object_id}", flush=True)
    report = call.get()
    print(json.dumps(report, indent=2))
