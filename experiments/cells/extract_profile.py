"""Time Quail extractors on a saved review sample or a grid of input shapes.

uv run --no-sync modal run --detach -m experiments.cells.extract_profile \
        --source 20261224T231805Z --devices h100-sxm,b200

Use review for wall time and profile for CUDA events and per-pass rooflines.
Scores also records the top two Locate candidates before thresholding.
Grid varies document length and field count, recording capacity limits.
Kernels compares isolated GPU operations once per device.

Default uses the installed executor. Baseline requests merged adapters,
the loader's FP8 projections and Clairic null retries. Separate and addmm
compare the reference and fused BF16 adapter updates. On B200, flashinfer
and combined select CUTLASS with merged and separate adapters respectively.
All modes use Quail's current packing, attention, recurrence and readout.
"""

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import modal

from experiments.cells.trace_extract import (
    GPU,
    NATIVE,
    image,
    results,
    run_queries,
)

app = modal.App("quail-milestone1")
EXTRACTORS = {k: v for k, v in NATIVE.items() if k != "quail-qwen"}


def grid(spec, device):
    """Keep document length constant across field counts within each bucket."""
    from tokenizers import Tokenizer

    from quail.common.budgets import chunk_budget
    from quail.specs.files import resolve_model_path, tokenizer_file_in

    path = resolve_model_path(spec.hf_name, spec.revision, include_weights=False)
    tokenizer = Tokenizer.from_file(tokenizer_file_in(path))
    budget = chunk_budget(spec, device)
    samples, lengths = {}, {}
    for requested in (512, 2048, 8192, 16384, 32768):
        size = min(requested, budget - 1024)
        body = " evidence" * size
        if (
            size <= 0
            or len(tokenizer.encode(body, add_special_tokens=False).ids) != size
        ):
            raise ValueError("Cannot form the requested synthetic document")
        for fields in (1, 2, 4, 8, 16, 32):
            key = f"tokens_{requested}_fields_{fields}"
            questions = {
                f"code_{i}": f"Quote the value of code {i} verbatim."
                for i in range(fields)
            }
            lengths[key] = dict(
                requested=requested, actual=size, fields=fields, chunk_budget=budget
            )
            samples[key] = dict(documents={"doc": body}, questions=questions)
    return samples, lengths


@app.function(image=image, **GPU)
def measure(source, target, model, device, mode, repeats, variant):
    import quail

    raw = Path(source, "inputs.json").read_bytes()
    samples = json.loads(raw)
    print("Inputs", hashlib.sha256(raw).hexdigest(), flush=True)
    attention = "two_block" if variant == "two_block" else None
    config = quail.EngineConfig(model=model, device=device, decider_attention=attention)
    root = Path(target, device, model, variant, mode)
    root.mkdir(parents=True, exist_ok=True)
    if mode == "kernels":
        from experiments.extract_kernels import benchmark

        (root / "kernels.json").write_text(json.dumps(benchmark()))
        results.commit()
        return target, device, mode
    with TemporaryDirectory() as folder, patch.dict(os.environ):
        trace = Path(folder) / "incomplete.jsonl"
        os.environ["QUAIL_EXTRACT_TRACE"] = str(trace)
        if variant not in ("default", "two_block"):
            os.environ["QUAIL_LOCATE_ADAPTER"] = {
                "separate": "separate",
                "addmm": "addmm",
                "combined": "addmm",
            }.get(variant, "merged")
            os.environ["QUAIL_CLAIRIC_RETRY"] = (
                "ungrounded" if variant == "ungrounded" else "all"
            )
            os.environ["QUAIL_LOCATE_FP8"] = (
                "flashinfer" if variant in ("flashinfer", "combined") else "vllm"
            )
        command = Path(folder) / "query"
        if variant == "swiglu":
            os.environ["PYTHONPATH"] = folder + ":" + os.environ.get("PYTHONPATH", "")
            (Path(folder) / "sitecustomize.py").write_text(
                "from experiments.extract_kernels import install_swiglu\n"
                "install_swiglu()\n"
            )
        if mode == "scores":
            os.environ["QUAIL_EXTRACT_SCORES"] = "1"
        profile = mode in ("scores", "profile")
        if profile:
            os.environ["QUAIL_EXTRACT_PROFILE"] = str(command)
            os.environ["QUAIL_EXTRACT_DEVICE"] = device
            os.environ["PYTHONPATH"] = folder + ":" + os.environ.get("PYTHONPATH", "")
            (Path(folder) / "sitecustomize.py").write_text(
                "from experiments.extract_timing import install\ninstall()\n"
            )
        with quail.Session(config) as session:
            if mode == "grid":
                samples, lengths = grid(session.model, session.device)
                (root / "grid.json").write_text(json.dumps(lengths))
            for i in range(repeats):
                output = root / str(i)
                output.mkdir(parents=True, exist_ok=True)
                order = list(samples.items())
                if i % 2:
                    order.reverse()
                run_queries(
                    session,
                    output,
                    dict(order),
                    trace,
                    run=i,
                    before_query=command.write_text if profile else None,
                )
                if profile:
                    records = command.with_suffix(".jsonl")
                    data = records.read_text()
                    if {json.loads(r)["query"] for r in data.splitlines()} != set(
                        samples
                    ):
                        raise ValueError("Incomplete worker profile")
                    (output / "timing.jsonl").write_text(data)
                    records.write_text("")
                    command.unlink()
                    results.commit()
    return target, device, model, variant, mode


@app.local_entrypoint()
def main(
    source: str,
    devices: str = "h100-sxm,b200",
    methods: str = ",".join(EXTRACTORS),
    mode: str = "review",
    repeats: int = 2,
    variant: str = "default",
):
    from quail.specs import modal_gpu_type

    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", source):
        raise ValueError("Specify the timestamp of a saved review")
    if mode not in ("review", "profile", "grid", "kernels", "scores") or repeats < 1:
        raise ValueError("Unsupported experiment")
    if variant not in (
        "two_block",
        "baseline",
        "separate",
        "ungrounded",
        "flashinfer",
        "addmm",
        "combined",
        "default",
        "swiglu",
    ):
        raise ValueError("Unsupported experiment")
    selected = ["quail-decider"] if mode == "kernels" else methods.split(",")
    if mode == "scores" and "quail-clairic" in selected:
        raise ValueError("Select Decider models for Locate candidate scores")
    if variant == "swiglu" and (mode != "review" or selected != ["quail-decider"]):
        raise ValueError("Use the SwiGLU experiment on Decider Flash")
    if variant in ("flashinfer", "combined") and (
        devices != "b200" or selected != ["quail-decider-fp8"]
    ):
        raise ValueError("Use Blackwell FP8 with Decider FP8 on B200")
    if variant == "ungrounded" and selected != ["quail-clairic"]:
        raise ValueError("Only Clairic retries null answers")
    if variant in ("separate", "addmm", "two_block") and "quail-clairic" in selected:
        raise ValueError("Only Decider has a Locate adapter")
    hardware = devices.split(",")
    for keys, allowed in [(selected, EXTRACTORS), (hardware, ("h100-sxm", "b200"))]:
        if len(keys) != len(set(keys)) or not set(keys) <= set(allowed):
            raise ValueError(f"Choose each of {list(allowed)} at most once")
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = f"/results/extract_profile/{run}"
    print(target, flush=True)
    calls = []
    for device in hardware:
        worker = measure.with_options(gpu=modal_gpu_type(device))
        for name in selected:
            call = worker.spawn(
                f"/results/trace_extract/{source}",
                target,
                EXTRACTORS[name],
                device,
                mode,
                repeats,
                variant,
            )
            print(device, name, call.object_id, flush=True)
            calls.append(call.object_id)
    errors = []
    for call_id in calls:
        try:
            print(modal.FunctionCall.from_id(call_id).get(), flush=True)
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise ExceptionGroup("Extraction benchmark failed", errors)
