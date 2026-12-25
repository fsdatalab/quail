"""Record extraction work and CUDA stream intervals inside Quail's GPU worker.

Use only in a separate profiling run. Stream intervals include launch
gaps and waits, so they can exceed summed kernel durations.
"""

import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import wraps
from pathlib import Path


def install():
    """Instrument the worker for the query named by the experiment driver."""
    import torch

    from quail import ExtractionPass, extraction_speed_of_light
    from quail.backends.quail.executor import clairic, gdn, locate
    from quail.backends.quail.executor.models.qwen3_5 import Qwen35Pipeline
    from quail.specs import DEVICES

    command = Path(os.environ["QUAIL_EXTRACT_PROFILE"])
    device = DEVICES[os.environ["QUAIL_EXTRACT_DEVICE"]]
    active = False
    intervals = defaultdict(list)
    passes = []
    packed = []
    margins = []
    lengths = {}
    documents = {}
    retry = False

    def time_call(owner, method, label):
        original = getattr(owner, method)

        @wraps(original)
        def timed(*args, **kwargs):
            if not active or torch.cuda.is_current_stream_capturing():
                return original(*args, **kwargs)
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            result = original(*args, **kwargs)
            end.record()
            intervals[label].append((start, end))
            return result

        setattr(owner, method, timed)

    for method, name in (
        ("_mlp", "mlp"),
        ("_norm", "norm"),
        ("_gdn_inputs", "gdn_in"),
        ("_gdn_core", "gdn_core"),
        ("_gdn_output", "gdn_out"),
        ("_attention_inputs", "attention_in"),
        ("_attention_core", "attention"),
        ("_attention_output", "attention_out"),
    ):
        time_call(Qwen35Pipeline, method, name)
    for method in (
        "causal_conv_kernel",
        "_pool_delta_rule",
        "copy_slots",
        "gdn_decode_step",
    ):
        time_call(gdn, method, "detail." + method)
    time_call(locate.Locate, "predict", "span")
    time_call(clairic, "forward_chunk", "detail.forward")
    time_call(clairic.Clairic, "project", "vocab")
    time_call(clairic.Clairic, "choose", "mask")

    document = locate.Locate.document

    def source(*args, **kwargs):
        item = document(*args, **kwargs)
        if active:
            lengths[item.row] = len(item.positions)
            if os.environ.get("QUAIL_EXTRACT_SCORES"):
                documents[item.row] = item
        return item

    locate.Locate.document = source
    score = locate.Locate.score

    def observe(self, document, markers):
        si, ei, margin = score(self, document, markers)
        if active and os.environ.get("QUAIL_EXTRACT_SCORES"):
            k = si.shape[1]
            values, idx = margin.flatten(1).topk(min(2, k * k))
            margins.append(
                torch.stack(
                    (si.gather(1, idx // k), ei.gather(1, idx % k), values), dim=-1
                )
            )
        return si, ei, margin

    locate.Locate.score = observe
    generate = clairic.Clairic.generate

    def attempt(self, state, batch, *args):
        nonlocal retry
        retry = batch[0].prompt is batch[0].retry
        yield from generate(self, state, batch, *args)

    clairic.Clairic.generate = attempt

    def observe_pack(module):
        original = module.pack_chunk

        def pack(torch, arena, groups, *args, **kwargs):
            chunk = original(torch, arena, groups, *args, **kwargs)
            if active:
                items = []
                if module is locate:
                    packed.extend(group["key"][1] for group in groups)
                for group in groups:
                    p = len(group.get("prefix", ()))
                    q = tuple(map(len, group["suffixes"]))
                    d = lengths[group["key"][1]] if module is locate else 0
                    items.append(ExtractionPass(p, q, group["f"] - p, d))
                phases = [phase for phase in chunk.meta["gdn"] if phase is not None]
                slots = [
                    sum(len(p.lengths) for p in phases if getattr(p, slot) is not None)
                    for slot in ("read_slots", "write_slots")
                ]
                passes.append(
                    dict(groups=items, checkpoints=slots, retry=retry, readout_rows=0)
                )
            return chunk

        module.pack_chunk = pack

    observe_pack(locate)
    observe_pack(clairic)
    project = clairic.Clairic.project

    def readout(self, hidden):
        if active:
            passes[-1]["readout_rows"] = len(hidden)
        return project(self, hidden)

    clairic.Clairic.project = readout

    def instrument(module, method):
        original = getattr(module, method)

        def run(state, *args, **kwargs):
            nonlocal active, retry
            if not command.exists():
                return original(state, *args, **kwargs)
            name = command.read_text()
            intervals.clear()
            passes.clear()
            packed.clear()
            margins.clear()
            lengths.clear()
            documents.clear()
            retry = False
            graphs = state.loaded_model.pipeline.piecewise_graphs
            before = graphs.replays if graphs else 0
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            active = True
            try:
                result = original(state, *args, **kwargs)
                torch.cuda.synchronize()
            finally:
                active = False
            peak = torch.cuda.max_memory_allocated()
            elapsed = {
                k: sum(a.elapsed_time(b) for a, b in calls) / 1000
                for k, calls in intervals.items()
            }
            spec = state.loaded_model.model_spec
            components = defaultdict(Counter)
            shapes = []
            for item in passes:
                groups = item["groups"]
                estimate = extraction_speed_of_light(
                    spec,
                    device,
                    groups,
                    readout_rows=item["readout_rows"],
                    checkpoints=item["checkpoints"],
                    adapter_rank=getattr(state.loaded_model.model, "locate_adapter", 0),
                )
                for part in estimate.components:
                    entry = components[part.name.partition(".")[0]]
                    for field in (
                        "compute_seconds",
                        "memory_seconds",
                        "seconds",
                        "bytes_moved",
                        "flops",
                    ):
                        entry[field] += getattr(part, field)
                shapes.append(
                    {
                        **item,
                        "groups": [asdict(g) for g in groups],
                        "work": asdict(estimate.work),
                    }
                )
            scores = []
            if margins:
                for row, values in zip(packed, margins, strict=True):
                    item = documents[row]
                    digest = hashlib.sha256(item.text.encode()).hexdigest()
                    for field, candidates in zip(
                        item.fields, values.tolist(), strict=True
                    ):
                        scores.append(
                            dict(
                                source=digest,
                                field=field,
                                candidates=[
                                    [
                                        item.offsets[int(i)][0],
                                        item.offsets[int(j)][1],
                                        margin,
                                    ]
                                    for i, j, margin in candidates
                                    if i <= j and margin != -float("inf")
                                ],
                            )
                        )
            record = dict(
                query=name,
                stream_s=elapsed,
                sol=components,
                passes=shapes,
                margins=scores,
                replays=graphs.replays - before if graphs else 0,
                peak_bytes=peak,
                calls={k: len(v) for k, v in intervals.items()},
                recurrence=gdn.gdn_prefill_backend(),
                fa_version=state.loaded_model.pipeline.engine.fa_version,
                gpu=torch.cuda.get_device_name(),
            )
            with command.with_suffix(".jsonl").open("a") as output:
                print(json.dumps(record), file=output)
            return result

        setattr(module, method, run)

    instrument(locate, "execute_locate")
    instrument(clairic, "execute_clairic")
