"""Compare Quail's last-token residuals and SAE features with Transformers.

    uv run --no-sync modal run --detach -m experiments.cells.sae_agreement \
        --model qwen3.5-9b-sae-bf16 2>&1 | tee /tmp/sae_agreement.log

Each model saves its reference and comparison on quail-results under
ablations/<model>-agreement-{reference,quail}.json.
"""

import json

import modal

try:
    from quail.deploy.images import gpu_image
    image = gpu_image().add_local_python_source("experiments")
except ImportError:    # a container without the local quail package
    image = None

app = modal.App("quail-milestone1")
hf_cache = modal.Volume.from_name("quail-hf-cache", create_if_missing=True)
kernel_cache = modal.Volume.from_name("quail-kernel-cache",
                                      create_if_missing=True)
results = modal.Volume.from_name("quail-results", create_if_missing=True)
VOLUMES = {"/root/.cache/huggingface": hf_cache,
           "/root/.cache/kernels": kernel_cache,
           "/results": results}

QUESTION = "\n\nWhat is this text about?"
HEAD = "DOCUMENT:\n"
TOPICS = ("a river", "an engineer", "a market", "a storm", "a violinist",
          "a bakery", "a mountain", "a teacher")
DOCUMENT_WORDS = (40, 200, 700)
SEQUENCES = 24


def _text(index: int) -> str:
    words = DOCUMENT_WORDS[index % len(DOCUMENT_WORDS)]
    topic = TOPICS[index % len(TOPICS)]
    sentence = (f"Entry {index} describes {topic} in detail, including the "
                f"place, the season, and what happened next. ")
    return (sentence * (words // 14 + 1))[: words * 6]


def _prompts(tokenizer):
    """Return (document ids, question ids) per prompt, laid out as Quail's."""
    pairs = []
    for index in range(SEQUENCES):
        document = tokenizer(HEAD + _text(index),
                             add_special_tokens=False)["input_ids"]
        tail = tokenizer(QUESTION, add_special_tokens=False)["input_ids"]
        pairs.append((document, tail))
    return pairs


@app.function(image=image, gpu="H100!", memory=98304, timeout=3600,
              volumes=VOLUMES)
def reference(model_name: str) -> dict:
    """Read the residual and features at the model spec's last layer."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quail.specs import MODELS

    spec = MODELS[model_name]
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_name,
                                              revision=spec.revision or None)
    # device_map would need accelerate, which the image does not carry
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_name, revision=spec.revision or None,
        dtype=torch.bfloat16).to("cuda")
    model.eval()
    sae_path = hf_hub_download(spec.sae.hf_name, spec.sae.file,
                               revision=spec.sae.revision or None)
    sae = torch.load(sae_path, map_location="cpu", weights_only=True)
    weight = sae["W_enc"].float().cuda()
    bias = sae["b_enc"].float().cuda()
    captured = {}

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["residual"] = hidden.detach()

    layer = model.model.layers[spec.layers - 1]
    record = {"model": model_name, "hidden": [], "features": []}
    with layer.register_forward_hook(hook), torch.no_grad():
        for document, tail in _prompts(tokenizer):
            ids = torch.tensor([document + tail], device="cuda")
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
            last = captured["residual"][0, -1].float()
            pre = last @ weight.T + bias
            values, index = torch.topk(pre.clamp(min=0.0), spec.sae.keep)
            record["hidden"].append(last.cpu().tolist())
            record["features"].append(sorted(
                int(feature) for feature, value in
                zip(index.tolist(), values.tolist()) if value > 0))
    results.reload()
    with open(f"/results/ablations/{model_name}-agreement-reference.json",
              "w") as out:
        json.dump(record, out)
    results.commit()
    return {"prompts": len(record["features"])}


@app.function(image=image, gpu="H100!", memory=98304, timeout=3600,
              volumes=VOLUMES)
def quail(model_name: str) -> dict:
    """Compare Quail's residual and features with the saved reference."""
    import numpy as np
    import torch
    import torch.nn.functional as functional
    from transformers import AutoTokenizer

    from quail.backends.quail.executor.arena import KVArena
    from quail.backends.quail.executor.model_loading import load_model
    from quail.backends.quail.executor.models import build_pipeline
    from quail.backends.quail.executor.sae import SaeEncoder, SaeFeaturesReadout
    from quail.backends.quail.executor.stage_executor import StageExecutor
    from quail.backends.quail.executor.stages import Stage
    from quail.backends.quail.worker import checkpoint_arena_args
    from quail.common import budgets
    from quail.common.tokens import model_answers
    from quail.specs import H100_SXM, MODELS

    spec = MODELS[model_name]
    results.reload()
    with open(f"/results/ablations/{model_name}-agreement-reference.json") as f:
        reference_record = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_name,
                                              revision=spec.revision or None)
    prompts = _prompts(tokenizer)
    budget = min(8192, budgets.chunk_budget(spec, H100_SXM))
    yes, no, _ = model_answers(
        spec, lambda text: tokenizer.encode(text, add_special_tokens=False))
    loaded = load_model(
        spec.hf_name, spec.revision, answer_token_ids=yes | no,
        max_batched_tokens=budget, moe_backend=spec.moe_backend,
        text_only=spec.vision_tower, num_layers=spec.layers)
    model_memory_bytes = torch.cuda.memory_allocated()
    full_pages, sliding = budgets.arena_pages(spec, H100_SXM, budget)
    arena = KVArena(
        num_layers=spec.layers, num_pages=full_pages,
        page_tokens=H100_SXM.page_tokens, num_kv_heads=spec.num_kv_heads,
        d_head=spec.d_head, dtype=torch.bfloat16, layer_kv=spec.kv_shapes,
        sliding_layers=spec.sliding_layer_set,
        sliding_window=spec.sliding_window, num_sliding_pages=sliding,
        **checkpoint_arena_args(spec, H100_SXM, budget, full_pages))
    pipeline = build_pipeline(spec, loaded, arena)
    encoder = SaeEncoder.load(torch, functional, spec)
    encoder_bytes = (encoder.weight.nbytes + encoder.bias.nbytes)
    hidden = spec.hidden

    class Recording(SaeFeaturesReadout):
        """Packs each answer row's features and its raw residual."""

        def __init__(self, torch_module, recording_encoder):
            super().__init__(torch_module, recording_encoder)
            self.dtype = np.dtype(
                (np.float32, 2 * recording_encoder.keep + hidden))

        def submit(self, stream):
            packed = self.torch.cat(
                [self.encoder.packed_top_features(stream), stream.float()],
                dim=1)
            return self._copy(packed)

    readout = Recording(torch, encoder)
    tail = prompts[0][1]
    stage = Stage(suffixes=[[tail[-1]]], frame=list(tail[:-1]),
                  readout=readout, single=True, label="sae agreement")
    stage_answers, _, _ = StageExecutor(
        torch, arena, pipeline, [stage],
        [list(document) for document, _ in prompts],
        budget, anchor_keys=[("sae", index) for index in range(len(prompts))],
        attention_mode="unified", default_attention="unified").run()
    keep = encoder.keep

    def feature_set(index_tensor, value_tensor):
        return {int(feature) for feature, value in
                zip(index_tensor.flatten().tolist(),
                    value_tensor.flatten().tolist()) if value > 0}

    errors, overlaps, matches = [], [], 0
    torch_against_reference = []
    for index in range(len(prompts)):
        row = np.asarray(stage_answers[0][index])[0]
        strengths = row[keep:2 * keep]
        kept = {int(feature) for feature, value in
                zip(row[:keep].astype(np.int64), strengths) if value > 0}
        residual = row[2 * keep:2 * keep + hidden]
        expected = np.asarray(reference_record["hidden"][index],
                              dtype=np.float32)
        errors.append(float(np.linalg.norm(residual - expected)
                            / max(np.linalg.norm(expected), 1e-6)))
        reference_set = set(reference_record["features"][index])
        overlaps.append(len(reference_set & kept)
                        / max(len(reference_set), 1))
        matches += int(kept == reference_set)
        # Quail's encode over the reference hidden state separates the
        # encode from the forward-pass difference
        reference_hidden = torch.tensor(expected, device="cuda").reshape(
            1, hidden)
        reference_torch = feature_set(*encoder.top_features(reference_hidden))
        torch_against_reference.append(
            len(reference_torch & reference_set)
            / max(len(reference_set), 1))
    record = {
        "model": model_name, "prompts": len(prompts),
        "model_memory_bytes": model_memory_bytes,
        "encoder_bytes": encoder_bytes,
        "hidden_relative_error_median": float(np.median(errors)),
        "hidden_relative_error_max": float(np.max(errors)),
        "top_feature_set_match_share": matches / len(prompts),
        "mean_feature_overlap": float(np.mean(overlaps)),
        "quail_encoder_on_reference_hidden_overlap": float(
            np.mean(torch_against_reference)),
    }
    with open(f"/results/ablations/{model_name}-agreement-quail.json", "w") as out:
        json.dump(record, out)
    results.commit()
    return record


@app.local_entrypoint()
def main(model: str = "qwen3.5-9b-sae-bf16", reuse_reference: bool = False):
    from quail.specs import MODELS

    if MODELS[model].sae is None:
        raise ValueError(f"{model} has no SAE")
    for step in ([quail] if reuse_reference else [reference, quail]):
        call = step.spawn(model)
        print(call.object_id, flush=True)
        print(modal.FunctionCall.from_id(call.object_id).get(), flush=True)
