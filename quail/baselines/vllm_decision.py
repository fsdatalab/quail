from __future__ import annotations

import math
import time
from contextlib import ExitStack, closing

from quail.backends.quail.executor.models.decision2 import register_backbone

ARCHITECTURE = "Qwen3DecisionModel"
TASK = "token_classify"
OFFSETS_KEY = "decision_offsets"


def register() -> None:
    from vllm import ModelRegistry

    register_backbone()
    if ARCHITECTURE not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            ARCHITECTURE, f"quail.baselines.vllm_decision_model:{ARCHITECTURE}")


def pooling_params(offsets, *, read_cache: bool = True):
    from vllm import PoolingParams

    return PoolingParams(task=TASK, skip_reading_prefix_cache=not read_cache,
                         extra_kwargs={OFFSETS_KEY: [int(o) for o in offsets]})


def pool_decision_rows(torch, head, chunks, finished, params, states) -> list:
    out = [None] * len(chunks)
    groups = {}
    for index, (chunk, param, state, done) in enumerate(zip(
            chunks, params, states, finished)):
        offsets = (param.extra_kwargs or {}).get(OFFSETS_KEY)
        if offsets is None:
            if done:
                out[index] = chunk[-1, :1].float()
            continue
        need = max(offsets) + 1
        cache = state.hidden_states_cache
        cache.append(chunk[-need:].clone())
        if len(cache) > 1:
            cache[:] = [torch.cat(cache)[-need:]]
        if not done:
            continue
        rows = cache[0]
        state.clean()
        if rows.shape[0] < need:
            out[index] = torch.full((len(offsets) - 1,), float("nan"),
                                    device=rows.device)
            continue
        last = rows.shape[0] - 1
        groups.setdefault(tuple(offsets), []).append(
            (index, rows[[last - offset for offset in offsets]]))
    for members in groups.values():
        picked = torch.stack([rows for _, rows in members])
        scores = head.scores(picked[:, :-1], picked[:, -1])
        for (index, _), row in zip(members, scores):
            out[index] = row
    return out


def missing_rows(output) -> bool:
    return bool(output.outputs.data.isnan().any())


def decision_bit(output) -> int:
    scores = output.outputs.data
    return int(scores[1] > scores[0])


def choice_index(output) -> int:
    return int(output.outputs.data.argmax())


class _RetryingEngine:
    def __init__(self, client):
        self.client = client
        self.engine = client.llm.llm_engine
        self.prompts = {}
        self.retries = {}

    def add_request(self, request_id, prompt, params):
        self.prompts[request_id] = (prompt, params)
        self.engine.add_request(request_id, prompt, params)

    def abort_request(self, request_ids):
        retries = [retry for retry, original in self.retries.items()
                   if original in request_ids]
        for retry in retries:
            del self.retries[retry]
        for request_id in request_ids:
            self.prompts.pop(request_id, None)
        self.engine.abort_request(list(request_ids) + retries)

    def step(self):
        ready = []
        for output in self.engine.step():
            if not output.finished:
                continue
            request_id = self.retries.pop(output.request_id, output.request_id)
            prompt, params = self.prompts.pop(request_id)
            if missing_rows(output):
                if params.skip_reading_prefix_cache:
                    raise RuntimeError(f"request {request_id} has no trailing rows")
                retry = f"{request_id}-recompute"
                self.client.recomputed += 1
                self.retries[retry] = request_id
                self.prompts[request_id] = (prompt, _uncached(params))
                self.engine.add_request(retry, prompt, self.prompts[request_id][1])
                continue
            output.request_id = request_id
            ready.append(output)
        return ready


def _uncached(params):
    clone = params.clone()
    clone.skip_reading_prefix_cache = True
    return clone


class VLLMDecisionClient:
    accepts_text = False

    def __init__(self, llm, capacity: dict):
        self.llm = llm
        self.capacity = capacity
        self.recomputed = 0
        self._counter = 0

    def generate(self, prompts, params, use_tqdm=False):
        del use_tqdm
        engine = _RetryingEngine(self)
        ids = []
        for prompt in prompts:
            self._counter += 1
            ids.append(f"d{self._counter}")
            engine.add_request(ids[-1], prompt, params)
        done = {}
        while len(done) < len(ids):
            for output in engine.step():
                done[output.request_id] = output
        return [done[request_id] for request_id in ids]

    def reset_prefix_cache(self):
        return self.llm.reset_prefix_cache()

    def close(self):
        self.llm.llm_engine.engine_core.shutdown()
        self.llm = None

    def run_filter_sequence(self, params, body_ids, question_ids, read_answer, *,
                         tag="q", body_texts=None, question_texts=None):
        from quail.baselines.request_scheduling import run_filter_sequence

        if body_texts is not None or question_texts is not None:
            raise ValueError("decision prompts are submitted as token ids")
        return run_filter_sequence(
            _RetryingEngine(self), params, body_ids, question_ids,
            self.capacity["kv_cache_size_tokens"], tag=tag,
            read_answer=read_answer, block_size=self.capacity["block_size"],
            max_num_seqs=self.capacity["max_num_seqs"])


def boot_decision(spec, llm_kwargs: dict, *,
                  resources: ExitStack) -> tuple[dict, dict]:
    from vllm import LLM

    from quail.backends.quail.executor.model_loading import engine_args
    from quail.baselines.vllm import _capacity
    from quail.specs.files import resolve_model_path

    register()
    path = resolve_model_path(spec.hf_name, spec.revision)
    llm_kwargs = {key: value for key, value in llm_kwargs.items()
                  if key != "tokenizer_mode"}
    llm_kwargs["skip_tokenizer_init"] = True
    started = time.perf_counter()
    llm = LLM(runner="pooling", **engine_args(path, ARCHITECTURE), **llm_kwargs)
    client = resources.enter_context(closing(VLLMDecisionClient(llm, {})))
    boot_s = time.perf_counter() - started
    config = llm.llm_engine.vllm_config
    capacity = client.capacity
    capacity.update(_capacity(llm))
    capacity.update(
        enable_prefix_caching=config.cache_config.enable_prefix_caching,
        enable_chunked_prefill=config.scheduler_config.enable_chunked_prefill,
        runner="pooling", architecture=ARCHITECTURE)
    if not capacity["enable_prefix_caching"]:
        raise RuntimeError("vLLM turned prefix caching off for the decision model")
    params = pooling_params((1, 0))
    warm = client.generate([{"prompt_token_ids": [0, 0]}], params)
    if not all(math.isfinite(float(v)) for v in warm[0].outputs.data):
        raise RuntimeError("the decision pooler returned no scores")
    return (
        {"client": client, "sampling_params": params, "capacity": capacity},
        {"kind": "cold", "llm_init_s": round(boot_s, 2), "weight_load_s": None,
         "kv_profile_s": None, "boot_s": round(boot_s, 2)},
    )
