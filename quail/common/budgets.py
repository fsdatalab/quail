import json
from dataclasses import asdict
from functools import lru_cache

import _quail_native

from quail.specs import DeviceSpec, ModelSpec

POOL_FRACTION = _quail_native.POOL_FRACTION
PAGE_TOKENS = _quail_native.PAGE_TOKENS
ACT_RESERVE_CHUNKS = _quail_native.ACT_RESERVE_CHUNKS
READOUT_BLOCK_ROWS = _quail_native.READOUT_BLOCK_ROWS
CHECKPOINT_PASS_QUESTIONS = _quail_native.CHECKPOINT_PASS_QUESTIONS
GRAPH_TOKEN_BUCKETS = tuple(_quail_native.GRAPH_TOKEN_BUCKETS)

KV_POOL_TOKENS_ENV = _quail_native.KV_POOL_TOKENS_ENV
parallel_copies = _quail_native.parallel_copies
kv_pool_cap_tokens = _quail_native.kv_pool_cap_tokens


def _spec_json(spec) -> str:
    return json.dumps(asdict(spec))


@lru_cache(maxsize=64)
def _budgets(model_json: str, device_json: str | None):
    return _quail_native.Budgets(model_json, device_json)


def budgets_of(model: ModelSpec, device: DeviceSpec | None = None):
    return _budgets(_spec_json(model),
                    None if device is None else _spec_json(device))


def pages(tokens: int, page_tokens: int = PAGE_TOKENS) -> int:
    return _quail_native.pages(tokens, page_tokens)


def execution_pages(chunk_tokens: int, page_tokens: int = PAGE_TOKENS) -> int:
    return _quail_native.execution_pages(chunk_tokens, page_tokens)


def chunk_budget(model: ModelSpec, device: DeviceSpec) -> int:
    return budgets_of(model, device).chunk_budget()


def kernel_index_cap(model: ModelSpec) -> int:
    return budgets_of(model).kernel_index_cap()


def arena_pages(model: ModelSpec, device: DeviceSpec,
                chunk_tokens: int | None = None,
                mean_document_tokens: float | None = None,
                writes_answers: bool = True) -> tuple[int, int]:
    return budgets_of(model, device).arena_pages(
        chunk_tokens, mean_document_tokens, writes_answers)


def arena_tokens(model: ModelSpec, device: DeviceSpec,
                 chunk_tokens: int | None = None,
                 mean_document_tokens: float | None = None,
                 writes_answers: bool = True) -> int:
    return budgets_of(model, device).arena_tokens(
        chunk_tokens, mean_document_tokens, writes_answers)


def arena_bytes(model: ModelSpec, device: DeviceSpec, chunk_tokens: int,
                writes_answers: bool = True) -> float:
    return budgets_of(model, device).arena_bytes(chunk_tokens, writes_answers)


def hybrid_arena_pages(model: ModelSpec, device: DeviceSpec, chunk_tokens: int,
                       mean_document_tokens: float | None,
                       writes_answers: bool = True) -> int:
    return budgets_of(model, device).hybrid_arena_pages(
        chunk_tokens, mean_document_tokens, writes_answers)


def hybrid_pool_pages(model: ModelSpec, device: DeviceSpec, chunk_tokens: int,
                      writes_answers: bool = True) -> int:
    return budgets_of(model, device).hybrid_pool_pages(
        chunk_tokens, writes_answers)


def checkpoint_slots(model: ModelSpec, device: DeviceSpec, chunk_tokens: int,
                     kv_pages: int, writes_answers: bool = True) -> int:
    return budgets_of(model, device).checkpoint_slots(
        chunk_tokens, kv_pages, writes_answers)


def checkpoint_pages(model: ModelSpec, page_tokens: int = PAGE_TOKENS) -> float:
    return budgets_of(model).checkpoint_pages(page_tokens)


def checkpoint_pass_bytes(model: ModelSpec, questions: int, chunk_tokens: int) -> int:
    return budgets_of(model).checkpoint_pass_bytes(questions, chunk_tokens)


def checkpoint_memory_bytes(model: ModelSpec, chunk_tokens: int,
                            page_tokens: int = PAGE_TOKENS) -> float:
    return budgets_of(model).checkpoint_memory_bytes(chunk_tokens, page_tokens)


def chunk_memory_bytes(model: ModelSpec, chunk_tokens: int,
                       page_tokens: int = PAGE_TOKENS) -> float:
    return budgets_of(model).chunk_memory_bytes(chunk_tokens, page_tokens)


def chunk_memory_bound(model: ModelSpec, device: DeviceSpec) -> int:
    return budgets_of(model, device).chunk_memory_bound()


def copy_verification_workspace_bytes(model: ModelSpec, chunk_tokens: int) -> int:
    return budgets_of(model).copy_verification_workspace_bytes(chunk_tokens)


def minimum_weight_gpus(model: ModelSpec, device: DeviceSpec) -> int:
    return budgets_of(model, device).minimum_weight_gpus()


def sliding_kv_fits(model: ModelSpec, device: DeviceSpec,
                    chunk_tokens: int | None = None) -> bool:
    return budgets_of(model, device).sliding_kv_fits(chunk_tokens)


def graph_token_buckets(model: ModelSpec, device: DeviceSpec) -> tuple[int, ...]:
    return tuple(budgets_of(model).graph_token_buckets())


def graph_memory_bytes(model: ModelSpec, device: DeviceSpec) -> int:
    return budgets_of(model).graph_memory_bytes()


def compute_knee(model: ModelSpec, device: DeviceSpec) -> float:
    return budgets_of(model, device).compute_knee()


def tree_attention_allowed(model: ModelSpec) -> bool:
    return budgets_of(model).tree_attention_allowed()


def cheaper_attention_path(model: ModelSpec, device: DeviceSpec, *,
                           readers: float, reader_rows: float,
                           node_tokens: float) -> str:
    return budgets_of(model, device).cheaper_attention_path(
        readers, reader_rows, node_tokens)
