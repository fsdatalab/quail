"""Clairic planning, refusal, and extraction deduplication tests."""

import numpy as np
import pyarrow as pa
import pytest
from helpers.sessions import TOKENIZER

from quail import EngineConfig, RefusalError, Session
from quail.common import budgets
from quail.physical import AiExtract
from quail.physical.plan import Refusal
from quail.specs import DEVICES, MODELS

CLAIRIC = "clairic-27b-bf16"


def test_clairic_plans_extraction_and_refuses_non_extraction_queries():
    sql = """
        SELECT t.id,
               AI.EXTRACT(t.body, {'approval': 'Who approved?',
                                   'action': 'Which action?'}) AS evidence,
               AI.EXTRACT_SPAN(t.body, {'approval': 'Who approved?',
                                        'action': 'Which action?'}) AS offsets
        FROM traces t WHERE t.id < 3
    """
    traces = pa.table({"id": range(4), "body": ["Yes", "Yes", "No", "Skip"]})
    config = EngineConfig(model=CLAIRIC, device="h100-sxm")
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", traces, id_col="id")
        query = session.sql(sql)
        explained = query.explain()
        assert f"backend=quail, model={CLAIRIC}" in explained
        assert "up to 256 answer tokens" in explained
        assert "shared prefix KV per field" in explained
        stages = [n for n in query.plan().nodes if isinstance(n, AiExtract)]
        assert [n.spec.question for n in stages] == ["Who approved?", "Which action?"]
        assert all(n.backend == "quail" for n in stages)
        assert all(n.spec.max_answer_tokens == 256 for n in stages)
        refused = session.sql(
            "SELECT t.id FROM traces t "
            "WHERE AI_FILTER(PROMPT('Is {0} approved?', t.body))").plan()
        assert isinstance(refused, Refusal)
        assert refused.constraint == "unsupported_extractor_query"
        wrapped = session.sql(
            "SELECT CASE WHEN t.id > 0 THEN "
            "AI.CLASSIFY(PROMPT('Kind? {0}', t.body), ['a', 'b']) END AS kind "
            "FROM traces t").plan()
        assert isinstance(wrapped, Refusal)
        assert wrapped.constraint == "unsupported_extractor_query"


def test_clairic_sizes_kv_and_caps_gdn_slots_on_h100_and_b200():
    spec = MODELS[CLAIRIC]
    for device_name in ("h100-sxm", "b200"):
        device = DEVICES[device_name]
        chunk = budgets.chunk_budget(spec, device)
        full_pages, _ = budgets.arena_pages(spec, device, chunk, writes_answers=True)
        slots = budgets.checkpoint_slots(spec, device, chunk, full_pages,
                                         writes_answers=True)
        assert 17 <= slots <= 24
        max_capacity = chunk + 16 * (256 + device.page_tokens)
        assert full_pages * device.page_tokens <= max_capacity + device.page_tokens


def test_clairic_refuses_oversized_prompts_at_plan_time():
    spec = MODELS[CLAIRIC]
    chunk = budgets.chunk_budget(spec, DEVICES["h100-sxm"])
    near_limit = "a " * (chunk - 60)
    traces = pa.table({"body": [near_limit]})
    config = EngineConfig(model=CLAIRIC, device="h100-sxm")
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", traces)
        refused = session.sql("""
            SELECT AI.EXTRACT(t.body, {'reply': 'What did the user say?'}) AS quote
            FROM traces t
        """).plan()
        assert isinstance(refused, Refusal)
        assert refused.constraint == "clairic_document_exceeds_chunk"


def test_clairic_rejects_decider_attention_and_non_quail_backends():
    with pytest.raises(ValueError, match="decider_attention"):
        Session(EngineConfig(model=CLAIRIC, device="b200", decider_attention="native"),
                tokenizer=TOKENIZER)
    config = EngineConfig(model=CLAIRIC, device="h100-sxm", backend="stock_vllm")
    with pytest.raises(RefusalError):
        Session(config, tokenizer=TOKENIZER)


def test_clairic_deduplicates_and_guards_edge_cases():
    from types import SimpleNamespace

    from quail.backends.quail.executor.clairic import (
        DraftPolicy,
        Field,
        _deduplicated_fields,
        batches,
        source_span,
    )

    requested = [(0, "same", (0, 1)), (1, "other", (0,)), (2, "same", (0,))]
    grouped = _deduplicated_fields(requested)
    assert grouped == [
        ("same", ((0, (0, 2)), (1, (0,)))),
        ("other", ((0, (1,)),)),
    ]
    assert source_span("hello   world", "   ", "hello world") is None
    assert source_span("hello   world", "hello world", "hello world") == (0, 13)

    spec = SimpleNamespace(
        expected_answer_tokens=8, draft_policy="adaptive",
        draft_tokens=8, round_cost_per_token=0.01)
    policy = DraftPolicy([spec], knee_rows=0)
    field = Field(0, 0, "hello", "", [1] * 40, [1] * 40, 32, 32, ("hello",))
    zeros = policy.sizes([field], [4], [1], [4], room=0)
    assert np.array_equal(zeros, np.array([0], dtype=np.int64))

    arena = SimpleNamespace(
        num_state_slots=17, page_tokens=16, free_pages=1000,
        pages_needed=lambda tokens: (tokens + 15) // 16)
    state = SimpleNamespace(
        loaded_model=SimpleNamespace(arena=arena), chunk_tokens=8192)
    items = [
        Field(i, 0, f"doc {i}", "", [1] * 32 + [100 + i] * 8, [1] * 40,
              32, 32, (f"doc {i}",))
        for i in range(16)
    ]
    packed_batches = list(batches(state, items))
    assert [len(batch) for batch in packed_batches] == [16]
