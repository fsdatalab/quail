"""Clairic planning, budget sizing, and refusal tests."""

import pyarrow as pa
import pytest
from helpers.sessions import TOKENIZER

from quail import EngineConfig, RefusalError, Session
from quail.common import budgets
from quail.physical import AiExtract
from quail.physical.plan import Refusal
from quail.specs import DEVICES, MODELS

CLAIRIC = "clairic-27b-bf16"


def test_clairic_plans_extraction_budgets_and_refusals():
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

    chunk = budgets.chunk_budget(spec, DEVICES["h100-sxm"])
    traces = pa.table({"id": range(4), "body": ["Yes", "Yes", "No", "Skip"]})
    with Session(EngineConfig(model=CLAIRIC, device="h100-sxm"),
                 tokenizer=TOKENIZER) as session:
        session.register("traces", traces, id_col="id")
        query = session.sql("""
            SELECT t.id,
                   AI.EXTRACT(t.body, {'approval': 'Who approved?',
                                       'action': 'Which action?'}) AS evidence,
                   AI.EXTRACT_SPAN(t.body, {'approval': 'Who approved?',
                                            'action': 'Which action?'}) AS offsets
            FROM traces t WHERE t.id < 3
        """)
        explained = query.explain()
        assert f"backend=quail, model={CLAIRIC}" in explained
        assert "up to 256 answer tokens" in explained
        assert "shared prefix KV per field" in explained
        stages = [n for n in query.plan().nodes if isinstance(n, AiExtract)]
        assert [n.spec.question for n in stages] == ["Who approved?", "Which action?"]
        assert all(n.spec.max_answer_tokens == 256 for n in stages)

        for unsupported in (
            "SELECT t.id FROM traces t WHERE AI_FILTER(PROMPT('Ok? {0}', t.body))",
            "SELECT CASE WHEN t.id > 0 THEN "
            "AI.CLASSIFY(PROMPT('Kind? {0}', t.body), ['a', 'b']) END FROM traces t",
        ):
            refused = session.sql(unsupported).plan()
            assert isinstance(refused, Refusal)
            assert refused.constraint == "unsupported_extractor_query"

        session.register("huge", pa.table({"body": ["a " * (chunk - 60)]}))
        oversized = session.sql(
            "SELECT AI.EXTRACT(h.body, {'reply': 'What did the user say?'}) FROM huge h"
        ).plan()
        assert isinstance(oversized, Refusal)
        assert oversized.constraint == "clairic_document_exceeds_chunk"

    with pytest.raises(ValueError, match="decider_attention"):
        Session(EngineConfig(model=CLAIRIC, device="b200", decider_attention="native"),
                tokenizer=TOKENIZER)
    with pytest.raises(RefusalError):
        Session(EngineConfig(model=CLAIRIC, device="h100-sxm", backend="stock_vllm"),
                tokenizer=TOKENIZER)
