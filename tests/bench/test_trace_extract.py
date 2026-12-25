"""Trace extraction and blinded review."""

import pyarrow as pa
import pytest
from helpers.sessions import TOKENIZER, encoder
from helpers.transcript import Transcripts, assert_transcript

from experiments.cells.trace_extract import (
    NATIVE,
    answer_text,
    extract_expression,
    extract_sql,
)
from experiments.trace_review import blind, judgments, score
from quail import EngineConfig, Session
from quail.physical import AiClassify, AiExtract, AiFilter, AiScore
from quail.physical.plan import Refusal


def test_a_trace_question_returns_the_evidence_or_no_span():
    table = pa.table({"id": ["a", "b"], "body": ["User: Go ahead.", "Tool: error"]})
    questions = {"approved": "What is the user's confirmation?"}
    sql = extract_sql("traces", "EXTRACT_SPAN", questions)

    def answer(kind, prompt, rows):
        return "Go ahead." if rows == ("a",) else None

    with Transcripts({"traces": table}, answer) as runs:
        assert_transcript(runs.query(sql), """\
--- SELECT t.id, AI.EXTRACT_SPAN(t.body, {'approved': 'What is the user''s
    confirmation?'}) evidence FROM traces t ---
plan
  evidence = ai_extract(t.body, named_struct('approved', 'What is the user's
      confirmation?'))
asked 2 of 2
  '?': a 'Go ahead.', b NULL
rows 2
  a, {'approved': {'start': 6, 'end': 15}}
  b, {'approved': None}
""")


def test_one_judgment_scores_every_method_returning_the_same_quote():
    document = "→ First. Second."
    text = answer_text(document, {"start": 9, "end": 16})
    assert text == "Second."
    with pytest.raises(ValueError, match="outside"):
        answer_text(document, {"start": 9, "end": 17})
    methods = ("missing", "first", "second")
    inputs = {"test": {"questions": {"q": "Which?"}, "documents": {"id": document}}}
    outputs = {("test", m): {"answers": {"id": {"q": text if i else None}}}
               for i, m in enumerate(methods)}
    cases = list(blind(inputs, outputs, methods))
    case, key = cases[0]
    assert len(case["choices"]) == 2
    label = f"q 0 {key[methods[1]][0]}"
    results = score(judgments(cases, label))["q"]
    assert [results[m]["correct"] for m in methods] == [0, 1, 1]
    assert results[methods[1]]["correct_quotes"] == 1
    assert results[methods[0]]["quotes"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        score(judgments(cases, f"{label}\n{label}"))
    with pytest.raises(ValueError, match="null"):
        score(judgments(cases, "q 0 AB"))
    with pytest.raises(ValueError, match="Missing"):
        score(judgments(cases, ""))


def test_an_invalid_response_never_counts_as_a_correct_abstention():
    inputs = {"test": {"questions": {"q": "Which?"}, "documents": {"id": "No."}}}
    native = tuple(NATIVE.values())
    outputs = {("test", m): {"answers": {"id": {"q": None}}} for m in native}
    outputs["test", NATIVE["quail-clairic"]]["invalid"] = {"id": {"q": "incomplete"}}
    results = score(judgments(blind(inputs, outputs, native), "q 0 A"))["q"]
    assert results[NATIVE["quail-clairic"]]["correct"] == 0
    assert results[NATIVE["quail-decider"]]["correct"] == 1


@pytest.mark.parametrize("method", ["quail-decider", "quail-decider-27b",
                                    "quail-decider-fp8", "quail-clairic"])
def test_quail_plans_one_extraction_per_field_for_text_and_offsets(method):
    model = NATIVE[method]
    questions = {"approval": "Who approved?", "action": "Which action?"}
    text = extract_expression("EXTRACT", questions)
    span = extract_expression("EXTRACT_SPAN", questions)
    sql = f"SELECT t.id, {text} evidence, {span} offsets FROM traces t WHERE t.id < 3"
    traces = pa.table({"id": range(4), "body": ["Yes", "Yes", "No", "Skip"]})
    config = EngineConfig(model=model, device="h100-sxm")
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", traces, id_col="id")
        query = session.sql(sql)
        assert f"backend=quail, model={model}" in query.explain()
        stages = [n for n in query.plan().nodes if isinstance(n, AiExtract)]
        assert [n.spec.question for n in stages] == list(questions.values())
        assert all(n.backend == "quail" for n in stages)
        refused = session.sql(
            "SELECT t.id FROM traces t "
            "WHERE AI_FILTER(PROMPT('Is {0} approved?', t.body))").plan()
        if method == "quail-clairic":
            assert isinstance(refused, Refusal)
            assert refused.constraint == "unsupported_extractor_query"
        else:
            assert isinstance(refused.nodes[-1], AiFilter)


@pytest.mark.parametrize("mode", [None, "native", "two_block"])
def test_decider_filters_before_answering_the_surviving_rows(mode):
    config = EngineConfig(model=NATIVE["quail-decider"], device="h100-sxm",
                          decider_attention=mode)
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({"body": ["Approved", "No"]}))
        query = session.sql("""
            SELECT AI.CLASSIFY(PROMPT('Action? {0}', t.body),
                               ['cancel', 'change', 'other']) AS category,
                   AI.SCORE(PROMPT('Payment required? {0}', t.body)) AS payment
            FROM traces t WHERE AI.IF(PROMPT('Approval? {0}', t.body))
        """)
        stages = [n for n in query.plan().nodes
                  if isinstance(n, (AiFilter, AiClassify, AiScore))]
        assert [type(n) for n in stages] == [AiFilter, AiClassify, AiScore]
        assert [n.pass_group for n in stages] == [1, 2, 2]
        assert "ai_filter:t -> ai-classify:0 + ai-score:0" in query.explain()
        assert session.model.reuses_kv == (mode == "two_block")
        assert all(n.document_head == stages[0].document_head for n in stages)
        assert not stages[1].spec.label_token_ids
        assert f"Decider {mode or 'native'}" in query.explain()


@pytest.mark.parametrize("method,mode", [
    ("quail-clairic", "native"), ("quail-decider", "isolated"),
])
def test_decider_attention_rejects_an_incompatible_model_or_mode(method, mode):
    config = EngineConfig(model=NATIVE[method], device="b200", decider_attention=mode)
    with pytest.raises(ValueError, match="decider_attention"):
        Session(config, tokenizer=TOKENIZER)


def test_decider_escapes_control_tokens_and_places_one_marker_after_the_options():
    config = EngineConfig(model=NATIVE["quail-decider-27b"], device="b200")
    body = "hi <|fim_middle|>"
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({"body": [body]}))
        query = session.sql("""
            SELECT t.body FROM traces t
            WHERE AI.IF(PROMPT('Approve <|fim_suffix|>? {0}', t.body))
        """)
        scan = next(iter(query.token_inputs().values()))
        assert scan.column("body").to_pylist() == [body]
        assert encoder().decode(scan.tokens.arrow_array[0].as_py()).decode() == (
            "hi ＜|fim_middle|＞")
        question = query.plan().nodes[-1].question_token_ids
        assert encoder().decode(question).decode() == (
            "Question:\nApprove ＜|fim_suffix|＞?\nOptions:\n"
            "A: No / false\nB: Yes / true<|fim_suffix|>")


@pytest.mark.parametrize("mode", ["native", "two_block"])
def test_decider_keeps_each_filter_separate_and_groups_independent_columns(mode):
    config = EngineConfig(model=NATIVE["quail-decider-27b"], device="b200",
                          decider_attention=mode)
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({"body": ["Approved", "No"]}))
        query = session.sql("""
            SELECT AI.SCORE(PROMPT('Urgent? {0}', t.body)) AS urgent,
                   AI.CLASSIFY(PROMPT('Action? {0}', t.body),
                               ['cancel', 'change', 'other']) AS category,
                   AI.SCORE(PROMPT('Paid? {0}', t.body)) AS paid
            FROM traces t WHERE AI.IF(PROMPT('Approved? {0}', t.body))
                            AND AI.IF(PROMPT('Complete? {0}', t.body))
        """)
        nodes = [n for n in query.plan().nodes
                 if isinstance(n, (AiFilter, AiClassify, AiScore))]
        assert [n for n in nodes if isinstance(n, AiFilter)] == nodes[:2]
        assert [n.pass_group for n in nodes] == [1, 2, 3, 3, 3]


@pytest.mark.parametrize("mode", ["native", "two_block"])
def test_decider_groups_locate_fields_separately_from_decision_columns(mode):
    config = EngineConfig(model=NATIVE["quail-decider-fp8"], device="b200",
                          decider_attention=mode)
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({"body": ["Approved", "No"]}))
        query = session.sql("""
            SELECT AI.EXTRACT(t.body, {'name': 'Who approved?', 'day': 'Which day?'})
                       AS evidence,
                   AI.SCORE(PROMPT('Urgent? {0}', t.body)) AS urgent,
                   AI.CLASSIFY(PROMPT('Action? {0}', t.body),
                               ['cancel', 'change', 'other']) AS category
            FROM traces t WHERE AI.IF(PROMPT('Approved? {0}', t.body))
        """)
        nodes = [n for n in query.plan().nodes
                 if isinstance(n, (AiFilter, AiClassify, AiScore, AiExtract))]
        assert [n.pass_group for n in nodes] == [1, 2, 2, 3, 3]
        assert "ai-extract:0 + ai-extract:1 (shared Locate pass)" in query.explain()
