"""Decider planning, escaping, arena sizing, early stopping, and Locate batching."""

from types import SimpleNamespace

import pyarrow as pa
import pytest
from helpers.sessions import TOKENIZER, encoder

from quail import EngineConfig, Session
from quail.common import budgets
from quail.physical import AiClassify, AiExtract, AiFilter, AiScore
from quail.physical.plan import Refusal
from quail.specs import DEVICES, MODELS

FLASH = "pplx-decider-flash-v1.3-bf16"
DECIDER_27B = "pplx-decider-v1.3-bf16"
DECIDER_FP8 = "pplx-decider-v1.3-fp8"


@pytest.mark.parametrize("model", [FLASH, DECIDER_27B, DECIDER_FP8])
def test_decider_plans_one_extraction_per_field_for_text_and_offsets(model):
    sql = """
        SELECT t.id,
               AI.EXTRACT(t.body, {'approval': 'Who approved?',
                                   'action': 'Which action?'}) AS evidence,
               AI.EXTRACT_SPAN(t.body, {'approval': 'Who approved?',
                                        'action': 'Which action?'}) AS offsets
        FROM traces t WHERE t.id < 3
    """
    traces = pa.table({"id": range(4), "body": ["Yes", "Yes", "No", "Skip"]})
    config = EngineConfig(model=model, device="h100-sxm")
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", traces, id_col="id")
        query = session.sql(sql)
        assert f"backend=quail, model={model}" in query.explain()
        stages = [n for n in query.plan().nodes if isinstance(n, AiExtract)]
        assert [n.spec.question for n in stages] == ["Who approved?", "Which action?"]
        assert all(n.backend == "quail" for n in stages)
        filtered = session.sql(
            "SELECT t.id FROM traces t "
            "WHERE AI_FILTER(PROMPT('Is {0} approved?', t.body))").plan()
        assert isinstance(filtered.nodes[-1], AiFilter)


@pytest.mark.parametrize("mode", [None, "native", "two_block"])
def test_decider_filters_before_answering_the_surviving_rows(mode):
    config = EngineConfig(model=FLASH, device="h100-sxm", decider_attention=mode)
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
        assert session.model.uses_kv_arena == (mode == "two_block")
        assert all(n.document_head == stages[0].document_head for n in stages)
        assert not stages[1].spec.label_token_ids
        assert f"Decider {mode or 'native'}" in query.explain()


@pytest.mark.parametrize("model,mode", [
    ("qwen3-4b-fp8", "native"), (FLASH, "isolated"),
])
def test_decider_attention_rejects_an_incompatible_model_or_mode(model, mode):
    config = EngineConfig(model=model, device="b200", decider_attention=mode)
    with pytest.raises(ValueError, match="decider_attention"):
        Session(config, tokenizer=TOKENIZER)


def test_decider_escapes_control_tokens_without_rewriting_plain_angle_brackets():
    from quail.backends.quail.executor.locate import escape_decider_text

    config = EngineConfig(model=DECIDER_27B, device="b200")
    body = "a < b and <|> and <|fim_middle|> and <tts_end>"
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({"body": [body, "plain < html >"]}))
        query = session.sql("""
            SELECT t.body FROM traces t
            WHERE AI.IF(PROMPT('Approve <|fim_suffix|>? {0}', t.body))
        """)
        scan = next(iter(query.token_inputs().values()))
        assert scan.column("body").to_pylist() == [body, "plain < html >"]
        decoded = encoder().decode(scan.tokens.arrow_array[0].as_py()).decode()
        expected = "a < b and <|> and ＜|fim_middle|＞ and ＜tts_end＞"
        assert decoded == expected
        assert escape_decider_text(body) == expected
        assert escape_decider_text("plain < html >") == "plain < html >"
        question = query.plan().nodes[-1].question_token_ids
        assert encoder().decode(question).decode() == (
            "Question:\nApprove ＜|fim_suffix|＞?\nOptions:\n"
            "A: No / false\nB: Yes / true<|fim_suffix|>")


@pytest.mark.parametrize("mode", ["native", "two_block"])
def test_decider_keeps_each_filter_separate_and_groups_independent_columns(mode):
    config = EngineConfig(model=DECIDER_27B, device="b200", decider_attention=mode)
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
    config = EngineConfig(model=DECIDER_FP8, device="b200", decider_attention=mode)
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


def test_decider_native_allocates_minimal_kv_pages_while_two_block_allocates_arena():
    from dataclasses import replace

    device = DEVICES["h100-sxm"]
    native = MODELS[DECIDER_27B]
    two_block = replace(native, decider_attention="two_block")
    native_chunk = budgets.chunk_budget(native, device)
    two_block_chunk = budgets.chunk_budget(two_block, device)
    assert native_chunk >= two_block_chunk
    native_pages, _ = budgets.arena_pages(native, device, native_chunk)
    two_block_pages, _ = budgets.arena_pages(two_block, device, two_block_chunk)
    assert native_pages == 1
    assert two_block_pages > 100
    assert budgets.checkpoint_slots(
        native, device, native_chunk, native_pages, False) >= 1


def test_decider_refuses_oversized_locate_document_at_plan_time():
    config = EngineConfig(model=FLASH, device="h100-sxm")
    huge = "word " * 35000
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({"body": [huge]}))
        planned = session.sql(
            "SELECT AI.EXTRACT(t.body, {'q': 'Find the keyword.'}) AS ev "
            "FROM traces t").plan()
        assert isinstance(planned, Refusal)
        assert planned.constraint == "bidirectional_document_exceeds_chunk"


def test_decider_splits_locate_fields_when_combined_tokens_exceed_chunk():
    config = EngineConfig(model=FLASH, device="h100-sxm")
    long_doc = "a b " * 14000
    long_q = "Find the exact span in this trace " * 200
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({"body": [long_doc]}))
        planned = session.sql(f"""
            SELECT AI.EXTRACT(t.body, {{
                'a': '{long_q} 1?',
                'b': '{long_q} 2?',
                'c': '{long_q} 3?'
            }}) AS ev FROM traces t
        """).plan()
        extracts = [n for n in planned.nodes if isinstance(n, AiExtract)]
        assert len(extracts) == 3
        assert len({n.pass_group for n in extracts}) > 1


def test_two_block_groups_follow_ups_even_when_document_is_near_chunk_budget():
    config = EngineConfig(model=FLASH, device="h100-sxm",
                          decider_attention="two_block")
    long_doc = "a b " * 16150
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({"body": [long_doc]}))
        planned = session.sql("""
            SELECT AI.SCORE(PROMPT('First question? {0}', t.body)) AS first,
                   AI.SCORE(PROMPT('Second question? {0}', t.body)) AS second
            FROM traces t WHERE AI.IF(PROMPT('Keep? {0}', t.body))
        """).plan()
        scores = [n for n in planned.nodes if isinstance(n, AiScore)]
        assert len(scores) == 2
        assert scores[0].pass_group == scores[1].pass_group


def test_decider_group_stops_early_on_limit_and_stop_groups():
    torch = pytest.importorskip("torch")
    from helpers.kv_checker import Setup, make_arena

    from quail.backends.quail.executor.decider import DeciderGroup

    arena = make_arena(Setup("unified", pages=1, state_slots=2))
    seen_batches = []

    class _FakePipeline:
        engine = SimpleNamespace(torch=torch)

        def forward_chunk(self, chunk):
            seen_batches.append(len(chunk.layout))
            rows = len(chunk.final_indices)
            return torch.arange(rows, dtype=torch.float32).unsqueeze(-1)

    class _FakeHead:
        def logits(self, hidden, width):
            out = torch.zeros(len(hidden), width, dtype=torch.float32)
            out[:, 1] = 2.0
            return out

    loaded = SimpleNamespace(arena=arena, pipeline=_FakePipeline(),
                             decision_head=_FakeHead())
    state = SimpleNamespace(loaded_model=loaded, chunk_tokens=8)
    group = object.__new__(DeciderGroup)
    group.state = state
    group.questions = [SimpleNamespace(kind="yes_no", state_tail=(), tokens=(10, 11))]
    group.suffixes = [(10, 11)]
    group.widths = [2]
    group.yes_no_indices = [0]

    prefixes = [[1, 2, 3, 4]] * 6
    answers = group.ask(prefixes, limit=2)
    assert len(answers.positions) == 2
    assert len(seen_batches) == 2
    assert arena.free_pages == arena.num_pages


def test_locate_fused_batch_head_matches_per_document_score_and_deduplicates():
    torch = pytest.importorskip("torch")

    from quail.backends.quail.executor.locate import Document, Locate, _deduplicated

    torch.manual_seed(0)
    hidden_dim, width = 16, 8
    head = object.__new__(Locate)
    head.width = width
    head.scale = width ** 0.5
    head.limit = 16
    head.proposals = 4
    head.threshold = 0.5
    head.cutoff_bias = 0.0
    head.weights = {
        "ts.weight": torch.randn(width, hidden_dim),
        "ts.bias": torch.randn(width),
        "te.weight": torch.randn(width, hidden_dim),
        "te.bias": torch.randn(width),
        "qs.weight": torch.randn(width, hidden_dim),
        "qs.bias": torch.randn(width),
        "qe.weight": torch.randn(width, hidden_dim),
        "qe.bias": torch.randn(width),
        "qp.weight": torch.randn(width, hidden_dim),
        "qp.bias": torch.randn(width),
        "thresholds.weight": torch.randn(3, hidden_dim),
        "thresholds.bias": torch.randn(3),
        "start_bias": torch.randn(1),
        "end_bias": torch.randn(1),
        "width_bias.weight": torch.randn(32, 1),
    }
    w = head.weights
    head.token_weight = torch.cat((w["ts.weight"], w["te.weight"]), dim=0)
    head.token_bias = torch.cat((w["ts.bias"], w["te.bias"]), dim=0)
    head.query_weight = torch.cat(
        (w["qs.weight"], w["qe.weight"], w["qp.weight"], w["thresholds.weight"]),
        dim=0)
    head.query_bias = torch.cat(
        (w["qs.bias"], w["qe.bias"], w["qp.bias"], w["thresholds.bias"]),
        dim=0)

    hidden = torch.randn(15, hidden_dim)
    labels = torch.randn(3, hidden_dim)
    batch = [
        Document(0, [1] * 5, [[2], [3]], "abcde", [0, 1, 2, 3],
                 [(0, 1)] * 4, (0, 1), (0, 2)),
        Document(1, [1] * 4, [[2]], "abcd", [0, 1, 2], [(0, 1)] * 3, (0,), (1,)),
    ]
    spans = [(("locate", 0), 0, 5, 7), (("locate", 1), 7, 11, 12)]
    batched = head.predict_batch(hidden, labels, batch, spans)
    expected = torch.cat((
        head.predict(batch[0].states(hidden, 0), labels[0:2]),
        head.predict(batch[1].states(hidden, 7), labels[2:3]),
    ))
    assert torch.equal(batched, expected)
    deduped = _deduplicated([(0, "same", (0,)), (1, "other", (0,)), (2, "same", (0,))])
    assert deduped == [((0, 2), "same", (0,)), ((1,), "other", (0,))]


def test_decider_orders_score_condition_before_later_classification():
    config = EngineConfig(model=FLASH, device="h100-sxm")
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({"body": ["Approved", "No"]}))
        query = session.sql("""
            SELECT AI.CLASSIFY(PROMPT('Action? {0}', t.body),
                               ['cancel', 'change']) AS category
            FROM traces t
            WHERE AI.SCORE(PROMPT('Confidence? {0}', t.body)) > 0.7
        """)
        nodes = query.plan().nodes
        score_index = next(i for i, n in enumerate(nodes) if isinstance(n, AiScore))
        classify_index = next(
            i for i, n in enumerate(nodes) if isinstance(n, AiClassify))
        condition_index = next(
            i for i, n in enumerate(nodes) if type(n).__name__ == "Filter")
        assert score_index < condition_index < classify_index


def test_decider_locate_explain_shows_span_readout():
    config = EngineConfig(model=FLASH, device="h100-sxm")
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({"body": ["User: Go ahead."]}))
        query = session.sql("""
            SELECT AI.EXTRACT(t.body, {'reply': 'What did the user say?'}) AS quote
            FROM traces t
        """)
        assert "Locate span readout (up to 128 tokens)" in query.explain()
        extract = next(n for n in query.plan().nodes if isinstance(n, AiExtract))
        assert extract.spec.max_answer_tokens == 128


def test_decider_native_warmup_runs_unpaged_passes_without_kv_arena():
    torch = pytest.importorskip("torch")
    from helpers.kv_checker import Setup, make_arena

    from quail.backends.quail.executor.warmup import _forward_warm

    seen_questions = []
    arena = make_arena(Setup("unified", pages=1, state_slots=2))

    class _FakePipeline:
        spec = MODELS[FLASH]
        engine = SimpleNamespace(torch=torch, fa_version=3)

        def convolutions(self):
            return ()

        def forward_chunk(self, chunk):
            seen_questions.append(chunk.layout[0][1])
            return torch.zeros((len(chunk.final_indices), 8))

    _forward_warm(torch, arena, _FakePipeline(), None, 256, join_chunk=True)
    assert seen_questions == [1, 2]
    assert arena.free_pages == 1


def test_decider_windowed_limit_merges_filter_answers_and_stops_early():
    torch = pytest.importorskip("torch")
    from helpers.kv_checker import Setup, make_arena

    from quail.backends.quail.executor.pipeline import SetChain
    from quail.execution.rows import Rows
    from quail.execution.runner import ExecutionContext

    config = EngineConfig(model=FLASH, device="h100-sxm")
    total = 40
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register(
            "traces", pa.table({"body": [f"row {i}" for i in range(total)]}))
        planned = session.sql("""
            SELECT AI.CLASSIFY(PROMPT('Action? {0}', t.body),
                               ['cancel', 'change']) AS category
            FROM traces t
            WHERE AI.IF(PROMPT('Keep? {0}', t.body))
            LIMIT 2
        """).plan()
    nodes = [n for n in planned.nodes if isinstance(n, (AiFilter, AiClassify))]
    assert len(nodes) == 2

    arena = make_arena(Setup("unified", pages=1, state_slots=2))
    evaluated = []

    class _FakePipeline:
        engine = SimpleNamespace(torch=torch)

        def forward_chunk(self, chunk):
            evaluated.append(len(chunk.layout))
            return torch.zeros((len(chunk.final_indices), 8), dtype=torch.float32)

    class _FakeHead:
        def logits(self, hidden, width):
            out = torch.zeros(len(hidden), width, dtype=torch.float32)
            out[:, 1] = 2.0
            return out

    loaded = SimpleNamespace(
        arena=arena, pipeline=_FakePipeline(), decision_head=_FakeHead(),
        model_spec=MODELS[FLASH])
    state = SimpleNamespace(loaded_model=loaded, chunk_tokens=65536)
    ids = pa.array(list(range(total)), type=pa.int32())
    rows = Rows({"t": ids})
    inputs = {nodes[0].node_id: {nodes[0].inputs[0].name: rows}}
    context = ExecutionContext({}, state={
        "documents": {"t": [[1, 2, 3]] * total},
        "filter_limit": 2,
    })
    results = SetChain(state, nodes, inputs, context).execute()
    filter_result = results[nodes[0].node_id]
    assert isinstance(filter_result.outputs["filter_answers:t"], pa.Table)
    assert len(results[nodes[1].node_id].outputs["rows:t"]) == 2
    assert sum(evaluated) < total * 2


def test_decider_locate_split_pass_groups_read_lead_inputs():
    torch = pytest.importorskip("torch")
    from helpers.kv_checker import Setup, make_arena

    from quail.backends.quail.executor.locate import Document, execute_locate
    from quail.execution.rows import Rows
    from quail.execution.runner import ExecutionContext

    config = EngineConfig(model=FLASH, device="h100-sxm")
    long_document = "a b " * 14000
    long_question = "Find the exact span in the trace " * 200
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({"body": [long_document, long_document]}))
        planned = session.sql(f"""
            SELECT AI.EXTRACT(t.body, {{
                'a': '{long_question} 1?',
                'b': '{long_question} 2?',
                'c': '{long_question} 3?'
            }}) AS ev FROM traces t
        """).plan()
    extracts = [n for n in planned.nodes if isinstance(n, AiExtract)]
    assert len({n.pass_group for n in extracts}) > 1

    arena = make_arena(Setup("unified", pages=1, state_slots=2))

    class _FakeLocatePipeline:
        engine = SimpleNamespace(torch=torch)

        def forward_chunk(self, chunk):
            return torch.zeros((chunk.tokens, 4), dtype=torch.float32)

    class _FakeLocate:
        pipeline = _FakeLocatePipeline()

        def question(self, text):
            return [10, 11]

        def documents(self, items, prefix, questions):
            for rows, text, fields in items:
                yield Document(
                    rows[0], [1, 2, 3, 4], [questions[i] for i in fields],
                    text, [0, 1], [(0, 4), (5, len(text))], fields, rows)

        def predict_batch(self, hidden, labels, batch, spans):
            return torch.tensor([[0, 0]] * len(labels), dtype=torch.int64)

    locate_head = _FakeLocate()
    loaded = SimpleNamespace(
        arena=arena, pipeline=locate_head.pipeline,
        model=SimpleNamespace(locate=locate_head),
        model_spec=MODELS[FLASH])
    state = SimpleNamespace(loaded_model=loaded, chunk_tokens=65536)
    ids = pa.array([0, 1], type=pa.int32())
    inputs = {extracts[0].node_id: {extracts[0].inputs[0].name: Rows({"t": ids})}}
    context = ExecutionContext({}, state={
        "texts": {"t": pa.array(["Alex Monday", "Jordan Tuesday"])},
    })
    results = execute_locate(state, extracts, inputs, context)
    assert set(results) == {node.node_id for node in extracts}
    for node in extracts:
        column = results[node.node_id].outputs["rows:t"].column(node.spec.name)
        assert column.to_pylist() == ["Alex", "Jord"]


def test_decider_classify_beyond_26_labels_keeps_sequential_codes():
    config = EngineConfig(model=FLASH, device="h100-sxm")
    labels = [f"label_{i}" for i in range(30)]
    label_sql = ", ".join(f"'{label}'" for label in labels)
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({"body": ["sample text"]}))
        planned = session.sql(f"""
            SELECT AI.CLASSIFY(PROMPT('Pick? {{0}}', t.body), [{label_sql}]) AS category
            FROM traces t
        """).plan()
    classify = next(n for n in planned.nodes if isinstance(n, AiClassify))
    tail = encoder().decode(classify.spec.prompt_token_parts[1]).decode("utf-8")
    expected_codes = [chr(ord("A") + i) for i in range(26)] + ["AA", "AB", "AC", "AD"]
    for code, label in zip(expected_codes, labels, strict=True):
        assert f"\n{code}: {label}" in tail


def test_decider_two_block_preconditioned_node_does_not_mark_prefix_resident():
    config = EngineConfig(model=FLASH, device="h100-sxm",
                          decider_attention="two_block")
    long_document = "a b " * 15500
    question = "Find the score for the trace " * 60
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({
            "flag": [True, False],
            "body": [long_document, long_document],
        }))
        unconditional = session.sql(f"""
            SELECT AI.SCORE(PROMPT('{question} 1? {{0}}', t.body)) AS first,
                   AI.SCORE(PROMPT('{question} 2? {{0}}', t.body)) AS second
            FROM traces t WHERE AI.IF(PROMPT('Keep? {{0}}', t.body))
        """).plan()
        preconditioned = session.sql(f"""
            SELECT AI.SCORE(PROMPT('{question} 1? {{0}}', t.body)) AS first,
                   AI.SCORE(PROMPT('{question} 2? {{0}}', t.body)) AS second
            FROM traces t WHERE t.flag OR AI.IF(PROMPT('Keep? {{0}}', t.body))
        """).plan()
    uncond_scores = [n for n in unconditional.nodes if isinstance(n, AiScore)]
    cond_scores = [n for n in preconditioned.nodes if isinstance(n, AiScore)]
    assert uncond_scores[0].pass_group == uncond_scores[1].pass_group
    assert cond_scores[0].pass_group != cond_scores[1].pass_group


