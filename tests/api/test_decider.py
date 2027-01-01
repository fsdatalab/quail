"""Decider planning, escaping, budget splits, and executor regressions."""

from dataclasses import replace
from types import SimpleNamespace

import pyarrow as pa
import pytest
from helpers.sessions import TOKENIZER, encoder

from quail import EngineConfig, Session
from quail.common import budgets
from quail.physical import AiClassify, AiExtract, AiFilter, AiScore, Filter
from quail.physical.plan import Refusal
from quail.specs import DEVICES, MODELS

FLASH = "pplx-decider-flash-v1.3-bf16"
DECIDER_27B = "pplx-decider-v1.3-bf16"
DECIDER_FP8 = "pplx-decider-v1.3-fp8"


@pytest.mark.parametrize("mode", [None, "native", "two_block"])
def test_decider_plans_decisions_locate_and_budgets(mode):
    traces = pa.table({"id": range(2), "body": ["Approved", "No"]})
    config = EngineConfig(model=FLASH, device="h100-sxm", decider_attention=mode)
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("traces", traces, id_col="id")
        query = session.sql("""
            SELECT t.id,
                   AI.EXTRACT(t.body, {'name': 'Who approved?', 'day': 'Which day?'})
                       AS evidence,
                   AI.EXTRACT_SPAN(t.body, {'name': 'Who approved?',
                                            'day': 'Which day?'}) AS offsets,
                   AI.SCORE(PROMPT('Urgent? {0}', t.body)) AS urgent,
                   AI.CLASSIFY(PROMPT('Action? {0}', t.body),
                               ['cancel', 'change', 'other']) AS category
            FROM traces t
            WHERE AI.IF(PROMPT('Approved? {0}', t.body))
              AND AI.IF(PROMPT('Complete? {0}', t.body))
        """)
        explained = query.explain()
        nodes = [n for n in query.plan().nodes
                 if isinstance(n, (AiFilter, AiClassify, AiScore, AiExtract))]
        assert [n.pass_group for n in nodes] == [1, 2, 3, 3, 4, 4]
        assert f"Decider {mode or 'native'}" in explained
        assert "ai-extract:0 + ai-extract:1 (shared Locate pass)" in explained
        assert "Locate span readout (up to 128 tokens)" in explained
        assert session.model.reuses_kv == (mode == "two_block")
        assert session.model.uses_kv_arena == (mode == "two_block")
        assert all(n.spec.max_answer_tokens == 128 for n in nodes
                   if isinstance(n, AiExtract))

        ordered = session.sql("""
            SELECT AI.CLASSIFY(PROMPT('Action? {0}', t.body), ['cancel', 'change'])
            FROM traces t WHERE AI.SCORE(PROMPT('Confidence? {0}', t.body)) > 0.7
        """).plan().nodes
        kinds = [type(n).__name__ for n in ordered
                 if type(n).__name__ in ("AiScore", "Filter", "AiClassify")]
        assert kinds == ["AiScore", "Filter", "AiClassify"]

    if mode is None:
        labels = [f"label_{i}" for i in range(30)]
        label_sql = ", ".join(f"'{label}'" for label in labels)
        for model in (DECIDER_27B, DECIDER_FP8):
            with Session(EngineConfig(model=model, device="b200"),
                         tokenizer=TOKENIZER) as session:
                session.register("traces", traces, id_col="id")
                classify = next(n for n in session.sql(
                    f"SELECT AI.CLASSIFY(PROMPT('Pick? {{0}}', t.body), [{label_sql}]) "
                    "FROM traces t").plan().nodes if isinstance(n, AiClassify))
                tail = encoder().decode(classify.spec.prompt_token_parts[1]).decode()
                assert "\nZ: label_25\nAA: label_26\nAB: label_27" in tail

        device = DEVICES["h100-sxm"]
        native = MODELS[DECIDER_27B]
        two_block = replace(native, decider_attention="two_block")
        native_chunk = budgets.chunk_budget(native, device)
        two_block_chunk = budgets.chunk_budget(two_block, device)
        assert native_chunk >= two_block_chunk
        assert budgets.arena_pages(native, device, native_chunk)[0] == 1
        assert budgets.arena_pages(two_block, device, two_block_chunk)[0] > 100
        for bad_model, bad_mode in (("qwen3-4b-fp8", "native"), (FLASH, "isolated")):
            with pytest.raises(ValueError, match="decider_attention"):
                Session(EngineConfig(model=bad_model, device="b200",
                                     decider_attention=bad_mode), tokenizer=TOKENIZER)


def test_decider_escapes_control_tokens_without_rewriting_plain_angle_brackets():
    from quail.backends.quail.executor.locate import escape_decider_text

    body = "a < b and <|> and <|fim_middle|> and <tts_end>"
    expected = "a < b and <|> and ＜|fim_middle|＞ and ＜tts_end＞"
    with Session(EngineConfig(model=DECIDER_27B, device="b200"),
                 tokenizer=TOKENIZER) as session:
        session.register("traces", pa.table({"body": [body, "plain < html >"]}))
        query = session.sql("""
            SELECT t.body FROM traces t
            WHERE AI.IF(PROMPT('Approve <|fim_suffix|>? {0}', t.body))
        """)
        scan = next(iter(query.token_inputs().values()))
        assert encoder().decode(scan.tokens.arrow_array[0].as_py()).decode() == expected
        assert escape_decider_text(body) == expected
        assert escape_decider_text("plain < html >") == "plain < html >"
        question = query.plan().nodes[-1].question_token_ids
        assert encoder().decode(question).decode() == (
            "Question:\nApprove ＜|fim_suffix|＞?\nOptions:\n"
            "A: No / false\nB: Yes / true<|fim_suffix|>")


def test_decider_respects_chunk_budget_for_locate_and_two_block_preconditions():
    config = EngineConfig(model=FLASH, device="h100-sxm", decider_attention="two_block")
    long_document = "a b " * 15500
    question = "Find the score for the trace " * 60
    with Session(config, tokenizer=TOKENIZER) as session:
        session.register("huge", pa.table({"body": ["word " * 35000]}))
        refused = session.sql(
            "SELECT AI.EXTRACT(h.body, {'q': 'Find it.'}) FROM huge h").plan()
        assert isinstance(refused, Refusal)
        assert refused.constraint == "bidirectional_document_exceeds_chunk"

        session.register("traces", pa.table({
            "flag": [True, False], "body": [long_document, long_document],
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
    uncond = [n.pass_group for n in unconditional.nodes if isinstance(n, AiScore)]
    cond = [n.pass_group for n in preconditioned.nodes if isinstance(n, AiScore)]
    assert uncond[0] == uncond[1] and cond[0] != cond[1]


def test_decider_windowed_limit_merges_filter_answers_and_stops_early():
    torch = pytest.importorskip("torch")
    from helpers.kv_checker import Setup, make_arena

    from quail.backends.quail.executor.pipeline import SetChain
    from quail.execution.rows import Rows
    from quail.execution.runner import ExecutionContext

    total = 40
    with Session(EngineConfig(model=FLASH, device="h100-sxm"),
                 tokenizer=TOKENIZER) as session:
        session.register(
            "traces", pa.table({"body": [f"row {i}" for i in range(total)]}))
        planned = session.sql("""
            SELECT AI.CLASSIFY(PROMPT('Action? {0}', t.body),
                               ['cancel', 'change']) AS category
            FROM traces t WHERE AI.IF(PROMPT('Keep? {0}', t.body)) LIMIT 2
        """).plan()
    nodes = [n for n in planned.nodes if isinstance(n, (AiFilter, AiClassify))]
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
        arena=make_arena(Setup("unified", pages=1, state_slots=2)),
        pipeline=_FakePipeline(), decision_head=_FakeHead(),
        model_spec=MODELS[FLASH])
    state = SimpleNamespace(loaded_model=loaded, chunk_tokens=65536)
    rows = Rows({"t": pa.array(list(range(total)), type=pa.int32())})
    inputs = {nodes[0].node_id: {nodes[0].inputs[0].name: rows}}
    context = ExecutionContext({}, state={
        "documents": {"t": [[1, 2, 3]] * total}, "filter_limit": 2,
    })
    results = SetChain(state, nodes, inputs, context).execute()
    assert isinstance(results[nodes[0].node_id].outputs["filter_answers:t"], pa.Table)
    assert len(results[nodes[1].node_id].outputs["rows:t"]) == 2
    assert sum(evaluated) < total * 2


def test_decider_locate_split_pass_groups_read_lead_inputs():
    torch = pytest.importorskip("torch")
    from helpers.kv_checker import Setup, make_arena

    from quail.backends.quail.executor.locate import Document, execute_locate
    from quail.execution.rows import Rows
    from quail.execution.runner import ExecutionContext

    long_document = "a b " * 14000
    long_question = "Find the exact span in the trace " * 200
    with Session(EngineConfig(model=FLASH, device="h100-sxm"),
                 tokenizer=TOKENIZER) as session:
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
        arena=make_arena(Setup("unified", pages=1, state_slots=2)),
        pipeline=locate_head.pipeline, model=SimpleNamespace(locate=locate_head),
        model_spec=MODELS[FLASH])
    state = SimpleNamespace(loaded_model=loaded, chunk_tokens=65536)
    inputs = {extracts[0].node_id: {
        extracts[0].inputs[0].name: Rows({"t": pa.array([0, 1], type=pa.int32())}),
    }}
    context = ExecutionContext({}, state={
        "texts": {"t": pa.array(["Alex Monday", "Jordan Tuesday"])},
    })
    results = execute_locate(state, extracts, inputs, context)
    assert set(results) == {node.node_id for node in extracts}
    for node in extracts:
        column = results[node.node_id].outputs["rows:t"].column(node.spec.name)
        assert column.to_pylist() == ["Alex", "Jord"]


def test_decider_filters_a_classified_cte_column_in_a_set_chain():
    torch = pytest.importorskip("torch")
    from helpers.kv_checker import Setup, make_arena

    from quail.backends.quail.executor.pipeline import SetChain
    from quail.execution.rows import Rows
    from quail.execution.runner import ExecutionContext

    with Session(EngineConfig(model=FLASH, device="h100-sxm"),
                 tokenizer=TOKENIZER) as session:
        session.register(
            "docs",
            pa.table({"id": [1, 2, 3], "body": ["row 0", "row 1", "row 2"]}),
            id_col="id",
        )
        planned = session.sql("""
            WITH c AS (
                SELECT d.id,
                       AI.CLASSIFY(d.body, ['none', 'constructive', 'skipped'])
                           AS label
                FROM docs d
            )
            SELECT c.id, c.label FROM c WHERE c.label <> 'none'
        """).plan()
    nodes = [node for node in planned.nodes if isinstance(node, (AiClassify, Filter))]
    assert [type(node) for node in nodes] == [AiClassify, Filter]

    class _FakePipeline:
        engine = SimpleNamespace(torch=torch)

        def forward_chunk(self, chunk):
            return torch.zeros((len(chunk.final_indices), 8), dtype=torch.float32)

    class _FakeHead:
        def logits(self, hidden, width):
            scores = torch.zeros(len(hidden), width, dtype=torch.float32)
            for row, choice in enumerate((0, 1, 2)):
                scores[row, choice] = 5.0
            return scores

    loaded = SimpleNamespace(
        arena=make_arena(Setup("unified", pages=1, state_slots=2)),
        pipeline=_FakePipeline(),
        decision_head=_FakeHead(),
        model_spec=MODELS[FLASH],
    )
    state = SimpleNamespace(loaded_model=loaded, chunk_tokens=65536)
    rows = Rows({"d": pa.array([0, 1, 2], type=pa.int32())})
    inputs = {nodes[0].node_id: {nodes[0].inputs[0].name: rows}}
    context = ExecutionContext({}, state={"documents": {"d": [[1, 2], [3, 4], [5, 6]]}})
    results = SetChain(state, nodes, inputs, context).execute()
    filtered = results[nodes[1].node_id].outputs["rows:d"]
    assert filtered.ids["d"].to_pylist() == [1, 2]
    assert filtered.column("label").to_pylist() == ["constructive", "skipped"]


def test_decider_projects_a_single_ai_if_column_and_handles_negated_limit():
    torch = pytest.importorskip("torch")
    from helpers.kv_checker import Setup, make_arena

    from quail.backends.quail.executor.pipeline import SetChain
    from quail.execution.rows import Rows
    from quail.execution.runner import ExecutionContext

    commands = ["git status && rg -n hello src", "ls -la", "rg -n world tests"]
    with Session(EngineConfig(model=FLASH, device="h100-sxm"),
                 tokenizer=TOKENIZER) as session:
        session.register(
            "cmds",
            pa.table({"id": [0, 1, 2], "cmd": commands}),
            id_col="id",
        )
        direct_plan = session.sql("""
            SELECT d.cmd, AI.IF(PROMPT('Does this use rg? {0}', d.cmd)) AS is_search
            FROM cmds d
        """).plan()
        case_plan = session.sql("""
            SELECT d.cmd,
                   CASE WHEN AI.IF(PROMPT('Does this use rg? {0}', d.cmd))
                        THEN 'yes' ELSE 'no' END AS is_search
            FROM cmds d
        """).plan()
        negated_plan = session.sql("""
            SELECT d.id FROM cmds d
            WHERE NOT AI.IF(PROMPT('Does this use rg? {0}', d.cmd))
            LIMIT 1
        """).plan()

    truth = [True, False, False]

    def run_single(plan, *, filter_limit=None):
        nodes = [node for node in plan.nodes if isinstance(node, AiFilter)]
        assert len(nodes) == 1
        evaluated = []

        class _FakePipeline:
            engine = SimpleNamespace(torch=torch)

            def forward_chunk(self, chunk):
                rows_in_chunk = [int(key[1]) for key, _ in chunk.layout]
                evaluated.extend(rows_in_chunk)
                return torch.tensor(
                    [[float(row)] for row in rows_in_chunk], dtype=torch.float32)

        class _FakeHead:
            def logits(self, hidden, width):
                scores = torch.zeros(len(hidden), width, dtype=torch.float32)
                for index, row in enumerate(hidden[:, 0].tolist()):
                    scores[index, 1 if truth[int(row)] else 0] = 3.0
                return scores

        loaded = SimpleNamespace(
            arena=make_arena(Setup("unified", pages=1, state_slots=2)),
            pipeline=_FakePipeline(),
            decision_head=_FakeHead(),
            model_spec=MODELS[FLASH],
        )
        state = SimpleNamespace(loaded_model=loaded, chunk_tokens=65536)
        rows = Rows({"d": pa.array([0, 1, 2], type=pa.int32())})
        inputs = {nodes[0].node_id: {nodes[0].inputs[0].name: rows}}
        context_state = {"documents": {"d": [[1, 2], [3, 4], [5, 6]]}}
        if filter_limit is not None:
            context_state["filter_limit"] = filter_limit
        context = ExecutionContext({}, state=context_state)
        result = SetChain(state, nodes, inputs, context).execute()[nodes[0].node_id]
        return nodes[0], result, evaluated

    node, result, _ = run_single(direct_plan)
    output_rows = result.outputs["rows:d"]
    assert node.answer == "is_search"
    assert output_rows.ids["d"].to_pylist() == [0, 1, 2]
    assert output_rows.column("is_search").to_pylist() == [True, False, False]
    assert result.metrics.output_rows == 3

    node, result, _ = run_single(case_plan)
    output_rows = result.outputs["rows:d"]
    assert output_rows.ids["d"].to_pylist() == [0, 1, 2]
    assert output_rows.column(node.answer).to_pylist() == [True, False, False]

    node, result, evaluated = run_single(direct_plan, filter_limit=2)
    output_rows = result.outputs["rows:d"]
    assert evaluated == [0, 1]
    assert output_rows.ids["d"].to_pylist() == [0, 1]
    assert output_rows.column("is_search").to_pylist() == [True, False]

    node, result, _ = run_single(negated_plan, filter_limit=1)
    output_rows = result.outputs["rows:d"]
    assert node.negated is True
    assert output_rows.ids["d"].to_pylist() == [1]
    assert result.outputs["filter_answers:d"].num_rows == 2
