"""AI.SCORE parsing, planning, execution, and score semantics.

The transcript test holds its expected transcript: the plan's AI
operators, the questions the model answered, and the rows
(helpers/transcript.py).
"""


import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers.oracle import Oracle, finish
from helpers.planning import compile_sql, read_operators
from helpers.sessions import CONFIG, TOKENIZER
from helpers.transcript import Transcripts, assert_transcript

import quail
from quail.api.config import EngineConfig
from quail.backends.quail.executor.operators.score import candidate_rows, scored_result
from quail.catalog import Catalog, DocumentProvider
from quail.common.pairs import NULL_DOCUMENT, columns_key
from quail.execution.precondition import preconditioned
from quail.execution.rows import Rows
from quail.execution.runner import ExecutionContext
from quail.physical import AiScore, Filter, PortRef, ScoreSpec, input_ports

PROJECTION_SQL = (
    "SELECT d.id, "
    "AI.SCORE(PROMPT('Requests a refund: {0}', d.body)) AS score "
    "FROM documents d"
)


QUERY_TEXTS = [
    ("Does {0} ask for a refund?", "Does this document ask for a refund?"),
    ("Is {0} a refund request? Does {0} ask for money?",
     "Is this document a refund request? Does this document ask for money?"),
    ("Refund request?\n\n{0}", "Refund request?"),
    ("{0}\n\nRefund request?", "Refund request?"),
]


def _tokens(text):
    return text.split()


def _provider(path, columns, *, id_col):
    pq.write_table(pa.table(columns), path)
    return DocumentProvider.from_parquet(str(path), id_col=id_col)


@pytest.fixture()
def catalog(tmp_path):
    value = Catalog()
    value.register("documents", _provider(
        tmp_path / "documents.parquet",
        {"id": [1, 2], "body": ["refund please", "all good"]},
        id_col="id",
    ))
    value.register("queries", _provider(
        tmp_path / "queries.parquet",
        {"id": [1, 2], "text": ["refund", "shipping"]},
        id_col="id",
    ))
    return value


def _session(
    catalog, *, model="qwen3-reranker-0.6b-bf16", gpus=1, tokenizer=TOKENIZER
):
    session = quail.Session(
        EngineConfig(model=model, device="h100-sxm", gpus=gpus),
        tokenizer=tokenizer,
    )
    for name in ("documents", "queries"):
        session.register(name, catalog.get(name))
    return session


def test_score_plan_shape_query_text_and_round_trip(catalog):
    session = _session(catalog)
    query = session.sql(
        f"{PROJECTION_SQL} "
        "WHERE AI.SCORE("
        "PROMPT('Requests a refund: {0}', d.body)"
        ") >= 0.7"
    )
    physical = query.plan()
    assert sum(isinstance(node, AiScore) for node in physical.nodes) == 1
    score_filter = next(
        node for node in physical.nodes if isinstance(node, Filter)
    )
    assert str(score_filter.predicate) == "d.score >= 0.7"

    for template, query_text in QUERY_TEXTS:
        query = session.sql(
            f"SELECT d.id, AI.SCORE(PROMPT('{template}', d.body)) AS s "
            "FROM documents d"
        )
        score = next(node for node in query.plan().nodes if isinstance(node, AiScore))
        assert score.spec.query_template == query_text, template
    session.close()

    found = read_operators(compile_sql(
        "SELECT q.id, d.id FROM queries q JOIN documents d ON "
        "0.8 > AI.SCORE(PROMPT('Is {1} relevant to {0}', q.text, d.body)) "
        "WHERE 0.5 <= AI.SCORE(PROMPT('Refund? {0}', d.body))",
        catalog,
    ))
    (join,) = found.joins
    # the test reads the score as its one column, swapped to its left
    assert join.predicate.test.text == "{0} < 0.8"
    assert [arg.alias for arg in join.predicate.call["prompt"].args] == ["q", "d"]
    ((alias, (predicate,)),) = found.filters
    assert alias == "d"
    expression = predicate.expression
    assert expression.test.text == "{0} >= 0.5"


def test_scores_and_labels_keep_their_types_and_the_columns_before_them():
    score = "AI.SCORE(PROMPT('Refund? {0}', d.body))"
    label = "AI.CLASSIFY(PROMPT('Topic {0}', d.body), ARRAY['refund','praise'])"
    queries = [f"SELECT d.id, {columns} FROM documents d {predicate}"
               for columns in (f"{score} AS s, {label} AS topic",
                               f"{label} AS topic, {score} AS s")
               for predicate in ("", f"WHERE {score} >= 0.15",
                                 f"WHERE {label} IN ('praise') AND {score} >= 0.15")]
    # a pair score keeps a one-document classification from its input
    queries.append(
        f"SELECT q.id, d.id, {label} AS topic, "
        "AI.SCORE(PROMPT('Relevance {0} {1}', q.text, d.body)) AS relevance "
        "FROM queries q CROSS JOIN documents d")

    def answer(kind, prompt, rows):
        if kind == "label":
            return "refund" if rows == ("d1",) else "praise"
        # eighths: a float32, as the executor reads a score, holds them
        return sum(int(row[1:]) for row in rows) / 8

    tables = {"documents": pa.table({"id": ["d1", "d2"],
                                     "body": ["refund please", "all good"]}),
              "queries": pa.table({"id": ["q1", "q2"],
                                   "text": ["refund", "shipping"]})}
    with Transcripts(tables, answer) as runs:
        assert_transcript("\n".join(runs.query(sql, columns=True)
                                     for sql in queries), """\
--- SELECT d.id, AI.SCORE(PROMPT('Refund? {0}', d.body)) AS s, AI.CLASSIFY(PROMPT('Topic
    {0}', d.body), ARRAY['refund','praise']) AS topic FROM documents d  ---
plan
  s = ai_score('Refund? {0}', d.body)
  topic = ai_classify('Topic {0}', d.body, make_array('refund', 'praise'))
asked 4 of 4
  'Refund? {0}': d1 0.125, d2 0.25
  'Topic {0}': d1 'refund', d2 'praise'
columns d.id string, s double, topic string
rows 2
  d1, 0.125, 'refund'
  d2, 0.25, 'praise'

--- SELECT d.id, AI.SCORE(PROMPT('Refund? {0}', d.body)) AS s, AI.CLASSIFY(PROMPT('Topic
    {0}', d.body), ARRAY['refund','praise']) AS topic FROM documents d WHERE
    AI.SCORE(PROMPT('Refund? {0}', d.body)) >= 0.15 ---
plan
  topic = ai_classify('Topic {0}', d.body, make_array('refund', 'praise'))
  s = ai_score('Refund? {0}', d.body), inline_predicate: s >= Float64(0.15)
asked 3 of 3
  'Refund? {0}': d1 0.125, d2 0.25
  'Topic {0}': d2 'praise'
columns d.id string, s double, topic string
rows 1
  d2, 0.25, 'praise'

--- SELECT d.id, AI.SCORE(PROMPT('Refund? {0}', d.body)) AS s, AI.CLASSIFY(PROMPT('Topic
    {0}', d.body), ARRAY['refund','praise']) AS topic FROM documents d WHERE
    AI.CLASSIFY(PROMPT('Topic {0}', d.body), ARRAY['refund','praise']) IN ('praise') AND
    AI.SCORE(PROMPT('Refund? {0}', d.body)) >= 0.15 ---
plan
  topic = ai_classify('Topic {0}', d.body, make_array('refund', 'praise')),
      inline_predicate: topic = 'praise'
  s = ai_score('Refund? {0}', d.body), inline_predicate: s >= Float64(0.15)
asked 3 of 3
  'Refund? {0}': d1 0.125, d2 0.25
  'Topic {0}': d2 'praise'
columns d.id string, s double, topic string
rows 1
  d2, 0.25, 'praise'

--- SELECT d.id, AI.CLASSIFY(PROMPT('Topic {0}', d.body), ARRAY['refund','praise']) AS
    topic, AI.SCORE(PROMPT('Refund? {0}', d.body)) AS s FROM documents d  ---
plan
  s = ai_score('Refund? {0}', d.body)
  topic = ai_classify('Topic {0}', d.body, make_array('refund', 'praise'))
asked 4 of 4
  'Refund? {0}': d1 0.125, d2 0.25
  'Topic {0}': d1 'refund', d2 'praise'
columns d.id string, topic string, s double
rows 2
  d1, 'refund', 0.125
  d2, 'praise', 0.25

--- SELECT d.id, AI.CLASSIFY(PROMPT('Topic {0}', d.body), ARRAY['refund','praise']) AS
    topic, AI.SCORE(PROMPT('Refund? {0}', d.body)) AS s FROM documents d WHERE
    AI.SCORE(PROMPT('Refund? {0}', d.body)) >= 0.15 ---
plan
  topic = ai_classify('Topic {0}', d.body, make_array('refund', 'praise'))
  s = ai_score('Refund? {0}', d.body), inline_predicate: s >= Float64(0.15)
asked 3 of 3
  'Refund? {0}': d1 0.125, d2 0.25
  'Topic {0}': d2 'praise'
columns d.id string, topic string, s double
rows 1
  d2, 'praise', 0.25

--- SELECT d.id, AI.CLASSIFY(PROMPT('Topic {0}', d.body), ARRAY['refund','praise']) AS
    topic, AI.SCORE(PROMPT('Refund? {0}', d.body)) AS s FROM documents d WHERE
    AI.CLASSIFY(PROMPT('Topic {0}', d.body), ARRAY['refund','praise']) IN ('praise') AND
    AI.SCORE(PROMPT('Refund? {0}', d.body)) >= 0.15 ---
plan
  topic = ai_classify('Topic {0}', d.body, make_array('refund', 'praise')),
      inline_predicate: topic = 'praise'
  s = ai_score('Refund? {0}', d.body), inline_predicate: s >= Float64(0.15)
asked 3 of 3
  'Refund? {0}': d1 0.125, d2 0.25
  'Topic {0}': d2 'praise'
columns d.id string, topic string, s double
rows 1
  d2, 'praise', 0.25

--- SELECT q.id, d.id, AI.CLASSIFY(PROMPT('Topic {0}', d.body),
    ARRAY['refund','praise']) AS topic, AI.SCORE(PROMPT('Relevance {0} {1}', q.text,
    d.body)) AS relevance FROM queries q CROSS JOIN documents d ---
plan
  relevance = ai_score('Relevance {0} {1}', q.text, d.body)
  topic = ai_classify('Topic {0}', d.body, make_array('refund', 'praise'))
asked 6 of 8
  'Topic {0}': d1 'refund', d2 'praise'
  'Relevance {0} {1}': q1+d1 0.25, q1+d2 0.375, q2+d1 0.375, q2+d2 0.5
columns q.id string, d.id string, topic string, relevance double
rows 4
  q1, d1, 'refund', 0.25
  q1, d2, 'praise', 0.375
  q2, d1, 'refund', 0.375
  q2, d2, 'praise', 0.5
""")


def test_a_set_attention_score_plans_a_document_longer_than_one_page(tmp_path):
    catalog = Catalog()
    catalog.register("documents", _provider(
        tmp_path / "documents.parquet",
        {"id": [1, 2], "body": [" ".join(["word"] * 2000), "all good"]},
        id_col="id",
    ))
    catalog.register("queries", _provider(
        tmp_path / "queries.parquet", {"id": [1], "text": ["refund"]},
        id_col="id",
    ))
    session = _session(catalog, model="d1-2b-bf16")

    physical = session.sql(PROJECTION_SQL).plan()

    assert sum(isinstance(node, AiScore) for node in physical.nodes) == 1
    session.close()


def test_a_join_score_threshold_drops_a_pair_with_a_null_document():
    score = "AI.SCORE(PROMPT('Same animal? {0} {1}', l.c0, r.c0))"
    tables = {"l": pa.table({"id": ["l0", "l1"], "c0": ["A cat.", None],
                             "c1": [1, 1]}),
              "r": pa.table({"id": ["r0"], "c0": ["A cat."], "c1": [1]})}

    def answer(kind, prompt, rows):
        return 0.875

    with Transcripts(tables, answer) as runs:
        assert_transcript(runs.query(
            "SELECT l.id AS left_id, r.id AS right_id FROM l JOIN r "
            f"ON ({score} >= 0.5) AND (l.c1 = r.c1)", dialect="bq"), """\
--- SELECT l.id AS left_id, r.id AS right_id FROM l JOIN r ON (AI.SCORE(PROMPT('Same
    animal? {0} {1}', l.c0, r.c0)) >= 0.5) AND (l.c1 = r.c1) ---
plan
  __quail_answer_1 = ai_score('Same animal? {0} {1}', l.c0, r.c0), inline_predicate:
      __quail_answer_1 >= Float64(0.5), returns: []
asked 1 of 1
  'Same animal? {0} {1}': l0/r0+l0/r0 0.875
rows 1
  l0, r0
""")


@pytest.mark.parametrize(("left", "right"), [([], [0]), ([0], [])])
@pytest.mark.parametrize("chosen", [False, True])
def test_a_pair_score_returns_no_rows_when_an_input_is_empty(left, right, chosen):
    sources = [PortRef("input:l", "rows:l"), PortRef("input:r", "rows:r")]
    values = [Rows({alias: pa.array(ids, pa.int32())})
              for alias, ids in (("l", left), ("r", right))]
    if chosen:
        sources.append(PortRef("join", "pairs:0"))
        values.append(pa.table({alias: pa.array([0], pa.int32())
                                for alias in ("l", "r")}))
    node = AiScore(node_id="score", inputs=input_ports(tuple(sources)),
                   spec=ScoreSpec(name="score", aliases=("l", "r"),
                                  query_template="Same animal? {0} {1}",
                                  arguments=(("l", "body"), ("r", "body")),
                                  expected_rows=1, estimated_seconds=0.0,
                                  prompt_token_parts=((), (), ())))
    inputs = {port.name: value for port, value in zip(node.inputs, values)}
    context = ExecutionContext(runtimes={}, sources={
        columns_key(alias): pa.table({NULL_DOCUMENT: [True]})
        for alias in ("l", "r")})

    condition = preconditioned(node, inputs, context)
    candidates, priors = candidate_rows(node, condition.inputs(inputs))
    assert len(candidates) == 0
    result = condition.expanded(scored_result(
        node, candidates.array(), [], priors, fresh_tokens=0))
    assert result.outputs[node.rows_port].to_pydict() == {
        "l": [], "r": [], "score": []}


SCORED_REVIEWS = {"r": pa.table({
    "id": [f"r{index}" for index in range(4)],
    "body": [f"review {index} " + "word " * (8 + index) for index in range(4)]})}
KEPT = ("r0", "r2", "r3")
TONE = "AI.SCORE(PROMPT('Tone? {0}', r.body))"
HUMOR = "AI.SCORE(PROMPT('Humor? {0}', r.body))"
LONG = "AI.IF(PROMPT('Long? {0}', r.body))"


def _scored_review(kind, prompt, rows):
    (row,) = rows
    if kind == "filter":
        return row in KEPT
    # eighths: a float32, as the executor reads a score, holds them
    return (int(row[1:]) + (4 if prompt.startswith("Humor") else 0)) / 8


def test_scores_and_a_filter_of_one_table_ask_only_the_kept_documents():
    with Transcripts(SCORED_REVIEWS, _scored_review) as runs:
        assert_transcript("\n".join(runs.query(sql, columns=True) for sql in (
            f"SELECT r.id, {TONE} AS tone, {HUMOR} AS humor FROM r WHERE {LONG}",
            f"SELECT r.id, {TONE} AS tone FROM r WHERE {LONG} AND {HUMOR} >= 0.75",
        )), """\
--- SELECT r.id, AI.SCORE(PROMPT('Tone? {0}', r.body)) AS tone, AI.SCORE(PROMPT('Humor?
    {0}', r.body)) AS humor FROM r WHERE AI.IF(PROMPT('Long? {0}', r.body)) ---
plan
  humor = ai_score('Humor? {0}', r.body)
  tone = ai_score('Tone? {0}', r.body)
  __quail_answer_1 = ai_filter('Long? {0}', r.body), inline_predicate: __quail_answer_1,
      returns: []
asked 10 of 10
  'Long? {0}': r0 TRUE, r1 FALSE, r2 TRUE, r3 TRUE
  'Tone? {0}': r0 0.0, r2 0.25, r3 0.375
  'Humor? {0}': r0 0.5, r2 0.75, r3 0.875
columns r.id string, tone double, humor double
rows 3
  r0, 0.0, 0.5
  r2, 0.25, 0.75
  r3, 0.375, 0.875

--- SELECT r.id, AI.SCORE(PROMPT('Tone? {0}', r.body)) AS tone FROM r WHERE
    AI.IF(PROMPT('Long? {0}', r.body)) AND AI.SCORE(PROMPT('Humor? {0}', r.body)) >=
    0.75 ---
plan
  tone = ai_score('Tone? {0}', r.body)
  __quail_answer_2 = ai_score('Humor? {0}', r.body), inline_predicate: __quail_answer_2
      >= Float64(0.75), returns: []
  __quail_answer_1 = ai_filter('Long? {0}', r.body), inline_predicate: __quail_answer_1,
      returns: []
asked 9 of 9
  'Long? {0}': r0 TRUE, r1 FALSE, r2 TRUE, r3 TRUE
  'Humor? {0}': r0 0.5, r2 0.75, r3 0.875
  'Tone? {0}': r2 0.25, r3 0.375
columns r.id string, tone double
rows 2
  r2, 0.25
  r3, 0.375
""")


def test_a_second_score_after_a_filter_computes_only_its_question():
    tone = f"SELECT r.id, {TONE} AS tone FROM r WHERE {LONG}"
    both = f"SELECT r.id, {TONE} AS tone, {HUMOR} AS humor FROM r WHERE {LONG}"
    session = quail.Session(CONFIG, tokenizer=TOKENIZER)
    session.register("r", DocumentProvider.from_table(
        SCORED_REVIEWS["r"], id_col="id"))
    oracle = Oracle(truth=lambda kind, prompt, texts: _scored_review(
        kind, prompt, (f"r{texts[0].split()[1]}",)))

    def fresh_tokens(sql):
        metrics = finish(session.sql(sql), oracle).report["node_metrics"]
        return sum(found.get("fresh_tokens", 0) for found in metrics.values())

    query = session.sql(both)
    assert ("Pipeline on r: ai_filter:r -> ai-score:0 -> ai-score:1"
            in query.explain())
    (humor,) = [node for node in query.plan().nodes
                if isinstance(node, AiScore) and node.spec.name == "humor"]
    question = len(humor.spec.prompt_token_parts[1])
    assert fresh_tokens(both) - fresh_tokens(tone) == len(KEPT) * question
    session.close()
