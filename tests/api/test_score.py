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
from quail.catalog import Catalog, DocumentProvider
from quail.physical import AiScore, Filter

PROJECTION_SQL = (
    "SELECT d.id, "
    "AI.SCORE(d.body, 'Requests a refund:') AS score "
    "FROM documents d"
)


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
        "WHERE AI.SCORE(d.body, 'Requests a refund:') >= 0.7"
    )
    physical = query.plan()
    assert sum(isinstance(node, AiScore) for node in physical.nodes) == 1
    score_filter = next(
        node for node in physical.nodes if isinstance(node, Filter)
    )
    assert str(score_filter.predicate) == "d.score >= 0.7"

    query = session.sql(
        "SELECT d.id, AI.SCORE(d.body, 'Refund request?') AS s FROM documents d")
    score = next(node for node in query.plan().nodes if isinstance(node, AiScore))
    assert score.spec.query_template == "Refund request?"
    # a pair's plain instruction follows the first document in the query
    query = session.sql(
        "SELECT q.id, d.id, AI.SCORE(q.text, d.body, 'Is it relevant?') AS s "
        "FROM queries q CROSS JOIN documents d")
    score = next(node for node in query.plan().nodes if isinstance(node, AiScore))
    assert score.spec.query_template == "{0}\n\nIs it relevant?"
    assert len(score.spec.prompt_token_parts) == 3
    session.close()

    found = read_operators(compile_sql(
        "SELECT q.id, d.id FROM queries q JOIN documents d ON "
        "0.8 > AI.SCORE(q.text, d.body, 'Is {1} relevant to {0}') "
        "WHERE 0.5 <= AI.SCORE(d.body, 'Refund?')",
        catalog,
    ))
    (join,) = found.joins
    # the test reads the score as its one column, swapped to its left
    assert join.predicate.test.text == "{0} < 0.8"
    assert [arg.alias for arg in join.predicate.call["prompt"].args] == ["q", "d"]
    # a score of one table is a column operator, and its test a column test
    assert not found.filters
    (score,) = found.scores
    ((alias, (test,)),) = found.column_filters
    assert alias == "d"
    assert str(test.condition) == f"d.{score.name} >= 0.5"


def test_scores_and_labels_keep_their_types_and_the_columns_before_them():
    score = "AI.SCORE(d.body, 'Refund?')"
    label = ("AI.CLASSIFY(d.body, ARRAY['refund','praise'], "
             "{'task_description': 'Topic'})")
    queries = [f"SELECT d.id, {columns} FROM documents d {predicate}"
               for columns in (f"{score} AS s, {label} AS topic",
                               f"{label} AS topic, {score} AS s")
               for predicate in ("", f"WHERE {score} >= 0.15",
                                 f"WHERE {label} IN ('praise') AND {score} >= 0.15")]
    # a pair score keeps a one-document classification from its input
    queries.append(
        f"SELECT q.id, d.id, {label} AS topic, "
        "AI.SCORE(q.text, d.body, 'Relevance {0} {1}') AS relevance "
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
--- SELECT d.id, AI.SCORE(d.body, 'Refund?') AS s, AI.CLASSIFY(d.body,
    ARRAY['refund','praise'], {'task_description': 'Topic'}) AS topic FROM documents d
    ---
plan
  s = ai_score(d.body, 'Refund?')
  topic = ai_classify(d.body, make_array('refund', 'praise'),
      named_struct('task_description', 'Topic'))
asked 4 of 4
  'Topic': d1 'refund', d2 'praise'
  'Refund?': d1 0.125, d2 0.25
columns d.id string, s double, topic string
rows 2
  d1, 0.125, 'refund'
  d2, 0.25, 'praise'

--- SELECT d.id, AI.SCORE(d.body, 'Refund?') AS s, AI.CLASSIFY(d.body,
    ARRAY['refund','praise'], {'task_description': 'Topic'}) AS topic FROM documents d
    WHERE AI.SCORE(d.body, 'Refund?') >= 0.15 ---
plan
  topic = ai_classify(d.body, make_array('refund', 'praise'),
      named_struct('task_description', 'Topic'))
  s = ai_score(d.body, 'Refund?'), inline_predicate: s >= Float64(0.15)
asked 3 of 3
  'Refund?': d1 0.125, d2 0.25
  'Topic': d2 'praise'
columns d.id string, s double, topic string
rows 1
  d2, 0.25, 'praise'

--- SELECT d.id, AI.SCORE(d.body, 'Refund?') AS s, AI.CLASSIFY(d.body,
    ARRAY['refund','praise'], {'task_description': 'Topic'}) AS topic FROM documents d
    WHERE AI.CLASSIFY(d.body, ARRAY['refund','praise'], {'task_description': 'Topic'})
    IN ('praise') AND AI.SCORE(d.body, 'Refund?') >= 0.15 ---
plan
  topic = ai_classify(d.body, make_array('refund', 'praise'),
      named_struct('task_description', 'Topic')), inline_predicate: topic = 'praise'
  s = ai_score(d.body, 'Refund?'), inline_predicate: s >= Float64(0.15)
asked 3 of 3
  'Refund?': d1 0.125, d2 0.25
  'Topic': d2 'praise'
columns d.id string, s double, topic string
rows 1
  d2, 0.25, 'praise'

--- SELECT d.id, AI.CLASSIFY(d.body, ARRAY['refund','praise'], {'task_description':
    'Topic'}) AS topic, AI.SCORE(d.body, 'Refund?') AS s FROM documents d  ---
plan
  s = ai_score(d.body, 'Refund?')
  topic = ai_classify(d.body, make_array('refund', 'praise'),
      named_struct('task_description', 'Topic'))
asked 4 of 4
  'Topic': d1 'refund', d2 'praise'
  'Refund?': d1 0.125, d2 0.25
columns d.id string, topic string, s double
rows 2
  d1, 'refund', 0.125
  d2, 'praise', 0.25

--- SELECT d.id, AI.CLASSIFY(d.body, ARRAY['refund','praise'], {'task_description':
    'Topic'}) AS topic, AI.SCORE(d.body, 'Refund?') AS s FROM documents d WHERE
    AI.SCORE(d.body, 'Refund?') >= 0.15 ---
plan
  topic = ai_classify(d.body, make_array('refund', 'praise'),
      named_struct('task_description', 'Topic'))
  s = ai_score(d.body, 'Refund?'), inline_predicate: s >= Float64(0.15)
asked 3 of 3
  'Refund?': d1 0.125, d2 0.25
  'Topic': d2 'praise'
columns d.id string, topic string, s double
rows 1
  d2, 'praise', 0.25

--- SELECT d.id, AI.CLASSIFY(d.body, ARRAY['refund','praise'], {'task_description':
    'Topic'}) AS topic, AI.SCORE(d.body, 'Refund?') AS s FROM documents d WHERE
    AI.CLASSIFY(d.body, ARRAY['refund','praise'], {'task_description': 'Topic'}) IN
    ('praise') AND AI.SCORE(d.body, 'Refund?') >= 0.15 ---
plan
  topic = ai_classify(d.body, make_array('refund', 'praise'),
      named_struct('task_description', 'Topic')), inline_predicate: topic = 'praise'
  s = ai_score(d.body, 'Refund?'), inline_predicate: s >= Float64(0.15)
asked 3 of 3
  'Refund?': d1 0.125, d2 0.25
  'Topic': d2 'praise'
columns d.id string, topic string, s double
rows 1
  d2, 'praise', 0.25

--- SELECT q.id, d.id, AI.CLASSIFY(d.body, ARRAY['refund','praise'],
    {'task_description': 'Topic'}) AS topic, AI.SCORE(q.text, d.body, 'Relevance {0}
    {1}') AS relevance FROM queries q CROSS JOIN documents d ---
plan
  relevance = ai_score(q.text, d.body, 'Relevance {0} {1}')
  topic = ai_classify(d.body, make_array('refund', 'praise'),
      named_struct('task_description', 'Topic'))
asked 6 of 8
  'Topic': d1 'refund', d2 'praise'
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
    score = "AI.SCORE(l.c0, r.c0, 'Same animal? {0} {1}')"
    tables = {"l": pa.table({"id": ["l0", "l1"], "c0": ["A cat.", None],
                             "c1": [1, 1]}),
              "r": pa.table({"id": ["r0"], "c0": ["A cat."], "c1": [1]})}

    def answer(kind, prompt, rows):
        return 0.875

    with Transcripts(tables, answer) as runs:
        assert_transcript(runs.query(
            "SELECT l.id AS left_id, r.id AS right_id FROM l JOIN r "
            f"ON ({score} >= 0.5) AND (l.c1 = r.c1)", dialect="bq"), """\
--- SELECT l.id AS left_id, r.id AS right_id FROM l JOIN r ON (AI.SCORE(l.c0, r.c0,
    'Same animal? {0} {1}') >= 0.5) AND (l.c1 = r.c1) ---
plan
  __quail_answer_1 = ai_score(l.c0, r.c0, 'Same animal? {0} {1}'), inline_predicate:
      __quail_answer_1 >= Float64(0.5), returns: []
asked 1 of 1
  'Same animal? {0} {1}': l0/r0+l0/r0 0.875
rows 1
  l0, r0
""")


@pytest.mark.parametrize("empty", ["l", "r"])
def test_a_pair_score_returns_no_score_when_an_input_has_no_document(empty):
    tables = {alias: pa.table({
        "id": [f"{alias}0"], "c0": [None if alias == empty else "A cat."]},
        schema=pa.schema([("id", pa.string()), ("c0", pa.string())]))
        for alias in ("l", "r")}

    def answer(kind, prompt, rows):
        return 0.875

    with Transcripts(tables, answer) as runs:
        assert_transcript(runs.query(
            "SELECT l.id AS left_id, r.id AS right_id, AI.SCORE(l.c0, r.c0, 'Same "
            "animal? {0} {1}') AS score FROM l CROSS JOIN r",
            dialect="bq"), """\
--- SELECT l.id AS left_id, r.id AS right_id, AI.SCORE(l.c0, r.c0, 'Same animal? {0}
    {1}') AS score FROM l CROSS JOIN r ---
plan
  score = ai_score(l.c0, r.c0, 'Same animal? {0} {1}')
asked 0 of 0
rows 1
  l0, r0, NULL
""")


def _same_animal(kind, prompt, rows):
    if kind == "filter":
        return rows[0] != "l1"
    return 0.125 * (int(rows[0][1:]) + 2 * int(rows[1][1:]) + 1)


def test_a_pair_score_asks_only_the_left_documents_a_filter_keeps():
    tables = {alias: pa.table({
        "id": [f"{alias}{index}" for index in range(count)],
        "body": [f"{alias} animal {index}" for index in range(count)]})
        for alias, count in (("l", 3), ("r", 2))}
    sql = ("SELECT l.id AS left_id, r.id AS right_id, AI.SCORE(l.body, r.body, 'Same "
           "animal? {0} {1}') AS score FROM l CROSS JOIN r "
           "WHERE AI.IF(l.body, 'Furry?')")
    with Transcripts(tables, _same_animal) as runs:
        assert_transcript(runs.query(sql, dialect="bq"), """\
--- SELECT l.id AS left_id, r.id AS right_id, AI.SCORE(l.body, r.body, 'Same animal? {0}
    {1}') AS score FROM l CROSS JOIN r WHERE AI.IF(l.body, 'Furry?') ---
plan
  score = ai_score(l.body, r.body, 'Same animal? {0} {1}')
  __quail_answer_1 = ai_filter(l.body, 'Furry?'), inline_predicate: __quail_answer_1,
      returns: []
asked 7 of 10
  'Furry?': l0 TRUE, l1 FALSE, l2 TRUE
  'Same animal? {0} {1}': l0+r0 0.125, l0+r1 0.375, l2+r0 0.375, l2+r1 0.625
rows 4
  l0, r0, 0.125
  l0, r1, 0.375
  l2, r0, 0.375
  l2, r1, 0.625
""")
        assert "ai_filter:l -> ai-score:0" in runs.session.sql(
            sql, dialect="bq").explain()


def test_a_pair_score_with_a_plain_instruction_runs_as_a_pair():
    tables = {alias: pa.table({
        "id": [f"{alias}{index}" for index in range(count)],
        "body": [f"{alias} animal {index}" for index in range(count)]})
        for alias, count in (("l", 3), ("r", 2))}
    sql = ("SELECT l.id AS left_id, r.id AS right_id, "
           "AI.SCORE(l.body, r.body, 'Same animal?') AS score FROM l CROSS JOIN r "
           "WHERE AI.IF(l.body, 'Furry?')")
    with Transcripts(tables, _same_animal) as runs:
        assert_transcript(runs.query(sql, dialect="bq"), """\
--- SELECT l.id AS left_id, r.id AS right_id, AI.SCORE(l.body, r.body, 'Same animal?')
    AS score FROM l CROSS JOIN r WHERE AI.IF(l.body, 'Furry?') ---
plan
  score = ai_score(l.body, r.body, 'Same animal?')
  __quail_answer_1 = ai_filter(l.body, 'Furry?'), inline_predicate: __quail_answer_1,
      returns: []
asked 7 of 10
  'Furry?': l0 TRUE, l1 FALSE, l2 TRUE
  'Same animal?': l0+r0 0.125, l0+r1 0.375, l2+r0 0.375, l2+r1 0.625
rows 4
  l0, r0, 0.125
  l0, r1, 0.375
  l2, r0, 0.375
  l2, r1, 0.625
""")
        assert "ai_filter:l -> ai-score:0" in runs.session.sql(
            sql, dialect="bq").explain()


def test_a_pair_score_over_a_key_join_asks_only_the_joined_pairs_a_filter_keeps():
    tables = {alias: pa.table({
        "id": [f"{alias}{index}" for index in range(count)],
        "k": [index % 2 for index in range(count)],
        "body": [f"{alias} animal {index}" for index in range(count)]})
        for alias, count in (("l", 3), ("r", 4))}
    score = "AI.SCORE(l.body, r.body, 'Same animal? {0} {1}')"
    furry = "AI.IF(l.body, 'Furry?')"
    queries = (
        f"SELECT l.id AS left_id, r.id AS right_id, {score} AS score "
        f"FROM l JOIN r ON l.k = r.k WHERE {furry}",
        f"SELECT l.id AS left_id, r.id AS right_id, {score} AS score "
        f"FROM l JOIN r ON l.k = r.k AND CONCAT(l.id, r.id) <> 'l0r0' WHERE {furry}",
    )
    with Transcripts(tables, _same_animal) as runs:
        assert_transcript("\n".join(
            runs.query(sql, dialect="bq") for sql in queries), """\
--- SELECT l.id AS left_id, r.id AS right_id, AI.SCORE(l.body, r.body, 'Same animal? {0}
    {1}') AS score FROM l JOIN r ON l.k = r.k WHERE AI.IF(l.body, 'Furry?') ---
plan
  score = ai_score(l.body, r.body, 'Same animal? {0} {1}')
  __quail_answer_1 = ai_filter(l.body, 'Furry?'), inline_predicate: __quail_answer_1,
      returns: []
asked 7 of 10
  'Furry?': l0 TRUE, l1 FALSE, l2 TRUE
  'Same animal? {0} {1}': l0+r0 0.125, l0+r2 0.625, l2+r0 0.375, l2+r2 0.875
rows 4
  l0, r0, 0.125
  l0, r2, 0.625
  l2, r0, 0.375
  l2, r2, 0.875

--- SELECT l.id AS left_id, r.id AS right_id, AI.SCORE(l.body, r.body, 'Same animal? {0}
    {1}') AS score FROM l JOIN r ON l.k = r.k AND CONCAT(l.id, r.id) <> 'l0r0' WHERE
    AI.IF(l.body, 'Furry?') ---
plan
  score = ai_score(l.body, r.body, 'Same animal? {0} {1}')
  __quail_answer_1 = ai_filter(l.body, 'Furry?'), inline_predicate: __quail_answer_1,
      returns: []
asked 6 of 8
  'Furry?': l0 TRUE, l1 FALSE, l2 TRUE
  'Same animal? {0} {1}': l0+r2 0.625, l2+r0 0.375, l2+r2 0.875
rows 3
  l0, r2, 0.625
  l2, r0, 0.375
  l2, r2, 0.875
""")
        for sql in queries:
            text = runs.session.sql(sql, dialect="bq").explain()
            assert "ai_filter:l -> ai-score:0" in text
            assert text.count("ModelRegionExec") <= 1


def _related_animal(kind, prompt, rows):
    if kind == "label":
        return "close" if (int(rows[0][1:]) + int(rows[1][1:])) % 2 == 0 else "far"
    if kind == "score":
        return 0.125 * (int(rows[0][1:]) + int(rows[1][1:]) % 4 + 1)
    if len(rows) == 1:
        return rows[0] != "l1"
    return (int(rows[0][1:]) + int(rows[1][1:])) % 3 != 0


def test_a_pair_score_beside_an_ai_join_or_a_pair_classification_runs_in_one_region():
    tables = {alias: pa.table({
        "id": [f"{alias}{index}" for index in range(count)],
        "k": [index % 2 for index in range(count)],
        "body": [f"{alias} animal {index}" for index in range(count)]})
        for alias, count in (("l", 3), ("r", 4))}
    score = "AI.SCORE(l.body, r.body, 'Same animal? {0} {1}')"
    related = "AI.IF(l.body, r.body, 'Related? {0} {1}')"
    kin = ("AI.CLASSIFY(l.body, r.body, ['close', 'far'], "
           "STRUCT('Kinship of {0} and {1}' AS task_description))")
    furry = "AI.IF(l.body, 'Furry?')"
    queries = (
        f"SELECT l.id AS left_id, r.id AS right_id, {score} AS score "
        f"FROM l JOIN r ON l.k = r.k AND {related} WHERE {furry}",
        f"SELECT l.id AS left_id, r.id AS right_id, {kin} AS kin, {score} AS score "
        f"FROM l JOIN r ON l.k = r.k WHERE {furry}",
    )
    with Transcripts(tables, _related_animal) as runs:
        assert_transcript("\n".join(
            runs.query(sql, dialect="bq") for sql in queries), """\
--- SELECT l.id AS left_id, r.id AS right_id, AI.SCORE(l.body, r.body, 'Same animal? {0}
    {1}') AS score FROM l JOIN r ON l.k = r.k AND AI.IF(l.body, r.body, 'Related? {0}
    {1}') WHERE AI.IF(l.body, 'Furry?') ---
plan
  score = ai_score(l.body, r.body, 'Same animal? {0} {1}')
  __quail_answer_1 = ai_filter(l.body, r.body, 'Related? {0} {1}'), inline_predicate:
      __quail_answer_1, returns: []
  __quail_answer_2 = ai_filter(l.body, 'Furry?'), inline_predicate: __quail_answer_2,
      returns: []
asked 10 of 14
  'Furry?': l0 TRUE, l1 FALSE, l2 TRUE
  'Related? {0} {1}': l0+r0 FALSE, l0+r2 TRUE, l2+r0 TRUE, l2+r2 TRUE
  'Same animal? {0} {1}': l0+r2 0.375, l2+r0 0.375, l2+r2 0.625
rows 3
  l0, r2, 0.375
  l2, r0, 0.375
  l2, r2, 0.625

--- SELECT l.id AS left_id, r.id AS right_id, AI.CLASSIFY(l.body, r.body, ['close',
    'far'], STRUCT('Kinship of {0} and {1}' AS task_description)) AS kin,
    AI.SCORE(l.body, r.body, 'Same animal? {0} {1}') AS score FROM l JOIN r ON l.k = r.k
    WHERE AI.IF(l.body, 'Furry?') ---
plan
  score = ai_score(l.body, r.body, 'Same animal? {0} {1}')
  kin = ai_classify(l.body, r.body, make_array('close', 'far'),
      named_struct('task_description', 'Kinship of {0} and {1}'))
  __quail_answer_1 = ai_filter(l.body, 'Furry?'), inline_predicate: __quail_answer_1,
      returns: []
asked 11 of 14
  'Furry?': l0 TRUE, l1 FALSE, l2 TRUE
  'Kinship of {0} and {1}': l0+r0 'close', l0+r2 'close', l2+r0 'close', l2+r2 'close'
  'Same animal? {0} {1}': l0+r0 0.125, l0+r2 0.375, l2+r0 0.375, l2+r2 0.625
rows 4
  l0, r0, 'close', 0.125
  l0, r2, 'close', 0.375
  l2, r0, 'close', 0.375
  l2, r2, 'close', 0.625
""")
        for sql in queries:
            assert runs.session.sql(
                sql, dialect="bq").explain().count("ModelRegionExec") <= 1


SCORED_REVIEWS = {"r": pa.table({
    "id": [f"r{index}" for index in range(4)],
    "body": [f"review {index} " + "word " * (8 + index) for index in range(4)]})}
KEPT = ("r0", "r2", "r3")
TONE = "AI.SCORE(r.body, 'Tone?')"
HUMOR = "AI.SCORE(r.body, 'Humor?')"
LONG = "AI.IF(r.body, 'Long?')"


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
--- SELECT r.id, AI.SCORE(r.body, 'Tone?') AS tone, AI.SCORE(r.body, 'Humor?') AS humor
    FROM r WHERE AI.IF(r.body, 'Long?') ---
plan
  humor = ai_score(r.body, 'Humor?')
  tone = ai_score(r.body, 'Tone?')
  __quail_answer_1 = ai_filter(r.body, 'Long?'), inline_predicate: __quail_answer_1,
      returns: []
asked 10 of 10
  'Long?': r0 TRUE, r1 FALSE, r2 TRUE, r3 TRUE
  'Humor?': r0 0.5, r2 0.75, r3 0.875
  'Tone?': r0 0.0, r2 0.25, r3 0.375
columns r.id string, tone double, humor double
rows 3
  r0, 0.0, 0.5
  r2, 0.25, 0.75
  r3, 0.375, 0.875

--- SELECT r.id, AI.SCORE(r.body, 'Tone?') AS tone FROM r WHERE AI.IF(r.body, 'Long?')
    AND AI.SCORE(r.body, 'Humor?') >= 0.75 ---
plan
  tone = ai_score(r.body, 'Tone?')
  __quail_answer_2 = ai_score(r.body, 'Humor?'), inline_predicate: __quail_answer_2 >=
      Float64(0.75), returns: []
  __quail_answer_1 = ai_filter(r.body, 'Long?'), inline_predicate: __quail_answer_1,
      returns: []
asked 8 of 9
  'Humor?': r0 0.5, r1 0.625, r2 0.75, r3 0.875
  'Long?': r2 TRUE, r3 TRUE
  'Tone?': r2 0.25, r3 0.375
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


TOPICS = {**SCORED_REVIEWS, "q": pa.table({
    "id": ["q0", "q1"], "body": ["topic zero", "topic one"]})}
MATCH = "AI.IF(q.body, r.body, 'About {0}? {1}')"


def _matched_review(kind, prompt, rows):
    # the run with every pushdown off asks a pair as a filter of two rows
    if len(rows) == 2:
        return (int(rows[0][1:]) + int(rows[1][1:])) % 2 == 0
    return _scored_review(kind, prompt, rows)


def test_a_score_runs_in_the_region_and_pipeline_of_the_operators_beside_it():
    queries = (
        f"SELECT r.id FROM r WHERE {HUMOR} >= 0.75 OR {LONG}",
        f"SELECT q.id, r.id, {TONE} AS tone FROM q JOIN r ON {MATCH}",
        f"SELECT q.id, r.id FROM q JOIN r ON {MATCH} WHERE {HUMOR} >= 0.75",
        f"SELECT d.id FROM (SELECT r.id, r.body, {TONE} AS tone FROM r) d "
        "WHERE d.tone >= 0.25 AND AI.IF(d.body, 'Long?')",
    )
    with Transcripts(TOPICS, _matched_review) as runs:
        assert_transcript("\n".join(runs.query(sql) for sql in queries), """\
--- SELECT r.id FROM r WHERE AI.SCORE(r.body, 'Humor?') >= 0.75 OR AI.IF(r.body,
    'Long?') ---
plan
  __quail_answer_1 = ai_score(r.body, 'Humor?'), precondition: NOT __quail_answer_2 IS
      TRUE
  __quail_answer_2 = ai_filter(r.body, 'Long?')
asked 5 of 8
  'Long?': r0 TRUE, r1 FALSE, r2 TRUE, r3 TRUE
  'Humor?': r1 0.625
rows 3
  r0
  r2
  r3

--- SELECT q.id, r.id, AI.SCORE(r.body, 'Tone?') AS tone FROM q JOIN r ON AI.IF(q.body,
    r.body, 'About {0}? {1}') ---
plan
  __quail_answer_1 = ai_filter(q.body, r.body, 'About {0}? {1}'), inline_predicate:
      __quail_answer_1, returns: []
  tone = ai_score(r.body, 'Tone?')
asked 12 of 12
  'About {0}? {1}': q0+r0 TRUE, q0+r1 FALSE, q0+r2 TRUE, q0+r3 FALSE, q1+r0 FALSE, q1+r1
      TRUE, q1+r2 FALSE, q1+r3 TRUE
  'Tone?': r0 0.0, r1 0.125, r2 0.25, r3 0.375
rows 4
  q0, r0, 0.0
  q0, r2, 0.25
  q1, r1, 0.125
  q1, r3, 0.375

--- SELECT q.id, r.id FROM q JOIN r ON AI.IF(q.body, r.body, 'About {0}? {1}') WHERE
    AI.SCORE(r.body, 'Humor?') >= 0.75 ---
plan
  __quail_answer_1 = ai_filter(q.body, r.body, 'About {0}? {1}'), inline_predicate:
      __quail_answer_1, returns: []
  __quail_answer_2 = ai_score(r.body, 'Humor?'), inline_predicate: __quail_answer_2 >=
      Float64(0.75), returns: []
asked 8 of 12
  'Humor?': r0 0.5, r1 0.625, r2 0.75, r3 0.875
  'About {0}? {1}': r2+q0 TRUE, r2+q1 FALSE, r3+q0 FALSE, r3+q1 TRUE
rows 2
  q0, r2
  q1, r3

--- SELECT d.id FROM (SELECT r.id, r.body, AI.SCORE(r.body, 'Tone?') AS tone FROM r) d
    WHERE d.tone >= 0.25 AND AI.IF(d.body, 'Long?') ---
plan
  __quail_answer_1 = ai_filter(d.body, 'Long?'), inline_predicate: __quail_answer_1,
      returns: []
  tone = ai_score(r.body, 'Tone?'), inline_predicate: tone >= Float64(0.25), returns: []
asked 6 of 6
  'Tone?': r0 0.0, r1 0.125, r2 0.25, r3 0.375
  'Long?': r2 TRUE, r3 TRUE
rows 2
  r2
  r3
""")
    session = quail.Session(CONFIG, tokenizer=TOKENIZER)
    for name, table in TOPICS.items():
        session.register(name, DocumentProvider.from_table(table, id_col="id"))
    # the first score reads an earlier answer, and the second join anchors on q
    pipelines = (
        None,
        None,
        "Pipeline on r: ai-score:0 -> filter:r:0 -> ai_join:r",
        "Pipeline on r: ai-score:0 -> filter:r:1 -> ai_filter:r",
    )
    for sql, pipeline in zip(queries, pipelines):
        explained = session.sql(sql).explain()
        assert explained.count("ModelRegionExec") <= 1, sql
        assert "model region 2" not in explained, sql
        assert pipeline is None or pipeline in explained, sql
    session.close()
