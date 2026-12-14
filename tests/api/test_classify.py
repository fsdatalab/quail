"""AI.CLASSIFY: label scoring, prompt text, planning, execution, and results.

Each transcript test holds its expected transcript: the plan's AI
operators, the questions the model answered, and the rows
(helpers/transcript.py).
"""


import pyarrow as pa
import pytest
from helpers.oracle import Oracle, finish
from helpers.planning import column_tests, operators_of, row_tests
from helpers.sessions import TOKENIZER
from helpers.transcript import Transcripts, assert_transcript

import quail
from quail.api.config import EngineConfig
from quail.catalog import DocumentProvider
from quail.common.expressions import Alias
from quail.physical import AiClassify, AiJoin, Filter
from quail.physical.plan import Refusal

DOCUMENTS = pa.table({"id": ["d0", "d1", "d2"],
                      "body": ["where is my refund", "love it", "hmm"]})
ASPECTS = pa.table({"id": ["a0", "a1"], "aspect": ["price", "size"]})

# each call is open inside its options, for a test to add an option
TOPIC = ("AI.CLASSIFY(d.body, ARRAY['refund', 'shipping', 'praise'], "
         "{'task_description': 'Which topic?'")
KIND = ("AI.CLASSIFY(d.body, ARRAY['complaint', 'question'], "
        "{'task_description': 'Which kind?'")
CALLS = {"topic": TOPIC, "kind": KIND}
STANCE = ("AI.CLASSIFY(d.body, a.aspect, ARRAY['praise', 'complaint'], "
          "{'task_description': 'What does DOCUMENT {0} say about DOCUMENT {1}?'})")
MENTIONS = "AI_FILTER(d.body, a.aspect, 'Does {0} mention {1}?')"
# the transcripts name a prompt by text its question holds whole
PAIR_STANCE = ("AI.CLASSIFY(d.body, a.aspect, ARRAY['praise', 'complaint'], "
               "{'task_description': 'Stance? {0} {1}'})")
PAIR_MENTIONS = "AI_FILTER(d.body, a.aspect, 'Mentions? {0} {1}')"


@pytest.fixture()
def session():
    value = quail.Session(
        EngineConfig(model="qwen3-4b-fp8", device="h100-sxm"),
        tokenizer=TOKENIZER)
    value.register("documents",
                   DocumentProvider.from_table(DOCUMENTS, id_col="id"))
    value.register("aspects", DocumentProvider.from_table(ASPECTS, id_col="id"))
    yield value
    value.close()


def _label_test(name, accepted):
    """A WHERE test that the label `name` is in `accepted`, at selectivity 0.5."""
    labels = ", ".join(f"'{label}'" for label in accepted)
    return f"{CALLS[name]}, 'selectivity': 0.5}}) IN ({labels})"


def _classify_then_filter(*tests):
    where = " AND ".join(_label_test(name, accepted) for name, accepted in tests)
    return (f"SELECT d.id, {TOPIC}}}) AS topic, {KIND}}}) AS kind "
            f"FROM documents d WHERE {where}")


def _answers(topics=("refund", "praise", "praise")):
    """The model's answers: topic `topics[i]` for document i, and the rest.

    Every kind is a complaint, every
    pair but d2's matches, and a stance is praise for d0 and a1 only.
    """
    def answer(kind, prompt, rows):
        if prompt.startswith("Mentions"):
            return "d2" not in rows
        if kind == "extract":
            return "refund" if rows[0] == "d0" else None
        if prompt.startswith("Which topic"):
            return topics[int(rows[0][1:])]
        if prompt.startswith("Which kind"):
            return "complaint"
        if prompt.startswith("Stance"):
            return "praise" if set(rows) == {"d0", "a1"} else "complaint"
        if prompt.startswith("Number"):
            return "1"
        if prompt.startswith("Topic?"):
            return "a" if rows[0] == "d0" else "b"
        raise AssertionError(prompt)
    return answer


def _transcript(*queries, columns=(), answers=None) -> str:
    """The transcripts of `queries`; those in `columns` show column types."""
    with Transcripts({"documents": DOCUMENTS, "aspects": ASPECTS},
                     answers or _answers()) as runs:
        return "\n".join(runs.query(sql, columns=sql in columns)
                         for sql in queries)


def test_a_classification_returns_and_tests_its_labels():
    call = TOPIC + "})"
    unnamed = f"SELECT d.id, {call} FROM documents d"
    assert_transcript(_transcript(
        f"SELECT d.id, {call} AS topic FROM documents d "
        f"WHERE {_label_test('topic', ('refund', 'shipping'))}",
        f"SELECT d.id, {call} AS topic FROM documents d",
        # an unnamed classification returns its label under its SQL name
        unnamed,
        # equality is membership in one label, on either side
        f"SELECT d.id FROM documents d WHERE {call} = 'refund'",
        f"SELECT d.id FROM documents d WHERE 'refund' = {call}",
        # DataFusion owns SQL coercion: numeric labels compare to numbers
        "SELECT d.id FROM documents d WHERE "
        "AI.CLASSIFY(d.body, ['1', '2'], {'task_description': 'Number'}) IN (1)",
        # plain tests of a label read the one classification its
        # membership test uses
        "SELECT d.id FROM documents d WHERE "
        "AI.CLASSIFY(d.body, ARRAY['a', 'b'], {'task_description': 'Topic?'}) IN "
        "('a', 'b') "
        "AND AI.CLASSIFY(d.body, ARRAY['a', 'b'], {'task_description': 'Topic?'}) < "
        "'b' "
        "AND AI.CLASSIFY(d.body, ARRAY['a', 'b'], {'task_description': 'Topic?'}) "
        "IS NOT NULL",
        columns=(unnamed,)), """\
--- SELECT d.id, AI.CLASSIFY(d.body, ARRAY['refund', 'shipping', 'praise'],
    {'task_description': 'Which topic?'}) AS topic FROM documents d WHERE
    AI.CLASSIFY(d.body, ARRAY['refund', 'shipping', 'praise'], {'task_description':
    'Which topic?', 'selectivity': 0.5}) IN ('refund', 'shipping') ---
plan
  topic = ai_classify(d.body, make_array('refund', 'shipping', 'praise'),
      named_struct('task_description', 'Which topic?')), inline_predicate: topic =
      'refund' OR topic = 'shipping'
asked 3 of 3
  'Which topic?': d0 'refund', d1 'praise', d2 'praise'
rows 1
  d0, 'refund'

--- SELECT d.id, AI.CLASSIFY(d.body, ARRAY['refund', 'shipping', 'praise'],
    {'task_description': 'Which topic?'}) AS topic FROM documents d ---
plan
  topic = ai_classify(d.body, make_array('refund', 'shipping', 'praise'),
      named_struct('task_description', 'Which topic?'))
asked 3 of 3
  'Which topic?': d0 'refund', d1 'praise', d2 'praise'
rows 3
  d0, 'refund'
  d1, 'praise'
  d2, 'praise'

--- SELECT d.id, AI.CLASSIFY(d.body, ARRAY['refund', 'shipping', 'praise'],
    {'task_description': 'Which topic?'}) FROM documents d ---
plan
  AI.CLASSIFY(d.body,make_array('refund', 'shipping',
      'praise'),named_struct('task_description', 'Which topic?')) = ai_classify(d.body,
      make_array('refund', 'shipping', 'praise'), named_struct('task_description',
      'Which topic?'))
asked 3 of 3
  'Which topic?': d0 'refund', d1 'praise', d2 'praise'
columns d.id string, AI.CLASSIFY(d.body,make_array(Utf8("refund"), Utf8("shipping"),
    Utf8("praise")),named_struct(Utf8("task_description"), Utf8("Which topic?"))) string
rows 3
  d0, 'refund'
  d1, 'praise'
  d2, 'praise'

--- SELECT d.id FROM documents d WHERE AI.CLASSIFY(d.body, ARRAY['refund', 'shipping',
    'praise'], {'task_description': 'Which topic?'}) = 'refund' ---
plan
  __quail_column_1 = ai_classify(d.body, make_array('refund', 'shipping', 'praise'),
      named_struct('task_description', 'Which topic?')), inline_predicate:
      __quail_column_1 = 'refund'
asked 3 of 3
  'Which topic?': d0 'refund', d1 'praise', d2 'praise'
rows 1
  d0

--- SELECT d.id FROM documents d WHERE 'refund' = AI.CLASSIFY(d.body, ARRAY['refund',
    'shipping', 'praise'], {'task_description': 'Which topic?'}) ---
plan
  __quail_column_1 = ai_classify(d.body, make_array('refund', 'shipping', 'praise'),
      named_struct('task_description', 'Which topic?')), inline_predicate:
      __quail_column_1 = 'refund'
asked 3 of 3
  'Which topic?': d0 'refund', d1 'praise', d2 'praise'
rows 1
  d0

--- SELECT d.id FROM documents d WHERE AI.CLASSIFY(d.body, ['1', '2'],
    {'task_description': 'Number'}) IN (1) ---
plan
  __quail_column_1 = ai_classify(d.body, make_array('1', '2'),
      named_struct('task_description', 'Number')), inline_predicate:
      CAST(__quail_column_1 AS Int64) = Int64(1)
asked 3 of 3
  'Number': d0 '1', d1 '1', d2 '1'
rows 3
  d0
  d1
  d2

--- SELECT d.id FROM documents d WHERE AI.CLASSIFY(d.body, ARRAY['a', 'b'],
    {'task_description': 'Topic?'}) IN ('a', 'b') AND AI.CLASSIFY(d.body, ARRAY['a',
    'b'], {'task_description': 'Topic?'}) < 'b' AND AI.CLASSIFY(d.body, ARRAY['a', 'b'],
    {'task_description': 'Topic?'}) IS NOT NULL ---
plan
  __quail_column_1 = ai_classify(d.body, make_array('a', 'b'),
      named_struct('task_description', 'Topic?')), inline_predicate: (__quail_column_1 =
      'a' OR __quail_column_1 = 'b') AND __quail_column_1 < 'b' AND __quail_column_1 IS
      NOT NULL
asked 3 of 3
  'Topic?': d0 'a', d1 'b', d2 'b'
rows 1
  d0
""")


def test_a_test_of_a_label_and_a_column_over_no_rows_returns_no_rows(session):
    query = session.sql(
        "SELECT d.id FROM documents d WHERE d.id = 'none' "
        f"AND (d.body = 'x' OR {TOPIC}}}) = 'refund')")
    assert finish(query, Oracle()).collect().num_rows == 0


def test_a_classification_whose_probabilities_are_not_read_asks_for_none():
    asked = f"{TOPIC}, 'probabilities': true}})"
    assert_transcript(_transcript(
        # DataFusion groups the labels above the region, which then
        # returns no probabilities; a test alone does not return them
        f"SELECT x.topic, COUNT(*) AS n FROM (SELECT d.id, {asked} AS topic "
        "FROM documents d) x GROUP BY x.topic",
        f"SELECT d.id FROM documents d WHERE {asked} IN ('praise')",
        answers=_answers(topics=("praise", "shipping", "praise"))), """\
--- SELECT x.topic, COUNT(*) AS n FROM (SELECT d.id, AI.CLASSIFY(d.body, ARRAY['refund',
    'shipping', 'praise'], {'task_description': 'Which topic?', 'probabilities': true})
    AS topic FROM documents d) x GROUP BY x.topic ---
plan
  topic = ai_classify(d.body, make_array('refund', 'shipping', 'praise'),
      named_struct('task_description', 'Which topic?', 'probabilities', Boolean(false)))
asked 3 of 3
  'Which topic?': d0 'praise', d1 'shipping', d2 'praise'
rows 2
  'praise', 2
  'shipping', 1

--- SELECT d.id FROM documents d WHERE AI.CLASSIFY(d.body, ARRAY['refund', 'shipping',
    'praise'], {'task_description': 'Which topic?', 'probabilities': true}) IN
    ('praise') ---
plan
  __quail_column_1 = ai_classify(d.body, make_array('refund', 'shipping', 'praise'),
      named_struct('task_description', 'Which topic?', 'probabilities',
      Boolean(false))), inline_predicate: __quail_column_1 = 'praise'
asked 3 of 3
  'Which topic?': d0 'praise', d1 'shipping', d2 'praise'
rows 2
  d0
  d2
""")


def test_label_probabilities_come_back_beside_the_label_and_an_extraction(
        session):
    # the region's own rows carry the probabilities, which DataFusion's
    # rows, and so the transcripts, leave out
    asked = f"{TOPIC}, 'probabilities': true}}) AS topic"
    alone = session.sql(f"SELECT d.id, {asked} FROM documents d")
    beside = session.sql(
        f"SELECT d.id, {asked}, "
        "AI.EXTRACT(d.body, {'item': 'What is asked for?'}) AS asked "
        "FROM documents d")
    oracle = Oracle(labels=["praise", "shipping", "praise"],
                    answers=lambda spec, document: (
                        "refund" if document == 0 else None))
    expected = finish(alone, oracle).collect()
    assert expected.column_names == ["d.id", "topic", "topic_probabilities"]
    # the model gives its label 0.8 and the others 0.1 each; the readout
    # returns them as float32 log probabilities
    found = expected.column("topic_probabilities").to_pylist()
    assert [[label for label, _ in row] for row in found] == [
        ["refund", "shipping", "praise"]] * 3
    assert [[share for _, share in row] for row in found] == [
        pytest.approx(row, abs=1e-6)
        for row in ([0.1, 0.1, 0.8], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8])]
    # an extraction projects the label through the label tables; the
    # probabilities come back as a map there too
    rows = finish(beside, oracle).collect()
    assert (rows.schema.field("topic_probabilities").type
            == expected.schema.field("topic_probabilities").type)
    assert (rows.column("topic_probabilities").to_pylist()
            == expected.column("topic_probabilities").to_pylist())
    assert rows.column("asked").to_pylist() == [
        {"item": "refund"}, {"item": None}, {"item": None}]


def test_a_classification_scores_each_label_and_decodes_greedily_unless_read(
        session):
    query = session.sql(
        f"SELECT d.id, {TOPIC}}}) AS topic FROM documents d "
        f"WHERE {_label_test('topic', ('refund', 'shipping'))}")
    (classify,) = [n for n in query.plan().nodes if isinstance(n, AiClassify)]
    (test,) = [n for n in query.plan().nodes if isinstance(n, Filter)]
    assert classify.spec.labels == ("refund", "shipping", "praise")
    assert classify.spec.label_token_ids[0] == tuple("refund".encode())
    assert str(test.predicate) == "d.topic IN ('refund', 'shipping')"
    (predicate,) = column_tests(operators_of(query))
    assert predicate.selectivity == 0.5
    assert operators_of(query).filters == ()

    asked = f"{TOPIC}, 'probabilities': true}})"
    specs = {}
    for name, sql in (
            ("read", f"SELECT d.id, {asked} AS topic FROM documents d"),
            ("grouped", f"SELECT x.topic, COUNT(*) AS n FROM (SELECT d.id, "
                        f"{asked} AS topic FROM documents d) x GROUP BY x.topic"),
            ("tested", f"SELECT d.id FROM documents d WHERE {asked} IN ('praise')")):
        (classify,) = [n for n in session.sql(sql).plan().nodes
                       if isinstance(n, AiClassify)]
        specs[name] = classify.spec
    # with probabilities read, a rule that scores every label
    assert specs["read"].probabilities
    assert specs["read"].scoring != "trie_decode"
    for name in ("grouped", "tested"):
        # the label is decoded greedily, which the probabilities rule out,
        # at a lower estimate than scoring every label
        assert not specs[name].probabilities
        assert specs[name].scoring == "trie_decode"
        assert specs[name].estimated_seconds < specs["read"].estimated_seconds


def test_a_classification_labels_only_the_pairs_a_join_keeps():
    assert_transcript(_transcript(
        f"SELECT d.id, a.id, {PAIR_STANCE} AS stance FROM documents d "
        f"JOIN aspects a ON {PAIR_MENTIONS}",
        # DataFusion tests a joined row's label on the region's rows
        f"SELECT d.id, a.id FROM documents d JOIN aspects a ON {PAIR_MENTIONS} "
        f"WHERE {PAIR_STANCE} = 'praise'"), """\
--- SELECT d.id, a.id, AI.CLASSIFY(d.body, a.aspect, ARRAY['praise', 'complaint'],
    {'task_description': 'Stance? {0} {1}'}) AS stance FROM documents d JOIN aspects a
    ON AI_FILTER(d.body, a.aspect, 'Mentions? {0} {1}') ---
plan
  stance = ai_classify(d.body, a.aspect, make_array('praise', 'complaint'),
      named_struct('task_description', 'Stance? {0} {1}'))
  __quail_answer_1 = ai_filter(d.body, a.aspect, 'Mentions? {0} {1}'), inline_predicate:
      __quail_answer_1, returns: []
asked 10 of 10
  'Mentions? {0} {1}': a0+d0 TRUE, a0+d1 TRUE, a0+d2 FALSE, a1+d0 TRUE, a1+d1 TRUE,
      a1+d2 FALSE
  'Stance? {0} {1}': a0+d0 'complaint', a0+d1 'complaint', a1+d0 'praise', a1+d1
      'complaint'
rows 4
  d0, a0, 'complaint'
  d0, a1, 'praise'
  d1, a0, 'complaint'
  d1, a1, 'complaint'

--- SELECT d.id, a.id FROM documents d JOIN aspects a ON AI_FILTER(d.body, a.aspect,
    'Mentions? {0} {1}') WHERE AI.CLASSIFY(d.body, a.aspect, ARRAY['praise',
    'complaint'], {'task_description': 'Stance? {0} {1}'}) = 'praise' ---
plan
  __quail_column_1 = ai_classify(d.body, a.aspect, make_array('praise', 'complaint'),
      named_struct('task_description', 'Stance? {0} {1}'))
  __quail_answer_1 = ai_filter(d.body, a.aspect, 'Mentions? {0} {1}'), inline_predicate:
      __quail_answer_1, returns: []
asked 10 of 10
  'Mentions? {0} {1}': a0+d0 TRUE, a0+d1 TRUE, a0+d2 FALSE, a1+d0 TRUE, a1+d1 TRUE,
      a1+d2 FALSE
  'Stance? {0} {1}': a0+d0 'complaint', a0+d1 'complaint', a1+d0 'praise', a1+d1
      'complaint'
rows 1
  d0, a1
""")


def test_a_pair_classification_runs_above_its_join_in_one_pipeline(session):
    query = session.sql(
        f"SELECT d.id, a.id, {STANCE} AS stance FROM documents d "
        f"JOIN aspects a ON {MENTIONS}")
    found = operators_of(query)
    (call,) = [column.expression for column in found.projection.columns
               if isinstance(column, Alias)]
    assert call.kind == "label" and call.aliases() == ("d", "a")
    assert call.prompt.frame == "\n\n(The document above is DOCUMENT {0}.)"
    assert call.prompt.tail.startswith("\n\nAnswer with exactly one")
    # the classification sits above the join of the two tables
    (classified,) = found.classifies
    assert (classified.name, classified.above_joins) == ("stance", True)
    assert classified.call.prompt == call.prompt
    assert len(found.joins) == 1
    plan = query.plan()
    (classify,) = [n for n in plan.nodes if isinstance(n, AiClassify)]
    (join,) = [n for n in plan.nodes if isinstance(n, AiJoin)]
    assert classify.spec.partner is not None
    assert classify.spec.anchor == join.anchor
    assert classify.inputs[0].source.node_id == join.node_id
    # More than one independent label consumer ends the join pipeline.
    other = STANCE.replace("What does DOCUMENT", "How does DOCUMENT")
    refused = session.sql(
        f"SELECT d.id, a.id, {STANCE} AS stance, {other} AS other "
        f"FROM documents d JOIN aspects a ON {MENTIONS}").plan()
    assert isinstance(refused, Refusal)
    assert refused.constraint == "joined_classify_pipeline"
    assert "standalone pair classification" in refused.reasons[0]
    tested = session.sql(
        f"SELECT d.id, a.id FROM documents d JOIN aspects a ON {MENTIONS} "
        f"WHERE {STANCE} = 'praise'")
    assert row_tests(tested) == ["__quail_column_1 = praise"]
    distributed = quail.Session(
        EngineConfig(model="qwen3-4b-fp8", device="h100-sxm", gpus=2),
        tokenizer=TOKENIZER)
    for name in ("documents", "aspects"):
        distributed.register(name, session.catalog.get(name))
    # every worker runs the join and the classification as one pipeline
    spread = distributed.sql(
        f"SELECT d.id, a.id, {STANCE} AS stance FROM documents d "
        f"JOIN aspects a ON {MENTIONS}").plan()
    assert not isinstance(spread, Refusal)
    (classify,) = [n for n in spread.nodes if isinstance(n, AiClassify)]
    pipeline = spread.graph.pipelines()[classify.inputs[0].source.node_id]
    assert classify.node_id in {member.node_id for member in pipeline}
    distributed.close()


def test_a_label_test_drops_documents_before_the_next_classification_asks():
    assert_transcript(_transcript(
        _classify_then_filter(("topic", ("refund", "shipping"))),
        # the second test on topic drops d0 before kind asks
        _classify_then_filter(("topic", ("refund", "shipping")),
                              ("kind", ("complaint",)), ("topic", ("refund",))),
        answers=_answers(topics=("shipping", "praise", "praise"))), """\
--- SELECT d.id, AI.CLASSIFY(d.body, ARRAY['refund', 'shipping', 'praise'],
    {'task_description': 'Which topic?'}) AS topic, AI.CLASSIFY(d.body,
    ARRAY['complaint', 'question'], {'task_description': 'Which kind?'}) AS kind FROM
    documents d WHERE AI.CLASSIFY(d.body, ARRAY['refund', 'shipping', 'praise'],
    {'task_description': 'Which topic?', 'selectivity': 0.5}) IN ('refund', 'shipping')
    ---
plan
  kind = ai_classify(d.body, make_array('complaint', 'question'),
      named_struct('task_description', 'Which kind?'))
  topic = ai_classify(d.body, make_array('refund', 'shipping', 'praise'),
      named_struct('task_description', 'Which topic?')), inline_predicate: topic =
      'refund' OR topic = 'shipping'
asked 4 of 4
  'Which topic?': d0 'shipping', d1 'praise', d2 'praise'
  'Which kind?': d0 'complaint'
rows 1
  d0, 'shipping', 'complaint'

--- SELECT d.id, AI.CLASSIFY(d.body, ARRAY['refund', 'shipping', 'praise'],
    {'task_description': 'Which topic?'}) AS topic, AI.CLASSIFY(d.body,
    ARRAY['complaint', 'question'], {'task_description': 'Which kind?'}) AS kind FROM
    documents d WHERE AI.CLASSIFY(d.body, ARRAY['refund', 'shipping', 'praise'],
    {'task_description': 'Which topic?', 'selectivity': 0.5}) IN ('refund', 'shipping')
    AND AI.CLASSIFY(d.body, ARRAY['complaint', 'question'], {'task_description': 'Which
    kind?', 'selectivity': 0.5}) IN ('complaint') AND AI.CLASSIFY(d.body,
    ARRAY['refund', 'shipping', 'praise'], {'task_description': 'Which topic?',
    'selectivity': 0.5}) IN ('refund') ---
plan
  kind = ai_classify(d.body, make_array('complaint', 'question'),
      named_struct('task_description', 'Which kind?')), inline_predicate: kind =
      'complaint'
  topic = ai_classify(d.body, make_array('refund', 'shipping', 'praise'),
      named_struct('task_description', 'Which topic?')), inline_predicate: (topic =
      'refund' OR topic = 'shipping') AND topic = 'refund'
asked 3 of 3
  'Which topic?': d0 'shipping', d1 'praise', d2 'praise'
rows 0
""")


def test_streamed_classifications_and_their_tests_share_one_pipeline(session):
    plan = session.sql(_classify_then_filter(("topic", ("refund", "shipping")))).plan()
    topic, kind = [n for n in plan.nodes if isinstance(n, AiClassify)]
    assert [node.spec.name for node in (topic, kind)] == ["topic", "kind"]

    def members(*tests):
        plan = session.sql(_classify_then_filter(*tests)).plan()
        return tuple(member.node_id
                     for member in plan.graph.pipelines()[topic.node_id])

    assert members(("topic", ("refund", "shipping"))) == (
        topic.node_id, "filter:d:0", kind.node_id)
    assert kind.spec.estimated_seconds < topic.spec.estimated_seconds
    assert members(("topic", ("refund", "shipping")), ("topic", ("refund",))) == (
        topic.node_id, "filter:d:0", "filter:d:1", kind.node_id)
    # a later test on a label runs right after its classification, so
    # the next classification reads fewer documents
    assert members(("topic", ("refund", "shipping")), ("kind", ("complaint",)),
                   ("topic", ("refund",))) == (
        topic.node_id, "filter:d:0", "filter:d:2", kind.node_id, "filter:d:1")


def _kinship(kind, prompt, rows):
    if kind == "filter":
        return rows[0] != "l1"
    return "close" if (int(rows[0][1:]) + int(rows[1][1:])) % 2 == 0 else "far"


def test_a_pair_classification_without_an_ai_join_reads_the_kv_of_a_filter():
    tables = {alias: pa.table({
        "id": [f"{alias}{index}" for index in range(count)],
        "k": [index % 2 for index in range(count)],
        "body": [f"{alias} animal {index}" for index in range(count)]})
        for alias, count in (("l", 3), ("r", 4))}
    label = ("AI.CLASSIFY(l.body, r.body, ['close', 'far'], "
             "STRUCT('Kinship of {0} and {1}' AS task_description))")
    furry = "AI.IF(l.body, 'Furry?')"
    queries = (
        f"SELECT l.id AS left_id, r.id AS right_id, {label} AS kin "
        f"FROM l CROSS JOIN r WHERE {furry}",
        f"SELECT l.id AS left_id, r.id AS right_id, {label} AS kin "
        f"FROM l JOIN r ON l.k = r.k WHERE {furry}",
    )
    with Transcripts(tables, _kinship) as runs:
        assert_transcript("\n".join(
            runs.query(sql, dialect="bq") for sql in queries), """\
--- SELECT l.id AS left_id, r.id AS right_id, AI.CLASSIFY(l.body, r.body, ['close',
    'far'], STRUCT('Kinship of {0} and {1}' AS task_description)) AS kin FROM l CROSS
    JOIN r WHERE AI.IF(l.body, 'Furry?') ---
plan
  kin = ai_classify(l.body, r.body, make_array('close', 'far'),
      named_struct('task_description', 'Kinship of {0} and {1}'))
  __quail_answer_1 = ai_filter(l.body, 'Furry?'), inline_predicate: __quail_answer_1,
      returns: []
asked 11 of 20
  'Furry?': l0 TRUE, l1 FALSE, l2 TRUE
  'Kinship of {0} and {1}': l0+r0 'close', l0+r1 'far', l0+r2 'close', l0+r3 'far',
      l2+r0 'close', l2+r1 'far', l2+r2 'close', l2+r3 'far'
rows 8
  l0, r0, 'close'
  l0, r1, 'far'
  l0, r2, 'close'
  l0, r3, 'far'
  l2, r0, 'close'
  l2, r1, 'far'
  l2, r2, 'close'
  l2, r3, 'far'

--- SELECT l.id AS left_id, r.id AS right_id, AI.CLASSIFY(l.body, r.body, ['close',
    'far'], STRUCT('Kinship of {0} and {1}' AS task_description)) AS kin FROM l JOIN r
    ON l.k = r.k WHERE AI.IF(l.body, 'Furry?') ---
plan
  kin = ai_classify(l.body, r.body, make_array('close', 'far'),
      named_struct('task_description', 'Kinship of {0} and {1}'))
  __quail_answer_1 = ai_filter(l.body, 'Furry?'), inline_predicate: __quail_answer_1,
      returns: []
asked 7 of 10
  'Furry?': l0 TRUE, l1 FALSE, l2 TRUE
  'Kinship of {0} and {1}': l0+r0 'close', l0+r2 'close', l2+r0 'close', l2+r2 'close'
rows 4
  l0, r0, 'close'
  l0, r2, 'close'
  l2, r0, 'close'
  l2, r2, 'close'
""")
        for sql in queries:
            text = runs.session.sql(sql, dialect="bq").explain()
            assert "ai_filter:l -> ai-classify:0" in text
            assert text.count("ModelRegionExec") <= 1
