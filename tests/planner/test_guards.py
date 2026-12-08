"""A preconditioned AI call asks the model only where its precondition is TRUE.

An AI operator's precondition says which rows the model is asked about; every
other row's answer is NULL. derive makes the condition under which a
CASE reads an answer the precondition, and preconditions an AI filter in an OR with
the OR's other terms; in an OR of several AI filters, each is asked only
where the terms before it are not TRUE. Each test's transcript shows the
plan, the questions the model answered, and the
rows (helpers/transcript.py).
"""

import pyarrow as pa
import pytest
from helpers.sessions import CONFIG, TOKENIZER
from helpers.transcript import Transcripts, assert_transcript

import quail
from quail.api.config import EngineConfig
from quail.builtins import LOGICAL_RULES, built_in_registry, logical_rules_without
from quail.physical import AiClassify, AiFilter
from quail.physical.plan import Refusal

REVIEWS = pa.table({
    "id": ["r0", "r1", "r2", "r3", "r4", "r5"],
    "body": ["b0", "b1", "b2", "b3", "b4", "b5"],
    "long": [True, False, None, True, False, True],
})
TONE = "AI_CLASSIFY(PROMPT('tone: {0}', r.body), ['a', 'b'])"
KIND = "AI_FILTER(PROMPT('kind: {0}', r.body))"
LONG = "AI_FILTER(PROMPT('long: {0}', r.body))"
EXTRACT = "AI.EXTRACT(r.body, {'w': 'Which word?'})"
MAP = "AI_MAP(r.body, 'Summarize.')"


def _answers(kind=("r0", "r2", "r4"), long=("r2", "r3", "r4")):
    """The model's answers: which rows each AI.IF accepts, and the rest."""
    def answer(asked, prompt, rows):
        (row,) = rows
        if prompt.startswith("kind:"):
            return row in kind
        if prompt.startswith("long:"):
            return row in long
        if asked == "label":
            return "a" if row in ("r0", "r2", "r4") else "b"
        if asked == "map":
            return f"summary {row}"
        return f"b{row[1:]}"
    return answer


def _session(rules=LOGICAL_RULES) -> quail.Session:
    found = quail.Session(CONFIG, tokenizer=TOKENIZER,
                          registry=built_in_registry(logical_rules=rules))
    found.register("reviews", quail.DocumentProvider.from_table(REVIEWS, id_col="id"))
    return found


@pytest.fixture
def session():
    found = _session()
    yield found
    found.close()


def _transcript(*queries, reviews=REVIEWS, **answers) -> str:
    with Transcripts({"reviews": reviews}, _answers(**answers)) as runs:
        return "\n".join(runs.query(sql) for sql in queries)


def test_a_case_over_a_classification_labels_only_the_rows_it_reads():
    assert_transcript(_transcript(
        f"SELECT r.id, CASE WHEN r.long THEN {TONE} END AS t FROM reviews r",
        f"WITH t AS (SELECT r.id, r.long, {TONE} AS tone FROM reviews r) "
        "SELECT t.id, CASE WHEN t.long THEN t.tone END AS tone FROM t"), """\
--- SELECT r.id, CASE WHEN r.long THEN AI_CLASSIFY(PROMPT('tone: {0}', r.body), ['a',
    'b']) END AS t FROM reviews r ---
plan
  __quail_call_1 = ai_classify('tone: {0}', r.body, make_array('a', 'b')), precondition:
      r.long IS TRUE
asked 3 of 6
  'tone: {0}': r0 'a', r3 'b', r5 'b'
rows 6
  r0, 'a'
  r1, NULL
  r2, NULL
  r3, 'b'
  r4, NULL
  r5, 'b'

--- WITH t AS (SELECT r.id, r.long, AI_CLASSIFY(PROMPT('tone: {0}', r.body), ['a', 'b'])
    AS tone FROM reviews r) SELECT t.id, CASE WHEN t.long THEN t.tone END AS tone FROM t
    ---
plan
  tone = ai_classify('tone: {0}', r.body, make_array('a', 'b')), precondition: r.long IS
      TRUE
asked 3 of 6
  'tone: {0}': r0 'a', r3 'b', r5 'b'
rows 6
  r0, 'a'
  r1, NULL
  r2, NULL
  r3, 'b'
  r4, NULL
  r5, 'b'
""")


def test_a_case_over_a_map_writes_only_the_answers_it_reads():
    assert_transcript(_transcript(
        "SELECT r.id, CASE WHEN r.id <> 'r0' AND r.long "
        "THEN AI_MAP(r.body, 'Summarize.') END AS s FROM reviews r"), """\
--- SELECT r.id, CASE WHEN r.id <> 'r0' AND r.long THEN AI_MAP(r.body, 'Summarize.') END
    AS s FROM reviews r ---
plan
  __quail_call_1 = ai_map(r.body, 'Summarize.'), precondition: r.id != 'r0' IS TRUE AND
      r.long IS TRUE
asked 2 of 6
  'Summarize.': r3 'summary r3', r5 'summary r5'
rows 6
  r0, NULL
  r1, NULL
  r2, NULL
  r3, 'summary r3'
  r4, NULL
  r5, 'summary r5'
""")


def test_a_case_over_an_extraction_is_null_where_its_test_is_not_true():
    assert_transcript(_transcript(
        f"SELECT r.id, CASE WHEN r.long THEN {EXTRACT} END AS e FROM reviews r"), """\
--- SELECT r.id, CASE WHEN r.long THEN AI.EXTRACT(r.body, {'w': 'Which word?'}) END AS e
    FROM reviews r ---
plan
  __quail_call_1 = ai_extract(r.body, named_struct('w', 'Which word?')), precondition:
      r.long IS TRUE, returns: [__quail_call_1]
asked 3 of 6
  'Which word?': r0 'b0', r3 'b3', r5 'b5'
rows 6
  r0, {'w': 'b0'}
  r1, NULL
  r2, NULL
  r3, {'w': 'b3'}
  r4, NULL
  r5, {'w': 'b5'}
""")


def test_an_extraction_guarded_by_an_ai_filter_runs_beside_an_unguarded_extraction():
    assert_transcript(_transcript(
        f"SELECT r.id, {EXTRACT} AS e, CASE WHEN {KIND} "
        "THEN AI.EXTRACT(r.body, {'v': 'Which verb?'}) END AS g FROM reviews r"), """\
--- SELECT r.id, AI.EXTRACT(r.body, {'w': 'Which word?'}) AS e, CASE WHEN
    AI_FILTER(PROMPT('kind: {0}', r.body)) THEN AI.EXTRACT(r.body, {'v': 'Which verb?'})
    END AS g FROM reviews r ---
plan
  __quail_call_2 = ai_extract(r.body, named_struct('v', 'Which verb?')), precondition:
      __quail_call_1 IS TRUE, returns: [__quail_call_2]
  e = ai_extract(r.body, named_struct('w', 'Which word?')), returns: [e]
  __quail_call_1 = ai_filter('kind: {0}', r.body)
asked 15 of 18
  'kind: {0}': r0 TRUE, r1 FALSE, r2 TRUE, r3 FALSE, r4 TRUE, r5 FALSE
  'Which word?': r0 'b0', r1 'b1', r2 'b2', r3 'b3', r4 'b4', r5 'b5'
  'Which verb?': r0 'b0', r2 'b2', r4 'b4'
rows 6
  r0, {'w': 'b0'}, {'v': 'b0'}
  r1, {'w': 'b1'}, NULL
  r2, {'w': 'b2'}, {'v': 'b2'}
  r3, {'w': 'b3'}, NULL
  r4, {'w': 'b4'}, {'v': 'b4'}
  r5, {'w': 'b5'}, NULL
""")


def test_a_case_with_an_else_guards_its_call_by_the_condition():
    assert_transcript(_transcript(
        f"SELECT r.id, CASE WHEN r.long THEN {TONE} ELSE 'none' END AS t "
        "FROM reviews r"), """\
--- SELECT r.id, CASE WHEN r.long THEN AI_CLASSIFY(PROMPT('tone: {0}', r.body), ['a',
    'b']) ELSE 'none' END AS t FROM reviews r ---
plan
  __quail_call_1 = ai_classify('tone: {0}', r.body, make_array('a', 'b')), precondition:
      r.long IS TRUE
asked 3 of 6
  'tone: {0}': r0 'a', r3 'b', r5 'b'
rows 6
  r0, 'a'
  r1, 'none'
  r2, 'none'
  r3, 'b'
  r4, 'none'
  r5, 'b'
""")


def test_a_case_and_its_answer_read_together_ask_every_row():
    assert_transcript(_transcript(
        f"SELECT r.id, CASE WHEN r.long THEN {TONE} END AS t, "
        f"{TONE} AS u FROM reviews r"), """\
--- SELECT r.id, CASE WHEN r.long THEN AI_CLASSIFY(PROMPT('tone: {0}', r.body), ['a',
    'b']) END AS t, AI_CLASSIFY(PROMPT('tone: {0}', r.body), ['a', 'b']) AS u FROM
    reviews r ---
plan
  u = ai_classify('tone: {0}', r.body, make_array('a', 'b'))
asked 6 of 6
  'tone: {0}': r0 'a', r1 'b', r2 'a', r3 'b', r4 'a', r5 'b'
rows 6
  r0, 'a', 'a'
  r1, NULL, 'b'
  r2, NULL, 'a'
  r3, 'b', 'b'
  r4, NULL, 'a'
  r5, 'b', 'b'
""")


def test_an_or_of_a_column_and_an_ai_filter_asks_only_where_the_column_is_not_true():
    assert_transcript(_transcript(
        f"SELECT r.id FROM reviews r WHERE r.long OR {KIND}",
        f"SELECT r.id FROM reviews r WHERE {KIND} OR (r.long AND r.id <> 'r0')"), """\
--- SELECT r.id FROM reviews r WHERE r.long OR AI_FILTER(PROMPT('kind: {0}', r.body))
    ---
plan
  __quail_answer_1 = ai_filter('kind: {0}', r.body), precondition: r.long IS NOT TRUE,
      inline_predicate: r.long OR __quail_answer_1, returns: []
asked 3 of 6
  'kind: {0}': r1 FALSE, r2 TRUE, r4 TRUE
rows 5
  r0
  r2
  r3
  r4
  r5

--- SELECT r.id FROM reviews r WHERE AI_FILTER(PROMPT('kind: {0}', r.body)) OR (r.long
    AND r.id <> 'r0') ---
plan
  __quail_answer_1 = ai_filter('kind: {0}', r.body), precondition: r.long AND r.id !=
      'r0' IS NOT TRUE, inline_predicate: __quail_answer_1 OR r.long AND r.id != 'r0',
      returns: []
asked 4 of 6
  'kind: {0}': r0 TRUE, r1 FALSE, r2 TRUE, r4 TRUE
rows 5
  r0
  r2
  r3
  r4
  r5
""")


def test_an_ai_filter_in_an_or_is_asked_everywhere_when_its_answer_is_read():
    assert_transcript(_transcript(
        # the SELECT list returns the answer
        f"SELECT r.id, {KIND} AS k FROM reviews r WHERE r.long OR {KIND}",
        # another term of the WHERE reads it
        f"SELECT r.id FROM reviews r WHERE (r.long OR {KIND}) AND {KIND} IS NOT NULL"),
        """\
--- SELECT r.id, AI_FILTER(PROMPT('kind: {0}', r.body)) AS k FROM reviews r WHERE r.long
    OR AI_FILTER(PROMPT('kind: {0}', r.body)) ---
plan
  k = ai_filter('kind: {0}', r.body)
asked 6 of 6
  'kind: {0}': r0 TRUE, r1 FALSE, r2 TRUE, r3 FALSE, r4 TRUE, r5 FALSE
rows 5
  r0, TRUE
  r2, TRUE
  r3, FALSE
  r4, TRUE
  r5, FALSE

--- SELECT r.id FROM reviews r WHERE (r.long OR AI_FILTER(PROMPT('kind: {0}', r.body)))
    AND AI_FILTER(PROMPT('kind: {0}', r.body)) IS NOT NULL ---
plan
  __quail_answer_1 = ai_filter('kind: {0}', r.body)
asked 6 of 11
  'kind: {0}': r0 TRUE, r1 FALSE, r2 TRUE, r3 FALSE, r4 TRUE, r5 FALSE
rows 5
  r0
  r2
  r3
  r4
  r5
""")


def test_an_or_of_two_ai_filters_asks_the_second_only_where_the_first_is_not_true():
    often = "AI_FILTER(PROMPT('long: {0}', r.body), {'selectivity': 0.9})"
    assert_transcript(_transcript(
        f"SELECT r.id FROM reviews r WHERE {KIND} OR {LONG}",
        # the planner runs the term that passes more rows first
        f"SELECT r.id FROM reviews r WHERE {KIND} OR {often}",
        kind=("r0", "r3"), long=("r2", "r3", "r4")), """\
--- SELECT r.id FROM reviews r WHERE AI_FILTER(PROMPT('kind: {0}', r.body)) OR
    AI_FILTER(PROMPT('long: {0}', r.body)) ---
plan
  __quail_answer_2 = ai_filter('long: {0}', r.body), precondition: __quail_answer_1 IS
      NOT TRUE, inline_predicate: __quail_answer_1 OR __quail_answer_2, returns: []
  __quail_answer_1 = ai_filter('kind: {0}', r.body)
asked 10 of 12
  'kind: {0}': r0 TRUE, r1 FALSE, r2 FALSE, r3 TRUE, r4 FALSE, r5 FALSE
  'long: {0}': r1 FALSE, r2 TRUE, r4 TRUE, r5 FALSE
rows 4
  r0
  r2
  r3
  r4

--- SELECT r.id FROM reviews r WHERE AI_FILTER(PROMPT('kind: {0}', r.body)) OR
    AI_FILTER(PROMPT('long: {0}', r.body), {'selectivity': 0.9}) ---
plan
  __quail_answer_2 = ai_filter('long: {0}', r.body, named_struct('selectivity',
      Float64(0.9))), precondition: __quail_answer_1 IS NOT TRUE, inline_predicate:
      __quail_answer_1 OR __quail_answer_2, returns: []
  __quail_answer_1 = ai_filter('kind: {0}', r.body)
asked 9 of 12
  'long: {0}': r0 FALSE, r1 FALSE, r2 TRUE, r3 TRUE, r4 TRUE, r5 FALSE
  'kind: {0}': r0 TRUE, r1 FALSE, r5 FALSE
rows 4
  r0
  r2
  r3
  r4
""")


def test_an_or_of_a_column_and_two_ai_filters_asks_each_where_no_earlier_term_is_true():
    assert_transcript(_transcript(
        f"SELECT r.id FROM reviews r WHERE r.long OR {KIND} OR {LONG}",
        kind=("r4",), long=("r1",)), """\
--- SELECT r.id FROM reviews r WHERE r.long OR AI_FILTER(PROMPT('kind: {0}', r.body)) OR
    AI_FILTER(PROMPT('long: {0}', r.body)) ---
plan
  __quail_answer_2 = ai_filter('long: {0}', r.body), precondition: r.long IS NOT TRUE
      AND __quail_answer_1 IS NOT TRUE, inline_predicate: r.long OR __quail_answer_1 OR
      __quail_answer_2, returns: []
  __quail_answer_1 = ai_filter('kind: {0}', r.body)
asked 5 of 12
  'long: {0}': r1 TRUE, r2 FALSE, r4 FALSE
  'kind: {0}': r2 FALSE, r4 TRUE
rows 5
  r0
  r1
  r3
  r4
  r5
""")


def test_explain_says_which_rows_an_or_asks(session):
    physical = session.sql(
        f"SELECT r.id FROM reviews r WHERE r.long OR {KIND} OR {LONG}").explain()
    assert "asks only where r.long" in session.sql(
        f"SELECT r.id, CASE WHEN r.long THEN {TONE} END AS t FROM reviews r"
    ).explain()
    assert "keeps every row for the later terms of its OR" in physical
    assert "asks only the rows no earlier term of its OR passed" in physical
    assert "returns the rows a term of its OR passed" in physical
    assert "passes each row where r.long" in physical


def test_stock_vllm_refuses_a_guarded_classification_and_a_guarded_ai_filter():
    session = quail.Session(
        EngineConfig(gpus=1, model="qwen3-4b-fp8", backend="stock_vllm",
                     device="h100-sxm"),
        tokenizer=TOKENIZER)
    session.register("reviews",
                     quail.DocumentProvider.from_table(REVIEWS, id_col="id"))
    plans = {
        "precondition_needs_quail_backend": session.sql(
            f"SELECT r.id, CASE WHEN r.long THEN {TONE} END AS t "
            "FROM reviews r").plan(),
        "or_filter_needs_quail_backend": session.sql(
            f"SELECT r.id FROM reviews r WHERE r.long OR {KIND}").plan(),
    }
    session.close()
    for constraint, plan in plans.items():
        assert isinstance(plan, Refusal), constraint
        assert plan.constraint == constraint



def test_an_or_ranks_as_one_filter_among_the_filters_beside_it(session):
    kind = "AI_FILTER(PROMPT('kind: {0}', r.body), {'selectivity': 0.2})"
    long = "AI_FILTER(PROMPT('long: {0}', r.body), {'selectivity': 0.6})"
    for third_passes, printed in (
            # the third filter drops half the rows, more than the OR's 32%: it
            # runs first, then the OR's term that passes more rows
            (0.5, ["kind:", "long:", "third:"]),
            # it drops a tenth of the rows, so the OR runs first, its terms
            # together
            (0.9, ["third:", "kind:", "long:"])):
        third = (f"AI_FILTER(PROMPT('third: {{0}}', r.body), "
                 f"{{'selectivity': {third_passes}}})")
        query = session.sql(
            f"SELECT r.id FROM reviews r WHERE ({kind} OR {long}) AND {third}")
        # explain() prints the last filter to run first
        physical = query.explain().split("physical:")[1]
        assert sorted(printed, key=physical.index) == printed, third_passes


def test_a_guarded_ai_call_is_priced_on_the_rows_its_guard_passes(session):
    def classified_rows(sql):
        plan = session.sql(sql).plan()
        (node,) = [node for node in plan.nodes if isinstance(node, AiClassify)]
        return node.spec.expected_rows, plan.estimated_seconds

    preconditioned = classified_rows(
        f"SELECT r.id, CASE WHEN r.long THEN {TONE} END AS t FROM reviews r")
    everything = classified_rows(f"SELECT r.id, {TONE} AS t FROM reviews r")
    # r.long passes the default 20% of rows
    assert preconditioned[0] == pytest.approx(0.2 * everything[0])
    assert preconditioned[1] < everything[1]

    sql = f"SELECT r.id FROM reviews r WHERE r.long OR {KIND}"
    (preconditioned,) = [node for node in session.sql(sql).plan().nodes
                  if isinstance(node, AiFilter)]
    unguarded = _session(logical_rules_without("derive.precondition"))
    (everything,) = [node for node in unguarded.sql(sql).plan().nodes
                     if isinstance(node, AiFilter)]
    unguarded.close()
    # r.long IS NOT TRUE passes 1 - 20% of rows
    assert preconditioned.expected_rows == pytest.approx(0.8 * everything.expected_rows)


def test_a_pipeline_prices_fresh_the_documents_no_earlier_member_read(session):
    def estimate(precondition):
        return session.sql(
            f"SELECT r.id, CASE WHEN r.long THEN {TONE} END AS t, "
            f"CASE WHEN {precondition} THEN {MAP} END AS s "
            "FROM reviews r").plan().estimated_seconds

    # the map reads the classification's KV under the same precondition,
    # and documents of its own under another
    assert estimate("NOT r.long") > estimate("r.long")


def test_a_classification_guarded_by_an_extraction_runs_after_the_extraction():
    assert_transcript(_transcript(
        f"SELECT r.id FROM reviews r WHERE {EXTRACT}['w'] = 'b1' OR {TONE} = 'a'"), """\
--- SELECT r.id FROM reviews r WHERE AI.EXTRACT(r.body, {'w': 'Which word?'})['w'] =
    'b1' OR AI_CLASSIFY(PROMPT('tone: {0}', r.body), ['a', 'b']) = 'a' ---
plan
  __quail_column_2 = ai_classify('tone: {0}', r.body, make_array('a', 'b')),
      precondition: NOT get_field(__quail_column_1, 'w') = 'b1' IS TRUE
  __quail_column_1 = ai_extract(r.body, named_struct('w', 'Which word?')), returns:
      [__quail_column_1]
asked 11 of 12
  'Which word?': r0 'b0', r1 'b1', r2 'b2', r3 'b3', r4 'b4', r5 'b5'
  'tone: {0}': r0 'a', r2 'a', r3 'b', r4 'a', r5 'b'
rows 4
  r0
  r1
  r2
  r4
""")


def test_an_extraction_guarded_by_a_returned_ai_filter_runs_after_the_filter():
    # on this table, the cost search places the extraction before the AI filter
    reviews = pa.table({
        "id": [f"r{index}" for index in range(9)],
        "body": [f"Globex acme b{index}" for index in range(8)] + [None],
    })
    with Transcripts({"reviews": reviews}, _answers()) as runs:
        transcript = runs.query(
            f"SELECT r.id, CASE WHEN {LONG} = FALSE THEN {EXTRACT}['w'] ELSE 'none'"
            f" END AS c0 FROM reviews r WHERE NOT {KIND}")
    assert_transcript(transcript, """\
--- SELECT r.id, CASE WHEN AI_FILTER(PROMPT('long: {0}', r.body)) = FALSE THEN
    AI.EXTRACT(r.body, {'w': 'Which word?'})['w'] ELSE 'none' END AS c0 FROM reviews r
    WHERE NOT AI_FILTER(PROMPT('kind: {0}', r.body)) ---
plan
  __quail_call_2 = ai_extract(r.body, named_struct('w', 'Which word?')), precondition:
      __quail_call_1 IS FALSE, returns: [__quail_call_2]
  __quail_call_1 = ai_filter('long: {0}', r.body)
  __quail_answer_1 = ai_filter('kind: {0}', r.body), inline_predicate: NOT
      __quail_answer_1, returns: []
asked 17 of 18
  'kind: {0}': r0 TRUE, r1 FALSE, r2 TRUE, r3 FALSE, r4 TRUE, r5 FALSE, r6 FALSE, r7
      FALSE
  'long: {0}': r1 FALSE, r3 TRUE, r5 FALSE, r6 FALSE, r7 FALSE
  'Which word?': r1 'b1', r5 'b5', r6 'b6', r7 'b7'
rows 5
  r1, 'b1'
  r3, 'none'
  r5, 'b5'
  r6, 'b6'
  r7, 'b7'
""")


def _chains(caplog) -> list[str]:
    """The chain labels the executor logged, one per GPU loop of either run."""
    return [record.getMessage().split(" done:")[0].lstrip("✓ ")
            for record in caplog.records if " done:" in record.getMessage()]


def test_ai_filters_guarded_by_columns_share_one_pass(caplog):
    caplog.set_level("INFO", logger="quail")
    assert_transcript(_transcript(
        f"SELECT r.id, CASE WHEN r.long THEN {KIND} END AS k, "
        f"CASE WHEN NOT r.long THEN {LONG} END AS l FROM reviews r"), """\
--- SELECT r.id, CASE WHEN r.long THEN AI_FILTER(PROMPT('kind: {0}', r.body)) END AS k,
    CASE WHEN NOT r.long THEN AI_FILTER(PROMPT('long: {0}', r.body)) END AS l FROM
    reviews r ---
plan
  __quail_call_2 = ai_filter('long: {0}', r.body), precondition: NOT r.long IS DISTINCT
      FROM Boolean(true) AND Boolean(NULL) IS NOT TRUE AND NOT r.long IS NOT DISTINCT
      FROM Boolean(true) IS NOT FALSE
  __quail_call_1 = ai_filter('kind: {0}', r.body), precondition: r.long IS DISTINCT FROM
      Boolean(true) AND Boolean(NULL) IS NOT TRUE AND r.long IS NOT DISTINCT FROM
      Boolean(true) IS NOT FALSE
asked 5 of 12
  'kind: {0}': r0 TRUE, r3 FALSE, r5 FALSE
  'long: {0}': r1 FALSE, r4 TRUE
rows 6
  r0, TRUE, NULL
  r1, NULL, FALSE
  r2, NULL, NULL
  r3, FALSE, NULL
  r4, NULL, TRUE
  r5, FALSE, NULL
""")
    assert set(_chains(caplog)) == {"filter (2 predicates)"}


def test_a_classification_and_a_map_guarded_by_an_ai_filter_share_its_pass(caplog):
    caplog.set_level("INFO", logger="quail")
    assert_transcript(_transcript(
        f"SELECT r.id, CASE WHEN {KIND} THEN {TONE} END AS t, "
        f"CASE WHEN NOT {KIND} THEN AI_MAP(r.body, 'Summarize.') END AS s "
        "FROM reviews r"), """\
--- SELECT r.id, CASE WHEN AI_FILTER(PROMPT('kind: {0}', r.body)) THEN
    AI_CLASSIFY(PROMPT('tone: {0}', r.body), ['a', 'b']) END AS t, CASE WHEN NOT
    AI_FILTER(PROMPT('kind: {0}', r.body)) THEN AI_MAP(r.body, 'Summarize.') END AS s
    FROM reviews r ---
plan
  __quail_call_3 = ai_map(r.body, 'Summarize.'), precondition: __quail_call_1 IS FALSE
  __quail_call_2 = ai_classify('tone: {0}', r.body, make_array('a', 'b')), precondition:
      __quail_call_1 IS TRUE
  __quail_call_1 = ai_filter('kind: {0}', r.body)
asked 12 of 18
  'kind: {0}': r0 TRUE, r1 FALSE, r2 TRUE, r3 FALSE, r4 TRUE, r5 FALSE
  'tone: {0}': r0 'a', r2 'a', r4 'a'
  'Summarize.': r1 'summary r1', r3 'summary r3', r5 'summary r5'
rows 6
  r0, 'a', NULL
  r1, NULL, 'summary r1'
  r2, 'a', NULL
  r3, NULL, 'summary r3'
  r4, 'a', NULL
  r5, NULL, 'summary r5'
""")
    assert set(_chains(caplog)) == {"filter → classify → map over r"}


def test_an_or_of_a_column_and_two_ai_filters_shares_one_pass(caplog):
    caplog.set_level("INFO", logger="quail")
    assert_transcript(_transcript(
        f"SELECT r.id FROM reviews r WHERE r.long OR {KIND} OR {LONG}",
        kind=("r4",), long=("r1",)), """\
--- SELECT r.id FROM reviews r WHERE r.long OR AI_FILTER(PROMPT('kind: {0}', r.body)) OR
    AI_FILTER(PROMPT('long: {0}', r.body)) ---
plan
  __quail_answer_2 = ai_filter('long: {0}', r.body), precondition: r.long IS NOT TRUE
      AND __quail_answer_1 IS NOT TRUE, inline_predicate: r.long OR __quail_answer_1 OR
      __quail_answer_2, returns: []
  __quail_answer_1 = ai_filter('kind: {0}', r.body)
asked 5 of 12
  'long: {0}': r1 TRUE, r2 FALSE, r4 FALSE
  'kind: {0}': r2 FALSE, r4 TRUE
rows 5
  r0
  r1
  r3
  r4
  r5
""")
    assert set(_chains(caplog)) == {"filter (2 predicates)"}


def test_a_classification_after_an_or_of_two_ai_filters_shares_its_pass(caplog):
    caplog.set_level("INFO", logger="quail")
    assert_transcript(_transcript(
        f"SELECT r.id, {TONE} AS t FROM reviews r WHERE {KIND} OR {LONG}",
        kind=("r0", "r3"), long=("r2", "r3", "r4")), """\
--- SELECT r.id, AI_CLASSIFY(PROMPT('tone: {0}', r.body), ['a', 'b']) AS t FROM reviews
    r WHERE AI_FILTER(PROMPT('kind: {0}', r.body)) OR AI_FILTER(PROMPT('long: {0}',
    r.body)) ---
plan
  t = ai_classify('tone: {0}', r.body, make_array('a', 'b'))
  __quail_answer_2 = ai_filter('long: {0}', r.body), precondition: __quail_answer_1 IS
      NOT TRUE, inline_predicate: __quail_answer_1 OR __quail_answer_2, returns: []
  __quail_answer_1 = ai_filter('kind: {0}', r.body)
asked 14 of 16
  'kind: {0}': r0 TRUE, r1 FALSE, r2 FALSE, r3 TRUE, r4 FALSE, r5 FALSE
  'tone: {0}': r0 'a', r2 'a', r3 'b', r4 'a'
  'long: {0}': r1 FALSE, r2 TRUE, r4 TRUE, r5 FALSE
rows 4
  r0, 'a'
  r2, 'a'
  r3, 'b'
  r4, 'a'
""")
    assert "filter ×2 → classify over r" in _chains(caplog)


def test_a_classification_after_an_or_of_a_column_and_an_ai_filter_shares_its_pass(
        caplog):
    caplog.set_level("INFO", logger="quail")
    assert_transcript(_transcript(
        f"SELECT r.id, {TONE} AS t FROM reviews r WHERE r.long OR {KIND}"), """\
--- SELECT r.id, AI_CLASSIFY(PROMPT('tone: {0}', r.body), ['a', 'b']) AS t FROM reviews
    r WHERE r.long OR AI_FILTER(PROMPT('kind: {0}', r.body)) ---
plan
  t = ai_classify('tone: {0}', r.body, make_array('a', 'b'))
  __quail_answer_1 = ai_filter('kind: {0}', r.body), precondition: r.long IS NOT TRUE,
      inline_predicate: r.long OR __quail_answer_1, returns: []
asked 8 of 11
  'tone: {0}': r0 'a', r2 'a', r3 'b', r4 'a', r5 'b'
  'kind: {0}': r1 FALSE, r2 TRUE, r4 TRUE
rows 5
  r0, 'a'
  r2, 'a'
  r3, 'b'
  r4, 'a'
  r5, 'b'
""")
    assert "filter → classify over r" in _chains(caplog)


def test_a_guarded_classification_shares_a_pass_with_a_map_and_the_filter_after_them(
        caplog):
    caplog.set_level("INFO", logger="quail")
    assert_transcript(_transcript(
        f"SELECT r.id, CASE WHEN r.long THEN {TONE} END AS t, {MAP} AS s "
        f"FROM reviews r WHERE {EXTRACT}['w'] <> 'b1'"), """\
--- SELECT r.id, CASE WHEN r.long THEN AI_CLASSIFY(PROMPT('tone: {0}', r.body), ['a',
    'b']) END AS t, AI_MAP(r.body, 'Summarize.') AS s FROM reviews r WHERE
    AI.EXTRACT(r.body, {'w': 'Which word?'})['w'] <> 'b1' ---
plan
  __quail_call_1 = ai_classify('tone: {0}', r.body, make_array('a', 'b')), precondition:
      r.long IS TRUE
  s = ai_map(r.body, 'Summarize.')
  __quail_column_1 = ai_extract(r.body, named_struct('w', 'Which word?')),
      inline_predicate: get_field(__quail_column_1, 'w') != 'b1', returns:
      [__quail_column_1]
asked 14 of 16
  'Which word?': r0 'b0', r1 'b1', r2 'b2', r3 'b3', r4 'b4', r5 'b5'
  'tone: {0}': r0 'a', r3 'b', r5 'b'
  'Summarize.': r0 'summary r0', r2 'summary r2', r3 'summary r3', r4 'summary r4', r5
      'summary r5'
rows 5
  r0, 'a', 'summary r0'
  r2, NULL, 'summary r2'
  r3, 'b', 'summary r3'
  r4, NULL, 'summary r4'
  r5, 'b', 'summary r5'
""")
    assert "extract → quail.filter → classify → map over r" in _chains(caplog)


def test_a_guarded_pipeline_reads_no_row_whose_document_is_null(caplog):
    caplog.set_level("INFO", logger="quail")
    bodies = pa.array(["b0", None, "b2", None, "b4", "b5"])
    assert_transcript(_transcript(
        f"SELECT r.id, CASE WHEN r.long THEN {TONE} END AS t, {MAP} AS s "
        "FROM reviews r", reviews=REVIEWS.set_column(1, "body", bodies)), """\
--- SELECT r.id, CASE WHEN r.long THEN AI_CLASSIFY(PROMPT('tone: {0}', r.body), ['a',
    'b']) END AS t, AI_MAP(r.body, 'Summarize.') AS s FROM reviews r ---
plan
  s = ai_map(r.body, 'Summarize.')
  __quail_call_1 = ai_classify('tone: {0}', r.body, make_array('a', 'b')), precondition:
      r.long IS TRUE
asked 6 of 8
  'tone: {0}': r0 'a', r5 'b'
  'Summarize.': r0 'summary r0', r2 'summary r2', r4 'summary r4', r5 'summary r5'
rows 6
  r0, 'a', 'summary r0'
  r1, NULL, NULL
  r2, NULL, 'summary r2'
  r3, NULL, NULL
  r4, NULL, 'summary r4'
  r5, 'b', 'summary r5'
""")
    assert set(_chains(caplog)) == {"classify → map over r"}


def test_set_attention_asks_guarded_ai_filters_in_one_pipeline(caplog):
    caplog.set_level("INFO", logger="quail")
    config = EngineConfig(model="d1-2b-bf16", device="h100-sxm")
    with Transcripts({"reviews": REVIEWS}, _answers(), config=config) as runs:
        transcript = runs.query(
            f"SELECT r.id, CASE WHEN r.long THEN {KIND} END AS k, "
            f"CASE WHEN NOT r.long THEN {LONG} END AS l FROM reviews r")
    assert_transcript(transcript, """\
--- SELECT r.id, CASE WHEN r.long THEN AI_FILTER(PROMPT('kind: {0}', r.body)) END AS k,
    CASE WHEN NOT r.long THEN AI_FILTER(PROMPT('long: {0}', r.body)) END AS l FROM
    reviews r ---
plan
  __quail_call_2 = ai_filter('long: {0}', r.body), precondition: NOT r.long IS DISTINCT
      FROM Boolean(true) AND Boolean(NULL) IS NOT TRUE AND NOT r.long IS NOT DISTINCT
      FROM Boolean(true) IS NOT FALSE
  __quail_call_1 = ai_filter('kind: {0}', r.body), precondition: r.long IS DISTINCT FROM
      Boolean(true) AND Boolean(NULL) IS NOT TRUE AND r.long IS NOT DISTINCT FROM
      Boolean(true) IS NOT FALSE
asked 10 of 12
  'kind: {0}': r0 TRUE, r1 FALSE, r3 FALSE, r4 TRUE, r5 FALSE
  'long: {0}': r0 FALSE, r1 FALSE, r3 TRUE, r4 TRUE, r5 FALSE
rows 6
  r0, TRUE, NULL
  r1, NULL, FALSE
  r2, NULL, NULL
  r3, FALSE, NULL
  r4, NULL, TRUE
  r5, FALSE, NULL
""")
    assert set(_chains(caplog)) == {"pass group (2 questions)"}


def test_a_condition_reads_an_answer_an_earlier_pipeline_wrote():
    assert_transcript(_transcript(
        f"SELECT r.id FROM reviews r WHERE {KIND} AND "
        "(AI_MAP(r.body, 'Summarize.', 16) = 'summary r0' "
        "OR length(AI_MAP(r.body, 'Other.', 16)) > 10)"), """\
--- SELECT r.id FROM reviews r WHERE AI_FILTER(PROMPT('kind: {0}', r.body)) AND
    (AI_MAP(r.body, 'Summarize.', 16) = 'summary r0' OR length(AI_MAP(r.body, 'Other.',
    16)) > 10) ---
plan
  __quail_column_2 = ai_map(r.body, 'Other.', Int64(16))
  __quail_column_1 = ai_map(r.body, 'Summarize.', Int64(16))
  __quail_answer_1 = ai_filter('kind: {0}', r.body), inline_predicate: __quail_answer_1,
      returns: []
asked 15 of 12
  'Other.': r0 'summary r0', r1 'summary r1', r2 'summary r2', r3 'summary r3', r4
      'summary r4', r5 'summary r5'
  'kind: {0}': r0 TRUE, r1 FALSE, r2 TRUE, r3 FALSE, r4 TRUE, r5 FALSE
  'Summarize.': r0 'summary r0', r2 'summary r2', r4 'summary r4'
rows 1
  r0
""")


def test_an_ai_filter_and_its_negation_in_a_join_return_no_rows():
    assert_transcript(_transcript(
        f"SELECT r.id FROM reviews r JOIN reviews s ON s.id = {TONE} "
        f"AND NOT (AI_MAP(r.body, 'Summarize.', 16) = 'x' OR {KIND}) "
        f"WHERE {KIND}"), """\
--- SELECT r.id FROM reviews r JOIN reviews s ON s.id = AI_CLASSIFY(PROMPT('tone: {0}',
    r.body), ['a', 'b']) AND NOT (AI_MAP(r.body, 'Summarize.', 16) = 'x' OR
    AI_FILTER(PROMPT('kind: {0}', r.body))) WHERE AI_FILTER(PROMPT('kind: {0}', r.body))
    ---
plan
  __quail_answer_1 = ai_filter('kind: {0}', r.body), inline_predicate: __quail_answer_1,
      returns: []
  __quail_call_3 = ai_filter('kind: {0}', r.body), inline_predicate: NOT __quail_call_3,
      returns: []
  __quail_call_2 = ai_map(r.body, 'Summarize.', Int64(16)), inline_predicate:
      __quail_call_2 != 'x'
  __quail_call_1 = ai_classify('tone: {0}', r.body, make_array('a', 'b'))
asked 6 of 12
  'kind: {0}': r0 TRUE, r1 FALSE, r2 TRUE, r3 FALSE, r4 TRUE, r5 FALSE
rows 0
""")


def test_a_guarded_extraction_reads_the_rows_an_ai_join_repeats():
    one_row = _answers()

    def answer(asked, prompt, rows):
        if len(rows) == 2:
            return rows[0] <= rows[1]
        return one_row(asked, prompt, rows)

    with Transcripts({"reviews": REVIEWS}, answer) as runs:
        assert_transcript(runs.query(
            "SELECT r.id, s.id FROM reviews r LEFT JOIN reviews s "
            "ON AI_FILTER(PROMPT('pair: {0} {1}', r.body, s.body)) "
            f"WHERE (({EXTRACT}['w'] IS NULL AND {KIND}) OR r.long) "
            f"AND NOT {LONG}"), """\
--- SELECT r.id, s.id FROM reviews r LEFT JOIN reviews s ON AI_FILTER(PROMPT('pair: {0}
    {1}', r.body, s.body)) WHERE ((AI.EXTRACT(r.body, {'w': 'Which word?'})['w'] IS NULL
    AND AI_FILTER(PROMPT('kind: {0}', r.body))) OR r.long) AND NOT
    AI_FILTER(PROMPT('long: {0}', r.body)) ---
plan
  __quail_call_1 = ai_filter('kind: {0}', __quail_rows_0.column_1)
  __quail_column_1 = ai_extract(__quail_rows_0.column_1, named_struct('w', 'Which
      word?')), precondition: NOT __quail_rows_0.column_2 IS TRUE, returns:
      [__quail_column_1]
  __quail_answer_2 = ai_filter('long: {0}', __quail_rows_0.column_1), inline_predicate:
      NOT __quail_answer_2, returns: []
  __quail_answer_1 = ai_filter('pair: {0} {1}', __quail_outer_l3.__quail_outer_column_1,
      __quail_outer_r3.__quail_outer_column_4), inline_predicate: __quail_answer_1,
      returns: []
asked 46 of 81
  'pair: {0} {1}': r0+r0 TRUE, r0+r1 TRUE, r0+r2 TRUE, r0+r3 TRUE, r0+r4 TRUE, r0+r5
      TRUE, r1+r0 FALSE, r1+r1 TRUE, r1+r2 TRUE, r1+r3 TRUE, r1+r4 TRUE, r1+r5 TRUE,
      r2+r0 FALSE, r2+r1 FALSE, r2+r2 TRUE, r2+r3 TRUE, r2+r4 TRUE, r2+r5 TRUE, r3+r0
      FALSE, r3+r1 FALSE, r3+r2 FALSE, r3+r3 TRUE, r3+r4 TRUE, r3+r5 TRUE, r4+r0 FALSE,
      r4+r1 FALSE, r4+r2 FALSE, r4+r3 FALSE, r4+r4 TRUE, r4+r5 TRUE, r5+r0 FALSE, r5+r1
      FALSE, r5+r2 FALSE, r5+r3 FALSE, r5+r4 FALSE, r5+r5 TRUE
  'long: {0}': r0 FALSE, r1 FALSE, r2 TRUE, r3 TRUE, r4 TRUE, r5 FALSE
  'Which word?': r1 'b1'
  'kind: {0}': r0 TRUE, r1 FALSE, r5 FALSE
rows 7
  r0, r0
  r0, r1
  r0, r2
  r0, r3
  r0, r4
  r0, r5
  r5, r5
""")
