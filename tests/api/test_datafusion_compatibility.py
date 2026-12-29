"""Quail combines model answers with SQL expressions and subqueries."""

from contextlib import contextmanager

import pyarrow as pa
import pytest
from helpers.oracle import Oracle, oracle_executor
from helpers.sessions import CONFIG, TOKENIZER

import quail
from quail.api.context import SessionContext

pytest.importorskip("_quail_native")

R = pa.table({
    "id": ["r0", "r1", "r2", "r3"],
    "body": ["a b", "c d", "e f", "g h"],
    "stars": [1, 2, 3, 4],
})
U = pa.table({"id": ["r1", "r2", "u9"], "name": ["x", "y", "z"]})

PROMPT = "PROMPT('q1: {0}', r.body)"
PREDICATE = f"AI.IF({PROMPT})"
CLASSIFY = f"AI.CLASSIFY({PROMPT}, ['a', 'b'])"
SCORE = f"AI.SCORE({PROMPT})"
PAIR = "AI.IF(PROMPT('q1: {0} {1}', r.body, u.name))"

IDS = [("r0",), ("r1",), ("r2",), ("r3",)]


def constant_models():
    """Yield a context and the truth value its model answers, for each value."""
    for truth in (True, False):
        oracle = Oracle(
            filters=lambda *_, truth=truth: truth,
            joins=lambda *_, truth=truth: truth,
            labels=lambda *_: "a",
            scores=lambda *_: 0.5,
        )
        with planted_filters(oracle, R, U) as (_, context):
            yield context, truth


@contextmanager
def planted_filters(oracle, *tables):
    """Yield a session and a context over `tables`, answered by `oracle`."""
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        oracle.catalog = session.catalog
        context = SessionContext(
            session, physical_executor=oracle_executor(oracle))
        for name, table in zip("ru", tables):
            context.register(
                name, quail.DocumentProvider.from_table(table, id_col="id"))
        yield session, context


def _rows(table):
    """Return the table's rows as tuples, by column position."""
    return list(zip(*(column.to_pylist() for column in table.columns)))


def test_subqueries_preserve_model_answers():
    for context, truth in constant_models():
        scalar = context.sql(f"SELECT (SELECT COUNT(*) FROM r WHERE {PREDICATE}) AS n")
        assert _rows(scalar) == [(4 if truth else 0,)]
        correlated = context.sql(
            f"SELECT r.id FROM r WHERE {CLASSIFY} IN (SELECT "
            "AI.CLASSIFY(PROMPT('q1: {0}', u.name), ['a', 'b']) FROM u "
            "WHERE u.id = r.id) ORDER BY r.id")
        assert _rows(correlated) == [("r1",), ("r2",)]
        exists = context.sql(
            f"SELECT r.id FROM r WHERE EXISTS (SELECT 1 FROM u WHERE {PAIR}) "
            "OR r.stars > 3 ORDER BY r.id")
        assert _rows(exists) == (IDS if truth else [("r3",)])
        for negated in (False, True):
            keyword = "NOT EXISTS" if negated else "EXISTS"
            table = context.sql(
                f"SELECT u.id FROM u WHERE {keyword} "
                f"(SELECT 1 FROM r WHERE NOT {PREDICATE}) ORDER BY u.id"
            )
            expected = ["r1", "r2", "u9"] if (truth == negated) else []
            assert table.column(0).to_pylist() == expected, (keyword, truth)


NEGATED = {
    "alone": (f"SELECT r.id FROM r WHERE NOT {PREDICATE}", ["r1", "r3"]),
    "compared with FALSE": (
        f"SELECT r.id FROM r WHERE {PREDICATE} = FALSE", ["r1", "r3"]),
    "beside a second AI.IF in an OR": (
        f"SELECT r.id FROM r WHERE NOT {PREDICATE} "
        "OR AI.IF(PROMPT('q2: {0}', r.body))",
        ["r0", "r1", "r3"],
    ),
    "after another AI filter": (
        "SELECT r.id FROM r WHERE AI.IF(PROMPT('q2: {0}', r.body)) "
        f"AND NOT {PREDICATE}",
        ["r3"],
    ),
    "in an OR": (f"SELECT r.id FROM r WHERE NOT {PREDICATE} OR r.stars = 1",
                 ["r0", "r1", "r3"]),
    "under a LIMIT": (f"SELECT r.id FROM r WHERE NOT {PREDICATE} LIMIT 1", ["r1"]),
}


def test_negated_filters_keep_false_answers_and_skip_unneeded_questions():
    for shape, (query, expected) in NEGATED.items():
        oracle = Oracle(filters={"r": {"q1:": [1, 0, 1, 0], "q2:": [1, 0, 0, 1]}})
        with planted_filters(oracle, R) as (session, context):
            assert sorted(context.sql(query).column(0).to_pylist()) == expected, shape
            if shape == "under a LIMIT":
                # the LIMIT is the filter's fetch: the model stops once a row passes
                plan = session.sql(query).explain()
                assert (
                    "inline_predicate: NOT __quail_answer_1, row_limit: 1" in plan
                ), shape
            if shape == "in an OR":
                # r0 passes on its stars, so the model is not asked about it
                assert ("r", 0) not in oracle.asked, shape


def test_an_outer_join_asks_once_per_row_on_the_preserved_side():
    kept = [("r0", None), ("r2", "y")]
    for join in ("r LEFT JOIN u ON r.id = u.id", "u RIGHT JOIN r ON r.id = u.id"):
        oracle = Oracle(filters={"r": {"q1:": [1, 0, 1, 0]}})
        query = f"SELECT r.id, u.name FROM {join} WHERE {PREDICATE}"
        with planted_filters(oracle, R, U) as (_, context):
            rows = _rows(context.sql(query))
            assert sorted(rows, key=repr) == sorted(kept, key=repr), join
            assert sorted(oracle.asked) == [("r", row) for row in range(4)], join


def test_a_prepared_statements_parameter_in_a_score_test_takes_its_value():
    with planted_filters(Oracle(scores=lambda *_: 0.5), R) as (_, context):
        context.sql(f"PREPARE scored AS SELECT r.id FROM r WHERE {SCORE} > $1")
        # every score is 0.5
        assert sorted(_rows(context.sql("EXECUTE scored(0.4)"))) == IDS
        assert _rows(context.sql("EXECUTE scored(0.6)")) == []


def test_an_ai_filter_that_is_also_selected_asks_the_model_once():
    for negated in (False, True):
        oracle = Oracle(filters={"r": {"q1:": [1, 0, 1, 0]}})
        test = f"NOT {PREDICATE}" if negated else PREDICATE
        with planted_filters(oracle, R) as (_, context):
            table = context.sql(f"SELECT r.id, {PREDICATE} AS k FROM r WHERE {test}")
            ids = ["r1", "r3"] if negated else ["r0", "r2"]
            assert sorted(table.to_pylist(), key=repr) == [
                {"r.id": found, "k": not negated} for found in ids], negated
            assert sorted(oracle.asked) == [("r", row) for row in range(4)], negated


def test_predicates_combine_model_answers_with_other_expressions():
    extract = "AI.EXTRACT(r.body, {'answer': 'Copy the document.'})['answer']"
    for context, truth in constant_models():
        for predicate, expected in (
                (f"{SCORE} > r.stars / 4.0", [("r0",)]),
                (f"{SCORE} > CASE WHEN {CLASSIFY} = 'a' THEN r.stars / 4.0 "
                 "ELSE 0 END", [("r0",)]),
                (f"{SCORE} > 0.4 AND {CLASSIFY} = 'a'", IDS),
                (f"{SCORE} > 0.6 OR {CLASSIFY} = 'b'", []),
                (f"{PREDICATE} AND "
                 "AI.IF(PROMPT('q2: {0}', CAST(r.stars AS VARCHAR)))",
                 IDS if truth else []),
                (f"{CLASSIFY} = 'b' OR r.stars > 3", [("r3",)]),
                (f"{extract} IS NOT NULL OR r.stars > 3", [("r3",)]),
                (f"{CLASSIFY} = 'b' OR {extract} IS NULL", IDS)):
            table = context.sql(f"SELECT r.id FROM r WHERE {predicate} ORDER BY r.id")
            assert _rows(table) == expected, predicate


FALLBACK_COLUMNS = [
    ("AI.CLASSIFY(PROMPT('Rank {0}', CAST(ROW_NUMBER() OVER (ORDER BY r.id) "
     "AS VARCHAR)), ['a', 'b']) AS c", ("a",)),
    ("AI.CLASSIFY(PROMPT('Compare {0} and {1}', r.body, "
     "CAST(r.stars AS VARCHAR)), ['a', 'b']) AS c", ("a",)),
    (f"AI.CLASSIFY(PROMPT('Read {{0}}', UPPER({CLASSIFY})), ['a', 'b']) AS c",
     ("a",)),
]


def test_fallback_columns_are_composable():
    for context, truth in constant_models():
        for expression, values in FALLBACK_COLUMNS:
            table = context.sql(f"SELECT r.id, {expression} FROM r ORDER BY r.id")
            assert _rows(table) == [(row[0], *values) for row in IDS], (
                expression, truth)


def test_fallback_preserves_hint_semantics_and_validates_options():
    for context, truth in constant_models():
        table = context.sql(
            f"SELECT CASE WHEN HINT({PREDICATE}, {{'selectivity': 0.5}}) "
            "THEN 1 ELSE 0 END AS answer FROM r"
        )
        assert table.to_pylist() == [{"answer": int(truth)}] * 4, truth
        with pytest.raises(RuntimeError, match="Unknown option"):
            context.sql(
                f"SELECT NOT HINT({PREDICATE}, {{'unknown': 1}}) AS answer FROM r"
            )


def test_model_calls_need_no_table():
    row = "(AI.IF(PROMPT('Check {0}', 'hello')))"
    for context, truth in constant_models():
        answer = context.sql(f"SELECT {row} AS k")
        assert answer.to_pydict() == {"k": [truth]}
        assert answer.schema.field("k").type == pa.bool_()
        for num_rows in (1, 2):
            table = context.sql("VALUES " + ", ".join([row] * num_rows))
            assert table.column(0).to_pylist() == [truth] * num_rows, (
                num_rows, truth)


def test_user_row_column_is_not_a_generated_identity():
    source = pa.table({"id": ["a", "b"], "body": ["x", "y"], "__quail_row": [1, 1]})
    for context, truth in constant_models():
        context.register("named_rows",
                         quail.DocumentProvider.from_table(source, id_col="id"))
        table = context.sql(
            "SELECT n.id, n.__quail_row FROM named_rows n "
            "WHERE AI.IF(PROMPT('Keep {0}', n.body)) ORDER BY n.id"
        )
        assert _rows(table) == ([("a", 1), ("b", 1)] if truth else []), truth
        table = context.sql(
            "SELECT g.__quail_row FROM (SELECT r.stars AS __quail_row, "
            "STRING_AGG(r.body, ' ') AS body FROM r GROUP BY r.stars) g "
            "WHERE AI.IF(PROMPT('Keep {0}', g.body)) ORDER BY g.__quail_row"
        )
        assert table.column(0).to_pylist() == ([1, 2, 3, 4] if truth else []), truth


def test_generated_names_do_not_shadow_user_columns():
    for context, truth in constant_models():
        table = context.sql(
            "SELECT s.__quail_call_1 AS call_value, "
            "s.__quail_argument_0 AS argument_value, "
            "s.__quail_row AS row_value, "
            "CASE WHEN AI.IF(PROMPT('Keep {0}', CONCAT(s.__quail_expr_0, '!'))) "
            "THEN 1 ELSE 0 END AS answer FROM "
            "(SELECT id AS __quail_call_1, body AS __quail_argument_0, "
            "stars AS __quail_row, body AS __quail_expr_0 FROM r) s "
            "ORDER BY s.__quail_call_1"
        )
        assert table.to_pylist() == [
            {"call_value": f"r{index}", "argument_value": body,
             "row_value": index + 1, "answer": int(truth)}
            for index, body in enumerate(R.column("body").to_pylist())
        ], truth
