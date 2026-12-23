"""Generated AI queries return the rows plain SQL computes for them."""

from contextlib import contextmanager

import pytest
from helpers.generated import (
    Queries,
    ai_sql,
    plain_sql,
    tables,
    truth,
)
from helpers.oracle import Oracle, oracle_executor
from helpers.sessions import CONFIG, TOKENIZER

import quail
from quail.api.context import SessionContext
from quail.builtins import LOGICAL_RULES, PHYSICAL_RULES, built_in_registry

pytest.importorskip("_quail_native")

NUM_QUERIES = 40
# Quail's logical rewrites, and the executor's ways to ask fewer rows
QUAIL_RULES = ("merge_repeated_ai_calls", "derive",
               "place_ai_nodes", "semi_join_reduction")
EARLY_STOPS = ("should_stop_answers_early", "should_deduplicate",
               "should_push_down_limit")


@contextmanager
def _context(seed, optimized):
    registry = built_in_registry() if optimized else built_in_registry(
        logical_rules=tuple(rule for rule in LOGICAL_RULES
                            if rule not in QUAIL_RULES),
        physical_rules=tuple(rule for rule in PHYSICAL_RULES
                             if rule not in EARLY_STOPS))
    with quail.Session(CONFIG, tokenizer=TOKENIZER, registry=registry) as session:
        oracle = Oracle(truth=truth)
        oracle.catalog = session.catalog
        context = SessionContext(
            session, physical_executor=oracle_executor(oracle))
        for name, table in tables(seed).items():
            context.register(
                name, quail.DocumentProvider.from_table(table, id_col="id"))
        yield context


def _rows(table):
    rows = zip(*(column.to_pylist() for column in table.columns))
    return sorted(rows, key=repr)


@pytest.mark.parametrize("seed", [0, 1, 4, 7, 40])
def test_generated_queries_match_plain_sql_with_and_without_optimizations(
        seed, monkeypatch):
    queries = Queries(seed)
    cases = [queries.query() for _ in range(NUM_QUERIES)]
    setting = "DATAFUSION_OPTIMIZER_ENABLE_DYNAMIC_FILTER_PUSHDOWN"
    monkeypatch.setenv(setting, "false")
    with _context(seed, False) as plain:
        expected = [_rows(plain.sql(plain_sql(sql))) for sql in cases]
        for sql, rows in zip(cases, expected, strict=True):
            assert _rows(plain.sql(ai_sql(sql))) == rows, sql
    monkeypatch.setenv(setting, "true")
    with _context(seed, True) as optimized:
        for sql, rows in zip(cases, expected, strict=True):
            assert _rows(optimized.sql(ai_sql(sql))) == rows, sql
