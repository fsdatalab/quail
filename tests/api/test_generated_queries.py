"""Generated AI queries return the rows plain SQL computes for them."""

import pytest
from helpers.generated import Queries, ai_sql, context, plain_sql, sorted_rows

pytest.importorskip("_quail_native")

NUM_QUERIES = 40


@pytest.mark.parametrize("seed", [0, 1, 4, 7, 40])
@pytest.mark.parametrize("optimized", [False, True], ids=["plain", "optimized"])
def test_generated_queries_return_the_rows_plain_sql_computes(
        seed, optimized, monkeypatch):
    monkeypatch.setenv("DATAFUSION_OPTIMIZER_ENABLE_DYNAMIC_FILTER_PUSHDOWN",
                       "true" if optimized else "false")
    session, queried = context(seed, optimized)
    queries = Queries(seed)
    try:
        for _ in range(NUM_QUERIES):
            sql = queries.query()
            expected = sorted_rows(queried.sql(plain_sql(sql)))
            assert sorted_rows(queried.sql(ai_sql(sql))) == expected, sql
    finally:
        session.close()
