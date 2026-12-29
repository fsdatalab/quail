"""EXPLAIN ANALYZE reports measurements for each model region."""

import pyarrow as pa
import pytest
from helpers.oracle import Oracle, oracle_executor
from helpers.sessions import CONFIG, TOKENIZER

import quail

SINGLE = ("SELECT r.id FROM reviews r "
          "WHERE AI_FILTER(PROMPT('q1: {0}', r.body))")
CHAIN = ("WITH kept AS (SELECT r.id, r.body FROM reviews r "
         "WHERE AI_FILTER(PROMPT('q1: {0}', r.body)) ORDER BY r.id LIMIT 2) "
         "SELECT r.id FROM kept r WHERE AI_FILTER(PROMPT('q2: {0}', r.body)) "
         "ORDER BY r.id")


@pytest.fixture
def session():
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        session.register("reviews", quail.DocumentProvider.from_table(pa.table({
            "id": ["r0", "r1", "r2", "r3"],
            "body": [f"document {index} " * 5 for index in range(4)],
        }), id_col="id"))
        yield session


def _run(query):
    return query.run(physical_executor=oracle_executor(Oracle(filters=lambda *_: True)))


def test_analyze_reports_each_regions_actual_input_in_query_order(session):
    query = session.sql(CHAIN)
    query.explain()
    result = _run(query)
    assert result.to_rows() == [("r0",), ("r1",)]
    assert [report["region_id"] for report in result.report["regions"]] == [
        region.region_id for region in query.regions()]
    downstream, upstream = query.measured_regions(result.region_results)
    assert downstream[0] == "model_region_1" and "q2:" in downstream[1]
    assert upstream[0] == "model_region_2" and "q1:" in upstream[1]
    for (_, text), rows in ((downstream, "2"), (upstream, "4")):
        scan = next(line for line in text.splitlines()
                    if line.strip().startswith("Scan "))
        assert scan.split()[4:6] == [rows, rows]


def test_analyze_distinguishes_identical_regions_and_rejects_unknown_ids(session):
    query = session.sql(f"{SINGLE} UNION ALL {SINGLE}")
    first, second = query.regions()
    assert first.region_id != second.region_id
    result = _run(query)
    assert result.count() == 8
    assert set(result.region_results) == {first.region_id, second.region_id}
    executed = result.region_results[second.region_id]
    missing, measured = query.measured_regions({second.region_id: executed})
    assert "not executed (estimated plan):" in missing[1]
    assert "run:" in measured[1]
    with pytest.raises(RuntimeError, match="do not match the query"):
        query.measured_regions({999: executed})
