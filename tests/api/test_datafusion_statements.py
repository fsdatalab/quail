"""DataFusion parses and executes statements around Quail's model work."""

import pyarrow as pa
import pytest
from helpers.oracle import Oracle, oracle_executor
from helpers.sessions import CONFIG, TOKENIZER

import quail
from quail.api.context import SessionContext


@pytest.fixture()
def context():
    session = quail.Session(CONFIG, tokenizer=TOKENIZER)
    oracle = Oracle(filters={"r": {"q1:": [1, 0, 1, 1]}})
    oracle.catalog = session.catalog
    context = SessionContext(session, physical_executor=oracle_executor(oracle))
    context.register("reviews", quail.DocumentProvider.from_table(pa.table({
        "id": ["r0", "r1", "r2", "r3"],
        "body": ["good ending", "slow pacing", "great cast", "weak ending"],
    }), id_col="id"))
    yield context
    session.close()


def test_an_aggregate_filter_counts_only_the_model_matches(context):
    result = context.sql(
        "SELECT split_part(r.body, ' ', 2) AS topic, "
        "COUNT(*) FILTER (WHERE AI.IF(PROMPT('q1: {0}', r.body))) AS n "
        "FROM reviews r GROUP BY topic ORDER BY topic")
    assert result.to_pydict() == {"topic": ["cast", "ending", "pacing"], "n": [1, 2, 0]}


def test_create_table_as_registers_its_rows_only_when_run(context):
    result = context.sql(
        "CREATE TABLE kept AS SELECT r.id FROM reviews r "
        "WHERE AI.IF(PROMPT('q1: {0}', r.body))")
    assert result.num_rows == 0
    assert context.sql("SELECT id FROM kept ORDER BY id").column(0).to_pylist() == [
        "r0", "r2", "r3"]
    # planning a CREATE TABLE does not run it
    context.region_plans(
        "CREATE TABLE planned AS SELECT r.id FROM reviews r "
        "WHERE AI.IF(PROMPT('q1: {0}', r.body))")
    with pytest.raises(RuntimeError, match="planned.*not found"):
        context.sql("SELECT * FROM planned")


def test_explaining_a_write_and_matching_no_rows_leave_the_table_unchanged(context):
    context.sql("CREATE TABLE t AS SELECT 1 AS id UNION ALL SELECT 2")
    context.sql("EXPLAIN DELETE FROM t")
    context.sql("EXPLAIN UPDATE t SET id = 3")
    deleted = context.sql("DELETE FROM t WHERE 1 = 0")
    assert deleted.column(0).to_pylist() == [0]
    with pytest.raises(RuntimeError, match="subquery"):
        context.sql("UPDATE t SET id = 4 WHERE id IN (SELECT id FROM t WHERE id = 1)")
    assert context.sql("SELECT id FROM t ORDER BY id").column(0).to_pylist() == [1, 2]


def test_a_table_and_a_setting_last_from_one_session_sql_to_the_next():
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        session.register("reviews", pa.table({"id": ["r0", "r1"]}))
        session.sql("CREATE VIEW first_review AS SELECT id FROM reviews "
                    "WHERE id = 'r0'").run()
        session.sql("SET datafusion.catalog.information_schema = true").run()
        assert session.sql("SELECT id FROM first_review").run().collect() \
            .column(0).to_pylist() == ["r0"]
        # the setting holds: DataFusion lists the session's tables
        tables = session.sql("SELECT table_name FROM information_schema.tables "
                             "WHERE table_name = 'first_review'").run()
        assert tables.collect().num_rows == 1
