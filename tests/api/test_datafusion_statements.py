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


def test_an_aggregate_filter_counts_the_rows_its_test_keeps(context):
    result = context.sql(
        "SELECT COUNT(*) FILTER (WHERE AI.IF(PROMPT('q1: {0}', r.body))) AS n "
        "FROM reviews r")
    assert result.to_pylist() == [{"n": 3}]
    result = context.sql(
        "SELECT COUNT(*) FILTER (WHERE r.id <> 'r1') AS n FROM reviews r")
    assert result.to_pylist() == [{"n": 3}]


def test_create_table_as_registers_its_rows_only_when_run(context):
    result = context.sql(
        "CREATE TABLE kept AS SELECT r.id FROM reviews r "
        "WHERE AI.IF(PROMPT('q1: {0}', r.body))")
    assert result.num_rows == 0
    assert context.sql("SELECT id FROM kept ORDER BY id").column(0).to_pylist() == [
        "r0", "r2", "r3"]
    # DataFusion, not Quail's Python catalog, owns the created table.
    assert "kept" not in context.session.catalog.providers
    context.sql("DROP TABLE kept")
    with pytest.raises(RuntimeError, match="kept.*not found"):
        context.sql("SELECT * FROM kept")
    # planning a CREATE TABLE does not run it
    context.region_plans(
        "CREATE TABLE planned AS SELECT r.id FROM reviews r "
        "WHERE AI.IF(PROMPT('q1: {0}', r.body))")
    with pytest.raises(RuntimeError, match="planned.*not found"):
        context.sql("SELECT * FROM planned")


def test_create_view_and_set_use_the_same_session(context):
    context.sql("CREATE VIEW all_reviews AS SELECT id FROM reviews")
    result = context.sql("SELECT COUNT(*) AS n FROM all_reviews")
    assert result.to_pylist() == [{"n": 4}]
    context.sql("SET datafusion.catalog.information_schema = true")
    context.sql("SET datafusion.execution.target_partitions = 1")
    value = context.sql("SHOW datafusion.execution.target_partitions")
    assert value.column(1).to_pylist() == ["1"]
    context.sql("DROP VIEW all_reviews")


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


def test_a_local_session_refuses_types_nested_past_62_levels(context):
    nested = "SELECT CAST(NULL AS " + "ARRAY<" * 62 + "INT" + ">" * 62 + ") AS a"
    assert context.sql(nested).to_pylist() == [{"a": None}]
    for depth in [63, 64, 65, 1_000, 10_000, 100_000]:
        deep = "SELECT CAST(NULL AS " + "ARRAY<" * depth + "INT" + ">" * depth + ")"
        with pytest.raises(Exception, match="more than 62 deep"):
            context.sql(deep)


def test_a_failed_create_or_replace_keeps_the_table_and_its_rows(context):
    context.sql("CREATE TABLE made AS SELECT value AS n FROM generate_series(0, 9)")
    with pytest.raises(Exception, match="(?i)divide by zero"):
        context.sql("CREATE OR REPLACE TABLE made AS SELECT 10 / n AS n FROM made")
    with pytest.raises(Exception, match="(?i)divide by zero"):
        context.sql("UPDATE made SET n = 10 / (n - 5)")
    counted = context.sql("SELECT count(*) AS c, sum(n) AS s FROM made")
    assert counted.to_pylist() == [{"c": 10, "s": 45}]
