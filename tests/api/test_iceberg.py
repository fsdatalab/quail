"""Attach Apache Iceberg catalogs and run SQL and AI queries over their tables."""

from __future__ import annotations

import datetime
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pyarrow as pa
import pytest
from helpers.databases import sqlite_adbc
from helpers.iceberg import LocalIcebergRestCatalog
from helpers.oracle import Oracle, oracle_executor
from helpers.sessions import CONFIG, TOKENIZER

import quail
from quail.common.expressions import CompileError


@pytest.fixture()
def session():
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as value:
        yield value


def _reviews_batches() -> list[pa.Table]:
    return [
        pa.table({
            "id": pa.array(["r0", "r1"], type=pa.string()),
            "day": pa.array(
                [datetime.date(2024, 1, 10), datetime.date(2024, 1, 10)],
                type=pa.date32(),
            ),
            "rating": pa.array([1, 5], type=pa.int64()),
            "body": pa.array(["wants refund now", "great cast"], type=pa.string()),
        }),
        pa.table({
            "id": pa.array(["r2", "r3"], type=pa.string()),
            "day": pa.array(
                [datetime.date(2024, 1, 11), datetime.date(2024, 1, 11)],
                type=pa.date32(),
            ),
            "rating": pa.array([2, 4], type=pa.int64()),
            "body": pa.array(["broken item refund", "solid film"], type=pa.string()),
        }),
    ]


@pytest.fixture()
def catalog(tmp_path):
    local = LocalIcebergRestCatalog(tmp_path / "iceberg", catalog_name="lake")
    local.create_reviews_table("shop", "reviews", _reviews_batches())
    try:
        yield local
    finally:
        local.close()


@pytest.fixture()
def history_catalog(tmp_path):
    """A catalog with three time-separated snapshots and schema evolution."""
    local = LocalIcebergRestCatalog(tmp_path / "history", catalog_name="lake")
    batch1, batch2 = _reviews_batches()
    table = local.create_reviews_table("shop", "reviews", [batch1])
    snap1 = table.current_snapshot()
    time.sleep(0.05)
    table.append(batch2)
    snap2 = table.current_snapshot()
    time.sleep(0.05)
    evolved_batch = pa.table({
        "id": pa.array(["r4"], type=pa.string()),
        "day": pa.array([datetime.date(2024, 1, 12)], type=pa.date32()),
        "rating": pa.array([1], type=pa.int64()),
        "body": pa.array(["late refund needed"], type=pa.string()),
        "region": pa.array(["eu"], type=pa.string()),
    })
    table = local.add_column_and_append("shop", "reviews", "region", evolved_batch)
    snap3 = table.current_snapshot()
    try:
        yield local, (snap1, snap2, snap3)
    finally:
        local.close()


def _attach_rest(
    session,
    catalog: LocalIcebergRestCatalog,
    *,
    name: str | None = None,
    **properties: str,
) -> None:
    session.attach(
        name or catalog.catalog_name,
        quail.Iceberg(
            type="rest",
            uri=catalog.uri,
            warehouse=catalog.warehouse_uri,
            properties=properties or None,
        ),
    )


def _scan_line(plan: str) -> str:
    return next(
        line
        for line in plan.splitlines()
        if "DataSourceExec" in line and "format=iceberg" in line
    )


def test_iceberg_attach_reads_tables_metadata_and_late_namespaces(
    session, catalog
):
    _attach_rest(session, catalog)

    rows = session.sql(
        "SELECT id, rating FROM lake.shop.reviews ORDER BY id"
    ).collect()
    assert rows.to_pydict() == {
        "lake.shop.reviews.id": ["r0", "r1", "r2", "r3"],
        "lake.shop.reviews.rating": [1, 5, 2, 4],
    }

    snapshots = session.sql(
        "SELECT snapshot_id FROM lake.shop.reviews$snapshots"
    ).collect()
    assert snapshots.num_rows == 2

    # A namespace created after Session.attach resolves lazily without re-attaching.
    late_batch = pa.table({"id": pa.array([7, 8], type=pa.int64())})
    catalog.create_simple_table("later", "items", late_batch)
    late = session.sql("SELECT id FROM lake.later.items ORDER BY id").collect()
    assert late.column(0).to_pylist() == [7, 8]

    with pytest.raises(CompileError, match="not found"):
        session.sql("SELECT * FROM lake.shop.missing")
    with pytest.raises(CompileError, match="not found"):
        session.sql("SELECT * FROM lake.missing_ns.reviews")
    with pytest.raises(CompileError, match="Expected 1, 2 or 3 parts"):
        session.sql("SELECT * FROM lake.shop.eu.reviews")


def test_a_literal_table_name_takes_precedence_over_a_metadata_suffix(session, catalog):
    for name in ("reviews$snapshots", "cash$usd"):
        catalog.create_simple_table("shop", name, pa.table({"id": [42]}))
    _attach_rest(session, catalog)
    for name in ("reviews$snapshots", "cash$usd"):
        rows = session.sql(f'SELECT * FROM lake.shop."{name}"').collect()
        assert rows.column(0).to_pylist() == [42]
        history = session.sql(
            f'SELECT snapshot_id FROM lake.shop."{name}$history"'
        ).collect()
        assert history.num_rows == 1


def test_iceberg_pushes_down_filters_projections_and_limits(session, catalog):
    _attach_rest(session, catalog)

    filtered = session.sql(
        "SELECT id FROM lake.shop.reviews "
        "WHERE day = DATE '2024-01-10' AND rating <= 2"
    )
    scan = _scan_line(filtered.explain())
    assert "projection=[id, day, rating]" in scan
    assert "body" not in scan
    assert "day = 2024-01-10" in scan
    assert "rating <= 2" in scan
    assert filtered.collect().column(0).to_pylist() == ["r0"]

    limited = session.sql("SELECT id FROM lake.shop.reviews LIMIT 2")
    limit_scan = _scan_line(limited.explain())
    assert "projection=[id]" in limit_scan
    assert "fetch=2" in limit_scan
    assert limited.collect().num_rows == 2

    # Remove the pruned partition's Parquet file on disk to prove Iceberg skips it.
    table = catalog.catalog.load_table("shop.reviews")
    for task in table.scan(row_filter="day == '2024-01-11'").plan_files():
        Path(task.file.file_path.removeprefix("file://")).unlink()
    kept = session.sql(
        "SELECT id FROM lake.shop.reviews WHERE day = DATE '2024-01-10' ORDER BY id"
    ).collect()
    assert kept.column(0).to_pylist() == ["r0", "r1"]


def test_iceberg_ai_queries_push_non_ai_filters_below_model_region(session, catalog):
    _attach_rest(session, catalog)
    oracle = Oracle(
        truth=lambda kind, question, texts: (
            "refund" if kind == "label" and "refund" in texts[0]
            else "other" if kind == "label"
            else "refund" in texts[0]
        )
    )

    for sql in (
        "SELECT r.id FROM lake.shop.reviews r "
        "WHERE r.day = DATE '2024-01-10' "
        "AND AI.IF(PROMPT('Asks for refund? {0}', r.body)) ORDER BY r.id",
        "SELECT r.id FROM lake.shop.reviews r "
        "WHERE AI.IF(PROMPT('Asks for refund? {0}', r.body)) "
        "AND r.day = DATE '2024-01-10' ORDER BY r.id",
        "WITH jan10 AS (SELECT id, body FROM lake.shop.reviews "
        "WHERE day = DATE '2024-01-10') "
        "SELECT j.id FROM jan10 j "
        "WHERE AI.IF(PROMPT('Asks for refund? {0}', j.body)) ORDER BY j.id",
    ):
        query = session.sql(sql)
        plan = query.explain()
        scan = _scan_line(plan)
        assert "day = 2024-01-10" in scan
        rows = query.run(physical_executor=oracle_executor(oracle)).collect()
        assert rows.column(0).to_pylist() == ["r0"]

    classify = session.sql(
        "SELECT r.id, "
        "AI.CLASSIFY(PROMPT('Kind? {0}', r.body), ['refund', 'other']) AS k "
        "FROM lake.shop.reviews r WHERE r.rating <= 2 ORDER BY r.id"
    )
    classify_plan = classify.explain()
    assert "rating <= 2" in _scan_line(classify_plan)
    assert not re.search(
        r"SharedInputExec: numbered\n\s+RepartitionExec: partitioning=RoundRobinBatch",
        classify_plan,
    )
    result = classify.run(physical_executor=oracle_executor(oracle)).collect()
    assert result.to_pydict() == {"r.id": ["r0", "r2"], "k": ["refund", "refund"]}

    cast_query = session.sql(
        "SELECT r.id FROM lake.shop.reviews r "
        "WHERE r.day = DATE '2024-01-10' "
        "AND AI.IF(PROMPT('Low rating? {0}', CAST(r.rating AS VARCHAR)))"
    )
    cast_plan = cast_query.explain()
    assert "day = 2024-01-10" in _scan_line(cast_plan)
    assert "RoundRobinBatch" not in cast_plan


def test_iceberg_time_travel_by_snapshot_id_and_timestamp(session, history_catalog):
    local, (snap1, snap2, snap3) = history_catalog
    _attach_rest(session, local)

    def ids(clause: str, dialect: str = "snowflake") -> list[str]:
        rows = session.sql(
            f"SELECT id FROM lake.shop.reviews {clause} ORDER BY id",
            dialect=dialect,
        ).collect()
        return rows.column(0).to_pylist()

    def iso_utc(ms: int) -> str:
        dt = datetime.datetime.fromtimestamp(ms / 1000.0, tz=datetime.timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    assert ids("") == ["r0", "r1", "r2", "r3", "r4"]
    assert ids(f"VERSION AS OF {snap1.snapshot_id}") == ["r0", "r1"]
    assert ids(f"VERSION AS OF {snap2.snapshot_id}") == ["r0", "r1", "r2", "r3"]
    assert ids(f"VERSION AS OF {snap3.snapshot_id}") == ["r0", "r1", "r2", "r3", "r4"]
    assert ids(f"VERSION AS OF {snap1.snapshot_id}", dialect="bq") == ["r0", "r1"]

    t1_iso = iso_utc(snap1.timestamp_ms)
    t2_iso = iso_utc(snap2.timestamp_ms)
    mid_12_iso = iso_utc((snap1.timestamp_ms + snap2.timestamp_ms) // 2)
    t2_plus_1h = iso_utc(snap2.timestamp_ms + 3_600_000)

    assert ids(f"TIMESTAMP AS OF '{t1_iso}'") == ["r0", "r1"]
    assert ids(f"TIMESTAMP AS OF '{mid_12_iso}'") == ["r0", "r1"]
    assert ids(f"TIMESTAMP AS OF '{t2_iso}'") == ["r0", "r1", "r2", "r3"]
    assert ids(f"TIMESTAMP AS OF {snap2.timestamp_ms / 1000.0:.3f}") == [
        "r0", "r1", "r2", "r3",
    ]
    assert ids(f"FOR SYSTEM_TIME AS OF '{t1_iso}'") == ["r0", "r1"]
    assert ids(
        f"TIMESTAMP AS OF TIMESTAMP '{t2_plus_1h}' - INTERVAL '1 hour'"
    ) == ["r0", "r1", "r2", "r3"]
    assert ids(f"TIMESTAMP AS OF '{t1_iso}'", dialect="bq") == ["r0", "r1"]

    # Alternating snapshots never return a wrong snapshot from the metadata cache.
    assert ids("") == ["r0", "r1", "r2", "r3", "r4"]
    assert ids(f"VERSION AS OF {snap1.snapshot_id}") == ["r0", "r1"]
    assert ids(f"VERSION AS OF {snap2.snapshot_id}") == ["r0", "r1", "r2", "r3"]
    assert ids("") == ["r0", "r1", "r2", "r3", "r4"]

    # Pushdown still reaches the Iceberg scan on time-travel queries.
    explained = session.sql(
        f"SELECT id FROM lake.shop.reviews VERSION AS OF {snap2.snapshot_id} "
        "WHERE day = DATE '2024-01-10' AND rating <= 2"
    ).explain()
    scan = _scan_line(explained)
    assert "projection=[id, day, rating]" in scan
    assert "day = 2024-01-10" in scan
    assert "rating <= 2" in scan
    limited_plan = session.sql(
        f"SELECT id FROM lake.shop.reviews VERSION AS OF {snap2.snapshot_id} LIMIT 1"
    ).explain()
    limited_scan = _scan_line(limited_plan)
    assert "projection=[id]" in limited_scan
    assert "fetch=1" in limited_scan


def test_scalar_subqueries_count_each_snapshot_independently(session, history_catalog):
    local, (first, second, _) = history_catalog
    literal = f"reviews${first.snapshot_id}"
    local.create_reviews_table("shop", literal, [_reviews_batches()[0].slice(0, 1)])
    _attach_rest(session, local)
    table = "lake.shop.reviews"
    rows = session.sql(f"""
        SELECT
          (SELECT count(*) FROM {table} VERSION AS OF {first.snapshot_id}) AS a,
          (SELECT count(*) FROM {table} VERSION AS OF {second.snapshot_id}) AS b,
          (SELECT count(*) FROM lake.shop."{literal}") AS c
    """).collect()
    assert rows.to_pydict() == {"a": [2], "b": [4], "c": [1]}


def test_a_fractional_second_never_reads_a_later_snapshot(session, history_catalog):
    local, (_, second, _) = history_catalog
    _attach_rest(session, local)
    seconds, ms = divmod(second.timestamp_ms - 1, 1000)
    before = f"{seconds}.{ms:03}999999"
    for cutoff in (f"{seconds}.{ms:03}8", before, f"CAST('{before}' AS DECIMAL(20,9))"):
        rows = session.sql(
            f"SELECT count(*) FROM lake.shop.reviews TIMESTAMP AS OF {cutoff}"
        ).collect()
        assert rows.column(0).to_pylist() == [2]


def test_iceberg_time_travel_preserves_historical_schema_and_errors_cleanly(
    session, history_catalog
):
    local, (snap1, _snap2, _snap3) = history_catalog
    _attach_rest(session, local)

    old_table = session.sql(
        f"SELECT * FROM lake.shop.reviews VERSION AS OF {snap1.snapshot_id} ORDER BY id"
    ).collect()
    assert [name.rsplit(".", 1)[-1] for name in old_table.schema.names] == [
        "id", "day", "rating", "body",
    ]
    with pytest.raises(CompileError, match="region"):
        session.sql(
            f"SELECT region FROM lake.shop.reviews VERSION AS OF {snap1.snapshot_id}"
        )

    current = session.sql(
        "SELECT id, region FROM lake.shop.reviews ORDER BY id"
    ).collect()
    assert current.to_pydict() == {
        "lake.shop.reviews.id": ["r0", "r1", "r2", "r3", "r4"],
        "lake.shop.reviews.region": [None, None, None, None, "eu"],
    }

    before_first = datetime.datetime.fromtimestamp(
        (snap1.timestamp_ms - 10_000) / 1000.0, tz=datetime.timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    with pytest.raises(CompileError, match="No snapshot found"):
        session.sql(
            f"SELECT id FROM lake.shop.reviews TIMESTAMP AS OF '{before_first}'"
        )
    with pytest.raises(CompileError, match="Snapshot id 9999 not found"):
        session.sql("SELECT id FROM lake.shop.reviews VERSION AS OF 9999")
    with pytest.raises(CompileError, match="named tags and branches are not supported"):
        session.sql("SELECT id FROM lake.shop.reviews VERSION AS OF 'v1'")
    with pytest.raises(CompileError, match="Unsupported time-travel clause"):
        session.sql("SELECT id FROM lake.shop.reviews AT (OFFSET => -60)")


def test_iceberg_time_travel_self_join_and_ai_queries_keep_snapshots_independent(
    session, history_catalog
):
    local, (snap1, _snap2, _snap3) = history_catalog
    _attach_rest(session, local)

    # Plain SQL self-join: rows added since snap1.
    added = session.sql(f"""
        SELECT cur.id
        FROM lake.shop.reviews cur
        LEFT JOIN lake.shop.reviews VERSION AS OF {snap1.snapshot_id} old
          ON cur.id = old.id
        WHERE old.id IS NULL
        ORDER BY cur.id
    """).collect()
    assert added.column(0).to_pylist() == ["r2", "r3", "r4"]

    oracle = Oracle(truth=lambda kind, question, texts: "refund" in texts[0])

    # AI.IF over an old snapshot pushes non-AI filter down and reads only old rows.
    old_ai = session.sql(f"""
        SELECT r.id
        FROM lake.shop.reviews VERSION AS OF {snap1.snapshot_id} r
        WHERE r.rating <= 2
          AND AI.IF(PROMPT('Asks for refund? {{0}}', r.body))
        ORDER BY r.id
    """)
    assert "rating <= 2" in _scan_line(old_ai.explain())
    old_ai_rows = old_ai.run(physical_executor=oracle_executor(oracle)).collect()
    assert old_ai_rows.column(0).to_pylist() == ["r0"]

    # AI.IF self-join of current vs. old snapshot must never merge scans in share_scans
    # or SharedInputExec.
    ai_self_join = session.sql(f"""
        SELECT cur.id
        FROM lake.shop.reviews cur
        JOIN lake.shop.reviews VERSION AS OF {snap1.snapshot_id} old
          ON cur.rating = old.rating
        WHERE AI.IF(PROMPT('Asks for refund? {{0}}', cur.body))
          AND AI.IF(PROMPT('Asks for refund? {{0}}', old.body))
        ORDER BY cur.id
    """)
    ai_self_join_rows = ai_self_join.run(
        physical_executor=oracle_executor(oracle)
    ).collect()
    assert ai_self_join_rows.column(0).to_pylist() == ["r0", "r4"]

    # Two-input AI join inside one ModelRegion keeps current and old snapshots distinct.
    pair_oracle = Oracle(
        truth=lambda kind, question, texts: (
            "refund" in texts[0] and "refund" in texts[1]
        )
    )
    ai_pair_join = session.sql(f"""
        SELECT cur.id, old.id
        FROM lake.shop.reviews cur
        JOIN lake.shop.reviews VERSION AS OF {snap1.snapshot_id} old
          ON cur.rating = old.rating
        WHERE AI.IF(PROMPT('Both refunds? {{0}} / {{1}}', cur.body, old.body))
        ORDER BY cur.id
    """)
    pair_rows = ai_pair_join.run(
        physical_executor=oracle_executor(pair_oracle)
    ).collect()
    assert pair_rows.to_pydict() == {
        "cur.id": ["r0", "r4"],
        "old.id": ["r0", "r0"],
    }


def test_time_travel_clauses_are_rejected_on_non_iceberg_tables(
    session, catalog, tmp_path
):
    session.register("local_reviews", _reviews_batches()[0], id_col="id")
    for sql in (
        "SELECT id FROM local_reviews VERSION AS OF 1",
        "SELECT id FROM local_reviews TIMESTAMP AS OF '2024-01-10 00:00:00'",
        "SELECT id FROM local_reviews FOR SYSTEM_TIME AS OF '2024-01-10 00:00:00'",
        "WITH c AS (SELECT id FROM local_reviews) SELECT id FROM c VERSION AS OF 1",
    ):
        with pytest.raises(CompileError, match="only supported for attached Iceberg"):
            session.sql(sql)

    _attach_rest(session, catalog)
    with pytest.raises(CompileError, match="only supported for attached Iceberg"):
        session.sql("SELECT * FROM lake.shop.reviews$snapshots VERSION AS OF 1")

    db_path = tmp_path / "shop.db"
    with closing(sqlite3.connect(db_path, autocommit=True)) as connection:
        connection.execute("CREATE TABLE feedback (id TEXT)")
        connection.execute("INSERT INTO feedback VALUES ('r0')")
    session.attach("shop", sqlite_adbc(db_path))
    with pytest.raises(CompileError, match="only supported for attached Iceberg"):
        session.sql("SELECT id FROM shop.feedback VERSION AS OF 1")


def test_iceberg_metadata_cache_reuses_loaded_metadata_and_respects_zero_ttl(
    session, catalog
):
    _attach_rest(session, catalog)
    assert catalog.load_table_calls == 0
    before = session.sql("SELECT COUNT(*) FROM lake.shop.reviews").collect()
    assert before.column(0).to_pylist() == [4]
    assert catalog.load_table_calls == 1

    # Repeated queries within TTL hit TableCache without calling the REST catalog again.
    again = session.sql("SELECT COUNT(*) FROM lake.shop.reviews").collect()
    assert again.column(0).to_pylist() == [4]
    assert catalog.load_table_calls == 1

    # Setting metadata-cache-ttl-ms=0 reloads metadata on every planning pass.
    _attach_rest(session, catalog, name="lake_fresh", **{"metadata-cache-ttl-ms": "0"})
    query = session.sql("SELECT COUNT(*) FROM lake_fresh.shop.reviews")
    loads = catalog.load_table_calls
    fresh1 = query.collect()
    assert fresh1.column(0).to_pylist() == [4]
    after_fresh1 = catalog.load_table_calls
    assert after_fresh1 == loads + 1
    fresh2 = session.sql("SELECT COUNT(*) FROM lake_fresh.shop.reviews").collect()
    assert fresh2.column(0).to_pylist() == [4]
    assert catalog.load_table_calls > after_fresh1


def test_an_iceberg_view_refreshes_current_rows_but_keeps_a_pinned_snapshot(
    session, catalog,
):
    _attach_rest(session, catalog, **{"metadata-cache-ttl-ms": "0"})
    table = catalog.catalog.load_table("shop.reviews")
    snapshot = table.current_snapshot().snapshot_id
    session.sql("CREATE VIEW live AS SELECT id FROM lake.shop.reviews").collect()
    session.sql(
        "CREATE VIEW history AS SELECT snapshot_id FROM lake.shop.reviews$snapshots"
    ).collect()
    session.sql(
        "CREATE VIEW pinned AS SELECT id FROM lake.shop.reviews "
        f"VERSION AS OF {snapshot}"
    ).collect()
    table.append(_reviews_batches()[0])
    assert session.sql("SELECT * FROM live").collect().num_rows == 6
    assert session.sql("SELECT * FROM pinned").collect().num_rows == 4
    assert session.sql("SELECT * FROM history").collect().num_rows == 3


@pytest.mark.parametrize("credentials", [
    {"config": {"s3.session-token": "temporary"}},
    {"config": {"gcs.oauth2.token": "temporary"}},
    {"config": {"adls.sas-token.account": "temporary"}},
    {"storage-credentials": [
        {"prefix": "s3://bucket/", "config": {"s3.session-token": "temporary"}},
    ]},
])
def test_queries_refresh_temporary_storage_credentials(session, catalog, credentials):
    catalog.table_credentials = credentials
    _attach_rest(session, catalog)
    query = "SELECT count(*) FROM lake.shop.reviews"
    assert session.sql(query).collect().column(0).to_pylist() == [4]
    loads = catalog.load_table_calls
    assert session.sql(query).collect().column(0).to_pylist() == [4]
    assert catalog.load_table_calls > loads


def test_sql_catalog_initialization_requires_consent(session, tmp_path):
    path = tmp_path / "catalog.db"
    path.touch()
    uri = f"sqlite://{path}"
    with pytest.raises(RuntimeError) as error:
        session.attach("lake", quail.Iceberg(type="sql", uri=uri))
    if "iceberg-sql" in str(error.value):
        pytest.skip("requires the iceberg-sql feature")
    assert "sql.allow-catalog-init" in str(error.value)
    with pytest.raises(RuntimeError, match="sql.allow-catalog-init"):
        session.attach("lake", quail.Iceberg(
            type="sql", uri=uri, properties={"sql.allow-catalog-init": "false"},
        ))
    assert path.read_bytes() == b""

    session.attach("lake", quail.Iceberg(
        type="sql", uri=uri, properties={"sql.allow-catalog-init": "true"},
    ))
    with closing(sqlite3.connect(path)) as connection:
        tables = connection.execute("SELECT name FROM sqlite_schema WHERE type='table'")
        assert {name for (name,) in tables} == {
            "iceberg_tables", "iceberg_namespace_properties",
        }


@pytest.mark.parametrize("option", ["uri", "warehouse"])
def test_catalog_errors_hide_query_parameters(session, option):
    uri = "http://127.0.0.1:1/catalog?token=private_token_value"
    if option == "uri":
        source = quail.Iceberg(properties={"uri": uri})
    else:
        source = quail.Iceberg(
            uri="http://127.0.0.1:1",
            warehouse="s3://bucket/path?signature=private_token_value",
        )
    assert "private_token_value" not in repr(source)
    with pytest.raises(RuntimeError, match="Cannot open Iceberg") as error:
        session.attach("bad", source)
    assert "private_token_value" not in str(error.value)


def test_iceberg_validation_errors_and_secret_redaction(session, catalog):
    with pytest.raises(ValueError, match="Unsupported Iceberg catalog type"):
        quail.Iceberg(type="unknown", uri="http://localhost")
    with pytest.raises(ValueError, match="requires a uri"):
        quail.Iceberg(type="rest")
    with pytest.raises(TypeError, match="Session.attach"):
        session.register(
            "reviews",
            quail.Iceberg(
                type="rest", uri=catalog.uri, warehouse=catalog.warehouse_uri
            ),
        )

    secret_source = quail.Iceberg(
        type="rest",
        uri="http://reader:supersecret@127.0.0.1:1",
        warehouse="s3://bucket/wh",
        properties={
            "token": "tok_secret_value",
            "s3.secret-access-key": "aws_secret_value",
        },
    )
    assert "supersecret" not in repr(secret_source)
    assert "tok_secret_value" not in repr(secret_source)
    assert "aws_secret_value" not in repr(secret_source)

    with pytest.raises(RuntimeError, match="Cannot open Iceberg rest catalog") as error:
        session.attach("bad", secret_source)
    assert "supersecret" not in str(error.value)
    assert "tok_secret_value" not in str(error.value)
    assert "aws_secret_value" not in str(error.value)

    with pytest.raises(RuntimeError, match="iceberg-glue"):
        session.attach("glue_cat", quail.Iceberg(type="glue", warehouse="s3://bucket/wh"))

    _attach_rest(session, catalog)
    with pytest.raises(RuntimeError, match="already attached"):
        _attach_rest(session, catalog)
    with pytest.raises(RuntimeError, match="read-only"):
        session.sql("CREATE TABLE lake.shop.created (id INT)").collect()
