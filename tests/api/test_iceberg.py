"""Attach Apache Iceberg catalogs and run SQL and AI queries over their tables."""

from __future__ import annotations

import datetime
import re
import sqlite3
from contextlib import closing

import pyarrow as pa
import pytest
from helpers.databases import sqlite_adbc
from helpers.iceberg import LocalIcebergCatalog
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
    local = LocalIcebergCatalog(tmp_path / "iceberg", catalog_name="lake")
    local.create_table("shop", "reviews", _reviews_batches(), partition_by="day")
    return local


def _attach_local(session, catalog: LocalIcebergCatalog, **properties: str) -> None:
    session.attach(
        catalog.catalog_name,
        quail.Iceberg(
            type="sql",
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
    session, catalog, tmp_path
):
    _attach_local(session, catalog)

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
    assert snapshots.column(0).to_pylist() == [1001]

    # A namespace created after Session.attach resolves lazily without re-attaching.
    late_batch = pa.table({"id": pa.array([7, 8], type=pa.int64())})
    catalog.create_table("later", "items", [late_batch])
    late = session.sql("SELECT id FROM lake.later.items ORDER BY id").collect()
    assert late.column(0).to_pylist() == [7, 8]

    # Bare local filesystem paths without a file:// prefix also resolve cleanly.
    bare = LocalIcebergCatalog(tmp_path / "bare", catalog_name="bare")
    bare.create_table("ns", "t", [late_batch], bare_paths=True)
    session.attach(
        "bare",
        quail.Iceberg(type="sql", uri=bare.uri, warehouse=str(bare.warehouse)),
    )
    bare_count = session.sql("SELECT COUNT(*) FROM bare.ns.t").collect()
    assert bare_count.column(0).to_pylist() == [2]

    with pytest.raises(CompileError, match="not found"):
        session.sql("SELECT * FROM lake.shop.missing")
    with pytest.raises(CompileError, match="not found"):
        session.sql("SELECT * FROM lake.missing_ns.reviews")
    with pytest.raises(CompileError, match="Expected 1, 2 or 3 parts"):
        session.sql("SELECT * FROM lake.shop.eu.reviews")


def test_iceberg_pushes_down_filters_projections_and_limits(session, catalog):
    _attach_local(session, catalog)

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

    # Remove the pruned partition file on disk to prove Iceberg skips reading it.
    pruned_file = catalog.warehouse / "shop" / "reviews" / "data" / "part-0001.parquet"
    pruned_file.unlink()
    kept = session.sql(
        "SELECT id FROM lake.shop.reviews WHERE day = DATE '2024-01-10' ORDER BY id"
    ).collect()
    assert kept.column(0).to_pylist() == ["r0", "r1"]


def test_iceberg_ai_queries_push_non_ai_filters_below_model_region(session, catalog):
    _attach_local(session, catalog)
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


_T1_MS = 1_704_844_800_000  # 2024-01-10T00:00:00Z
_T2_MS = 1_704_931_200_000  # 2024-01-11T00:00:00Z
_T3_MS = 1_705_017_600_000  # 2024-01-12T00:00:00Z


@pytest.fixture()
def history_catalog(tmp_path):
    """A catalog with three main snapshots, schema evolution, a tag, and a branch."""
    local = LocalIcebergCatalog(tmp_path / "history", catalog_name="lake")
    batch1, batch2 = _reviews_batches()
    local.create_table(
        "shop",
        "reviews",
        [batch1],
        partition_by="day",
        snapshot_id=1001,
        timestamp_ms=_T1_MS,
    )
    local.create_ref("shop", "reviews", "v1", 1001, ref_type="tag")
    local.append_snapshot(
        "shop",
        "reviews",
        [batch2],
        snapshot_id=1002,
        timestamp_ms=_T2_MS,
    )
    staging_batch = pa.table({
        "id": pa.array(["r_stage"], type=pa.string()),
        "day": pa.array([datetime.date(2024, 1, 11)], type=pa.date32()),
        "rating": pa.array([1], type=pa.int64()),
        "body": pa.array(["staging refund request"], type=pa.string()),
    })
    local.append_snapshot(
        "shop",
        "reviews",
        [staging_batch],
        snapshot_id=2001,
        timestamp_ms=_T2_MS + 43_200_000,
        branch="staging",
        parent_snapshot_id=1001,
    )
    evolved_batch = pa.table({
        "id": pa.array(["r4"], type=pa.string()),
        "day": pa.array([datetime.date(2024, 1, 12)], type=pa.date32()),
        "rating": pa.array([1], type=pa.int64()),
        "body": pa.array(["late refund needed"], type=pa.string()),
        "region": pa.array(["eu"], type=pa.string()),
    })
    local.append_snapshot(
        "shop",
        "reviews",
        [evolved_batch],
        snapshot_id=1003,
        timestamp_ms=_T3_MS,
    )
    return local


def test_iceberg_time_travel_by_id_tag_branch_and_timestamp(
    session, history_catalog
):
    _attach_local(session, history_catalog)

    def ids(clause: str, dialect: str = "snowflake") -> list[str]:
        rows = session.sql(
            f"SELECT id FROM lake.shop.reviews {clause} ORDER BY id",
            dialect=dialect,
        ).collect()
        return rows.column(0).to_pylist()

    # Snapshot ids (current vs historical, plus optional FOR keyword)
    assert ids("") == ["r0", "r1", "r2", "r3", "r4"]
    assert ids("VERSION AS OF 1001") == ["r0", "r1"]
    assert ids("FOR VERSION AS OF 1001") == ["r0", "r1"]
    assert ids("VERSION AS OF 1002") == ["r0", "r1", "r2", "r3"]
    assert ids("VERSION AS OF 1003") == ["r0", "r1", "r2", "r3", "r4"]

    # Tags and branches (in both Snowflake and BigQuery dialects)
    assert ids("VERSION AS OF 'v1'") == ["r0", "r1"]
    assert ids("FOR VERSION AS OF 'v1'") == ["r0", "r1"]
    assert ids("VERSION AS OF 'v1'", dialect="bq") == ["r0", "r1"]
    assert ids("VERSION AS OF 'staging'") == ["r0", "r1", "r_stage"]
    assert ids("VERSION AS OF 'main'") == ["r0", "r1", "r2", "r3", "r4"]

    # Timestamps: exact match, between snapshots, tz offset, date, epoch seconds, expr
    assert ids("TIMESTAMP AS OF '2024-01-10T00:00:00Z'") == ["r0", "r1"]
    assert ids("TIMESTAMP AS OF '2024-01-10 12:00:00'") == ["r0", "r1"]
    assert ids("TIMESTAMP AS OF '2024-01-11T02:00:00+02:00'") == [
        "r0", "r1", "r2", "r3",
    ]
    assert ids("TIMESTAMP AS OF '2024-01-11'") == ["r0", "r1", "r2", "r3"]
    assert ids("TIMESTAMP AS OF 1704931200") == ["r0", "r1", "r2", "r3"]
    assert ids("FOR TIMESTAMP AS OF '2024-01-11 00:00:00'") == [
        "r0", "r1", "r2", "r3",
    ]
    assert ids("FOR SYSTEM_TIME AS OF '2024-01-10T12:00:00Z'") == ["r0", "r1"]
    assert ids(
        "TIMESTAMP AS OF TIMESTAMP '2024-01-11 01:00:00' - INTERVAL '1 hour'"
    ) == ["r0", "r1", "r2", "r3"]
    assert ids("TIMESTAMP AS OF '2024-01-10 12:00:00'", dialect="bq") == ["r0", "r1"]

    # Alternating snapshots never return a stale/wrong snapshot from the metadata cache.
    assert ids("") == ["r0", "r1", "r2", "r3", "r4"]
    assert ids("VERSION AS OF 'v1'") == ["r0", "r1"]
    assert ids("VERSION AS OF 'staging'") == ["r0", "r1", "r_stage"]
    assert ids("") == ["r0", "r1", "r2", "r3", "r4"]

    # Pushdown still reaches the Iceberg scan on time-travel queries.
    explained = session.sql(
        "SELECT id FROM lake.shop.reviews VERSION AS OF 1002 "
        "WHERE day = DATE '2024-01-10' AND rating <= 2"
    ).explain()
    scan = _scan_line(explained)
    assert "projection=[id, day, rating]" in scan
    assert "day = 2024-01-10" in scan
    assert "rating <= 2" in scan
    limited_plan = session.sql(
        "SELECT id FROM lake.shop.reviews VERSION AS OF 1002 LIMIT 1"
    ).explain()
    limited_scan = _scan_line(limited_plan)
    assert "projection=[id]" in limited_scan
    assert "fetch=1" in limited_scan


def test_iceberg_time_travel_preserves_historical_schema_and_errors_cleanly(
    session, history_catalog
):
    _attach_local(session, history_catalog)

    old_table = session.sql(
        "SELECT * FROM lake.shop.reviews VERSION AS OF 1001 ORDER BY id"
    ).collect()
    assert [name.rsplit(".", 1)[-1] for name in old_table.schema.names] == [
        "id", "day", "rating", "body",
    ]
    with pytest.raises(CompileError, match="region"):
        session.sql("SELECT region FROM lake.shop.reviews VERSION AS OF 1001")

    current = session.sql(
        "SELECT id, region FROM lake.shop.reviews ORDER BY id"
    ).collect()
    assert current.to_pydict() == {
        "lake.shop.reviews.id": ["r0", "r1", "r2", "r3", "r4"],
        "lake.shop.reviews.region": [None, None, None, None, "eu"],
    }

    # Timestamp before first snapshot, unknown id, unknown ref, unsupported clause
    with pytest.raises(CompileError, match="No snapshot found"):
        session.sql(
            "SELECT id FROM lake.shop.reviews TIMESTAMP AS OF '2024-01-09T23:59:59Z'"
        )
    with pytest.raises(CompileError, match="Snapshot id 9999 not found"):
        session.sql("SELECT id FROM lake.shop.reviews VERSION AS OF 9999")
    with pytest.raises(CompileError, match="Snapshot id -1 not found"):
        session.sql("SELECT id FROM lake.shop.reviews VERSION AS OF -1")
    with pytest.raises(CompileError, match='Snapshot ref "missing" not found'):
        session.sql("SELECT id FROM lake.shop.reviews VERSION AS OF 'missing'")
    with pytest.raises(CompileError, match="Unsupported time-travel clause"):
        session.sql("SELECT id FROM lake.shop.reviews AT (OFFSET => -60)")

    # A snapshot committed externally after caching is still resolved via cache reload.
    extra = pa.table({
        "id": pa.array(["r5"], type=pa.string()),
        "day": pa.array([datetime.date(2024, 1, 13)], type=pa.date32()),
        "rating": pa.array([5], type=pa.int64()),
        "body": pa.array(["new review"], type=pa.string()),
        "region": pa.array(["us"], type=pa.string()),
    })
    history_catalog.append_snapshot(
        "shop", "reviews", [extra], snapshot_id=1004, timestamp_ms=_T3_MS + 60_000
    )
    fresh_rows = session.sql(
        "SELECT id FROM lake.shop.reviews VERSION AS OF 1004 ORDER BY id"
    ).collect()
    assert fresh_rows.column(0).to_pylist() == ["r0", "r1", "r2", "r3", "r4", "r5"]


def test_iceberg_time_travel_self_join_and_ai_queries_keep_snapshots_independent(
    session, history_catalog
):
    _attach_local(session, history_catalog)

    # Plain SQL self-join: rows added since snapshot 1001.
    added = session.sql("""
        SELECT cur.id
        FROM lake.shop.reviews cur
        LEFT JOIN lake.shop.reviews VERSION AS OF 1001 old
          ON cur.id = old.id
        WHERE old.id IS NULL
        ORDER BY cur.id
    """).collect()
    assert added.column(0).to_pylist() == ["r2", "r3", "r4"]

    # Self-join comparing two different historical refs (tag vs branch).
    diff = session.sql("""
        SELECT b.id
        FROM lake.shop.reviews VERSION AS OF 'staging' b
        LEFT JOIN lake.shop.reviews VERSION AS OF 'v1' t
          ON b.id = t.id
        WHERE t.id IS NULL
        ORDER BY b.id
    """).collect()
    assert diff.column(0).to_pylist() == ["r_stage"]

    oracle = Oracle(truth=lambda kind, question, texts: "refund" in texts[0])

    # AI.IF over an old snapshot pushes non-AI filter down and reads only old rows.
    old_ai = session.sql("""
        SELECT r.id
        FROM lake.shop.reviews VERSION AS OF 'v1' r
        WHERE r.rating <= 2
          AND AI.IF(PROMPT('Asks for refund? {0}', r.body))
        ORDER BY r.id
    """)
    assert "rating <= 2" in _scan_line(old_ai.explain())
    old_ai_rows = old_ai.run(physical_executor=oracle_executor(oracle)).collect()
    assert old_ai_rows.column(0).to_pylist() == ["r0"]

    # AI.IF self-join of current vs. old snapshot must never merge the two scans.
    ai_self_join = session.sql("""
        SELECT cur.id
        FROM lake.shop.reviews cur
        JOIN lake.shop.reviews VERSION AS OF 1001 old
          ON cur.rating = old.rating
        WHERE AI.IF(PROMPT('Asks for refund? {0}', cur.body))
          AND AI.IF(PROMPT('Asks for refund? {0}', old.body))
        ORDER BY cur.id
    """)
    ai_self_join_plan = ai_self_join.explain()
    assert "TableScan: lake.shop.reviews " in ai_self_join_plan
    assert (
        "TableScan: __quail_time_travel.shop.reviews__snapshot_1001_"
        in ai_self_join_plan
    )
    ai_self_join_rows = ai_self_join.run(
        physical_executor=oracle_executor(oracle)
    ).collect()
    assert ai_self_join_rows.column(0).to_pylist() == ["r0", "r4"]


def test_time_travel_clauses_are_rejected_on_non_iceberg_tables(session, tmp_path):
    session.register("local_reviews", _reviews_batches()[0], id_col="id")
    for sql in (
        "SELECT id FROM local_reviews VERSION AS OF 1",
        "SELECT id FROM local_reviews VERSION AS OF 'v1'",
        "SELECT id FROM local_reviews TIMESTAMP AS OF '2024-01-10 00:00:00'",
        "SELECT id FROM local_reviews FOR SYSTEM_TIME AS OF '2024-01-10 00:00:00'",
    ):
        with pytest.raises(CompileError, match="only supported for attached Iceberg"):
            session.sql(sql)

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
    _attach_local(session, catalog)
    before = session.sql("SELECT COUNT(*) FROM lake.shop.reviews").collect()
    assert before.column(0).to_pylist() == [4]

    # Overwriting the catalog entry on disk still hits the cached metadata within TTL.
    catalog.create_table(
        "shop",
        "reviews",
        [_reviews_batches()[0]],
        partition_by="day",
    )
    cached = session.sql("SELECT COUNT(*) FROM lake.shop.reviews").collect()
    assert cached.column(0).to_pylist() == [4]

    # Setting metadata-cache-ttl-ms=0 reads the fresh snapshot immediately.
    session.attach(
        "lake_fresh",
        quail.Iceberg(
            type="sql",
            uri=catalog.uri,
            warehouse=catalog.warehouse_uri,
            properties={"metadata-cache-ttl-ms": "0"},
        ),
    )
    fresh_catalog = LocalIcebergCatalog(catalog.root, catalog_name="lake_fresh")
    fresh_catalog.create_table(
        "shop", "reviews", _reviews_batches(), partition_by="day"
    )
    assert (
        session.sql("SELECT COUNT(*) FROM lake_fresh.shop.reviews")
        .collect()
        .column(0)
        .to_pylist()
        == [4]
    )
    fresh_catalog.create_table(
        "shop", "reviews", [_reviews_batches()[0]], partition_by="day"
    )
    assert (
        session.sql("SELECT COUNT(*) FROM lake_fresh.shop.reviews")
        .collect()
        .column(0)
        .to_pylist()
        == [2]
    )


def test_iceberg_validation_errors_and_secret_redaction(session, catalog):
    with pytest.raises(ValueError, match="Unsupported Iceberg catalog type"):
        quail.Iceberg(type="unknown", uri="http://localhost")
    with pytest.raises(ValueError, match="requires a uri"):
        quail.Iceberg(type="rest")
    with pytest.raises(TypeError, match="Session.attach"):
        session.register(
            "reviews",
            quail.Iceberg(
                type="sql", uri=catalog.uri, warehouse=catalog.warehouse_uri
            ),
        )

    secret_source = quail.Iceberg(
        type="sql",
        uri="postgresql://reader:supersecret@127.0.0.1:1/missing",
        warehouse="s3://bucket/wh",
        properties={
            "token": "tok_secret_value",
            "s3.secret-access-key": "aws_secret_value",
        },
    )
    assert "supersecret" not in repr(secret_source)
    assert "tok_secret_value" not in repr(secret_source)
    assert "aws_secret_value" not in repr(secret_source)

    with pytest.raises(RuntimeError, match="Cannot open Iceberg sql catalog") as error:
        session.attach("bad", secret_source)
    assert "supersecret" not in str(error.value)
    assert "tok_secret_value" not in str(error.value)
    assert "aws_secret_value" not in str(error.value)

    _attach_local(session, catalog)
    with pytest.raises(RuntimeError, match="already attached"):
        _attach_local(session, catalog)
    with pytest.raises(RuntimeError, match="read-only"):
        session.sql("CREATE TABLE lake.shop.created (id INT)").collect()
