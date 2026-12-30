"""Attach Apache Iceberg catalogs and run SQL and AI queries over their tables."""

from __future__ import annotations

import datetime
import re

import pyarrow as pa
import pytest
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


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT id FROM lake.shop.reviews VERSION AS OF 1001",
        "SELECT id FROM lake.shop.reviews TIMESTAMP AS OF '2024-01-10 00:00:00'",
        "SELECT id FROM lake.shop.reviews FOR SYSTEM_TIME AS OF '2024-01-10 00:00:00'",
        "SELECT id FROM lake.shop.reviews AT (OFFSET => -60)",
        "WITH old AS (SELECT id FROM lake.shop.reviews VERSION AS OF 1001) "
        "SELECT * FROM old",
        "EXPLAIN SELECT id FROM lake.shop.reviews VERSION AS OF 1001",
    ],
)
def test_time_travel_clauses_are_rejected(session, catalog, sql):
    _attach_local(session, catalog)
    with pytest.raises(CompileError, match="Time-travel clauses"):
        session.sql(sql)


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
