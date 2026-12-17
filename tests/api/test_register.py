"""Session.register takes each kind of table, and the file loaders read files."""

import sqlite3
from contextlib import closing
from dataclasses import replace

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from helpers.databases import (
    POSTGRESQL_ADBC,
    POSTGRESQL_URI,
    SQLITE_ADBC,
    sqlite_adbc,
    sqlite_odbc,
)
from helpers.oracle import Oracle, oracle_executor
from helpers.sessions import CONFIG, TOKENIZER

import quail
from quail.common.expressions import CompileError

REVIEWS = pa.table({
    "id": ["r0", "r1", "r2", "r3"],
    "body": ["good ending", "slow pacing", "great cast", "weak ending"],
})
QUERY = ("SELECT r.id FROM reviews r WHERE AI.IF(PROMPT('q1: {0}', r.body)) "
         "ORDER BY r.id")


@pytest.fixture()
def session():
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as value:
        yield value


def _kept(session) -> list[str]:
    """The ids of the reviews the oracle keeps for ``q1:``."""
    oracle = Oracle(filters={"r": {"q1:": [1, 0, 1, 1]}})
    oracle.catalog = session.catalog
    result = session.sql(QUERY).run(physical_executor=oracle_executor(oracle))
    return result.collect().column(0).to_pylist()


@pytest.mark.parametrize("table", [
    REVIEWS,
    pa.RecordBatchReader.from_batches(REVIEWS.schema, REVIEWS.to_batches()),
    ds.dataset(REVIEWS),
], ids=["table", "reader", "dataset"])
def test_register_takes_an_arrow_object(session, table):
    session.register("reviews", table, id_col="id")
    assert _kept(session) == ["r0", "r2", "r3"]


@pytest.fixture(params=[sqlite_adbc, sqlite_odbc], ids=["adbc", "odbc"])
def database(request, tmp_path):
    path = tmp_path / "reviews.db"
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        yield connection, request.param(path)


def test_a_database_table_reads_current_rows_for_each_query(session, database):
    connection, source = database
    connection.execute("CREATE TABLE feedback (id TEXT PRIMARY KEY, body TEXT)")
    connection.execute("INSERT INTO feedback VALUES ('r0', 'good ending')")
    session.register("reviews", source, id_col="id")
    query = "SELECT id FROM reviews WHERE body LIKE '%ending' ORDER BY id"
    assert session.sql(query).collect().column(0).to_pylist() == ["r0"]
    connection.executemany(
        "INSERT INTO feedback VALUES (:id, :body)", REVIEWS.slice(1).to_pylist())
    assert session.sql(query).collect().column(0).to_pylist() == ["r0", "r3"]
    count = session.sql("SELECT COUNT(*) FROM reviews").collect()
    assert count.column(0).to_pylist() == [4]
    query = "SELECT id FROM reviews WHERE body LIKE 'G%'"
    assert session.sql(query).collect().num_rows == 0
    query = "SELECT id FROM reviews WHERE body ILIKE 'G%' ORDER BY id"
    assert session.sql(query).collect().column(0).to_pylist() == ["r0", "r2"]
    assert _kept(session) == ["r0", "r2", "r3"]


def test_an_attached_database_answers_queries_over_any_of_its_tables(
        session, database):
    connection, source = database
    connection.execute("CREATE TABLE feedback (id TEXT, product INTEGER, body TEXT)")
    connection.executemany(
        "INSERT INTO feedback VALUES (?, ?, ?)",
        [(row["id"], index % 2, row["body"])
         for index, row in enumerate(REVIEWS.to_pylist())])
    connection.execute("CREATE TABLE products (id INTEGER, name TEXT)")
    connection.execute("INSERT INTO products VALUES (0, 'film'), (1, 'book')")
    session.attach("shop", replace(source, table=None))
    oracle = Oracle(filters={"r": {"q1:": [1, 0, 1, 1]}})
    kept = session.sql(
        "SELECT r.id, p.name FROM shop.feedback r "
        "JOIN shop.products p ON r.product = p.id "
        "WHERE AI.IF(PROMPT('q1: {0}', r.body)) ORDER BY r.id"
    ).run(physical_executor=oracle_executor(oracle)).collect()
    assert kept.to_pydict() == {
        "r.id": ["r0", "r2", "r3"], "p.name": ["film", "film", "book"]}
    connection.execute("CREATE TABLE late (id INTEGER)")
    connection.execute("INSERT INTO late VALUES (7)")
    late = session.sql("SELECT id FROM shop.late").collect()
    assert late.column(0).to_pylist() == [7]
    with pytest.raises(CompileError, match="no such table"):
        session.sql("SELECT * FROM shop.missing")


def test_register_takes_one_database_table_and_attach_takes_none(session, tmp_path):
    source = sqlite_adbc(tmp_path / "reviews.db")
    with pytest.raises(ValueError, match="omit table="):
        session.attach("shop", source)
    with pytest.raises(ValueError, match="Session.attach"):
        session.register("reviews", replace(source, table=None))


def test_a_database_query_rejects_a_changed_column_type(session, database):
    connection, source = database
    connection.execute("CREATE TABLE feedback (id INTEGER)")
    connection.execute("INSERT INTO feedback VALUES (1)")
    session.register("reviews", source)
    connection.execute("DROP TABLE feedback")
    connection.execute("CREATE TABLE feedback (id TEXT)")
    connection.execute("INSERT INTO feedback VALUES ('r0')")
    with pytest.raises(RuntimeError, match="schema changed"):
        session.sql("SELECT id FROM reviews").collect()


def test_a_database_table_answers_filters_and_offsets_as_datafusion_does(
        session, database):
    connection, source = database
    connection.execute("CREATE TABLE feedback "
                       "(id INTEGER, rating INTEGER, body TEXT COLLATE NOCASE)")
    connection.executemany("INSERT INTO feedback VALUES (?, ?, ?)",
                           [(0, 1, "a"), (1, 5, "A"), (2, 2, "b"), (3, 4, "a")])
    session.register("reviews", source)

    def ids(clause: str) -> list[int]:
        rows = session.sql(f"SELECT r.id FROM reviews r {clause}").collect()
        return rows.column(0).to_pylist()

    assert ids("WHERE r.body = 'a' ORDER BY r.id") == [0, 3]
    assert ids("WHERE r.body <> 'a' ORDER BY r.id") == [1, 2]
    assert ids("WHERE r.rating <= 2 AND r.body IN ('a', 'b') ORDER BY r.id") == [0, 2]
    assert ids("LIMIT 2 OFFSET 2") == [2, 3]
    plan = session.sql("EXPLAIN SELECT r.id FROM reviews r WHERE r.rating <= 2 "
                       "AND r.body = 'a' AND r.body <> 'b'").collect()
    assert ('partial_filters=[reviews.rating <= Int64(2), reviews.body = Utf8("a")]'
            in plan.column(1)[0].as_py())


def test_odbc_reads_blobs_from_a_table_named_order(session, tmp_path):
    path = tmp_path / "reviews.db"
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        connection.execute('CREATE TABLE "order" (id INTEGER, data BLOB)')
        connection.executemany('INSERT INTO "order" VALUES (?, ?)',
                               [(1, b"ab"), (2, None), (3, b"\x00")])
        session.register("files", sqlite_odbc(path, 'main."order"'))
        data = session.sql("SELECT data FROM files ORDER BY id").collect()
        assert data.column(0).to_pylist() == [b"ab", None, b"\x00"]


def test_an_odbc_read_error_cannot_drop_rows_from_a_count(session, tmp_path):
    path = tmp_path / "reviews.db"
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        connection.execute("CREATE TABLE feedback (id INTEGER, body TEXT)")
        connection.execute("INSERT INTO feedback VALUES (?, ?)", (2**40, "x" * 2**20))
        session.register("reviews", sqlite_odbc(path))
        ids = session.sql("SELECT id FROM reviews").collect()
        assert ids.column(0).to_pylist() == [2**40]
        with pytest.raises(RuntimeError, match="truncation"):
            session.sql("SELECT COUNT(body) FROM reviews").collect()


@pytest.mark.skipif(not POSTGRESQL_URI, reason="set QUAIL_TEST_POSTGRESQL")
def test_a_postgresql_table_answers_an_ai_filter_from_its_current_rows(session):
    from adbc_driver_postgresql import dbapi

    rows = ", ".join(f"('{row['id']}', {index}, '{row['body']}')"
                     for index, row in enumerate(REVIEWS.to_pylist()))
    with (dbapi.connect(POSTGRESQL_URI, autocommit=True) as connection,
          connection.cursor() as cursor):
        cursor.execute('DROP TABLE IF EXISTS "Feedback"')
        cursor.execute('CREATE TABLE "Feedback" (id TEXT, rating INTEGER, body TEXT)')
        cursor.execute(f'INSERT INTO "Feedback" VALUES {rows}')
        session.register("reviews", quail.ADBC(
            driver=POSTGRESQL_ADBC, uri=POSTGRESQL_URI, table="Feedback"), id_col="id")
        assert _kept(session) == ["r0", "r2", "r3"]

        def ids(clause: str) -> list[str]:
            found = session.sql(f"SELECT r.id FROM reviews r {clause}").collect()
            return found.column(0).to_pylist()

        assert ids("WHERE r.rating >= 1 AND r.body = 'great cast'") == ["r2"]
        assert ids("ORDER BY r.id LIMIT 2 OFFSET 1") == ["r1", "r2"]
        cursor.execute("DELETE FROM \"Feedback\" WHERE id = 'r3'")
        assert _kept(session) == ["r0", "r2"]
        session.attach("shop", quail.ADBC(driver=POSTGRESQL_ADBC, uri=POSTGRESQL_URI))
        count = session.sql('SELECT COUNT(*) FROM shop.public."Feedback"').collect()
        assert count.column(0).to_pylist() == [3]
        cursor.execute('DROP TABLE "Feedback"')


@pytest.mark.skipif(not POSTGRESQL_URI, reason="set QUAIL_TEST_POSTGRESQL")
def test_a_wrong_postgresql_password_names_the_cause_and_hides_the_password(session):
    user, _, host = POSTGRESQL_URI.partition("://")[2].rpartition("@")
    uri = f"postgresql://{user.split(':')[0]}:not-the-password@{host}"
    with pytest.raises(RuntimeError, match="password authentication failed") as error:
        session.register("reviews", quail.ADBC(
            driver=POSTGRESQL_ADBC, uri=uri, table="Feedback"))
    assert "not-the-password" not in str(error.value)


def test_adbc_without_a_driver_needs_a_uri_scheme_and_hides_the_uri():
    with pytest.raises(ValueError, match="scheme") as error:
        quail.ADBC(uri="password=secret", table="feedback")
    assert "secret" not in str(error.value)


def test_a_connection_error_keeps_credentials_out_of_the_message(session, tmp_path):
    profile = tmp_path / "shop.toml"
    profile.write_text('profile_version = 1\ndriver = "sqlite"\n'
                       '[Options]\npassword = "secret\n')
    for source in (
        quail.ADBC(uri=f"profile://{profile}", table="feedback"),
        quail.ADBC(driver=SQLITE_ADBC, table="feedback",
                   uri=f"file:{tmp_path}/x?mode=bad&password=secret"),
        quail.ADBC(driver=SQLITE_ADBC, table="feedback",
                   uri=f"file:{tmp_path}/x", db_kwargs={"password": "secret"}),
        quail.ODBC("Driver={Missing;PWD=secret", table="feedback"),
    ):
        with pytest.raises(RuntimeError, match="Cannot open") as error:
            session.register("reviews", source)
        assert "secret" not in str(error.value)
        assert "secret" not in repr(source)


@pytest.mark.parametrize("file_format", ["parquet", "json", "csv"])
def test_a_file_loader_registers_files_that_datafusion_reads(session, tmp_path,
                                                             file_format):
    path = tmp_path / f"reviews.{file_format}"
    if file_format == "parquet":
        pq.write_table(REVIEWS, path)
    elif file_format == "json":
        path.write_text("".join(f'{{"id": "{row["id"]}", "body": "{row["body"]}"}}\n'
                                for row in REVIEWS.to_pylist()))
    else:
        path.write_text("id,body\n" + "".join(f"{row['id']},{row['body']}\n"
                                              for row in REVIEWS.to_pylist()))
    getattr(session, f"register_{file_format}")("reviews", str(path), id_col="id")
    assert _kept(session) == ["r0", "r2", "r3"]


def test_from_dataset_and_from_hf_validate_and_scan_through_session(
        session, monkeypatch):
    from types import SimpleNamespace

    from datasets import Dataset

    from quail.catalog import DocumentProvider, ScanRequest

    with pytest.raises(TypeError, match="pyarrow.dataset.Dataset"):
        DocumentProvider.from_dataset(REVIEWS, id_col="id")
    with pytest.raises(CompileError, match="id column 'id'"):
        DocumentProvider.from_dataset(
            ds.dataset(pa.table({"body": ["first"]})), id_col="id")

    provider = DocumentProvider.from_dataset(ds.dataset(REVIEWS), id_col="id")
    batches = list(provider.scan(ScanRequest(columns=("body",), limit=3, batch_rows=2)))
    assert [batch.num_rows for batch in batches] == [2, 1]

    class Builder:
        info = SimpleNamespace(features={"id": object(), "body": object()})

    monkeypatch.setattr(
        "datasets.load_dataset_builder", lambda *args, **kwargs: Builder())
    monkeypatch.setattr(
        "datasets.load_dataset",
        lambda *args, **kwargs: Dataset.from_dict(REVIEWS.to_pydict()))
    session.register("reviews", DocumentProvider.from_hf(
        "owner/reviews", id_col="id", split="test", config="plain"))
    assert _kept(session) == ["r0", "r2", "r3"]

