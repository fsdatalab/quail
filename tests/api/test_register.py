"""Session.register takes each kind of table, and Session.attach a database."""

import sqlite3
from contextlib import closing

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


def _kept(session, table: str = "reviews") -> list[str]:
    """The ids of the reviews in ``table`` the oracle keeps for ``q1:``."""
    oracle = Oracle(filters={"r": {"q1:": [1, 0, 1, 1]}})
    oracle.catalog = session.catalog
    query = session.sql(QUERY.replace("reviews", table))
    result = query.run(physical_executor=oracle_executor(oracle))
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
def database(request, session, tmp_path):
    """A SQLite connection whose database the session has attached as ``shop``."""
    path = tmp_path / "reviews.db"
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        session.attach("shop", request.param(path))
        yield connection


def test_an_attached_table_reads_current_rows_for_each_query(session, database):
    database.execute("CREATE TABLE feedback (id TEXT PRIMARY KEY, body TEXT)")
    database.execute("INSERT INTO feedback VALUES ('r0', 'good ending')")
    query = "SELECT id FROM shop.feedback WHERE body LIKE '%ending' ORDER BY id"
    assert session.sql(query).collect().column(0).to_pylist() == ["r0"]
    database.executemany(
        "INSERT INTO feedback VALUES (:id, :body)", REVIEWS.slice(1).to_pylist())
    assert session.sql(query).collect().column(0).to_pylist() == ["r0", "r3"]
    count = session.sql("SELECT COUNT(*) FROM shop.feedback").collect()
    assert count.column(0).to_pylist() == [4]
    query = "SELECT id FROM shop.feedback WHERE body LIKE 'G%'"
    assert session.sql(query).collect().num_rows == 0
    query = "SELECT id FROM shop.feedback WHERE body ILIKE 'G%' ORDER BY id"
    assert session.sql(query).collect().column(0).to_pylist() == ["r0", "r2"]
    assert _kept(session, "shop.feedback") == ["r0", "r2", "r3"]


def test_an_attached_database_answers_queries_over_any_of_its_tables(
        session, database):
    database.execute('CREATE TABLE "Feedback" (id TEXT, product INTEGER, body TEXT)')
    database.executemany(
        'INSERT INTO "Feedback" VALUES (?, ?, ?)',
        [(row["id"], index % 2, row["body"])
         for index, row in enumerate(REVIEWS.to_pylist())])
    database.execute("CREATE TABLE products (id INTEGER, name TEXT)")
    database.execute("INSERT INTO products VALUES (0, 'film'), (1, 'book')")
    # the join's semi join hands the region its rows in any order, so the
    # oracle answers from each review's text, not from its position
    oracle = Oracle(truth=lambda kind, question, texts: texts[0] != "slow pacing")
    kept = session.sql(
        'SELECT r.id, p.name FROM shop."Feedback" r '
        "JOIN shop.products p ON r.product = p.id "
        "WHERE AI.IF(PROMPT('q1: {0}', r.body)) ORDER BY r.id"
    ).run(physical_executor=oracle_executor(oracle)).collect()
    assert kept.to_pydict() == {
        "r.id": ["r0", "r2", "r3"], "p.name": ["film", "film", "book"]}
    database.execute("CREATE TABLE late (id INTEGER)")
    database.execute("INSERT INTO late VALUES (7)")
    late = session.sql("SELECT id FROM shop.late").collect()
    assert late.column(0).to_pylist() == [7]
    with pytest.raises(CompileError, match="no such table"):
        session.sql("SELECT * FROM shop.missing")


def test_an_attached_table_follows_a_changed_column_type(session, database):
    database.execute("CREATE TABLE feedback (id INTEGER)")
    database.execute("INSERT INTO feedback VALUES (1)")
    query = "SELECT id FROM shop.feedback"
    assert session.sql(query).collect().column(0).to_pylist() == [1]
    database.execute("DROP TABLE feedback")
    database.execute("CREATE TABLE feedback (id TEXT)")
    database.execute("INSERT INTO feedback VALUES ('r0')")
    assert session.sql(query).collect().column(0).to_pylist() == ["r0"]


def test_an_attached_table_answers_filters_and_offsets_as_datafusion_does(
        session, database):
    database.execute("CREATE TABLE feedback "
                     "(id INTEGER, rating INTEGER, body TEXT COLLATE NOCASE)")
    database.executemany("INSERT INTO feedback VALUES (?, ?, ?)",
                         [(0, 1, "a"), (1, 5, "A"), (2, 2, "b"), (3, 4, "a")])

    def ids(clause: str) -> list[int]:
        rows = session.sql(f"SELECT r.id FROM shop.feedback r {clause}").collect()
        return rows.column(0).to_pylist()

    assert ids("WHERE r.body = 'a' ORDER BY r.id") == [0, 3]
    assert ids("WHERE r.body <> 'a' ORDER BY r.id") == [1, 2]
    assert ids("WHERE r.rating <= 2 AND r.body IN ('a', 'b') ORDER BY r.id") == [0, 2]
    assert ids("LIMIT 2 OFFSET 2") == [2, 3]
    text = ("SELECT r.id FROM shop.feedback r WHERE r.rating <= 2 "
            "AND r.body = 'a'")
    explained = session.sql(text).explain()
    scan = next(line for line in explained.splitlines() if "DatabaseScanExec" in line)
    pushed = scan.replace('"', "").replace("feedback.", "")
    assert "rating <= 2" in pushed and "body = 'a'" in pushed
    assert ('partial_filters=[shop.feedback.rating <= Int64(2), '
            'shop.feedback.body = Utf8("a")]' in explained)
    plan = session.sql(f"EXPLAIN {text}").collect()
    kinds, plans = (column.to_pylist() for column in plan.columns)
    assert kinds == ["logical_plan", "physical_plan"]
    assert explained == f"logical_plan:\n{plans[0]}\n\nphysical_plan:\n{plans[1]}"
    explained = session.sql("SELECT id FROM shop.feedback WHERE body <> 'a'").explain()
    assert "<>" not in explained and "body@1 != a" in explained


def test_odbc_reads_blobs_from_a_table_named_order(session, tmp_path):
    path = tmp_path / "reviews.db"
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        connection.execute('CREATE TABLE "order" (id INTEGER, data BLOB)')
        connection.executemany('INSERT INTO "order" VALUES (?, ?)',
                               [(1, b"ab"), (2, None), (3, b"\x00")])
        session.attach("shop", sqlite_odbc(path))
        data = session.sql('SELECT data FROM shop.main."order" ORDER BY id').collect()
        assert data.column(0).to_pylist() == [b"ab", None, b"\x00"]


def test_an_odbc_read_error_cannot_drop_rows_from_a_count(session, tmp_path):
    path = tmp_path / "reviews.db"
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        connection.execute("CREATE TABLE feedback (id INTEGER, body TEXT)")
        connection.execute("INSERT INTO feedback VALUES (?, ?)", (2**40, "x" * 2**20))
        session.attach("shop", sqlite_odbc(path))
        ids = session.sql("SELECT id FROM shop.feedback").collect()
        assert ids.column(0).to_pylist() == [2**40]
        with pytest.raises(RuntimeError, match="truncation"):
            session.sql("SELECT COUNT(body) FROM shop.feedback").collect()


@pytest.mark.skipif(not POSTGRESQL_URI, reason="set QUAIL_TEST_POSTGRESQL")
def test_an_attached_postgresql_table_answers_an_ai_filter_from_its_current_rows(
        session):
    from adbc_driver_postgresql import dbapi

    rows = ", ".join(f"('{row['id']}', {index}, '{row['body']}')"
                     for index, row in enumerate(REVIEWS.to_pylist()))
    with (dbapi.connect(POSTGRESQL_URI, autocommit=True) as connection,
          connection.cursor() as cursor):
        cursor.execute('DROP TABLE IF EXISTS "Feedback"')
        cursor.execute('CREATE TABLE "Feedback" (id TEXT, rating INTEGER, body TEXT)')
        cursor.execute(f'INSERT INTO "Feedback" VALUES {rows}')
        session.attach("shop", quail.ADBC(driver=POSTGRESQL_ADBC, uri=POSTGRESQL_URI))
        assert _kept(session, 'shop."Feedback"') == ["r0", "r2", "r3"]

        def ids(clause: str) -> list[str]:
            found = session.sql(
                f'SELECT r.id FROM shop.public."Feedback" r {clause}').collect()
            return found.column(0).to_pylist()

        assert ids("WHERE r.rating >= 1 AND r.body = 'great cast'") == ["r2"]
        assert ids("ORDER BY r.id LIMIT 2 OFFSET 1") == ["r1", "r2"]
        cursor.execute("DELETE FROM \"Feedback\" WHERE id = 'r3'")
        assert _kept(session, 'shop."Feedback"') == ["r0", "r2"]
        cursor.execute('DROP TABLE "Feedback"')


@pytest.mark.skipif(not POSTGRESQL_URI, reason="set QUAIL_TEST_POSTGRESQL")
def test_a_wrong_postgresql_password_names_the_cause_and_hides_the_password(session):
    user, _, host = POSTGRESQL_URI.partition("://")[2].rpartition("@")
    uri = f"postgresql://{user.split(':')[0]}:not-the-password@{host}"
    with pytest.raises(RuntimeError, match="password authentication failed") as error:
        session.attach("shop", quail.ADBC(driver=POSTGRESQL_ADBC, uri=uri))
    assert "not-the-password" not in str(error.value)


def test_adbc_without_a_driver_needs_a_uri_scheme_and_hides_the_uri():
    with pytest.raises(ValueError, match="scheme") as error:
        quail.ADBC(uri="password=secret")
    assert "secret" not in str(error.value)


def test_a_connection_error_keeps_credentials_out_of_the_message(session, tmp_path):
    profile = tmp_path / "shop.toml"
    profile.write_text('profile_version = 1\ndriver = "sqlite"\n'
                       '[Options]\npassword = "secret\n')
    for source in (
        quail.ADBC(uri=f"profile://{profile}"),
        quail.ADBC(driver=SQLITE_ADBC,
                   uri=f"file:{tmp_path}/x?mode=bad&password=secret"),
        quail.ADBC(driver=SQLITE_ADBC, uri=f"file:{tmp_path}/x",
                   db_kwargs={"password": "secret"}),
        quail.ODBC("Driver={Missing;PWD=secret"),
    ):
        with pytest.raises(RuntimeError, match="Cannot open") as error:
            session.attach("shop", source)
        assert "secret" not in str(error.value)
        assert "secret" not in repr(source)


@pytest.mark.parametrize("dialect", ["snowflake", "bq"])
def test_attach_in_sql_attaches_once_and_only_when_run(session, tmp_path, dialect):
    path = tmp_path / "it's.db"
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        connection.execute("CREATE TABLE feedback (id TEXT)")
        connection.execute("INSERT INTO feedback VALUES ('r0')")
    quoted = str(path).replace("'", "''")

    def attach(name: str):
        return session.sql(f"""
            -- the shop's reviews
            ATTACH {name} (TYPE '{SQLITE_ADBC}');""", dialect=dialect)

    waiting = attach(f"'{quoted}' AS Shop")
    assert "secret" not in attach("'secret' AS Shop").explain()
    with pytest.raises(CompileError, match="shop.feedback.*not found"):
        session.sql("SELECT id FROM shop.feedback")
    assert waiting.collect().num_rows == 0
    attach("IF NOT EXISTS 'elsewhere' AS shop").collect()
    rows = session.sql("SELECT id FROM shop.feedback").collect()
    assert rows.column(0).to_pylist() == ["r0"]
    with pytest.raises(RuntimeError, match="shop is already attached"):
        waiting.collect()


@pytest.mark.parametrize("statement, message", [
    ("ATTACH 'x' (TYPE sqlite)", "Expected: AS"),
    ("ATTACH 'x' AS shop (TYPE sqlite, type duckdb)", "option type twice"),
    ("ATTACH 'x' AS shop; SELECT 1", "Expected: EOF"),
])
def test_an_attach_that_does_not_parse_names_the_mistake(session, statement, message):
    with pytest.raises(CompileError, match=message):
        session.sql(statement)


def test_register_points_a_database_to_attach(session, tmp_path):
    with pytest.raises(TypeError, match="Session.attach"):
        session.register("reviews", sqlite_adbc(tmp_path / "reviews.db"))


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
        info = SimpleNamespace(features={"id": object(), "body": object()},
                               splits=None)

    monkeypatch.setattr(
        "datasets.load_dataset_builder", lambda *args, **kwargs: Builder())
    monkeypatch.setattr(
        "datasets.load_dataset",
        lambda *args, **kwargs: Dataset.from_dict(REVIEWS.to_pydict()))
    session.register("reviews", DocumentProvider.from_hf(
        "owner/reviews", id_col="id", split="test", config="plain"))
    assert _kept(session) == ["r0", "r2", "r3"]
