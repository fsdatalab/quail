"""Session.register takes each kind of table, and Session.attach a database."""

import datetime
import json
import socket
import sqlite3
import threading
import time
from contextlib import closing
from decimal import Decimal

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from helpers.databases import (
    FLIGHT_SQL_ADBC,
    MARIADB_ODBC,
    POSTGRESQL_ADBC,
    POSTGRESQL_URI,
    SQLITE_ADBC,
    mariadb,
    postgresql_adbc,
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
    assert query.schema.names == ["r.id"]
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


@pytest.fixture()
def postgresql(session):
    """A PostgreSQL cursor whose database the session has attached as ``shop``."""
    if not POSTGRESQL_URI:
        pytest.skip("set QUAIL_TEST_POSTGRESQL")
    from adbc_driver_postgresql import dbapi

    with (dbapi.connect(POSTGRESQL_URI, autocommit=True) as connection,
          connection.cursor() as cursor):
        session.attach("shop", quail.ADBC(driver=POSTGRESQL_ADBC, uri=POSTGRESQL_URI))
        yield cursor


def _ids(session, clause: str) -> list:
    """The ids of the rows of ``shop.feedback`` that ``clause`` keeps, in order."""
    rows = session.sql(f"SELECT r.id FROM shop.feedback r {clause} ORDER BY r.id")
    return rows.collect().column(0).to_pylist()


def _scan(session, text: str) -> str:
    """The SQL that Quail sends to the database for the query ``text``."""
    lines = session.sql(text).explain().splitlines()
    return next(line for line in lines if "DatabaseScanExec" in line)


def _values(session, text: str) -> list[list]:
    """The values of each column that the query ``text`` returns."""
    return [column.to_pylist() for column in session.sql(text).collect().columns]


def _connections(postgresql, application_name: str) -> int:
    """The connections ``application_name`` still holds, after at most 5 s."""
    for _ in range(50):
        postgresql.execute("SELECT count(*) FROM pg_stat_activity "
                           f"WHERE application_name = '{application_name}'")
        count, = postgresql.fetchall()[0]
        if count == 0:
            break
        time.sleep(0.1)
    return count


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
    limited = _scan(session, "SELECT r.id FROM shop.feedback r LIMIT 2 OFFSET 2")
    assert limited.endswith('FROM "feedback" LIMIT 4, fetch=4')
    text = ("SELECT r.id FROM shop.feedback r WHERE r.rating <= 2 "
            "AND r.body = 'a' AND r.body <> 'b'")
    explained = session.sql(text).explain()
    assert _scan(session, text).endswith(
        'FROM "feedback" WHERE ("feedback"."rating" <= 2)')
    assert "body@2 = a AND body@2 != b" in explained
    assert "partial_filters=[shop.feedback.rating <= Int64(2)]" in explained
    plan = session.sql(f"EXPLAIN {text}").collect()
    kinds, plans = (column.to_pylist() for column in plan.columns)
    assert kinds == ["logical_plan", "physical_plan"]
    assert explained == f"logical_plan:\n{plans[0]}\n\nphysical_plan:\n{plans[1]}"


def test_a_column_without_values_keeps_its_declared_type(session, database):
    database.execute("CREATE TABLE feedback (id INTEGER, rating REAL, body TEXT)")
    database.execute("CREATE TABLE late (id INTEGER, body TEXT)")
    database.executemany("INSERT INTO feedback VALUES (?, ?, ?)",
                         [(1, 4.5, "good"), (2, None, None), (3, 1.0, "bad")])
    rows = session.sql(
        "SELECT id, rating, body FROM shop.feedback WHERE id = 2").collect()
    assert [column.to_pylist() for column in rows.columns] == [[2], [None], [None]]
    late = session.sql("SELECT id FROM shop.late WHERE body = ''").collect()
    assert late.num_rows == 0


def test_sqlite_adbc_reads_a_value_after_many_nulls_as_its_declared_type(
        session, tmp_path):
    path = tmp_path / "reviews.db"
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        connection.execute("CREATE TABLE feedback "
                           "(id INTEGER, data BLOB, shipped DATE, price NUMERIC, code)")
        connection.execute("CREATE TABLE late (id INTEGER, shipped DATE)")
        connection.executemany("INSERT INTO feedback (id) VALUES (?)",
                               [(number,) for number in range(1100)])
        connection.execute(
            "INSERT INTO feedback VALUES (1100, x'0001', '2024-01-02', 1.5, 'x')")
        session.attach("shop", sqlite_adbc(path))
        assert _values(session, "SELECT data, shipped, price, code "
                                "FROM shop.feedback WHERE id = 1100") == [
            [b"\x00\x01"], ["2024-01-02"], [1.5], ["x"]]
        late = session.sql("SELECT id FROM shop.late WHERE shipped = '2024-01-02'")
        assert late.collect().num_rows == 0


def test_an_attached_table_may_have_a_name_the_database_reserves(session, database):
    database.execute('CREATE TABLE "isnull" (id INTEGER, "isnull" TEXT)')
    database.execute("""INSERT INTO "isnull" VALUES (1, 'good')""")
    assert _values(session, 'SELECT "isnull" FROM shop."isnull" WHERE id = 1') == [
        ["good"]]


def test_a_text_filter_on_an_untyped_sqlite_column_keeps_its_rows(session, database):
    database.execute("CREATE TABLE feedback (id INTEGER, code)")
    database.executemany("INSERT INTO feedback VALUES (?, ?)",
                         [(1, "ok"), (2, 200), (3, "200")])
    assert _ids(session, "WHERE r.code = '200'") == [2, 3]


def test_a_filter_too_large_for_the_database_runs_in_quail(session, database):
    database.execute("CREATE TABLE feedback (id INTEGER, rating INTEGER)")
    database.executemany("INSERT INTO feedback VALUES (?, ?)", [(1, 1), (2, 2), (3, 5)])
    chain = " OR ".join(f"(r.id = {number} AND r.rating = {number})"
                        for number in range(2, 1003))
    assert _ids(session, f"WHERE {chain}") == [2]
    scanned = "SELECT r.id FROM shop.feedback r WHERE "
    assert "WHERE" in _scan(session, scanned + "r.id = 2")
    assert "WHERE" not in _scan(session, scanned + chain)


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
        connection.execute(
            "INSERT INTO feedback VALUES (?, ?)", (2**40, "x" * (2**20 + 1)))
        session.attach("shop", sqlite_odbc(path))
        ids = session.sql("SELECT id FROM shop.feedback").collect()
        assert ids.column(0).to_pylist() == [2**40]
        with pytest.raises(RuntimeError, match="Column body .* 1048576 bytes"):
            session.sql("SELECT COUNT(body) FROM shop.feedback").collect()


def test_sqlite_odbc_reads_1_mib_from_a_column_of_any_declared_type(session, tmp_path):
    path = tmp_path / "reviews.db"
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        connection.execute("CREATE TABLE feedback (code VARCHAR(5), body, data BLOB)")
        connection.execute("INSERT INTO feedback VALUES (?, ?, ?)",
                           ("c" * 2**20, "b" * 2**20, b"d" * 2**20))
        session.attach("shop", sqlite_odbc(path))
        assert _values(session, "SELECT code, body, data FROM shop.feedback") == [
            ["c" * 2**20], ["b" * 2**20], [b"d" * 2**20]]


def test_text_outside_utf8_fails_the_query_and_names_the_column(session, database):
    database.execute("CREATE TABLE feedback (id INTEGER, body TEXT)")
    database.execute("INSERT INTO feedback VALUES (1, CAST(x'4a6f73e9' AS TEXT))")
    assert _ids(session, "") == [1]
    for text in ("SELECT body FROM shop.feedback",
                 "SELECT upper(body) FROM shop.feedback",
                 "SELECT id FROM shop.feedback WHERE body LIKE 'Jos%'"):
        with pytest.raises(RuntimeError, match="(?i)Column body .* utf-?8"):
            session.sql(text).collect()


def test_adbc_loads_a_driver_through_its_entrypoint(session, tmp_path):
    duckdb = pytest.importorskip("duckdb")
    driver = pytest.importorskip("adbc_driver_duckdb").driver_path()
    path = str(tmp_path / "reviews.duckdb")
    with closing(duckdb.connect(path)) as connection:
        connection.execute(
            "CREATE TABLE feedback AS SELECT 7 AS id, TIME '09:00:00' AS at")
    session.attach("shop", quail.ADBC(
        driver=driver, entrypoint="duckdb_adbc_init", db_kwargs={"path": path}))
    assert _ids(session, "WHERE r.at < TIME '12:00:00'") == [7]


def test_an_odbc_connection_string_over_the_limit_is_refused(session):
    with pytest.raises(RuntimeError, match="at most 32767 bytes"):
        session.attach("shop", quail.ODBC("Driver=" + "x" * 40_000))


@pytest.mark.skipif(not MARIADB_ODBC, reason="set QUAIL_TEST_MARIADB")
def test_mariadb_reads_unsigned_integers_long_text_and_a_column_named_order(session):
    mariadb("DROP TABLE IF EXISTS feedback; CREATE TABLE feedback "
            "(id BIGINT UNSIGNED, `order` INT UNSIGNED, body LONGTEXT); "
            "INSERT INTO feedback VALUES (18446744073709551615, 4294967295, 'good')")
    for name in (f"shop{number}" for number in range(20)):
        session.attach(name, quail.ODBC(MARIADB_ODBC.rstrip(";")))
        assert _values(session, f'SELECT id, "order", body FROM {name}.feedback '
                                'WHERE "order" = 4294967295') == [
            [Decimal(18446744073709551615)], [4294967295], ["good"]]
    mariadb("DROP TABLE feedback")


@pytest.mark.skipif(not MARIADB_ODBC, reason="set QUAIL_TEST_MARIADB")
def test_mariadb_reads_float_bit_and_year_columns_as_the_database_holds_them(session):
    mariadb("DROP TABLE IF EXISTS feedback")
    mariadb("CREATE TABLE feedback "
            "(id INT, score FLOAT, body TEXT, kept BIT(1), made YEAR); "
            "INSERT INTO feedback SELECT seq, seq / 4, CONCAT('b', seq), "
            "NULLIF(seq % 3, 2), 1990 + seq % 100 FROM seq_1_to_300")
    session.attach("shop", quail.ODBC(MARIADB_ODBC))
    scores, bodies, kept = _values(
        session, "SELECT score, body, kept FROM shop.feedback ORDER BY id")
    assert scores == [number / 4 for number in range(1, 301)]
    assert bodies[-1] == "b300"
    assert kept[:3] == [True, None, False]
    assert _ids(session, "WHERE r.score = 0.5") == [2]
    assert len(_ids(session, "WHERE r.made > 50")) == 300
    mariadb("DROP TABLE feedback")


@pytest.mark.skipif(not MARIADB_ODBC, reason="set QUAIL_TEST_MARIADB")
def test_mariadb_fails_a_query_on_a_time_or_date_that_arrow_cannot_hold(session):
    mariadb("DROP TABLE IF EXISTS feedback; CREATE TABLE feedback "
            "(id INT, spent TIME, exact TIME(6), day DATE, seen DATETIME(6))")
    mariadb("SET sql_mode = ''; INSERT INTO feedback VALUES "
            "(1, '03:04:05', '03:04:05.5', '2024-01-02', '2024-01-02 03:04:05.5'), "
            "(2, '-01:00:00', '838:59:59', '2024-00-00', '2024-00-00 00:00:00')")
    session.attach("shop", quail.ODBC(MARIADB_ODBC))
    assert _values(session, "SELECT spent, exact, day, seen FROM shop.feedback "
                            "WHERE id = 1") == [
        [datetime.time(3, 4, 5)], [datetime.time(3, 4, 5, 500000)],
        [datetime.date(2024, 1, 2)], [datetime.datetime(2024, 1, 2, 3, 4, 5, 500000)]]
    assert _ids(session, "WHERE r.id = 1 AND r.spent < TIME '12:00:00'") == [1]
    for column, value in (("spent", "-01:00:00"), ("exact", "838:59:59.000000"),
                          ("day", "2024-00-00"), ("seen", "2024-00-00 00:00:00")):
        with pytest.raises(RuntimeError, match=f"Cannot read column {column}") as error:
            session.sql(f"SELECT {column} FROM shop.feedback").collect()
        assert value in str(error.value)
    mariadb("DROP TABLE feedback")


@pytest.mark.skipif(not MARIADB_ODBC, reason="set QUAIL_TEST_MARIADB")
def test_a_mariadb_scan_that_stops_early_ends_its_statement(session):
    mariadb("DROP VIEW IF EXISTS waits; DROP TABLE IF EXISTS feedback; "
            "CREATE VIEW waits AS SELECT SLEEP(30) AS id; "
            "CREATE TABLE feedback (id INT); INSERT INTO feedback VALUES (7)")
    session.attach("shop", quail.ODBC(MARIADB_ODBC))
    first = session.sql("SELECT id FROM shop.waits UNION ALL "
                        "SELECT id FROM shop.feedback LIMIT 1").collect()
    assert first.column(0).to_pylist() == [7]
    running = ("SELECT COUNT(*) FROM information_schema.processlist "
               "WHERE info LIKE '%`waits`%' AND id <> CONNECTION_ID()")
    for _ in range(50):
        if mariadb(running).split() == ["0"]:
            break
        time.sleep(0.1)
    assert mariadb(running).split() == ["0"]
    mariadb("DROP VIEW waits; DROP TABLE feedback")


@pytest.mark.skipif(not MARIADB_ODBC, reason="set QUAIL_TEST_MARIADB")
def test_a_mariadb_lock_wait_timeout_fails_without_a_second_read(session):
    mariadb("DROP TABLE IF EXISTS feedback; "
            "CREATE TABLE feedback (id INT); INSERT INTO feedback VALUES (7)")
    session.attach("shop", quail.ODBC(
        MARIADB_ODBC.rstrip(";") + ";INITSTMT=SET lock_wait_timeout=1"))
    assert _ids(session, "WHERE r.id = 7") == [7]
    locked = threading.Thread(target=mariadb, args=(
        "LOCK TABLES feedback WRITE; DO SLEEP(4); UNLOCK TABLES",))
    locked.start()
    time.sleep(1)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="Lock wait timeout"):
        session.sql("SELECT r.id FROM shop.feedback r WHERE r.id = 7").collect()
    assert time.monotonic() - started < 1.8
    locked.join()
    mariadb("DROP TABLE feedback")


@pytest.mark.skipif(not MARIADB_ODBC, reason="set QUAIL_TEST_MARIADB")
def test_mariadb_reads_a_text_of_1_mib_and_fails_a_longer_one(session):
    mariadb("DROP TABLE IF EXISTS feedback; "
            "CREATE TABLE feedback (id INT, body LONGTEXT); INSERT INTO feedback "
            "VALUES (0, REPEAT('a', 1048576)), (1, CONCAT(REPEAT('a', 1048576), 'z'))")
    session.attach("shop", quail.ODBC(MARIADB_ODBC))
    body, = _values(session, "SELECT body FROM shop.feedback WHERE id = 0")
    assert body == ["a" * 2**20]
    with pytest.raises(RuntimeError, match="Column body .* 1048576 bytes"):
        session.sql("SELECT body FROM shop.feedback WHERE id = 1").collect()
    with pytest.raises(RuntimeError, match="Column body .* 1048576 bytes"):
        session.sql("SELECT COUNT(*) FROM shop.feedback WHERE body LIKE '%z'").collect()
    mariadb("DROP TABLE feedback")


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


def test_postgresql_runs_in_quail_a_filter_it_cannot_answer_as_written(
        session, postgresql):
    postgresql.execute("DROP TABLE IF EXISTS feedback")
    postgresql.execute("DROP TYPE IF EXISTS mood")
    postgresql.execute("CREATE TYPE mood AS ENUM ('glad', 'sad')")
    postgresql.execute("CREATE TABLE feedback (id INTEGER, body TEXT, mood mood)")
    postgresql.execute("INSERT INTO feedback VALUES "
                       "(0, '''''', 'glad'), (1, 'it''s', 'sad'), (2, '''', 'sad')")
    assert _ids(session, "WHERE r.body = ''''''") == [0]
    assert _ids(session, "WHERE r.body IN ('it''s', '''')") == [1, 2]
    assert _ids(session, "WHERE r.mood = 'sad'") == [1, 2]
    assert _ids(session, "WHERE r.mood = 'calm'") == []
    session.attach("known", quail.ADBC(driver=POSTGRESQL_ADBC, uri=POSTGRESQL_URI))
    calm = "SELECT r.id FROM known.feedback r WHERE r.mood = 'calm'"
    assert _scan(session, calm).endswith("""WHERE ("feedback"."mood" = 'calm')""")
    assert session.sql(calm).collect().num_rows == 0
    postgresql.execute("DROP TABLE feedback")
    postgresql.execute("DROP TYPE mood")


@pytest.mark.parametrize(("state", "statements"), [("57014", 1), ("42000", 2)],
                         ids=["cancelled", "rejected"])
def test_postgresql_reads_again_without_filters_only_after_a_rejection(
        session, postgresql, state, statements):
    postgresql.execute("DROP VIEW IF EXISTS answers")
    postgresql.execute("DROP SEQUENCE IF EXISTS reads CASCADE")
    postgresql.execute("CREATE SEQUENCE reads")
    # PostgreSQL calls an immutable function once when it plans a statement,
    # so the sequence counts the statements the database ran
    postgresql.execute(f"""
        CREATE OR REPLACE FUNCTION failed_once() RETURNS boolean AS $$
        BEGIN
            IF nextval('reads') = 1 THEN
                RAISE EXCEPTION 'failed once' USING ERRCODE = '{state}';
            END IF;
            RETURN TRUE;
        END $$ LANGUAGE plpgsql IMMUTABLE""")
    postgresql.execute("CREATE VIEW answers AS SELECT 7 AS id WHERE failed_once()")
    query = session.sql("SELECT r.id FROM shop.answers r WHERE r.id = 7")
    if statements == 1:
        with pytest.raises(RuntimeError, match="failed once"):
            query.collect()
    else:
        assert query.collect().column(0).to_pylist() == [7]
    postgresql.execute("SELECT last_value FROM reads")
    assert postgresql.fetchall() == [(statements,)]
    postgresql.execute("DROP VIEW answers")
    postgresql.execute("DROP FUNCTION failed_once")
    postgresql.execute("DROP SEQUENCE reads")


def test_postgresql_numeric_compares_orders_and_sums_as_a_number(session, postgresql):
    postgresql.execute("DROP TABLE IF EXISTS feedback")
    postgresql.execute(
        "CREATE TABLE feedback (id INTEGER, price NUMERIC(10, 2), weight NUMERIC)")
    postgresql.execute("INSERT INTO feedback VALUES (1, 9.50, 9.5), (2, 10, 10), "
                       "(3, 100, 100), (4, 25, 25), (5, NULL, NULL), (6, -3, -3)")
    assert _ids(session, "WHERE r.price > 20") == [3, 4]
    assert _values(session, "SELECT MAX(price), SUM(price), MAX(weight) "
                            "FROM shop.feedback") == [
        [Decimal("100.00")], [Decimal("141.50")], ["9.5"]]
    ordered = session.sql("SELECT id FROM shop.feedback ORDER BY price").collect()
    assert ordered.column(0).to_pylist() == [6, 1, 2, 4, 3, 5]
    postgresql.execute("DROP TABLE feedback")


def test_postgresql_infinity_reads_as_the_latest_date_and_timestamp(
        session, postgresql):
    postgresql.execute("DROP TABLE IF EXISTS feedback")
    postgresql.execute("CREATE TABLE feedback (id INTEGER, ends DATE, seen TIMESTAMP)")
    postgresql.execute(
        "INSERT INTO feedback VALUES (1, 'infinity', 'infinity'), "
        "(2, '2020-01-01', '2020-01-01'), (3, '2030-01-01', '2030-01-01'), "
        "(4, '-infinity', '-infinity')")
    assert _ids(session, "WHERE r.ends > DATE '2024-06-01'") == [1, 3]
    assert _ids(session, "WHERE r.seen > TIMESTAMP '2024-06-01'") == [1, 3]
    for column in ("ends", "seen"):
        ordered = session.sql(f"SELECT id FROM shop.feedback ORDER BY {column}")
        assert ordered.collect().column(0).to_pylist() == [4, 2, 3, 1]
    postgresql.execute("DROP TABLE feedback")


def test_postgresql_infinity_in_an_array_or_a_composite_reads_as_the_latest_date(
        session, postgresql):
    postgresql.execute("DROP TABLE IF EXISTS feedback")
    postgresql.execute("DROP TYPE IF EXISTS lodging")
    postgresql.execute("CREATE TYPE lodging AS (guest TEXT, ends DATE)")
    postgresql.execute("CREATE TABLE feedback (id INTEGER, days DATE[], stay lodging)")
    postgresql.execute(
        "INSERT INTO feedback VALUES (1, '{2020-01-01,infinity}', '(ann,infinity)'), "
        "(2, '{2020-01-01}', '(bob,2020-01-01)'), (3, '{-infinity}', '(cy,-infinity)')")
    session.attach("typed", postgresql_adbc("quail_typed"))

    def ids(clause: str) -> list[int]:
        rows = session.sql(f"SELECT r.id FROM typed.feedback r WHERE {clause}")
        return sorted(rows.collect().column(0).to_pylist())

    assert ids("array_max(r.days) > DATE '2024-06-01'") == [1]
    assert ids("get_field(r.stay, 'ends') > DATE '2024-06-01'") == [1]
    assert ids("get_field(r.stay, 'ends') < DATE '2000-01-01'") == [3]
    postgresql.execute("DROP TABLE feedback")
    postgresql.execute("DROP TYPE lodging")


def test_a_postgresql_domain_reads_as_its_base_type(session, postgresql):
    postgresql.execute("DROP TABLE IF EXISTS feedback")
    postgresql.execute("DROP DOMAIN IF EXISTS paid")
    postgresql.execute("CREATE DOMAIN paid AS NUMERIC(10, 2)")
    postgresql.execute("CREATE TABLE feedback (id INTEGER, paid paid)")
    postgresql.execute(
        "INSERT INTO feedback VALUES (1, 9.50), (2, 10), (3, 100), (4, 25)")
    assert _ids(session, "WHERE r.paid > 20") == [3, 4]
    assert _values(session, "SELECT MAX(paid), SUM(paid) FROM shop.feedback") == [
        [Decimal("100.00")], [Decimal("144.50")]]
    postgresql.execute("DROP TABLE feedback")
    postgresql.execute("DROP DOMAIN paid")


def test_postgresql_reads_a_type_the_driver_cannot_decode_as_text(session, postgresql):
    postgresql.execute("DROP TABLE IF EXISTS feedback")
    postgresql.execute(
        "CREATE TABLE feedback "
        "(id INTEGER, host INET, flags BIT(3), code CHAR(3), sum NUMERIC)")
    postgresql.execute(
        "INSERT INTO feedback VALUES (1, '10.0.0.1', '101', 'a', 'NaN'), "
        "(2, '10.0.0.0/8', '000', 'abc', 'Infinity')")
    assert _values(session, "SELECT host, flags, code, sum FROM shop.feedback "
                            "ORDER BY id") == [
        ["10.0.0.1", "10.0.0.0/8"], ["101", "000"], ["a", "abc"], ["NaN", "Infinity"]]
    assert _ids(session, "WHERE r.host = '10.0.0.1'") == [1]
    assert _ids(session, "WHERE r.flags = '101'") == [1]
    assert _ids(session, "WHERE r.code IN ('a', 'abc')") == [1, 2]
    assert _ids(session, "WHERE r.sum = 'NaN'") == [1]
    scan = _scan(session, "SELECT r.id FROM shop.feedback r WHERE r.host = '10.0.0.1'")
    assert scan.endswith('"feedback"."id", abbrev("feedback"."host") AS "host" '
                         'FROM "feedback"')
    postgresql.execute("DROP TABLE feedback")


def test_a_postgresql_time_compares_with_a_time_literal_and_fails_at_24_hours(
        session, postgresql):
    postgresql.execute("DROP TABLE IF EXISTS feedback")
    postgresql.execute("CREATE TABLE feedback (id INTEGER, opens TIME)")
    postgresql.execute("INSERT INTO feedback VALUES (1, '09:00:00'), (2, '17:30:00')")
    assert _ids(session, "WHERE r.opens > TIME '12:00:00'") == [2]
    assert _ids(
        session, "WHERE r.opens BETWEEN TIME '08:00:00' AND TIME '10:00:00'") == [1]
    postgresql.execute("INSERT INTO feedback VALUES (3, '24:00:00')")
    with pytest.raises(RuntimeError, match="Cannot read column opens .* 24:00:00"):
        _ids(session, "WHERE r.opens > TIME '12:00:00'")
    postgresql.execute("DROP TABLE feedback")


def test_a_postgresql_scan_that_stops_early_ends_its_statement(session, postgresql):
    postgresql.execute("DROP VIEW IF EXISTS numbers")
    postgresql.execute("DROP VIEW IF EXISTS waits")
    postgresql.execute(
        "CREATE VIEW numbers AS SELECT a * 3000 + b AS id, md5(a::text) AS body "
        "FROM generate_series(1, 3000) a, generate_series(1, 3000) b")
    postgresql.execute("CREATE VIEW waits AS SELECT 1 AS id FROM pg_sleep(60)")
    session.attach("early", postgresql_adbc("quail_early"))
    for text in ("SELECT id FROM early.numbers WHERE body LIKE '%7' LIMIT 5",
                 "SELECT id FROM early.waits UNION ALL "
                 "SELECT id FROM early.numbers LIMIT 5"):
        assert session.sql(text).collect().num_rows == 5
        assert _connections(postgresql, "quail_early") == 0
    postgresql.execute("DROP VIEW numbers")
    postgresql.execute("DROP VIEW waits")


def test_a_wide_postgresql_union_runs_16_scans_at_once_and_keeps_no_connection(
        session, postgresql):
    postgresql.execute("DROP VIEW IF EXISTS scans")
    postgresql.execute(
        "CREATE VIEW scans AS SELECT (SELECT count(*) FROM pg_stat_activity "
        "WHERE application_name = 'quail_wide' AND state = 'active') AS running "
        "FROM pg_sleep(0.3)")
    session.attach("wide", postgresql_adbc("quail_wide"))
    union = " UNION ALL ".join(["SELECT running FROM wide.scans"] * 40)
    most, = _values(session, f"SELECT MAX(running) FROM ({union})")
    assert 1 < most[0] <= 16
    assert _connections(postgresql, "quail_wide") == 0
    postgresql.execute("DROP VIEW scans")


def test_postgresql_oid_and_money_read_as_the_database_shows_them(session, postgresql):
    postgresql.execute("DROP TABLE IF EXISTS feedback")
    postgresql.execute("CREATE TABLE feedback (id INTEGER, object OID, paid MONEY)")
    postgresql.execute(
        "INSERT INTO feedback VALUES (1, 4294967295, '12.50'), (2, 5, '-3')")
    assert _values(session, "SELECT object, paid FROM shop.feedback ORDER BY id") == [
        [4294967295, 5], [Decimal("12.50"), Decimal("-3.00")]]
    assert _ids(session, "WHERE r.object > 5") == [1]
    assert _ids(session, "WHERE r.object <= 0") == []
    postgresql.execute("DROP TABLE feedback")


def test_a_postgresql_connection_the_server_closed_is_replaced(session, postgresql):
    postgresql.execute("DROP TABLE IF EXISTS feedback")
    postgresql.execute("CREATE TABLE feedback (id INTEGER)")
    postgresql.execute("INSERT INTO feedback VALUES (7)")
    session.attach("closed", postgresql_adbc("quail_closed"))
    ids = "SELECT r.id FROM closed.feedback r"
    assert session.sql(ids).collect().column(0).to_pylist() == [7]
    postgresql.execute(
        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
        "WHERE application_name = 'quail_closed'")
    postgresql.fetchall()
    assert session.sql(ids).collect().column(0).to_pylist() == [7]
    assert session.sql(f"{ids} WHERE r.id = 7").collect().column(0).to_pylist() == [7]
    postgresql.execute("DROP TABLE feedback")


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
        quail.ADBC(uri=f"profile:{profile}"),
        quail.ADBC(driver=SQLITE_ADBC,
                   uri=f"file:{tmp_path}/x?mode=bad&password=secret"),
        quail.ADBC(driver=SQLITE_ADBC, uri=f"file:{tmp_path}/x",
                   db_kwargs={"password": "secret"}),
        quail.ADBC(driver=SQLITE_ADBC, uri=f"file:{tmp_path}/x",
                   db_kwargs={"token": "secret"}),
        quail.ADBC(driver=POSTGRESQL_ADBC, uri="postgresql://reader:secret"),
        quail.ADBC(driver=POSTGRESQL_ADBC, uri="postgresql://reader:%73ecret"),
        quail.ADBC(driver=POSTGRESQL_ADBC, uri="postgresql://reader:secret/word@db"),
        quail.ADBC(driver=POSTGRESQL_ADBC, uri="postgresql://reader:word@secret@db"),
        quail.ADBC(driver=POSTGRESQL_ADBC,
                   db_kwargs={"uri": "postgresql://reader:secret"}),
        quail.ADBC(driver=POSTGRESQL_ADBC, uri="host=localhost password=word secret"),
        quail.ADBC(driver=POSTGRESQL_ADBC, uri="host=localhost password = word secret"),
        quail.ADBC(driver=POSTGRESQL_ADBC, uri="host=localhost password=word\nsecret"),
        quail.ADBC(driver=FLIGHT_SQL_ADBC, uri='grpc://reader:sec"ret@localhost:port'),
        quail.ADBC(driver=FLIGHT_SQL_ADBC, uri="grpc://reader:sec\\ret@localhost:port"),
        quail.ADBC(driver=FLIGHT_SQL_ADBC, uri="grpc://reader:sec\x01ret@localhost:1"),
        *(quail.ADBC(driver=SQLITE_ADBC, uri=f"file:{tmp_path}/x",
                     db_kwargs={name: "secret"})
          for name in ("passwd", "passphrase", "adbc.flight.sql.authorization_header",
                       "adbc.bigquery.sql.auth_credentials")),
        quail.ODBC("Driver={Missing;PWD=secret"),
        quail.ODBC("Driver=/missing/secret.so;PWD={secret}"),
    ):
        with pytest.raises(RuntimeError, match="Cannot open") as error:
            session.attach("shop", source)
        assert "secret" not in str(error.value)
        assert "ret@" not in str(error.value)
        assert "secret" not in repr(source)
    for name in ("authority", "keyspace", "username"):
        with pytest.raises(RuntimeError, match="Cannot open .*='visible'"):
            session.attach("shop", quail.ADBC(
                driver=SQLITE_ADBC, uri=f"file:{tmp_path}/x?mode=bad",
                db_kwargs={name: "visible"}))
    with pytest.raises(RuntimeError, match="hides the driver's message") as error:
        session.attach("shop", quail.ODBC("Driver=/missing/abracadabra.so;PWD=a"))
    assert "abr" not in str(error.value)
    with pytest.raises(ValueError, match="takes text") as error:
        session.attach("shop", quail.ADBC(
            driver=SQLITE_ADBC, db_kwargs={"password": 12345678}))
    assert "12345678" not in str(error.value)


def test_an_error_after_attach_keeps_credentials_out_of_the_message(
        session, database, tmp_path):
    path = tmp_path / "reviews.db"
    profile = tmp_path / "shop.toml"
    profile.write_text(f'profile_version = 1\ndriver = "{SQLITE_ADBC}"\n'
                       f'[Options]\nuri = "{path}"\n')
    session.attach("adbc", quail.ADBC(
        driver=SQLITE_ADBC, uri=f"file:{path}?password=secret"))
    session.attach("odbc", quail.ODBC(
        sqlite_odbc(path).connection_string + ";PWD=secret"))
    session.attach("profile", quail.ADBC(uri=f"profile://{profile}"))
    session.attach("option", quail.ADBC(
        driver=SQLITE_ADBC, uri=str(path),
        db_kwargs={"adbc.sqlite.query.batch_rows": "64"}))
    with pytest.raises(CompileError, match="no such table: main.secret"):
        session.sql("SELECT * FROM option.secret")
    for name in ("adbc", "odbc"):
        with pytest.raises(CompileError, match="no such table") as error:
            session.sql(f"SELECT * FROM {name}.secret")
        assert "secret" not in str(error.value)
    with pytest.raises(CompileError, match="hides the driver's message") as error:
        session.sql("SELECT * FROM profile.feedback")
    assert "no such table" not in str(error.value)


def test_attach_refuses_a_name_sql_cannot_use(session, tmp_path):
    for name in ("", "shop@1", "shop\0", "s" * 256):
        with pytest.raises(RuntimeError, match="name has 1 to 255 bytes"):
            session.attach(name, sqlite_adbc(tmp_path / "reviews.db"))
    # attach checks the name before it opens the database
    missing = quail.ADBC(driver="postgresql://quail:hunter2secret@127.0.0.1:1/shop")
    with pytest.raises(RuntimeError, match="name has 1 to 255 bytes"):
        session.attach("", missing)
    assert repr(missing) == "ADBC(driver='postgresql://***')"


def test_one_of_two_attach_calls_on_a_name_at_once_is_refused(session, tmp_path):
    with pytest.raises(RuntimeError, match="Cannot open"):
        session.attach("shop0", quail.ODBC("Driver=/missing/driver.so"))
    for name in (f"shop{number}" for number in range(10)):
        both, outcomes = threading.Barrier(2), []

        def attach(path, name=name, both=both, outcomes=outcomes):
            both.wait()
            try:
                session.attach(name, sqlite_adbc(path))
                outcomes.append("attached")
            except RuntimeError as error:
                outcomes.append(str(error))

        threads = [threading.Thread(target=attach, args=(tmp_path / f"{side}.db",))
                   for side in ("left", "right")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert sorted(outcomes) == [
            f"Error during planning: The name {name} is already attached", "attached"]


def test_a_name_takes_no_table_while_its_database_opens(session, tmp_path):
    with closing(socket.socket()) as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        port = silent.getsockname()[1]
        unanswered = quail.ADBC(
            driver=POSTGRESQL_ADBC,
            uri=f"postgresql://reader@127.0.0.1:{port}/shop?connect_timeout=2")
        outcomes = []

        def attach():
            try:
                session.attach("shop", unanswered)
            except RuntimeError as error:
                outcomes.append(str(error))

        opening = threading.Thread(target=attach)
        opening.start()
        time.sleep(0.5)
        with pytest.raises(RuntimeError, match="shop is still opening"):
            session.sql("CREATE TABLE shop.mine AS SELECT 1 AS id").collect()
        with pytest.raises(RuntimeError, match="shop is still opening"):
            session.register("shop.mine", REVIEWS)
        opening.join()
    assert len(outcomes) == 1 and "Cannot open ADBC database" in outcomes[0]
    session.attach("shop", sqlite_adbc(tmp_path / "reviews.db"))


def test_attach_refuses_a_source_that_is_not_one_database(session):
    with pytest.raises(RuntimeError, match="this one has neither"):
        session.attach("shop", quail.ODBC(None))
    both = {"connection_string": "Driver=Missing", "uri": "sqlite://shop"}
    with pytest.raises(RuntimeError, match="this one has both"):
        session.datafusion.attach_database("shop", json.dumps(both))


def test_attach_on_a_closed_session_says_the_session_is_closed(tmp_path):
    session = quail.Session(CONFIG, tokenizer=TOKENIZER)
    session.close()
    with pytest.raises(RuntimeError, match="this session is closed"):
        session.attach("shop", sqlite_adbc(tmp_path / "reviews.db"))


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

