"""Session.register takes each kind of table, and the file loaders read files."""

import sqlite3
from contextlib import closing
from importlib.resources import files
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from helpers.oracle import Oracle, oracle_executor
from helpers.sessions import CONFIG, TOKENIZER

import quail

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


def _sqlite_odbc(path, table="feedback"):
    library = Path("/opt/homebrew/lib/libsqlite3odbc.dylib")
    if not library.exists():
        library = next(Path("/usr/lib").glob("*/odbc/libsqlite3odbc.so"), None)
    if not library:
        pytest.skip("install the SQLite ODBC driver")
    return quail.ODBC(f"Driver={library};Database={path};BigInt=1", table=table)


@pytest.fixture(params=["adbc", "odbc"])
def database(request, tmp_path):
    path = tmp_path / "reviews.db"
    if request.param == "adbc":
        library = files("adbc_driver_sqlite") / "libadbc_driver_sqlite.so"
        source = quail.ADBC(str(path), table="feedback", driver=str(library))
    else:
        source = _sqlite_odbc(path)
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        yield connection, source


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


@pytest.mark.parametrize("read_first", [False, True])
def test_closing_a_database_stream_releases_the_workers(session, database, read_first):
    connection, source = database
    connection.execute("CREATE TABLE feedback (id TEXT, body TEXT)")
    connection.executemany(
        "INSERT INTO feedback VALUES (:id, :body)", REVIEWS.to_pylist())
    session.register("reviews", source, id_col="id")
    workers = oracle_executor(Oracle(filters={"r": {"q1:": [1, 0, 1, 1]}}))
    query = session.sql(QUERY)
    stream = query.execute_stream(batch_rows=1, physical_executor=workers)
    with closing(stream) as reader:
        if read_first:
            assert next(reader).column(0).to_pylist() == ["r0"]
    assert workers._workers is None


def test_odbc_reads_blobs_from_a_table_named_order(session, tmp_path):
    path = tmp_path / "reviews.db"
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        connection.execute('CREATE TABLE "order" (id INTEGER, data BLOB)')
        connection.executemany('INSERT INTO "order" VALUES (?, ?)',
                               [(1, b"ab"), (2, None), (3, b"\x00")])
        session.register("files", _sqlite_odbc(path, 'main."order"'))
        data = session.sql("SELECT data FROM files ORDER BY id").collect()
        assert data.column(0).to_pylist() == [b"ab", None, b"\x00"]


def test_an_odbc_read_error_cannot_drop_rows_from_a_count(session, tmp_path):
    path = tmp_path / "reviews.db"
    with closing(sqlite3.connect(path, autocommit=True)) as connection:
        connection.execute("CREATE TABLE feedback (id INTEGER, body TEXT)")
        connection.execute("INSERT INTO feedback VALUES (?, ?)", (2**40, "x" * 2**20))
        session.register("reviews", _sqlite_odbc(path))
        ids = session.sql("SELECT id FROM reviews").collect()
        assert ids.column(0).to_pylist() == [2**40]
        with pytest.raises(RuntimeError, match="truncation"):
            session.sql("SELECT COUNT(body) FROM reviews").collect()


def test_an_invalid_adbc_uri_keeps_the_password_out_of_the_error(session):
    with pytest.raises(ValueError, match="ADBC URI") as error:
        session.register("reviews", quail.ADBC("password=secret", table="feedback"))
    assert "secret" not in str(error.value)


def test_a_connection_error_keeps_credentials_out_of_the_message(session, tmp_path):
    profile = tmp_path / "shop.toml"
    profile.write_text('profile_version = 1\ndriver = "sqlite"\n'
                       '[Options]\npassword = "secret\n')
    library = files("adbc_driver_sqlite") / "libadbc_driver_sqlite.so"
    for source in (
        quail.ADBC(f"profile://{profile}", table="feedback"),
        quail.ADBC(f"file:{tmp_path}/x?mode=bad&password=secret",
                   table="feedback", driver=str(library)),
        quail.ODBC("Driver={Missing;PWD=secret", table="feedback"),
    ):
        with pytest.raises(RuntimeError, match="Cannot open") as error:
            session.register("reviews", source)
        assert "secret" not in str(error.value)


def test_a_null_byte_cannot_shorten_an_odbc_database_path(session, tmp_path):
    with pytest.raises(ValueError, match="null byte"):
        session.register("reviews", _sqlite_odbc(f"{tmp_path}/shop.db\x00other"))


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
    from quail.common.expressions import CompileError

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

