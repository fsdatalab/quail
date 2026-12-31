"""Quail Server in Rust: a client uploads tables and runs SQL over Arrow Flight."""

import concurrent.futures
import contextlib
import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path

import pyarrow as pa
import pyarrow.flight as flight
import pytest
from adbc_driver_flightsql import DatabaseOptions, dbapi
from adbc_driver_manager import AdbcStatusCode, StatementOptions
from helpers.databases import SQLITE_ADBC, sqlite_adbc, sqlite_odbc
from helpers.iceberg import LocalIcebergRestCatalog
from helpers.sessions import CONFIG

import quail
import quail.remote.client
from quail.common.expressions import CompileError

REPOSITORY = Path(__file__).resolve().parents[2]
SERVER = Path(sys.executable).parent / "quail-server"
WORKER = REPOSITORY / "tests" / "helpers" / "oracle_worker.py"

REVIEWS = pa.table({
    "id": [f"r{index}" for index in range(6)],
    "body": [f"review {index} " + "pad " * index for index in range(6)],
})
ID_COLUMN = {"adbc.flight.sql.rpc.call_header.x-quail-id-column": "id"}
QUERY = ("SELECT r.id FROM reviews r "
         "WHERE AI_FILTER(PROMPT('q1: {0}', r.body)) ORDER BY r.id")

pytestmark = pytest.mark.skipif(
    not SERVER.exists(),
    reason="quail-server is not installed; run tools/build.sh")


class _Client(flight.FlightClient):
    """A Flight client that remembers the address it called."""

    def __init__(self, endpoint, **options):
        super().__init__(endpoint, **options)
        self.endpoint = endpoint


@contextlib.contextmanager
def serving(data, delay=0.0, token="", chunk_tokens=0, certificate=None, idle=None,
            oracle_log=None):
    """A Flight client of a server on `data` whose workers answer from an oracle.

    Args:
        data: The server's data directory.
        delay: Seconds each filter answer takes.
        token: The server's token; without one it takes every call.
        chunk_tokens: The workers' forward pass size; the plan's when 0.
        certificate: A folder to write a certificate in; the server then
            serves over TLS, and the client trusts ``cert.pem`` there.
        idle: Seconds the server waits for a client to read a batch.
        oracle_log: A file recording worker starts and completed answers.
    """
    patience = [] if idle is None else ["--idle-timeout", str(idle)]
    encrypted = []
    if certificate is not None:
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
             "-subj", "/CN=quail", "-addext", "subjectAltName=IP:127.0.0.1",
             "-keyout", "key.pem", "-out", "cert.pem"],
            cwd=certificate, check=True, capture_output=True)
        encrypted = ["--tls-cert", str(Path(certificate) / "cert.pem"),
                     "--tls-key", str(Path(certificate) / "key.pem")]
    options = flight.FlightCallOptions(headers=[] if not token else [
        (b"authorization", f"Bearer {token}".encode())])
    with socket.socket() as found:
        found.bind(("127.0.0.1", 0))
        port = found.getsockname()[1]
    server = subprocess.Popen(
        [str(SERVER), "--model", "qwen3-4b-fp8", "--device", "h100-sxm",
         "--listen", f"127.0.0.1:{port}", "--data", str(data), *encrypted,
         *patience],
        env={**os.environ, "QUAIL_WORKER": f"{sys.executable} {WORKER}",
             "QUAIL_ORACLE_LOG": str(oracle_log or ""),
             "QUAIL_ORACLE_DELAY": str(delay),
             "QUAIL_ORACLE_CHUNK_TOKENS": str(chunk_tokens),
             "QUAIL_SERVER_TOKEN": token})
    try:
        client = _Client(f"grpc://127.0.0.1:{port}") if not encrypted else _Client(
            f"grpc+tls://127.0.0.1:{port}",
            tls_root_certs=(Path(certificate) / "cert.pem").read_bytes())
        with closing(client):
            deadline = time.monotonic() + 60
            while True:
                try:
                    list(client.list_actions(options))
                    break
                except flight.FlightUnavailableError:
                    assert server.poll() is None, "quail-server exited"
                    assert time.monotonic() < deadline, "quail-server did not start"
                    time.sleep(0.1)
            login = {} if not token else {
                "adbc.flight.sql.authorization_header": f"Bearer {token}"}
            trusted = {} if not encrypted else {
                "adbc.flight.sql.client_option.tls_root_certs":
                    (Path(certificate) / "cert.pem").read_text()}
            with (_adbc(client, **login, **trusted, **ID_COLUMN) as connection,
                  connection.cursor() as cursor):
                cursor.adbc_ingest("reviews", REVIEWS, mode="replace")
            yield client
    finally:
        server.terminate()
        server.wait(timeout=10)


def _act(client, name, body) -> dict | list:
    text = body if isinstance(body, str) else json.dumps(body)
    answer, = client.do_action(flight.Action(name, text.encode()))
    return json.loads(answer.body.to_pybytes())


def _server(client):
    """The remote session's client, which submits and polls queries."""
    return closing(quail.remote.client.ServerClient(client.endpoint))


def _finished(server, query_id):
    """Wait for a submission to finish; return its status."""
    deadline = time.monotonic() + 30
    while not (status := server.status(query_id)).done:
        assert time.monotonic() < deadline, status
        time.sleep(0.05)
    return status


def _running(run) -> None:
    """Wait until the server runs a submission."""
    deadline = time.monotonic() + 30
    while run.status().state != "running":
        assert time.monotonic() < deadline
        time.sleep(0.05)


def _field(number: int, value: bytes) -> bytes:
    """A length-delimited protobuf field."""
    def varint(value: int) -> bytes:
        return bytes([value & 0x7F | 0x80]) + varint(value >> 7) if value > 0x7F \
            else bytes([value])
    return varint(number << 3 | 2) + varint(len(value)) + value


def _message(name: str, value: bytes = b"") -> bytes:
    """A Flight SQL message, as a driver encodes it."""
    url = f"type.googleapis.com/arrow.flight.protocol.sql.{name}".encode()
    return _field(1, url) + _field(2, value)


def _command(name: str, value: bytes = b"") -> flight.FlightDescriptor:
    """The descriptor of a Flight SQL command."""
    return flight.FlightDescriptor.for_command(_message(name, value))


def _ticket(client, sql, *options) -> flight.Ticket:
    """The ticket the server gives for a query's rows."""
    asked = _command("CommandStatementQuery", _field(1, sql.encode()))
    return client.get_flight_info(asked, *options).endpoints[0].ticket


def _rows(client, sql) -> dict:
    return client.do_get(_ticket(client, sql)).read_all().to_pydict()


def _cancel(client, info) -> None:
    list(client.do_action(
        flight.Action("CancelFlightInfo", _field(1, info.serialize()))))


def _adbc(client, **options):
    """An ADBC connection to the server, through the stock Flight SQL driver."""
    return dbapi.connect(client.endpoint, db_kwargs=options, autocommit=True)


def test_a_session_with_an_endpoint_uploads_its_tables_and_runs_its_queries(
        tmp_path):
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        session.register("notes", quail.DocumentProvider.from_table(
            REVIEWS, id_col="id"))
        query = session.sql(QUERY.replace("reviews", "notes"))
        assert query.collect().to_pydict() == {"r.id": ["r0", "r2", "r4"]}
        explained = query.explain()
        assert explained.startswith("logical_plan:\n")
        assert "\n\nphysical_plan:\n" in explained
        assert "ModelRegionExec" in explained and "\n\nmodel_region_1:\n" in explained
        run = query.submit()
        assert run.collect().to_pydict() == {"r.id": ["r0", "r2", "r4"]}
        assert run.status().num_rows == 3
        again = session.get_run(run.id)
        assert again.collect(limit=2).to_pydict() == {"r.id": ["r0", "r2"]}
        with closing(again.execute_stream(batch_rows=2)) as batches:
            assert [batch.num_rows for batch in batches] == [2, 1]
        with pytest.raises(CompileError, match="missing"):
            session.sql("SELECT * FROM missing").collect()
        with pytest.raises(CompileError, match="missing"):
            _ = session.sql("SELECT * FROM missing").schema


def test_a_submission_returns_the_types_a_direct_query_declares(tmp_path):
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        query = session.sql(
            "SELECT 'text' AS body, ['text'] AS words, CAST(1 AS INT) AS n "
            "UNION ALL SELECT 'other', ['a'], CAST(9000000000 AS BIGINT) ORDER BY n")
        direct = query.collect()
        saved = query.submit().collect()
        assert query.schema == direct.schema == saved.schema
        assert saved.schema.types == [pa.string(), pa.list_(pa.string()), pa.int64()]
        assert saved == direct
        assert saved.column(2).to_pylist() == [1, 9000000000]


class TestServerAttachments:
    @pytest.fixture(scope="class")
    @classmethod
    def endpoint(cls, tmp_path_factory):
        with serving(tmp_path_factory.mktemp("attachments")) as client:
            yield client.endpoint

    @pytest.mark.parametrize("name,source", [
        ("adbc", sqlite_adbc), ("odbc", sqlite_odbc),
    ], ids=["adbc", "odbc"])
    def test_a_session_with_an_endpoint_attaches_a_database_the_server_reads(
            self, tmp_path, endpoint, name, source):
        path = tmp_path / "shop.db"
        shop = source(path)
        rows = REVIEWS.to_pylist()
        with (closing(sqlite3.connect(path, autocommit=True)) as database,
              quail.Session(CONFIG, endpoint=endpoint) as session):
            database.execute("CREATE TABLE feedback (id TEXT, body TEXT)")
            database.executemany("INSERT INTO feedback VALUES (:id, :body)", rows[:4])
            session.attach(name, shop)
            query = session.sql(QUERY.replace("reviews", f"{name}.feedback"))
            assert query.collect().to_pydict() == {"r.id": ["r0", "r2"]}
            database.executemany("INSERT INTO feedback VALUES (:id, :body)", rows[4:])
            assert query.collect().to_pydict() == {"r.id": ["r0", "r2", "r4"]}

    def test_the_server_keeps_historical_and_current_iceberg_counts_separate(
            self, tmp_path, endpoint):
        with (closing(LocalIcebergRestCatalog(tmp_path)) as lake,
              quail.Session(CONFIG, endpoint=endpoint) as session):
            table = lake.create_simple_table("shop", "reviews", REVIEWS.slice(0, 2))
            snapshot = table.current_snapshot().snapshot_id
            table.append(REVIEWS.slice(2))
            session.attach("lake", quail.Iceberg(uri=lake.uri))
            query = session.sql(f"""
                SELECT
                  (SELECT count(*) FROM lake.shop.reviews r) AS current_count,
                  (SELECT count(*) FROM lake.shop.reviews VERSION AS OF {snapshot} r)
                    AS old_count
            """)
            assert query.collect().to_pydict() == {
                "current_count": [6], "old_count": [2],
            }

    def test_two_clients_cannot_attach_the_same_name_at_once(
            self, tmp_path, endpoint):
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            barrier = threading.Barrier(2, timeout=10)

            def attach(index):
                with quail.Session(CONFIG, endpoint=endpoint) as session:
                    barrier.wait()
                    try:
                        session.attach("shop", sqlite_adbc(tmp_path / f"{index}.db"))
                    except RuntimeError as error:
                        assert "already attached" in str(error)
                        return False
                    return True

            assert sorted(pool.map(attach, range(2))) == [False, True]


def test_an_adbc_client_attaches_a_database_while_a_query_runs(tmp_path):
    path = tmp_path / "shop.db"
    with closing(sqlite3.connect(path, autocommit=True)) as database:
        database.execute("CREATE TABLE feedback (id TEXT)")
        database.execute("INSERT INTO feedback VALUES ('r0')")
    attach = f"ATTACH '{path}' AS shop (TYPE '{SQLITE_ADBC}')"
    with (serving(tmp_path, delay=1) as client,
          quail.Session(CONFIG, endpoint=client.endpoint) as session,
          _adbc(client) as connection, connection.cursor() as cursor):
        with pytest.raises(RuntimeError, match="Cannot open") as error:
            session.attach("broken", quail.ADBC(
                driver=SQLITE_ADBC,
                uri=f"file:{tmp_path}/x?mode=bad&password=secret"))
        assert "secret" not in str(error.value)
        running = session.sql(QUERY).submit()
        _running(running)
        cursor.execute(attach)
        assert connection.adbc_get_table_schema(
            "feedback", db_schema_filter="shop").names == ["id"]
        with pytest.raises(RuntimeError, match="run ATTACH without submit"):
            session.sql(attach.replace("shop (", "later (")).submit()
        assert running.status().state == "running"
        running.cancel()
        assert cursor.execute("SELECT id FROM shop.feedback").fetchall() == [("r0",)]


def test_a_table_that_a_session_registers_is_its_alone(tmp_path):
    counted = "SELECT count(*) AS n FROM reviews"
    with (serving(tmp_path, delay=0.1) as client,
          quail.Session(CONFIG, endpoint=client.endpoint) as one):
        one.register("reviews", REVIEWS.slice(0, 3), id_col="id")
        with quail.Session(CONFIG, endpoint=client.endpoint) as two:
            two.register("reviews", REVIEWS.slice(3), id_col="id")
            assert one.sql(QUERY).collect().to_pydict() == {"r.id": ["r0", "r2"]}
            assert two.sql(QUERY).collect().to_pydict() == {"r.id": ["r3", "r5"]}
            assert two.sql(counted).collect().to_pydict() == {"n": [3]}
            two.sql("DROP TABLE reviews").collect()
            assert two.sql(counted).collect().to_pydict() == {"n": [6]}
            two.register("notes", REVIEWS.slice(3), id_col="id")
            running = one.sql(QUERY).submit()
            waiting = two.sql(QUERY.replace("reviews", "notes")).submit()
        assert running.collect().to_pydict() == {"r.id": ["r0", "r2"]}
        # the query outlives the session that registered its table
        assert one.get_run(waiting.id).collect().to_pydict() == {
            "r.id": ["r3", "r5"]}
        with pytest.raises(CompileError, match="notes"):
            one.sql("SELECT * FROM notes").collect()
        assert _rows(client, counted) == {"n": [6]}


def test_replacing_a_registered_table_keeps_it_private(tmp_path):
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        session.register("reviews", REVIEWS.slice(0, 3))
        session.sql("CREATE OR REPLACE TABLE reviews AS "
                    "SELECT * FROM reviews WHERE id = 'r1'").collect()
        with pytest.raises(RuntimeError, match="(?i)cast"):
            session.sql("CREATE OR REPLACE TABLE reviews AS "
                        "SELECT CAST(body AS INT) FROM reviews").collect()
        kept = session.sql("SELECT id FROM reviews").collect()
        assert kept.column(0).to_pylist() == ["r1"]
        session.sql("CREATE OR REPLACE VIEW reviews AS SELECT 'mine' AS id").collect()
        view = session.sql("SELECT id FROM reviews").collect()
        assert view.column(0).to_pylist() == ["mine"]
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}


def test_a_remote_session_registers_the_names_and_the_rows_a_local_one_does(tmp_path):
    large = pa.table({"id": ["n0"], "body": ["long " * 1_200_000]})
    tables = {"Notes": REVIEWS, '"My.Notes"': REVIEWS, "public.kept": REVIEWS,
              "none": REVIEWS.slice(0, 0), "large": large}
    named = REVIEWS.rename_columns(["número %", "body"])

    def counts(session) -> list:
        for name, table in tables.items():
            session.register(name, table)
        session.register("named", named, id_col="número %")
        schema = session.sql(QUERY.replace("reviews", "notes")).schema
        assert schema.names == ["r.id"] and schema.types == [pa.string()]
        return [session.sql(f"SELECT count(*) AS n FROM {name}").collect().to_pydict()
                for name in (*tables, "notes", "named")]

    with serving(tmp_path) as client, quail.Session(CONFIG) as local, quail.Session(
            CONFIG, endpoint=client.endpoint) as remote:
        assert counts(remote) == counts(local) == [
            {"n": [count]} for count in (6, 6, 6, 0, 1, 6, 6)]
        assert remote.sql("SELECT body FROM large").collect().column(0)[0].as_py() == (
            large.column("body")[0].as_py())


def test_a_remote_explain_answers_during_a_query_and_measures_one_when_asked(tmp_path):
    with serving(tmp_path, delay=0.5, chunk_tokens=128) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        sql = "SELECT 1 AS plan_type, 2 AS plan"
        plan = session.sql(sql).explain()
        assert plan.startswith("logical_plan:")
        assert session.sql(f"/* plan */ EXPLAIN {sql}").explain() == plan
        query = session.sql(QUERY.replace(" ORDER BY r.id", ""))
        # the whole query takes 3 seconds of oracle answers
        with closing(query.execute_stream()) as reader:
            reader.read_next_batch()
            began = time.monotonic()
            assert "model_region_1:" in query.explain()
            assert time.monotonic() - began < 1
        # closing the stream stopped the query, so the next one runs at once
        assert session.sql("SELECT 1 AS a").collect().to_pydict() == {"a": [1]}
        assert time.monotonic() - began < 1.5
        assert query.explain(analyze=True).startswith("Plan with Metrics:")


def test_an_adbc_client_runs_an_ai_query_and_reads_its_rows(tmp_path):
    token = {DatabaseOptions.AUTHORIZATION_HEADER.value: "Bearer secret"}
    with (serving(tmp_path, token="secret") as client,
          _adbc(client, **token) as connection,
          connection.cursor() as cursor):
        with pytest.raises(flight.FlightUnauthenticatedError):
            _act(client, "list", "")
        with quail.Session(CONFIG, endpoint=client.endpoint) as session:
            with pytest.raises(RuntimeError, match="needs its token"):
                session.sql("SELECT 1").collect()
        lower = flight.FlightCallOptions(headers=[(b"authorization", b"bearer secret")])
        with pytest.raises(pa.ArrowInvalid, match="one statement"):
            _ticket(client, "SELECT 1; SELECT 2", lower)
        assert cursor.adbc_execute_schema(QUERY).names == ["r.id"]
        kept = cursor.execute(QUERY)
        assert kept.fetch_arrow_table().to_pydict() == {"r.id": ["r0", "r2", "r4"]}
        with pytest.raises(dbapi.ProgrammingError, match="missing"):
            cursor.execute("SELECT * FROM missing")
        saved = quail.remote.client.ServerClient(client.endpoint, token="secret")
        with closing(saved):
            assert saved.submissions() == []


def test_a_view_survives_refused_ingests_and_stays_in_the_catalog(tmp_path):
    with serving(tmp_path) as client, _adbc(client) as connection:
        with connection.cursor() as cursor:
            cursor.execute("CREATE VIEW long AS SELECT * FROM reviews WHERE id > 'r3'")
            for mode in ("append", "replace"):
                with pytest.raises(dbapi.ProgrammingError, match="long is a view"):
                    cursor.adbc_ingest("long", REVIEWS.slice(0, 1), mode=mode)
            assert cursor.execute("SELECT count(*) FROM long").fetchall() == [(2,)]
        catalogs = connection.adbc_get_objects(depth="tables").read_all().to_pylist()
        assert [(table["table_name"], table["table_type"]) for catalog in catalogs
                for schema in catalog["catalog_db_schemas"]
                for table in schema["db_schema_tables"]] == [
                    ("long", "VIEW"), ("reviews", "TABLE")]


def test_an_adbc_client_ingests_a_table_and_queries_it(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        doubled = pa.table([["r9"], ["r9"]], names=["id", "id"])
        with pytest.raises(dbapi.ProgrammingError, match="two columns id"):
            cursor.adbc_ingest("notes", doubled, mode="create")
        assert cursor.adbc_ingest("notes", REVIEWS, mode="create") == 6
        with pytest.raises(dbapi.ProgrammingError, match="already exists") as refused:
            cursor.adbc_ingest("notes", REVIEWS, mode="create")
        assert refused.value.status_code == AdbcStatusCode.ALREADY_EXISTS
        for missing in ("missing", "x already exists"):
            with pytest.raises(
                    dbapi.ProgrammingError, match="doesn't exist") as refused:
                cursor.adbc_ingest(missing, REVIEWS, mode="append")
            assert refused.value.status_code == AdbcStatusCode.NOT_FOUND
        assert cursor.adbc_ingest("notes", REVIEWS.slice(0, 2), mode="replace") == 2
        counted = cursor.execute("SELECT count(*) AS n FROM notes")
        assert counted.fetch_arrow_table().to_pydict() == {"n": [2]}
        with pytest.raises(dbapi.ProgrammingError, match="doesn't exist") as refused:
            cursor.adbc_ingest("new", REVIEWS, mode="create", db_schema_name="missing")
        assert refused.value.status_code == AdbcStatusCode.NOT_FOUND


def test_an_adbc_client_reads_a_dictionary_a_large_list_and_a_union_column(tmp_path):
    kinds = pa.table({
        "kind": pa.array(["a", "b", "a"]).dictionary_encode(),
        "tags": pa.array([["x"], [], ["y", "z"]], pa.large_list(pa.string())),
        "mixed": pa.UnionArray.from_dense(
            pa.array([0, 1, 0], pa.int8()), pa.array([0, 0, 1], pa.int32()),
            [pa.array([1, 2]), pa.array(["x"])]),
    })
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.adbc_ingest("kinds", kinds, mode="create")
        read = cursor.execute("SELECT * FROM kinds").fetch_arrow_table()
        assert read.schema.types[:2] == [pa.string(), pa.list_(pa.string())]
        assert read.rename_columns(kinds.column_names).to_pydict() == kinds.to_pydict()


def test_an_adbc_client_logs_in_with_a_password_and_chooses_a_dialect(tmp_path):
    nulls = "SELECT x FROM (VALUES (1), (NULL)) AS t(x) ORDER BY x"
    header = "adbc.flight.sql.rpc.call_header.x-quail-dialect"
    with serving(tmp_path, token="test-token") as client:
        login = {"username": "quail", "password": "test-token"}
        with _adbc(client, **login) as connection, connection.cursor() as cursor:
            assert cursor.execute(nulls).fetchall() == [(1,), (None,)]
        with (_adbc(client, **login, **{header: "bq"}) as connection,
              connection.cursor() as cursor):
            assert cursor.execute(nulls).fetchall() == [(None,), (1,)]
        with (_adbc(client, **login, **{header: "klingon"}) as connection,
              connection.cursor() as cursor):
            with pytest.raises(dbapi.Error, match="(?i)dialect"):
                cursor.execute(nulls)
        with pytest.raises(dbapi.Error, match="(?i)unauthenticated"), _adbc(
                client, username="quail", password="wrong-pass"):
            pytest.fail("the server accepted a wrong password")


def test_a_server_with_a_certificate_serves_its_clients_over_tls(tmp_path, monkeypatch):
    with serving(tmp_path, certificate=tmp_path) as client:
        trusted = tmp_path / "cert.pem"
        monkeypatch.setenv("QUAIL_SERVER_CA", str(trusted))
        with quail.Session(CONFIG, endpoint=client.endpoint) as session:
            query = session.sql(QUERY)
            direct = query.collect()
            assert query.submit().collect() == direct
        roots = {DatabaseOptions.TLS_ROOT_CERTS.value: trusted.read_text()}
        with _adbc(client, **roots) as connection, connection.cursor() as cursor:
            assert cursor.execute("SELECT count(*) FROM reviews").fetchall() == [(6,)]
        plain = flight.FlightClient(client.endpoint.replace("grpc+tls", "grpc"))
        with closing(plain), pytest.raises(pa.ArrowException):
            list(plain.list_actions())


def test_a_cancel_action_stops_a_statement_that_runs_and_one_that_waits(tmp_path):
    with serving(tmp_path, delay=0.5, chunk_tokens=128) as client, \
            concurrent.futures.ThreadPoolExecutor() as pool:
        asked = _command("CommandStatementQuery", _field(1, QUERY.encode()))
        running, waiting = client.get_flight_info(asked), client.get_flight_info(asked)

        def read(info):
            # pyarrow's read_all turns a cancelled call into a KeyboardInterrupt
            ticket = info.endpoints[0].ticket
            return pool.submit(lambda: client.do_get(ticket).to_reader().read_all())

        first = read(running)
        time.sleep(0.5)
        began = time.monotonic()
        _cancel(client, waiting)
        second = read(waiting)
        _cancel(client, running)
        for reading in (first, second):
            with pytest.raises(pa.ArrowCancelled, match="stopped"):
                reading.result()
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}
        # the whole AI query takes 3 seconds of oracle answers
        assert time.monotonic() - began < 1.5
        # a cancelled ticket stays cancelled, and the statement runs when asked again
        with pytest.raises(pa.ArrowCancelled, match="stopped"):
            client.do_get(waiting.endpoints[0].ticket).to_reader().read_all()
        again = client.get_flight_info(asked).endpoints[0].ticket
        kept = client.do_get(again).read_all()
        assert kept.to_pydict() == {"r.id": ["r0", "r2", "r4"]}


def test_a_ticket_or_a_handle_the_server_did_not_make_names_no_statement(tmp_path):
    with serving(tmp_path) as client:
        ticket = _ticket(client, "SELECT 1 AS n").ticket
        other = _ticket(client, "SELECT 2 AS n")
        forged = ticket[:-1] + bytes([(ticket[-1] + 1) % 256])
        assert other.ticket != forged
        with pytest.raises(pa.ArrowKeyError, match="names no statement"):
            client.do_get(flight.Ticket(forged)).read_all()
        asked = _command("CommandPreparedStatementQuery", _field(1, b"\x00" * 16))
        with pytest.raises(pa.ArrowKeyError, match="names no prepared statement"):
            client.get_flight_info(asked)
        info = flight.FlightInfo(
            pa.schema([]), asked, [flight.FlightEndpoint(forged, [])])
        with pytest.raises(pa.ArrowKeyError, match="names no statement"):
            _cancel(client, info)
        assert client.do_get(other).read_all().to_pydict() == {"n": [2]}


def test_a_ticket_whose_read_began_outlasts_a_thousand_later_tickets(tmp_path):
    asked = _command("CommandStatementQuery", _field(1, QUERY.encode()))
    other = _command("CommandStatementQuery", _field(1, b"SELECT 1"))
    with serving(tmp_path, delay=0.5, chunk_tokens=128) as client, \
            concurrent.futures.ThreadPoolExecutor() as pool:
        running, waiting = client.get_flight_info(asked), client.get_flight_info(asked)

        def read(info):
            ticket = info.endpoints[0].ticket
            return pool.submit(lambda: client.do_get(ticket).to_reader().read_all())

        first = read(running)
        time.sleep(0.5)
        second = read(waiting)
        time.sleep(0.2)
        for _ in range(1100):
            client.get_flight_info(other)
        _cancel(client, waiting)
        with pytest.raises(pa.ArrowCancelled, match="stopped"):
            second.result()
        assert first.result().to_pydict() == {"r.id": ["r0", "r2", "r4"]}


def test_a_statement_that_changes_rows_runs_once_and_counts_them(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.execute("CREATE TABLE made (a BIGINT, b TEXT)")
        cursor.execute("INSERT INTO made VALUES (1, 'x'), (2, 'y')")
        assert cursor.execute("SELECT count(*) FROM made").fetchall() == [(2,)]
        listed = connection.adbc_get_table_schema("made")
        assert listed.types == [pa.int64(), pa.string()]
        cursor.executemany(
            "INSERT INTO made VALUES (?, ?)", [(3, "z"), (4, "w"), (5, "v")])
        assert cursor.rowcount == 3
        # a statement bound to no rows runs no times
        cursor.executemany("INSERT INTO made VALUES (?, ?)", pa.table({
            "a": pa.array([], pa.int64()), "b": pa.array([], pa.string())}))
        assert cursor.execute("SELECT count(*) FROM made").fetchall() == [(5,)]
        # a query bound to many rows returns the rows of each
        chosen = cursor.execute(
            "SELECT b FROM made WHERE a = ?", pa.table({"a": [5, 1]}))
        assert chosen.fetchall() == [("v",), ("x",)]
        # a later row may be NULL where the first is not
        nulls = cursor.execute("SELECT ? AS a", pa.table({"a": [1, None, 3]}))
        assert nulls.fetchall() == [(1,), (None,), (3,)]


def test_flight_sql_explains_a_write_but_refuses_to_analyze_it(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.execute("CREATE TABLE t AS SELECT 1 AS id UNION ALL SELECT 2")
        plan = cursor.execute("EXPLAIN DELETE FROM t").fetchall()
        assert any("delete" in text.lower() for _, text in plan)
        with pytest.raises(dbapi.Error, match="EXPLAIN ANALYZE"):
            cursor.execute("EXPLAIN ANALYZE UPDATE t SET id = 3").fetchall()
        assert cursor.execute("SELECT id FROM t ORDER BY id").fetchall() == [(1,), (2,)]
        cursor.execute("DELETE FROM t WHERE id = 1")
        assert cursor.execute("SELECT id FROM t").fetchall() == [(2,)]


def test_a_bound_ai_query_checks_its_parameters_and_returns_metrics(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        with pytest.raises(dbapi.ProgrammingError, match="takes 1 parameters, and 2"):
            cursor.execute("SELECT ? AS a", (1, 2))
        with pytest.raises(dbapi.ProgrammingError, match=r"both \? and \$n"):
            cursor.execute("SELECT ? AS a, $1 AS b", (1,))
        for position in (2, 65536):
            with pytest.raises(dbapi.ProgrammingError, match="number parameters"):
                cursor.adbc_prepare(f"SELECT ${position} AS a")
        chosen = QUERY.replace("ORDER BY", "AND r.id <> ? ORDER BY")
        assert cursor.execute(chosen, ("r0",)).fetchall() == [("r2",), ("r4",)]
        numbered = QUERY.replace("ORDER BY", "AND length(r.body) < $2 "
                                 "AND r.id <> $1 ORDER BY")
        assert cursor.execute(numbered, ("r0", 17.5)).fetchall() == [("r2",)]
        later = QUERY.replace("ORDER", "AND r.id > ? ORDER")
        analyzed = cursor.execute(f"EXPLAIN ANALYZE {later}", ("r1",)).fetchall()
        assert [kind for kind, _ in analyzed] == ["Plan with Metrics", "model_region_1"]


def test_ingests_at_once_keep_every_row_and_a_replace_hides_no_table(tmp_path):
    rows = pa.table({"n": list(range(10))})
    with serving(tmp_path) as client, concurrent.futures.ThreadPoolExecutor(8) as pool:
        def ingest(mode, times):
            with _adbc(client) as connection, connection.cursor() as cursor:
                for _ in range(times):
                    cursor.adbc_ingest("Many.Rows", rows, mode=mode)

        def count(times) -> set:
            with _adbc(client) as connection, connection.cursor() as cursor:
                counted = 'SELECT count(*) FROM "Many.Rows"'
                return {cursor.execute(counted).fetchall()[0][0] for _ in range(times)}

        def listed(times) -> set:
            asked = _command("CommandGetTables")
            return {"Many.Rows" in client.do_get(client.get_flight_info(asked)
                    .endpoints[0].ticket).read_all()["table_name"].to_pylist()
                    for _ in range(times)}

        ingest("create", 1)
        for appended in [pool.submit(ingest, "append", 10) for _ in range(6)]:
            appended.result()
        assert count(1) == {610}
        replacing = [pool.submit(ingest, "replace", 40) for _ in range(2)]
        listing = pool.submit(listed, 400)
        assert pool.submit(count, 200).result() <= {10, 610}
        assert listing.result() == {True}
        for replaced in replacing:
            replaced.result()
        assert count(1) == {10}


def test_a_stop_with_no_ai_call_keeps_the_workers_for_the_next_ai_query(tmp_path):
    slow = _command("CommandStatementQuery", _field(
        1, b"CREATE TABLE big AS SELECT count(*) "
           b"FROM generate_series(1, 100000000000)"))
    log = tmp_path / "worker.log"
    with serving(tmp_path, oracle_log=log) as client, _server(client) as server:
        assert _rows(client, QUERY) == {"r.id": ["r0", "r2", "r4"]}
        status = _finished(server, server.submit(
            "SELECT count(*) FROM generate_series(1, 400000000) t(v) WHERE v % 7 = 3",
            "snowflake", timeout_s=0.2))
        assert status.state == "failed" and "timed out" in status.error
        assert status.finished_at - status.started_at < 1
        with pytest.raises((flight.FlightTimedOutError, flight.FlightCancelledError)):
            client.get_flight_info(slow, flight.FlightCallOptions(timeout=0.2))
        assert _rows(client, QUERY) == {"r.id": ["r0", "r2", "r4"]}
        assert log.read_text().count("worker ") == 1


def test_a_client_that_stops_reading_gives_up_the_turn(tmp_path):
    many = "SELECT value, repeat('x', 1000) AS pad FROM generate_series(1, 2000000)"
    with serving(tmp_path, idle=1) as client:
        unread = client.do_get(_ticket(client, many))
        began = time.monotonic()
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}
        assert time.monotonic() - began < 10
        with pytest.raises(flight.FlightTimedOutError, match="no client read"):
            unread.read_all()
        # the server ends on SIGTERM while a statement runs and no one reads it
        client.do_get(_ticket(client, many))


def test_a_client_that_leaves_during_a_statement_without_rows_stops_it(tmp_path):
    slow = "CREATE TABLE kept AS " + QUERY.replace(" ORDER BY r.id", "")
    asked = _command("CommandStatementQuery", _field(1, slow.encode()))
    with serving(tmp_path, delay=0.5, chunk_tokens=128) as client:
        # the client names its own timeout either way
        with pytest.raises((flight.FlightTimedOutError, flight.FlightCancelledError)):
            client.get_flight_info(asked, flight.FlightCallOptions(timeout=0.5))
        # the next query waits for the turn, and the table was never made
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}
        with pytest.raises(pa.ArrowInvalid, match="kept"):
            _rows(client, "SELECT count(*) AS n FROM kept")


def test_an_adbc_client_that_closes_its_cursor_stops_the_query(tmp_path):
    with (serving(tmp_path, delay=0.5, chunk_tokens=128) as client,
          _adbc(client) as connection):
        with connection.cursor() as cursor:
            cursor.execute(QUERY)
        began = time.monotonic()
        with connection.cursor() as cursor:
            counted = cursor.execute("SELECT count(*) AS n FROM reviews")
            assert counted.fetch_arrow_table().to_pydict() == {"n": [6]}
            # the whole AI query takes 3 seconds of oracle answers
            assert time.monotonic() - began < 1.5
            kept = cursor.execute(QUERY).fetch_arrow_table()
            assert kept.to_pydict() == {"r.id": ["r0", "r2", "r4"]}


def test_a_submission_keeps_its_status_and_rows_when_the_server_restarts(tmp_path):
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        run = session.sql(QUERY).submit()
        assert run.collect().to_pydict() == {"r.id": ["r0", "r2", "r4"]}
        failed = session.sql("SELECT CAST(r.body AS INT) FROM reviews r").submit()
        with pytest.raises(quail.QueryFailedError, match="(?i)cast"):
            failed.collect()
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        assert [(one["id"], one["state"]) for one in _act(client, "list", "")] == [
            (run.id, "succeeded"), (failed.id, "failed")]
        restored = session.get_run(run.id)
        assert restored.collect().to_pydict() == {"r.id": ["r0", "r2", "r4"]}
        last = restored.status()
        assert last.state == "succeeded" and last.ready and last.num_rows == 3
        (plan,) = last.plans
        assert "AiFilter" in plan["text"] and plan["estimated_seconds"] > 0
        # the oracle answers its six documents as one chunk: one event
        events = restored.answers()
        assert last.num_answers == events["next"] == 1
        (event,) = events["answers"]
        assert event["kind"] == "filter" and [
            passed for _row, _stage, passed in event["documents"]
        ] == [True, False, True, False, True, False]
        assert restored.answers(after=1) == {"answers": [], "next": 1}
        (report,) = restored.report()
        assert report["fresh_tokens"] > 0 and report["wall_s"] > 0
        assert "cast" in session.get_run(failed.id).status().error.lower()
        with pytest.raises(pa.ArrowException, match="no submission q0"):
            session.get_run("q0").status()


def test_a_timeout_or_a_cancel_stops_a_query_and_the_next_one_runs(tmp_path):
    # six answers of 0.5 s each: the query takes about 3 s
    with serving(tmp_path, delay=0.5) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        query = session.sql(QUERY)
        slow = query.submit(timeout_s=0.5)
        waiting, running = query.submit(), query.submit()
        assert waiting.status().state == running.status().state == "queued"
        # a waiting submission that is cancelled never runs
        assert waiting.cancel().state == "cancelled"
        with pytest.raises(quail.QueryFailedError, match="timed out"):
            slow.collect()
        assert slow.status().state == "failed"
        # the next query runs on workers Quail started again
        _running(running)
        running.cancel()
        with pytest.raises(quail.QueryFailedError, match="cancelled while it ran"):
            running.collect()
        assert running.cancel().state == "cancelled"
        last = session.sql("SELECT count(*) AS n FROM reviews").submit()
        assert last.collect().to_pydict() == {"n": [6]}
        with pytest.raises(RuntimeError, match="no number of seconds"):
            query.submit(timeout_s=-1)


def test_an_adbc_client_leaves_a_running_query_and_another_reads_its_rows(tmp_path):
    incremental = {StatementOptions.INCREMENTAL.value: "true"}
    # six answers of 0.3 s each: the query takes about 2 s
    with serving(tmp_path, delay=0.3) as client, _server(client) as server:
        with _adbc(client) as connection, connection.cursor() as cursor:
            cursor.adbc_statement.set_options(**incremental)
            (saved,), _ = cursor.adbc_execute_partitions(QUERY)
        (status,) = server.submissions()
        assert not status.done
        with _adbc(client) as connection, connection.cursor() as cursor:
            cursor.adbc_read_partition(saved)
            assert cursor.fetchall() == [("r0",), ("r2",), ("r4",)]
            assert server.status(status.id).state == "succeeded"


def test_a_remote_stream_hands_out_kept_rows_while_the_query_runs(tmp_path):
    log = tmp_path / "worker.log"
    with (serving(tmp_path, delay=0.5, chunk_tokens=128, oracle_log=log) as client,
          quail.Session(CONFIG, endpoint=client.endpoint) as session):
        session.register("notes", REVIEWS)
        query = session.sql("SELECT r.id FROM notes r "
                            "WHERE AI_FILTER(PROMPT('q1: {0}', r.body))")
        with closing(query.execute_stream()) as reader:
            first = reader.read_next_batch()
            assert first.to_pydict() == {"r.id": ["r0"]}
            assert 0 < log.read_text().count("answered ") < REVIEWS.num_rows
            rest = reader.read_all().to_pydict()["r.id"]
        assert log.read_text().count("answered ") == REVIEWS.num_rows
        assert ["r0", *rest] == ["r0", "r2", "r4"]
        # a stream of a query that fails raises its error
        failing = session.sql("SELECT CAST(r.body AS INT) FROM notes r")
        with pytest.raises(pa.ArrowException, match="(?i)cast"):
            with closing(failing.execute_stream()) as stream:
                stream.read_all()


def test_a_submission_and_direct_queries_keep_out_of_each_others_runs(tmp_path):
    expected = {"r.id": ["r0", "r2", "r4"]}
    with serving(tmp_path, delay=0.2) as client, _server(client) as server, \
            concurrent.futures.ThreadPoolExecutor() as pool:
        direct = pool.submit(_rows, client, QUERY)
        time.sleep(0.3)
        stopped = server.submit(QUERY, "snowflake")
        server.cancel(stopped)
        assert server.status(stopped).state == "cancelled"
        assert direct.result() == expected
        kept = server.submit(QUERY, "snowflake")
        others = [pool.submit(_rows, client, QUERY) for _ in range(3)]
        status = _finished(server, kept)
        assert [other.result() for other in others] == [expected] * 3
        assert status.state == "succeeded" and len(status.plans) == 1
        assert status.num_answers == 1 and status.tables
        assert len(server.report(kept)) == 1


def test_a_stopped_submission_keeps_its_answers_after_a_restart(tmp_path):
    with (serving(tmp_path, delay=0.5, chunk_tokens=128) as client,
          _server(client) as server):
        status = _finished(server, server.submit(QUERY, "snowflake", timeout_s=1.8))
        assert status.state == "failed" and status.num_answers > 0
    with serving(tmp_path) as client, _server(client) as server:
        assert server.answers(status.id)["next"] == status.num_answers


def test_a_refused_ingest_keeps_the_shared_table(tmp_path):
    mine = pa.table({"id": ["mine"], "body": ["scratch"]})
    with (serving(tmp_path) as client, _adbc(client, **ID_COLUMN) as connection,
          connection.cursor() as cursor):
        with pytest.raises(dbapi.ProgrammingError, match="no temporary table"):
            cursor.adbc_ingest("reviews", mine, mode="replace", temporary=True)
        asked = _command(
            "CommandStatementIngest", _field(2, b"reviews") + _field(6, b"t1"))
        with pytest.raises(pa.ArrowInvalid, match="no transactions"):
            writer, _ = client.do_put(asked, mine.schema)
            writer.write_table(mine)
            writer.close()
        with pytest.raises(dbapi.ProgrammingError, match="takes no appended rows"):
            cursor.adbc_ingest("reviews", REVIEWS, mode="append")
        with pytest.raises(dbapi.ProgrammingError, match="no id column id"):
            cursor.adbc_ingest("other", REVIEWS.select(["body"]), mode="create")
        assert cursor.execute("SELECT count(*) FROM reviews").fetchall() == [(6,)]


def test_an_append_matches_columns_by_name_and_casts_what_keeps_every_value(tmp_path):
    rows = pa.table({"x": [1, 2], "y": ["a", "b"]})
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.adbc_ingest("notes", rows, mode="create")
        turned = pa.table({"y": pa.array(["c"], pa.large_string()),
                           "x": pa.array([3], pa.int32())})
        assert cursor.adbc_ingest("notes", turned, mode="append") == 1
        for sent, refused in [
                (pa.table({"x": [1.5], "y": ["d"]}), "x loses values"),
                (pa.table({"x": [4]}), "lack the column y"),
                (rows.append_column("z", pa.array([0, 0])), "has no column z"),
                (rows.append_column("x", pa.array([0, 0])), "two columns x")]:
            with pytest.raises(dbapi.ProgrammingError, match=refused):
                cursor.adbc_ingest("notes", sent, mode="append")
        read = cursor.execute("SELECT x, y FROM notes ORDER BY x").fetchall()
        assert read == [(1, "a"), (2, "b"), (3, "c")]


def test_a_refused_replacement_preserves_the_original_tables(tmp_path):
    doubled = pa.table([["r9"], ["r9"]], names=["id", "id"])
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.execute('CREATE TABLE "kept@rows" AS SELECT * FROM reviews')
        for table, sent, mode, refused in [
                ("reviews", doubled, "replace", "two columns id"),
                ("kept@rows", REVIEWS, "replace", "keeps for the inputs")]:
            with pytest.raises(dbapi.ProgrammingError, match=refused):
                cursor.adbc_ingest(table, sent, mode=mode)
        assert cursor.execute("SELECT count(*) FROM reviews").fetchall() == [(6,)]
        assert cursor.execute('SELECT count(*) FROM "kept@rows"').fetchall() == [(6,)]


def test_an_ingest_append_reaches_a_view_an_insert_and_the_next_ai_query(tmp_path):
    notes = QUERY.replace("reviews", "notes")
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.adbc_ingest("notes", REVIEWS.slice(0, 2), mode="create")
        cursor.execute("CREATE VIEW seen AS SELECT * FROM notes")
        assert cursor.execute(notes).fetchall() == [("r0",)]
        assert cursor.adbc_ingest("notes", REVIEWS.slice(2, 2), mode="append") == 2
        cursor.execute("INSERT INTO notes VALUES ('r4', 'review 4'), ('r5', 'r5')")
        assert cursor.execute("SELECT count(*) FROM seen").fetchall() == [(6,)]
        assert cursor.execute(notes).fetchall() == [("r0",), ("r2",), ("r4",)]
        assert cursor.execute(notes.replace("notes", "seen")).fetchall() == [
            ("r0",), ("r2",), ("r4",)]


def test_a_client_error_arrives_with_the_status_of_its_cause(tmp_path):
    with serving(tmp_path) as client:
        with pytest.raises(pa.ArrowInvalid, match="(?i)cast"):
            _rows(client, "SELECT CAST('x' AS INT)")
        with pytest.raises(pa.ArrowInvalid, match="missing"):
            _rows(client, "SELECT * FROM missing")
        # pyarrow names no class for ALREADY_EXISTS
        with pytest.raises(pa.ArrowException, match="already exists error"):
            _rows(client, "CREATE VIEW reviews AS SELECT 1")
        with pytest.raises(pa.ArrowKeyError, match="doesn't exist"):
            _rows(client, "DROP TABLE missing")
        unbound = _command(
            "CommandStatementQuery", _field(1, b"DELETE FROM reviews WHERE id = ?"))
        with pytest.raises(pa.ArrowInvalid, match="none is bound"):
            client.get_flight_info(unbound)


@contextlib.contextmanager
def _counting_proxy(endpoint: str):
    host, port = endpoint.removeprefix("grpc://").rsplit(":", 1)
    target = (host, int(port))
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    listener.settimeout(0.1)
    proxy_port = listener.getsockname()[1]
    stop = threading.Event()
    lock = threading.Lock()
    seen: set[tuple[int, int]] = set()
    preface = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"

    def parse_client(source: socket.socket, destination: socket.socket,
                     connection_id: int) -> None:
        buffer = bytearray()
        started = False
        try:
            while not stop.is_set():
                chunk = source.recv(65_536)
                if not chunk:
                    break
                buffer.extend(chunk)
                if not started:
                    if len(buffer) >= len(preface):
                        if buffer[:len(preface)] == preface:
                            del buffer[:len(preface)]
                        started = True
                if started:
                    while len(buffer) >= 9:
                        length = int.from_bytes(buffer[0:3], "big")
                        if len(buffer) < 9 + length:
                            break
                        frame_type = buffer[3]
                        stream_id = int.from_bytes(buffer[5:9], "big") & 0x7FFFFFFF
                        del buffer[:9 + length]
                        if frame_type == 1 and stream_id > 0:
                            with lock:
                                seen.add((connection_id, stream_id))
                destination.sendall(chunk)
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                destination.shutdown(socket.SHUT_WR)

    def forward(source: socket.socket, destination: socket.socket) -> None:
        try:
            while not stop.is_set():
                chunk = source.recv(65_536)
                if not chunk:
                    break
                destination.sendall(chunk)
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                destination.shutdown(socket.SHUT_WR)

    def accept() -> None:
        connection_id = 0
        while not stop.is_set():
            try:
                client_socket, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            connection_id += 1
            upstream = socket.create_connection(target)
            threading.Thread(
                target=parse_client,
                args=(client_socket, upstream, connection_id),
                daemon=True,
            ).start()
            threading.Thread(
                target=forward, args=(upstream, client_socket), daemon=True,
            ).start()

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()

    def count() -> int:
        with lock:
            return len(seen)

    try:
        yield f"grpc://127.0.0.1:{proxy_port}", count
    finally:
        stop.set()
        listener.close()
        thread.join(timeout=2)


def test_a_remote_query_runs_in_one_flight_round_trip(tmp_path):
    with (serving(tmp_path) as client,
          _counting_proxy(client.endpoint) as (endpoint, rpc_count),
          quail.Session(CONFIG, endpoint=endpoint) as session):
        before = rpc_count()
        query = session.sql("SELECT 1 AS a")
        assert rpc_count() - before == 0
        assert query.collect().to_pydict() == {"a": [1]}
        assert rpc_count() - before == 1
        assert query.schema.names == ["a"]
        assert rpc_count() - before == 1

        before = rpc_count()
        assert session.sql("SELECT 2 AS b").schema.names == ["b"]
        assert rpc_count() - before == 1

        before = rpc_count()
        assert session.sql("SELECT 3 AS c").explain().startswith("logical_plan:")
        assert rpc_count() - before == 1

        before = rpc_count()
        with closing(session.sql("SELECT 4 AS d").execute_stream()) as reader:
            assert reader.read_all().to_pydict() == {"d": [4]}
        assert rpc_count() - before == 1

        before = rpc_count()
        run = session.sql("SELECT 5 AS e").submit()
        assert rpc_count() - before == 1
        assert run.collect().to_pydict() == {"e": [5]}

        before = rpc_count()
        with pytest.raises(CompileError, match="missing"):
            session.sql("SELECT * FROM missing").collect()
        assert rpc_count() - before == 1

