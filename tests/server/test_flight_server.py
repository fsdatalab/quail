"""Quail Server in Rust: a client uploads tables and runs SQL over Arrow Flight."""

import concurrent.futures
import contextlib
import json
import os
import signal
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
from helpers.databases import (
    POSTGRESQL_ADBC,
    POSTGRESQL_URI,
    SQLITE_ADBC,
    sqlite_adbc,
    sqlite_odbc,
)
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
QUERY = ("SELECT r.id FROM reviews r "
         "WHERE AI_FILTER(PROMPT('q1: {0}', r.body)) ORDER BY r.id")

pytestmark = pytest.mark.skipif(
    not SERVER.exists(),
    reason="quail-server is not installed; run tools/build.sh")


class _Client(flight.FlightClient):
    """A Flight client that remembers the address it called and the server's process."""

    def __init__(self, endpoint, **options):
        super().__init__(endpoint, **options)
        self.endpoint = endpoint
        self.server = None


@contextlib.contextmanager
def serving(data, delay=0.0, token="", chunk_tokens=0, certificate=None, idle=None,
            options=(), before=""):
    """A Flight client of a server on `data` whose workers answer from an oracle.

    Args:
        data: The server's data directory.
        delay: Seconds each filter answer takes.
        token: The server's token; without one it takes every call.
        chunk_tokens: The workers' forward pass size; the plan's when 0.
        certificate: A folder to write a certificate in; the server then
            serves over TLS, and the client trusts ``cert.pem`` there.
        idle: Seconds the server waits for a client to read a batch.
        options: More options of the server's command line.
        before: A shell command to run first, in the process the server then
            replaces, so ``$$`` is the server's process id.
    """
    patience = [*options] if idle is None else ["--idle-timeout", str(idle), *options]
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
    started = ["bash", "-c", f'{before} exec "$@"', "bash"] if before else []
    server = subprocess.Popen(
        [*started, str(SERVER), "--model", "qwen3-4b-fp8", "--device", "h100-sxm",
         "--listen", f"127.0.0.1:{port}", "--data", str(data), *encrypted,
         *patience],
        env={**os.environ, "QUAIL_WORKER": f"{sys.executable} {WORKER}",
             "QUAIL_ORACLE_DELAY": str(delay),
             "QUAIL_ORACLE_CHUNK_TOKENS": str(chunk_tokens),
             "QUAIL_SERVER_TOKEN": token})
    try:
        client = _Client(f"grpc://127.0.0.1:{port}") if not encrypted else _Client(
            f"grpc+tls://127.0.0.1:{port}",
            tls_root_certs=(Path(certificate) / "cert.pem").read_bytes())
        client.server = server
        deadline = time.monotonic() + 60
        while True:
            try:
                list(client.list_actions(options))
                break
            except flight.FlightUnavailableError:
                assert server.poll() is None, "quail-server exited"
                assert time.monotonic() < deadline, "quail-server did not start"
                time.sleep(0.1)
        descriptor = flight.FlightDescriptor.for_path("reviews", "id")
        writer, _ = client.do_put(descriptor, REVIEWS.schema, options)
        writer.write_table(REVIEWS)
        writer.close()
        yield client
    finally:
        server.terminate()
        server.wait(timeout=10)


def _act(client, name, body) -> dict | list:
    text = body if isinstance(body, str) else json.dumps(body)
    answer, = client.do_action(flight.Action(name, text.encode()))
    return json.loads(answer.body.to_pybytes())


def _finished(client, submitted, seconds=30) -> dict:
    """Wait for a submission to finish; return its status."""
    deadline = time.monotonic() + seconds
    while True:
        status = _act(client, "status", submitted)
        if status["state"] not in ("queued", "running"):
            return status
        assert time.monotonic() < deadline, status
        time.sleep(0.05)


def _rows(client, ticket) -> dict:
    return client.do_get(flight.Ticket(ticket.encode())).read_all().to_pydict()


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


def _adbc(client, **options):
    """An ADBC connection to the server, through the stock Flight SQL driver."""
    return dbapi.connect(client.endpoint, db_kwargs=options, autocommit=True)


def test_a_client_uploads_a_table_and_reads_the_rows_of_an_ai_query(tmp_path):
    with serving(tmp_path) as client:
        # the oracle keeps the documents at even positions
        assert _rows(client, QUERY) == {"r.id": ["r0", "r2", "r4"]}
        plan, = client.do_action(
            flight.Action("explain", json.dumps({"sql": QUERY}).encode()))
        assert "ModelRegionExec" in plan.body.to_pybytes().decode()
        # EXPLAIN ANALYZE runs the query and adds the measured model region
        analyzed = _rows(client, f"EXPLAIN ANALYZE {QUERY}")
        assert analyzed["plan_type"] == ["Plan with Metrics", "model_region_1"]
        predicate = next(line for line in analyzed["plan"][1].splitlines()
                         if "predicate 1" in line)
        assert predicate.split()[-4:] == ["6", "6", "20%*", "50%"]
        # a query that does not plan is the client's error, and the next runs
        with pytest.raises(pa.ArrowInvalid, match="missing"):
            _rows(client, "SELECT * FROM missing")
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}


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
        run = query.submit(query_id="named")
        assert run.wait(wait_s=0.05).num_rows == 3
        assert session.get_run("named").result().count() == 3
        assert query.schema.names == ["r.id"]
        with pytest.raises(CompileError, match="missing"):
            session.sql("SELECT * FROM missing")
        nulls = "SELECT x FROM (VALUES (1), (NULL)) AS t(x) ORDER BY x"
        assert session.sql(nulls).collect().to_pydict() == {"t.x": [1, None]}
        ordered = session.sql(nulls, dialect="bq").collect()
        assert ordered.to_pydict() == {"t.x": [None, 1]}
        failed = session.sql("SELECT CAST(r.body AS INT) FROM notes r").submit()
        with pytest.raises(quail.QueryFailedError, match="(?i)cast"):
            failed.result(wait_s=0.05)


@pytest.mark.parametrize("source", [sqlite_adbc, sqlite_odbc], ids=["adbc", "odbc"])
def test_a_session_with_an_endpoint_attaches_a_database_the_server_reads(
        tmp_path, source):
    path = tmp_path / "shop.db"
    shop = source(path)
    rows = REVIEWS.to_pylist()
    with (closing(sqlite3.connect(path, autocommit=True)) as database,
          serving(tmp_path) as client,
          quail.Session(CONFIG, endpoint=client.endpoint) as session):
        database.execute("CREATE TABLE feedback (id TEXT, body TEXT)")
        database.executemany("INSERT INTO feedback VALUES (:id, :body)", rows[:4])
        session.attach("shop", shop)
        query = session.sql(QUERY.replace("reviews", "shop.feedback"))
        assert query.collect().to_pydict() == {"r.id": ["r0", "r2"]}
        database.executemany("INSERT INTO feedback VALUES (:id, :body)", rows[4:])
        assert query.collect().to_pydict() == {"r.id": ["r0", "r2", "r4"]}
        with pytest.raises(pa.ArrowInvalid, match="already attached"):
            session.attach("shop", shop)
        with _adbc(client) as connection:
            listed = connection.adbc_get_table_schema(
                "feedback", db_schema_filter="shop")
            assert listed.names == ["id", "body"]


def test_a_server_fails_a_query_on_text_outside_utf8_in_an_attached_database(tmp_path):
    path = tmp_path / "shop.db"
    with (closing(sqlite3.connect(path, autocommit=True)) as database,
          serving(tmp_path) as client,
          quail.Session(CONFIG, endpoint=client.endpoint) as session):
        database.execute("CREATE TABLE feedback (id INTEGER, body TEXT)")
        database.execute("INSERT INTO feedback VALUES (1, CAST(x'4a6f73e9' AS TEXT))")
        session.attach("shop", sqlite_adbc(path))
        with pytest.raises(quail.QueryFailedError, match="Column body"):
            session.sql("SELECT upper(body) FROM shop.feedback").collect()
        ids = session.sql("SELECT id FROM shop.feedback").collect()
        assert ids.column(0).to_pylist() == [1]


def test_a_server_that_cannot_open_a_database_hides_its_password(tmp_path):
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        with pytest.raises(pa.ArrowException, match="Cannot open") as error:
            session.attach("shop", quail.ADBC(
                driver=SQLITE_ADBC,
                uri=f"file:{tmp_path}/x?mode=bad&password=secret"))
        assert "secret" not in str(error.value)


@pytest.mark.skipif(not POSTGRESQL_URI, reason="set QUAIL_TEST_POSTGRESQL")
def test_an_adbc_client_lists_the_default_schema_of_an_attached_database(tmp_path):
    from adbc_driver_postgresql import dbapi as postgresql

    shop = quail.ADBC(driver=POSTGRESQL_ADBC, uri=POSTGRESQL_URI)
    with (postgresql.connect(POSTGRESQL_URI, autocommit=True) as database,
          database.cursor() as cursor, serving(tmp_path) as client,
          quail.Session(CONFIG, endpoint=client.endpoint) as session,
          _adbc(client) as connection):
        cursor.execute("DROP TABLE IF EXISTS listed")
        cursor.execute("CREATE TABLE listed (id TEXT, rating INTEGER)")
        session.attach("shop", shop)
        catalogs = connection.adbc_get_objects(depth="tables").read_all().to_pylist()
        assert ("datafusion", "shop", "listed") in [
            (catalog["catalog_name"], schema["db_schema_name"], table["table_name"])
            for catalog in catalogs for schema in catalog["catalog_db_schemas"]
            for table in schema["db_schema_tables"]]
        listed = connection.adbc_get_table_schema("listed", db_schema_filter="shop")
        assert listed.names == ["id", "rating"]
        cursor.execute("DROP TABLE listed")


def test_a_server_refuses_an_attach_that_names_no_database(tmp_path):
    unreachable = {"uri": "postgresql://quail:hunter2secret@127.0.0.1:1/shop"}
    with serving(tmp_path) as client:
        with pytest.raises(pa.ArrowException, match="this one has neither"):
            _act(client, "attach", {"name": "shop", "database": {}})
        # the server checks the name before it opens the database
        with pytest.raises(pa.ArrowInvalid, match="name has 1 to 255 bytes"):
            _act(client, "attach", {"name": "", "database": unreachable})
        number = {"driver": SQLITE_ADBC, "db_kwargs": {"password": 12345678}}
        with pytest.raises(pa.ArrowInvalid, match="takes text") as error:
            _act(client, "attach", {"name": "shop", "database": number})
        assert "12345678" not in str(error.value)


def test_a_server_attaches_a_name_once_when_two_clients_ask_at_once(tmp_path):
    with serving(tmp_path) as client:
        both, outcomes = threading.Barrier(2), []

        def attach(path):
            shop = {"driver": SQLITE_ADBC, "uri": str(path)}
            with closing(flight.FlightClient(client.endpoint)) as other:
                both.wait()
                try:
                    _act(other, "attach", {"name": "shop", "database": shop})
                    outcomes.append("attached")
                except pa.ArrowInvalid:
                    outcomes.append("already attached")

        threads = [threading.Thread(target=attach, args=(tmp_path / f"{side}.db",))
                   for side in ("left", "right")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert sorted(outcomes) == ["already attached", "attached"]


def test_a_session_with_an_endpoint_uploads_a_table_without_an_id_column(tmp_path):
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        session.register("notes", REVIEWS)
        query = session.sql(QUERY.replace("reviews", "notes"))
        assert query.collect().to_pydict() == {"r.id": ["r0", "r2", "r4"]}


def test_a_session_uploads_a_batch_larger_than_grpcs_default_message_limit(
        tmp_path):
    long = pa.table({"id": ["n0", "n1"], "body": ["long " * 1_200_000, "short"]})
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        session.register("notes", quail.DocumentProvider.from_table(long, id_col="id"))
        counted = session.sql("SELECT COUNT(*) AS num_notes FROM notes n")
        assert counted.collect().to_pydict() == {"num_notes": [2]}


def test_a_run_shows_its_plan_its_answers_its_report_and_its_port_tables(
        tmp_path):
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        run = session.sql(QUERY).submit(query_id="shown")
        seen = list(run.watch(wait_s=5))
        last = seen[-1]
        assert last.state == "succeeded" and last.ready
        # the status changed at least when planned, ready, and finished
        assert len({status.revision for status in seen}) >= 3
        (plan,) = last.plans
        assert "AiFilter" in plan["text"] and plan["estimated_seconds"] > 0
        # the oracle answers its six documents as one chunk: one event
        events = run.answers()
        assert last.num_answers == events["next"] == 1
        (event,) = events["answers"]
        assert event["kind"] == "filter" and [
            passed for _row, _stage, passed in event["documents"]
        ] == [True, False, True, False, True, False]
        assert run.answers(after=1) == {"answers": [], "next": 1}
        (report,) = run.report()
        assert report["fresh_tokens"] > 0 and report["wall_s"] > 0
        assert last.tables and all(
            session._remote.client.table("shown", index).num_rows
            == saved["num_rows"] for index, saved in enumerate(last.tables))
    # a server started again still has the answers and the report
    with serving(tmp_path) as client:
        assert _act(client, "answers", {"id": "shown"})["next"] == 1
        assert _act(client, "report", "shown")["regions"][0]["fresh_tokens"] > 0


def test_an_adbc_client_runs_an_ai_query_and_reads_its_rows(tmp_path):
    token = {DatabaseOptions.AUTHORIZATION_HEADER.value: "Bearer secret"}
    with (serving(tmp_path, token="secret") as client,
          dbapi.connect(client.endpoint, db_kwargs=token,
                        autocommit=True) as connection,
          connection.cursor() as cursor):
        assert cursor.adbc_execute_schema(QUERY).names == ["r.id"]
        kept = cursor.execute(QUERY)
        assert [column[0] for column in kept.description] == ["r.id"]
        assert kept.fetch_arrow_table().to_pydict() == {"r.id": ["r0", "r2", "r4"]}
        with pytest.raises(dbapi.ProgrammingError, match="missing"):
            cursor.execute("SELECT * FROM missing")
        saved = quail.remote.client.ServerClient(client.endpoint, token="secret")
        with closing(saved):
            assert saved.submissions() == []


def test_an_adbc_client_lists_the_tables_and_their_columns(tmp_path):
    with serving(tmp_path) as client, _adbc(client) as connection:
        assert connection.adbc_get_info()["vendor_name"] == "Quail Server"
        assert connection.adbc_get_table_types() == ["TABLE", "VIEW"]
        assert connection.adbc_get_table_schema("reviews").names == ["id", "body"]
        with connection.cursor() as cursor:
            cursor.execute("CREATE VIEW long AS SELECT * FROM reviews WHERE id > 'r3'")
        catalogs = connection.adbc_get_objects(depth="tables").read_all().to_pylist()
        assert [(table["table_name"], table["table_type"]) for catalog in catalogs
                for schema in catalog["catalog_db_schemas"]
                for table in schema["db_schema_tables"]] == [
                    ("long", "VIEW"), ("reviews", "TABLE")]
        # the id column of an uploaded table is its primary key
        asked = _command("CommandGetPrimaryKeys", _field(3, b"reviews"))
        keys = client.do_get(client.get_flight_info(asked).endpoints[0].ticket)
        assert keys.read_all().select(["table_name", "column_name"]).to_pylist() == [
            {"table_name": "reviews", "column_name": "id"}]
        for name in ("CommandGetImportedKeys", "CommandGetXdbcTypeInfo"):
            assert client.get_flight_info(_command(name)).schema.names


def test_an_adbc_client_ingests_a_table_and_queries_it(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        assert cursor.adbc_ingest("notes", REVIEWS.slice(0, 4), mode="create") == 4
        assert cursor.adbc_ingest("notes", REVIEWS.slice(4), mode="append") == 2
        kept = cursor.execute(QUERY.replace("reviews", "notes"))
        assert kept.fetch_arrow_table().to_pydict() == {"r.id": ["r0", "r2", "r4"]}
        with pytest.raises(dbapi.ProgrammingError, match="already exists"):
            cursor.adbc_ingest("notes", REVIEWS, mode="create")
        assert cursor.adbc_ingest("notes", REVIEWS.slice(0, 2), mode="replace") == 2
        counted = cursor.execute("SELECT count(*) AS n FROM notes")
        assert counted.fetch_arrow_table().to_pydict() == {"n": [2]}


def test_an_adbc_client_binds_parameters_and_runs_statements_without_rows(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        chosen = QUERY.replace("ORDER BY", "AND r.id <> ? ORDER BY")
        assert cursor.execute(chosen, ("r0",)).fetchall() == [("r2",), ("r4",)]
        longer = "SELECT r.id FROM reviews r WHERE length(r.body) > $1 AND r.id <> $2"
        assert cursor.execute(longer, (21, "it's")).fetchall() == [("r4",), ("r5",)]
        assert cursor.execute("SELECT ? AS a, ? AS b", (None, 1.5)).fetchall() == [
            (None, 1.5)]
        # a statement fails at execute when it has no value for a parameter
        with pytest.raises(dbapi.ProgrammingError, match="takes 1 parameters, and 0"):
            cursor.execute("SELECT r.id FROM reviews r WHERE r.id = ?")
        # a statement that returns no rows runs at execute, with no fetch
        cursor.execute("CREATE VIEW ends AS SELECT * FROM reviews WHERE id > 'r3'")
        cursor.executemany("CREATE VIEW starts AS SELECT * FROM reviews WHERE id < ?",
                           [("r2",)])
        counted = cursor.execute("SELECT (SELECT count(*) FROM ends) AS e, "
                                 "(SELECT count(*) FROM starts) AS s")
        assert counted.fetchall() == [(2, 2)]


def test_an_adbc_client_logs_in_with_a_password_and_chooses_a_dialect(tmp_path):
    nulls = "SELECT x FROM (VALUES (1), (NULL)) AS t(x) ORDER BY x"
    header = "adbc.flight.sql.rpc.call_header.x-quail-dialect"
    with serving(tmp_path, token="secret") as client:
        login = {"username": "quail", "password": "secret"}
        with _adbc(client, **login) as connection, connection.cursor() as cursor:
            assert cursor.execute(nulls).fetchall() == [(1,), (None,)]
        with (_adbc(client, **login, **{header: "bq"}) as connection,
              connection.cursor() as cursor):
            assert cursor.execute(nulls).fetchall() == [(None,), (1,)]
        with (_adbc(client, **login, **{header: "klingon"}) as connection,
              connection.cursor() as cursor):
            with pytest.raises(dbapi.Error, match="(?i)dialect"):
                cursor.execute(nulls)
        with pytest.raises(dbapi.Error, match="(?i)unauthenticated"):
            _adbc(client, username="quail", password="wrong")


def test_a_server_with_a_certificate_serves_its_clients_over_tls(tmp_path, monkeypatch):
    with serving(tmp_path, certificate=tmp_path) as client:
        trusted = tmp_path / "cert.pem"
        monkeypatch.setenv("QUAIL_SERVER_CA", str(trusted))
        with quail.Session(CONFIG, endpoint=client.endpoint) as session:
            assert session.sql(QUERY).collect().to_pydict() == {
                "r.id": ["r0", "r2", "r4"]}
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
            # do_get returns with the schema, which the statement sends once it
            # runs; pyarrow's read_all turns a cancelled call into a KeyboardInterrupt
            reader = client.do_get(info.endpoints[0].ticket).to_reader()
            return pool.submit(reader.read_all)

        first = read(running)
        # a CancelFlightInfoResult: CANCELLED for the statement no client reads
        # yet, CANCELLING for the one that runs
        assert _cancel(client, waiting) == b"\x08\x01"
        with pytest.raises(pa.ArrowCancelled, match="stopped"):
            client.do_get(waiting.endpoints[0].ticket).to_reader().read_all()
        assert _cancel(client, running) == b"\x08\x02"
        with pytest.raises(pa.ArrowCancelled, match="stopped"):
            first.result()
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}
        # a ticket reads once, and the server forgets a read that ended
        for info in (waiting, running):
            with pytest.raises(pa.ArrowKeyError, match="reads once"):
                client.do_get(info.endpoints[0].ticket).to_reader().read_all()
            with pytest.raises(pa.ArrowKeyError, match="names no statement"):
                _cancel(client, info)
        # the statement runs when a client asks again
        again = client.get_flight_info(asked).endpoints[0].ticket
        kept = client.do_get(again).read_all()
        assert kept.to_pydict() == {"r.id": ["r0", "r2", "r4"]}


def test_a_ticket_or_a_handle_the_server_did_not_make_names_no_statement(tmp_path):
    with serving(tmp_path) as client:
        forged = _message("TicketStatementQuery", _field(1, b'{"sql": "SELECT 1"}'))
        with pytest.raises(pa.ArrowKeyError, match="names no statement"):
            client.do_get(flight.Ticket(forged)).read_all()
        asked = _command("CommandPreparedStatementQuery", _field(1, b"\x00" * 16))
        with pytest.raises(pa.ArrowKeyError, match="names no prepared statement"):
            client.get_flight_info(asked)
        # Flight answers NOT_FOUND to a cancel of a query the server does not know
        unknown = _message("TicketStatementQuery", _field(1, b"\x00" * 16))
        for ticket in (forged, unknown):
            info = flight.FlightInfo(
                pa.schema([]), asked, [flight.FlightEndpoint(ticket, [])])
            with pytest.raises(pa.ArrowKeyError, match="names no statement"):
                list(client.do_action(
                    flight.Action("CancelFlightInfo", _field(1, info.serialize()))))
        # a ticket of the metadata is a query no client cancels: NOT_CANCELLABLE
        tables = client.get_flight_info(_command("CommandGetTableTypes"))
        answer, = client.do_action(
            flight.Action("CancelFlightInfo", _field(1, tables.serialize())))
        assert answer.body.to_pybytes() == b"\x08\x03"
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}


def test_a_statement_that_changes_rows_runs_once_and_counts_them(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.execute("CREATE TABLE made (a BIGINT, b TEXT)")
        cursor.execute("INSERT INTO made VALUES (1, 'x'), (2, 'y')")
        assert cursor.execute("SELECT count(*) FROM made").fetchall() == [(2,)]
        # a JDBC driver reads no string view, so the server sends a plain string
        named = cursor.execute("SELECT b, [b] AS l FROM made").fetch_arrow_table()
        assert named.schema.types == [pa.string(), pa.list_(pa.string())]
        cursor.executemany(
            "INSERT INTO made VALUES (?, ?)", [(3, "z"), (4, "w"), (5, "v")])
        assert cursor.rowcount == 3
        # a statement bound to no rows runs no times
        cursor.executemany("INSERT INTO made VALUES (?, ?)", pa.table({
            "a": pa.array([], pa.int64()), "b": pa.array([], pa.string())}))
        assert cursor.execute("SELECT count(*) FROM made").fetchall() == [(5,)]
        copied = tmp_path / "made.csv"
        cursor.execute(f"COPY made TO '{copied}'")
        assert len(copied.read_text().splitlines()) == 6
        cursor.execute("PREPARE later AS SELECT a FROM made WHERE a > $1 ORDER BY a")
        assert cursor.execute("EXECUTE later(3)").fetchall() == [(4,), (5,)]
        # a query bound to many rows returns the rows of each, a NULL too
        chosen = cursor.execute(
            "SELECT b FROM made WHERE a = ?", pa.table({"a": [5, 1]}))
        assert chosen.fetchall() == [("v",), ("x",)]
        echoed = cursor.execute("SELECT ? AS a", pa.table({"a": [1, None, 3]}))
        assert echoed.fetchall() == [(1,), (None,), (3,)]


def test_a_bound_value_keeps_its_type_and_fills_each_parameter(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        assert cursor.execute("SELECT ? = 1 AS same", (1.5,)).fetchall() == [(False,)]
        long = "SELECT count(*) FROM reviews r WHERE length(r.body) > ?"
        assert cursor.execute(long, (21.5,)).fetchall() == [(2,)]
        with pytest.raises(dbapi.ProgrammingError, match="takes 1 parameters, and 2"):
            cursor.execute("SELECT ? AS a", (1, 2))
        with pytest.raises(dbapi.ProgrammingError, match=r"both \? and \$n"):
            cursor.execute("SELECT ? AS a, $1 AS b", (1,))
        parameters = cursor.adbc_prepare(
            "SELECT $2 AS b, r.id FROM reviews r WHERE r.id = $1")
        assert parameters.names == ["$1", "$2"]
        plan = cursor.execute(
            "EXPLAIN SELECT r.id FROM reviews r WHERE r.id = ?", ("r3",))
        assert any("r3" in text for _, text in plan.fetchall())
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

        ingest("create", 1)
        for appended in [pool.submit(ingest, "append", 10) for _ in range(6)]:
            appended.result()
        assert count(1) == {610}
        replacing = [pool.submit(ingest, "replace", 40) for _ in range(2)]
        assert pool.submit(count, 200).result() <= {10, 610}
        for replaced in replacing:
            replaced.result()
        assert count(1) == {10}


def test_a_stop_with_no_ai_call_keeps_the_workers_for_the_next_ai_query(tmp_path):
    slow = _command("CommandStatementQuery", _field(
        1, b"CREATE TABLE big AS SELECT count(*) "
           b"FROM generate_series(1, 100000000000)"))
    with serving(tmp_path) as client:
        assert _rows(client, QUERY) == {"r.id": ["r0", "r2", "r4"]}
        for _ in range(5):
            with pytest.raises(
                    (flight.FlightTimedOutError, flight.FlightCancelledError)):
                client.get_flight_info(slow, flight.FlightCallOptions(timeout=0.2))
            assert _rows(client, QUERY) == {"r.id": ["r0", "r2", "r4"]}


def test_a_client_that_stops_reading_gives_up_the_turn(tmp_path):
    many = "SELECT value, repeat('x', 1000) AS pad FROM generate_series(1, 2000000)"
    with serving(tmp_path, idle=1) as client:
        unread = client.do_get(flight.Ticket(many.encode()))
        began = time.monotonic()
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}
        assert time.monotonic() - began < 10
        with pytest.raises(flight.FlightTimedOutError, match="no client read"):
            unread.read_all()
        # the server ends on SIGTERM while a statement runs and no one reads it
        client.do_get(flight.Ticket(many.encode()))


def test_a_runtime_error_and_two_statements_are_the_clients_errors(tmp_path):
    with serving(tmp_path, token="secret") as client:
        lower = flight.FlightCallOptions(headers=[(b"authorization", b"bearer secret")])
        with pytest.raises(pa.ArrowInvalid, match="(?i)cast"):
            client.do_get(flight.Ticket(b"SELECT CAST('x' AS INT)"), lower).read_all()
        with pytest.raises(pa.ArrowInvalid, match="one statement"):
            client.do_get(flight.Ticket(b"SELECT 1; SELECT 2"), lower).read_all()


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


def test_a_server_with_a_token_refuses_a_call_without_it(tmp_path):
    with serving(tmp_path, token="secret") as client:
        with pytest.raises(flight.FlightUnauthenticatedError):
            _act(client, "list", "")
        with quail.Session(CONFIG, endpoint=client.endpoint) as session:
            with pytest.raises(flight.FlightUnauthenticatedError):
                session.sql("SELECT 1")
        found = quail.remote.client.ServerClient(client.endpoint, token="secret")
        assert found.submissions() == []


def test_a_submission_keeps_its_status_and_rows_when_the_server_restarts(tmp_path):
    with serving(tmp_path) as client:
        submitted = _act(client, "submit", {"sql": QUERY, "id": "first"})
        assert submitted["state"] in ("queued", "running", "succeeded")
        status = _finished(client, "first")
        assert (status["state"], status["num_rows"]) == ("succeeded", 3)
        assert _rows(client, '{"query_id": "first"}') == {"r.id": ["r0", "r2", "r4"]}
        # the same id runs the same query once, and names no other query
        assert _act(client, "submit", {"sql": QUERY, "id": "first"}) == status
        with pytest.raises(pa.ArrowInvalid, match="another query"):
            _act(client, "submit", {"sql": "SELECT 1", "id": "first"})
        failed = _act(client, "submit", {"sql": "SELECT * FROM missing"})
        assert _finished(client, failed["id"])["state"] == "failed"
    with serving(tmp_path) as client:
        found = _act(client, "list", "")
        assert [(one["id"], one["state"]) for one in found] == [
            ("first", "succeeded"), (failed["id"], "failed")]
        assert _rows(client, '{"query_id": "first"}') == {"r.id": ["r0", "r2", "r4"]}


def test_a_timeout_or_a_cancel_stops_a_query_and_the_next_one_runs(tmp_path):
    # six answers of 0.5 s each: the query takes about 3 s
    with serving(tmp_path, delay=0.5) as client:
        slow = _act(client, "submit", {"sql": QUERY, "timeout_s": 0.5})
        waiting = _act(client, "submit", {"sql": QUERY, "id": "waiting"})
        running = _act(client, "submit", {"sql": QUERY, "id": "running"})
        # a waiting submission that is cancelled never runs
        assert _act(client, "cancel", "waiting")["state"] == "cancelled"
        status = _finished(client, slow["id"])
        assert status["state"] == "failed" and "timed out" in status["error"]
        # the next query runs on workers Quail started again
        deadline = time.monotonic() + 30
        while _act(client, "status", "running")["state"] != "running":
            assert time.monotonic() < deadline
            time.sleep(0.05)
        _act(client, "cancel", "running")
        assert _finished(client, "running")["state"] == "cancelled"
        assert waiting["state"] == "queued" and running["state"] == "queued"
        last = _act(client, "submit", {"sql": "SELECT count(*) AS n FROM reviews"})
        assert _finished(client, last["id"])["num_rows"] == 1


def test_a_remote_stream_hands_out_kept_rows_while_the_query_runs(tmp_path):
    # one review per forward pass, and 0.5 s per answer: about 3 s in all
    with serving(tmp_path, delay=0.5, chunk_tokens=128) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        session.register("notes", quail.DocumentProvider.from_table(
            REVIEWS, id_col="id"))
        query = session.sql("SELECT r.id FROM notes r "
                            "WHERE AI_FILTER(PROMPT('q1: {0}', r.body))")
        reader = query.execute_stream()
        first = reader.read_next_batch()
        (run,) = [found for found in _act(client, "list", "")
                  if found["state"] == "running"]
        assert first.to_pydict() == {"r.id": ["r0"]}
        rest = reader.read_all().to_pydict()["r.id"]
        assert ["r0", *rest] == ["r0", "r2", "r4"]
        assert _finished(client, run["id"])["state"] == "succeeded"
        # a stream of a query that fails raises its error
        failing = session.sql("SELECT CAST(r.body AS INT) FROM notes r")
        with pytest.raises(pa.ArrowException, match="(?i)cast"):
            failing.execute_stream().read_all()


def test_a_submission_and_direct_queries_keep_out_of_each_others_runs(tmp_path):
    expected = {"r.id": ["r0", "r2", "r4"]}
    with serving(tmp_path, delay=0.2) as client, \
            concurrent.futures.ThreadPoolExecutor() as pool:
        direct = pool.submit(_rows, client, QUERY)
        time.sleep(0.3)
        _act(client, "submit", {"sql": QUERY, "id": "stopped"})
        assert _act(client, "cancel", "stopped")["state"] == "cancelled"
        assert direct.result() == expected
        _act(client, "submit", {"sql": QUERY, "id": "kept"})
        others = [pool.submit(_rows, client, QUERY) for _ in range(3)]
        status = _finished(client, "kept")
        assert [other.result() for other in others] == [expected] * 3
        assert status["state"] == "succeeded" and len(status["plans"]) == 1
        assert status["num_answers"] == 1 and status["tables"]
        assert len(_act(client, "report", "kept")["regions"]) == 1


def test_a_timeout_stops_a_query_with_no_ai_call(tmp_path):
    slow = ("SELECT count(*) AS n FROM generate_series(1, 400000000) t(v) "
            "WHERE v % 7 = 3")
    with serving(tmp_path) as client:
        _act(client, "submit", {"sql": slow, "id": "slow", "timeout_s": 0.2})
        status = _finished(client, "slow")
    assert status["state"] == "failed" and "timed out" in status["error"]
    assert status["finished_at"] - status["started_at"] < 1


def test_a_stopped_submission_keeps_its_answers_after_a_restart(tmp_path):
    with serving(tmp_path, delay=0.5, chunk_tokens=128) as client:
        _act(client, "submit", {"sql": QUERY, "id": "stopped", "timeout_s": 1.8})
        status = _finished(client, "stopped")
        assert status["state"] == "failed" and status["num_answers"] > 0
    with serving(tmp_path) as client:
        found = _act(client, "answers", {"id": "stopped"})
    assert found["next"] == status["num_answers"]


def _cancel(client, info) -> bytes:
    answer, = client.do_action(
        flight.Action("CancelFlightInfo", _field(1, info.serialize())))
    return answer.body.to_pybytes()


def _statement(sql: str) -> flight.FlightDescriptor:
    return _command("CommandStatementQuery", _field(1, sql.encode()))


def _metadata(client, asked) -> pa.Table:
    return client.do_get(client.get_flight_info(asked).endpoints[0].ticket).read_all()


def _nested(levels: int, first: str, rest: str) -> str:
    """A chain in parentheses, `levels` deep: each level starts with the one below."""
    text = first + rest
    for _ in range(levels):
        text = f"({text}){rest}"
    return text


def test_a_statement_nested_too_deep_gets_an_error_and_the_server_runs_on(tmp_path):
    additions = "+".join(["1"] * 1_990)
    deep = {
        "operators": "SELECT " + "+".join(["1"] * 500_000) + " AS a",
        "terms": "SELECT count(*) FROM reviews WHERE " + " OR ".join(
            f"id = 'x{number}'" for number in range(40_000)),
        # each parenthesis level holds a chain of its own, 59,000 operators in all
        "nested terms": "SELECT 1 AS a WHERE " + _nested(
            14, "true", " OR true" * 3_950),
        "nested operators": f"SELECT {_nested(12, '1', '+1' * 1_900)} AS a",
        # each chain plans alone, and 250 of them take as long as one chain of 31,000
        "many chains": "SELECT " + ", ".join(
            f"{additions} AS c{number}" for number in range(250)),
        "comparisons": "SELECT true" + " = true" * 15_000,
        "casts": "SELECT 1" + "::int" * 200_000,
        "fields": "SELECT a" + ".b" * 500_000 + " FROM reviews",
        "array types": "SELECT CAST(NULL AS INT" + "[]" * 500_000 + ")",
        "subscripts": "SELECT a" + "[1]" * 300_000 + " FROM (SELECT [1] AS a)",
        "queries": "WITH c0 AS (SELECT id FROM reviews)" + "".join(
            f", c{number} AS (SELECT id FROM c{number - 1})"
            for number in range(1, 2_500)) + " SELECT count(*) FROM c2499",
        "tables": "SELECT count(*) FROM " + ", ".join(
            f"reviews t{number}" for number in range(2_000)),
        "unions": " UNION ALL ".join(["SELECT 1, 2"] * 5_925),
        "intersections": "SELECT 1 UNION " + " INTERSECT ".join(["SELECT 1"] * 50_000),
        "pivots": "SELECT * FROM reviews" + (
            " PIVOT(max(body) FOR id IN ('r1'))" * 30_000),
        "patterns": ("SELECT * FROM reviews MATCH_RECOGNIZE (PATTERN (A"
                     + "+" * 1_000_000 + ") DEFINE A AS true)"),
        "explains": "EXPLAIN " * 130_000 + "SELECT 1",
        "parentheses": "SELECT " + "(" * 200 + "1" + ")" * 200,
        "column default": ("CREATE EXTERNAL TABLE t (a INT DEFAULT "
                           + "+".join(["1"] * 500_000)
                           + ") STORED AS CSV LOCATION 'none.csv'"),
        "nested types": "SELECT CAST(NULL AS " + "ARRAY<" * 100_000 + "INT"
                        + ">" * 100_000 + ")",
        "nested type names": "SELECT arrow_cast(NULL, '" + "List(" * 70 + "Int64"
                             + ")" * 70 + "')",
        "a table of nested types": "CREATE TABLE deep (a " + "STRUCT<a " * 63 + "INT"
                                   + ">" * 63 + ")",
        "doubled queries": "WITH a0 AS (SELECT 1 AS x), " + ", ".join(
            f"a{number} AS (SELECT l.x FROM a{number - 1} l, a{number - 1} r)"
            for number in range(1, 17)) + " SELECT count(*) FROM a16",
        "cube": "SELECT count(*) FROM reviews GROUP BY CUBE(" + ", ".join(
            f"length(body) + {number}" for number in range(22)) + ")",
        "columns": "SELECT " + ", ".join(f"1 AS c{number}" for number in range(6_001)),
        "aggregates": "SELECT " + ", ".join(
            f"max(id || '{number}')" for number in range(1_001)) + " FROM reviews",
        "windows": "SELECT " + ", ".join(
            f"count(*) OVER (ORDER BY length(body) + {number})"
            for number in range(201)) + " FROM reviews",
        "values": "VALUES (" + ", ".join(["1"] * 2_001) + ")",
    }
    refused = "(?i)more than|too deep|too wide|recursion|no MATCH_RECOGNIZE|at most"
    with serving(tmp_path) as client:
        for shape, sql in deep.items():
            with pytest.raises(pa.ArrowInvalid, match=refused):
                client.get_flight_info(_statement(sql))
            assert shape and client.server.poll() is None
        # a statement at the limit plans and runs: 1,990 terms, and a list of any length
        chain = "SELECT " + "+".join(["1"] * 1990) + " AS a"
        assert _rows(client, chain) == {"a": [1990]}
        listed = ", ".join(f"'r{number}'" for number in range(20_000))
        counted = f"SELECT count(*) AS n FROM reviews WHERE id IN ({listed})"
        assert _rows(client, counted) == {"n": [6]}
        # 62 nested types, 6,000 columns, and 1,024 group columns plan and run
        nested = "SELECT CAST(NULL AS " + "ARRAY<" * 62 + "INT" + ">" * 62 + ") AS a"
        assert _rows(client, nested) == {"a": [None]}
        wide = "SELECT " + ", ".join(f"1 AS c{number}" for number in range(6_000))
        assert len(_rows(client, wide)) == 6_000
        cube = "SELECT count(*) AS n FROM reviews GROUP BY CUBE(" + ", ".join(
            f"length(body) + {number}" for number in range(7)) + ")"
        assert len(_rows(client, cube)["n"]) == 1 + 127 * 6
        # each view counts the views it reads, and the server makes no view too large
        _rows(client, "CREATE VIEW v0 AS SELECT 1 AS x")
        for number in range(1, 14):
            _rows(client, f"CREATE VIEW v{number} AS "
                          f"SELECT l.x FROM v{number - 1} l, v{number - 1} r")
        with pytest.raises(pa.ArrowInvalid, match="more than 200000 parts"):
            _rows(client, "CREATE VIEW v14 AS SELECT l.x FROM v13 l, v13 r")
        with pytest.raises(pa.ArrowInvalid, match="--max-statement-bytes"):
            client.get_flight_info(_statement("SELECT '" + "x" * (1 << 20) + "'"))
    with serving(tmp_path, options=["--max-statement-bytes", "64"]) as client:
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}
        with pytest.raises(pa.ArrowInvalid, match="takes 64 at most"):
            _rows(client, "SELECT count(*) AS n FROM reviews "
                          "WHERE id NOT IN ('r7', 'r8', 'r9')")


def test_a_delete_or_an_update_changes_only_the_rows_its_where_keeps(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.execute("CREATE TABLE made (id BIGINT, body TEXT)")
        cursor.execute("INSERT INTO made VALUES (1, 'a'), (2, 'b'), (3, 'c'), (4, 'd')")

        def held() -> list:
            return cursor.execute("SELECT id, body FROM made ORDER BY id").fetchall()

        def changed(sql, values=None) -> int:
            cursor.executemany(sql, [values] if values is not None else [()])
            return cursor.rowcount

        assert changed("DELETE FROM made WHERE id = 4") == 1
        assert changed("UPDATE made SET body = 'B' WHERE id = ?", (2,)) == 1
        # a predicate that is false or NULL for every row changes none
        for where, values in (("1 = 0", None), ("NULL", None), ("id = ?", (None,))):
            assert changed(f"DELETE FROM made WHERE {where}", values) == 0
            assert changed(f"UPDATE made SET body = 'x' WHERE {where}", values) == 0
        # DataFusion drops a predicate it plans as a join or a model region
        for where in ("id IN (SELECT 2)",
                      "EXISTS (SELECT 1 FROM reviews r WHERE r.id = body)",
                      "AI_FILTER(PROMPT('q1: {0}', body))"):
            for sql in (f"DELETE FROM made WHERE {where}",
                        f"UPDATE made SET body = 'x' WHERE {where}"):
                with pytest.raises(dbapi.ProgrammingError, match="tests the columns"):
                    cursor.execute(sql)
        # DataFusion changes the rows when it plans the statement, so no
        # statement wraps a DELETE or an UPDATE
        for wrapper in ("EXPLAIN", "EXPLAIN ANALYZE", "EXPLAIN VERBOSE"):
            for write in ("DELETE FROM made WHERE id = 1",
                          "DELETE FROM made WHERE id IN (SELECT 2)",
                          "UPDATE made SET body = 'x' WHERE 1 = 0"):
                with pytest.raises(dbapi.ProgrammingError, match="explains no DELETE"):
                    cursor.execute(f"{wrapper} {write}").fetchall()
                with pytest.raises(pa.ArrowInvalid, match="explains no DELETE"):
                    _act(client, "explain", {"sql": f"{wrapper} {write}"})
            cursor.execute(
                f"PREPARE wrapped AS {wrapper} DELETE FROM made WHERE id = $1")
            with pytest.raises(dbapi.ProgrammingError, match="explains no DELETE"):
                cursor.execute("EXECUTE wrapped(1)").fetchall()
            cursor.execute("DEALLOCATE wrapped")
        with pytest.raises(pa.ArrowInvalid, match="explains no DELETE"):
            _act(client, "explain", {"sql": "DELETE FROM made WHERE id = 1"})
        cursor.execute("PREPARE unwritten AS DELETE FROM made WHERE id IN (SELECT $1)")
        with pytest.raises(dbapi.ProgrammingError, match="tests the columns"):
            cursor.execute("EXECUTE unwritten(2)")
        assert held() == [(1, "a"), (2, "B"), (3, "c")]
        # a WHERE or a SET may repeat an expression, and may name the table's alias
        assert changed("UPDATE made SET body = upper(body) || lower(upper(body)) "
                       "WHERE length(body) > 0 AND length(body) < 5 AND id > 2") == 1
        assert changed(
            "UPDATE made m SET body = 'b' WHERE m.id = 2 AND m.body = 'B'") == 1
        assert changed("DELETE FROM made WHERE id + id = 2 OR id + id = 0") == 1
        cursor.execute(
            "PREPARE written AS DELETE FROM made WHERE id = $1 AND body = 'b'")
        assert changed("EXECUTE written(2)") == 1
        assert held() == [(3, "Cc")]
        assert changed("DELETE FROM made") == 1


def test_an_upload_keeps_its_table_for_views_inserts_and_appends(tmp_path):
    more = pa.table({"id": ["r6", "r7"], "body": ["review 6", "review 7"]})
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor,
          concurrent.futures.ThreadPoolExecutor() as pool):
        def count(name) -> int:
            return cursor.execute(f"SELECT count(*) FROM {name}").fetchall()[0][0]

        cursor.execute("CREATE VIEW seen AS SELECT * FROM reviews")
        cursor.execute("PREPARE counted AS SELECT count(*) FROM reviews")
        # the model read the six rows, and reads the rows of each write after it
        kept = cursor.execute(QUERY).fetch_arrow_table().to_pydict()
        assert kept == {"r.id": ["r0", "r2", "r4"]}
        assert cursor.adbc_ingest("reviews", more, mode="append") == 2
        cursor.execute("INSERT INTO reviews VALUES ('r8', 'review 8')")
        assert (count("reviews"), count("seen")) == (9, 9)
        assert cursor.execute("EXECUTE counted").fetchall() == [(9,)]
        # the new rows reach the model, and the id column stays the primary key
        kept = cursor.execute(QUERY).fetch_arrow_table().to_pydict()
        assert kept == {"r.id": ["r0", "r2", "r4", "r6", "r8"]}
        # a replace with the same columns swaps the rows of the same table
        assert cursor.adbc_ingest("reviews", more, mode="replace") == 2
        assert (count("reviews"), count("seen")) == (2, 2)
        kept = cursor.execute(QUERY).fetch_arrow_table().to_pydict()
        assert kept == {"r.id": ["r6"]}
        # a replace with other columns makes a new table, as DROP and CREATE do
        cursor.adbc_ingest("reviews", pa.table({"n": [1, 2, 3]}), mode="replace")
        assert (count("reviews"), count("seen")) == (3, 2)
        # an append casts its rows to the column types of a table SQL made
        cursor.execute("CREATE TABLE notes (id BIGINT, note TEXT)")
        for kind in (pa.string(), pa.large_string(), pa.string_view()):
            sent = pa.table({"id": pa.array([1], pa.int32()),
                             "note": pa.array(["x"], kind)})
            assert cursor.adbc_ingest("notes", sent, mode="append") == 1
        with pytest.raises(dbapi.ProgrammingError, match="is a view"):
            cursor.adbc_ingest("seen", more, mode="append")
        assert count("seen") == 2

        def insert(number):
            with _adbc(client) as other, other.cursor() as inserting:
                inserting.execute(f"INSERT INTO notes VALUES ({number}, 'i')")

        def append(number):
            sent = pa.table({"id": [number], "note": ["a"]})
            with _adbc(client) as other, other.cursor() as appending:
                appending.adbc_ingest("notes", sent, mode="append")

        writes = [pool.submit(insert if number % 2 else append, number)
                  for number in range(40)]
        for write in writes:
            write.result()
        assert count("notes") == 43


def test_a_result_schema_is_the_schema_of_the_rows(tmp_path):
    shapes = ["SELECT i FROM n UNION ALL SELECT b FROM n",
              "SELECT 1 AS a UNION ALL SELECT 2.5",
              "SELECT NULL AS a UNION ALL SELECT 1",
              "SELECT CASE WHEN i = 1 THEN i ELSE 2.5 END AS a FROM n",
              "SELECT (SELECT max(i) FROM n WHERE i = 99) AS a"]
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.execute("CREATE TABLE n (i INT NOT NULL, b BIGINT)")
        cursor.execute("INSERT INTO n VALUES (1, 10000000000)")
        for sql in shapes:
            info = client.get_flight_info(_statement(sql))
            read = client.do_get(info.endpoints[0].ticket).read_all()
            described = client.get_schema(_statement(sql)).schema
            assert read.schema == info.schema == described
            assert read.num_rows == cursor.execute(sql).fetch_arrow_table().num_rows > 0
        # a query with no columns returns its rows
        assert client.do_get(flight.Ticket(b"SELECT FROM n")).read_all().num_rows == 1


def test_a_client_reads_a_dictionary_a_large_list_and_the_columns_of_a_text_table(
        tmp_path):
    parts = pa.array([["x"], [], ["y", "z"]], pa.large_list(pa.string()))
    kinds = pa.table({"kind": pa.array(["a", "b", "a"]).dictionary_encode(),
                      "parts": parts})
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.adbc_ingest("kinds", kinds, mode="create")
        read = cursor.execute("SELECT * FROM kinds").fetch_arrow_table()
        assert read.schema.types == [pa.string(), pa.list_(pa.string())]
        assert read.rename_columns(kinds.schema.names).to_pydict() == kinds.to_pydict()
        # a JDBC driver reads the columns of every table from GetTables
        cursor.execute("CREATE TABLE notes (id BIGINT, note TEXT)")
        asked = _command("CommandGetTables", b"\x28\x01")
        tables = _metadata(client, asked).to_pydict()
        columns = {name: pa.ipc.read_schema(pa.py_buffer(schema)).types for name, schema
                   in zip(tables["table_name"], tables["table_schema"])}
        assert columns["notes"] == [pa.int64(), pa.string()]
        assert columns["kinds"] == read.schema.types


def test_the_server_names_what_it_supports_to_a_jdbc_driver(tmp_path):
    with serving(tmp_path) as client:
        asked = _command("CommandGetSqlInfo")
        infos = _metadata(client, asked)
        held = dict(zip(infos["info_name"].to_pylist(), infos["value"].to_pylist()))
        # each value the Arrow JDBC driver reads: 0 to 11, 500 to 576
        assert set(held) >= {*range(0, 6), *range(8, 12), *range(500, 577)}
        transactions, statement_bytes, batches, ingest = (
            held[563], held[557], held[572], held[10])
        assert (transactions, statement_bytes, batches, ingest) == (
            False, 1 << 20, True, True)


def test_a_cancel_or_a_client_that_leaves_stops_an_explain(tmp_path):
    # the input of the model region counts 30 billion rows before its first row
    slow = ("SELECT r.id FROM (SELECT r.id, r.body FROM reviews r, "
            "(SELECT count(*) AS c FROM generate_series(1, 30000000000)) g "
            "WHERE g.c > 0) r WHERE AI_FILTER(PROMPT('q1: {0}', r.body))")
    with serving(tmp_path) as client, concurrent.futures.ThreadPoolExecutor() as pool:
        explained = client.get_flight_info(_statement(f"EXPLAIN {slow}"))
        ticket = explained.endpoints[0].ticket
        reading = pool.submit(lambda: client.do_get(ticket).to_reader().read_all())
        time.sleep(0.5)
        began = time.monotonic()
        assert _cancel(client, explained) == b"\x08\x02"
        with pytest.raises(pa.ArrowCancelled, match="stopped"):
            reading.result()
        # the explain action stops when its client leaves
        left = (flight.FlightTimedOutError, flight.FlightCancelledError)
        with pytest.raises(left):
            list(client.do_action(
                flight.Action("explain", json.dumps({"sql": slow}).encode()),
                flight.FlightCallOptions(timeout=0.5)))
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}
        assert time.monotonic() - began < 3


def test_a_server_told_to_stop_starts_no_waiting_statement_and_exits(tmp_path):
    slow = "SELECT count(*) FROM generate_series(1, 100000000000)"
    with serving(tmp_path) as client, concurrent.futures.ThreadPoolExecutor() as pool:
        running = pool.submit(_rows, client, slow)
        time.sleep(0.3)
        waiting = pool.submit(_rows, client, "CREATE TABLE late AS SELECT 1 AS a")
        _act(client, "submit", {"sql": QUERY, "id": "queued"})
        time.sleep(0.3)
        began = time.monotonic()
        client.server.send_signal(signal.SIGTERM)
        for stopped in (running, waiting):
            with pytest.raises((pa.ArrowException, OSError), match="shutting down"):
                stopped.result()
        client.server.wait(timeout=10)
        assert time.monotonic() - began < 3
    with serving(tmp_path) as client:
        assert _act(client, "status", "queued")["state"] == "failed"


def test_an_abandoned_read_of_a_queued_submission_holds_no_thread(tmp_path):
    slow = "SELECT count(*) FROM generate_series(1, 100000000000)"

    def threads(client) -> int:
        status = Path(f"/proc/{client.server.pid}/status").read_text()
        return int(status.split("Threads:")[1].split()[0])

    with serving(tmp_path) as client, concurrent.futures.ThreadPoolExecutor() as pool:
        holding = client.get_flight_info(_statement(slow))
        held = pool.submit(
            lambda: client.do_get(holding.endpoints[0].ticket).to_reader().read_all())
        time.sleep(0.3)
        _act(client, "submit", {"sql": "SELECT 1 AS a", "id": "queued"})
        before = threads(client)
        ticket = flight.Ticket(b'{"query_id": "queued", "stream": true}')
        left = (flight.FlightTimedOutError, flight.FlightCancelledError)
        for _ in range(60):
            with pytest.raises(left):
                client.do_get(ticket, flight.FlightCallOptions(timeout=0.02)).read_all()
        assert threads(client) - before < 8
        assert _cancel(client, holding) == b"\x08\x02"
        with pytest.raises(pa.ArrowCancelled):
            held.result()
        assert _rows(client, '{"query_id": "queued", "stream": true}') == {"a": [1]}


def test_a_handle_is_random_and_the_server_keeps_the_last_1024(tmp_path):
    def prepare(sql) -> bytes:
        body = _message("ActionCreatePreparedStatementRequest", _field(1, sql.encode()))
        answer, = client.do_action(flight.Action("CreatePreparedStatement", body))
        # the result's first field: a tag, the length 16, and the handle
        result = answer.body.to_pybytes().split(b"Result", 1)[1]
        return result.split(b"\x0a\x10", 1)[1][:16]

    def info(handle):
        return client.get_flight_info(
            _command("CommandPreparedStatementQuery", _field(1, handle)))

    with serving(tmp_path) as client:
        first, second = prepare("SELECT 1 AS a"), prepare("SELECT 2 AS a")
        assert info(first).schema.names == ["a"]
        # no client finds the handle of another by counting from its handle
        for byte in (7, 15):
            near = bytearray(second)
            near[byte] = (near[byte] - 1) % 256
            if bytes(near) != first:
                with pytest.raises(pa.ArrowKeyError, match="names no prepared"):
                    info(bytes(near))
        assert sum(one != other for one, other in zip(first, second)) > 4
        for _ in range(1024):
            last = prepare("SELECT 3 AS a")
        with pytest.raises(pa.ArrowKeyError, match="names no prepared"):
            info(first)
        assert info(last).schema.names == ["a"]


def test_a_server_refuses_an_idle_timeout_that_is_not_positive(tmp_path):
    started = subprocess.run(
        [str(SERVER), "--model", "qwen3-4b-fp8", "--device", "h100-sxm",
         "--data", str(tmp_path), "--idle-timeout", "0"],
        capture_output=True, text=True, timeout=60)
    assert started.returncode != 0
    assert "--idle-timeout takes a positive number of seconds" in started.stderr


def _running(client, submitted) -> dict:
    """Wait for a submission to leave the queue; return its status."""
    status = _act(client, "status", submitted)
    while status["state"] == "queued":
        status = _act(client, "status", {
            "id": submitted, "after": status["revision"], "wait_s": 30})
    return status


def test_an_id_column_holds_each_id_once_and_takes_no_null(tmp_path):
    again = pa.table({"id": ["r6", "r1"], "body": ["review 6", "a second r1"]})
    twice = pa.table({"id": ["a", "a"], "body": ["x", "y"]})
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        with pytest.raises(dbapi.ProgrammingError, match="holds each id once, and r1"):
            cursor.adbc_ingest("reviews", again, mode="append")
        with pytest.raises(dbapi.ProgrammingError, match="holds each id once, and r5"):
            cursor.execute("INSERT INTO reviews VALUES ('r5', 'a second r5')")
        with pytest.raises(dbapi.ProgrammingError, match="takes no NULL"):
            cursor.execute("INSERT INTO reviews VALUES (NULL, 'no id')")
        with pytest.raises(dbapi.ProgrammingError, match="holds each id once, and a"):
            cursor.adbc_ingest("reviews", twice, mode="replace")
        for name in ("reviews", "others"):
            writer, _ = client.do_put(
                flight.FlightDescriptor.for_path(name, "id"), twice.schema)
            writer.write_table(twice)
            with pytest.raises(pa.ArrowInvalid, match="holds each id once, and a"):
                writer.close()
        with pytest.raises(dbapi.ProgrammingError, match="others"):
            cursor.execute("SELECT * FROM others")
        # a refused write adds no row, so each query counts an id once
        assert cursor.adbc_ingest("reviews", again.slice(0, 1), mode="append") == 1
        for counted in ("SELECT count(*) FROM (SELECT DISTINCT id FROM reviews)",
                        "SELECT count(*) FROM (SELECT id FROM reviews GROUP BY id)",
                        "SELECT count(*) FROM reviews a JOIN reviews b ON a.id = b.id"):
            assert cursor.execute(counted).fetchall() == [(7,)]


def test_a_statement_stopped_while_it_plans_changes_nothing_later(tmp_path):
    # the server cannot interrupt a plan, and 1,900 additions plan for seconds
    slow = "+".join(["1"] * 1_900)
    left = (flight.FlightTimedOutError, flight.FlightCancelledError)
    with serving(tmp_path) as client:
        _rows(client, "CREATE TABLE made AS SELECT 1 AS id UNION ALL SELECT 2")
        _act(client, "submit", {
            "sql": f"CREATE TABLE late AS SELECT {slow} AS a", "id": "late"})
        assert _running(client, "late")["state"] == "running"
        _act(client, "cancel", "late")
        assert _finished(client, "late")["state"] == "cancelled"
        _act(client, "submit", {"sql": f"DELETE FROM made WHERE id = {slow} - 1899",
                                "id": "timed", "timeout_s": 0.2})
        assert "timed out" in _finished(client, "timed")["error"]
        replace = f"CREATE OR REPLACE TABLE made AS SELECT {slow} AS a"
        with pytest.raises(left):
            writer, reader = client.do_put(
                _command("CommandStatementUpdate", _field(1, replace.encode())),
                pa.schema([]), flight.FlightCallOptions(timeout=0.5))
            writer.done_writing()
            reader.read()
            writer.close()
        # a statement that plans as long takes the turn after each stopped one ended
        assert _rows(client, f"SELECT {slow} AS a") == {"a": [1900]}
        assert _rows(client, "SELECT id FROM made ORDER BY id") == {"made.id": [1, 2]}
        with pytest.raises(pa.ArrowInvalid, match="late"):
            _rows(client, "SELECT * FROM late")


def test_a_ticket_a_client_reads_outlasts_1024_later_tickets(tmp_path):
    slow = "SELECT count(*) AS n FROM generate_series(1, 100000000000)"
    with serving(tmp_path) as client, concurrent.futures.ThreadPoolExecutor() as pool:
        unread = client.get_flight_info(_statement("SELECT 1 AS a"))
        running = client.get_flight_info(_statement(slow))
        waiting = client.get_flight_info(
            _statement("SELECT count(*) AS n FROM reviews"))
        # do_get returns with the schema, which the statement sends once it runs
        reader = client.do_get(running.endpoints[0].ticket).to_reader()
        waits = pool.submit(
            lambda: client.do_get(waiting.endpoints[0].ticket).read_all().to_pydict())
        for number in range(1_100):
            client.get_flight_info(_statement(f"SELECT {number} AS a"))
        # the server keeps the last 1,024 tickets that no client read
        with pytest.raises(pa.ArrowKeyError, match="names no statement"):
            client.do_get(unread.endpoints[0].ticket).read_all()
        assert _cancel(client, running) == b"\x08\x02"
        with pytest.raises(pa.ArrowCancelled, match="stopped"):
            reader.read_all()
        assert waits.result() == {"n": [6]}


def test_a_query_past_the_memory_limit_fails_and_the_next_one_runs(tmp_path):
    sorted_rows = ("SELECT value FROM generate_series(1, 100000000) "
                   "ORDER BY value DESC LIMIT 50000000 OFFSET 1")
    padded = "SELECT value, repeat('x', 1000) AS pad FROM generate_series(1, 2000000)"
    with serving(tmp_path, options=["--memory-limit", "64M"]) as client:
        with pytest.raises(pa.ArrowException, match="(?i)resources exhausted"):
            client.do_get(flight.Ticket(sorted_rows.encode())).read_all()
        # the server holds the rows of a submission, and counts them to the limit
        _act(client, "submit", {"sql": padded, "id": "padded"})
        assert "resources exhausted" in _finished(client, "padded")["error"].lower()
        assert _rows(client, QUERY) == {"r.id": ["r0", "r2", "r4"]}
    refused = subprocess.run(
        [str(SERVER), "--model", "qwen3-4b-fp8", "--device", "h100-sxm",
         "--data", str(tmp_path), "--memory-limit", "much"],
        capture_output=True, text=True, timeout=60)
    assert refused.returncode != 0 and "--memory-limit" in refused.stderr


def test_a_client_reads_a_union_column_as_the_server_declares_it(tmp_path):
    kinds = pa.array([0, 1, 0], pa.int8())
    numbers, words = pa.array([1, 5, 2]), pa.array(["a", "x", "c"])
    unions = pa.table({
        "dense": pa.UnionArray.from_dense(
            kinds, pa.array([0, 1, 2], pa.int32()), [numbers, words]),
        "sparse": pa.UnionArray.from_sparse(kinds, [numbers, words])})
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.adbc_ingest("unions", unions, mode="create")
        info = client.get_flight_info(_statement("SELECT * FROM unions"))
        read = client.do_get(info.endpoints[0].ticket).read_all()
        assert read.schema == info.schema
        read = read.rename_columns(unions.schema.names)
        assert read.to_pylist() == unions.to_pylist()
        assert cursor.execute("SELECT * FROM unions").fetchall() == [
            (1, 1), ("x", "x"), (2, 2)]


def test_a_server_told_to_stop_ends_each_idle_stream_and_each_long_poll(tmp_path):
    padded = "SELECT value, repeat('x', 1000) AS pad FROM generate_series(1, 2000000)"
    with serving(tmp_path) as client, concurrent.futures.ThreadPoolExecutor() as pool:
        # a stream no client reads holds the turn, so the submission stays queued
        unread = client.do_get(flight.Ticket(padded.encode()))
        queued = _act(client, "submit", {"sql": QUERY, "id": "queued"})
        poll = pool.submit(_act, client, "status", {
            "id": "queued", "after": queued["revision"], "wait_s": 60})
        streamed = pool.submit(_rows, client, '{"query_id": "queued", "stream": true}')
        # the server has no call that tells when the poll and the stream wait
        time.sleep(0.5)
        client.server.send_signal(signal.SIGTERM)
        # the server waits 5 seconds at most for a call that does not end
        client.server.wait(timeout=3)
        assert poll.result()["state"] == "queued"
        for stopped in (streamed.result, unread.read_all):
            with pytest.raises((pa.ArrowException, OSError)):
                stopped()


def _update(client, sql: str) -> None:
    writer, reader = client.do_put(
        _command("CommandStatementUpdate", _field(1, sql.encode())), pa.schema([]))
    writer.done_writing()
    reader.read()
    writer.close()


def test_a_write_that_fails_leaves_its_table_as_it_was(tmp_path):
    with serving(tmp_path) as client:
        _update(client, "CREATE TABLE made AS "
                        "SELECT value AS n FROM generate_series(0, 99999)")
        failed = {
            "replace": "CREATE OR REPLACE TABLE made AS SELECT 10 / n AS n FROM made",
            "replace an upload": ("CREATE OR REPLACE TABLE reviews AS "
                                  "SELECT CAST(body AS INT) AS n FROM reviews"),
            "delete": "DELETE FROM made WHERE 10 / (n - 70000) >= 0",
            "update": "UPDATE made SET n = 100 / (n - 70000)",
        }
        for write, sql in failed.items():
            with pytest.raises(pa.ArrowInvalid, match="(?i)divide by zero|cast"):
                _update(client, sql)
            held = _rows(client, "SELECT count(*) AS n, sum(n) AS s FROM made")
            assert write and held == {"n": [100000], "s": [4999950000]}
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}
        # an upload takes a DELETE and an UPDATE too
        _update(client, "UPDATE reviews SET body = upper(body) WHERE id = 'r1'")
        _update(client, "DELETE FROM reviews WHERE id <> 'r1'")
        kept = _rows(client, "SELECT body FROM reviews")
        assert kept == {"reviews.body": ["REVIEW 1 PAD "]}


def test_a_stopped_query_leaves_no_work_running(tmp_path):
    long = ("SELECT sum(levenshtein(repeat('a', 3000 + CAST(value % 2 AS INT)), "
            "repeat('b', 3000))) AS n FROM generate_series(1, 100000000)")

    def seconds_of_cpu() -> float:
        stat = Path(f"/proc/{client.server.pid}/stat").read_text()
        fields = stat.rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")

    with serving(tmp_path) as client:
        running = client.get_flight_info(_statement(long))
        reader = client.do_get(running.endpoints[0].ticket).to_reader()
        time.sleep(1)
        assert _cancel(client, running) == b"\x08\x02"
        with pytest.raises(pa.ArrowCancelled, match="stopped"):
            reader.read_all()
        before = seconds_of_cpu()
        time.sleep(1)
        assert seconds_of_cpu() - before < 0.3


def test_a_client_that_reads_slowly_holds_few_batches_on_the_server(tmp_path):
    many = "SELECT value, repeat('x', 1000) AS pad FROM generate_series(1, 100000000)"

    def resident_mib() -> float:
        status = Path(f"/proc/{client.server.pid}/status").read_text()
        line = next(line for line in status.splitlines() if line.startswith("VmRSS:"))
        return int(line.split()[1]) / 1024

    with serving(tmp_path, options=["--memory-limit", "64M"]) as client:
        reader = client.do_get(flight.Ticket(many.encode())).to_reader()
        reader.read_next_batch()
        held = resident_mib()
        time.sleep(2)
        assert resident_mib() - held < 100


def test_a_function_that_would_return_too_much_fails_and_the_server_runs_on(tmp_path):
    large = {
        "repeat": "SELECT length(repeat('x', 1500000000)) AS n",
        "range": "SELECT cardinality(range(1, 300000000)) AS n",
        "array_repeat": "SELECT cardinality(array_repeat(1, 300000000)) AS n",
        "lpad": "SELECT length(lpad('x', 1000000000)) AS n",
        "each row": ("SELECT sum(cardinality(range(value, value + 100000))) AS n "
                     "FROM generate_series(1, 1000)"),
        "a table": ("CREATE TABLE big AS SELECT value, repeat('x', 100) AS pad "
                    "FROM generate_series(1, 30000000)"),
    }
    with serving(tmp_path, options=["--memory-limit", "256M"]) as client:
        for name, sql in large.items():
            with pytest.raises(pa.ArrowException, match="(?i)resources exhausted"):
                client.do_get(flight.Ticket(sql.encode())).read_all()
            assert name and client.server.poll() is None
        kept = _rows(client, "SELECT length(repeat('x', 1000000)) AS n")
        assert kept == {"n": [1000000]}


def test_user_errors_name_what_is_missing_or_already_there(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.execute("CREATE TABLE made (n INT)")
        with pytest.raises(pa.ArrowException, match="already exists") as found:
            _update(client, "CREATE TABLE made (n INT)")
        assert "already exists error" in str(found.value)
        for sql in ["DROP TABLE nothing", "DROP VIEW nothing", "DROP SCHEMA nothing"]:
            with pytest.raises(pa.ArrowKeyError, match="does not exist"):
                _update(client, sql)
        # the default schema stays, so CREATE TABLE and uploads keep a place
        with pytest.raises(pa.ArrowInvalid, match="default schema"):
            _update(client, "DROP SCHEMA public CASCADE")
        # a prepared UPDATE casts a bound value to its column's type
        cursor.execute("INSERT INTO made VALUES (1), (2)")
        cursor.execute("UPDATE made SET n = ? WHERE n = ?", (7, 1))
        # the rows of an executemany go in together or not at all
        with pytest.raises(dbapi.ProgrammingError, match="(?i)divide by zero"):
            cursor.executemany("INSERT INTO made VALUES (10 / ?)", [(1,), (0,)])
        found = cursor.execute("SELECT n FROM made ORDER BY n").fetchall()
        assert found == [(2,), (7,)]
        # a statement without rows ran at GetFlightInfo, and no cancel undoes it
        ran = client.get_flight_info(_statement("INSERT INTO made VALUES (3)"))
        assert _cancel(client, ran) == b"\x08\x03"


def test_a_server_refuses_a_memory_limit_too_small_for_a_sort(tmp_path):
    refused = subprocess.run(
        [str(SERVER), "--model", "qwen3-4b-fp8", "--device", "h100-sxm",
         "--data", str(tmp_path), "--memory-limit", "1M"],
        capture_output=True, text=True, timeout=60)
    assert refused.returncode != 0 and "takes at least" in refused.stderr
    # the server spills to a folder under --data, which it empties when it starts
    stale = tmp_path / ".spill" / "stale"
    stale.mkdir(parents=True)
    with serving(tmp_path) as client:
        assert _rows(client, "SELECT 1 AS a") == {"a": [1]}
        assert not stale.exists()


def test_a_drop_of_an_attached_table_names_the_attached_database(tmp_path):
    path = tmp_path / "shop.db"
    with closing(sqlite3.connect(path, autocommit=True)) as database:
        database.execute("CREATE TABLE feedback (id TEXT, body TEXT)")
    with serving(tmp_path) as client:
        _act(client, "attach", {"name": "shop",
                                "database": {"driver": SQLITE_ADBC, "uri": str(path)}})
        with pytest.raises(pa.ArrowInvalid, match="attached database, which Quail"):
            _update(client, "DROP TABLE shop.feedback")
        assert _rows(client, "SELECT count(*) AS n FROM shop.feedback") == {"n": [0]}


def test_a_table_with_no_column_returns_its_rows(tmp_path):
    empty = pa.table({"a": [1, 2]}).drop_columns(["a"])
    with serving(tmp_path) as client:
        named = flight.FlightDescriptor.for_path("bare")
        writer, _ = client.do_put(named, empty.schema)
        writer.write_table(empty)
        writer.close()
        read = client.do_get(flight.Ticket(b"SELECT * FROM bare")).read_all()
        assert read.num_rows == 2
        assert _rows(client, "SELECT count(*) AS n FROM bare") == {"n": [2]}


def test_a_server_starts_beside_the_shared_memory_of_a_killed_process_with_its_pid(
        tmp_path):
    # the server takes the process id of one that died and left its folder behind
    left = "mkdir -p /dev/shm/quail-$$-0/left;"
    with serving(tmp_path, before=left) as client:
        assert _rows(client, QUERY) == {"r.id": ["r0", "r2", "r4"]}
