"""Quail Server in Rust: a client uploads tables and runs SQL over Arrow Flight."""

import concurrent.futures
import contextlib
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pyarrow as pa
import pyarrow.flight as flight
import pytest
from adbc_driver_flightsql import DatabaseOptions, dbapi
from adbc_driver_manager import AdbcStatusCode, StatementOptions
from helpers.databases import SQLITE_ADBC, sqlite_adbc, sqlite_odbc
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
            before=""):
    """A Flight client of a server on `data` whose workers answer from an oracle.

    Args:
        data: The server's data directory.
        delay: Seconds each filter answer takes.
        token: The server's token; without one it takes every call.
        chunk_tokens: The workers' forward pass size; the plan's when 0.
        certificate: A folder to write a certificate in; the server then
            serves over TLS, and the client trusts ``cert.pem`` there.
        idle: Seconds the server waits for a client to read a batch.
        before: A shell command to run first, in the process the server then
            replaces, so ``$$`` is the server's process id.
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
        deadline = time.monotonic() + 60
        while True:
            try:
                list(client.list_actions(options))
                break
            except flight.FlightUnavailableError:
                assert server.poll() is None, "quail-server exited"
                assert time.monotonic() < deadline, "quail-server did not start"
                time.sleep(0.1)
        with pytest.MonkeyPatch.context() as patched:
            if encrypted:
                patched.setenv("QUAIL_SERVER_CA", str(Path(certificate) / "cert.pem"))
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


def _running(server, query_id) -> None:
    """Wait until the server runs a submission."""
    deadline = time.monotonic() + 30
    while server.status(query_id).state != "running":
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


def _adbc(client, **options):
    """An ADBC connection to the server, through the stock Flight SQL driver."""
    return dbapi.connect(client.endpoint, db_kwargs=options, autocommit=True)


def test_a_client_uploads_a_table_and_reads_the_rows_of_an_ai_query(tmp_path):
    with serving(tmp_path) as client:
        # the oracle keeps the documents at even positions
        assert _rows(client, QUERY) == {"r.id": ["r0", "r2", "r4"]}
        plan = _rows(client, f"EXPLAIN {QUERY}")
        assert any("ModelRegionExec" in text for text in plan["plan"])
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
        run = query.submit()
        assert run.collect().to_pydict() == {"r.id": ["r0", "r2", "r4"]}
        assert run.status().num_rows == 3
        again = session.get_run(run.id)
        assert again.collect(limit=2).to_pydict() == {"r.id": ["r0", "r2"]}
        batches = again.execute_stream(batch_rows=2)
        assert [batch.num_rows for batch in batches] == [2, 1]
        assert query.schema.names == ["r.id"]
        with pytest.raises(CompileError, match="missing"):
            session.sql("SELECT * FROM missing")
        nulls = "SELECT x FROM (VALUES (1), (NULL)) AS t(x) ORDER BY x"
        assert session.sql(nulls).collect().to_pydict() == {"t.x": [1, None]}
        ordered = session.sql(nulls, dialect="bq").collect()
        assert ordered.to_pydict() == {"t.x": [None, 1]}
        failed = session.sql("SELECT CAST(r.body AS INT) FROM notes r").submit()
        with pytest.raises(quail.QueryFailedError, match="(?i)cast"):
            failed.collect()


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
        with pytest.raises(RuntimeError, match="already attached"):
            session.attach("shop", shop)
        with _adbc(client) as connection:
            listed = connection.adbc_get_table_schema(
                "feedback", db_schema_filter="shop")
            assert listed.names == ["id", "body"]


def test_an_adbc_client_attaches_a_database_while_a_query_runs(tmp_path):
    path = tmp_path / "shop.db"
    with closing(sqlite3.connect(path, autocommit=True)) as database:
        database.execute("CREATE TABLE feedback (id TEXT)")
        database.execute("INSERT INTO feedback VALUES ('r0')")
    attach = f"ATTACH '{path}' AS shop (TYPE '{SQLITE_ADBC}')"
    with (serving(tmp_path, delay=1) as client,
          quail.Session(CONFIG, endpoint=client.endpoint) as session,
          _adbc(client) as connection, connection.cursor() as cursor):
        session.register("reviews", REVIEWS, id_col="id")
        running = session.sql(QUERY).submit()
        _running(session._remote.client, running.id)
        cursor.execute(attach)
        assert connection.adbc_get_table_schema(
            "feedback", db_schema_filter="shop").names == ["id"]
        with pytest.raises(RuntimeError, match="run ATTACH without submit"):
            session.sql(attach.replace("shop (", "later (")).submit()
        running.cancel()
        assert cursor.execute("SELECT id FROM shop.feedback").fetchall() == [("r0",)]


def test_a_server_that_cannot_open_a_database_hides_its_password(tmp_path):
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        with pytest.raises(RuntimeError, match="Cannot open") as error:
            session.attach("shop", quail.ADBC(
                driver=SQLITE_ADBC,
                uri=f"file:{tmp_path}/x?mode=bad&password=secret"))
        assert "secret" not in str(error.value)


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
            one.sql("SELECT * FROM notes")
        assert _rows(client, counted) == {"n": [6]}


def test_a_remote_session_registers_the_names_and_the_rows_a_local_one_does(tmp_path):
    tables = {"Notes": REVIEWS, '"My.Notes"': REVIEWS, "public.kept": REVIEWS,
              "none": REVIEWS.slice(0, 0)}
    named = REVIEWS.rename_columns(["número %", "body"])

    def counts(session) -> list:
        for name, table in tables.items():
            session.register(name, table)
        session.register("named", named, id_col="número %")
        return [session.sql(f"SELECT count(*) AS n FROM {name}").collect().to_pydict()
                for name in (*tables, "notes", "named")]

    with serving(tmp_path) as client, quail.Session(CONFIG) as local, quail.Session(
            CONFIG, endpoint=client.endpoint) as remote:
        assert counts(remote) == counts(local) == [
            {"n": [count]} for count in (6, 6, 6, 0, 6, 6)]


def test_a_remote_explain_answers_during_a_query_and_measures_one_when_asked(tmp_path):
    with serving(tmp_path, delay=0.5, chunk_tokens=128) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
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


def test_a_run_shows_its_plan_its_answers_its_report_and_its_port_tables(
        tmp_path):
    with serving(tmp_path) as client, quail.Session(
            CONFIG, endpoint=client.endpoint) as session:
        run = session.sql(QUERY).submit()
        run.collect()
        last = run.status()
        assert last.state == "succeeded" and last.ready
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
            session._remote.client.table(run.id, index).num_rows
            == saved["num_rows"] for index, saved in enumerate(last.tables))
    # a server started again still has the answers and the report
    with serving(tmp_path) as client:
        assert _act(client, "answers", {"id": run.id})["next"] == 1
        assert _act(client, "report", run.id)["regions"][0]["fresh_tokens"] > 0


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


def test_an_adbc_client_ingests_a_table_and_queries_it(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        assert cursor.adbc_ingest("notes", REVIEWS.slice(0, 4), mode="create") == 4
        assert cursor.adbc_ingest("notes", REVIEWS.slice(4), mode="append") == 2
        kept = cursor.execute(QUERY.replace("reviews", "notes"))
        assert kept.fetch_arrow_table().to_pydict() == {"r.id": ["r0", "r2", "r4"]}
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
        # the driver sends nothing for a table with no rows
        with pytest.raises(dbapi.ProgrammingError, match="the upload is empty"):
            cursor.adbc_ingest("new", REVIEWS.slice(0, 0), mode="create")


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


def test_an_adbc_client_binds_parameters_and_runs_statements_without_rows(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        chosen = QUERY.replace("ORDER BY", "AND r.id <> ? ORDER BY")
        assert cursor.execute(chosen, ("r0",)).fetchall() == [("r2",), ("r4",)]
        longer = "SELECT r.id FROM reviews r WHERE length(r.body) > $1 AND r.id <> $2"
        assert cursor.execute(longer, (21, "it's")).fetchall() == [("r4",), ("r5",)]
        assert cursor.execute("SELECT ? AS a, ? AS b", (None, 1.5)).fetchall() == [
            (None, 1.5)]
        with pytest.raises(dbapi.ProgrammingError, match="1 parameters, and none"):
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
            query = session.sql(QUERY)
            assert query.collect().to_pydict() == {"r.id": ["r0", "r2", "r4"]}
            assert query.submit().collect() == query.collect()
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

        def cancel(info) -> bytes:
            answer, = client.do_action(
                flight.Action("CancelFlightInfo", _field(1, info.serialize())))
            return answer.body.to_pybytes()

        first = read(running)
        time.sleep(0.5)
        began = time.monotonic()
        # a CancelFlightInfoResult: CANCELLED for the statement that waits its
        # turn, CANCELLING for the one that runs
        assert cancel(waiting) == b"\x08\x01"
        second = read(waiting)
        assert cancel(running) == b"\x08\x02"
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
        assert cancel(running) == b"\x08\x01"


def test_a_ticket_or_a_handle_the_server_did_not_make_names_no_statement(tmp_path):
    with serving(tmp_path) as client:
        forged = _message("TicketStatementQuery", _field(1, b'{"sql": "SELECT 1"}'))
        with pytest.raises(pa.ArrowKeyError, match="names no statement"):
            client.do_get(flight.Ticket(forged)).read_all()
        asked = _command("CommandPreparedStatementQuery", _field(1, b"\x00" * 16))
        with pytest.raises(pa.ArrowKeyError, match="names no prepared statement"):
            client.get_flight_info(asked)
        info = flight.FlightInfo(
            pa.schema([]), asked, [flight.FlightEndpoint(forged, [])])
        with pytest.raises(pa.ArrowKeyError, match="names no statement"):
            list(client.do_action(
                flight.Action("CancelFlightInfo", _field(1, info.serialize()))))
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}


def test_a_client_cannot_guess_the_ticket_of_another_clients_statement(tmp_path):
    asked = _command("CommandStatementQuery", _field(1, b"SELECT 1 AS n"))
    with serving(tmp_path) as client:
        mine = client.get_flight_info(asked).endpoints[0].ticket.ticket[-16:]
        # the next ticket of a server that counts its tickets
        guessed = mine[:8] + (int.from_bytes(mine[8:], "big") + 1).to_bytes(8, "big")
        client.get_flight_info(asked)
        forged = _message("TicketStatementQuery", _field(1, guessed))
        with pytest.raises(pa.ArrowKeyError, match="names no statement"):
            client.do_get(flight.Ticket(forged)).read_all()


def test_a_cancel_of_a_statement_that_already_ran_is_not_cancellable(tmp_path):
    asked = _command("CommandStatementQuery", _field(1, b"CREATE VIEW v AS SELECT 1"))
    with serving(tmp_path) as client:
        info = client.get_flight_info(asked)
        answer, = client.do_action(
            flight.Action("CancelFlightInfo", _field(1, info.serialize())))
        assert answer.body.to_pybytes() == b"\x08\x03"
        assert _rows(client, "SELECT count(*) AS n FROM v") == {"n": [1]}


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
        answer, = client.do_action(
            flight.Action("CancelFlightInfo", _field(1, waiting.serialize())))
        # CANCELLED while it waits its turn, CANCELLING once it runs
        assert answer.body.to_pybytes() in (b"\x08\x01", b"\x08\x02")
        with pytest.raises(pa.ArrowCancelled, match="stopped"):
            second.result()
        assert first.result().to_pydict() == {"r.id": ["r0", "r2", "r4"]}


def test_a_statement_that_changes_rows_runs_once_and_counts_them(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.execute("CREATE TABLE made (a BIGINT, b TEXT)")
        cursor.execute("INSERT INTO made VALUES (1, 'x'), (2, 'y')")
        assert cursor.execute("SELECT count(*) FROM made").fetchall() == [(2,)]
        # the server sends a string view as a plain string
        named = cursor.execute("SELECT b, [b] AS l FROM made").fetch_arrow_table()
        assert named.schema.types == [pa.string(), pa.list_(pa.string())]
        listed = connection.adbc_get_table_schema("made")
        assert listed.types == [pa.int64(), pa.string()]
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
        # a query bound to many rows returns the rows of each
        chosen = cursor.execute(
            "SELECT b FROM made WHERE a = ?", pa.table({"a": [5, 1]}))
        assert chosen.fetchall() == [("v",), ("x",)]
        # a later row may be NULL where the first is not
        nulls = cursor.execute("SELECT ? AS a", pa.table({"a": [1, None, 3]}))
        assert nulls.fetchall() == [(1,), (None,), (3,)]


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
        unread = client.do_get(_ticket(client, many))
        began = time.monotonic()
        assert _rows(client, "SELECT count(*) AS n FROM reviews") == {"n": [6]}
        assert time.monotonic() - began < 10
        with pytest.raises(flight.FlightTimedOutError, match="no client read"):
            unread.read_all()
        # the server ends on SIGTERM while a statement runs and no one reads it
        client.do_get(_ticket(client, many))


def test_a_server_refuses_an_idle_timeout_that_is_not_positive(tmp_path):
    started = subprocess.run(
        [str(SERVER), "--model", "qwen3-4b-fp8", "--device", "h100-sxm",
         "--data", str(tmp_path), "--idle-timeout", "0"],
        capture_output=True, text=True, timeout=60)
    assert started.returncode != 0
    assert "--idle-timeout takes a positive number" in started.stderr


def test_a_runtime_error_and_two_statements_are_the_clients_errors(tmp_path):
    with serving(tmp_path, token="secret") as client:
        lower = flight.FlightCallOptions(headers=[(b"authorization", b"bearer secret")])
        with pytest.raises(pa.ArrowInvalid, match="(?i)cast"):
            asked = _ticket(client, "SELECT CAST('x' AS INT)", lower)
            client.do_get(asked, lower).read_all()
        with pytest.raises(pa.ArrowInvalid, match="one statement"):
            _ticket(client, "SELECT 1; SELECT 2", lower)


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
            with pytest.raises(RuntimeError, match="needs its token"):
                session.sql("SELECT 1")
        found = quail.remote.client.ServerClient(client.endpoint, token="secret")
        assert found.submissions() == []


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
        assert session.get_run(run.id).status().num_rows == 3
        assert session.get_run(run.id).collect().to_pydict() == {
            "r.id": ["r0", "r2", "r4"]}
        assert "ast" in session.get_run(failed.id).status().error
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
        _running(session._remote.client, running.id)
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
            # a driver that keeps polling learns when the query has finished
            cursor.adbc_statement.set_options(**incremental)
            assert len(cursor.adbc_execute_partitions(QUERY)[0]) == 1
            assert cursor.adbc_execute_partitions(QUERY)[0] == []
            assert all(one.state == "succeeded" for one in server.submissions())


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
        assert first.to_pydict() == {"r.id": ["r0"]}
        rest = reader.read_all().to_pydict()["r.id"]
        assert ["r0", *rest] == ["r0", "r2", "r4"]
        # a stream of a query that fails raises its error
        failing = session.sql("SELECT CAST(r.body AS INT) FROM notes r")
        with pytest.raises(pa.ArrowException, match="(?i)cast"):
            failing.execute_stream().read_all()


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


def test_a_timeout_stops_a_query_with_no_ai_call(tmp_path):
    slow = ("SELECT count(*) AS n FROM generate_series(1, 400000000) t(v) "
            "WHERE v % 7 = 3")
    with serving(tmp_path) as client, _server(client) as server:
        status = _finished(server, server.submit(slow, "snowflake", timeout_s=0.2))
    assert status.state == "failed" and "timed out" in status.error
    assert status.finished_at - status.started_at < 1


def test_a_stopped_submission_keeps_its_answers_after_a_restart(tmp_path):
    with (serving(tmp_path, delay=0.5, chunk_tokens=128) as client,
          _server(client) as server):
        status = _finished(server, server.submit(QUERY, "snowflake", timeout_s=1.8))
        assert status.state == "failed" and status.num_answers > 0
    with serving(tmp_path) as client, _server(client) as server:
        assert server.answers(status.id)["next"] == status.num_answers


def test_a_server_starts_beside_the_shared_memory_of_a_killed_process_with_its_pid(
        tmp_path):
    # the server takes the process id of one that died and left its folder behind
    left = "mkdir -p /dev/shm/quail-$$-0/left;"
    with serving(tmp_path, before=left) as client:
        assert _rows(client, QUERY) == {"r.id": ["r0", "r2", "r4"]}


def test_an_ingest_of_a_temporary_table_or_in_a_transaction_keeps_the_shared_table(
        tmp_path):
    mine = pa.table({"id": ["mine"], "body": ["scratch"]})
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        with pytest.raises(dbapi.ProgrammingError, match="no temporary table"):
            cursor.adbc_ingest("reviews", mine, mode="replace", temporary=True)
        asked = _command(
            "CommandStatementIngest", _field(2, b"reviews") + _field(6, b"t1"))
        with pytest.raises(pa.ArrowInvalid, match="no transactions"):
            writer, _ = client.do_put(asked, mine.schema)
            writer.write_table(mine)
            writer.close()
        assert cursor.execute("SELECT count(*) FROM reviews").fetchall() == [(6,)]


def test_an_ingest_into_a_view_is_refused_and_keeps_the_view(tmp_path):
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.execute("CREATE VIEW recent AS SELECT * FROM reviews WHERE id > 'r3'")
        for mode in ("append", "replace"):
            with pytest.raises(dbapi.ProgrammingError, match="recent is a view"):
                cursor.adbc_ingest("recent", REVIEWS.slice(0, 1), mode=mode)
        assert cursor.execute("SELECT count(*) FROM recent").fetchall() == [(2,)]
        catalogs = connection.adbc_get_objects(
            depth="tables", table_name_filter="recent").read_all().to_pylist()
        assert [table["table_type"] for catalog in catalogs
                for schema in catalog["catalog_db_schemas"]
                for table in schema["db_schema_tables"]] == ["VIEW"]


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


def test_a_refused_ingest_create_or_replace_changes_no_table(tmp_path):
    doubled = pa.table([["r9"], ["r9"]], names=["id", "id"])
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        cursor.execute('CREATE TABLE "kept@rows" AS SELECT * FROM reviews')
        for table, sent, mode, refused in [
                ("notes", doubled, "create", "two columns id"),
                ("reviews", doubled, "replace", "two columns id"),
                ("kept@rows", REVIEWS, "replace", "keeps for the inputs")]:
            with pytest.raises(dbapi.ProgrammingError, match=refused):
                cursor.adbc_ingest(table, sent, mode=mode)
        assert cursor.adbc_ingest("notes", REVIEWS, mode="create") == 6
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


def test_an_adbc_client_names_the_id_column_of_an_ingest(tmp_path):
    header = "adbc.flight.sql.rpc.call_header.x-quail-id-column"
    with (serving(tmp_path) as client, _adbc(client, **{header: "id"}) as connection,
          connection.cursor() as cursor):
        cursor.adbc_ingest("notes", REVIEWS, mode="create")
        kept = cursor.execute(QUERY.replace("reviews", "notes")).fetchall()
        assert kept == [("r0",), ("r2",), ("r4",)]
        with pytest.raises(dbapi.ProgrammingError, match="takes no appended rows"):
            cursor.adbc_ingest("notes", REVIEWS, mode="append")
        with pytest.raises(dbapi.ProgrammingError, match="no id column id"):
            cursor.adbc_ingest("other", REVIEWS.select(["body"]), mode="create")


def test_a_union_of_two_integer_types_returns_the_wider_type(tmp_path):
    union = "SELECT CAST(1 AS INT) AS a UNION ALL SELECT CAST(9000000000 AS BIGINT)"
    with (serving(tmp_path) as client, _adbc(client) as connection,
          connection.cursor() as cursor):
        found = cursor.execute(f"{union} ORDER BY a").fetch_arrow_table()
        assert found.schema.types == [pa.int64()]
        assert found.to_pydict() == {"a": [1, 9000000000]}


def test_a_client_error_arrives_with_the_status_of_its_cause(tmp_path):
    def run(sql, command="CommandStatementQuery"):
        asked = _command(command, _field(1, sql.encode()))
        if command == "CommandStatementQuery":
            return _rows(client, sql)
        writer, reader = client.do_put(asked, pa.schema([]))
        writer.done_writing()
        reader.read()
        writer.close()

    with serving(tmp_path) as client:
        # pyarrow names no class for ALREADY_EXISTS
        with pytest.raises(pa.ArrowException, match="already exists error"):
            run("CREATE VIEW reviews AS SELECT 1")
        with pytest.raises(pa.ArrowKeyError, match="doesn't exist"):
            run("DROP TABLE missing")
        with pytest.raises(pa.ArrowInvalid, match="escape_char"):
            run("SELECT 'a%' LIKE 'a!%' ESCAPE '!' AS x")
        with pytest.raises(pa.ArrowInvalid, match="none is bound"):
            run("CREATE VIEW v AS SELECT ? AS a", "CommandStatementUpdate")
        unbound = _command(
            "CommandStatementQuery", _field(1, b"DELETE FROM reviews WHERE id = ?"))
        with pytest.raises(pa.ArrowInvalid, match="none is bound"):
            client.get_flight_info(unbound)
        client.get_flight_info(_command(
            "CommandStatementQuery", _field(1, b"PREPARE p(INT) AS SELECT $1 AS x")))
        assert _rows(client, "EXECUTE p(4)") == {"x": [4]}


def test_a_ticket_read_to_the_end_is_not_cancellable_and_reads_again(tmp_path):
    asked = _command(
        "CommandStatementQuery", _field(1, b"SELECT count(*) AS n FROM reviews"))
    with serving(tmp_path) as client:
        info = client.get_flight_info(asked)
        ticket = info.endpoints[0].ticket
        assert client.do_get(ticket).read_all().to_pydict() == {"n": [6]}
        answer, = client.do_action(
            flight.Action("CancelFlightInfo", _field(1, info.serialize())))
        assert answer.body.to_pybytes() == b"\x08\x03"
        assert client.do_get(ticket).read_all().to_pydict() == {"n": [6]}
