"""The client side of a remote Session: an ADBC client of Quail Server.

``ServerClient`` runs SQL and uploads tables with the stock Flight SQL
driver, and calls the server over Arrow Flight for a submitted query's
status, rows, and report.
``RemoteQuery`` and ``QueryRun`` are what ``Session.sql`` and
``Session.get_run`` return when the session has an endpoint.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import re
import uuid
import weakref
from dataclasses import dataclass, fields
from pathlib import Path
from urllib.parse import quote

import _quail_native
import pyarrow as pa
import pyarrow.flight as flight

from quail.catalog.providers import ScanRequest
from quail.common.expressions import CompileError
from quail.execution.result import QueryResult, limited_batches
from quail.explain import plan_sections

TOKEN_VARIABLE = "QUAIL_SERVER_TOKEN"
ROOTS_VARIABLE = "QUAIL_SERVER_CA"
MAX_MESSAGE_BYTES = 1 << 30
FINISHED_STATES = frozenset({"succeeded", "failed", "cancelled"})


@dataclass(frozen=True)
class QueryStatus:
    """The server's saved status of one submitted query.

    Attributes:
        id: The submission's id.
        sql: The query.
        state: "queued", "running", "succeeded", "failed", or "cancelled".
        dialect: The SQL dialect, or None for Snowflake.
        error: Why the query failed or was cancelled.
        timeout_s: The most seconds the query may run.
        submitted_at: Seconds since 1970 when the server took the query.
        started_at: Seconds since 1970 when the query started.
        finished_at: Seconds since 1970 when the query finished.
        num_rows: How many rows the query returned.
        progress: The running model region's progress, while it runs.
        revision: A number that grows each time the status changes.
        plans: Each model region's plan once planned: its ``text`` and
            the planner's ``estimated_seconds``.
        ready: Whether the workers have had the model loaded.
        num_answers: How many answer events the run has given so far.
        tables: The operator port tables saved once the query
            succeeded: each one's ``region``, ``node``, ``port``, and
            ``num_rows``.
    """

    id: str
    sql: str
    state: str
    dialect: str | None = None
    error: str | None = None
    timeout_s: float | None = None
    submitted_at: float | None = None
    started_at: float | None = None
    finished_at: float | None = None
    num_rows: int | None = None
    progress: list | None = None
    revision: int = 0
    plans: tuple = ()
    ready: bool = False
    num_answers: int = 0
    tables: tuple = ()

    @property
    def done(self) -> bool:
        """Return whether the query has finished, whatever its state."""
        return self.state in FINISHED_STATES


class QueryFailedError(RuntimeError):
    """Raised by a run's collect() when the query finished without rows."""

    def __init__(self, status: QueryStatus):
        self.status = status
        super().__init__(
            f"query {status.id} {status.state}: {status.error or status.state}")


def _check_batches(batch_rows: int, limit: int | None) -> None:
    if batch_rows <= 0:
        raise ValueError("batch_rows must be positive")
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative")


def _varint(length: int) -> bytes:
    encoded = bytearray()
    while length > 0x7F:
        encoded.append(length & 0x7F | 0x80)
        length >>= 7
    return bytes(encoded) + bytes([length])


def _field(number: int, body: bytes) -> bytes:
    return bytes([number << 3 | 2]) + _varint(len(body)) + body


def _cancel_request(info: flight.FlightInfo) -> bytes:
    """Encode Flight's CancelFlightInfoRequest, which PyArrow has no class for."""
    return _field(1, info.serialize())


def _query_ticket(sql: str) -> flight.Ticket:
    """Encode a direct query ticket as a protobuf Any with type_url 'query'."""
    return flight.Ticket(_field(1, b"query") + _field(2, sql.encode()))


def _status(body: str | bytes) -> QueryStatus:
    found = json.loads(body)
    names = {field.name for field in fields(QueryStatus)}
    return QueryStatus(**{name: found[name] for name in names if name in found})


def _message(error: Exception) -> str:
    """Return the server's message, without what the driver adds around it."""
    text = str(error)
    found = re.match(
        r"(?:\w+: )?\[FlightSQL\] (.*) \(\w+; ", text, re.DOTALL)
    if found:
        return found[1]
    found = re.match(
        r"Flight returned [^,]+, with message: (.*?)"
        r"(?:\. gRPC client debug context:.*)?$",
        text, re.DOTALL)
    return found[1] if found else text


_COMPILE_PREFIXES = (
    "Error during planning:",
    "SQL error:",
    "Schema error:",
    "Invalid or Unsupported Configuration:",
    "This feature is not implemented:",
    "CompileError:",
)


def _is_compile_error(error: Exception, message: str) -> bool:
    if not isinstance(error, (pa.ArrowInvalid, pa.ArrowNotImplementedError)):
        return False
    return message.startswith(_COMPILE_PREFIXES)


def _raise_flight_error(error: pa.ArrowException, *, compile_invalid: bool = False):
    message = _message(error)
    is_invalid = isinstance(error, (pa.ArrowInvalid, pa.ArrowNotImplementedError))
    if compile_invalid and is_invalid:
        raise CompileError(message) from None
    if _is_compile_error(error, message):
        raise CompileError(message) from None
    raise RuntimeError(message) from error


class ServerClient:
    """The SQL and the actions of one Quail Server.

    Args:
        endpoint: The server's address, such as ``grpc://127.0.0.1:50051``,
            or ``grpc+tls://`` for a server with a certificate.
        token: The server's token; ``QUAIL_SERVER_TOKEN`` when omitted.

    ``QUAIL_SERVER_CA`` names a PEM file of the certificates to trust, for a
    server whose certificate the system does not trust.
    """

    def __init__(self, endpoint: str, token: str | None = None):
        from adbc_driver_flightsql import DatabaseOptions, dbapi

        self.endpoint = endpoint
        roots = os.environ.get(ROOTS_VARIABLE)
        roots = Path(roots).read_bytes() if roots else None
        token = token if token is not None else os.environ.get(TOKEN_VARIABLE)
        self._session_id = uuid.uuid4().hex
        session = f"{DatabaseOptions.RPC_CALL_HEADER_PREFIX.value}x-quail-session"
        options = {DatabaseOptions.WITH_MAX_MSG_SIZE.value: str(MAX_MESSAGE_BYTES),
                   session: self._session_id}
        if roots:
            options[DatabaseOptions.TLS_ROOT_CERTS.value] = roots.decode()
        if token:
            options[DatabaseOptions.AUTHORIZATION_HEADER.value] = f"Bearer {token}"
        self._base_headers = [(b"x-quail-session", self._session_id.encode())]
        if token:
            self._base_headers.append((b"authorization", f"Bearer {token}".encode()))
        self._options = flight.FlightCallOptions(headers=self._base_headers)
        with contextlib.ExitStack() as opened:
            self._flight = opened.enter_context(
                flight.FlightClient(endpoint, tls_root_certs=roots))
            self._connection = opened.enter_context(
                dbapi.connect(endpoint, db_kwargs=options, autocommit=True))
            opened.callback(self._close_session, self._flight, self._options)
            self._close = weakref.finalize(self, opened.pop_all().close)

    @staticmethod
    def _close_session(client: flight.FlightClient,
                       options: flight.FlightCallOptions) -> None:
        with contextlib.suppress(pa.ArrowException):
            list(client.do_action(flight.Action("CloseSession", b""), options))

    def _call_options(self, **headers: str) -> flight.FlightCallOptions:
        if not headers:
            return self._options
        extra = [(f"x-quail-{name.replace('_', '-')}".encode(), value.encode())
                 for name, value in headers.items()]
        return flight.FlightCallOptions(headers=[*self._base_headers, *extra])

    def close(self) -> None:
        """Close the connection; the server drops the tables it uploaded."""
        self._close()

    @contextlib.contextmanager
    def _cursor(self, **headers: str):
        """Open a cursor whose calls carry ``headers``.

        Raises:
            RuntimeError: The statement or the upload failed.
        """
        from adbc_driver_flightsql import DatabaseOptions
        from adbc_driver_manager import dbapi

        try:
            with self._connection.cursor() as cursor:
                cursor.adbc_statement.set_options(**{
                    f"{DatabaseOptions.RPC_CALL_HEADER_PREFIX.value}x-quail-"
                    f"{name.replace('_', '-')}": value
                    for name, value in headers.items()})
                yield cursor
        except (dbapi.Error, pa.ArrowException) as error:
            raise RuntimeError(_message(error)) from error

    def _act(self, name: str, body) -> bytes:
        text = body if isinstance(body, str) else json.dumps(body)
        answer, = self._flight.do_action(
            flight.Action(name, text.encode()), self._options)
        return answer.body.to_pybytes()

    def upload(self, name: str, reader: pa.RecordBatchReader,
               id_col: str) -> None:
        """Upload ``reader``'s rows as this connection's table ``name``.

        An empty batch goes first, since the driver sends no table without one.
        """
        catalog, schema, table = _quail_native.table_name(name)
        empty = pa.RecordBatch.from_pylist([], reader.schema)
        rows = pa.RecordBatchReader.from_batches(
            reader.schema, itertools.chain([empty], reader))
        headers = {"id_column": quote(id_col)} if id_col else {}
        with self._cursor(**headers) as cursor:
            cursor.adbc_ingest(table, rows, mode="replace", temporary=True,
                               catalog_name=catalog, db_schema_name=schema)

    def submit(self, sql: str, dialect: str,
               timeout_s: float | None = None) -> str:
        """Queue a query; return the id the server gives it."""
        from adbc_driver_manager import StatementOptions

        headers = {} if timeout_s is None else {"timeout_s": str(timeout_s)}
        with self._cursor(dialect=dialect, **headers) as cursor:
            statement = cursor.adbc_statement
            statement.set_options(
                **{StatementOptions.INCREMENTAL.value: "true"})
            statement.set_sql_query(sql)
            (saved,), _, _ = statement.execute_partitions()
        _, query_id = flight.FlightInfo.deserialize(saved).descriptor.path
        return query_id.decode()

    def _info(self, *path: str) -> flight.FlightInfo:
        asked = flight.FlightDescriptor.for_path("submission", *path)
        return self._flight.get_flight_info(asked, self._options)

    def status(self, query_id: str) -> QueryStatus:
        """Return a submission's status now."""
        return _status(self._info(query_id).app_metadata)

    def answers(self, query_id: str, *, after: int = 0,
                limit: int = 1000) -> dict:
        """Return a run's answer events from the one numbered ``after`` on.

        Returns:
            ``answers``, the events as the engine reported them, and
            ``next``, the number to pass as ``after`` for the events
            that follow.
        """
        return json.loads(self._act("answers", {
            "id": query_id, "after": after, "limit": limit}))

    def report(self, query_id: str) -> list[dict]:
        """Return each model region's report of a query that succeeded."""
        return json.loads(self._act("report", query_id))["regions"]

    def table(self, query_id: str, index: int) -> pa.Table:
        """Return the operator port table a status lists at ``index``."""
        return self._saved(query_id, str(index)).read_all()

    def cancel(self, query_id: str) -> None:
        """Stop a submission."""
        asked = _cancel_request(self._info(query_id))
        list(self._flight.do_action(
            flight.Action("CancelFlightInfo", asked), self._options))

    def submissions(self) -> list[QueryStatus]:
        """Return every submission the server has."""
        return [_status(json.dumps(found))
                for found in json.loads(self._act("list", ""))]

    def schema(self, sql: str, dialect: str) -> pa.Schema:
        """Return the row schema of a query, which the server plans and does not run.

        Raises:
            CompileError: The SQL does not plan.
        """
        descriptor = flight.FlightDescriptor.for_path("query", sql)
        try:
            return self._flight.get_schema(
                descriptor, self._call_options(dialect=dialect)).schema
        except pa.ArrowException as error:
            _raise_flight_error(error, compile_invalid=True)

    def read(self, sql: str, dialect: str) -> pa.Table:
        """Run a statement in one Flight RPC and return its rows."""
        try:
            return self._flight.do_get(
                _query_ticket(sql), self._call_options(dialect=dialect)).read_all()
        except pa.ArrowException as error:
            _raise_flight_error(error)

    def stream(self, sql: str, dialect: str, batch_rows: int,
               limit: int | None) -> pa.RecordBatchReader:
        """Run a query in one Flight RPC and stream its rows as produced."""
        try:
            flight_reader = self._flight.do_get(
                _query_ticket(sql), self._call_options(dialect=dialect))
            rows = flight_reader.to_reader()
        except pa.ArrowException as error:
            _raise_flight_error(error)

        def batches():
            finished = False
            try:
                yield from limited_batches(rows, batch_rows, limit)
                finished = True
            finally:
                if not finished:
                    flight_reader.cancel()

        reader = pa.RecordBatchReader.from_batches(rows.schema, batches())
        return pa.RecordBatchReader.from_stream(reader)

    def _saved(self, *path: str) -> flight.FlightStreamReader:
        ticket = self._info(*path).endpoints[0].ticket
        return self._flight.do_get(ticket, self._options)

    def result_batches(self, query_id: str) -> pa.RecordBatchReader:
        """Wait for a submission to finish, then return its saved rows."""
        return self._saved(query_id).to_reader()


class QueryRun:
    """One query the server took: its status, and its rows once it succeeds."""

    def __init__(self, client: ServerClient, query_id: str):
        self._client = client
        self.id = query_id

    def __repr__(self) -> str:
        return f"QueryRun({self.id!r})"

    def status(self) -> QueryStatus:
        """Return the query's status now."""
        return self._client.status(self.id)

    def cancel(self) -> QueryStatus:
        """Stop the query; return its status."""
        self._client.cancel(self.id)
        return self.status()

    def answers(self, after: int = 0, limit: int = 1000) -> dict:
        """Return the run's answer events, as ``ServerClient.answers`` does."""
        return self._client.answers(self.id, after=after, limit=limit)

    def report(self) -> list[dict]:
        """Return each model region's report, once the query succeeded."""
        return self._client.report(self.id)

    def execute_stream(self, batch_rows: int = 65_536,
                       limit: int | None = None) -> pa.RecordBatchReader:
        """Wait for the query, then stream its rows.

        Args:
            batch_rows: The most rows of each batch.
            limit: The most rows to return, or None for every row.

        Raises:
            QueryFailedError: The query failed or was cancelled.
            ValueError: ``batch_rows`` is not positive, or ``limit`` is
                negative.
        """
        _check_batches(batch_rows, limit)
        try:
            rows = self._client.result_batches(self.id)
        except pa.ArrowException:
            status = self.status()
            if status.state not in ("failed", "cancelled"):
                raise
            raise QueryFailedError(status) from None
        return pa.RecordBatchReader.from_batches(
            rows.schema, limited_batches(rows, batch_rows, limit))

    def collect(self, limit: int | None = None,
                batch_rows: int = 65_536) -> pa.Table:
        """Wait for the query, then return its rows, as ``execute_stream`` does."""
        return self.execute_stream(batch_rows, limit).read_all()


class RemoteConnection:
    """A remote Session's connection: its tables and queries on one server."""

    def __init__(self, endpoint: str):
        self.client = ServerClient(endpoint)

    def register(self, name: str, provider) -> None:
        """Upload a provider's rows as this session's table ``name``."""
        reader = provider.scan(ScanRequest(columns=provider.columns))
        try:
            self.client.upload(name, reader, provider.id_col)
        finally:
            reader.close()

    def close(self) -> None:
        """Close the connection; the server keeps the queries it submitted."""
        self.client.close()

    def run(self, query_id: str) -> QueryRun:
        """Return the run of a query the server already has."""
        return QueryRun(self.client, query_id)


class RemoteQuery:
    """A SQL query that Quail Server plans and runs."""

    def __init__(self, session, sql: str, *, dialect: str):
        self.session = session
        self.text = sql
        self.dialect = dialect
        self._schema = None

    @property
    def schema(self) -> pa.Schema:
        """The names and types of the columns the query returns; no model runs.

        Raises:
            CompileError: The SQL does not plan.
        """
        if self._schema is None:
            client = self.session._remote.client
            self._schema = client.schema(self.text, self.dialect)
        return self._schema

    def submit(self, *, timeout_s: float | None = None) -> QueryRun:
        """Queue the query on the server; return its run at once.

        Args:
            timeout_s: The most seconds the query may run.
        """
        client = self.session._remote.client
        return QueryRun(client, client.submit(self.text, self.dialect, timeout_s))

    def _read(self, sql: str) -> pa.Table:
        return self.session._remote.client.read(sql, self.dialect)

    def run(self, plan=None) -> QueryResult:
        """Run the query on the server and return its rows.

        Raises:
            ValueError: ``plan`` is given; the server plans its queries.
            RuntimeError: The query failed.
        """
        if plan is not None:
            raise ValueError("a remote query runs the server's plan")
        table = self._read(self.text)
        self._schema = table.schema
        return QueryResult.from_table(table)

    def collect(self, limit: int | None = None,
                batch_rows: int = 65_536) -> pa.Table:
        """Run the query and return its rows."""
        return self.run().collect(limit=limit, batch_rows=batch_rows)

    def execute_stream(self, batch_rows: int = 65_536,
                       limit: int | None = None) -> pa.RecordBatchReader:
        """Run the query and stream its rows as the server produces them.

        The rows an AI filter keeps arrive while the model still answers
        about the others; an aggregate or a sort above a model region
        holds its rows until the region ends.

        Args:
            batch_rows: The most rows of each batch.
            limit: The most rows to return, or None for every row.

        Returns:
            A reader to exhaust or close. Closing it early stops the query.

        Raises:
            ValueError: ``batch_rows`` is not positive, or ``limit`` is
                negative.
        """
        _check_batches(batch_rows, limit)
        client = self.session._remote.client
        return client.stream(self.text, self.dialect, batch_rows, limit)

    def explain(self, *, verbose: bool = False, analyze: bool = False) -> str:
        """Return the server's plan, then each model region's plan.

        Args:
            verbose: Include each step of the planner.
            analyze: Run the query, and show what each node measured.
        """
        options = "ANALYZE " * analyze + "VERBOSE " * verbose
        explains = _quail_native.is_explain(self.text, self.dialect)
        plan = self._read(self.text if explains else f"EXPLAIN {options}{self.text}")
        return plan_sections(zip(*(column.to_pylist() for column in plan.columns)))

    def plan(self):
        """A remote query has no local plan; ``explain()`` shows the server's."""
        raise RuntimeError(
            "a remote query is planned on the server; call explain()")
