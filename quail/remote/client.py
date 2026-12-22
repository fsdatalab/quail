"""The client side of a remote Session: an ADBC client of Quail Server.

``ServerClient`` runs SQL and uploads tables with the stock Flight SQL
driver, and calls the server's actions over Arrow Flight for what Flight
SQL lacks, such as a submission. ``RemoteQuery`` and
``QueryRun`` are what ``Session.sql`` and ``Session.get_run`` return when
the session has an endpoint.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from urllib.parse import quote

import _quail_native
import pyarrow as pa
import pyarrow.flight as flight

from quail.catalog.providers import ADBC, ODBC, ScanRequest
from quail.common.expressions import CompileError
from quail.execution.result import QueryResult, limited_batches

DEFAULT_WAIT_S = 1.0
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
    """Raised by result() when the query finished without rows."""

    def __init__(self, status: QueryStatus):
        self.status = status
        super().__init__(
            f"query {status.id} {status.state}: {status.error or status.state}")


def _status(body: bytes) -> QueryStatus:
    found = json.loads(body)
    names = {field.name for field in fields(QueryStatus)}
    return QueryStatus(**{name: found[name] for name in names if name in found})


def _message(error: Exception) -> str:
    """Return the server's message, without what the driver adds around it."""
    found = re.match(
        r"(?:\w+: )?\[FlightSQL\] (.*) \(\w+; ", str(error), re.DOTALL)
    return found[1] if found else str(error)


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
        options = {DatabaseOptions.WITH_MAX_MSG_SIZE.value: str(MAX_MESSAGE_BYTES)}
        if roots:
            options[DatabaseOptions.TLS_ROOT_CERTS.value] = roots.decode()
        if token:
            options[DatabaseOptions.AUTHORIZATION_HEADER.value] = f"Bearer {token}"
        self._options = flight.FlightCallOptions(headers=[] if not token else [
            (b"authorization", f"Bearer {token}".encode())])
        with contextlib.ExitStack() as opened:
            self._flight = opened.enter_context(
                flight.FlightClient(endpoint, tls_root_certs=roots))
            self._connection = opened.enter_context(
                dbapi.connect(endpoint, db_kwargs=options, autocommit=True))
            self._opened = opened.pop_all()

    def close(self) -> None:
        """Close the connection."""
        self._opened.close()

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
        """Replace the server's table ``name`` with ``reader``'s rows.

        An empty batch goes first, since the driver sends no table without one.
        """
        catalog, schema, table = _quail_native.table_name(name)
        empty = pa.RecordBatch.from_pylist([], reader.schema)
        rows = pa.RecordBatchReader.from_batches(
            reader.schema, itertools.chain([empty], reader))
        headers = {"id_column": quote(id_col)} if id_col else {}
        with self._cursor(**headers) as cursor:
            cursor.adbc_ingest(table, rows, mode="replace",
                               catalog_name=catalog, db_schema_name=schema)

    def attach(self, name: str, database: ADBC | ODBC) -> None:
        """Have the server open ``database`` and name its tables under ``name``."""
        self._act("attach", {"name": name, "database": asdict(database)})

    def submit(self, sql: str, *, dialect: str | None = None,
               query_id: str | None = None,
               timeout_s: float | None = None) -> QueryStatus:
        """Queue a query; submitting one id twice runs the query once."""
        asked = {"sql": sql, "dialect": dialect, "id": query_id,
                 "timeout_s": timeout_s}
        return _status(self._act("submit", {
            key: value for key, value in asked.items() if value is not None}))

    def status(self, query_id: str, *, after: int | None = None,
               wait_s: float = 0.0) -> QueryStatus:
        """Return a submission's status.

        Args:
            query_id: The submission's id.
            after: A revision. The server answers once the status is
                newer, or after ``wait_s`` seconds at the latest.
            wait_s: The most seconds the server waits, 60 at most.
        """
        if after is None:
            return _status(self._act("status", query_id))
        return _status(self._act("status", {
            "id": query_id, "after": after, "wait_s": wait_s}))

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

    def cancel(self, query_id: str) -> QueryStatus:
        """Stop a submission."""
        return _status(self._act("cancel", query_id))

    def submissions(self) -> list[QueryStatus]:
        """Return every submission the server has."""
        return [_status(json.dumps(found))
                for found in json.loads(self._act("list", ""))]

    def schema(self, sql: str, dialect: str) -> pa.Schema:
        """Return the row schema of a query, which the server plans and does not run.

        Raises:
            CompileError: The SQL does not plan.
        """
        from adbc_driver_manager import AdbcStatusCode

        try:
            with self._cursor(dialect=dialect) as cursor:
                return cursor.adbc_execute_schema(sql)
        except RuntimeError as error:
            if getattr(error.__cause__, "status_code", None) not in (
                    AdbcStatusCode.INVALID_ARGUMENT, AdbcStatusCode.NOT_IMPLEMENTED):
                raise
            raise CompileError(str(error)) from None

    def read(self, sql: str, dialect: str) -> pa.Table:
        """Run a statement and return its rows."""
        with self._cursor(dialect=dialect) as cursor:
            return cursor.execute(sql).fetch_arrow_table()

    def stream(self, sql: str, dialect: str, batch_rows: int,
               limit: int | None) -> pa.RecordBatchReader:
        """Run a query and return its rows as the server produces them."""
        def batches():
            with self._cursor(dialect=dialect) as cursor:
                rows = cursor.execute(sql).fetch_record_batch()
                yield rows.schema
                yield from limited_batches(rows, batch_rows, limit)

        found = batches()
        reader = pa.RecordBatchReader.from_batches(next(found), found)
        return pa.RecordBatchReader.from_stream(reader)

    def _saved(self, *path: str) -> flight.FlightStreamReader:
        asked = flight.FlightDescriptor.for_path("submission", *path)
        info = self._flight.get_flight_info(asked, self._options)
        return self._flight.do_get(info.endpoints[0].ticket, self._options)

    def result_batches(self, query_id: str) -> pa.RecordBatchReader:
        """Return the saved rows of a submission that succeeded."""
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

    def watch(self, wait_s: float = DEFAULT_WAIT_S) -> Iterator[QueryStatus]:
        """Yield the query's status each time it changes, until it finishes.

        Args:
            wait_s: The most seconds between two statuses.
        """
        status = self.status()
        while True:
            yield status
            if status.done:
                return
            status = self._client.status(
                self.id, after=status.revision, wait_s=wait_s)

    def cancel(self) -> QueryStatus:
        """Stop the query."""
        return self._client.cancel(self.id)

    def answers(self, after: int = 0, limit: int = 1000) -> dict:
        """Return the run's answer events, as ``ServerClient.answers`` does."""
        return self._client.answers(self.id, after=after, limit=limit)

    def report(self) -> list[dict]:
        """Return each model region's report, once the query succeeded."""
        return self._client.report(self.id)

    def wait(self, wait_s: float = DEFAULT_WAIT_S) -> QueryStatus:
        """Wait for the query to finish; return its last status."""
        for status in self.watch(wait_s):
            pass
        return status

    def stream_result(self, wait_s: float = DEFAULT_WAIT_S
                      ) -> pa.RecordBatchReader:
        """Wait for the query, then stream its rows.

        Raises:
            QueryFailedError: The query failed or was cancelled.
        """
        status = self.wait(wait_s)
        if status.state != "succeeded":
            raise QueryFailedError(status)
        return self._client.result_batches(self.id)

    def result(self, wait_s: float = DEFAULT_WAIT_S) -> QueryResult:
        """Wait for the query, then return its rows.

        Raises:
            QueryFailedError: The query failed or was cancelled.
        """
        return QueryResult.from_table(self.stream_result(wait_s).read_all())


class RemoteConnection:
    """A remote Session's connection: its tables and queries on one server."""

    def __init__(self, endpoint: str):
        self.client = ServerClient(endpoint)

    def register(self, name: str, provider) -> None:
        """Upload a provider's rows as the server's table ``name``."""
        reader = provider.scan(ScanRequest(columns=provider.columns))
        try:
            self.client.upload(name, reader, provider.id_col)
        finally:
            reader.close()

    def attach(self, name: str, database: ADBC | ODBC) -> None:
        """Attach ``database`` on the server as ``name``."""
        self.client.attach(name, database)

    def close(self) -> None:
        """Close the connection; the server keeps its tables and queries."""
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

    def submit(self, *, query_id: str | None = None,
               timeout_s: float | None = None) -> QueryRun:
        """Queue the query on the server; return its run at once.

        Args:
            query_id: A name for the submission. Submitting the same
                query under one id twice runs it once.
            timeout_s: The most seconds the query may run.
        """
        client = self.session._remote.client
        status = client.submit(self.text, dialect=self.dialect,
                               query_id=query_id, timeout_s=timeout_s)
        return QueryRun(client, status.id)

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
        return QueryResult.from_table(self._read(self.text))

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
        if batch_rows <= 0:
            raise ValueError("batch_rows must be positive")
        if limit is not None and limit < 0:
            raise ValueError("limit must be nonnegative")
        client = self.session._remote.client
        return client.stream(self.text, self.dialect, batch_rows, limit)

    def explain(self, *, verbose: bool = False, analyze: bool = False) -> str:
        """Return the server's plan, then each model region's plan.

        Args:
            verbose: Include each step of the planner.
            analyze: Run the query, and show what each node measured.
        """
        options = "ANALYZE " * analyze + "VERBOSE " * verbose
        explains = self.schema.names == ["plan_type", "plan"]
        plan = self._read(self.text if explains else f"EXPLAIN {options}{self.text}")
        return "\n\n".join(
            f"{row['plan_type']}:\n{row['plan'].rstrip()}" for row in plan.to_pylist())

    def plan(self):
        """A remote query has no local plan; ``explain()`` shows the server's."""
        raise RuntimeError(
            "a remote query is planned on the server; call explain()")
