from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, fields

import pyarrow as pa
import pyarrow.flight as flight

from quail.catalog.providers import ScanRequest
from quail.execution.result import QueryResult, limited_batches

DEFAULT_WAIT_S = 1.0
TOKEN_VARIABLE = "QUAIL_SERVER_TOKEN"
FINISHED_STATES = frozenset({"succeeded", "failed", "cancelled"})


@dataclass(frozen=True)
class QueryStatus:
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
        return self.state in FINISHED_STATES


class QueryFailedError(RuntimeError):
    def __init__(self, status: QueryStatus):
        self.status = status
        super().__init__(
            f"query {status.id} {status.state}: {status.error or status.state}")


def _status(body: bytes) -> QueryStatus:
    found = json.loads(body)
    names = {field.name for field in fields(QueryStatus)}
    return QueryStatus(**{name: found[name] for name in names if name in found})


class ServerClient:
    def __init__(self, endpoint: str, token: str | None = None):
        self.endpoint = endpoint
        self._flight = flight.FlightClient(endpoint)
        token = token if token is not None else os.environ.get(TOKEN_VARIABLE)
        self._options = flight.FlightCallOptions(headers=[] if not token else [
            (b"authorization", f"Bearer {token}".encode())])

    def close(self) -> None:
        self._flight.close()

    def _act(self, name: str, body) -> bytes:
        text = body if isinstance(body, str) else json.dumps(body)
        answer, = self._flight.do_action(
            flight.Action(name, text.encode()), self._options)
        return answer.body.to_pybytes()

    def upload(self, name: str, reader: pa.RecordBatchReader,
               id_col: str) -> None:
        path = (name, id_col) if id_col else (name,)
        descriptor = flight.FlightDescriptor.for_path(*path)
        writer, _ = self._flight.do_put(
            descriptor, reader.schema, self._options)
        try:
            for batch in reader:
                writer.write_batch(batch)
        finally:
            writer.close()

    def submit(self, sql: str, *, dialect: str | None = None,
               query_id: str | None = None,
               timeout_s: float | None = None) -> QueryStatus:
        asked = {"sql": sql, "dialect": dialect, "id": query_id,
                 "timeout_s": timeout_s}
        return _status(self._act("submit", {
            key: value for key, value in asked.items() if value is not None}))

    def status(self, query_id: str, *, after: int | None = None,
               wait_s: float = 0.0) -> QueryStatus:
        if after is None:
            return _status(self._act("status", query_id))
        return _status(self._act("status", {
            "id": query_id, "after": after, "wait_s": wait_s}))

    def answers(self, query_id: str, *, after: int = 0,
                limit: int = 1000) -> dict:
        return json.loads(self._act("answers", {
            "id": query_id, "after": after, "limit": limit}))

    def report(self, query_id: str) -> list[dict]:
        return json.loads(self._act("report", query_id))["regions"]

    def table(self, query_id: str, index: int) -> pa.Table:
        ticket = flight.Ticket(json.dumps({
            "query_id": query_id, "table": index}).encode())
        return self._flight.do_get(ticket, self._options).read_all()

    def cancel(self, query_id: str) -> QueryStatus:
        return _status(self._act("cancel", query_id))

    def submissions(self) -> list[QueryStatus]:
        return [_status(json.dumps(found))
                for found in json.loads(self._act("list", ""))]

    def explain(self, sql: str, dialect: str | None = None) -> str:
        asked = {"sql": sql} if dialect is None else {
            "sql": sql, "dialect": dialect}
        return self._act("explain", asked).decode()

    def result_batches(self, query_id: str) -> pa.RecordBatchReader:
        ticket = flight.Ticket(json.dumps({"query_id": query_id}).encode())
        return self._flight.do_get(ticket, self._options).to_reader()

    def stream_batches(self, query_id: str) -> pa.RecordBatchReader:
        ticket = flight.Ticket(json.dumps({
            "query_id": query_id, "stream": True}).encode())
        return self._flight.do_get(ticket, self._options).to_reader()


class QueryRun:
    def __init__(self, client: ServerClient, query_id: str):
        self._client = client
        self.id = query_id

    def __repr__(self) -> str:
        return f"QueryRun({self.id!r})"

    def status(self) -> QueryStatus:
        return self._client.status(self.id)

    def watch(self, wait_s: float = DEFAULT_WAIT_S) -> Iterator[QueryStatus]:
        status = self.status()
        while True:
            yield status
            if status.done:
                return
            status = self._client.status(
                self.id, after=status.revision, wait_s=wait_s)

    def cancel(self) -> QueryStatus:
        return self._client.cancel(self.id)

    def answers(self, after: int = 0, limit: int = 1000) -> dict:
        return self._client.answers(self.id, after=after, limit=limit)

    def report(self) -> list[dict]:
        return self._client.report(self.id)

    def wait(self, wait_s: float = DEFAULT_WAIT_S) -> QueryStatus:
        for status in self.watch(wait_s):
            pass
        return status

    def stream_result(self, wait_s: float = DEFAULT_WAIT_S
                      ) -> pa.RecordBatchReader:
        status = self.wait(wait_s)
        if status.state != "succeeded":
            raise QueryFailedError(status)
        return self._client.result_batches(self.id)

    def result(self, wait_s: float = DEFAULT_WAIT_S) -> QueryResult:
        return QueryResult.from_table(self.stream_result(wait_s).read_all())


class RemoteConnection:
    def __init__(self, endpoint: str):
        self.client = ServerClient(endpoint)

    def register(self, name: str, provider) -> None:
        reader = provider.scan(ScanRequest(columns=provider.columns))
        try:
            self.client.upload(name, reader, provider.id_col)
        finally:
            reader.close()

    def close(self) -> None:
        self.client.close()

    def run(self, query_id: str) -> QueryRun:
        return QueryRun(self.client, query_id)


class RemoteQuery:
    def __init__(self, session, sql: str, *, dialect: str):
        self.session = session
        self.text = sql
        self.dialect = dialect

    def submit(self, *, query_id: str | None = None,
               timeout_s: float | None = None) -> QueryRun:
        client = self.session._remote.client
        status = client.submit(self.text, dialect=self.dialect,
                               query_id=query_id, timeout_s=timeout_s)
        return QueryRun(client, status.id)

    def run(self, plan=None, *, timeout_s: float | None = None) -> QueryResult:
        if plan is not None:
            raise ValueError("a remote query runs the server's plan")
        return self.submit(timeout_s=timeout_s).result()

    def collect(self, limit: int | None = None,
                batch_rows: int = 65_536) -> pa.Table:
        return self.run().collect(limit=limit, batch_rows=batch_rows)

    def execute_stream(self, batch_rows: int = 65_536, limit: int | None = None,
                       *, timeout_s: float | None = None) -> pa.RecordBatchReader:
        if batch_rows <= 0:
            raise ValueError("batch_rows must be positive")
        if limit is not None and limit < 0:
            raise ValueError("limit must be nonnegative")
        run = self.submit(timeout_s=timeout_s)
        reader = run._client.stream_batches(run.id)

        def batches():
            with contextlib.closing(reader):
                yield from limited_batches(reader, batch_rows, limit)

        return pa.RecordBatchReader.from_batches(reader.schema, batches())

    def explain(self, **_options) -> str:
        return self.session._remote.client.explain(self.text, self.dialect)

    def plan(self):
        raise RuntimeError(
            "a remote query is planned on the server; call explain()")
