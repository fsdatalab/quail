"""Build the connector workload's tables and time its queries.

``queries.json`` holds each table's recipe and each query's SQL. A table
lives in one connector: ``parquet`` (a local file, read as ``<table>``),
``adbc`` (SQLite, read as ``shop.<table>``), or ``iceberg`` (a local REST
catalog, read as ``lake.ops.<table>``).

Row ``i`` of a table holds ``id = i``, one row of each group in
``groups`` (row ``(i // every) % len(rows)``), and ``i % modulus`` for
each column in ``mod``. Each column in ``text`` becomes
``"<label> <i>. <value> <filler sentences>"``, with
``num_filler + i % 4`` filler sentences starting at filler ``i``.
"""

import json
import sqlite3
import statistics
import sys
import tempfile
import time
from contextlib import ExitStack, closing
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

MODEL = "qwen3-4b-fp8"
DEVICE = "h100-sxm"
WORKLOAD = Path(__file__).with_name("queries.json")
TESTS = Path(__file__).resolve().parents[2] / "tests"
STARTUP_SQL = {
    False: "SELECT s.id FROM startup s "
           "WHERE AI.IF(PROMPT('Is the sky blue? {0}', s.body))",
    True: "SELECT s.id, AI.MAP(s.body, 'Repeat the sentence.', 8) AS answer "
          "FROM startup s",
}


def load(path=WORKLOAD) -> dict:
    """Return a workload file's tables and queries."""
    return json.loads(Path(path).read_text())


def writes_answers(sql: str) -> bool:
    """Return whether a query generates text, which needs CUDA graphs."""
    return "AI.MAP" in sql or "AI.EXTRACT" in sql


def build_table(recipe: dict) -> pa.Table:
    """Return the rows a table recipe describes."""
    rows = []
    for index in range(recipe["num_rows"]):
        row = {"id": index}
        for group in recipe.get("groups", []):
            row.update(group["rows"][
                index // group.get("every", 1) % len(group["rows"])])
        for column, modulus in recipe.get("mod", {}).items():
            row[column] = index % modulus
        for column, text in recipe.get("text", {}).items():
            filler = text["filler"]
            num_filler = text["num_filler"] + index % 4
            row[column] = " ".join([
                f"{text['label']} {index}.", row[column],
                *(filler[(index + offset) % len(filler)]
                  for offset in range(num_filler))])
        rows.append(row)
    return pa.Table.from_pylist(rows)


class Sources:
    """The workload's tables, written to Parquet, SQLite, and Iceberg."""

    def __init__(self, tables: dict, tests=TESTS):
        if str(tests) not in sys.path:
            sys.path.insert(0, str(tests))
        from helpers.databases import sqlite_adbc
        from helpers.iceberg import LocalIcebergRestCatalog

        import quail

        self.stack = ExitStack()
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.parquet = {}
        self.attached = {}
        try:
            database = root / "shop.db"
            connection = self.stack.enter_context(
                closing(sqlite3.connect(database, autocommit=True)))
            catalog = self.stack.enter_context(
                closing(LocalIcebergRestCatalog(root / "lake")))
            for name, recipe in tables.items():
                table = build_table(recipe)
                if recipe["connector"] == "parquet":
                    self.parquet[name] = str(root / f"{name}.parquet")
                    pq.write_table(table, self.parquet[name],
                                   row_group_size=recipe.get("file_rows", 1024))
                elif recipe["connector"] == "adbc":
                    _write_sqlite(connection, name, table)
                    self.attached["adbc"] = ("shop", sqlite_adbc(database))
                else:
                    step = recipe.get("file_rows", table.num_rows)
                    stored = catalog.create_simple_table(
                        "ops", name, table.slice(0, step))
                    for offset in range(step, table.num_rows, step):
                        stored.append(table.slice(offset, step))
                    self.attached["iceberg"] = ("lake", quail.Iceberg(
                        uri=catalog.uri, warehouse=catalog.warehouse_uri))
        except BaseException:
            self.close()
            raise

    def attach(self, session, connector: str) -> None:
        """Make one connector's tables readable in a session."""
        if connector == "parquet":
            for name, path in self.parquet.items():
                session.register_parquet(name, path, id_col="id")
        else:
            session.attach(*self.attached[connector])

    def close(self) -> None:
        self.stack.close()


def _write_sqlite(connection, name: str, table: pa.Table) -> None:
    columns = ", ".join(
        f"{field.name} {'INTEGER' if pa.types.is_integer(field.type) else 'TEXT'}"
        for field in table.schema)
    marks = ", ".join("?" * table.num_columns)
    connection.execute("BEGIN")
    connection.execute(f"CREATE TABLE {name} ({columns})")
    connection.executemany(f"INSERT INTO {name} VALUES ({marks})",
                           [tuple(row.values()) for row in table.to_pylist()])
    connection.execute("COMMIT")


def config():
    """Return the one engine configuration every query runs with."""
    import quail

    return quail.EngineConfig(model=MODEL, device=DEVICE)


def start_model(writes: bool = False) -> float:
    """Load the model outside every timed run; return the seconds spent."""
    import quail

    started = time.perf_counter()
    with quail.Session(config()) as session:
        session.register("startup", pa.table(
            {"id": [0, 1], "body": ["The sky is blue.", "Grass is green."]}),
            id_col="id")
        session.sql(STARTUP_SQL[writes]).collect()
    return time.perf_counter() - started


def run(session, sql: str, physical_executor=None):
    """Run one query from SQL text to collected rows.

    Returns:
        The seconds spent, the rows as lists, and the QueryResult.
    """
    started = time.perf_counter()
    result = session.sql(sql).run(physical_executor=physical_executor)
    table = result.collect()
    seconds = time.perf_counter() - started
    return seconds, [list(row.values()) for row in table.to_pylist()], result


def open_session(stack: ExitStack, sources: Sources, connector: str, **options):
    """Open a session on one connector; return it and the attach seconds."""
    import quail

    session = stack.enter_context(quail.Session(config(), **options))
    _ = session.planner
    started = time.perf_counter()
    sources.attach(session, connector)
    return session, time.perf_counter() - started


def ordered(queries: dict) -> list:
    """Return query names, with generating queries last."""
    return sorted(queries, key=lambda name: writes_answers(queries[name]["sql"]))


def measure(workload: dict, names=(), warm_runs: int = 5, tests=TESTS,
            physical_executor=None, **options) -> dict:
    """Time one cold run and several warm runs of each query."""
    queries = {name: query for name, query in workload["queries"].items()
               if not names or name in names}
    measured = {"startup_s": 0.0, "queries": {}}
    started = set()
    with closing(Sources(workload["tables"], tests)) as sources:
        for name in ordered(queries):
            connector, sql = queries[name]["connector"], queries[name]["sql"]
            writes = writes_answers(sql)
            if physical_executor is None and writes not in started:
                measured["startup_s"] += start_model(writes)
                started.add(writes)
            with ExitStack() as stack:
                session, attach_s = open_session(stack, sources, connector,
                                                 **options)
                runs = [run(session, sql, physical_executor)
                        for _ in range(1 + warm_runs)]
            warm = [seconds for seconds, _, _ in runs[1:]]
            measured["queries"][name] = {
                "connector": connector, "attach_s": attach_s,
                "cold_s": runs[0][0], "warm_s": warm,
                "warm_median_s": statistics.median(warm) if warm else None,
                "num_rows": len(runs[0][1]), "rows": runs[0][1]}
            print(f"{name}: cold {runs[0][0]:.3f} s, warm median "
                  f"{measured['queries'][name]['warm_median_s'] or 0:.3f} s, "
                  f"{len(runs[0][1])} rows", flush=True)
    return measured
