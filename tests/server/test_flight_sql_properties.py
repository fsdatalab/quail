"""Properties of Quail Server's Flight SQL statements, over generated inputs.

Each test states a rule that holds for every input, and Hypothesis looks
for an input that breaks it: a bound value comes back unchanged, binding
changes nothing else in a statement, a bound value acts as the literal in
its place, a query's schema is the schema of its rows, a DELETE or an UPDATE
changes the rows a SELECT with its WHERE returns, a ticket reads the rows of
its statement once, unless a client cancels it, and a table holds the rows
of every upload and INSERT that succeeded, as each view of the table does.
"""

import datetime
import math

import pyarrow as pa
import pyarrow.flight as flight
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, invariant, rule
from server.test_flight_server import (
    REVIEWS,
    _adbc,
    _cancel,
    _command,
    _field,
    _statement,
    serving,
)

pytestmark = pytest.mark.skipif(
    not __import__("server.test_flight_server").test_flight_server.SERVER.exists(),
    reason="quail-server is not installed; run tools/build.sh")

SETTINGS = settings(max_examples=100, deadline=None)
TEXTS = st.text(max_size=40)
VALUES = st.one_of(
    st.none(), st.booleans(), TEXTS, st.binary(max_size=40),
    st.integers(min_value=-2**63, max_value=2**63 - 1),
    st.floats(allow_nan=True, allow_infinity=True),
    st.dates(), st.datetimes(min_value=datetime.datetime(1700, 1, 1),
                             max_value=datetime.datetime(2200, 1, 1)))


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """A Flight client of one server, for a module's examples."""
    with serving(tmp_path_factory.mktemp("data")) as found:
        yield found


@pytest.fixture(scope="module")
def cursor(client):
    """A cursor of one ADBC connection to the module's server."""
    with _adbc(client) as connection, connection.cursor() as found:
        yield found


def _same(found, value) -> bool:
    if isinstance(value, float) and math.isnan(value):
        return isinstance(found, float) and math.isnan(found)
    return found == value and type(found) is type(value)


@SETTINGS
@given(values=st.lists(VALUES, min_size=1, max_size=4))
def test_a_bound_value_comes_back_unchanged(cursor, values):
    columns = ", ".join(f"? AS c{index}" for index in range(len(values)))
    found, = cursor.execute(f"SELECT {columns}", tuple(values)).fetchall()
    assert all(_same(*pair) for pair in zip(found, values)), (found, values)


@SETTINGS
@given(text=TEXTS)
def test_a_bound_text_is_a_value_and_never_sql(cursor, text):
    counted = cursor.execute(
        "SELECT count(*) FROM reviews r WHERE r.id = ? OR r.body = ?", (text, text))
    rows = REVIEWS.to_pylist()
    assert counted.fetchall() == [
        (sum(text in (row["id"], row["body"]) for row in rows),)]


# the SQL parser refuses a statement whose text holds a NUL character
@SETTINGS
@given(literal=TEXTS.filter(lambda text: "\x00" not in text), value=VALUES)
def test_binding_changes_nothing_else_in_a_statement(cursor, literal, value):
    quoted = "'" + literal.replace("\\", "\\\\").replace("'", "''") + "'"
    alone, = cursor.execute(f"SELECT {quoted} AS s").fetchall()
    bound, = cursor.execute(f"SELECT {quoted} AS s, ? AS v", (value,)).fetchall()
    assert bound[0] == alone[0] and _same(bound[1], value)


@SETTINGS
@given(first=VALUES, second=VALUES)
def test_a_numbered_parameter_takes_the_value_of_its_number(cursor, first, second):
    found, = cursor.execute(
        "SELECT $2 AS b, $1 AS a, $2 AS c", (first, second)).fetchall()
    assert all(_same(*pair) for pair in zip(found, (second, first, second)))


NUMBERS = st.one_of(st.integers(-10**6, 10**6),
                    st.floats(-1e6, 1e6).map(lambda value: round(value, 3)))


@SETTINGS
@given(value=NUMBERS, other=st.integers(-10**6, 10**6))
def test_a_bound_number_compares_as_the_literal_in_its_place(cursor, value, other):
    compared = "SELECT {0} < {1} AS less, {0} = {1} AS same, {0} + {1} AS added"
    literal, = cursor.execute(compared.format(repr(value), other)).fetchall()
    bound, = cursor.execute(compared.format("$1", other), (value,)).fetchall()
    assert bound == literal == (value < other, value == other, value + other)


@SETTINGS
@given(number=NUMBERS, text=TEXTS.filter(lambda text: "\x00" not in text))
def test_an_inserted_value_is_stored_as_the_literal_in_its_place(cursor, number, text):
    quoted = "'" + text.replace("\\", "\\\\").replace("'", "''") + "'"
    cursor.execute("CREATE OR REPLACE TABLE stored (n BIGINT, x DOUBLE, t TEXT)")
    cursor.execute(f"INSERT INTO stored VALUES ({number!r}, {number!r}, {quoted})")
    cursor.execute("INSERT INTO stored VALUES (?, ?, ?)", (number, number, text))
    literal, bound = cursor.execute("SELECT n, x, t FROM stored").fetchall()
    assert bound == literal


COLUMNS = {"i": pa.int32(), "b": pa.int64(), "d": pa.float64(), "s": pa.string(),
           "k": pa.int32()}
VALUE = st.sampled_from(["i", "b", "d", "s", "k", "1", "2.5", "NULL", "'x'", "i + b",
                         "(SELECT max(i) FROM typed WHERE i > 5)", "nullif(k, 1)"])
SELECTS = st.one_of(
    VALUE.map(lambda value: f"SELECT {value} AS a FROM typed"),
    st.tuples(VALUE, VALUE).map(lambda pair: (
        "SELECT CASE WHEN k = 1 THEN {} ELSE {} END AS a FROM typed".format(*pair))),
    st.tuples(VALUE, VALUE).map(
        lambda pair: "SELECT coalesce({}, {}) AS a FROM typed".format(*pair)),
    VALUE.map(lambda value: f"SELECT {value} AS a FROM typed WHERE k > 9"),
    VALUE.map(lambda value: f"SELECT max({value}) AS a FROM typed GROUP BY k"))
QUERIES = st.one_of(
    SELECTS,
    st.tuples(SELECTS, st.sampled_from(["UNION ALL", "UNION", "EXCEPT"]), SELECTS).map(
        " ".join),
    st.tuples(VALUE, SELECTS).map(
        lambda pair: "SELECT {}, a FROM typed LEFT JOIN ({}) u ON k = 0".format(*pair)))


@pytest.fixture(scope="module")
def typed(cursor):
    """A plain DataFusion session with the table `typed`, which the server has too."""
    import datafusion

    create = "CREATE TABLE typed (i INT, b BIGINT, d DOUBLE, s VARCHAR, k INT NOT NULL)"
    insert = ("INSERT INTO typed VALUES (1, 10000000000, 1.5, 'one', 1), "
              "(NULL, 2, NULL, NULL, 2)")
    plain = datafusion.SessionContext()
    for statement in (create, insert):
        cursor.execute(statement)
        plain.sql(statement).collect()
    return plain


def _plain(kind: pa.DataType) -> pa.DataType:
    return {pa.string_view(): pa.string()}.get(kind, kind)


@SETTINGS
@given(sql=QUERIES)
def test_a_query_reports_the_schema_of_its_rows_as_datafusion_types_them(
        client, typed, sql):
    try:
        expected = typed.sql(sql).collect()
    except Exception:  # noqa: BLE001
        with pytest.raises(pa.ArrowException):
            info = client.get_flight_info(_statement(sql))
            client.do_get(info.endpoints[0].ticket).read_all()
        return
    info = client.get_flight_info(_statement(sql))
    read = client.do_get(info.endpoints[0].ticket).read_all()
    assert read.schema == info.schema == client.get_schema(_statement(sql)).schema
    # plain DataFusion types its rows; with no row it shows the plan's first guess
    for batch in expected[:1]:
        assert [(field.type, field.nullable) for field in read.schema] == [
            (_plain(field.type), field.nullable) for field in batch.schema]
    rows = [repr(list(row.values())) for batch in expected for row in batch.to_pylist()]
    assert sorted(repr(list(row.values())) for row in read.to_pylist()) == sorted(rows)


MADE = [(1, 10, 1.5, "a"), (2, 20, None, "b"), (3, None, 3.5, "abc"),
        (4, 40, 4.5, None), (5, None, None, None), (6, 60, -1.0, "A"),
        (7, 10, 0.0, ""), (8, 20, 2.5, "b")]
INTS = st.integers(-2, 70)
OPERATORS = st.sampled_from(["=", "<>", "<", "<=", ">", ">="])
NUMERIC = st.sampled_from([
    "id", "n", "x", "id + n", "n % 3", "length(body)", "coalesce(n, 0)", "id * 10",
    "abs(x)", "n / 10", "CAST(x AS BIGINT)", "nullif(n, 20)"])
TEXT = st.sampled_from([
    "body", "upper(body)", "lower(body)", "body || 'x'", "CAST(id AS TEXT)",
    "coalesce(body, 'none')", "substr(body, 1, 1)"])
WORDS = st.sampled_from(["'a'", "'b'", "'A'", "''", "'abc'", "'none'", "'1'", "NULL"])
ATOMS = st.one_of(
    st.tuples(NUMERIC, OPERATORS, INTS).map(lambda parts: "{} {} {}".format(*parts)),
    st.tuples(NUMERIC, OPERATORS, NUMERIC).map(lambda parts: "{} {} {}".format(*parts)),
    st.tuples(TEXT, OPERATORS, WORDS).map(lambda parts: "{} {} {}".format(*parts)),
    # a WHERE that repeats an expression
    st.tuples(NUMERIC, INTS, INTS).map(
        lambda parts: "({0} > {1} AND {0} < {2})".format(*parts)),
    st.tuples(TEXT, WORDS, WORDS).map(
        lambda parts: "({0} = {1} OR {0} = {2})".format(*parts)),
    st.tuples(NUMERIC, st.sampled_from(["IS NULL", "IS NOT NULL"])).map(" ".join),
    st.tuples(TEXT, st.sampled_from([
        "IS NULL", "IS NOT NULL", "LIKE 'a%'", "NOT LIKE '%b'",
        "ILIKE 'A%'"])).map(" ".join),
    st.tuples(NUMERIC, st.sampled_from(["IN", "NOT IN"]), st.lists(
        st.one_of(INTS.map(str), st.just("NULL")), min_size=1, max_size=4)).map(
            lambda parts: f"{parts[0]} {parts[1]} ({', '.join(parts[2])})"),
    st.tuples(NUMERIC, INTS, INTS).map(
        lambda parts: "{} BETWEEN {} AND {}".format(*parts)),
    st.tuples(NUMERIC, INTS).map(lambda parts: "{} IS DISTINCT FROM {}".format(*parts)),
    st.sampled_from(["true", "false", "NULL", "1 = 0", "id = id", "n = n",
                     "CASE WHEN n > 15 THEN true ELSE id = 1 END",
                     "(n > 15) IS NOT TRUE", "(body = 'b') IS UNKNOWN"]))
PREDICATES = st.recursive(ATOMS, lambda inner: st.one_of(
    st.tuples(inner, st.sampled_from(["AND", "OR"]), inner).map(
        lambda parts: "({} {} {})".format(*parts)),
    inner.map(lambda predicate: f"NOT ({predicate})")), max_leaves=4)
ASSIGNED = st.lists(st.one_of(
    st.tuples(st.just("n"), st.one_of(NUMERIC, INTS.map(str), st.just("NULL"))),
    st.tuples(st.just("body"), st.one_of(TEXT, WORDS)),
    st.tuples(st.just("x"), st.one_of(NUMERIC, st.just("1.25")))),
    min_size=1, max_size=2, unique_by=lambda assigned: assigned[0])
KINDS = {"n": "BIGINT", "x": "DOUBLE", "body": "TEXT"}


@SETTINGS
@given(predicate=PREDICATES, assigned=ASSIGNED, alias=st.booleans())
def test_a_delete_or_an_update_changes_the_rows_a_select_with_its_where_returns(
        cursor, predicate, assigned, alias):
    def fill():
        cursor.execute(
            "CREATE OR REPLACE TABLE made (id BIGINT, n BIGINT, x DOUBLE, body TEXT)")
        cursor.adbc_ingest("made", pa.table(
            [pa.array(column) for column in zip(*MADE)],
            schema=pa.schema({"id": pa.int64(), "n": pa.int64(), "x": pa.float64(),
                              "body": pa.string()})), mode="append")

    def held() -> list:
        return cursor.execute("SELECT id, n, x, body FROM made ORDER BY id").fetchall()

    def changed(sql) -> int:
        cursor.executemany(sql, [()])
        return cursor.rowcount

    fill()
    columns = {name: name for name in ("id", "n", "x", "body")}
    for column, value in assigned:
        columns[column] = (
            f"CASE WHEN ({predicate}) THEN CAST({value} AS {KINDS[column]}) "
            f"ELSE {column} END")
    try:
        kept = {row[0] for row in cursor.execute(
            f"SELECT id FROM made WHERE {predicate}").fetchall()}
        changed_rows = "SELECT {id}, {n}, {x}, {body} FROM made ORDER BY id"
        updated = cursor.execute(changed_rows.format(**columns)).fetchall()
    except Exception:  # noqa: BLE001
        return
    # an UPDATE may name its table by an alias, and test the alias in its WHERE
    table, where = ("made m", f"({predicate}) AND m.id IS NOT NULL") if alias else (
        "made", predicate)
    sets = ", ".join(f"{column} = {value}" for column, value in assigned)
    assert changed(f"UPDATE {table} SET {sets} WHERE {where}") == len(kept)
    assert held() == updated
    fill()
    assert changed(f"DELETE FROM made WHERE {predicate}") == len(kept)
    assert held() == [row for row in MADE if row[0] not in kept]


STATEMENTS = st.integers(0, 10**6)
SLOW = "SELECT count(*) AS n FROM generate_series(1, 100000000000)"


class Tickets(RuleBasedStateMachine):
    """Tickets of Flight SQL statements, against what each read should return."""

    client = None
    tickets = Bundle("tickets")

    def __init__(self):
        super().__init__()
        self.unread = set()
        self.cancelled = set()

    @rule(target=tickets, number=STATEMENTS)
    def execute(self, number):
        asked = _command("CommandStatementQuery", _field(
            1, f"SELECT {number} AS n".encode()))
        info = self.client.get_flight_info(asked)
        self.unread.add(info.serialize())
        return number, info

    @rule(ticket=tickets)
    def read(self, ticket):
        number, info = ticket
        def rows() -> dict:
            read = self.client.do_get(info.endpoints[0].ticket)
            return read.to_reader().read_all().to_pydict()

        held = info.serialize()
        if held in self.cancelled:
            with pytest.raises(pa.ArrowCancelled):
                rows()
        elif held in self.unread:
            assert rows() == {"n": [number]}
        else:
            # a ticket reads once
            with pytest.raises(pa.ArrowKeyError):
                rows()
        self.unread.discard(held)
        self.cancelled.discard(held)

    @rule(ticket=tickets)
    def cancel(self, ticket):
        _, info = ticket
        held = info.serialize()
        if held in self.unread or held in self.cancelled:
            assert _cancel(self.client, info) == b"\x08\x01"
            self.unread.discard(held)
            self.cancelled.add(held)
        else:
            # the server forgets a ticket once a client read it
            with pytest.raises(pa.ArrowKeyError):
                _cancel(self.client, info)

    @rule(target=tickets)
    def cancel_a_statement_that_runs(self):
        info = self.client.get_flight_info(_statement(SLOW))
        # do_get returns with the schema, which the statement sends once it runs
        reader = self.client.do_get(info.endpoints[0].ticket).to_reader()
        assert _cancel(self.client, info) == b"\x08\x02"
        with pytest.raises(pa.ArrowCancelled):
            reader.read_all()
        return None, info


def test_a_ticket_reads_its_statement_once_unless_a_client_cancels_it(client):
    Tickets.client = client
    machine = Tickets.TestCase
    machine.settings = settings(max_examples=25, stateful_step_count=20, deadline=None)
    machine().runTest()


def test_a_cancel_stops_a_running_statement_and_later_tickets_read_their_rows(client):
    Tickets.client = client
    machine = Tickets()
    before = machine.execute(7)
    stopped = machine.cancel_a_statement_that_runs()
    machine.read(stopped)
    machine.read(before)
    machine.read(before)
    machine.read(machine.execute(8))
    machine.cancel(stopped)
    unread = machine.execute(9)
    machine.cancel(unread)
    machine.read(unread)
    machine.teardown()


# the driver sends nothing for a table with no rows, so each upload has a row
ROWS = st.lists(st.tuples(st.integers(-2**31, 2**31 - 1), TEXTS),
                min_size=1, max_size=5)
TABLES = st.sampled_from(["a", "b", "c"])


AI_ROWS = ("SELECT id FROM {} WHERE AI_FILTER(PROMPT('q1: {{0}}', body))")


class Rows:
    """The rows one table provider holds, which each view of the table reads."""

    def __init__(self, rows, columns=("id", "body"), keyed=False):
        self.rows = list(rows)
        self.columns = columns
        self.keyed = keyed

    def takes(self, rows) -> list:
        """The rows of `rows` before the first id the table holds or took."""
        taken = []
        for row in rows:
            if self.keyed and row[0] in {held[0] for held in self.rows + taken}:
                break
            taken.append(row)
        return taken


class Uploads(RuleBasedStateMachine):
    """Uploads, writes, and views, against the rows each table and view should hold."""

    client = None
    cursor = None
    runs = 0

    def __init__(self):
        super().__init__()
        Uploads.runs += 1
        self.prefix = f"run{Uploads.runs}_"
        self.tables = {}
        self.views = {}

    @staticmethod
    def _table(rows, columns=("id", "body")) -> pa.Table:
        return pa.table({columns[0]: pa.array([row[0] for row in rows], pa.int64()),
                         columns[1]: pa.array([row[1] for row in rows], pa.string())})

    def _ingest(self, name, rows, mode, columns=("id", "body")):
        return self.cursor.adbc_ingest(
            self.prefix + name, self._table(rows, columns), mode=mode)

    @rule(name=TABLES, rows=ROWS)
    def create(self, name, rows):
        if name in self.tables:
            with pytest.raises(Exception, match="already exists"):
                self._ingest(name, rows, "create")
        else:
            assert self._ingest(name, rows, "create") == len(rows)
            self.tables[name] = Rows(rows)

    @rule(name=TABLES)
    def create_with_sql(self, name):
        create = f"CREATE TABLE {self.prefix + name} (id BIGINT, body TEXT)"
        if name in self.tables:
            with pytest.raises(Exception, match="already exists"):
                self.cursor.execute(create)
        else:
            self.cursor.execute(create)
            self.tables[name] = Rows([])

    @rule(name=TABLES, rows=ROWS)
    def upload_with_an_id_column(self, name, rows):
        table = self._table(rows)
        descriptor = flight.FlightDescriptor.for_path(self.prefix + name, "id")
        writer, _ = self.client.do_put(descriptor, table.schema)
        writer.write_table(table)
        held = self.tables.get(name)
        if len({row[0] for row in rows}) < len(rows):
            with pytest.raises(pa.ArrowInvalid, match="holds each id once"):
                writer.close()
        else:
            writer.close()
            if held is not None and held.keyed and (
                    held.columns == ("id", "body")):
                held.rows = list(rows)
            else:
                self.tables[name] = Rows(rows, keyed=True)

    @rule(name=TABLES, rows=ROWS)
    def append(self, name, rows):
        held = self.tables.get(name)
        if held is None:
            with pytest.raises(Exception, match="does not exist"):
                self._ingest(name, rows, "append")
        elif held.columns != ("id", "body"):
            with pytest.raises(Exception, match="differ"):
                self._ingest(name, rows, "append")
        elif held.takes(rows) != rows:
            with pytest.raises(Exception, match="holds each id once"):
                self._ingest(name, rows, "append")
        else:
            assert self._ingest(name, rows, "append") == len(rows)
            held.rows += rows

    @rule(name=TABLES, rows=ROWS)
    def insert(self, name, rows):
        held = self.tables.get(name)
        if held is None:
            return
        insert = f"INSERT INTO {self.prefix + name} VALUES (?, ?)"
        taken = held.takes(rows)
        if taken != rows:
            # the rows of one executemany go in together or not at all
            with pytest.raises(Exception, match="holds each id once"):
                self.cursor.executemany(insert, rows)
        else:
            self.cursor.executemany(insert, rows)
            assert self.cursor.rowcount == len(rows)
            held.rows += rows

    @rule(name=TABLES, number=st.integers(-3, 3))
    def delete(self, name, number):
        held = self.tables.get(name)
        if held is None:
            return
        delete = f"DELETE FROM {self.prefix + name} WHERE id = ?"
        self.cursor.executemany(delete, [(number,)])
        assert self.cursor.rowcount == sum(row[0] == number for row in held.rows)
        held.rows = [row for row in held.rows if row[0] != number]

    @rule(name=TABLES, number=st.integers(-3, 3))
    def delete_or_fail(self, name, number):
        held = self.tables.get(name)
        if held is None:
            return
        # the WHERE divides by zero on a row whose id is the number
        table = self.prefix + name
        delete = f"DELETE FROM {table} WHERE id + 0 * (1 / (id - {number})) < {number}"
        if any(row[0] == number for row in held.rows):
            with pytest.raises(Exception, match="(?i)divide by zero"):
                self.cursor.execute(delete)
        else:
            self.cursor.execute(delete)
            held.rows = [row for row in held.rows if row[0] >= number]

    @rule(name=TABLES, rows=ROWS,
          columns=st.sampled_from([("id", "body"), ("id", "text")]))
    def replace(self, name, rows, columns):
        held = self.tables.get(name)
        keyed = held is not None and held.keyed
        if keyed and len({row[0] for row in rows}) < len(rows):
            with pytest.raises(Exception, match="holds each id once"):
                self._ingest(name, rows, "replace", columns)
            return
        assert self._ingest(name, rows, "replace", columns) == len(rows)
        if held is not None and held.columns == columns:
            held.rows = list(rows)
        else:
            self.tables[name] = Rows(rows, columns, keyed=keyed)

    @rule(name=TABLES, rows=ROWS)
    def append_other_columns(self, name, rows):
        if name in self.tables and self.tables[name].columns == ("id", "body"):
            with pytest.raises(Exception, match="differ"):
                self._ingest(name, rows, "append", columns=("id", "text"))

    @rule(name=TABLES, rows=ROWS)
    def view(self, name, rows):
        if name in self.tables:
            view = f"{self.prefix}view_{name}"
            self.cursor.execute(
                f"CREATE OR REPLACE VIEW {view} AS SELECT * FROM {self.prefix + name}")
            self.views[view] = self.tables[name]
            with pytest.raises(Exception, match="is a view"):
                self.cursor.adbc_ingest(view, self._table(rows), mode="append")

    @rule(name=TABLES)
    def ask_the_model(self, name):
        held = self.tables.get(name)
        if held is not None and held.columns == ("id", "body"):
            kept = self.cursor.execute(AI_ROWS.format(self.prefix + name)).fetchall()
            # the oracle keeps the rows at even positions of a table whose
            # documents all differ; it answers once for equal documents
            if len({row[1] for row in held.rows}) == len(held.rows):
                assert kept == [(row[0],) for row in held.rows[::2]]

    @invariant()
    def each_table_and_each_view_holds_the_rows_of_its_writes(self):
        named = {self.prefix + name: held for name, held in self.tables.items()}
        for name, held in {**named, **self.views}.items():
            found = self.cursor.execute(f"SELECT * FROM {name}").fetchall()
            # a table keeps its rows in the order of the writes
            assert found == held.rows, name


def test_a_table_holds_the_rows_of_every_write_that_succeeded(client, cursor):
    Uploads.client, Uploads.cursor = client, cursor
    machine = Uploads.TestCase
    machine.settings = settings(max_examples=25, stateful_step_count=12, deadline=None)
    machine().runTest()
