"""Properties of Quail Server's Flight SQL statements, over generated inputs.

Each test states a rule that holds for every input, and Hypothesis looks
for an input that breaks it: a bound value comes back unchanged, binding
changes nothing else in a statement, and a table an ADBC client uploads
holds the rows of every upload that succeeded.
"""

import datetime
import math

import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule
from server.test_flight_server import REVIEWS, _adbc, serving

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
def cursor(tmp_path_factory):
    """A cursor of one ADBC connection to one server, for a module's examples."""
    with (serving(tmp_path_factory.mktemp("data")) as client,
          _adbc(client) as connection, connection.cursor() as found):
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


# the driver sends nothing for a table with no rows, so each upload has a row
ROWS = st.lists(st.tuples(st.integers(-2**31, 2**31 - 1), TEXTS),
                min_size=1, max_size=5)
TABLES = st.sampled_from(["a", "b", "c"])


class Uploads(RuleBasedStateMachine):
    """Uploads of an ADBC client, against the rows each table should hold."""

    cursor = None
    runs = 0

    def __init__(self):
        super().__init__()
        Uploads.runs += 1
        self.prefix = f"run{Uploads.runs}_"
        self.tables = {}

    def _ingest(self, name, rows, mode, columns=("id", "body")):
        table = pa.table({columns[0]: pa.array([row[0] for row in rows], pa.int64()),
                          columns[1]: pa.array([row[1] for row in rows], pa.string())})
        return self.cursor.adbc_ingest(self.prefix + name, table, mode=mode)

    @rule(name=TABLES, rows=ROWS)
    def create(self, name, rows):
        if name in self.tables:
            with pytest.raises(Exception, match="already exists"):
                self._ingest(name, rows, "create")
        else:
            assert self._ingest(name, rows, "create") == len(rows)
            self.tables[name] = list(rows)

    @rule(name=TABLES, rows=ROWS)
    def append(self, name, rows):
        if name in self.tables:
            assert self._ingest(name, rows, "append") == len(rows)
            self.tables[name] += rows
        else:
            with pytest.raises(Exception, match="no table"):
                self._ingest(name, rows, "append")

    @rule(name=TABLES, rows=ROWS)
    def replace(self, name, rows):
        assert self._ingest(name, rows, "replace") == len(rows)
        self.tables[name] = list(rows)

    @rule(name=TABLES, rows=ROWS)
    def append_other_columns(self, name, rows):
        if name in self.tables:
            with pytest.raises(Exception, match="differ"):
                self._ingest(name, rows, "append", columns=("id", "text"))

    @invariant()
    def each_table_holds_the_rows_of_its_uploads(self):
        for name, rows in self.tables.items():
            held = self.cursor.execute(
                f"SELECT id, body FROM {self.prefix + name}").fetchall()
            assert sorted(held) == sorted(rows)


def test_a_table_holds_the_rows_of_every_upload_that_succeeded(cursor):
    Uploads.cursor = cursor
    machine = Uploads.TestCase
    machine.settings = settings(max_examples=25, stateful_step_count=12, deadline=None)
    machine().runTest()
