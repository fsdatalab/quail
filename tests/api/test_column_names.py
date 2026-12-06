"""A query's result columns take the names its SQL gives them.

A column the SQL selects without a name keeps its table, as `r.id`. A
column the SQL names with `AS` takes that name, even when it is the
column's own name, which DataFusion plans as the bare column. The
BigQuery dialect leaves unquoted names unnormalized, so a name keeps the
letter case the SQL writes, as BigQuery returns it. A BigQuery query
that plans only with lowercased names, such as `SELECT ID FROM Reviews`,
plans with them.
"""

import pyarrow as pa
import pytest
from helpers.sessions import CONFIG, TOKENIZER

import quail

pytest.importorskip("_quail_native")

REVIEWS = pa.table({"id": ["a", "b"], "reviewId": ["1", "2"], "vin": ["x", "y"]})


@pytest.fixture
def session():
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        session.register("reviews", REVIEWS, id_col="reviewId")
        yield session


@pytest.mark.parametrize(("dialect", "sql", "names"), [
    ("bq", "SELECT r.vin AS vin FROM reviews AS r", ["vin"]),
    ("bq", "SELECT r.id, r.`reviewId` AS reviewId1 FROM reviews r",
     ["r.id", "reviewId1"]),
    ("bq", "SELECT r1.vin FROM reviews r1 JOIN reviews r2 ON r1.id = r2.id",
     ["r1.vin"]),
    ("snowflake", "SELECT r.vin AS vin FROM reviews AS r", ["vin"]),
    ("snowflake", 'SELECT r.id, r."reviewId" AS reviewId1 FROM reviews r',
     ["r.id", "reviewid1"]),
    ("bq", "SELECT ID FROM Reviews", ["reviews.id"]),
    ("bq", "SELECT r.vin AS vin FROM reviews r UNION ALL "
     "SELECT r.vin AS vin FROM reviews r", ["vin"]),
])
def test_a_column_named_with_as_takes_that_name(session, dialect, sql, names):
    assert session.sql(sql, dialect=dialect).run().collect().schema.names == names


def test_a_name_neither_spelling_finds_reports_both_errors(session):
    with pytest.raises(Exception) as raised:
        session.sql("SELECT ID, missing FROM Reviews", dialect="bq").explain()
    assert "Reviews" in str(raised.value)
    assert "missing" in str(raised.value)
