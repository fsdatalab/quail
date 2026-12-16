"""SQLite databases for the tests, read through an ADBC or an ODBC driver."""

import sqlite3
from importlib.resources import files
from pathlib import Path

import pyarrow as pa

import quail

SQLITE_ODBC = [*Path("/usr/lib").glob("*/odbc/libsqlite3odbc.so"),
               *Path("/opt/homebrew/lib").glob("libsqlite3odbc.dylib")]


def sqlite_reviews(path, reviews: pa.Table) -> sqlite3.Connection:
    """Write ``reviews`` to a new SQLite database and return its connection."""
    database = sqlite3.connect(path)
    database.execute(f"CREATE TABLE reviews ({', '.join(reviews.column_names)})")
    database.executemany(
        f"INSERT INTO reviews VALUES ({', '.join('?' * reviews.num_columns)})",
        [tuple(row.values()) for row in reviews.to_pylist()])
    database.commit()
    return database


def adbc_table(path) -> quail.ADBC:
    """Return the ``reviews`` table of a SQLite database, through ADBC."""
    driver = files("adbc_driver_sqlite") / "libadbc_driver_sqlite.so"
    return quail.ADBC(driver=str(driver), uri=str(path), table="reviews")


def odbc_table(path) -> quail.ODBC:
    """Return the ``reviews`` table of a SQLite database, through ODBC."""
    return quail.ODBC(
        connection_string=f"Driver={SQLITE_ODBC[0]};Database={path}",
        table="reviews")
