"""SQLite tables for the tests, read through an ADBC or an ODBC driver."""

from importlib.resources import files
from pathlib import Path

import pytest

import quail

SQLITE_ADBC = str(files("adbc_driver_sqlite") / "libadbc_driver_sqlite.so")


def sqlite_adbc(path, table: str = "feedback") -> quail.ADBC:
    """Return a table of the SQLite database at ``path``, through ADBC."""
    return quail.ADBC(driver=SQLITE_ADBC, uri=str(path), table=table)


def sqlite_odbc(path, table: str = "feedback") -> quail.ODBC:
    """Return a table of the SQLite database at ``path``, through ODBC.

    The test is skipped when the SQLite ODBC driver is not installed.
    """
    libraries = [*Path("/usr/lib").glob("*/odbc/libsqlite3odbc.so"),
                 *Path("/opt/homebrew/lib").glob("libsqlite3odbc.dylib")]
    if not libraries:
        pytest.skip("install the SQLite ODBC driver")
    return quail.ODBC(f"Driver={libraries[0]};Database={path};BigInt=1",
                      table=table)
