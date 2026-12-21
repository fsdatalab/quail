"""Database tables for the tests, read through an ADBC or an ODBC driver."""

import os
import subprocess
from importlib.resources import files
from pathlib import Path

import pytest

import quail

SQLITE_ADBC = str(files("adbc_driver_sqlite") / "libadbc_driver_sqlite.so")
POSTGRESQL_ADBC = str(
    files("adbc_driver_postgresql") / "libadbc_driver_postgresql.so")
# the URI of a PostgreSQL database the tests may write to, with its
# password, such as postgresql://postgres:postgres@localhost:5432/postgres
POSTGRESQL_URI = os.environ.get("QUAIL_TEST_POSTGRESQL", "")
# the ODBC connection string of a MariaDB database the tests may write
# to, with Driver, Server, Database, UID, and PWD, such as
# Driver=/usr/lib/odbc/libmaodbc.so;Server=127.0.0.1;Database=shop;UID=u;PWD=p
MARIADB_ODBC = os.environ.get("QUAIL_TEST_MARIADB", "")


def sqlite_adbc(path) -> quail.ADBC:
    """Return the SQLite database at ``path``, through ADBC."""
    return quail.ADBC(driver=SQLITE_ADBC, uri=str(path))


def sqlite_odbc(path) -> quail.ODBC:
    """Return the SQLite database at ``path``, through ODBC.

    The test is skipped when the SQLite ODBC driver is not installed.
    """
    libraries = [*Path("/usr/lib").glob("*/odbc/libsqlite3odbc.so"),
                 *Path("/opt/homebrew/lib").glob("libsqlite3odbc.dylib")]
    if not libraries:
        pytest.skip("install the SQLite ODBC driver")
    return quail.ODBC(f"Driver={libraries[0]};Database={path};BigInt=1")


def mariadb(statements: str) -> None:
    """Run ``statements`` in the ``MARIADB_ODBC`` database, with the mariadb program."""
    settings = dict(setting.split("=", 1)
                    for setting in MARIADB_ODBC.strip(";").split(";"))
    subprocess.run(
        ["mariadb", f"--host={settings['Server']}", f"--user={settings['UID']}",
         f"--password={settings['PWD']}", settings["Database"], "-e", statements],
        check=True)
