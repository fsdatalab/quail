"""Run generated queries for the Ephyra property tests in ``tests/properties``.

The server reads one JSON request per line, ``{"seed": 0, "sql": "..."}``,
where the SQL writes each AI call as a macro of ``helpers.generated``. It
answers one JSON line with the rows of three runs over ``tables(seed)``:
``plain`` is plain DataFusion on ``plain_sql``, and ``unoptimized`` and
``optimized`` are Quail on ``ai_sql`` with its rewrites off and on. A run
that raises reports ``error`` in place of ``rows``. Each run gets a new
session, so a request's answer depends on nothing but the request.

    uv run --no-sync python tests/helpers/query_server.py
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ.setdefault("DATAFUSION_EXECUTION_TARGET_PARTITIONS", "4")

from helpers.generated import (  # noqa: E402
    ai_sql,
    context,
    plain_sql,
    sorted_rows,
)


def _run(seed: int, sql: str, optimized: bool) -> dict:
    os.environ["DATAFUSION_OPTIMIZER_ENABLE_DYNAMIC_FILTER_PUSHDOWN"] = (
        "true" if optimized else "false")
    session, queried = context(seed, optimized)
    try:
        return {"rows": [repr(row) for row in sorted_rows(queried.sql(sql))]}
    except Exception as error:  # noqa: BLE001
        return {"error": f"{type(error).__name__}: {error}"}
    finally:
        session.close()


def answer(request: dict) -> dict:
    """Return the rows of the request's query from plain SQL and from Quail."""
    seed, sql = request["seed"], request["sql"]
    return {"ai_sql": ai_sql(sql),
            "plain": _run(seed, plain_sql(sql), optimized=False),
            "unoptimized": _run(seed, ai_sql(sql), optimized=False),
            "optimized": _run(seed, ai_sql(sql), optimized=True)}


if __name__ == "__main__":
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as replies:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        for line in sys.stdin:
            print(json.dumps(answer(json.loads(line))), file=replies, flush=True)
