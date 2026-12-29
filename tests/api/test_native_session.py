"""Rust runs a query's model regions on workers itself, with no Python engine."""

import threading

import _quail_native
from helpers.oracle import Oracle, _serve, finish
from helpers.sessions import CONFIG, TOKENIZER
from test_session_context import ASPECTS, REVIEWS, _same_rows

import quail
from quail.api.context import SessionContext
from quail.api.engine import Engine, engine_description

QUERIES = [
    "SELECT r.id FROM reviews r WHERE AI_FILTER(PROMPT('q1: {0}', r.body))",
    "SELECT r.id, AI.CLASSIFY(r.body, ['good', 'bad']) AS label FROM reviews r "
    "WHERE AI_FILTER(PROMPT('q1: {0}', r.body))",
    "SELECT r.id, a.id FROM reviews r JOIN aspects a "
    "ON AI_FILTER(PROMPT('q2: {0} {1}', r.body, a.aspect))",
    "SELECT r.id FROM reviews r WHERE AI_FILTER(PROMPT('q1: {0}', r.body)) LIMIT 2",
]


def _oracle():
    return Oracle(
        filters=lambda alias, document, position: document % 2 == 0,
        joins=lambda node, assignment: sum(assignment.values()) % 2 == 0,
        labels=lambda spec, ids: spec.labels[sum(ids) % len(spec.labels)])


def _session():
    session = quail.Session(CONFIG, tokenizer=TOKENIZER)
    for name, table in (("reviews", REVIEWS), ("aspects", ASPECTS)):
        session.register(name, quail.DocumentProvider.from_table(table, id_col="id"))
    return session


def test_rust_runs_each_region_on_workers_and_returns_the_engines_rows():
    for text in QUERIES:
        with _session() as session:
            expected = finish(session.sql(text), _oracle()).collect()

        with _session() as session:
            workers = _quail_native.Workers(CONFIG.gpus)
            threading.Thread(
                target=_serve, daemon=True,
                args=(_oracle(), str(workers.paths[0]),
                      engine_description(Engine(session)))).start()
            workers.connect()
            context = SessionContext(session, workers=workers)
            found = context.sql(text)
        assert _same_rows(found, expected, ordered=False), text
        assert found.num_rows > 0, text


def test_sql_explain_returns_the_rows_query_explain_prints_and_starts_no_worker():
    for text in QUERIES:
        with _session() as session:
            rows = session.sql(f"EXPLAIN {text}").collect()
            printed = session.sql(text).explain()
        assert rows.column_names == ["plan_type", "plan"]
        kinds, plans = (column.to_pylist() for column in rows.columns)
        assert kinds == ["logical_plan", "physical_plan", "model_region_1"], text
        assert plans[0].startswith("ModelRegion:"), text
        assert "ModelRegionExec" in plans[1] and "est. rows" in plans[2], text
        assert printed == "\n\n".join(
            f"{kind}:\n{plan}" for kind, plan in zip(kinds, plans, strict=True)), text


def test_rust_explain_analyze_shows_measured_rows_beside_the_estimates():
    text = QUERIES[0]
    with _session() as session:
        workers = _quail_native.Workers(CONFIG.gpus)
        threading.Thread(
            target=_serve, daemon=True,
            args=(_oracle(), str(workers.paths[0]),
                  engine_description(Engine(session)))).start()
        workers.connect()
        context = SessionContext(session, workers=workers)
        table = context.sql(f"EXPLAIN ANALYZE {text}")
    assert table.column("plan_type").to_pylist() == ["Plan with Metrics",
                                                     "model_region_1"]
    metrics, explained = table.column("plan").to_pylist()
    assert "ModelRegionExec" in metrics and "output_rows=2" in metrics
    lines = explained.splitlines()
    header = next(line for line in lines if "est. rows" in line)
    assert header.split()[:3] == ["est.", "rows", "rows"]
    # four reviews are read and the two at even positions pass
    filtered = next(line for line in lines if "AiFilter: r" in line)
    assert filtered.split()[3] == "2"
    scanned = next(line for line in lines if "Scan reviews as r" in line)
    assert scanned.split()[4:6] == ["4", "4"]
    predicate = next(line for line in lines if "predicate 1" in line)
    assert predicate.split()[-4:] == ["4", "4", "20%*", "50%"]
    assert any("startup" in line and "warm" in line for line in lines)
