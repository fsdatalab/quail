"""Rust runs a query's model regions on workers itself, with no Python engine."""

import random
import re
import threading

import _quail_native
import pyarrow as pa
import pytest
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


def _context(session):
    workers = _quail_native.Workers(CONFIG.gpus)
    threading.Thread(
        target=_serve, daemon=True,
        args=(_oracle(), str(workers.paths[0]),
              engine_description(Engine(session)))).start()
    workers.connect()
    return SessionContext(session, workers=workers)


def test_rust_runs_each_region_on_workers_and_returns_the_engines_rows():
    for text in QUERIES:
        with _session() as session:
            expected = finish(session.sql(text), _oracle()).collect()

        with _session() as session:
            context = _context(session)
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


@pytest.mark.parametrize("num_rows", [1024, 1025, 2049])
def test_explain_samples_documents_but_the_executable_plan_keeps_every_row(
        num_rows):
    bodies = ["pad " * 50 + f"{index:04}" for index in range(num_rows)]
    bodies[-17] = "pad " * 60
    bodies[-16:] = ["pad " * 80 + f"{index:04}" for index in range(16)]
    table = pa.table({"id": range(num_rows),
                      "body": pa.chunked_array([bodies[:501], bodies[501:]])})
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        session.register("reviews", quail.DocumentProvider.from_table(
            table, id_col="id"))
        query = session.sql(QUERIES[0])
        printed = query.explain(verbose=True)
        rows = session.sql(f"EXPLAIN VERBOSE {QUERIES[0]}").collect()
        lengths = query.token_inputs()["r"].lengths
        assert len(lengths) == num_rows
        full = query.regions()[0].explain(verbose=True)
        assert f"num_documents={num_rows}" in full
        assert f"total_tokens={sum(lengths)}" in full
        assert lengths[0] < lengths[num_rows - 17] < lengths[num_rows - 1]
        total = sum(lengths)
        if num_rows > 1024:
            total -= lengths[num_rows - 17] - lengths[0]
        for plan in (printed, rows.column("plan")[-1].as_py()):
            assert f"num_documents={num_rows}" in plan
            assert f"total_tokens={total}" in plan
            assert "share_prefixes=True" in plan


@pytest.mark.parametrize("num_rows", [1536, 2047])
def test_explain_samples_both_lengths_when_documents_alternate(num_rows):
    bodies = ["pad " * (50 if index % 2 else 5) + f"{index:04}"
              for index in range(num_rows)]
    table = pa.table({"id": range(len(bodies)), "body": bodies})
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        session.register("reviews", quail.DocumentProvider.from_table(
            table, id_col="id"))
        query = session.sql(QUERIES[0])
        estimate = query.explain(verbose=True)
        total = sum(query.token_inputs()["r"].lengths)
        tokens = re.search(r"total_tokens=(\d+)", estimate)
        assert tokens and int(tokens[1]) == pytest.approx(total, rel=0.1)


def _filter_seconds(plan):
    line = next(line for line in plan.splitlines() if "AiFilter: r" in line)
    duration, unit = line.split()[-2:]
    assert unit in {"s", "ms"}
    return float(duration) / (1000 if unit == "ms" else 1)


def test_explain_counts_each_long_text_once_across_batches():
    bodies = ["pad " * 5 + f"{index:04}" for index in range(4096)]
    for index in (1, 63, 2024, 4090):
        bodies[index] = "pad " * 1000 + f"{index:04}"
    table = pa.table({"id": range(len(bodies)),
                      "body": pa.chunked_array([bodies[:11], bodies[11:]])})
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        session.register("reviews", quail.DocumentProvider.from_table(
            table, id_col="id"))
        query = session.sql(QUERIES[0])
        estimate = query.explain(verbose=True)
        total = sum(query.token_inputs()["r"].lengths)
        assert f"total_tokens={total}" in estimate
        full = query.regions()[0].explain(verbose=True)
        assert _filter_seconds(estimate) == pytest.approx(
            _filter_seconds(full), rel=0.1)


@pytest.mark.parametrize("layout", ["alternating", "duplicates", "shuffled"])
def test_explain_estimates_the_cost_of_prefixes_and_duplicates(layout):
    bodies = []
    for index in range(16384):
        short = "pad " * 5 + f"{index:05}"
        long = "pad " * 50 + f"{2 * index + 1:05}"
        bodies.extend([long if layout == "duplicates" else short, long])
    if layout == "shuffled":
        random.Random(481).shuffle(bodies)
    table = pa.table({"id": range(len(bodies)), "body": bodies})
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        session.register("reviews", quail.DocumentProvider.from_table(
            table, id_col="id"))
        query = session.sql(QUERIES[0])
        estimate = query.explain(verbose=True)
        full = query.regions()[0].explain(verbose=True)
        assert _filter_seconds(estimate) == pytest.approx(
            _filter_seconds(full), rel=0.1)


@pytest.mark.parametrize(("rows", "copies"), [(4096, 10), (4096, 50), (8192, 50)])
@pytest.mark.parametrize("shuffled", [False, True])
def test_explain_counts_repeated_documents(rows, copies, shuffled):
    bodies = ["pad " * 50 + f"{index // copies:05}" for index in range(rows)]
    if shuffled:
        random.Random(481).shuffle(bodies)
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        table = pa.table({"id": range(len(bodies)), "body": bodies})
        session.register("reviews", quail.DocumentProvider.from_table(
            table, id_col="id"))
        query = session.sql(QUERIES[0])
        estimate = query.explain(verbose=True)
        full = query.regions()[0].explain(verbose=True)
        assert "deduplicate: r (by text)" in estimate
        assert _filter_seconds(estimate) == pytest.approx(
            _filter_seconds(full), rel=0.01)


@pytest.mark.parametrize("distinct", [512, 513, 1025])
def test_explain_counts_duplicates_when_the_texts_exceed_the_sample(distinct):
    bodies = ["pad " * (25 + index % 10) + f"{index:05}"
              for index in range(distinct)]
    values = [bodies[row % distinct] for row in range(16384)]
    random.Random(1).shuffle(values)
    table = pa.table({"id": range(len(values)), "body": values})
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        session.register("reviews", quail.DocumentProvider.from_table(
            table, id_col="id"))
        query = session.sql(QUERIES[0])
        estimate = query.explain(verbose=True)
        full = query.regions()[0].explain(verbose=True)
        assert "deduplicate: r (by text)" in estimate
        assert _filter_seconds(estimate) == pytest.approx(
            _filter_seconds(full), rel=0.1)


def test_explain_recognizes_repeated_text_across_batches():
    bodies = ["pad " * 50 + f"{index:05}" for index in range(65552)]
    bodies[24576:40960] = ["pad " * 50 + "32768"] * 16384
    table = pa.table({"id": range(len(bodies)),
                      "body": pa.chunked_array([bodies[:32768], [], bodies[32768:]])})
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        session.register("reviews", quail.DocumentProvider.from_table(
            table, id_col="id"))
        query = session.sql(QUERIES[0])
        estimate = query.explain(verbose=True)
        full = query.regions()[0].explain(verbose=True)
        assert "deduplicate: r (by text)" in estimate
        assert _filter_seconds(estimate) == pytest.approx(
            _filter_seconds(full), rel=0.1)


def test_explain_charges_a_repeated_document_once_alongside_distinct_documents():
    bodies = ["pad " * 50] * 2048
    bodies.extend("other " * 50 + f"{index:04}" for index in range(2048))
    table = pa.table({"id": range(4096), "body": bodies})
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        session.register("reviews", quail.DocumentProvider.from_table(
            table, id_col="id"))
        query = session.sql(QUERIES[0])
        estimate = query.explain(verbose=True)
        full = query.regions()[0].explain(verbose=True)
        assert "deduplicate: r (by text)" in estimate
        assert "num_documents=4096" in estimate
        assert _filter_seconds(estimate) == pytest.approx(
            _filter_seconds(full), rel=0.01)
        result = _context(session).sql(QUERIES[0])
        assert sorted(result.column(0).to_pylist()) == [
            *range(2048), *range(2048, 4096, 2)]


def test_rust_explain_analyze_shows_measured_rows_beside_the_estimates():
    text = QUERIES[0]
    with _session() as session:
        context = _context(session)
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
