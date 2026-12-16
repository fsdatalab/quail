"""Edited-plan scope and per-region ANALYZE results, without a GPU."""

import re

import pyarrow as pa
import pytest
from helpers.oracle import Oracle, finish, oracle_executor
from helpers.sessions import CONFIG, TOKENIZER

import quail
from bench.quailb import _submission_to_answer_s
from quail.api.query import RegionQuery

SINGLE = ("SELECT r.id FROM reviews r "
          "WHERE AI_FILTER(PROMPT('q1: {0}', r.body))")
CHAIN = ("WITH kept AS (SELECT r.id, r.body FROM reviews r "
         "WHERE AI_FILTER(PROMPT('q1: {0}', r.body)) ORDER BY r.id LIMIT 2) "
         "SELECT r.id FROM kept r WHERE AI_FILTER(PROMPT('q2: {0}', r.body)) "
         "ORDER BY r.id")
FILTER_THEN_MAP_SQL = (
    "WITH kept AS (SELECT r.id, r.body FROM reviews r "
    "WHERE AI.IF(PROMPT('keep {0}', r.body)) ORDER BY r.id LIMIT 2) "
    "SELECT id, AI.MAP(body, 'Name the color.', 16) AS color FROM kept "
    "ORDER BY id"
)


@pytest.fixture
def session():
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        session.register("reviews", quail.DocumentProvider.from_table(pa.table({
            "id": ["r0", "r1", "r2", "r3"],
            "body": [f"document {index} " * 5 for index in range(4)],
        }), id_col="id"))
        yield session


def _run(query):
    requests = []
    execute = oracle_executor(Oracle(filters=lambda *_: True))

    def executor(request):
        requests.append(request)
        return execute(request)

    return query.run(physical_executor=executor), requests


def _analyze(query, result, monkeypatch):
    seen = []
    original = RegionQuery._explain

    def explain(region, executed, verbose):
        if executed is not None:
            assert executed is result.region_results[region.region_id]
            assert executed.region_id == region.region_id
        seen.append((region.region_id, executed))
        return original(region, executed, verbose)

    monkeypatch.setattr(query, "run", lambda: result)
    monkeypatch.setattr(RegionQuery, "_explain", explain)
    return query.explain(analyze=True), seen


def test_analyze_matches_reverse_execution_order_and_uses_downstream_actual_plan(
        session, monkeypatch):
    query = session.sql(CHAIN)
    regions = query.regions()
    assert len(regions) == 2
    logical_order = [region.region_id for region in regions]
    downstream = regions[0]
    # Inspection has no upstream results yet, so this plan used empty inputs.
    assert sum(len(tokens) for tokens in downstream._document_tokens.values()) == 0
    placeholder = downstream.plan()

    result, requests = _run(query)
    assert len(requests) == 2
    assert result.to_rows() == [("r0",), ("r1",)]
    assert list(result.region_results) == list(reversed(logical_order))
    assert result.explain().count("model region") == 2
    assert [report["region_id"] for report in result.report["regions"]] == logical_order
    executed = result.region_results[downstream.region_id]
    assert executed.physical_plan is not placeholder
    assert executed.physical_plan.graph.to_json() != placeholder.graph.to_json()
    for measured in result.region_results.values():
        assert measured.plan is measured.physical_plan.graph
        assert measured.node_metrics
        assert any(metric.input_rows > 0 for metric in measured.node_metrics.values())

    # Observe the renderer's argument, not just the headings: the estimates and
    # operator graph must be from the nonempty execution, not the placeholder.
    import quail.api.query as query_module

    render = query_module.explain
    rendered_plans = []

    def record(logical, operators, physical, **options):
        assert physical is options["result"].physical_plan
        assert operators == physical.operators
        rendered_plans.append(physical)
        return render(logical, operators, physical, **options)

    monkeypatch.setattr(query_module, "explain", record)
    text, seen = _analyze(query, result, monkeypatch)
    assert [key for key, _ in seen] == logical_order
    assert rendered_plans[0] is executed.physical_plan
    assert text.count("run:") == 2
    assert text.count("est. rows") == 2
    assert "not executed" not in text


def test_identical_sibling_regions_have_distinct_stable_ids(session, monkeypatch):
    query = session.sql(f"{SINGLE} UNION ALL {SINGLE}")
    first, second = query.regions()
    # an answer column is numbered across the query, not within a region

    def unnumbered(text):
        return re.sub(r"__quail_answer_\d+", "__quail_answer", text)

    assert unnumbered(first.logical) == unnumbered(second.logical)
    assert unnumbered(first.operators) == unnumbered(second.operators)
    assert first.region_id != second.region_id
    result, requests = _run(query)
    assert len(requests) == 2
    assert result.count() == 8
    assert set(result.region_results) == {first.region_id, second.region_id}
    assert len({id(value) for value in result.region_results.values()}) == 2
    # Neither dict insertion order nor completion order determines matching.
    result.region_results = dict(reversed(list(result.region_results.items())))
    text, seen = _analyze(query, result, monkeypatch)
    assert [key for key, _ in seen] == [first.region_id, second.region_id]
    assert text.count("run:") == 2


def test_analyze_labels_an_unexecuted_region_and_refuses_an_unknown_one(
        session, monkeypatch):
    query = session.sql(CHAIN)
    result, _ = _run(query)
    missing = query.regions()[0].region_id
    # Simulate SQL short-circuiting a region (e.g. a LIMIT above a union).
    del result.region_results[missing]
    text, seen = _analyze(query, result, monkeypatch)
    assert (missing, None) in seen
    assert text.count("not executed (estimated plan):") == 1
    assert text.count("run:") == 1

    # a result naming a region the query does not have is refused
    monkeypatch.undo()
    query = session.sql(SINGLE)
    result, _ = _run(query)
    result.region_results[999] = next(iter(result.region_results.values()))
    monkeypatch.setattr(query, "run", lambda: result)
    with pytest.raises(RuntimeError, match="do not match the query"):
        query.explain(analyze=True)


def test_a_multi_region_query_aggregates_report_metrics_at_the_top_level(session):
    query = session.sql(FILTER_THEN_MAP_SQL, dialect="bq")
    assert query.num_regions == 2
    oracle = Oracle(
        filters=lambda *_: True,
        maps=lambda spec, document: f"blue {document}",
    )

    result = finish(query, oracle)
    assert result.to_rows() == [("r0", "blue 0"), ("r1", "blue 1")]
    regions = result.report["regions"]
    assert len(regions) == 2
    assert result.report["fresh_tokens"] == sum(r["fresh_tokens"] for r in regions)
    assert isinstance(result.report["fresh_tokens"], int)
    assert result.report["fresh_tokens"] > 0
    assert result.report["cached_tokens"] == sum(r["cached_tokens"] for r in regions)
    assert isinstance(result.report["cached_tokens"], int)
    assert result.report["usd_per_query"] == pytest.approx(
        sum(r["usd_per_query"] for r in regions))
    assert result.report["usd_per_query"] > 0
    assert result.report["model_wall_s"] == pytest.approx(
        sum(r["model_wall_s"] for r in regions))
    assert result.report["planning_s"] == pytest.approx(
        sum(r["planning_s"] for r in regions))
    assert result.report["input_ready_s"] == pytest.approx(
        sum(r["input_ready_s"] for r in regions))
    assert result.report["physical_prepare_s"] == pytest.approx(
        sum(r["physical_prepare_s"] for r in regions))
    assert result.report["finish_s"] == pytest.approx(
        sum(r["finish_s"] for r in regions))
    assert result.report["worker_total_s"] == pytest.approx(
        sum(r["worker_total_s"] for r in regions))
    assert result.report["evaluated_documents"] == sum(
        r["evaluated_documents"] for r in regions)
    assert result.report["datafusion_s"] >= 0
    assert result.report["wall_s"] > 0
    runtime_s = _submission_to_answer_s(
        "quail", result.report, frontend_s=0.0, answer_prepare_s=0.0)
    assert runtime_s >= result.report["model_wall_s"]

    stage_metrics = iter([
        {"wall_s": 1.25, "fresh_tokens": 300, "cached_tokens": 40,
         "usd_per_query": 0.002},
        {"wall_s": 0.75, "fresh_tokens": 150, "cached_tokens": 20,
         "usd_per_query": 0.001},
    ])
    execute = oracle_executor(oracle)

    def executor(request):
        response = execute(request)
        response.metrics.update(next(stage_metrics))
        return response

    staged = query.run(physical_executor=executor)
    staged_regions = staged.report["regions"]
    assert len(staged_regions) == 2
    assert staged.report["fresh_tokens"] == 450
    assert staged.report["cached_tokens"] == 60
    assert staged.report["model_wall_s"] == pytest.approx(2.0)
    assert staged.report["usd_per_query"] == pytest.approx(0.003)
    assert staged.report["finish_s"] == pytest.approx(
        sum(r["finish_s"] for r in staged_regions))
    assert staged.report["planning_s"] == pytest.approx(
        sum(r["planning_s"] for r in staged_regions))
    assert staged.report["datafusion_s"] >= 0
    assert staged.report["wall_s"] > 0

    plain = session.sql("SELECT r.id FROM reviews r ORDER BY r.id").run()
    assert plain.report == {}
