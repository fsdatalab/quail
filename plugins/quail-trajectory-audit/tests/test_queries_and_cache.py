"""Tests for all 27 audit queries, SlateDB caching, budget gate, MCP, and HTTP bundle."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from quail_audit.bundle import build_dashboard_bundle, make_http_server
from quail_audit.catalog import load_query_catalog
from quail_audit.ingest import IcebergRolloutWriter
from quail_audit.mcp_server import handle_tool_call
from quail_audit.planted import generate_planted_warehouse
from quail_audit.runner import (
    AuditRunner,
    compute_calibration_metrics,
    inspect_explain_budget,
)
from quail_audit.storage.iceberg import IcebergTraceWarehouse


def test_catalog_contains_all_27_queries_across_7_families() -> None:
    catalog = load_query_catalog()
    expected = {
        "M1",
        "M2",
        "M3",
        "M4",
        "T1",
        "T2",
        "T3",
        "T4",
        "T5",
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
        "L1",
        "L2",
        "L3",
        "L4",
        "R1",
        "R2",
        "R3",
        "R4",
        "C1",
        "C2",
        "D1",
        "D2",
        "J1",
    }
    assert set(catalog.keys()) == expected
    for qid, spec in catalog.items():
        rendered = spec.render(
            {"min_step": 100, "max_step": 500, "ckpt_a": 100, "ckpt_b": 500}
        )
        assert rendered and "SELECT" in rendered.upper(), qid


def test_planted_tier0_detectors_match_ground_truth(tmp_path: Path) -> None:
    with IcebergTraceWarehouse(tmp_path / "wh") as wh:
        truth = generate_planted_warehouse(wh, num_trajectories=1000, seed=42)
        runner = AuditRunner(wh)
        params = {
            "min_step": 100,
            "max_step": 500,
            "ckpt_a": 100,
            "ckpt_b": 500,
            "limit": 500,
        }
        sweep = runner.run_tier0_sweep(params=params, use_cache=False)

        m3_rows = sweep["M3"].table.to_pylist()
        plateau_steps = [
            r["checkpoint_step"]
            for r in m3_rows
            if r["alert_status"] == "plateau_bloat"
        ]
        assert 400 in plateau_steps

        m4_zero = sum(
            int(r["zero_advantage_groups"]) for r in sweep["M4"].table.to_pylist()
        )
        assert m4_zero == truth.num_zero_advantage_groups

        r1_bursts = [
            r
            for r in sweep["R1"].table.to_pylist()
            if r["burst_status"] == "infra_burst"
        ]
        assert len(r1_bursts) >= 1
        assert r1_bursts[0]["worker_host"] == truth.infra_burst_host
        assert (
            sum(int(r["num_errors"]) for r in r1_bursts) == truth.num_infra_burst_errors
        )

        l2_rows = sweep["L2"].table.to_pylist()
        assert len(l2_rows) >= truth.num_cyclic_tool_loops

        t3_rows = sweep["T3"].table.to_pylist()
        assert len(t3_rows) >= truth.num_inefficient_winners

        t4_rows = sweep["T4"].table.to_pylist()
        gains = sum(1 for r in t4_rows if r["transition"] == "0->1")
        regrs = sum(1 for r in t4_rows if r["transition"] == "1->0")
        assert gains == truth.num_0_to_1_flips
        assert regrs == truth.num_1_to_0_regressions


def test_slatedb_row_and_aggregate_cache_on_incremental_append(tmp_path: Path) -> None:
    with IcebergTraceWarehouse(tmp_path / "wh") as wh:
        generate_planted_warehouse(
            wh, num_trajectories=1000, seed=42, include_step_600=False
        )
        runner = AuditRunner(wh)

        m1_cold = runner.run_query("M1", use_cache=True)
        m1_warm = runner.run_query("M1", use_cache=True)
        assert not m1_cold.from_aggregate_cache
        assert m1_warm.from_aggregate_cache

        s5_run1 = runner.run_query(
            "S5", params={"limit": 5000}, allow_heuristic_fallback=True
        )
        assert s5_run1.ai_cache_hits == 0
        assert s5_run1.ai_cache_misses == 1000

        writer = IcebergRolloutWriter(wh, run_id="exp-42")
        writer.append_checkpoint(
            600,
            [
                {
                    "trajectory_id": f"exp-42-s600-n{i}",
                    "task_id": f"swe-task-{i:04d}",
                    "reward": 1.0,
                    "messages": [
                        {
                            "role": "assistant",
                            "content": f"Verified fix {i} with pytest.",
                        }
                    ],
                }
                for i in range(50)
            ],
        )

        m1_after_append = runner.run_query("M1", use_cache=True)
        assert not m1_after_append.from_aggregate_cache

        s5_run2 = runner.run_query(
            "S5", params={"limit": 5000}, allow_heuristic_fallback=True
        )
        assert s5_run2.ai_cache_hits == 1000
        assert s5_run2.ai_cache_misses == 50
        assert s5_run2.cost_summary()["ai_cache_hit_rate"] >= 0.95


def test_explain_budget_gate_and_calibration_math() -> None:
    blocked = inspect_explain_budget("BAD", "LogicalPlan:\n  Cross Join: a x b\n")
    assert not blocked.allowed and blocked.has_cross_join

    slow = inspect_explain_budget(
        "SLOW", "AiMap est. time 450.0 s", max_estimated_seconds=120.0
    )
    assert not slow.allowed

    ok = inspect_explain_budget("S5", "AiClassify est. time 12.4 ms")
    assert ok.allowed

    metrics = compute_calibration_metrics(tp=45, fp=5, tn=45, fn=5)
    assert metrics["tpr"] == 0.9
    assert metrics["tnr"] == 0.9
    assert metrics["f1"] == 0.9
    assert metrics["cohen_kappa"] == 0.8


def test_bundle_http_api_and_mcp_roundtrip(tmp_path: Path) -> None:
    with IcebergTraceWarehouse(tmp_path / "wh") as wh:
        generate_planted_warehouse(wh, num_trajectories=200, seed=7)
        bundle_dir = tmp_path / "bundle"
        bundle_path = build_dashboard_bundle(
            wh, bundle_dir, allow_heuristic_fallback=True
        )
        assert bundle_path.exists()
        assert (bundle_dir / "dashboard_bundle.json.gz").stat().st_size < 500 * 1024

        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        assert len(bundle["discovery"]["clusters"]) >= 1
        assert "subagent" in bundle["discovery"]["clusters"][0]["label"].lower()

        server = make_http_server(wh, bundle_dir, port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/bundle") as resp:
                loaded = json.loads(resp.read().decode("utf-8"))
                assert loaded["meta"]["num_trajectories"] == 200

            sample_id = loaded["triage"]["errors"][0]["trajectory_id"]
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/trajectory/{sample_id}"
            ) as resp:
                trace = json.loads(resp.read().decode("utf-8"))
                assert trace["trajectory_id"] == sample_id
                assert len(trace["steps"]) >= 1

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/labels",
                data=json.dumps(
                    {
                        "query_id": "S5",
                        "item_id": f"S5:{sample_id}",
                        "trajectory_id": sample_id,
                        "human_label": "positive",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                cal = json.loads(resp.read().decode("utf-8"))
                assert cal["num_labeled"] == 1
        finally:
            server.shutdown()
            server.server_close()

        mcp_list = handle_tool_call("list_queries", {})
        assert len(mcp_list["queries"]) == 27
        mcp_fetch = handle_tool_call(
            "fetch_trajectory",
            {"warehouse_dir": str(wh.root), "trajectory_id": sample_id},
        )
        assert mcp_fetch["trajectory"]["trajectory_id"] == sample_id
