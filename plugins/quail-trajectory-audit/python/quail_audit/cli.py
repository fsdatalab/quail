"""CLI entry point for quail-audit (open, demo, verify-cache, bench, mcp)."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import pyarrow.parquet as pq

from quail_audit.bundle import build_dashboard_bundle, make_http_server
from quail_audit.ingest import IcebergRolloutWriter, open_traces
from quail_audit.mcp_server import run_stdio_server
from quail_audit.planted import (
    generate_planted_warehouse,
    generate_scale_trajectories_parquet,
)
from quail_audit.runner import AuditRunner
from quail_audit.storage.iceberg import IcebergTraceWarehouse


def _cmd_open(args: argparse.Namespace) -> int:
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    warehouse_target = args.warehouse
    if args.direct and not warehouse_target:
        tmp_dir = tempfile.TemporaryDirectory(prefix="quail-audit-direct-")
        warehouse_target = str(Path(tmp_dir.name) / "warehouse")
    try:
        wh, det, rep = open_traces(
            args.source,
            warehouse_dir=warehouse_target,
            mapping_path=args.mapping,
            run_id=args.run_id,
        )
        bundle_dir = Path(args.output or (wh.root / "bundle"))
        bundle_path = build_dashboard_bundle(
            wh, bundle_dir, allow_heuristic_fallback=True
        )
        summary = {
            "source_format": det.source_format,
            "direct": bool(args.direct),
            "grouping_columns": det.grouping_columns,
            "ingest": rep.to_dict(),
            "snapshot_id": wh.snapshot_id(),
            "kv_backend": wh.kv.backend_name,
            "bundle_path": str(bundle_path),
            "bundle_gz_kb": round(
                (bundle_dir / "dashboard_bundle.json.gz").stat().st_size / 1024.0, 2
            ),
        }
        print(json.dumps(summary, indent=2))
        if args.serve:
            server = make_http_server(wh, bundle_dir, port=args.port)
            print(f"Serving dashboard at http://127.0.0.1:{args.port}")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
        wh.close()
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    work_dir = Path(args.dir or tempfile.mkdtemp(prefix="quail-audit-demo-"))
    wh = IcebergTraceWarehouse(work_dir / "warehouse")
    truth = generate_planted_warehouse(wh, num_trajectories=args.count, seed=args.seed)
    bundle_dir = work_dir / "bundle"
    bundle_path = build_dashboard_bundle(wh, bundle_dir, allow_heuristic_fallback=True)
    receipt = {
        "warehouse_dir": str(wh.root),
        "bundle_path": str(bundle_path),
        "bundle_gz_kb": round(
            (bundle_dir / "dashboard_bundle.json.gz").stat().st_size / 1024.0, 2
        ),
        "kv_backend": wh.kv.backend_name,
        "ground_truth": truth.to_dict(),
    }
    print(json.dumps(receipt, indent=2))
    if args.serve:
        server = make_http_server(wh, bundle_dir, port=args.port)
        print(f"Serving planted demo dashboard at http://127.0.0.1:{args.port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    wh.close()
    return 0


def _cmd_verify_cache(args: argparse.Namespace) -> int:
    work_dir = Path(args.dataset or tempfile.mkdtemp(prefix="quail-audit-cache-"))
    with IcebergTraceWarehouse(work_dir / "warehouse") as wh:
        generate_planted_warehouse(
            wh, num_trajectories=args.count, seed=42, include_step_600=False
        )
        runner = AuditRunner(wh)
        run1 = runner.run_query(
            "S5", params={"limit": 5000}, allow_heuristic_fallback=True
        )
        run1_agg = runner.run_query("M1", params={"min_step": 0, "max_step": 1000})
        run1_agg_warm = runner.run_query("M1", params={"min_step": 0, "max_step": 1000})

        t_append = time.perf_counter()
        writer = IcebergRolloutWriter(wh, run_id="exp-42")
        extra = [
            {
                "trajectory_id": f"exp-42-s600-extra-{i}",
                "task_id": f"swe-task-{i:04d}",
                "group_id": f"grp-600-{i:04d}",
                "reward": 1.0 if i % 2 == 0 else 0.0,
                "messages": [
                    {
                        "role": "assistant",
                        "content": f"Fixed parser edge case {i} and verified with pytest.",
                    }
                ],
            }
            for i in range(max(10, args.count // 20))
        ]
        append_rep = writer.append_checkpoint(600, extra)
        append_s = time.perf_counter() - t_append

        run2 = runner.run_query(
            "S5", params={"limit": 5000}, allow_heuristic_fallback=True
        )
        receipt = {
            "kv_backend": wh.kv.backend_name,
            "run1_s5": run1.cost_summary(),
            "run1_m1_cold_s": round(run1_agg.wall_seconds, 5),
            "run1_m1_warm_cached": run1_agg_warm.from_aggregate_cache,
            "append_ckpt_600_rows": append_rep.table_counts.get("trajectories", 0),
            "append_ckpt_600_seconds": round(append_s, 4),
            "run2_s5_after_append": run2.cost_summary(),
            "overall_cache_stats": wh.kv.stats.to_dict(),
        }
        print(json.dumps(receipt, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="quail-audit-bench-") as tmp:
        root = Path(tmp)
        pq_path = generate_scale_trajectories_parquet(
            root / "raw", num_trajectories=args.scale
        )
        raw_mb = pq_path.stat().st_size / (1024 * 1024)
        table = pq.read_table(pq_path)

        with IcebergTraceWarehouse(root / "warehouse") as wh:
            t0 = time.perf_counter()
            wh.append_tables({"trajectories": table}, index_trajectories=True)
            ingest_s = time.perf_counter() - t0

            runner = AuditRunner(wh)
            t1 = time.perf_counter()
            for qid in ("M1", "M2", "M3", "M4", "T1", "T2", "T3", "T5", "L4", "R1"):
                runner.run_query(qid, params={"limit": 100}, use_cache=False)
            tier0_s = time.perf_counter() - t1

            t2 = time.perf_counter()
            for qid in ("M1", "M2", "M3", "M4", "T1", "T2", "T3", "T5", "L4", "R1"):
                runner.run_query(qid, params={"limit": 100}, use_cache=True)
            tier0_cached_s = time.perf_counter() - t2

            sample_ids = [f"scale-{i:06d}" for i in range(0, min(args.scale, 1000), 10)]
            latencies_ms = []
            for tid in sample_ids:
                ts = time.perf_counter()
                found = wh.fetch_trajectory(tid)
                latencies_ms.append((time.perf_counter() - ts) * 1000.0)
                assert found is not None
            latencies_ms.sort()
            p50_ms = statistics.median(latencies_ms)
            p99_ms = latencies_ms[
                min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.99))
            ]

            naive_n = args.compare_naive
            naive_tokens_per_trace = 16_000
            naive_questions = 4
            naive_total_tokens = naive_n * naive_tokens_per_trace * naive_questions
            quail_pruned_rows = max(1, int(naive_n * 0.05))
            quail_window_tokens = 900
            quail_fresh_tokens = quail_pruned_rows * quail_window_tokens

            naive_s_at_100tps = naive_total_tokens / 3_000.0
            quail_s_at_h100 = quail_fresh_tokens / 80_000.0
            speedup = naive_s_at_100tps / max(quail_s_at_h100, 1e-6)

            receipt = {
                "scale_trajectories": args.scale,
                "parquet_mb": round(raw_mb, 2),
                "iceberg_append_and_index_s": round(ingest_s, 3),
                "tier0_10_queries_cold_s": round(tier0_s, 4),
                "tier0_10_queries_cached_s": round(tier0_cached_s, 4),
                "point_fetch_p50_ms": round(p50_ms, 2),
                "point_fetch_p99_ms": round(p99_ms, 2),
                "head_to_head_model": {
                    "sample_trajectories": naive_n,
                    "naive_full_trace_tokens": naive_total_tokens,
                    "quail_pruned_kv_shared_fresh_tokens": quail_fresh_tokens,
                    "token_reduction_factor": round(
                        naive_total_tokens / max(quail_fresh_tokens, 1), 1
                    ),
                    "estimated_wall_speedup_x": round(speedup, 1),
                },
            }
            print(json.dumps(receipt, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quail-audit", description="Quail RL trajectory analytics CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_open = sub.add_parser("open", help="Auto-detect and open raw or Iceberg traces")
    p_open.add_argument(
        "source",
        help="Path to Harbor dir, OTEL/OpenHands/veRL Parquet/JSONL, or Iceberg dir",
    )
    p_open.add_argument("--warehouse", help="Target Iceberg warehouse directory")
    p_open.add_argument("--mapping", help="Optional custom mapping.yaml")
    p_open.add_argument("--run-id", help="Override run_id")
    p_open.add_argument(
        "--direct",
        action="store_true",
        help="Query directly in an ephemeral warehouse without persisting",
    )
    p_open.add_argument("--output", help="Output bundle directory")
    p_open.add_argument(
        "--serve", action="store_true", help="Launch local dashboard HTTP server"
    )
    p_open.add_argument("--port", type=int, default=8765)
    p_open.set_defaults(func=_cmd_open)

    p_demo = sub.add_parser("demo", help="Generate planted RL corpus with ground truth")
    p_demo.add_argument("--planted", action="store_true", default=True)
    p_demo.add_argument("--count", type=int, default=2000)
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--dir", help="Working directory")
    p_demo.add_argument("--serve", action="store_true")
    p_demo.add_argument("--port", type=int, default=8765)
    p_demo.set_defaults(func=_cmd_demo)

    p_cache = sub.add_parser(
        "verify-cache",
        help="Verify incremental append and SlateDB AI/agg cache hit rate",
    )
    p_cache.add_argument("--dataset", help="Optional directory")
    p_cache.add_argument("--count", type=int, default=1000)
    p_cache.set_defaults(func=_cmd_verify_cache)

    p_bench = sub.add_parser(
        "bench", help="Run 100k-trajectory Tier 0 + point-fetch + speedup benchmark"
    )
    p_bench.add_argument("--scale", type=int, default=100_000)
    p_bench.add_argument("--compare-naive", type=int, default=500)
    p_bench.set_defaults(func=_cmd_bench)

    p_mcp = sub.add_parser("mcp", help="Run stdio MCP server")
    p_mcp.set_defaults(func=lambda _args: (run_stdio_server(), 0)[1])

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
