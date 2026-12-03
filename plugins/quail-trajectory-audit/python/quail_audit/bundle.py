"""Compact dashboard bundle exporter (<500 KB) and O(1) trajectory HTTP server."""

from __future__ import annotations

import gzip
import http.server
import json
import mimetypes
import socketserver
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from quail_audit.runner import (
    AuditRunner,
    compute_calibration_metrics,
    compute_expected_calibration_error,
)
from quail_audit.storage.iceberg import IcebergTraceWarehouse


def _clean_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for row in rows:
        item = {}
        for key, value in row.items():
            if hasattr(value, "isoformat"):
                item[key] = value.isoformat()
            elif isinstance(value, float) and (value != value):
                item[key] = None
            else:
                item[key] = value
        cleaned.append(item)
    return cleaned


def _compute_calibration_summary(
    wh: IcebergTraceWarehouse, findings: list[dict[str, Any]]
) -> dict[str, Any]:
    labels = wh.kv.list_human_labels()
    pred_by_traj: dict[str, bool] = {}
    score_by_traj: dict[str, float] = {}
    for item in findings:
        tid = str(item.get("trajectory_id") or "")
        lbl = str(item.get("label") or "")
        if (
            tid
            and lbl
            and lbl not in ("proper_verification", "healthy", "sound_plan", "no_issue")
        ):
            pred_by_traj[tid] = True
            score_by_traj[tid] = max(
                score_by_traj.get(tid, 0.0), float(item.get("score") or 0.9)
            )
    tp = fp = tn = fn = 0
    ece_scores: list[float] = []
    ece_labels: list[bool] = []
    for rec in labels:
        human_pos = str(rec.get("human_label", "")).lower() in (
            "true",
            "1",
            "yes",
            "positive",
            "hack",
            "loop",
            "bad",
        )
        tid = str(rec.get("trajectory_id"))
        judge_pos = pred_by_traj.get(tid, False)
        ece_scores.append(score_by_traj.get(tid, 0.9 if judge_pos else 0.1))
        ece_labels.append(human_pos)
        if human_pos and judge_pos:
            tp += 1
        elif not human_pos and judge_pos:
            fp += 1
        elif not human_pos and not judge_pos:
            tn += 1
        else:
            fn += 1
    metrics = compute_calibration_metrics(tp, fp, tn, fn)
    ece = compute_expected_calibration_error(ece_scores, ece_labels)
    return {
        "num_labeled": len(labels),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "ece": ece,
        **metrics,
        "labels": labels[-50:],
    }


def build_dashboard_bundle(
    warehouse: IcebergTraceWarehouse,
    output_dir: str | Path,
    *,
    runner: AuditRunner | None = None,
    layout: dict[str, Any] | None = None,
    allow_heuristic_fallback: bool = True,
    max_scatter_points: int = 12_000,
) -> Path:
    """Run Tier 0 + cached Tier 1/2 queries and write compact dashboard_bundle.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    active_runner = runner or AuditRunner(warehouse)

    meta_tbl = active_runner.run_sql_tier0(
        "SELECT MIN(run_id) AS run_id, COUNT(*) AS num_trajectories, "
        "MIN(checkpoint_step) AS min_step, MAX(checkpoint_step) AS max_step, "
        "SUM(num_steps) AS num_steps FROM trajectories",
        query_id="META",
    ).table
    meta_row = meta_tbl.to_pylist()[0] if meta_tbl.num_rows else {}
    ckpts_tbl = active_runner.run_sql_tier0(
        "SELECT DISTINCT checkpoint_step FROM trajectories ORDER BY checkpoint_step",
        query_id="CKPTS",
    ).table
    checkpoints = (
        [int(v) for v in ckpts_tbl["checkpoint_step"].to_pylist()]
        if ckpts_tbl.num_rows
        else [0]
    )
    ckpt_a = checkpoints[0] if checkpoints else 0
    ckpt_b = checkpoints[-1] if len(checkpoints) > 1 else ckpt_a

    params = {
        "min_step": int(meta_row.get("min_step") or 0),
        "max_step": int(meta_row.get("max_step") or 0),
        "ckpt_a": ckpt_a,
        "ckpt_b": ckpt_b,
        "limit": 150,
    }

    tier0 = active_runner.run_tier0_sweep(params=params)

    tier12_ids = ("S3", "S4", "S5", "L1", "R3", "R4", "D1")
    tier12: dict[str, Any] = {}
    for qid in tier12_ids:
        tier12[qid] = active_runner.run_query(
            qid,
            params={**params, "limit": 250},
            allow_heuristic_fallback=allow_heuristic_fallback,
        )

    scatter_tbl = active_runner.run_sql_tier0(
        f"SELECT trajectory_id, checkpoint_step, reward, total_tokens, num_search_calls, "
        f"has_tool_loop, max_line_rep_ratio, error_type, mean_entropy "
        f"FROM trajectories ORDER BY trajectory_id LIMIT {max_scatter_points}",
        query_id="SCATTER",
    ).table
    scatter_compact = (
        {
            "trajectory_id": scatter_tbl["trajectory_id"].to_pylist(),
            "checkpoint_step": scatter_tbl["checkpoint_step"].to_pylist(),
            "reward": scatter_tbl["reward"].to_pylist(),
            "total_tokens": scatter_tbl["total_tokens"].to_pylist(),
            "num_search_calls": scatter_tbl["num_search_calls"].to_pylist(),
            "has_tool_loop": scatter_tbl["has_tool_loop"].to_pylist(),
            "max_line_rep_ratio": scatter_tbl["max_line_rep_ratio"].to_pylist(),
            "error_type": scatter_tbl["error_type"].to_pylist(),
            "mean_entropy": scatter_tbl["mean_entropy"].to_pylist(),
        }
        if scatter_tbl.num_rows
        else {}
    )

    findings: list[dict[str, Any]] = []
    for qid, col in (
        ("S5", "verification_status"),
        ("R3", "root_cause_bucket"),
        ("S3", "plan_quality"),
    ):
        for row in _clean_rows(tier12[qid].table.to_pylist()):
            label = str(row.get(col) or "")
            if label and label not in ("proper_verification", "healthy", "sound_plan"):
                findings.append(
                    {
                        "query_id": qid,
                        "trajectory_id": row.get("trajectory_id"),
                        "checkpoint_step": row.get("checkpoint_step"),
                        "step_number": row.get("step_number") or 1,
                        "label": label,
                        "span_start": row.get("span_start", 0),
                        "span_end": row.get("span_end", 0),
                        "span_text": row.get("span_text", ""),
                    }
                )

    root_matrix_counts: dict[tuple[str, str], dict[str, Any]] = {}
    for row in _clean_rows(tier12["R3"].table.to_pylist()):
        bucket = str(row.get("root_cause_bucket") or "training_capability")
        behavior = "Failed or Errored Rollout"
        if bucket == "infrastructure":
            behavior = "Timeout / Runtime Failure"
        elif bucket == "data_env_verifier":
            behavior = "Weak Verifier / Test Tampering"
        elif bucket == "policy_prompt_tool":
            behavior = "Search / Edit Loop Thrashing"
        elif bucket == "training_capability":
            behavior = "Plausible Reasoning, Buggy Edit"
        key = (behavior, bucket)
        slot = root_matrix_counts.setdefault(
            key,
            {
                "behavior": behavior,
                "bucket": bucket,
                "count": 0,
                "sample_quote": "",
                "sample_trajectory_id": "",
            },
        )
        slot["count"] += 1
        if not slot["sample_quote"] and row.get("span_text"):
            slot["sample_quote"] = str(row["span_text"])[:120]
            slot["sample_trajectory_id"] = str(row.get("trajectory_id") or "")

    novel_clusters: dict[str, dict[str, Any]] = {}
    for row in _clean_rows(tier12["D1"].table.to_pylist()):
        if row.get("issue_code") == "other_new_issue" and row.get("novel_label"):
            lbl = str(row["novel_label"])
            cluster = novel_clusters.setdefault(
                lbl, {"label": lbl, "count": 0, "trajectory_ids": []}
            )
            cluster["count"] += 1
            if len(cluster["trajectory_ids"]) < 10:
                cluster["trajectory_ids"].append(row.get("trajectory_id"))

    bundle = {
        "schema_version": "1.0.0",
        "snapshot_id": warehouse.snapshot_id(),
        "kv_backend": warehouse.kv.backend_name,
        "generated_at": time.time(),
        "meta": {
            "run_id": str(meta_row.get("run_id") or "run-0"),
            "num_trajectories": int(meta_row.get("num_trajectories") or 0),
            "num_steps": int(meta_row.get("num_steps") or 0),
            "checkpoints": checkpoints,
            "ckpt_a": ckpt_a,
            "ckpt_b": ckpt_b,
            "cache_stats": warehouse.kv.stats.to_dict(),
        },
        "monitoring": {
            "timeseries": _clean_rows(tier0["M1"].table.to_pylist()),
            "errors": _clean_rows(tier0["M2"].table.to_pylist()),
            "plateaus": _clean_rows(tier0["M3"].table.to_pylist()),
            "grpo": _clean_rows(tier0["M4"].table.to_pylist()),
        },
        "triage": {
            "errors": _clean_rows(tier0["T1"].table.to_pylist()),
            "long_outliers": _clean_rows(tier0["T2"].table.to_pylist()),
            "inefficient_winners": _clean_rows(tier0["T3"].table.to_pylist()),
            "flips": _clean_rows(tier0["T4"].table.to_pylist()),
            "plateau_slice": _clean_rows(tier0["T5"].table.to_pylist()),
            "scatter_points": scatter_compact,
        },
        "stages": {
            "budget": _clean_rows(tier0["S1"].table.to_pylist()),
            "planning": _clean_rows(tier12["S3"].table.to_pylist())[:100],
            "execution": _clean_rows(tier12["S4"].table.to_pylist())[:100],
            "verification": _clean_rows(tier12["S5"].table.to_pylist())[:100],
        },
        "loops": {
            "tool_loops": _clean_rows(tier0["L2"].table.to_pylist()),
            "trends": _clean_rows(tier0["L4"].table.to_pylist()),
            "token_loops": _clean_rows(tier12["L1"].table.to_pylist())[:100],
        },
        "root_cause": {
            "infra_bursts": _clean_rows(tier0["R1"].table.to_pylist()),
            "matrix": sorted(root_matrix_counts.values(), key=lambda x: -x["count"]),
            "verifier_shortcuts": sorted(
                _clean_rows(tier12["R4"].table.to_pylist()),
                key=lambda x: -float(x.get("shortcut_score") or 0.0),
            )[:50],
            "findings": findings[:300],
        },
        "checkpoint_diff": {
            "scoreboard": _clean_rows(tier0["C1"].table.to_pylist()),
            "pairs": _clean_rows(tier0["T4"].table.to_pylist())[:50],
        },
        "discovery": {
            "clusters": sorted(novel_clusters.values(), key=lambda x: -x["count"]),
        },
        "calibration": _compute_calibration_summary(warehouse, findings),
        "query_costs": [ex.cost_summary() for ex in active_runner.executions],
        "layout": layout
        or {
            "title": "RL Trajectory Audit",
            "tabs": ["overview", "triage", "diagnostics", "diff", "calibration"],
        },
    }

    bundle_path = out / "dashboard_bundle.json"
    raw_bytes = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
    bundle_path.write_bytes(raw_bytes)
    gz_path = out / "dashboard_bundle.json.gz"
    gz_path.write_bytes(gzip.compress(raw_bytes, compresslevel=6))
    return bundle_path


def default_ui_dist_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "ui" / "dist"


def make_http_server(
    warehouse: IcebergTraceWarehouse,
    bundle_dir: Path,
    *,
    ui_dist_dir: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> socketserver.ThreadingTCPServer:
    """Create a threaded HTTP server for the hardcoded UI + O(1) trajectory API."""
    dist = ui_dist_dir or default_ui_dist_dir()
    bundle_bytes = (bundle_dir / "dashboard_bundle.json").read_bytes()
    bundle_gz = (bundle_dir / "dashboard_bundle.json.gz").read_bytes()
    bundle_obj = json.loads(bundle_bytes.decode("utf-8"))
    findings = bundle_obj.get("root_cause", {}).get("findings", [])

    class AuditHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            data = json.dumps(payload, separators=(",", ":"), default=str).encode(
                "utf-8"
            )
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/health":
                self._send_json(
                    {
                        "ok": True,
                        "snapshot_id": warehouse.snapshot_id(),
                        "kv_backend": warehouse.kv.backend_name,
                        "cache_stats": warehouse.kv.stats.to_dict(),
                    }
                )
                return
            if path == "/api/bundle":
                accept_gz = "gzip" in (self.headers.get("Accept-Encoding") or "")
                body = bundle_gz if accept_gz else bundle_bytes
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                if accept_gz:
                    self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/api/trajectory/"):
                traj_id = unquote(path[len("/api/trajectory/") :])
                t0 = time.perf_counter()
                trace = warehouse.fetch_trajectory(traj_id)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if trace is None:
                    self._send_json({"error": "trajectory not found"}, status=404)
                    return
                trace["fetch_ms"] = round(dt_ms, 2)
                self._send_json(trace)
                return
            if path == "/api/labels":
                self._send_json(_compute_calibration_summary(warehouse, findings))
                return

            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            asset = dist / rel
            if not asset.is_file():
                asset = dist / "index.html"
            if asset.is_file():
                mime, _ = mimetypes.guess_type(str(asset))
                raw = asset.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(
                {"error": "UI dist not built; run pnpm build in ui/"}, status=404
            )

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/labels":
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                warehouse.kv.put_human_label(
                    str(body.get("query_id") or "S5"),
                    str(body.get("item_id") or body["trajectory_id"]),
                    str(body["trajectory_id"]),
                    str(body["human_label"]),
                    str(body.get("notes") or ""),
                )
                self._send_json(_compute_calibration_summary(warehouse, findings))
                return
            self._send_json({"error": "not found"}, status=404)

    class ReusableServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True

    return ReusableServer((host, port), AuditHandler)
