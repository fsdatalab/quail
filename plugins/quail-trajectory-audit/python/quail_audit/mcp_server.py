"""Stdio MCP server exposing RL trajectory audit tools to coding agents."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from quail_audit.bundle import build_dashboard_bundle
from quail_audit.catalog import load_query_catalog
from quail_audit.ingest import open_traces
from quail_audit.runner import AuditRunner

TOOLS = [
    {
        "name": "open_traces",
        "description": "Auto-detect trace format (Harbor, OTEL, OpenHands, veRL, custom) and incrementally ingest new files into Iceberg + SlateDB.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_uri": {"type": "string"},
                "warehouse_dir": {"type": "string"},
                "mapping_path": {"type": "string"},
            },
            "required": ["source_uri"],
        },
    },
    {
        "name": "list_queries",
        "description": "List all 24 parameterized RL trajectory audit queries with tiers and families.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "explain_query",
        "description": "Run EXPLAIN budget gate for an audit query without running the GPU.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "warehouse_dir": {"type": "string"},
                "query_id": {"type": "string"},
                "params": {"type": "object"},
            },
            "required": ["warehouse_dir", "query_id"],
        },
    },
    {
        "name": "run_audit",
        "description": "Execute Tier 0 monitoring/triage or targeted Tier 1/2 Quail queries with SlateDB caching.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "warehouse_dir": {"type": "string"},
                "query_ids": {"type": "array", "items": {"type": "string"}},
                "params": {"type": "object"},
                "allow_heuristic_fallback": {"type": "boolean"},
            },
            "required": ["warehouse_dir"],
        },
    },
    {
        "name": "fetch_trajectory",
        "description": "O(1) point fetch of one complete trajectory with steps, thinking, and tool results.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "warehouse_dir": {"type": "string"},
                "trajectory_id": {"type": "string"},
            },
            "required": ["warehouse_dir", "trajectory_id"],
        },
    },
    {
        "name": "record_human_label",
        "description": "Persist a human calibration label into SlateDB/SQLite for J1 TPR/TNR/kappa computation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "warehouse_dir": {"type": "string"},
                "query_id": {"type": "string"},
                "item_id": {"type": "string"},
                "trajectory_id": {"type": "string"},
                "human_label": {"type": "string"},
                "notes": {"type": "string"},
            },
            "required": [
                "warehouse_dir",
                "query_id",
                "item_id",
                "trajectory_id",
                "human_label",
            ],
        },
    },
    {
        "name": "export_dashboard",
        "description": "Export a compact (<500 KB) dashboard_bundle.json and layout manifest for the hardcoded UI.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "warehouse_dir": {"type": "string"},
                "output_dir": {"type": "string"},
                "layout": {"type": "object"},
                "allow_heuristic_fallback": {"type": "boolean"},
            },
            "required": ["warehouse_dir", "output_dir"],
        },
    },
]


def handle_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Dispatch one MCP tool invocation and return a JSON-serializable dict."""
    if name == "list_queries":
        catalog = load_query_catalog()
        return {
            "queries": [
                {
                    "query_id": spec.query_id,
                    "tier": spec.tier,
                    "family": spec.family,
                    "title": spec.title,
                }
                for spec in catalog.values()
            ]
        }

    if name == "open_traces":
        wh, det, rep = open_traces(
            arguments["source_uri"],
            warehouse_dir=arguments.get("warehouse_dir"),
            mapping_path=arguments.get("mapping_path"),
        )
        try:
            return {
                "warehouse_dir": str(wh.root),
                "detection": det.to_dict(),
                "ingest": rep.to_dict(),
                "table_stats": wh.table_stats(),
                "kv_backend": wh.kv.backend_name,
            }
        finally:
            wh.close()

    from quail_audit.storage.iceberg import IcebergTraceWarehouse

    warehouse_dir = Path(arguments["warehouse_dir"])
    with IcebergTraceWarehouse(warehouse_dir) as wh:
        if name == "fetch_trajectory":
            trace = wh.fetch_trajectory(arguments["trajectory_id"])
            return {"trajectory": trace}

        if name == "record_human_label":
            rec = wh.kv.put_human_label(
                arguments["query_id"],
                arguments["item_id"],
                arguments["trajectory_id"],
                arguments["human_label"],
                arguments.get("notes", ""),
            )
            return {
                "saved": rec,
                "total_labels": len(wh.kv.list_human_labels(arguments["query_id"])),
            }

        runner = AuditRunner(wh)
        if name == "explain_query":
            check = runner.explain(arguments["query_id"], arguments.get("params"))
            return {"budget": check.to_dict(), "explain": check.explain_text}

        if name == "run_audit":
            qids = arguments.get("query_ids") or [
                "M1",
                "M2",
                "M3",
                "M4",
                "T1",
                "T2",
                "T3",
                "L2",
                "L4",
                "R1",
            ]
            params = arguments.get("params") or {}
            fallback = bool(arguments.get("allow_heuristic_fallback", False))
            out = {}
            costs = []
            for qid in qids:
                res = runner.run_query(
                    qid, params=params, allow_heuristic_fallback=fallback
                )
                out[qid] = res.table.slice(0, 200).to_pylist()
                costs.append(res.cost_summary())
            return {
                "results": out,
                "costs": costs,
                "cache_stats": wh.kv.stats.to_dict(),
            }

        if name == "export_dashboard":
            bundle_path = build_dashboard_bundle(
                wh,
                Path(arguments["output_dir"]),
                layout=arguments.get("layout"),
                allow_heuristic_fallback=bool(
                    arguments.get("allow_heuristic_fallback", True)
                ),
            )
            return {"bundle_path": str(bundle_path), "snapshot_id": wh.snapshot_id()}

    raise ValueError(f"unknown tool: {name}")


def run_stdio_server() -> None:
    """Serve JSON-RPC 2.0 MCP requests over stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        req_id = req.get("id")
        method = req.get("method")
        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "quail-trajectory-audit",
                        "version": "0.1.0",
                    },
                }
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                params = req.get("params") or {}
                payload = handle_tool_call(
                    params["name"], params.get("arguments") or {}
                )
                result = {
                    "content": [
                        {"type": "text", "text": json.dumps(payload, default=str)}
                    ]
                }
            else:
                result = {}
            resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
