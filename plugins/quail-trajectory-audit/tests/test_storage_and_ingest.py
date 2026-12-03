"""Tests for Iceberg storage, SlateDB/SQLite KV caching, and 5-format auto-detection."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from quail_audit.detect import detect_source
from quail_audit.ingest import IcebergRolloutWriter, ingest_source, open_traces
from quail_audit.planted import export_planted_otel_jsonl
from quail_audit.storage.iceberg import IcebergTraceWarehouse


def test_harbor_dir_autodetect_watermark_and_o1_fetch(tmp_path: Path) -> None:
    trial_dir = tmp_path / "harbor_job" / "trial_001"
    (trial_dir / "agent").mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "job_id": "harbor-exp-1",
                "task_name": "django__django-1234",
                "trial_name": "trial_001",
                "verifier_result": {"rewards": {"reward": 1.0}},
                "wall_seconds": 14.2,
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.7",
                "session_id": "trial_001",
                "steps": [
                    {
                        "step_id": 1,
                        "source": "agent",
                        "reasoning_content": "Search for parse_config.",
                        "message": "Running grep.",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function_name": "grep",
                                "arguments": {"command": "grep -r parse_config src/"},
                            }
                        ],
                        "observation": {
                            "results": [
                                {
                                    "source_call_id": "call_1",
                                    "content": "src/parser.py:42",
                                    "is_error": False,
                                }
                            ]
                        },
                    },
                    {
                        "step_id": 2,
                        "source": "agent",
                        "reasoning_content": "Run test suite.",
                        "message": "Tests passed.",
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "function_name": "bash",
                                "arguments": {"command": "pytest tests/test_parser.py"},
                            }
                        ],
                        "observation": {
                            "results": [
                                {
                                    "source_call_id": "call_2",
                                    "content": "3 passed",
                                    "is_error": False,
                                }
                            ]
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    wh, det, rep = open_traces(tmp_path / "harbor_job", warehouse_dir=tmp_path / "wh")
    try:
        assert det.source_format == "harbor_dir"
        assert det.grouping_columns["trajectory_id"] == "trial_name"
        assert rep.trajectories_ingested == 1
        assert rep.steps_ingested == 2
        assert rep.tool_calls_ingested == 2

        rep2 = ingest_source(tmp_path / "harbor_job", wh)
        assert rep2.files_skipped_watermark == 1
        assert rep2.files_ingested == 0

        fetched = wh.fetch_trajectory("trial_001")
        assert fetched is not None
        assert fetched["task_id"] == "django__django-1234"
        assert len(fetched["steps"]) == 2
        assert fetched["steps"][0]["tool_calls"][0]["output"] == "src/parser.py:42"
    finally:
        wh.close()


def test_otel_flat_spans_autodetect_and_grouping(tmp_path: Path) -> None:
    otel_path = export_planted_otel_jsonl(tmp_path / "otel_spans.jsonl", num_traces=12)
    wh, det, rep = open_traces(otel_path, warehouse_dir=tmp_path / "wh_otel")
    try:
        assert det.source_format == "otel_spans"
        assert det.grouping_columns["trajectory_id"] == "trace_id"
        assert rep.trajectories_ingested == 12
        assert rep.steps_ingested == 24
        fetched = wh.fetch_trajectory("otel-trace-0003")
        assert fetched is not None
        assert fetched["run_id"] == "otel-exp-1"
        assert len(fetched["steps"]) == 2
    finally:
        wh.close()


def test_openhands_verl_and_custom_mapping_detection(tmp_path: Path) -> None:
    oh_path = tmp_path / "openhands.parquet"
    pq.write_table(
        pa.table(
            {
                "trajectory_id": ["oh-1"],
                "instance_id": ["sympy__sympy-1"],
                "repo": ["sympy/sympy"],
                "resolved": [1],
                "trajectory": [
                    json.dumps(
                        [
                            {"role": "assistant", "content": "Checking code."},
                        ]
                    )
                ],
            }
        ),
        oh_path,
    )
    assert detect_source(oh_path).source_format == "openhands"

    verl_path = tmp_path / "verl.parquet"
    pq.write_table(
        pa.table(
            {
                "rollout_uid": ["v-1"],
                "rl_step": [120],
                "prompt_group": ["pg-1"],
                "instance_id": ["moto__moto-1"],
                "reward": [1.0],
                "entropy": [0.42],
                "messages": [json.dumps([{"role": "assistant", "content": "Fixed."}])],
            }
        ),
        verl_path,
    )
    verl_det = detect_source(verl_path)
    assert verl_det.source_format == "verl_grpo"
    assert verl_det.grouping_columns["checkpoint_step"] == "rl_step"
    assert verl_det.grouping_columns["group_id"] == "prompt_group"

    custom_path = tmp_path / "custom.jsonl"
    custom_path.write_text(
        json.dumps(
            {"my_id": "c-1", "my_task": "t-9", "my_score": 1.0, "my_log": "done"}
        )
        + "\n",
        encoding="utf-8",
    )
    mapping_path = tmp_path / "mapping.yaml"
    mapping_path.write_text(
        "trajectory_col: my_id\ntask_col: my_task\nreward_col: my_score\ncontent_col: my_log\n",
        encoding="utf-8",
    )
    wh, cdet, crep = open_traces(
        custom_path, warehouse_dir=tmp_path / "wh_custom", mapping_path=mapping_path
    )
    try:
        assert cdet.source_format == "custom_mapping"
        assert crep.trajectories_ingested == 1
        assert wh.fetch_trajectory("c-1") is not None
    finally:
        wh.close()


def test_iceberg_incremental_append_and_point_lookup_latency(tmp_path: Path) -> None:
    with IcebergTraceWarehouse(tmp_path / "wh") as wh:
        writer = IcebergRolloutWriter(wh, run_id="rl-run-1")
        snap0 = wh.snapshot_id()
        batch1 = [
            {
                "trajectory_id": f"t-{i:04d}",
                "task_id": f"task-{i % 20}",
                "reward": 1.0 if i % 2 == 0 else 0.0,
                "messages": [{"role": "assistant", "content": f"Step for trace {i}"}],
            }
            for i in range(200)
        ]
        writer.append_checkpoint(100, batch1)
        snap1 = wh.snapshot_id()
        assert snap1 != snap0

        latencies = []
        for idx in range(0, 200, 10):
            t0 = time.perf_counter()
            row = wh.fetch_trajectory(f"t-{idx:04d}")
            latencies.append((time.perf_counter() - t0) * 1000.0)
            assert row is not None
        assert statistics.median(latencies) < 15.0
