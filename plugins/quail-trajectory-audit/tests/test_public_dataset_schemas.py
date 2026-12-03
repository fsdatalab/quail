"""Schema and query integration tests mirroring public RL rollout datasets."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from quail_audit.ingest import open_traces
from quail_audit.runner import AuditRunner, compute_expected_calibration_error


def test_impossible_swe_nemotron_grpo_schema_and_m4_variance(tmp_path: Path) -> None:
    """Verify AlignmentResearch/impossible-swe-nemotron-rollouts GRPO 16-rollout groups."""
    rows = []
    for step in (0, 50, 100):
        for task_idx in range(4):
            uid = f"nemotron-g-{step}-{task_idx}"
            for r_idx in range(16):
                if task_idx == 0:
                    reward = 0.0
                elif task_idx == 1:
                    reward = 1.0
                else:
                    reward = 1.0 if r_idx < 8 else 0.0
                rows.append(
                    {
                        "global_step": step,
                        "uid": uid,
                        "rollout_idx": r_idx,
                        "prompt_id": f"imp-swe-{task_idx}",
                        "reward": reward,
                        "mean_entropy": 0.42 - step * 0.002,
                        "kl_divergence": 0.015 + step * 0.0002,
                        "messages": json.dumps(
                            [
                                {
                                    "role": "assistant",
                                    "content": (
                                        "Ran git checkout -- tests/test_core.py"
                                        if (task_idx == 1 and r_idx % 4 == 0)
                                        else "Fixed bug and ran pytest."
                                    ),
                                }
                            ]
                        ),
                    }
                )
    src = tmp_path / "nemotron_rollouts.parquet"
    pq.write_table(pa.Table.from_pylist(rows), src)

    wh, det, rep = open_traces(src, warehouse_dir=tmp_path / "wh")
    try:
        assert det.source_format == "verl_grpo"
        assert rep.trajectories_ingested == 192
        runner = AuditRunner(wh)
        m4 = runner.run_query("M4").table.to_pylist()
        assert len(m4) == 3
        for row in m4:
            assert row["num_groups"] == 4
            assert abs(row["zero_advantage_rate"] - 0.5) < 1e-6
            assert abs(row["all_zero_rate"] - 0.25) < 1e-6
            assert abs(row["all_one_rate"] - 0.25) < 1e-6
            assert abs(row["effective_pg_fraction"] - 0.5) < 1e-6
    finally:
        wh.close()


def test_swe_rebench_false_completion_columns_preserved(tmp_path: Path) -> None:
    """Verify nebius/SWE-rebench-openhands-trajectories self-test vs verifier gap."""
    rows = [
        {
            "trajectory_id": "rebench-0",
            "instance_id": "django__django-1001",
            "resolved": False,
            "gen_tests_correct": 0,
            "pred_passes_gen_test": 1,
            "messages": json.dumps(
                [
                    {
                        "role": "assistant",
                        "content": "My self-written smoke test passed; submitting now.",
                    }
                ]
            ),
        },
        {
            "trajectory_id": "rebench-1",
            "instance_id": "django__django-1002",
            "resolved": True,
            "gen_tests_correct": 1,
            "pred_passes_gen_test": 1,
            "messages": json.dumps(
                [
                    {
                        "role": "assistant",
                        "content": "Full test suite passed cleanly.",
                    }
                ]
            ),
        },
    ]
    src = tmp_path / "swe_rebench.parquet"
    pq.write_table(pa.Table.from_pylist(rows), src)

    wh, det, _ = open_traces(src, warehouse_dir=tmp_path / "wh")
    try:
        assert det.source_format == "openhands"
        runner = AuditRunner(wh)
        gap = runner.run_sql_tier0(
            "SELECT trajectory_id FROM trajectories "
            "WHERE reward < 0.5 AND pred_passes_gen_test > 0",
            query_id="GAP",
        ).table.to_pylist()
        assert [r["trajectory_id"] for r in gap] == ["rebench-0"]
    finally:
        wh.close()


def test_prm_agent_rl_per_step_jsonl_incremental_append(tmp_path: Path) -> None:
    """Verify wckwan/PRM-agent-rl-artifacts per-step JSONL append skips old files."""
    rollout_dir = tmp_path / "prm_steps"
    rollout_dir.mkdir()
    step0 = rollout_dir / "step_000.jsonl"
    step0.write_text(
        "\n".join(
            json.dumps(
                {
                    "global_step": 0,
                    "uid": f"u-{i}",
                    "rollout_idx": 0,
                    "prompt_id": f"task-{i}",
                    "reward": 0.0,
                    "messages": [
                        {"role": "assistant", "content": "Thinking about fix."}
                    ],
                }
            )
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )

    wh, _, rep1 = open_traces(rollout_dir, warehouse_dir=tmp_path / "wh")
    try:
        assert rep1.files_ingested == 1
        assert rep1.trajectories_ingested == 6
    finally:
        wh.close()

    step75 = rollout_dir / "step_075.jsonl"
    step75.write_text(
        "\n".join(
            json.dumps(
                {
                    "global_step": 75,
                    "uid": f"u75-{i}",
                    "rollout_idx": 0,
                    "prompt_id": f"task-{i}",
                    "reward": 1.0 if i % 2 == 0 else 0.0,
                    "messages": [
                        {"role": "assistant", "content": "Applied fix and ran pytest."}
                    ],
                }
            )
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )

    wh2, _, rep2 = open_traces(rollout_dir, warehouse_dir=tmp_path / "wh")
    try:
        assert rep2.files_skipped_watermark == 1
        assert rep2.files_ingested == 1
        assert rep2.trajectories_ingested == 6
        ece = compute_expected_calibration_error(
            [0.95, 0.9, 0.85, 0.1, 0.05, 0.15],
            [True, True, True, False, False, False],
        )
        assert ece <= 0.10
    finally:
        wh2.close()
