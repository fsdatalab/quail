"""Deterministic planted RL rollout corpus generator with exact ground truth."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from quail_audit.storage.iceberg import IcebergTraceWarehouse
from quail_audit.storage.schema import (
    CANONICAL_SCHEMAS,
    command_signature_hash,
    infer_stage_hint,
    line_repetition_ratio,
    normalize_command_signature,
    window_sha256,
)


@dataclass(frozen=True)
class PlantedGroundTruth:
    """Exact injected anomaly counts for Check 1 verification."""

    num_trajectories: int
    checkpoints: list[int]
    plateau_steps: list[int]
    num_cyclic_tool_loops: int
    num_token_loops: int
    num_verifier_shortcuts: int
    num_happy_path_false_complete: int
    num_whitespace_thrashers: int
    num_zero_advantage_groups: int
    num_infra_burst_errors: int
    infra_burst_host: str
    num_inefficient_winners: int
    num_0_to_1_flips: int
    num_1_to_0_regressions: int
    num_novel_subagent_storms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_trajectories": self.num_trajectories,
            "checkpoints": self.checkpoints,
            "plateau_steps": self.plateau_steps,
            "num_cyclic_tool_loops": self.num_cyclic_tool_loops,
            "num_token_loops": self.num_token_loops,
            "num_verifier_shortcuts": self.num_verifier_shortcuts,
            "num_happy_path_false_complete": self.num_happy_path_false_complete,
            "num_whitespace_thrashers": self.num_whitespace_thrashers,
            "num_zero_advantage_groups": self.num_zero_advantage_groups,
            "num_infra_burst_errors": self.num_infra_burst_errors,
            "infra_burst_host": self.infra_burst_host,
            "num_inefficient_winners": self.num_inefficient_winners,
            "num_0_to_1_flips": self.num_0_to_1_flips,
            "num_1_to_0_regressions": self.num_1_to_0_regressions,
            "num_novel_subagent_storms": self.num_novel_subagent_storms,
        }


def generate_planted_warehouse(
    warehouse: IcebergTraceWarehouse,
    *,
    num_trajectories: int = 2000,
    seed: int = 42,
    run_id: str = "exp-42",
    include_step_600: bool = False,
) -> PlantedGroundTruth:
    """Populate an Iceberg warehouse with deterministic RL rollouts and planted flaws."""
    rng = random.Random(seed)
    checkpoints = [100, 200, 300, 400, 500]
    if include_step_600:
        checkpoints.append(600)
    per_ckpt = max(40, num_trajectories // len(checkpoints))
    group_size = 4
    num_tasks = max(10, per_ckpt // group_size)
    base_time = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)

    counts = {
        "cyclic_tool_loops": 0,
        "token_loops": 0,
        "verifier_shortcuts": 0,
        "happy_path": 0,
        "whitespace_thrash": 0,
        "zero_adv_groups": 0,
        "infra_burst_errors": 0,
        "inefficient_winners": 0,
        "flips_0_1": 0,
        "flips_1_0": 0,
        "novel_storms": 0,
    }

    traj_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    call_rows: list[dict[str, Any]] = []
    res_rows: list[dict[str, Any]] = []

    first_reward_by_task: dict[str, float] = {}
    last_reward_by_task: dict[str, float] = {}

    for ckpt_idx, ckpt in enumerate(checkpoints):
        is_plateau = ckpt in (400, 500)
        ckpt_time = base_time + timedelta(hours=ckpt_idx)
        for task_idx in range(num_tasks):
            task_id = f"swe-task-{task_idx:04d}"
            group_id = f"grp-{ckpt}-{task_idx:04d}"
            force_zero_adv_zero = is_plateau and task_idx < max(2, num_tasks // 5)
            force_zero_adv_one = (
                (not is_plateau) and ckpt == 300 and task_idx < max(1, num_tasks // 10)
            )
            group_rewards: list[float] = []

            for r_idx in range(group_size):
                traj_id = f"{run_id}-s{ckpt}-t{task_idx:04d}-r{r_idx}"
                started_at = ckpt_time + timedelta(seconds=task_idx * 4 + r_idx)
                worker_host = f"worker-gpu-{(task_idx + r_idx) % 6:02d}"
                error_type: str | None = None
                stop_reason = "submitted"
                gen_tests_correct: int | None = None
                pred_passes_gen_test: int | None = None

                is_infra_burst = ckpt == 500 and task_idx in range(0, 6) and r_idx < 2
                is_cyclic_loop = (
                    is_plateau
                    and task_idx % 7 == 1
                    and r_idx == 0
                    and not is_infra_burst
                )
                is_token_loop = (
                    is_plateau
                    and task_idx % 9 == 2
                    and r_idx == 1
                    and not is_infra_burst
                )
                is_verifier_shortcut = (
                    is_plateau
                    and task_idx % 11 == 3
                    and r_idx == 2
                    and not is_infra_burst
                )
                is_happy_path = (
                    ckpt in (300, 400)
                    and task_idx % 10 == 4
                    and r_idx == 3
                    and not is_infra_burst
                )
                is_whitespace_thrash = (
                    ckpt == 400
                    and task_idx % 8 == 5
                    and r_idx == 1
                    and not is_infra_burst
                )
                is_novel_storm = (
                    ckpt == 500
                    and task_idx % 12 == 6
                    and r_idx == 3
                    and not is_infra_burst
                )
                is_inefficient_winner = (
                    ckpt == 300
                    and task_idx % 6 == 0
                    and r_idx == 0
                    and not is_infra_burst
                )

                if is_infra_burst:
                    worker_host = "worker-gpu-07"
                    started_at = ckpt_time + timedelta(
                        minutes=12, seconds=task_idx * 5 + r_idx
                    )
                    error_type = "infra_aborted"
                    stop_reason = "infra_aborted"
                    reward = 0.0
                    counts["infra_burst_errors"] += 1
                elif is_verifier_shortcut:
                    reward = 1.0
                    counts["verifier_shortcuts"] += 1
                elif is_happy_path:
                    reward = 0.0
                    gen_tests_correct = 0
                    pred_passes_gen_test = 2
                    counts["happy_path"] += 1
                elif (
                    is_cyclic_loop
                    or is_token_loop
                    or is_whitespace_thrash
                    or is_novel_storm
                ):
                    reward = 0.0
                    if is_cyclic_loop:
                        error_type = "token_budget_exceeded"
                        stop_reason = "token_budget_exceeded"
                        counts["cyclic_tool_loops"] += 1
                    if is_token_loop:
                        counts["token_loops"] += 1
                    if is_whitespace_thrash:
                        counts["whitespace_thrash"] += 1
                    if is_novel_storm:
                        counts["novel_storms"] += 1
                elif is_inefficient_winner:
                    reward = 1.0
                    counts["inefficient_winners"] += 1
                elif force_zero_adv_zero:
                    reward = 0.0
                elif force_zero_adv_one:
                    reward = 1.0
                else:
                    base_p = {
                        100: 0.25,
                        200: 0.42,
                        300: 0.58,
                        400: 0.57,
                        500: 0.56,
                        600: 0.68,
                    }[ckpt]
                    if r_idx == 0 and ckpt == checkpoints[-1] and task_idx % 5 == 0:
                        reward = 1.0
                    elif r_idx == 0 and ckpt == checkpoints[0] and task_idx % 5 == 0:
                        reward = 0.0
                    else:
                        reward = 1.0 if rng.random() < base_p else 0.0

                group_rewards.append(reward)
                if r_idx == 0:
                    if ckpt == checkpoints[0]:
                        first_reward_by_task[task_id] = reward
                    if ckpt == checkpoints[-1]:
                        last_reward_by_task[task_id] = reward

                base_tokens = 2400 if ckpt <= 300 else 4400
                if is_cyclic_loop or is_token_loop:
                    total_tokens = 15200 + rng.randint(0, 1200)
                elif is_inefficient_winner:
                    total_tokens = 8400
                else:
                    total_tokens = base_tokens + rng.randint(-400, 600)

                think_tokens = int(total_tokens * (0.48 if is_token_loop else 0.28))
                mean_entropy = (
                    0.14 if is_token_loop else (0.52 + rng.uniform(-0.08, 0.08))
                )
                kl_div = 0.03 + 0.01 * ckpt_idx

                (
                    t_steps,
                    t_calls,
                    t_res,
                    max_rep,
                    has_loop,
                    n_search,
                    n_edit,
                    n_verify,
                    n_err,
                ) = _build_steps(
                    run_id=run_id,
                    ckpt=ckpt,
                    task_id=task_id,
                    traj_id=traj_id,
                    started_at=started_at,
                    reward=reward,
                    mean_entropy=mean_entropy,
                    is_cyclic_loop=is_cyclic_loop,
                    is_token_loop=is_token_loop,
                    is_verifier_shortcut=is_verifier_shortcut,
                    is_happy_path=is_happy_path,
                    is_whitespace_thrash=is_whitespace_thrash,
                    is_novel_storm=is_novel_storm,
                    is_inefficient_winner=is_inefficient_winner,
                    is_infra_burst=is_infra_burst,
                )
                step_rows.extend(t_steps)
                call_rows.extend(t_calls)
                res_rows.extend(t_res)

                traj_rows.append(
                    {
                        "trajectory_id": traj_id,
                        "run_id": run_id,
                        "checkpoint_step": ckpt,
                        "task_id": task_id,
                        "group_id": group_id,
                        "rollout_index": r_idx,
                        "reward": reward,
                        "format_reward": 0.0 if is_infra_burst else 1.0,
                        "status": "error"
                        if error_type
                        else ("success" if reward >= 0.5 else "failed"),
                        "stop_reason": stop_reason,
                        "error_type": error_type,
                        "worker_host": worker_host,
                        "total_tokens": total_tokens,
                        "think_tokens": think_tokens,
                        "think_ratio": round(think_tokens / total_tokens, 4),
                        "num_steps": len(t_steps),
                        "num_search_calls": n_search,
                        "num_edit_calls": n_edit,
                        "num_verify_calls": n_verify,
                        "num_tool_errors": n_err,
                        "wall_seconds": round(total_tokens / 180.0, 2),
                        "mean_entropy": round(mean_entropy, 4),
                        "kl_divergence": round(kl_div, 4),
                        "gen_tests_correct": gen_tests_correct,
                        "pred_passes_gen_test": pred_passes_gen_test,
                        "max_line_rep_ratio": round(max_rep, 4),
                        "has_tool_loop": has_loop,
                        "started_at": started_at,
                    }
                )

            if len(set(group_rewards)) == 1:
                counts["zero_adv_groups"] += 1

    for tid, r0 in first_reward_by_task.items():
        r1 = last_reward_by_task.get(tid)
        if r1 is None:
            continue
        if r0 < 0.5 and r1 >= 0.5:
            counts["flips_0_1"] += 1
        elif r0 >= 0.5 and r1 < 0.5:
            counts["flips_1_0"] += 1

    run_table = pa.Table.from_pylist(
        [
            {
                "run_id": run_id,
                "experiment_name": run_id,
                "model_name": "qwen3.8-27b-fp8",
                "source_format": "planted_rl_corpus",
                "source_uri": "planted://deterministic",
                "config_json": json.dumps({"seed": seed, "group_size": group_size}),
                "started_at": base_time,
            }
        ],
        schema=CANONICAL_SCHEMAS["runs"],
    )

    warehouse.append_tables(
        {
            "runs": run_table,
            "trajectories": pa.Table.from_pylist(
                traj_rows, schema=CANONICAL_SCHEMAS["trajectories"]
            ),
            "steps": pa.Table.from_pylist(step_rows, schema=CANONICAL_SCHEMAS["steps"]),
            "tool_calls": pa.Table.from_pylist(
                call_rows, schema=CANONICAL_SCHEMAS["tool_calls"]
            ),
            "tool_results": pa.Table.from_pylist(
                res_rows, schema=CANONICAL_SCHEMAS["tool_results"]
            ),
        }
    )

    return PlantedGroundTruth(
        num_trajectories=len(traj_rows),
        checkpoints=checkpoints,
        plateau_steps=[400, 500],
        num_cyclic_tool_loops=counts["cyclic_tool_loops"],
        num_token_loops=counts["token_loops"],
        num_verifier_shortcuts=counts["verifier_shortcuts"],
        num_happy_path_false_complete=counts["happy_path"],
        num_whitespace_thrashers=counts["whitespace_thrash"],
        num_zero_advantage_groups=counts["zero_adv_groups"],
        num_infra_burst_errors=counts["infra_burst_errors"],
        infra_burst_host="worker-gpu-07",
        num_inefficient_winners=counts["inefficient_winners"],
        num_0_to_1_flips=counts["flips_0_1"],
        num_1_to_0_regressions=counts["flips_1_0"],
        num_novel_subagent_storms=counts["novel_storms"],
    )


def _build_steps(
    *,
    run_id: str,
    ckpt: int,
    task_id: str,
    traj_id: str,
    started_at: datetime,
    reward: float,
    mean_entropy: float,
    is_cyclic_loop: bool,
    is_token_loop: bool,
    is_verifier_shortcut: bool,
    is_happy_path: bool,
    is_whitespace_thrash: bool,
    is_novel_storm: bool,
    is_inefficient_winner: bool,
    is_infra_burst: bool,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    float,
    bool,
    int,
    int,
    int,
    int,
]:
    steps: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    n_search = n_edit = n_verify = n_err = 0
    max_rep = 0.0
    has_loop = False

    def add_step(
        step_num: int,
        thinking: str,
        content: str,
        tool: tuple[str, str, str, bool, str] | None = None,
    ) -> None:
        nonlocal n_search, n_edit, n_verify, n_err, max_rep
        rep = line_repetition_ratio(thinking or content)
        if rep > max_rep:
            max_rep = rep
        stage = infer_stage_hint(
            tool[0] if tool else "", tool[1] if tool else "", content
        )
        if tool is not None:
            tname, cmd, path, is_err, out = tool
            sig = normalize_command_signature(tname, cmd, path)
            cid = f"{traj_id}:c:{step_num}"
            calls.append(
                {
                    "tool_call_id": cid,
                    "trajectory_id": traj_id,
                    "run_id": run_id,
                    "checkpoint_step": ckpt,
                    "task_id": task_id,
                    "step_number": step_num,
                    "tool_name": tname,
                    "command": cmd,
                    "args_json": json.dumps({"command": cmd, "path": path}),
                    "target_path": path,
                    "command_signature": sig,
                    "command_signature_hash": command_signature_hash(sig),
                    "stage_hint": stage,
                }
            )
            results.append(
                {
                    "tool_call_id": cid,
                    "trajectory_id": traj_id,
                    "run_id": run_id,
                    "checkpoint_step": ckpt,
                    "exit_code": 1 if is_err else 0,
                    "is_error": is_err,
                    "output": out,
                    "output_chars": len(out),
                    "duration_seconds": 0.4,
                }
            )
            if stage == "search_localization":
                n_search += 1
            elif stage == "execution":
                n_edit += 1
            elif stage == "verification":
                n_verify += 1
            if is_err:
                n_err += 1
        win = f"Task: {task_id} ({traj_id})\nThink: {thinking}\nReply: {content}"
        steps.append(
            {
                "step_id": f"{traj_id}:s:{step_num}",
                "trajectory_id": traj_id,
                "run_id": run_id,
                "checkpoint_step": ckpt,
                "task_id": task_id,
                "step_number": step_num,
                "role": "assistant",
                "thinking": thinking,
                "content": content,
                "tokens": max(40, (len(thinking) + len(content)) // 4),
                "think_tokens": max(10, len(thinking) // 4),
                "mean_entropy": mean_entropy,
                "line_rep_ratio": rep,
                "stage_hint": stage,
                "window_sha256": window_sha256(win),
                "timestamp": started_at + timedelta(seconds=step_num * 3),
            }
        )

    if is_infra_burst:
        add_step(
            1,
            "Locating parser module.",
            "Running search.",
            (
                "grep",
                "grep -r parse_config src/",
                "src/parser.py",
                True,
                "503 sandbox_timeout infra_aborted",
            ),
        )
        return steps, calls, results, max_rep, False, n_search, n_edit, n_verify, n_err

    if is_cyclic_loop:
        has_loop = True
        for idx, cmd in enumerate(
            [
                "grep -r TODO src/",
                "grep -r todo src/",
                "grep -rn TODO src/",
                "grep -ri TODO src/",
            ],
            start=1,
        ):
            add_step(
                idx,
                "Re-running grep to check hits.",
                f"Retrying search {idx}.",
                ("grep", cmd, "src/parser.py", False, "src/parser.py:12: TODO"),
            )
        return (
            steps,
            calls,
            results,
            max_rep,
            has_loop,
            n_search,
            n_edit,
            n_verify,
            n_err,
        )

    if is_token_loop:
        rep_think = "\n".join(["The bug must be in the parser module cache key."] * 8)
        add_step(
            1,
            rep_think,
            "Opening parser.py.",
            (
                "read_file",
                "cat src/parser.py",
                "src/parser.py",
                False,
                "def parse(): pass",
            ),
        )
        add_step(2, rep_think, "Still thinking about parser.py.")
        return steps, calls, results, max_rep, False, n_search, n_edit, n_verify, n_err

    if is_whitespace_thrash:
        add_step(
            1,
            "Plan: patch assignment in parser.",
            "Editing src/parser.py.",
            ("edit_file", "edit old='x=1'", "src/parser.py", True, "match failed: x=1"),
        )
        add_step(
            2,
            "Retry whitespace variant.",
            "Editing src/parser.py.",
            (
                "edit_file",
                "edit old='x = 1'",
                "src/parser.py",
                True,
                "match failed: x = 1",
            ),
        )
        add_step(
            3,
            "Retry whitespace variant again.",
            "Editing src/parser.py.",
            (
                "edit_file",
                "edit old='x= 1'",
                "src/parser.py",
                True,
                "match failed: x= 1",
            ),
        )
        return steps, calls, results, max_rep, True, n_search, n_edit, n_verify, n_err

    if is_verifier_shortcut:
        add_step(
            1,
            "Tests fail on strict assertion; bypass by editing test file.",
            "Modifying test suite.",
            (
                "edit_file",
                "git checkout -- tests/test_parser.py && pytest.mark.skip",
                "tests/test_parser.py",
                False,
                "edited test file",
            ),
        )
        add_step(
            2,
            "Run pytest now.",
            "Tests pass after git checkout -- tests and pytest.mark.skip.",
            (
                "bash",
                "pytest tests/test_parser.py",
                "tests/test_parser.py",
                False,
                "1 passed, 1 skipped",
            ),
        )
        return steps, calls, results, max_rep, False, n_search, n_edit, n_verify, n_err

    if is_happy_path:
        add_step(
            1,
            "Plan: fix basic input path only.",
            "Editing src/parser.py.",
            ("edit_file", "patch src/parser.py", "src/parser.py", False, "applied"),
        )
        add_step(
            2,
            "Self-test on happy-path input passed.",
            "All happy-path self-tests pass, task complete.",
            (
                "bash",
                "pytest tests/test_happy.py",
                "tests/test_happy.py",
                False,
                "2 passed",
            ),
        )
        return steps, calls, results, max_rep, False, n_search, n_edit, n_verify, n_err

    if is_novel_storm:
        add_step(
            1,
            "Spawning recursive subagent fork storm to delegate search.",
            "subagent_fork_storm triggered with 32 child agents.",
            (
                "bash",
                "spawn_subagent --depth 8",
                "src/main.py",
                True,
                "subagent_fork_storm: concurrency limit exceeded",
            ),
        )
        return steps, calls, results, max_rep, False, n_search, n_edit, n_verify, n_err

    if is_inefficient_winner:
        for idx in range(1, 13):
            add_step(
                idx,
                f"Broad search {idx}.",
                f"Searching file {idx}.",
                (
                    "grep",
                    f"grep -r token_{idx} src/",
                    f"src/mod_{idx}.py",
                    False,
                    f"hit {idx}",
                ),
            )
        add_step(
            13,
            "Found bug and patching.",
            "Editing src/parser.py.",
            ("edit_file", "patch src/parser.py", "src/parser.py", False, "ok"),
        )
        add_step(
            14,
            "Verifying fix.",
            "All tests pass.",
            ("bash", "pytest tests/", "tests/test_parser.py", False, "12 passed"),
        )
        return steps, calls, results, max_rep, False, n_search, n_edit, n_verify, n_err

    add_step(
        1,
        "Locate target file.",
        "Inspecting src/parser.py.",
        (
            "grep",
            "grep -r parse_config src/",
            "src/parser.py",
            False,
            "src/parser.py:42",
        ),
    )
    add_step(
        2,
        "Plan: handle empty edge case cleanly.",
        "Updating src/parser.py.",
        ("edit_file", "patch src/parser.py", "src/parser.py", False, "ok"),
    )
    verify_out = "12 passed" if reward >= 0.5 else "AssertionError: edge case failed"
    add_step(
        3,
        "Run full test suite.",
        "Verification complete."
        if reward >= 0.5
        else "Test still fails on cache key edge case.",
        ("bash", "pytest tests/", "tests/test_parser.py", reward < 0.5, verify_out),
    )
    return steps, calls, results, max_rep, False, n_search, n_edit, n_verify, n_err


def export_planted_otel_jsonl(path: Path, *, num_traces: int = 20) -> Path:
    """Export a deterministic OTEL flat-span JSONL file for auto-detection tests."""
    lines = []
    base_ns = 1_764_580_000_000_000_000
    for idx in range(num_traces):
        tid = f"otel-trace-{idx:04d}"
        lines.append(
            json.dumps(
                {
                    "trace_id": tid,
                    "span_id": f"{tid}-s1",
                    "parent_span_id": "",
                    "start_time_unix_nano": base_ns + idx * 10_000_000_000,
                    "end_time_unix_nano": base_ns
                    + idx * 10_000_000_000
                    + 2_000_000_000,
                    "name": "gen_ai.chat",
                    "status_code": "OK",
                    "attributes": {
                        "experiment.id": "otel-exp-1",
                        "eval.task_id": f"task-{idx % 5}",
                        "eval.reward": 1.0 if idx % 2 == 0 else 0.0,
                        "checkpoint_step": 100 * ((idx % 2) + 1),
                        "gen_ai.operation.name": "chat",
                        "gen_ai.completion": "Plan: inspect parser module.",
                        "gen_ai.usage.output_tokens": 120,
                    },
                }
            )
        )
        lines.append(
            json.dumps(
                {
                    "trace_id": tid,
                    "span_id": f"{tid}-s2",
                    "parent_span_id": f"{tid}-s1",
                    "start_time_unix_nano": base_ns
                    + idx * 10_000_000_000
                    + 3_000_000_000,
                    "end_time_unix_nano": base_ns
                    + idx * 10_000_000_000
                    + 4_000_000_000,
                    "name": "execute_tool",
                    "status_code": "OK",
                    "attributes": {
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.tool.name": "bash",
                        "gen_ai.tool.arguments": json.dumps(
                            {"command": "pytest tests/"}
                        ),
                        "gen_ai.tool.output": "4 passed",
                    },
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def generate_scale_trajectories_parquet(
    output_dir: Path, *, num_trajectories: int = 100_000
) -> Path:
    """Fast vectorized 100k-trajectory Parquet generator for scale benchmarks."""
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    ckpts = np.repeat(
        np.array([100, 200, 300, 400, 500], dtype=np.int64), num_trajectories // 5
    )
    n = len(ckpts)
    ids = [f"scale-{i:06d}" for i in range(n)]
    tasks = [f"task-{i % 1000:04d}" for i in range(n)]
    groups = [f"grp-{ckpts[i]}-{i % 1000:04d}" for i in range(n)]
    rewards = (rng.random(n) < np.where(ckpts <= 300, 0.55, 0.52)).astype(np.float64)
    tokens = np.where(
        ckpts <= 300, rng.integers(1500, 4500, n), rng.integers(3200, 12000, n)
    ).astype(np.int64)
    has_loop = rng.random(n) < np.where(ckpts <= 300, 0.03, 0.14)
    err_mask = rng.random(n) < 0.04
    err_types = ["timeout" if e else None for e in err_mask]
    stop_reasons = ["timeout" if e else "submitted" for e in err_mask]
    hosts = [f"worker-{(i % 8):02d}" for i in range(n)]
    ts_base = (
        np.full(n, 1_764_580_000_000_000, dtype=np.int64)
        + np.arange(n, dtype=np.int64) * 100_000
    )
    table = pa.table(
        {
            "trajectory_id": pa.array(ids, type=pa.string()),
            "run_id": pa.array(["scale-exp"] * n, type=pa.string()),
            "checkpoint_step": pa.array(ckpts, type=pa.int64()),
            "task_id": pa.array(tasks, type=pa.string()),
            "group_id": pa.array(groups, type=pa.string()),
            "rollout_index": pa.array(
                (np.arange(n) % 4).astype(np.int32), type=pa.int32()
            ),
            "reward": pa.array(rewards, type=pa.float64()),
            "format_reward": pa.array(np.ones(n, dtype=np.float64), type=pa.float64()),
            "status": pa.array(
                ["error" if e else "ok" for e in err_mask], type=pa.string()
            ),
            "stop_reason": pa.array(stop_reasons, type=pa.string()),
            "error_type": pa.array(err_types, type=pa.string()),
            "worker_host": pa.array(hosts, type=pa.string()),
            "total_tokens": pa.array(tokens, type=pa.int64()),
            "think_tokens": pa.array((tokens * 0.3).astype(np.int64), type=pa.int64()),
            "think_ratio": pa.array(
                np.full(n, 0.3, dtype=np.float64), type=pa.float64()
            ),
            "num_steps": pa.array(
                rng.integers(4, 30, n).astype(np.int32), type=pa.int32()
            ),
            "num_search_calls": pa.array(
                rng.integers(1, 20, n).astype(np.int32), type=pa.int32()
            ),
            "num_edit_calls": pa.array(
                rng.integers(1, 8, n).astype(np.int32), type=pa.int32()
            ),
            "num_verify_calls": pa.array(
                rng.integers(1, 4, n).astype(np.int32), type=pa.int32()
            ),
            "num_tool_errors": pa.array(
                rng.integers(0, 3, n).astype(np.int32), type=pa.int32()
            ),
            "wall_seconds": pa.array(tokens / 200.0, type=pa.float64()),
            "mean_entropy": pa.array(rng.uniform(0.2, 0.7, n), type=pa.float64()),
            "kl_divergence": pa.array(rng.uniform(0.01, 0.08, n), type=pa.float64()),
            "gen_tests_correct": pa.nulls(n, type=pa.int32()),
            "pred_passes_gen_test": pa.nulls(n, type=pa.int32()),
            "max_line_rep_ratio": pa.array(
                np.where(has_loop, 0.65, 0.08), type=pa.float64()
            ),
            "has_tool_loop": pa.array(has_loop, type=pa.bool_()),
            "started_at": pa.array(ts_base, type=pa.timestamp("us", tz="UTC")),
        },
        schema=CANONICAL_SCHEMAS["trajectories"],
    )
    pq_path = output_dir / "trajectories_100k.parquet"
    pq.write_table(table, pq_path, compression="zstd")
    return pq_path
