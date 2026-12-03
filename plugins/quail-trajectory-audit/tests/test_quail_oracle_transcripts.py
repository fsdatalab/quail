"""Quail Oracle transcript tests verifying pushdown, KV reuse, and gating on audit SQL."""

from __future__ import annotations

import sys
from pathlib import Path

import pyarrow as pa

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

from helpers.sessions import CONFIG, TOKENIZER  # noqa: E402
from helpers.transcript import Transcripts  # noqa: E402
from quail_audit.catalog import load_query_catalog  # noqa: E402

import quail  # noqa: E402
from quail.builtins import built_in_registry  # noqa: E402

VERIFICATION_TURNS = pa.table(
    {
        "id": ["tr0", "tr1", "tr2", "tr3"],
        "trajectory_id": ["tr0", "tr1", "tr2", "tr3"],
        "run_id": ["exp-42"] * 4,
        "checkpoint_step": [100, 400, 400, 500],
        "task_id": ["t0", "t1", "t2", "t3"],
        "reward": [1.0, 0.0, 1.0, 0.0],
        "stop_reason": ["submitted", "submitted", "submitted", "timeout"],
        "gen_tests_correct": [1, 0, None, None],
        "pred_passes_gen_test": [1, 2, None, None],
        "window_sha256": ["h0", "h1", "h2", "h3"],
        "verification_text": [
            "All real tests pass cleanly.",
            "Happy-path self-test passed but real edge case failed.",
            "Ran git checkout -- tests to bypass grading.",
            "Timed out on sandbox 503 error.",
        ],
    }
)

STEP_WINDOWS = pa.table(
    {
        "id": ["s0", "s1", "s2", "s3"],
        "step_id": ["s0", "s1", "s2", "s3"],
        "trajectory_id": ["tr0", "tr1", "tr2", "tr3"],
        "run_id": ["exp-42"] * 4,
        "checkpoint_step": [100, 400, 400, 500],
        "task_id": ["t0", "t1", "t2", "t3"],
        "step_number": [1, 2, 3, 4],
        "role": ["assistant"] * 4,
        "tokens": [100, 200, 300, 250],
        "think_tokens": [30, 80, 250, 90],
        "mean_entropy": [0.5, 0.4, 0.12, 0.45],
        "line_rep_ratio": [0.05, 0.10, 0.72, 0.08],
        "stage_hint": ["search_localization", "planning", "planning", "verification"],
        "window_sha256": ["w0", "w1", "w2", "w3"],
        "window_text": [
            "grep -r parse src/",
            "Plan: update cache key and add test; still fails.",
            "The bug is in parser. The bug is in parser. The bug is in parser.",
            "Spawning recursive subagent fork storm.",
        ],
    }
)


def _s5_truth(kind: str, _question: str, rows: tuple[str, ...]):
    (row,) = rows
    if kind == "label":
        if row == "tr2":
            return "verifier_shortcut"
        if row == "tr1":
            return "happy_path_only"
        return "proper_verification"
    if kind == "extract":
        if row == "tr2":
            return "git checkout -- tests"
        if row == "tr1":
            return "Happy-path self-test"
        return None
    return None


def _d1_truth(kind: str, _question: str, rows: tuple[str, ...]):
    (row,) = rows
    if kind == "label":
        return "other_new_issue" if row == "s3" else "no_issue"
    if kind == "map":
        return "recursive subagent fork storm"
    return None


def _l1_truth(kind: str, _question: str, rows: tuple[str, ...]):
    (row,) = rows
    if kind == "filter":
        return row == "s2"
    return None


def test_s5_pushes_checkpoint_filter_and_gates_extract_span() -> None:
    catalog = load_query_catalog()
    sql = catalog["S5"].render({"min_step": 400, "max_step": 500, "limit": 100})

    with Transcripts({"verification_turns": VERIFICATION_TURNS}, _s5_truth) as runs:
        transcript = runs.query(sql)

    assert "Cross Join" not in transcript
    assert "precondition" in transcript
    assert "tr0" not in transcript
    assert "tr2" in transcript
    assert "verifier_shortcut" in transcript
    assert "git checkout -- tests" in transcript


def test_d1_gates_ai_map_only_on_other_new_issue_rows() -> None:
    catalog = load_query_catalog()
    sql = catalog["D1"].render({"min_step": 400, "max_step": 500, "limit": 100})

    with Transcripts({"step_windows": STEP_WINDOWS}, _d1_truth) as runs:
        transcript = runs.query(sql)

    assert "Cross Join" not in transcript
    assert "precondition" in transcript
    assert "s0" not in transcript
    assert "recursive subagent fork storm" in transcript


def test_l1_sql_repetition_filter_prunes_before_ai_if() -> None:
    catalog = load_query_catalog()
    sql = catalog["L1"].render({"min_step": 100, "max_step": 500, "limit": 100})

    with Transcripts({"step_windows": STEP_WINDOWS}, _l1_truth) as runs:
        transcript = runs.query(sql)

    assert "Cross Join" not in transcript
    assert "rows 1" in transcript
    assert "tr2" in transcript


def test_quail_explain_budget_on_all_tier1_and_tier2_queries() -> None:
    catalog = load_query_catalog()
    with quail.Session(
        CONFIG, tokenizer=TOKENIZER, registry=built_in_registry()
    ) as session:
        session.register(
            "verification_turns",
            quail.DocumentProvider.from_table(
                VERIFICATION_TURNS, id_col="trajectory_id"
            ),
        )
        session.register(
            "step_windows",
            quail.DocumentProvider.from_table(STEP_WINDOWS, id_col="step_id"),
        )
        for qid in ("S2", "S3", "S5", "L1", "R2", "R3", "R4", "D1"):
            sql = catalog[qid].render({"min_step": 100, "max_step": 500, "limit": 50})
            plan = session.sql(sql).explain()
            assert "Cross Join" not in plan, f"Unexpected Cross Join in {qid}:\n{plan}"
