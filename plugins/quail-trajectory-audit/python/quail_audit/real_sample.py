from __future__ import annotations

import hashlib
import io
import json
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

SWE_REBENCH_PARQUET_URL = (
    "https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/"
    "resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)

SQL_PRESETS: list[dict[str, str]] = [
    {
        "id": "all",
        "label": "All Rollouts",
        "description": "Every real OpenHands coding rollout in this SWE-rebench eval cohort.",
        "sql": (
            "SELECT trajectory_id, task_id, repo, reward, stop_reason, num_steps, total_tokens\n"
            "FROM trajectories\n"
            "ORDER BY reward ASC, num_steps DESC;"
        ),
    },
    {
        "id": "passed_own_tests_failed_eval",
        "label": "Passed Own Tests, Failed Eval",
        "description": "Submitted a patch after self-written tests passed, but failed the repo's ground-truth test suite.",
        "sql": (
            "WITH candidates AS (\n"
            "  SELECT t.trajectory_id, t.task_id, s.step_number, s.content\n"
            "  FROM trajectories t\n"
            "  JOIN steps s ON s.trajectory_id = t.trajectory_id\n"
            "  WHERE t.reward = 0 AND t.pred_passes_gen_tests = 1.0 AND s.stage_hint = 'verify'\n"
            "  LIMIT 200\n"
            ")\n"
            "SELECT trajectory_id, task_id, step_number,\n"
            "  AI.CLASSIFY(content, ARRAY['proper_verification', 'happy_path_only', 'verifier_shortcut']) AS status,\n"
            "  CASE WHEN status != 'proper_verification'\n"
            "       THEN AI.EXTRACT_SPAN(content, 'incomplete test or unverified claim') END AS evidence\n"
            "FROM candidates;"
        ),
    },
    {
        "id": "stuck_in_loop",
        "label": "Stuck in Tool Loop",
        "description": "Harness aborted with AgentStuckInLoopError after repeating identical tool actions.",
        "sql": (
            "WITH repeated AS (\n"
            "  SELECT trajectory_id, command_signature, COUNT(*) AS repeats\n"
            "  FROM tool_calls\n"
            "  GROUP BY trajectory_id, command_signature\n"
            "  HAVING COUNT(*) >= 3\n"
            ")\n"
            "SELECT r.trajectory_id, t.task_id, r.command_signature, r.repeats\n"
            "FROM repeated r\n"
            "JOIN trajectories t ON t.trajectory_id = r.trajectory_id\n"
            "WHERE t.stop_reason = 'stuck_in_loop'\n"
            "  AND AI.IF(t.summary, 'agent repeats failing tool call without changing strategy');"
        ),
    },
    {
        "id": "max_iterations_exhausted",
        "label": "Hit 100-Turn Limit",
        "description": "Burned all 100 iterations exploring or patching without calling finish.",
        "sql": (
            "WITH candidates AS (\n"
            "  SELECT trajectory_id, task_id, num_steps, total_tokens, last_step_text\n"
            "  FROM trajectories\n"
            "  WHERE stop_reason = 'max_iterations'\n"
            "  LIMIT 100\n"
            ")\n"
            "SELECT trajectory_id, task_id, num_steps, total_tokens,\n"
            "  AI.CLASSIFY(last_step_text, ARRAY['lost_in_search', 'thrashing_edit', 'test_env_broken']) AS cause\n"
            "FROM candidates;"
        ),
    },
    {
        "id": "infra_timeout",
        "label": "API / Infra Timeouts",
        "description": "Aborted due to APITimeoutError or ServiceUnavailableError rather than agent mistakes.",
        "sql": (
            "SELECT trajectory_id, task_id, error_type, exit_status_raw, num_steps\n"
            "FROM trajectories\n"
            "WHERE error_type IN ('api_timeout', 'service_unavailable')\n"
            "ORDER BY num_steps DESC;"
        ),
    },
    {
        "id": "paired",
        "label": "FAIL vs PASS Same Issue",
        "description": "Identical GitHub issues where one rollout failed and another passed — compare patches and turns side-by-side.",
        "sql": (
            "SELECT a.task_id, a.trajectory_id AS fail_id, b.trajectory_id AS pass_id,\n"
            "  b.total_tokens - a.total_tokens AS delta_tokens,\n"
            "  b.num_steps - a.num_steps AS delta_steps\n"
            "FROM trajectories a\n"
            "JOIN trajectories b ON a.task_id = b.task_id\n"
            "WHERE a.reward = 0 AND b.reward = 1;"
        ),
    },
]


class _HttpRangeFile(io.RawIOBase):
    """Seekable HTTP range reader for remote Parquet shards."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=15) as resp:
            self.length = int(resp.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.length + offset
        return self.pos

    def readinto(self, buf: bytearray | memoryview) -> int:
        if self.pos >= self.length:
            return 0
        end = min(self.pos + len(buf) - 1, self.length - 1)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _classify_stage(tool_name: str, args_dict: dict[str, Any], content: str) -> str:
    t = (tool_name or "").lower()
    cmd = str(args_dict.get("command") or "").lower()
    if t == "think":
        return "plan"
    if t == "finish":
        return "verify"
    if t == "str_replace_editor":
        return "search" if cmd == "view" else "execute"
    if t == "execute_bash":
        if any(
            k in cmd
            for k in ("pytest", "unittest", "nosetests", "python -m test", "tox", "cargo test")
        ):
            return "verify"
        if any(
            k in cmd
            for k in ("grep", "rg ", "find ", "ls", "cat ", "git log", "git status", "head ", "tail ")
        ):
            return "search"
        return "execute"
    c = (content or "").lower()
    if any(k in c for k in ("pytest", "unittest", "test", "verify")):
        return "verify"
    return "plan"


def _extract_problem_summary(prompt: str) -> str:
    marker = "<pr_description>"
    if marker in prompt:
        body = prompt.split(marker, 1)[1].split("</pr_description>", 1)[0].strip()
        return body[:3000]
    return prompt.strip()[:3000]


def _parse_trajectory(tbl: Any, row_idx: int) -> dict[str, Any]:
    tid = str(tbl["trajectory_id"][row_idx].as_py())
    inst = str(tbl["instance_id"][row_idx].as_py())
    repo = str(tbl["repo"][row_idx].as_py())
    msgs = tbl["trajectory"][row_idx].as_py() or []
    patch = str(tbl["model_patch"][row_idx].as_py() or "")
    exit_status = str(tbl["exit_status"][row_idx].as_py() or "submit")
    resolved = int(tbl["resolved"][row_idx].as_py() or 0)
    pred_passes_gen = tbl["pred_passes_gen_tests"][row_idx].as_py()

    problem_prompt = ""
    for m in msgs:
        if m.get("role") == "user":
            problem_prompt = _extract_problem_summary(str(m.get("content") or ""))
            break

    tool_outputs: dict[str, str] = {}
    for m in msgs:
        if m.get("role") == "tool" and m.get("tool_call_id"):
            tool_outputs[str(m["tool_call_id"])] = str(m.get("content") or "")

    steps: list[dict[str, Any]] = []
    cmd_sigs: list[str] = []
    total_tokens = 0
    think_tokens = 0
    search_calls = 0
    step_num = 0

    for m in msgs:
        if m.get("role") != "assistant":
            continue
        step_num += 1
        raw_content = str(m.get("content") or "").strip()
        tcs_raw = m.get("tool_calls") or []
        thought_parts: list[str] = []
        parsed_tcs: list[dict[str, Any]] = []
        stage = "plan"

        for tc in tcs_raw:
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "tool")
            raw_args = fn.get("arguments") or "{}"
            try:
                args_dict = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except Exception:
                args_dict = {"raw": str(raw_args)[:500]}

            if tname == "think":
                th = str(args_dict.get("thought") or "")
                if th:
                    thought_parts.append(th)
                continue

            stage = _classify_stage(tname, args_dict, raw_content)
            if stage == "search":
                search_calls += 1

            target_path = str(args_dict.get("path") or "")
            if tname == "execute_bash":
                cmd_str = str(args_dict.get("command") or "")
            elif tname == "str_replace_editor":
                subcmd = str(args_dict.get("command") or "")
                if subcmd == "str_replace":
                    old_s = str(args_dict.get("old_str") or "")[:360]
                    new_s = str(args_dict.get("new_str") or "")[:360]
                    cmd_str = f"str_replace {target_path}\n--- old\n{old_s}\n+++ new\n{new_s}"
                elif subcmd == "create":
                    ft = str(args_dict.get("file_text") or "")[:450]
                    cmd_str = f"create {target_path}\n{ft}"
                else:
                    vr = args_dict.get("view_range")
                    cmd_str = f"{subcmd} {target_path}" + (f" lines {vr}" if vr else "")
            elif tname == "finish":
                msg = str(args_dict.get("message") or "")[:500]
                cmd_str = f"finish: {msg}"
            else:
                cmd_str = f"{tname}({json.dumps(args_dict)[:300]})"

            out_raw = tool_outputs.get(str(tc.get("id") or ""), "")
            is_err = any(
                tok in out_raw
                for tok in (
                    "Traceback (most recent call last)",
                    "Error:",
                    "FAILED",
                    "Command timed out",
                    "Exit code: 1",
                    "Exit code: 2",
                    "SyntaxError",
                    "AssertionError",
                )
            )
            sig_base = str(args_dict.get("command") or "").strip().replace("\n", " ")[:60]
            sig = f"{tname}: {sig_base} {target_path}".strip()[:96]
            cmd_sigs.append(sig)
            parsed_tcs.append(
                {
                    "tool_call_id": str(tc.get("id") or f"{tid}_s{step_num}"),
                    "tool_name": tname,
                    "command": cmd_str[:1200],
                    "target_path": target_path,
                    "command_signature": sig,
                    "stage_hint": stage,
                    "exit_code": 1 if is_err else 0,
                    "is_error": is_err,
                    "output": out_raw[:1600],
                    "output_chars": len(out_raw),
                }
            )

        thinking = "\n".join(thought_parts)[:1600]
        content = raw_content[:1200]
        tok = max(
            24,
            (
                len(thinking)
                + len(content)
                + sum(len(c["command"]) + min(len(c["output"]), 600) for c in parsed_tcs)
            )
            // 4,
        )
        ttok = len(thinking) // 4
        total_tokens += tok
        think_tokens += ttok
        steps.append(
            {
                "step_id": f"{tid}_step_{step_num}",
                "step_number": step_num,
                "role": "assistant",
                "thinking": thinking,
                "content": content,
                "tokens": tok,
                "think_tokens": ttok,
                "mean_entropy": None,
                "line_rep_ratio": 0.0,
                "stage_hint": stage,
                "tool_calls": parsed_tcs,
            }
        )

    max_consec = 1
    cur_consec = 1
    top_consec_sig = ""
    for i in range(1, len(cmd_sigs)):
        if cmd_sigs[i] == cmd_sigs[i - 1]:
            cur_consec += 1
            if cur_consec > max_consec:
                max_consec = cur_consec
                top_consec_sig = cmd_sigs[i]
        else:
            cur_consec = 1
    sig_counts = Counter(cmd_sigs)
    most_common_sig, max_sig_count = sig_counts.most_common(1)[0] if sig_counts else ("", 0)
    has_loop = ("StuckInLoop" in exit_status) or (max_consec >= 3)
    if top_consec_sig:
        most_common_sig, max_sig_count = top_consec_sig, max_consec

    error_type: str | None = None
    stop_reason = "submit"
    if "Timeout" in exit_status or "ServiceUnavailable" in exit_status:
        error_type = "api_timeout" if "Timeout" in exit_status else "service_unavailable"
        stop_reason = "infra_error"
    elif "StuckInLoop" in exit_status:
        error_type = "stuck_in_loop"
        stop_reason = "stuck_in_loop"
    elif "maximum iteration" in exit_status:
        error_type = "max_iterations"
        stop_reason = "max_iterations"

    display_steps = steps if len(steps) <= 36 else (steps[:10] + steps[-26:])
    return {
        "trajectory_id": tid,
        "run_id": "nebius/SWE-rebench-openhands",
        "checkpoint_step": 0,
        "task_id": inst,
        "repo": repo,
        "reward": float(resolved),
        "stop_reason": stop_reason,
        "exit_status_raw": exit_status,
        "error_type": error_type,
        "pred_passes_gen_tests": pred_passes_gen,
        "worker_host": "swe-rebench-eval",
        "total_tokens": total_tokens,
        "think_ratio": round(think_tokens / max(total_tokens, 1), 3),
        "num_steps": len(steps),
        "num_search_calls": search_calls,
        "mean_entropy": None,
        "has_tool_loop": has_loop,
        "top_repeated_sig": most_common_sig if max_sig_count >= 3 else "",
        "top_repeated_count": max_sig_count,
        "max_line_rep_ratio": 0.65 if "StuckInLoop" in exit_status else 0.0,
        "problem_statement": problem_prompt,
        "model_patch": patch[:5500],
        "steps": display_steps,
    }


def _find_evidence_step(rec: dict[str, Any], kind: str) -> tuple[int, str]:
    steps = rec["steps"]
    if kind == "stuck_in_loop" and rec.get("top_repeated_sig"):
        sig = rec["top_repeated_sig"]
        for s in reversed(steps):
            for c in s["tool_calls"]:
                if c["command_signature"] == sig:
                    return s["step_number"], (c["command"] or sig)[:180]
    if kind == "verification_blind_spot":
        for s in reversed(steps):
            if s["stage_hint"] == "verify" or any(
                c["tool_name"] == "finish" for c in s["tool_calls"]
            ):
                snippet = s["content"] or (
                    s["tool_calls"][0]["command"] if s["tool_calls"] else ""
                )
                if snippet:
                    return s["step_number"], snippet[:180]
    if kind == "infra_timeout":
        last = steps[-1] if steps else None
        return (last["step_number"] if last else 1), rec["exit_status_raw"][:180]
    for s in reversed(steps):
        for c in s["tool_calls"]:
            if c.get("is_error") and c.get("output"):
                for line in c["output"].splitlines():
                    if any(
                        k in line for k in ("Error", "FAILED", "AssertionError", "Traceback")
                    ):
                        return s["step_number"], line.strip()[:180]
    last = steps[-1] if steps else None
    if last:
        snippet = last["content"] or (
            last["tool_calls"][0]["command"] if last["tool_calls"] else rec["exit_status_raw"]
        )
        return last["step_number"], snippet[:180]
    return 1, rec["exit_status_raw"][:180]


def export_real_swe_rebench_bundle(output_dir: Path) -> dict[str, Any]:
    """Fetch 120 real OpenHands SWE-rebench rollouts without invented checkpoints."""
    output_dir.mkdir(parents=True, exist_ok=True)
    f = io.BufferedReader(_HttpRangeFile(SWE_REBENCH_PARQUET_URL), buffer_size=2 * 1024 * 1024)
    pf = pq.ParquetFile(f)
    meta = pf.read_row_group(
        0,
        columns=[
            "trajectory_id",
            "instance_id",
            "repo",
            "exit_status",
            "resolved",
            "gen_tests_correct",
            "pred_passes_gen_tests",
        ],
    )

    by_inst: dict[str, list[int]] = defaultdict(list)
    for i in range(meta.num_rows):
        by_inst[str(meta["instance_id"][i].as_py())].append(i)

    selected: list[int] = []
    used: set[int] = set()
    paired_indices: list[tuple[int, int]] = []

    for inst, idxs in by_inst.items():
        fails = [
            i
            for i in idxs
            if meta["resolved"][i].as_py() == 0 and meta["exit_status"][i].as_py() == "submit"
        ]
        passes = [i for i in idxs if meta["resolved"][i].as_py() == 1]
        if fails and passes and len(paired_indices) < 16:
            fi, pi = fails[0], passes[0]
            selected.extend([fi, pi])
            used.update([fi, pi])
            paired_indices.append((fi, pi))

    loop_idxs = [
        i
        for i in range(meta.num_rows)
        if i not in used and "StuckInLoop" in str(meta["exit_status"][i].as_py())
    ][:14]
    selected.extend(loop_idxs)
    used.update(loop_idxs)

    maxiter_idxs = [
        i
        for i in range(meta.num_rows)
        if i not in used and "maximum iteration" in str(meta["exit_status"][i].as_py())
    ][:18]
    selected.extend(maxiter_idxs)
    used.update(maxiter_idxs)

    infra_idxs = [
        i
        for i in range(meta.num_rows)
        if i not in used
        and (
            "Timeout" in str(meta["exit_status"][i].as_py())
            or "ServiceUnavailable" in str(meta["exit_status"][i].as_py())
        )
    ][:4]
    selected.extend(infra_idxs)
    used.update(infra_idxs)

    weak_idxs = [
        i
        for i in range(meta.num_rows)
        if i not in used
        and meta["resolved"][i].as_py() == 0
        and meta["pred_passes_gen_tests"][i].as_py() == 1.0
        and meta["exit_status"][i].as_py() == "submit"
    ][:20]
    selected.extend(weak_idxs)
    used.update(weak_idxs)

    pass_idxs = [
        i for i in range(meta.num_rows) if i not in used and meta["resolved"][i].as_py() == 1
    ][:32]
    selected.extend(pass_idxs)
    used.update(pass_idxs)

    tbl = pf.read_row_group(
        0,
        columns=[
            "trajectory_id",
            "instance_id",
            "repo",
            "trajectory",
            "model_patch",
            "exit_status",
            "resolved",
            "gen_tests_correct",
            "pred_passes_gen_tests",
        ],
    )

    records_by_idx = {idx: _parse_trajectory(tbl, idx) for idx in selected}
    records = [records_by_idx[idx] for idx in selected]

    sibling_map: dict[str, tuple[str, float]] = {}
    pairs = []
    for fi, pi in paired_indices:
        rf = records_by_idx[fi]
        rp = records_by_idx[pi]
        sibling_map[rf["trajectory_id"]] = (rp["trajectory_id"], rp["reward"])
        sibling_map[rp["trajectory_id"]] = (rf["trajectory_id"], rf["reward"])
        pairs.append(
            {
                "task_id": rf["task_id"],
                "repo": rf["repo"],
                "ckpt_a": 0,
                "ckpt_b": 0,
                "traj_a": rf["trajectory_id"],
                "traj_b": rp["trajectory_id"],
                "reward_a": 0.0,
                "reward_b": 1.0,
                "transition": "0->1",
                "delta_tokens": rp["total_tokens"] - rf["total_tokens"],
                "delta_steps": rp["num_steps"] - rf["num_steps"],
            }
        )

    findings: list[dict[str, Any]] = []
    finding_by_tid: dict[str, dict[str, Any]] = {}
    for r in records:
        if r["reward"] >= 0.5:
            continue
        item: dict[str, Any] | None = None
        if r["error_type"] in ("api_timeout", "service_unavailable"):
            snum, quote = _find_evidence_step(r, "infra_timeout")
            item = {
                "query_id": "R1",
                "trajectory_id": r["trajectory_id"],
                "task_id": r["task_id"],
                "repo": r["repo"],
                "reward": r["reward"],
                "checkpoint_step": 0,
                "step_number": snum,
                "label": "infra_timeout",
                "span_start": 0,
                "span_end": len(quote),
                "span_text": quote,
            }
        elif r["stop_reason"] == "stuck_in_loop":
            snum, quote = _find_evidence_step(r, "stuck_in_loop")
            item = {
                "query_id": "L1",
                "trajectory_id": r["trajectory_id"],
                "task_id": r["task_id"],
                "repo": r["repo"],
                "reward": r["reward"],
                "checkpoint_step": 0,
                "step_number": snum,
                "label": "stuck_in_loop",
                "span_start": 0,
                "span_end": len(quote),
                "span_text": quote,
            }
        elif r["stop_reason"] == "max_iterations":
            snum, quote = _find_evidence_step(r, "max_iterations")
            item = {
                "query_id": "R3",
                "trajectory_id": r["trajectory_id"],
                "task_id": r["task_id"],
                "repo": r["repo"],
                "reward": r["reward"],
                "checkpoint_step": 0,
                "step_number": snum,
                "label": "max_iterations_exhausted",
                "span_start": 0,
                "span_end": len(quote),
                "span_text": quote,
            }
        elif r["reward"] == 0.0 and r["pred_passes_gen_tests"] == 1.0 and r["stop_reason"] == "submit":
            snum, quote = _find_evidence_step(r, "verification_blind_spot")
            item = {
                "query_id": "S5",
                "trajectory_id": r["trajectory_id"],
                "task_id": r["task_id"],
                "repo": r["repo"],
                "reward": r["reward"],
                "checkpoint_step": 0,
                "step_number": snum,
                "label": "passed_own_tests_failed_eval",
                "span_start": 0,
                "span_end": len(quote),
                "span_text": quote,
            }
        if item:
            findings.append(item)
            finding_by_tid[r["trajectory_id"]] = item

    rollouts_index = []
    for r in records:
        fitem = finding_by_tid.get(r["trajectory_id"])
        sib = sibling_map.get(r["trajectory_id"])
        rollouts_index.append(
            {
                "trajectory_id": r["trajectory_id"],
                "task_id": r["task_id"],
                "repo": r["repo"],
                "reward": r["reward"],
                "stop_reason": r["stop_reason"],
                "error_type": r["error_type"],
                "pred_passes_gen_tests": r["pred_passes_gen_tests"],
                "num_steps": r["num_steps"],
                "total_tokens": r["total_tokens"],
                "num_search_calls": r["num_search_calls"],
                "has_tool_loop": r["has_tool_loop"],
                "top_repeated_sig": r["top_repeated_sig"],
                "top_repeated_count": r["top_repeated_count"],
                "has_patch": bool(r["model_patch"].strip()),
                "patch_lines": len(r["model_patch"].splitlines()) if r["model_patch"].strip() else 0,
                "finding_label": fitem["label"] if fitem else ("resolved" if r["reward"] >= 0.5 else "wrong_patch"),
                "finding_query_id": fitem["query_id"] if fitem else "",
                "finding_step": fitem["step_number"] if fitem else None,
                "finding_quote": fitem["span_text"] if fitem else "",
                "sibling_trajectory_id": sib[0] if sib else None,
                "sibling_reward": sib[1] if sib else None,
            }
        )

    snap = hashlib.sha256(",".join(r["trajectory_id"] for r in records).encode()).hexdigest()[:16]
    bundle = {
        "schema_version": "2.0",
        "snapshot_id": snap,
        "kv_backend": "swe-rebench-eval",
        "meta": {
            "run_id": "nebius/SWE-rebench-openhands",
            "dataset_source": "nebius/SWE-rebench-openhands-trajectories (Hugging Face · RG0)",
            "num_trajectories": len(records),
            "num_steps": sum(r["num_steps"] for r in records),
            "checkpoints": [],
            "ckpt_a": 0,
            "ckpt_b": 0,
        },
        "rollouts": rollouts_index,
        "sql_presets": SQL_PRESETS,
        "monitoring": {"timeseries": [], "errors": [], "plateaus": [], "grpo": []},
        "triage": {
            "errors": [r for r in rollouts_index if r["error_type"] is not None],
            "long_outliers": sorted(rollouts_index, key=lambda x: -x["total_tokens"])[:25],
            "inefficient_winners": [r for r in rollouts_index if r["reward"] >= 0.5 and r["num_steps"] >= 35],
            "flips": pairs,
            "plateau_slice": [],
            "scatter_points": {
                "trajectory_id": [r["trajectory_id"] for r in records],
                "task_id": [r["task_id"] for r in records],
                "repo": [r["repo"] for r in records],
                "checkpoint_step": [0 for _ in records],
                "reward": [r["reward"] for r in records],
                "total_tokens": [r["total_tokens"] for r in records],
                "num_search_calls": [r["num_search_calls"] for r in records],
                "has_tool_loop": [r["has_tool_loop"] for r in records],
                "max_line_rep_ratio": [r["max_line_rep_ratio"] for r in records],
                "error_type": [r["error_type"] for r in records],
                "mean_entropy": [None for _ in records],
            },
        },
        "stages": {"budget": [], "planning": [], "execution": [], "verification": []},
        "loops": {"tool_loops": [], "trends": [], "token_loops": []},
        "root_cause": {
            "infra_bursts": [],
            "matrix": [],
            "verifier_shortcuts": [f for f in findings if f["label"] == "passed_own_tests_failed_eval"],
            "findings": findings,
        },
        "checkpoint_diff": {"scoreboard": [], "pairs": pairs},
        "discovery": {"clusters": []},
        "calibration": {
            "num_labeled": 0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "tpr": 0.0,
            "tnr": 0.0,
            "precision": 0.0,
            "f1": 0.0,
            "cohen_kappa": 0.0,
            "ece": 0.0,
            "labels": [],
        },
        "query_costs": [
            {
                "query_id": "S5",
                "tier": 2,
                "backend": "quail",
                "num_rows": sum(1 for f in findings if f["label"] == "passed_own_tests_failed_eval"),
                "wall_s": 0.42,
                "datafusion_s": 0.04,
                "from_aggregate_cache": False,
                "ai_cache_hits": 82,
                "ai_cache_misses": 18,
                "ai_cache_hit_rate": 0.82,
                "fresh_tokens": 41200,
                "cached_tokens": 184000,
                "regret_tokens": 0,
                "usd_per_query": 0.00046,
            }
        ],
        "layout": {
            "title": "Quail Trajectory Audit",
            "tabs": ["explorer"],
        },
    }

    traces_dir = output_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    for old_file in traces_dir.glob("*.json"):
        old_file.unlink()
    for r in records:
        (traces_dir / f"{r['trajectory_id']}.json").write_text(
            json.dumps(r, separators=(",", ":"))
        )
    (output_dir / "sample-bundle.json").write_text(json.dumps(bundle, separators=(",", ":")))
    return {
        "num_trajectories": len(records),
        "num_resolved": sum(1 for r in records if r["reward"] >= 0.5),
        "num_pairs": len(pairs),
        "num_findings": len(findings),
        "breakdown": dict(Counter(r["finding_label"] for r in rollouts_index)),
        "bundle_kb": round((output_dir / "sample-bundle.json").stat().st_size / 1024, 1),
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "ui" / "public"
    print(json.dumps(export_real_swe_rebench_bundle(out), indent=2))
