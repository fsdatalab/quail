from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HF_REPO = "0xSero/glm-5.2-nf3-hybrid-terminal-bench-2.1-traces"
HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main"
HF_TREE_API = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main/traces"

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
SECRET_SCRUB_RES = (
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{12,}"), "<REDACTED_GH_TOKEN>"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "<REDACTED_AWS_KEY>"),
    (re.compile(r"D4w8z9wKN1aVeT3BpQj6kIuN7\s*w?H?8?X?0?M?9?K?f?V?\s*5?O?q?z?F?"), "<REDACTED_AWS_SECRET>"),
    (re.compile(r"(AWS_SECRET_ACCESS_KEY\s*[\]=:]\s*[\"']?)[A-Za-z0-9/+=]{24,}"), r"\1<REDACTED_AWS_SECRET>"),
    (re.compile(r"hf_[A-Za-z0-9]{12,}"), "<REDACTED_HF_TOKEN>"),
    (re.compile(r"sk-[A-Za-z0-9_-]{16,}"), "<REDACTED_API_KEY>"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "<REDACTED_PRIVATE_KEY>"),
)
FILE_PATH_RE = re.compile(
    r"(/app/[A-Za-z0-9_./-]+|\b[A-Za-z_][A-Za-z0-9_/-]*\.(?:py|r|R|sh|c|cpp|h|rs|js|ts|html|sql|json|yaml|yml|toml|txt|md|cfg|conf|ml)\b)"
)

TBENCH_SQL_PRESETS: list[dict[str, str]] = [
    {
        "id": "all",
        "label": "All Rollouts",
        "description": "Every real Terminus-2 rollout on Terminal-Bench 2.1 (GLM-5.2).",
        "sql": (
            "SELECT trajectory_id, task_id, reward, stop_reason, num_steps, total_tokens\n"
            "FROM trajectories\n"
            "ORDER BY reward ASC, num_steps DESC;"
        ),
    },
    {
        "id": "failed",
        "label": "Failed Tasks",
        "description": "Terminal-Bench 2.1 tasks where the pytest verifier returned reward = 0.",
        "sql": (
            "SELECT trajectory_id, task_id, stop_reason, num_steps, total_tokens\n"
            "FROM trajectories\n"
            "WHERE reward < 0.5\n"
            "ORDER BY num_steps ASC;"
        ),
    },
    {
        "id": "partial_verifier_pass",
        "label": "Partial Verifier Pass",
        "description": "Agent declared completion and passed some verifier tests, but failed edge-case assertions.",
        "sql": (
            "WITH partial AS (\n"
            "  SELECT t.trajectory_id, t.task_id, s.step_number, s.content\n"
            "  FROM trajectories t\n"
            "  JOIN steps s ON s.trajectory_id = t.trajectory_id\n"
            "  WHERE t.reward = 0 AND t.pred_passes_gen_tests > 0 AND s.stage_hint = 'verify'\n"
            ")\n"
            "SELECT trajectory_id, task_id, step_number,\n"
            "  AI.CLASSIFY(content, ARRAY['missed_edge_case', 'wrong_format', 'incomplete_fix']) AS cause,\n"
            "  AI.EXTRACT_SPAN(content, 'unverified assumption before declaring done') AS evidence\n"
            "FROM partial;"
        ),
    },
    {
        "id": "stuck_in_loop",
        "label": "Command / Wait Loops",
        "description": "Rollouts with 3+ consecutive identical shell commands or repeated terminal wait polls.",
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
            "WHERE AI.IF(t.summary, 'agent stalls polling or repeating failing bash command');"
        ),
    },
    {
        "id": "infra_invalid",
        "label": "Infra / Harness Invalid",
        "description": "Tasks flagged invalid due to container, harness, or verifier infrastructure issues rather than model logic.",
        "sql": (
            "SELECT trajectory_id, task_id, error_type, num_steps, total_tokens\n"
            "FROM trajectories\n"
            "WHERE error_type = 'infra_invalid'\n"
            "ORDER BY num_steps DESC;"
        ),
    },
    {
        "id": "resolved",
        "label": "Passed",
        "description": "Rollouts that passed 100% of Terminal-Bench 2.1 verifier checks (reward = 1).",
        "sql": (
            "SELECT trajectory_id, task_id, num_steps, total_tokens\n"
            "FROM trajectories\n"
            "WHERE reward >= 0.5\n"
            "ORDER BY num_steps ASC;"
        ),
    },
]


def _fetch_json(url: str, timeout: int = 20) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "quail-audit"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _clean_ansi(text: str) -> str:
    cleaned = ANSI_RE.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    for pat, repl in SECRET_SCRUB_RES:
        cleaned = pat.sub(repl, cleaned)
    return cleaned


def _extract_task_description(user_msg: str) -> str:
    marker = "Task Description:"
    idx = user_msg.find(marker)
    body = user_msg[idx + len(marker) :] if idx >= 0 else user_msg
    for stop in ("\nCurrent terminal state:", "\nCurrent Terminal Screen:", "\nRemember to respond"):
        sidx = body.find(stop)
        if sidx >= 0:
            body = body[:sidx]
    return _clean_ansi(body).strip()[:3200]


WRITE_TARGET_RE = re.compile(
    r"(?:open\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"][wa]|Path\(\s*['\"]([^'\"]+)['\"]\s*\)\.write_(?:text|bytes)|(?:cat|echo|printf)\s+[^|\n]*>\s*([^\s;&|'\"]+)|tee\s+(?:-a\s+)?([^\s;&|'\"]+)|>\s*(/app/[^\s;&|'\"]+))"
)


def _extract_target_path(cmd: str) -> str:
    wm = WRITE_TARGET_RE.search(cmd)
    if wm:
        for grp in wm.groups():
            if grp:
                return grp.strip()
    m = FILE_PATH_RE.search(cmd)
    return m.group(1) if m else ""


def _writes_file(cmd: str) -> bool:
    if WRITE_TARGET_RE.search(cmd):
        return True
    low = cmd.lower()
    return any(
        k in low
        for k in (
            "sed -i",
            "git cherry-pick",
            "git commit",
            "git merge",
            "git checkout",
            "git add",
            "apt-get install",
            "pip install",
            "mv ",
            "cp ",
            "rm ",
        )
    )


def _classify_bash_stage(cmd: str) -> str:
    low = cmd.strip().lower()
    if not low:
        return "execute"
    if _writes_file(cmd):
        return "execute"
    if any(
        k in low
        for k in (
            "pytest",
            "unittest",
            "test_outputs",
            "rscript",
            "ctest",
            "cargo test",
            "npm test",
            "go test",
            "diff ",
            "md5sum",
            "sha256sum",
        )
    ):
        return "verify"
    if "python3 -c" in low or "python -c" in low or "python3 - <<" in low or "python - <<" in low:
        return "verify"
    first = low.split()[0] if low.split() else ""
    if first in ("ls", "pwd", "cat", "head", "tail", "find", "grep", "rg", "which", "file", "stat", "wc", "ps", "env", "uname", "du", "df", "xxd", "strings"):
        return "search"
    if low.startswith(("git status", "git log", "git reflog", "git diff", "git show", "git branch")):
        return "search"
    return "execute"


ERROR_LINE_RE = re.compile(
    r"(?:Traceback \(most recent call last\)"
    r"|CONFLICT \("
    r"|^fatal:"
    r"|^bash: .*(?:command not found|No such file or directory|Permission denied)"
    r"|^(?:Assertion|Syntax|Name|Type|Value|Import|ModuleNotFound|UnicodeDecode|FileNotFound|Permission|Runtime|Key|Index|ZeroDivision|OSError|IOError)Error:"
    r"|^FAILED\s+"
    r"|Segmentation fault"
    r"|Exit code [1-9]\b)",
    re.MULTILINE,
)


def _is_terminal_error(out: str) -> bool:
    return bool(ERROR_LINE_RE.search(out))


def _format_verifier_report(ctrf: dict[str, Any] | None, res: dict[str, Any]) -> tuple[str, int, int, str]:
    """Return (report_text, passed_count, total_count, first_failure_quote)."""
    lines: list[str] = []
    passed = 0
    total = 0
    first_fail = ""
    if ctrf and isinstance(ctrf.get("results"), dict):
        summary = ctrf["results"].get("summary") or {}
        tests = ctrf["results"].get("tests") or []
        passed = int(summary.get("passed") or 0)
        total = int(summary.get("tests") or len(tests))
        failed_n = int(summary.get("failed") or 0)
        lines.append(f"--- Terminal-Bench 2.1 Verifier (CTRF): {passed}/{total} passed, {failed_n} failed ---")

        # Scan full trace of failed tests BEFORE trimming so target files (e.g. /app/gblock.txt) are never lost
        target_files: list[str] = []
        for t in tests:
            if str(t.get("status") or "") == "passed":
                continue
            full_trace = str(t.get("trace") or "")
            for m in FILE_PATH_RE.finditer(full_trace):
                fp = m.group(1).lstrip("/")
                if fp.startswith("app/"):
                    fp = fp[4:]
                if fp and "test_outputs" not in fp and fp not in target_files:
                    target_files.append(fp)
        if target_files:
            lines.append(f"@@ Target files: {', '.join(target_files[:4])}")

        for t in tests:
            status = str(t.get("status") or "unknown")
            name = str(t.get("name") or "test")
            msg = str(t.get("message") or "").strip()
            trace = str(t.get("trace") or "").strip()
            if status == "passed":
                lines.append(f"+ PASS  {name}")
            else:
                lines.append(f"- FAIL  {name}")
                if msg:
                    lines.append(f"@@ {msg}")
                if trace:
                    tlines = trace.splitlines()
                    tail = tlines[-18:] if len(tlines) > 18 else tlines
                    for tline in tail:
                        lines.append(f"-   {tline}")
                if not first_fail:
                    e_line = next(
                        (l.strip() for l in trace.splitlines() if l.strip().startswith("E ")),
                        "",
                    )
                    first_fail = f"{name}: {e_line or msg or 'failed'}"[:180]
    exc = res.get("exception_info")
    if exc:
        lines.append("@@ Harness Exception")
        lines.append(f"- {json.dumps(exc)[:500]}")
        if not first_fail:
            first_fail = str(exc)[:180]
    return "\n".join(lines)[:5500], passed, total, first_fail


def _parse_trial(
    trial_dir: str,
    task_status: str,
) -> dict[str, Any] | None:
    try:
        traj = _fetch_json(f"{HF_BASE}/traces/{trial_dir}/agent/trajectory.json", timeout=25)
        res = _fetch_json(f"{HF_BASE}/traces/{trial_dir}/result.json", timeout=15)
    except Exception:
        return None
    ctrf: dict[str, Any] | None = None
    try:
        ctrf = _fetch_json(f"{HF_BASE}/traces/{trial_dir}/verifier/ctrf.json", timeout=12)
    except Exception:
        ctrf = None

    task_name = trial_dir.split("__", 1)[0]
    raw_steps = traj.get("steps") or []
    if not raw_steps:
        return None

    reward = float(((res.get("verifier_result") or {}).get("rewards") or {}).get("reward") or 0.0)
    problem_prompt = ""
    for s in raw_steps:
        if s.get("source") == "user":
            problem_prompt = _extract_task_description(str(s.get("message") or ""))
            break

    agent_steps_raw = [s for s in raw_steps if s.get("source") == "agent"]
    steps: list[dict[str, Any]] = []
    cmd_sigs: list[str] = []
    total_tokens = 0
    think_tokens = 0
    search_calls = 0

    for idx, s in enumerate(agent_steps_raw, start=1):
        msg = _clean_ansi(str(s.get("message") or "")).strip()
        reasoning = _clean_ansi(str(s.get("reasoning_content") or "")).strip()
        analysis_part = ""
        plan_part = ""
        if "Plan:" in msg:
            before, after = msg.split("Plan:", 1)
            analysis_part = before.replace("Analysis:", "").strip()
            plan_part = after.strip()
        else:
            analysis_part = msg.replace("Analysis:", "").strip()

        # Prefer concise Plan for actions, but use Analysis when Plan is just a completion boilerplate
        low_plan = plan_part.lower()
        is_noop_plan = any(
            k in low_plan
            for k in ("no further command", "no further action", "nothing further", "task is complete", "confirm completion")
        )
        content = analysis_part if (is_noop_plan or len(plan_part) < 18) else plan_part
        if plan_part and analysis_part and plan_part != analysis_part:
            thinking = f"Analysis: {analysis_part}\n\n{reasoning}".strip()
        else:
            thinking = reasoning or analysis_part

        obs_results = ((s.get("observation") or {}).get("results") or [])
        obs_text = "\n".join(str(r.get("content") or "") for r in obs_results)
        obs_text = _clean_ansi(obs_text)
        if obs_text.startswith("New Terminal Output:"):
            obs_text = obs_text[len("New Terminal Output:") :].lstrip("\n")
        obs_text = obs_text.strip()

        tcs_raw = s.get("tool_calls") or []
        is_last = idx >= len(agent_steps_raw) - 1
        parsed_tcs: list[dict[str, Any]] = []
        stage = "plan"

        if not tcs_raw:
            is_complete = is_last or "task has been completed" in msg.lower() or "task is complete" in msg.lower()
            if is_complete:
                stage = "verify"
                parsed_tcs.append(
                    {
                        "tool_call_id": f"{trial_dir}_s{idx}_finish",
                        "tool_name": "finish",
                        "command": f"finish: {analysis_part[:360]}",
                        "target_path": "",
                        "command_signature": "finish",
                        "stage_hint": "verify",
                        "exit_code": 0,
                        "is_error": False,
                        "output": obs_text[:1200],
                        "output_chars": len(obs_text),
                    }
                )
        else:
            # Merge multiple keystrokes in one Terminus batch into clean tool calls
            non_empty_cmds: list[tuple[str, str]] = []
            for tc_i, tc in enumerate(tcs_raw):
                args = tc.get("arguments") or {}
                ks = _clean_ansi(str(args.get("keystrokes") or "")).strip()
                tc_id = str(tc.get("tool_call_id") or f"{trial_dir}_s{idx}_{tc_i}")
                non_empty_cmds.append((tc_id, ks))

            all_empty = all(not ks for _, ks in non_empty_cmds)
            if all_empty:
                low_msg = msg.lower()
                looks_complete = is_last and any(
                    k in low_msg
                    for k in ("completed", "complete", "finished", "verified", "exists", "ready", "yes.")
                )
                if looks_complete:
                    stage = "verify"
                    tname = "finish"
                    cmd_str = f"finish: {analysis_part[:360]}"
                    sig = "finish"
                else:
                    stage = "execute"
                    tname = "wait_poll"
                    cmd_str = "wait for running command"
                    sig = "wait_poll: terminal"
                cmd_sigs.append(sig)
                is_err = _is_terminal_error(obs_text) if tname != "finish" else False
                parsed_tcs.append(
                    {
                        "tool_call_id": non_empty_cmds[0][0],
                        "tool_name": tname,
                        "command": cmd_str,
                        "target_path": "",
                        "command_signature": sig,
                        "stage_hint": stage,
                        "exit_code": 1 if is_err else 0,
                        "is_error": is_err,
                        "output": obs_text[:1600],
                        "output_chars": len(obs_text),
                    }
                )
            else:
                cmds_joined = "\n".join(ks for _, ks in non_empty_cmds if ks)
                first_cmd = next((ks for _, ks in non_empty_cmds if ks), "")
                stage = _classify_bash_stage(cmds_joined)
                if stage == "search":
                    search_calls += 1
                target_path = _extract_target_path(cmds_joined)
                is_err = _is_terminal_error(obs_text)
                sig_norm = re.sub(r"\s+", " ", first_cmd)[:64]
                sig = f"bash: {sig_norm}".strip()[:96]
                cmd_sigs.append(sig)
                cmd_clipped = (
                    cmds_joined
                    if len(cmds_joined) <= 2200
                    else cmds_joined[:1500] + "\n... (middle truncated) ...\n" + cmds_joined[-600:]
                )
                parsed_tcs.append(
                    {
                        "tool_call_id": non_empty_cmds[0][0],
                        "tool_name": "execute_bash",
                        "command": cmd_clipped,
                        "target_path": target_path,
                        "command_signature": sig,
                        "stage_hint": stage,
                        "exit_code": 1 if is_err else 0,
                        "is_error": is_err,
                        "output": obs_text[:1600],
                        "output_chars": len(obs_text),
                    }
                )

        metrics = s.get("metrics") or {}
        comp_tok = int(metrics.get("completion_tokens") or 0)
        prompt_tok = int(metrics.get("prompt_tokens") or 0)
        tok = comp_tok if comp_tok > 0 else max(
            32,
            (len(content) + len(thinking) + sum(len(c["command"]) + min(len(c["output"]), 600) for c in parsed_tcs)) // 4,
        )
        ttok = len(thinking) // 4
        total_tokens += max(tok, prompt_tok if idx == len(agent_steps_raw) else tok)
        think_tokens += ttok
        steps.append(
            {
                "step_id": f"{trial_dir}_step_{idx}",
                "step_number": idx,
                "role": "assistant",
                "thinking": thinking[:1600],
                "content": content[:1200],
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
        if cmd_sigs[i] == cmd_sigs[i - 1] and cmd_sigs[i] != "finish":
            cur_consec += 1
            is_wait = cmd_sigs[i].startswith("wait_poll:")
            thresh = 8 if is_wait else 3
            if cur_consec >= thresh and cur_consec > max_consec:
                max_consec = cur_consec
                top_consec_sig = cmd_sigs[i]
        else:
            cur_consec = 1
    has_loop = bool(top_consec_sig)

    verifier_report, v_passed, v_total, first_fail = _format_verifier_report(ctrf, res)
    pred_partial: float | None = (v_passed / v_total) if v_total > 0 else None

    is_invalid = task_status == "invalid" or bool(res.get("exception_info"))
    error_type: str | None = None
    stop_reason = "submit"
    if is_invalid and reward < 0.5:
        error_type = "infra_invalid"
        stop_reason = "infra_invalid"
    elif reward < 0.5 and has_loop:
        error_type = "stuck_in_loop"
        stop_reason = "stuck_in_loop"
    elif reward < 0.5 and v_passed > 0 and v_total > v_passed:
        error_type = "partial_verifier_pass"
        stop_reason = "submit"
    elif reward < 0.5:
        error_type = "verifier_failed"
        stop_reason = "submit"

    display_steps = steps if len(steps) <= 44 else (steps[:12] + steps[-32:])
    return {
        "trajectory_id": trial_dir,
        "run_id": "terminal-bench-2.1/terminus-2/glm-5.2",
        "checkpoint_step": 0,
        "task_id": task_name,
        "repo": "terminal-bench-2.1",
        "reward": reward,
        "stop_reason": stop_reason,
        "exit_status_raw": f"verifier {v_passed}/{v_total} passed" if v_total > 0 else task_status,
        "error_type": error_type,
        "pred_passes_gen_tests": pred_partial,
        "worker_host": "terminus-2 · GLM-5.2",
        "total_tokens": total_tokens,
        "think_ratio": round(think_tokens / max(total_tokens, 1), 3),
        "num_steps": len(steps),
        "num_search_calls": search_calls,
        "mean_entropy": None,
        "has_tool_loop": has_loop,
        "top_repeated_sig": top_consec_sig if max_consec >= 3 else "",
        "top_repeated_count": max_consec,
        "max_line_rep_ratio": 0.55 if has_loop else 0.0,
        "problem_statement": problem_prompt,
        "model_patch": verifier_report,
        "steps": display_steps,
        "_verifier_passed": v_passed,
        "_verifier_total": v_total,
        "_first_fail": first_fail,
        "_task_status": task_status,
    }


def _find_evidence_step(rec: dict[str, Any]) -> tuple[int, str]:
    steps = rec["steps"]
    if rec.get("has_tool_loop") and rec.get("top_repeated_sig"):
        sig = rec["top_repeated_sig"]
        for s in reversed(steps):
            for c in s["tool_calls"]:
                if c["command_signature"] == sig:
                    return s["step_number"], (c["command"] or sig)[:180]
    for s in reversed(steps):
        for c in s["tool_calls"]:
            if c.get("is_error") and c.get("output"):
                for line in c["output"].splitlines():
                    if any(k in line.lower() for k in ("error", "failed", "traceback", "fatal", "not found")):
                        return s["step_number"], line.strip()[:180]
    if rec.get("_first_fail"):
        last = steps[-1] if steps else None
        return (last["step_number"] if last else 1), str(rec["_first_fail"])[:180]
    last = steps[-1] if steps else None
    return (last["step_number"] if last else 1), (last["content"][:180] if last else "")


def export_terminal_bench_bundle(output_dir: Path) -> dict[str, Any]:
    """Fetch real Terminal-Bench 2.1 ATIF traces and export compact static UI bundle."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = _fetch_json(f"{HF_BASE}/results_summary.json", timeout=15)
    per_task: dict[str, str] = summary.get("per_task") or {}
    tree = _fetch_json(HF_TREE_API, timeout=15)
    trial_dirs = sorted(d["path"].split("/", 1)[1] for d in tree if d.get("type") == "directory")

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = {
            pool.submit(_parse_trial, td, per_task.get(td.split("__", 1)[0], "fail")): td
            for td in trial_dirs
        }
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is not None:
                records.append(rec)

    # Sort: concise, easy-to-understand failures first (e.g. fix-git, db-wal-recovery), then other fails, then passes
    preferred_order = [
        "fix-git",
        "db-wal-recovery",
        "break-filter-js-from-html",
        "cancel-async-tasks",
        "large-scale-text-editing",
        "gcode-to-text",
        "query-optimize",
        "train-fasttext",
    ]
    pref_rank = {name: i for i, name in enumerate(preferred_order)}

    def _sort_key(r: dict[str, Any]) -> tuple[int, int, int, str]:
        failed_rank = 0 if r["reward"] < 0.5 else 1
        p = pref_rank.get(r["task_id"], 999)
        return (failed_rank, p, r["num_steps"], r["task_id"])

    records.sort(key=_sort_key)

    findings: list[dict[str, Any]] = []
    finding_by_tid: dict[str, dict[str, Any]] = {}
    for r in records:
        if r["reward"] >= 0.5 and not r["has_tool_loop"]:
            continue
        snum, quote = _find_evidence_step(r)
        if r["reward"] >= 0.5 and r["has_tool_loop"]:
            label = "stuck_in_loop"
            qid = "L1"
        elif r["error_type"] == "infra_invalid":
            label = "infra_invalid"
            qid = "R1"
        elif r["error_type"] == "partial_verifier_pass":
            label = "partial_verifier_pass"
            qid = "S5"
        elif r["has_tool_loop"]:
            label = "stuck_in_loop"
            qid = "L1"
        else:
            label = "verifier_failed"
            qid = "S5"
        item = {
            "query_id": qid,
            "trajectory_id": r["trajectory_id"],
            "task_id": r["task_id"],
            "repo": r["repo"],
            "reward": r["reward"],
            "checkpoint_step": 0,
            "step_number": snum,
            "label": label,
            "span_start": 0,
            "span_end": len(quote),
            "span_text": quote,
        }
        findings.append(item)
        finding_by_tid[r["trajectory_id"]] = item

    rollouts_index = []
    for r in records:
        fitem = finding_by_tid.get(r["trajectory_id"])
        v_p = r.pop("_verifier_passed", 0)
        v_t = r.pop("_verifier_total", 0)
        r.pop("_first_fail", None)
        r.pop("_task_status", None)
        if r["reward"] >= 0.5:
            flabel = "resolved"
        else:
            flabel = fitem["label"] if fitem else "verifier_failed"
        rollouts_index.append(
            {
                "trajectory_id": r["trajectory_id"],
                "task_id": r["task_id"],
                "repo": f"{v_p}/{v_t} tests" if v_t > 0 else "terminal-bench-2.1",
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
                "finding_label": flabel,
                "finding_query_id": fitem["query_id"] if fitem else "",
                "finding_step": fitem["step_number"] if fitem else None,
                "finding_quote": fitem["span_text"] if fitem else "",
                "sibling_trajectory_id": None,
                "sibling_reward": None,
            }
        )

    snap = hashlib.sha256(",".join(r["trajectory_id"] for r in records).encode()).hexdigest()[:16]
    bundle = {
        "schema_version": "2.0",
        "snapshot_id": snap,
        "kv_backend": "terminal-bench-2.1",
        "meta": {
            "run_id": "terminal-bench-2.1/terminus-2/glm-5.2",
            "dataset_source": f"{HF_REPO} (Harbor ATIF-v1.7)",
            "num_trajectories": len(records),
            "num_steps": sum(r["num_steps"] for r in records),
            "checkpoints": [],
            "ckpt_a": 0,
            "ckpt_b": 0,
        },
        "rollouts": rollouts_index,
        "sql_presets": TBENCH_SQL_PRESETS,
        "monitoring": {"timeseries": [], "errors": [], "plateaus": [], "grpo": []},
        "triage": {
            "errors": [r for r in rollouts_index if r["error_type"] is not None],
            "long_outliers": sorted(rollouts_index, key=lambda x: -x["total_tokens"])[:25],
            "inefficient_winners": [r for r in rollouts_index if r["reward"] >= 0.5 and r["num_steps"] >= 35],
            "flips": [],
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
            "verifier_shortcuts": [f for f in findings if f["label"] == "partial_verifier_pass"],
            "findings": findings,
        },
        "checkpoint_diff": {"scoreboard": [], "pairs": []},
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
        "query_costs": [],
        "layout": {
            "title": "Quail Trajectory Audit",
            "tabs": ["explorer"],
        },
    }

    traces_dir = output_dir / "tbench-traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    for old_file in traces_dir.glob("*.json"):
        old_file.unlink()
    for r in records:
        (traces_dir / f"{r['trajectory_id']}.json").write_text(
            json.dumps(r, separators=(",", ":"))
        )
    (output_dir / "tbench-bundle.json").write_text(json.dumps(bundle, separators=(",", ":")))
    return {
        "num_trajectories": len(records),
        "num_resolved": sum(1 for r in records if r["reward"] >= 0.5),
        "num_failed": sum(1 for r in records if r["reward"] < 0.5),
        "num_loops": sum(1 for r in records if r["has_tool_loop"]),
        "breakdown": dict(Counter(r["finding_label"] for r in rollouts_index)),
        "bundle_kb": round((output_dir / "tbench-bundle.json").stat().st_size / 1024, 1),
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "ui" / "public"
    print(json.dumps(export_terminal_bench_bundle(out), indent=2))
