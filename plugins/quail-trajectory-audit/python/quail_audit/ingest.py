"""Incremental parallel shredding into Iceberg + SlateDB watermarks and O(1) index."""

from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from quail_audit.detect import DetectionResult, detect_source
from quail_audit.storage.iceberg import AppendReport, IcebergTraceWarehouse
from quail_audit.storage.schema import (
    CANONICAL_SCHEMAS,
    command_signature_hash,
    extract_target_path,
    infer_stage_hint,
    line_repetition_ratio,
    normalize_command_signature,
    window_sha256,
)

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class IngestReport:
    """Timing and volume summary of one incremental ingest run."""

    detection: DetectionResult
    files_total: int
    files_skipped_watermark: int
    files_ingested: int
    bytes_read: int
    trajectories_ingested: int
    steps_ingested: int
    tool_calls_ingested: int
    elapsed_seconds: float
    throughput_mb_per_second: float
    snapshot_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_format": self.detection.source_format,
            "grouping_columns": self.detection.grouping_columns,
            "files_total": self.files_total,
            "files_skipped_watermark": self.files_skipped_watermark,
            "files_ingested": self.files_ingested,
            "bytes_read": self.bytes_read,
            "trajectories_ingested": self.trajectories_ingested,
            "steps_ingested": self.steps_ingested,
            "tool_calls_ingested": self.tool_calls_ingested,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "throughput_mb_per_second": round(self.throughput_mb_per_second, 2),
            "snapshot_id": self.snapshot_id,
        }


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


def _split_think(text: str) -> tuple[str, str]:
    if not text:
        return "", ""
    matches = _THINK_RE.findall(text)
    if not matches:
        return "", text
    thinking = "\n".join(m.strip() for m in matches)
    cleaned = _THINK_RE.sub("", text).strip()
    return thinking, cleaned


def _detect_tool_loop(sig_hashes: list[int]) -> bool:
    if len(sig_hashes) < 3:
        return False
    consec = 1
    for idx in range(1, len(sig_hashes)):
        if sig_hashes[idx] == sig_hashes[idx - 1]:
            consec += 1
            if consec >= 3:
                return True
        else:
            consec = 1
    for period in (2, 3, 4):
        if len(sig_hashes) < period * 2:
            continue
        for start in range(len(sig_hashes) - period * 2 + 1):
            if (
                sig_hashes[start : start + period]
                == sig_hashes[start + period : start + period * 2]
            ):
                return True
    return False


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        if value > 1e15:
            return datetime.fromtimestamp(value / 1e9, tz=timezone.utc)
        if value > 1e12:
            return datetime.fromtimestamp(value / 1e3, tz=timezone.utc)
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def _file_etag(path: Path) -> tuple[str, int]:
    stat = path.stat()
    raw = f"{stat.st_size}:{stat.st_mtime_ns}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16], stat.st_size


def _shred_messages_record(
    record: dict[str, Any],
    *,
    run_id: str,
    trajectory_id: str,
    task_id: str,
    checkpoint_step: int,
    group_id: str,
    rollout_index: int,
    reward: float,
    format_reward: float,
    status: str,
    stop_reason: str,
    error_type: str | None,
    worker_host: str,
    messages: list[dict[str, Any]],
    wall_seconds: float,
    mean_entropy: float | None,
    kl_divergence: float | None,
    gen_tests_correct: int | None,
    pred_passes_gen_test: int | None,
    started_at: datetime,
    out_trajs: list[dict[str, Any]],
    out_steps: list[dict[str, Any]],
    out_calls: list[dict[str, Any]],
    out_results: list[dict[str, Any]],
) -> None:
    total_tokens = 0
    think_tokens_sum = 0
    max_rep = 0.0
    num_search = 0
    num_edit = 0
    num_verify = 0
    num_tool_errors = 0
    sig_hashes: list[int] = []
    pending_calls: dict[str, int] = {}
    prev_text = ""

    step_num = 0
    for msg in messages:
        role = str(msg.get("role") or msg.get("source") or "assistant").lower()
        raw_content = msg.get("content") or msg.get("message") or ""
        if not isinstance(raw_content, str):
            raw_content = json.dumps(raw_content, ensure_ascii=False)
        explicit_think = msg.get("reasoning_content") or msg.get("thinking") or ""
        if explicit_think:
            thinking, content = str(explicit_think), raw_content
        else:
            thinking, content = _split_think(raw_content)

        if role == "tool":
            call_id = str(msg.get("tool_call_id") or "")
            if not call_id and len(pending_calls) == 1:
                call_id = next(iter(pending_calls))
            pending_calls.pop(call_id, None)
            is_err = bool(msg.get("is_error", False))
            exit_code = int(msg.get("exit_code", 1 if is_err else 0))
            if not is_err and exit_code != 0:
                is_err = True
            if is_err:
                num_tool_errors += 1
            out_results.append(
                {
                    "tool_call_id": call_id or f"{trajectory_id}:tr:{step_num}",
                    "trajectory_id": trajectory_id,
                    "run_id": run_id,
                    "checkpoint_step": checkpoint_step,
                    "exit_code": exit_code,
                    "is_error": is_err,
                    "output": raw_content,
                    "output_chars": len(raw_content),
                    "duration_seconds": float(msg.get("duration_seconds", 0.0) or 0.0),
                }
            )
            prev_text = raw_content[-1200:]
            continue

        step_num += 1
        step_tokens = int(
            msg.get("tokens") or _estimate_tokens(thinking) + _estimate_tokens(content)
        )
        step_think_tokens = int(msg.get("think_tokens") or _estimate_tokens(thinking))
        total_tokens += step_tokens
        think_tokens_sum += step_think_tokens
        rep = line_repetition_ratio(thinking or content)
        if rep > max_rep:
            max_rep = rep

        raw_calls = msg.get("tool_calls") or []
        step_stage = "planning"
        for call_idx, call in enumerate(raw_calls):
            func = call.get("function") if isinstance(call, dict) else None
            tool_name = str(
                (func.get("name") if isinstance(func, dict) else None)
                or call.get("function_name")
                or call.get("name")
                or "tool"
            )
            raw_args = (
                func.get("arguments")
                if isinstance(func, dict)
                else call.get("arguments")
            )
            if isinstance(raw_args, dict):
                args_dict = raw_args
                args_json = json.dumps(raw_args, separators=(",", ":"))
            elif isinstance(raw_args, str):
                args_json = raw_args
                try:
                    parsed_args = json.loads(raw_args)
                    args_dict = parsed_args if isinstance(parsed_args, dict) else {}
                except json.JSONDecodeError:
                    args_dict = {}
            else:
                args_dict, args_json = {}, "{}"

            command = str(
                args_dict.get("command")
                or args_dict.get("cmd")
                or args_dict.get("query")
                or args_dict.get("pattern")
                or ""
            )
            target_path = str(
                args_dict.get("path")
                or args_dict.get("file_path")
                or extract_target_path(command, args_json)
            )
            sig = normalize_command_signature(tool_name, command, target_path)
            sig_hash = command_signature_hash(sig)
            sig_hashes.append(sig_hash)
            stage_hint = infer_stage_hint(tool_name, command, content)
            step_stage = stage_hint
            if stage_hint == "search_localization":
                num_search += 1
            elif stage_hint == "execution":
                num_edit += 1
            elif stage_hint == "verification":
                num_verify += 1

            call_id = str(
                call.get("id")
                or call.get("tool_call_id")
                or f"{trajectory_id}:c:{step_num}:{call_idx}"
            )
            pending_calls[call_id] = step_num
            out_calls.append(
                {
                    "tool_call_id": call_id,
                    "trajectory_id": trajectory_id,
                    "run_id": run_id,
                    "checkpoint_step": checkpoint_step,
                    "task_id": task_id,
                    "step_number": step_num,
                    "tool_name": tool_name,
                    "command": command,
                    "args_json": args_json,
                    "target_path": target_path,
                    "command_signature": sig,
                    "command_signature_hash": sig_hash,
                    "stage_hint": stage_hint,
                }
            )

            if "observation" in msg and isinstance(msg["observation"], dict):
                for obs in msg["observation"].get("results") or []:
                    if obs.get("source_call_id") == call_id:
                        obs_text = str(obs.get("content") or "")
                        obs_err = bool(obs.get("is_error", False))
                        if obs_err:
                            num_tool_errors += 1
                        out_results.append(
                            {
                                "tool_call_id": call_id,
                                "trajectory_id": trajectory_id,
                                "run_id": run_id,
                                "checkpoint_step": checkpoint_step,
                                "exit_code": 1 if obs_err else 0,
                                "is_error": obs_err,
                                "output": obs_text,
                                "output_chars": len(obs_text),
                                "duration_seconds": 0.0,
                            }
                        )

        if not raw_calls:
            step_stage = infer_stage_hint("", "", content)

        win_text = f"Prev: {prev_text[:1200]}\nThink: {thinking[:1500]}\nReply: {content[:1500]}"
        out_steps.append(
            {
                "step_id": f"{trajectory_id}:s:{step_num}",
                "trajectory_id": trajectory_id,
                "run_id": run_id,
                "checkpoint_step": checkpoint_step,
                "task_id": task_id,
                "step_number": step_num,
                "role": role,
                "thinking": thinking,
                "content": content,
                "tokens": step_tokens,
                "think_tokens": step_think_tokens,
                "mean_entropy": msg.get("mean_entropy", mean_entropy),
                "line_rep_ratio": rep,
                "stage_hint": step_stage,
                "window_sha256": window_sha256(win_text),
                "timestamp": _parse_timestamp(msg.get("timestamp") or started_at),
            }
        )
        prev_text = content[:1200]

    total_tokens = int(record.get("total_tokens") or total_tokens)
    think_tokens_sum = int(record.get("think_tokens") or think_tokens_sum)
    think_ratio = think_tokens_sum / total_tokens if total_tokens > 0 else 0.0
    out_trajs.append(
        {
            "trajectory_id": trajectory_id,
            "run_id": run_id,
            "checkpoint_step": checkpoint_step,
            "task_id": task_id,
            "group_id": group_id,
            "rollout_index": rollout_index,
            "reward": float(reward),
            "format_reward": float(format_reward),
            "status": status,
            "stop_reason": stop_reason,
            "error_type": error_type,
            "worker_host": worker_host,
            "total_tokens": total_tokens,
            "think_tokens": think_tokens_sum,
            "think_ratio": round(think_ratio, 4),
            "num_steps": step_num,
            "num_search_calls": num_search,
            "num_edit_calls": num_edit,
            "num_verify_calls": num_verify,
            "num_tool_errors": num_tool_errors,
            "wall_seconds": float(wall_seconds),
            "mean_entropy": mean_entropy,
            "kl_divergence": kl_divergence,
            "gen_tests_correct": gen_tests_correct,
            "pred_passes_gen_test": pred_passes_gen_test,
            "max_line_rep_ratio": round(max_rep, 4),
            "has_tool_loop": _detect_tool_loop(sig_hashes),
            "started_at": started_at,
        }
    )


def _shred_harbor_trial(
    result_path: Path,
    default_run_id: str,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    trajs: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    res = json.loads(result_path.read_text(encoding="utf-8"))
    traj_path = result_path.parent / "agent" / "trajectory.json"
    if not traj_path.exists():
        traj_path = result_path.parent / "trajectory.json"
    atif = (
        json.loads(traj_path.read_text(encoding="utf-8")) if traj_path.exists() else {}
    )

    rewards = (res.get("verifier_result") or {}).get("rewards") or {}
    reward_val = float(rewards.get("reward", res.get("reward", 0.0)) or 0.0)
    exc = res.get("exception_info") or {}
    error_type = exc.get("exception_type") if isinstance(exc, dict) else None
    run_id = str(res.get("job_id") or default_run_id)
    task_id = str(res.get("task_name") or result_path.parent.name)
    trajectory_id = str(
        res.get("trial_name") or atif.get("session_id") or result_path.parent.name
    )
    raw_steps = atif.get("steps") or []
    messages = []
    for item in raw_steps:
        source = str(item.get("source") or "agent").lower()
        role = "assistant" if source in ("agent", "assistant") else source
        messages.append(
            {
                "role": role,
                "content": item.get("message") or "",
                "reasoning_content": item.get("reasoning_content") or "",
                "tool_calls": item.get("tool_calls") or [],
                "observation": item.get("observation") or {},
                "tokens": int(
                    (item.get("metrics") or {}).get("completion_tokens", 0) or 0
                ),
                "timestamp": item.get("timestamp"),
            }
        )

    _shred_messages_record(
        res,
        run_id=run_id,
        trajectory_id=trajectory_id,
        task_id=task_id,
        checkpoint_step=int(res.get("checkpoint_step") or 0),
        group_id=task_id,
        rollout_index=0,
        reward=reward_val,
        format_reward=1.0 if not error_type else 0.0,
        status="error"
        if error_type
        else ("success" if reward_val >= 0.5 else "failed"),
        stop_reason=str(error_type or "submitted"),
        error_type=str(error_type) if error_type else None,
        worker_host=str(res.get("worker_host") or "harbor-worker"),
        messages=messages,
        wall_seconds=float(res.get("wall_seconds", 0.0) or 0.0),
        mean_entropy=None,
        kl_divergence=None,
        gen_tests_correct=None,
        pred_passes_gen_test=None,
        started_at=_parse_timestamp(res.get("started_at")),
        out_trajs=trajs,
        out_steps=steps,
        out_calls=calls,
        out_results=results,
    )
    return trajs, steps, calls, results


def _shred_otel_rows(
    rows: list[dict[str, Any]],
    default_run_id: str,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["trace_id"]), []).append(row)

    trajs: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    for trace_id, spans in grouped.items():
        spans.sort(key=lambda s: int(s.get("start_time_unix_nano") or 0))
        run_id = default_run_id
        task_id = trace_id
        ckpt = 0
        group_id = trace_id
        reward = 0.0
        error_type: str | None = None
        worker_host = "otel-worker"
        messages: list[dict[str, Any]] = []
        min_ts = spans[0].get("start_time_unix_nano")

        for span in spans:
            attrs = span.get("attributes") or {}
            if isinstance(attrs, str):
                try:
                    attrs = json.loads(attrs)
                except json.JSONDecodeError:
                    attrs = {}
            if "experiment.id" in attrs:
                run_id = str(attrs["experiment.id"])
            elif "service.name" in attrs:
                run_id = str(attrs["service.name"])
            if "eval.task_id" in attrs:
                task_id = str(attrs["eval.task_id"])
            if "checkpoint_step" in attrs:
                ckpt = int(attrs["checkpoint_step"])
            if "rl.group_id" in attrs:
                group_id = str(attrs["rl.group_id"])
            if "eval.reward" in attrs:
                reward = float(attrs["eval.reward"])
            if "host.name" in attrs:
                worker_host = str(attrs["host.name"])
            if str(span.get("status_code") or "").upper() == "ERROR":
                error_type = str(
                    attrs.get("error.type")
                    or span.get("status_message")
                    or "otel_error"
                )

            op = str(
                attrs.get("gen_ai.operation.name") or span.get("name") or ""
            ).lower()
            if "tool" in op:
                call_id = str(span.get("span_id"))
                tool_name = str(
                    attrs.get("gen_ai.tool.name")
                    or attrs.get("tool.name")
                    or span.get("name")
                )
                tool_args = (
                    attrs.get("gen_ai.tool.arguments")
                    or attrs.get("tool.arguments")
                    or "{}"
                )
                tool_out = str(
                    attrs.get("gen_ai.tool.output") or attrs.get("tool.output") or ""
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "function": {"name": tool_name, "arguments": tool_args},
                            }
                        ],
                        "timestamp": span.get("start_time_unix_nano"),
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": tool_out,
                        "is_error": str(span.get("status_code") or "").upper()
                        == "ERROR",
                        "duration_seconds": float(
                            (
                                int(span.get("end_time_unix_nano") or 0)
                                - int(span.get("start_time_unix_nano") or 0)
                            )
                            / 1e9
                        ),
                    }
                )
            elif (
                "chat" in op
                or "completion" in op
                or "llm" in op
                or "gen_ai.completion" in attrs
            ):
                messages.append(
                    {
                        "role": "assistant",
                        "content": str(
                            attrs.get("gen_ai.completion")
                            or attrs.get("llm.output")
                            or ""
                        ),
                        "reasoning_content": str(attrs.get("gen_ai.reasoning") or ""),
                        "tokens": int(attrs.get("gen_ai.usage.output_tokens") or 0),
                        "timestamp": span.get("start_time_unix_nano"),
                    }
                )

        _shred_messages_record(
            {},
            run_id=run_id,
            trajectory_id=trace_id,
            task_id=task_id,
            checkpoint_step=ckpt,
            group_id=group_id,
            rollout_index=0,
            reward=reward,
            format_reward=1.0 if error_type is None else 0.0,
            status="error"
            if error_type
            else ("success" if reward >= 0.5 else "failed"),
            stop_reason=error_type or "submitted",
            error_type=error_type,
            worker_host=worker_host,
            messages=messages,
            wall_seconds=0.0,
            mean_entropy=None,
            kl_divergence=None,
            gen_tests_correct=None,
            pred_passes_gen_test=None,
            started_at=_parse_timestamp(min_ts),
            out_trajs=trajs,
            out_steps=steps,
            out_calls=calls,
            out_results=results,
        )
    return trajs, steps, calls, results


def _read_records(file_path: Path) -> list[dict[str, Any]]:
    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        return pq.read_table(file_path).to_pylist()
    if suffix in (".jsonl", ".ndjson"):
        rows = []
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if text:
                    rows.append(json.loads(text))
        return rows
    if suffix == ".json":
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else [payload]
    return []


def _shred_file(
    file_path: Path,
    detection: DetectionResult,
    default_run_id: str,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    if detection.source_format == "harbor_dir":
        return _shred_harbor_trial(file_path, default_run_id)

    rows = _read_records(file_path)
    if detection.source_format == "otel_spans":
        return _shred_otel_rows(rows, default_run_id)

    mapping = detection.mapping
    trajs: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        run_id = str(
            row.get(mapping.get("run_col", "run_id"))
            or row.get("job_id")
            or default_run_id
        )
        ckpt_col = mapping.get("checkpoint_col") or detection.grouping_columns.get(
            "checkpoint_step"
        )
        checkpoint_step = int(row.get(ckpt_col) or 0) if ckpt_col else 0
        task_col = (
            mapping.get("task_col")
            or detection.grouping_columns.get("task_id")
            or "task_id"
        )
        task_id = str(row.get(task_col) or f"task-{idx}")
        traj_col = (
            mapping.get("trajectory_col")
            or detection.grouping_columns.get("trajectory_id")
            or "trajectory_id"
        )
        trajectory_id = str(
            row.get(traj_col) or f"{run_id}:{checkpoint_step}:{task_id}:{idx}"
        )
        group_col = mapping.get("group_col") or detection.grouping_columns.get(
            "group_id"
        )
        group_id = (
            str(row.get(group_col) or f"{checkpoint_step}:{task_id}")
            if group_col
            else f"{checkpoint_step}:{task_id}"
        )
        reward_col = mapping.get("reward_col") or (
            "resolved" if "resolved" in row else "reward"
        )
        reward = float(row.get(reward_col, 0.0) or 0.0)
        format_reward = float(
            row.get("format_reward", 1.0 if reward >= 0 else 0.0) or 0.0
        )
        error_type = row.get("error_type")
        stop_reason = str(
            row.get("stop_reason")
            or row.get("exit_status")
            or ("error" if error_type else "submitted")
        )
        if error_type is None and stop_reason in (
            "timeout",
            "sandbox_timeout",
            "token_budget_exceeded",
            "output_truncated",
            "context_window",
            "infra_aborted",
        ):
            error_type = stop_reason
        status = str(
            row.get("status")
            or ("error" if error_type else ("success" if reward >= 0.5 else "failed"))
        )
        raw_msgs = (
            row.get(mapping.get("content_col", "trajectory"))
            or row.get("messages")
            or row.get("steps")
            or row.get("responses")
            or []
        )
        if isinstance(raw_msgs, str):
            try:
                parsed = json.loads(raw_msgs)
                raw_msgs = (
                    parsed
                    if isinstance(parsed, list)
                    else [{"role": "assistant", "content": raw_msgs}]
                )
            except json.JSONDecodeError:
                raw_msgs = [{"role": "assistant", "content": raw_msgs}]

        _shred_messages_record(
            row,
            run_id=run_id,
            trajectory_id=trajectory_id,
            task_id=task_id,
            checkpoint_step=checkpoint_step,
            group_id=group_id,
            rollout_index=int(row.get("rollout_index", idx) or 0),
            reward=reward,
            format_reward=format_reward,
            status=status,
            stop_reason=stop_reason,
            error_type=str(error_type) if error_type else None,
            worker_host=str(row.get("worker_host") or "worker-0"),
            messages=raw_msgs,
            wall_seconds=float(row.get("wall_seconds", 0.0) or 0.0),
            mean_entropy=float(row["mean_entropy"])
            if row.get("mean_entropy") is not None
            else (float(row["entropy"]) if row.get("entropy") is not None else None),
            kl_divergence=float(row["kl_divergence"])
            if row.get("kl_divergence") is not None
            else None,
            gen_tests_correct=int(row["gen_tests_correct"])
            if row.get("gen_tests_correct") is not None
            else None,
            pred_passes_gen_test=int(row["pred_passes_gen_test"])
            if row.get("pred_passes_gen_test") is not None
            else None,
            started_at=_parse_timestamp(row.get("started_at")),
            out_trajs=trajs,
            out_steps=steps,
            out_calls=calls,
            out_results=results,
        )

    return trajs, steps, calls, results


def _rows_to_table(table_name: str, rows: list[dict[str, Any]]) -> pa.Table:
    schema = CANONICAL_SCHEMAS[table_name]
    if not rows:
        return schema.empty_table()
    return pa.Table.from_pylist(rows, schema=schema)


def ingest_source(
    source_uri: str | Path,
    warehouse: IcebergTraceWarehouse,
    *,
    run_id: str | None = None,
    mapping_path: str | Path | None = None,
    max_workers: int = 8,
) -> IngestReport:
    """Incrementally ingest only un-watermarked trace files into Iceberg."""
    started = time.perf_counter()
    detection = detect_source(source_uri, mapping_path=mapping_path)
    default_run_id = run_id or Path(source_uri).stem or "run-0"

    if detection.source_format == "canonical_iceberg":
        return IngestReport(
            detection=detection,
            files_total=0,
            files_skipped_watermark=0,
            files_ingested=0,
            bytes_read=0,
            trajectories_ingested=0,
            steps_ingested=0,
            tool_calls_ingested=0,
            elapsed_seconds=time.perf_counter() - started,
            throughput_mb_per_second=0.0,
            snapshot_id=warehouse.snapshot_id(),
        )

    pending: list[tuple[Path, str, int]] = []
    skipped = 0
    for file_str in detection.files:
        path = Path(file_str)
        etag, size_bytes = _file_etag(path)
        wm = warehouse.kv.get_watermark(detection.source_uri, file_str)
        if wm is not None and wm.get("etag") == etag:
            skipped += 1
            continue
        pending.append((path, etag, size_bytes))

    if not pending:
        return IngestReport(
            detection=detection,
            files_total=len(detection.files),
            files_skipped_watermark=skipped,
            files_ingested=0,
            bytes_read=0,
            trajectories_ingested=0,
            steps_ingested=0,
            tool_calls_ingested=0,
            elapsed_seconds=time.perf_counter() - started,
            throughput_mb_per_second=0.0,
            snapshot_id=warehouse.snapshot_id(),
        )

    all_trajs: list[dict[str, Any]] = []
    all_steps: list[dict[str, Any]] = []
    all_calls: list[dict[str, Any]] = []
    all_results: list[dict[str, Any]] = []
    bytes_read = sum(size for _, _, size in pending)

    workers = min(max_workers, len(pending))
    if workers <= 1:
        shredded = [
            _shred_file(path, detection, default_run_id) for path, _, _ in pending
        ]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            shredded = list(
                pool.map(
                    lambda item: _shred_file(item[0], detection, default_run_id),
                    pending,
                )
            )

    for trajs, steps, calls, results in shredded:
        all_trajs.extend(trajs)
        all_steps.extend(steps)
        all_calls.extend(calls)
        all_results.extend(results)

    run_ids = sorted({row["run_id"] for row in all_trajs}) or [default_run_id]
    run_rows = [
        {
            "run_id": rid,
            "experiment_name": rid,
            "model_name": "unknown",
            "source_format": detection.source_format,
            "source_uri": detection.source_uri,
            "config_json": json.dumps(detection.grouping_columns),
            "started_at": datetime.now(timezone.utc),
        }
        for rid in run_ids
    ]

    warehouse.append_tables(
        {
            "runs": _rows_to_table("runs", run_rows),
            "trajectories": _rows_to_table("trajectories", all_trajs),
            "steps": _rows_to_table("steps", all_steps),
            "tool_calls": _rows_to_table("tool_calls", all_calls),
            "tool_results": _rows_to_table("tool_results", all_results),
        }
    )

    for path, etag, size_bytes in pending:
        warehouse.kv.put_watermark(detection.source_uri, str(path), etag, size_bytes)

    elapsed = time.perf_counter() - started
    mb_per_s = (bytes_read / (1024 * 1024)) / elapsed if elapsed > 0 else 0.0
    return IngestReport(
        detection=detection,
        files_total=len(detection.files),
        files_skipped_watermark=skipped,
        files_ingested=len(pending),
        bytes_read=bytes_read,
        trajectories_ingested=len(all_trajs),
        steps_ingested=len(all_steps),
        tool_calls_ingested=len(all_calls),
        elapsed_seconds=elapsed,
        throughput_mb_per_second=mb_per_s,
        snapshot_id=warehouse.snapshot_id(),
    )


class IcebergRolloutWriter:
    """Direct trainer sink appending checkpoint rollout batches into Iceberg."""

    def __init__(self, warehouse: IcebergTraceWarehouse, run_id: str) -> None:
        self.warehouse = warehouse
        self.run_id = run_id

    def append_checkpoint(
        self,
        checkpoint_step: int,
        rollouts: list[dict[str, Any]],
    ) -> AppendReport:
        trajs: list[dict[str, Any]] = []
        steps: list[dict[str, Any]] = []
        calls: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        for idx, row in enumerate(rollouts):
            _shred_messages_record(
                row,
                run_id=self.run_id,
                trajectory_id=str(
                    row.get("trajectory_id")
                    or f"{self.run_id}:c{checkpoint_step}:{idx}"
                ),
                task_id=str(row.get("task_id") or f"task-{idx}"),
                checkpoint_step=checkpoint_step,
                group_id=str(
                    row.get("group_id")
                    or f"{checkpoint_step}:{row.get('task_id', idx)}"
                ),
                rollout_index=int(row.get("rollout_index", idx)),
                reward=float(row.get("reward", 0.0)),
                format_reward=float(row.get("format_reward", 1.0)),
                status=str(
                    row.get("status")
                    or ("success" if float(row.get("reward", 0.0)) >= 0.5 else "failed")
                ),
                stop_reason=str(row.get("stop_reason") or "submitted"),
                error_type=row.get("error_type"),
                worker_host=str(row.get("worker_host") or "trainer-0"),
                messages=row.get("messages") or [],
                wall_seconds=float(row.get("wall_seconds", 0.0)),
                mean_entropy=row.get("mean_entropy"),
                kl_divergence=row.get("kl_divergence"),
                gen_tests_correct=row.get("gen_tests_correct"),
                pred_passes_gen_test=row.get("pred_passes_gen_test"),
                started_at=_parse_timestamp(row.get("started_at")),
                out_trajs=trajs,
                out_steps=steps,
                out_calls=calls,
                out_results=results,
            )
        return self.warehouse.append_tables(
            {
                "trajectories": _rows_to_table("trajectories", trajs),
                "steps": _rows_to_table("steps", steps),
                "tool_calls": _rows_to_table("tool_calls", calls),
                "tool_results": _rows_to_table("tool_results", results),
            }
        )


def open_traces(
    source_uri: str | Path,
    *,
    warehouse_dir: str | Path | None = None,
    mapping_path: str | Path | None = None,
    run_id: str | None = None,
) -> tuple[IcebergTraceWarehouse, DetectionResult, IngestReport]:
    """Unified DataFusion entry point: auto-detect, incrementally ingest if raw, and open."""
    source_path = Path(source_uri)
    detection = detect_source(source_path, mapping_path=mapping_path)
    if detection.source_format == "canonical_iceberg":
        warehouse = IcebergTraceWarehouse(source_path)
        report = ingest_source(source_path, warehouse, run_id=run_id)
        return warehouse, detection, report

    if warehouse_dir is None:
        slug = hashlib.sha256(str(source_path.resolve()).encode("utf-8")).hexdigest()[
            :12
        ]
        warehouse_dir = Path.cwd() / ".quail-audit" / "warehouses" / slug
    warehouse = IcebergTraceWarehouse(warehouse_dir)
    report = ingest_source(
        source_path,
        warehouse,
        run_id=run_id,
        mapping_path=mapping_path,
    )
    return warehouse, detection, report
