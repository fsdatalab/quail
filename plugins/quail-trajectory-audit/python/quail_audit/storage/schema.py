"""Canonical Arrow schemas and zero-GPU structural signal extractors."""

from __future__ import annotations

import hashlib
import re

import pyarrow as pa

RUNS_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("experiment_name", pa.string()),
        ("model_name", pa.string()),
        ("source_format", pa.string()),
        ("source_uri", pa.string()),
        ("config_json", pa.string()),
        ("started_at", pa.timestamp("us", tz="UTC")),
    ]
)

TRAJECTORIES_SCHEMA = pa.schema(
    [
        ("trajectory_id", pa.string()),
        ("run_id", pa.string()),
        ("checkpoint_step", pa.int64()),
        ("task_id", pa.string()),
        ("group_id", pa.string()),
        ("rollout_index", pa.int32()),
        ("reward", pa.float64()),
        ("format_reward", pa.float64()),
        ("status", pa.string()),
        ("stop_reason", pa.string()),
        ("error_type", pa.string()),
        ("worker_host", pa.string()),
        ("total_tokens", pa.int64()),
        ("think_tokens", pa.int64()),
        ("think_ratio", pa.float64()),
        ("num_steps", pa.int32()),
        ("num_search_calls", pa.int32()),
        ("num_edit_calls", pa.int32()),
        ("num_verify_calls", pa.int32()),
        ("num_tool_errors", pa.int32()),
        ("wall_seconds", pa.float64()),
        ("mean_entropy", pa.float64()),
        ("kl_divergence", pa.float64()),
        ("gen_tests_correct", pa.int32()),
        ("pred_passes_gen_test", pa.int32()),
        ("max_line_rep_ratio", pa.float64()),
        ("has_tool_loop", pa.bool_()),
        ("started_at", pa.timestamp("us", tz="UTC")),
    ]
)

STEPS_SCHEMA = pa.schema(
    [
        ("step_id", pa.string()),
        ("trajectory_id", pa.string()),
        ("run_id", pa.string()),
        ("checkpoint_step", pa.int64()),
        ("task_id", pa.string()),
        ("step_number", pa.int32()),
        ("role", pa.string()),
        ("thinking", pa.string()),
        ("content", pa.string()),
        ("tokens", pa.int32()),
        ("think_tokens", pa.int32()),
        ("mean_entropy", pa.float64()),
        ("line_rep_ratio", pa.float64()),
        ("stage_hint", pa.string()),
        ("window_sha256", pa.string()),
        ("timestamp", pa.timestamp("us", tz="UTC")),
    ]
)

TOOL_CALLS_SCHEMA = pa.schema(
    [
        ("tool_call_id", pa.string()),
        ("trajectory_id", pa.string()),
        ("run_id", pa.string()),
        ("checkpoint_step", pa.int64()),
        ("task_id", pa.string()),
        ("step_number", pa.int32()),
        ("tool_name", pa.string()),
        ("command", pa.string()),
        ("args_json", pa.string()),
        ("target_path", pa.string()),
        ("command_signature", pa.string()),
        ("command_signature_hash", pa.int64()),
        ("stage_hint", pa.string()),
    ]
)

TOOL_RESULTS_SCHEMA = pa.schema(
    [
        ("tool_call_id", pa.string()),
        ("trajectory_id", pa.string()),
        ("run_id", pa.string()),
        ("checkpoint_step", pa.int64()),
        ("exit_code", pa.int32()),
        ("is_error", pa.bool_()),
        ("output", pa.string()),
        ("output_chars", pa.int32()),
        ("duration_seconds", pa.float64()),
    ]
)

FINDINGS_SCHEMA = pa.schema(
    [
        ("finding_id", pa.string()),
        ("query_id", pa.string()),
        ("trajectory_id", pa.string()),
        ("run_id", pa.string()),
        ("checkpoint_step", pa.int64()),
        ("step_number", pa.int32()),
        ("category", pa.string()),
        ("label", pa.string()),
        ("score", pa.float64()),
        ("span_start", pa.int32()),
        ("span_end", pa.int32()),
        ("span_text", pa.string()),
        ("root_cause_bucket", pa.string()),
        ("summary", pa.string()),
    ]
)

HUMAN_LABELS_SCHEMA = pa.schema(
    [
        ("item_id", pa.string()),
        ("query_id", pa.string()),
        ("trajectory_id", pa.string()),
        ("human_label", pa.string()),
        ("notes", pa.string()),
        ("labeled_at", pa.timestamp("us", tz="UTC")),
    ]
)

CANONICAL_SCHEMAS: dict[str, pa.Schema] = {
    "runs": RUNS_SCHEMA,
    "trajectories": TRAJECTORIES_SCHEMA,
    "steps": STEPS_SCHEMA,
    "tool_calls": TOOL_CALLS_SCHEMA,
    "tool_results": TOOL_RESULTS_SCHEMA,
    "findings": FINDINGS_SCHEMA,
    "human_labels": HUMAN_LABELS_SCHEMA,
}

_FLAG_RE = re.compile(r"(?:^|\s)--?[a-zA-Z0-9_-]+(?==\S+)?")
_WS_RE = re.compile(r"\s+")
_PATH_RE = re.compile(
    r"(?:[\w./-]+\.(?:py|rs|ts|tsx|js|go|java|c|cpp|h|json|yaml|yml|toml|md|sh))"
)

_SEARCH_TOOLS = frozenset(
    {
        "grep",
        "rg",
        "find",
        "search",
        "read",
        "read_file",
        "view",
        "view_file",
        "open_file",
        "ls",
        "list_dir",
        "glob",
        "cat",
        "head",
        "tail",
        "git_log",
        "str_replace_editor:view",
        "file_search",
        "codebase_search",
    }
)
_EDIT_TOOLS = frozenset(
    {
        "edit",
        "edit_file",
        "write",
        "write_file",
        "str_replace",
        "patch",
        "apply_patch",
        "create_file",
        "delete_file",
        "str_replace_editor:str_replace",
        "str_replace_editor:create",
        "str_replace_editor:insert",
    }
)
_VERIFY_CMD_RE = re.compile(
    r"\b(pytest|unittest|cargo\s+test|go\s+test|npm\s+test|pnpm\s+test|jest|vitest|"
    r"python\s+-m\s+pytest|tox|ctest|rspec|mocha|repro|verify)\b",
    re.IGNORECASE,
)
_SEARCH_CMD_RE = re.compile(
    r"^\s*(grep|rg|ag|find|fd|ls|cat|head|tail|sed\s+-n|git\s+(log|status|diff|show|grep))\b",
    re.IGNORECASE,
)
_EDIT_CMD_RE = re.compile(
    r"\b(sed\s+-i|perl\s+-i|tee\s+|patch\s+|git\s+apply|cat\s*<<)\b",
    re.IGNORECASE,
)


def normalize_command_signature(
    tool_name: str, command: str = "", target_path: str = ""
) -> str:
    """Normalize a tool invocation into a flag- and case-insensitive signature."""
    base_tool = (tool_name or "unknown").strip().lower()
    raw = (command or "").strip().lower()
    if raw:
        stripped = _FLAG_RE.sub(" ", raw)
        stripped = _WS_RE.sub(" ", stripped).strip()
        if len(stripped) > 160:
            stripped = stripped[:160]
        return f"{base_tool}:{stripped}"
    if target_path:
        return f"{base_tool}:{target_path.strip().lower()}"
    return base_tool


def command_signature_hash(signature: str) -> int:
    """Compute a deterministic signed 64-bit hash for fast SQL window grouping."""
    digest = hashlib.blake2b(signature.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


def extract_target_path(command: str, args_json: str = "") -> str:
    """Extract the primary file path referenced by a command or JSON arguments."""
    for source in (args_json, command):
        if not source:
            continue
        match = _PATH_RE.search(source)
        if match:
            return match.group(0)
    return ""


def infer_stage_hint(tool_name: str = "", command: str = "", content: str = "") -> str:
    """Assign a zero-GPU stage hint from tool name, command, and content."""
    lower_tool = (tool_name or "").strip().lower()
    lower_cmd = (command or "").strip()
    if lower_cmd and _VERIFY_CMD_RE.search(lower_cmd):
        return "verification"
    if lower_tool in _EDIT_TOOLS or (lower_cmd and _EDIT_CMD_RE.search(lower_cmd)):
        return "execution"
    if lower_tool in _SEARCH_TOOLS or (lower_cmd and _SEARCH_CMD_RE.search(lower_cmd)):
        return "search_localization"
    if lower_tool in ("bash", "shell", "execute_bash", "terminal", "run_command"):
        if lower_cmd:
            return "execution"
    lower_content = (content or "").lower()
    if any(
        token in lower_content
        for token in ("plan:", "my plan", "approach:", "strategy:", "let's break down")
    ):
        return "planning"
    if any(
        token in lower_content
        for token in ("pytest", "all tests pass", "verified", "test output")
    ):
        return "verification"
    return "planning"


def line_repetition_ratio(text: str) -> float:
    """Return the fraction of repeated non-empty lines or repeated 4-word n-grams."""
    if not text or len(text) < 40:
        return 0.0
    lines = [
        line.strip().lower() for line in text.splitlines() if len(line.strip()) >= 8
    ]
    line_ratio = 0.0
    if len(lines) >= 3:
        unique_lines = len(set(lines))
        line_ratio = 1.0 - (unique_lines / len(lines))
    words = text.lower().split()
    ngram_ratio = 0.0
    if len(words) >= 16:
        ngrams = [tuple(words[index : index + 4]) for index in range(len(words) - 3)]
        unique_ngrams = len(set(ngrams))
        ngram_ratio = 1.0 - (unique_ngrams / len(ngrams))
    return round(max(line_ratio, ngram_ratio), 4)


def window_sha256(text: str) -> str:
    """Hash a context window string for content-addressed SlateDB AI caching."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def empty_table(table_name: str) -> pa.Table:
    """Return an empty Arrow table matching a canonical schema."""
    return CANONICAL_SCHEMAS[table_name].empty_table()
