"""Auto-detection of trace formats and grouping columns from schema and layout."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml


@dataclass(frozen=True)
class DetectionResult:
    """Detected trace format, inferred grouping columns, and discovered files."""

    source_uri: str
    source_format: str
    grouping_columns: dict[str, str | None]
    optional_columns: dict[str, bool]
    files: tuple[str, ...]
    estimated_bytes: int
    mapping: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_uri": self.source_uri,
            "source_format": self.source_format,
            "grouping_columns": dict(self.grouping_columns),
            "optional_columns": dict(self.optional_columns),
            "num_files": len(self.files),
            "estimated_bytes": self.estimated_bytes,
        }


def _discover_files(path: Path) -> tuple[list[Path], str]:
    if path.is_file():
        return [path], path.suffix.lower()
    if (path / "iceberg_catalog.sqlite").exists() or (
        path / "trajectories" / "metadata"
    ).exists():
        return [path], "iceberg"
    harbor_trials = sorted(path.rglob("result.json"))
    if harbor_trials and any(
        (trial.parent / "agent" / "trajectory.json").exists()
        or (trial.parent / "trajectory.json").exists()
        for trial in harbor_trials[:10]
    ):
        return harbor_trials, "harbor_dir"
    parquets = sorted(path.rglob("*.parquet"))
    if parquets:
        return parquets, ".parquet"
    jsonls = sorted(list(path.rglob("*.jsonl")) + list(path.rglob("*.ndjson")))
    if jsonls:
        return jsonls, ".jsonl"
    jsons = sorted(path.rglob("*.json"))
    if jsons:
        return jsons, ".json"
    raise FileNotFoundError(f"no supported trace files found under {path}")


def _peek_columns(first_file: Path, kind: str) -> tuple[set[str], dict[str, Any]]:
    if kind == ".parquet":
        schema = pq.read_schema(first_file)
        sample_table = pq.ParquetFile(first_file).read_row_group(0).slice(0, 1)
        sample = sample_table.to_pylist()[0] if sample_table.num_rows else {}
        return set(schema.names), sample
    if kind in (".jsonl", ".ndjson"):
        with first_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if text:
                    sample = json.loads(text)
                    if isinstance(sample, dict):
                        return set(sample.keys()), sample
                    break
        return set(), {}
    if kind == ".json":
        payload = json.loads(first_file.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return set(payload.keys()), payload
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            return set(payload[0].keys()), payload[0]
    return set(), {}


def load_custom_mapping(mapping_path: str | Path) -> dict[str, Any]:
    """Load a user-supplied mapping.yaml defining custom grouping columns."""
    data = yaml.safe_load(Path(mapping_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("mapping.yaml must define a top-level mapping object")
    return data


def detect_source(
    source_uri: str | Path,
    *,
    mapping_path: str | Path | None = None,
) -> DetectionResult:
    """Inspect layout and first-batch Arrow/JSON schema to infer format and keys."""
    path = Path(source_uri)
    if not path.exists():
        raise FileNotFoundError(f"trace source does not exist: {source_uri}")

    files, kind = _discover_files(path)
    total_bytes = sum(item.stat().st_size for item in files if item.is_file())

    if kind == "iceberg":
        return DetectionResult(
            source_uri=str(path),
            source_format="canonical_iceberg",
            grouping_columns={
                "run_id": "run_id",
                "checkpoint_step": "checkpoint_step",
                "task_id": "task_id",
                "trajectory_id": "trajectory_id",
                "group_id": "group_id",
                "step_number": "step_number",
            },
            optional_columns={
                "checkpoint_step": True,
                "group_id": True,
                "mean_entropy": True,
                "kl_divergence": True,
            },
            files=(str(path),),
            estimated_bytes=total_bytes,
        )

    if mapping_path is not None:
        mapping = load_custom_mapping(mapping_path)
        return DetectionResult(
            source_uri=str(path),
            source_format="custom_mapping",
            grouping_columns={
                "run_id": mapping.get("run_col"),
                "checkpoint_step": mapping.get("checkpoint_col"),
                "task_id": mapping.get("task_col"),
                "trajectory_id": mapping.get("trajectory_col"),
                "group_id": mapping.get("group_col"),
                "step_number": mapping.get("step_col"),
            },
            optional_columns={
                "checkpoint_step": bool(mapping.get("checkpoint_col")),
                "group_id": bool(mapping.get("group_col")),
                "mean_entropy": bool(mapping.get("entropy_col")),
                "kl_divergence": bool(mapping.get("kl_col")),
            },
            files=tuple(str(item) for item in files),
            estimated_bytes=total_bytes,
            mapping=mapping,
        )

    if kind == "harbor_dir":
        return DetectionResult(
            source_uri=str(path),
            source_format="harbor_dir",
            grouping_columns={
                "run_id": "job_id",
                "checkpoint_step": None,
                "task_id": "task_name",
                "trajectory_id": "trial_name",
                "group_id": "task_name",
                "step_number": "step_id",
            },
            optional_columns={
                "checkpoint_step": False,
                "group_id": True,
                "mean_entropy": False,
                "kl_divergence": False,
            },
            files=tuple(str(item) for item in files),
            estimated_bytes=total_bytes,
        )

    cols, sample = _peek_columns(files[0], kind)

    if {"trace_id", "span_id"} <= cols:
        return DetectionResult(
            source_uri=str(path),
            source_format="otel_spans",
            grouping_columns={
                "run_id": "resource.service.name",
                "checkpoint_step": "attributes.checkpoint_step",
                "task_id": "attributes.eval.task_id",
                "trajectory_id": "trace_id",
                "group_id": "attributes.rl.group_id",
                "step_number": "ROW_NUMBER() OVER (PARTITION BY trace_id ORDER BY start_time_unix_nano)",
            },
            optional_columns={
                "checkpoint_step": "checkpoint_step" in cols,
                "group_id": "group_id" in cols,
                "mean_entropy": "mean_entropy" in cols,
                "kl_divergence": "kl_divergence" in cols,
            },
            files=tuple(str(item) for item in files),
            estimated_bytes=total_bytes,
        )

    if {"schema_version", "steps"} <= cols or {"trial_name", "task_name"} <= cols:
        return DetectionResult(
            source_uri=str(path),
            source_format="harbor_atif",
            grouping_columns={
                "run_id": "job_id" if "job_id" in cols else "agent",
                "checkpoint_step": "checkpoint_step"
                if "checkpoint_step" in cols
                else None,
                "task_id": "task_name" if "task_name" in cols else "session_id",
                "trajectory_id": "trial_name" if "trial_name" in cols else "session_id",
                "group_id": "task_name" if "task_name" in cols else None,
                "step_number": "step_id",
            },
            optional_columns={
                "checkpoint_step": "checkpoint_step" in cols,
                "group_id": "task_name" in cols,
                "mean_entropy": False,
                "kl_divergence": False,
            },
            files=tuple(str(item) for item in files),
            estimated_bytes=total_bytes,
        )

    if (
        ({"rl_step", "prompt_group"} & cols)
        or ({"global_step", "uid"} <= cols)
        or (
            {"step", "reward"} <= cols
            and bool({"responses", "messages", "trajectory", "response"} & cols)
        )
    ):
        ckpt_col = next(
            (
                c
                for c in ("rl_step", "global_step", "checkpoint_step", "step")
                if c in cols
            ),
            None,
        )
        group_col = next(
            (c for c in ("prompt_group", "group_id", "uid") if c in cols), None
        )
        task_col = next(
            (
                c
                for c in ("task_key", "instance_id", "task_id", "prompt_id", "uid")
                if c in cols
            ),
            None,
        )
        traj_col = next(
            (c for c in ("rollout_uid", "trajectory_id", "id") if c in cols), None
        )
        return DetectionResult(
            source_uri=str(path),
            source_format="verl_grpo",
            grouping_columns={
                "run_id": "run_id" if "run_id" in cols else None,
                "checkpoint_step": ckpt_col,
                "task_id": task_col,
                "trajectory_id": traj_col,
                "group_id": group_col,
                "step_number": "turn_index",
            },
            optional_columns={
                "checkpoint_step": ckpt_col is not None,
                "group_id": group_col is not None,
                "mean_entropy": bool({"mean_entropy", "entropy"} & cols),
                "kl_divergence": bool({"kl_divergence", "kl_div", "kl"} & cols),
            },
            files=tuple(str(item) for item in files),
            estimated_bytes=total_bytes,
        )

    if {"trajectory_id", "instance_id"} <= cols or (
        "trajectory" in cols and isinstance(sample.get("trajectory"), (list, str))
    ):
        return DetectionResult(
            source_uri=str(path),
            source_format="openhands",
            grouping_columns={
                "run_id": "run_id" if "run_id" in cols else "repo",
                "checkpoint_step": "checkpoint_step"
                if "checkpoint_step" in cols
                else None,
                "task_id": "instance_id" if "instance_id" in cols else "task_id",
                "trajectory_id": "trajectory_id" if "trajectory_id" in cols else "id",
                "group_id": "group_id" if "group_id" in cols else "instance_id",
                "step_number": "array_index",
            },
            optional_columns={
                "checkpoint_step": "checkpoint_step" in cols,
                "group_id": True,
                "mean_entropy": "mean_entropy" in cols,
                "kl_divergence": "kl_divergence" in cols,
            },
            files=tuple(str(item) for item in files),
            estimated_bytes=total_bytes,
        )

    return DetectionResult(
        source_uri=str(path),
        source_format="generic_messages",
        grouping_columns={
            "run_id": "run_id" if "run_id" in cols else None,
            "checkpoint_step": "checkpoint_step" if "checkpoint_step" in cols else None,
            "task_id": next(
                (c for c in ("task_id", "instance_id", "prompt_id") if c in cols), None
            ),
            "trajectory_id": next(
                (c for c in ("trajectory_id", "session_id", "id") if c in cols), None
            ),
            "group_id": next(
                (c for c in ("group_id", "prompt_group") if c in cols), None
            ),
            "step_number": "array_index",
        },
        optional_columns={
            "checkpoint_step": "checkpoint_step" in cols,
            "group_id": bool({"group_id", "prompt_group"} & cols),
            "mean_entropy": "mean_entropy" in cols,
            "kl_divergence": "kl_divergence" in cols,
        },
        files=tuple(str(item) for item in files),
        estimated_bytes=total_bytes,
    )
