"""Flag unit tests outside an explicit allowlist of pure-math and GPU-boundary modules.

Quail tests user behavior through end-to-end SQL queries against the CPU Oracle
harness or integration tests rather than isolated unit tests. Inline Rust unit
tests under `crates/*/src/` and non-e2e Python test modules under `tests/` fail
unless listed in `ALLOWED_RUST` or `ALLOWED_PYTHON`.

    uv run --no-sync python tools/check_unit_tests.py [paths...]

Exits 1 when an unallowlisted unit test or a stale allowlist entry appears.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

from tree_sitter import Parser

DEFAULT_PATHS = ("crates", "tests")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.check_clippy_allows import (  # noqa: E402
    _item_name,
    _key_path,
    _rust_parser,
)

RUST_TEST_ATTR = re.compile(r"^#\[\s*(?:tokio::)?test(?:\s*\(|])")

E2E_PYTHON_PREFIXES = (
    "tests/api/",
    "tests/server/",
    "tests/tools/",
    "tests/gpu/",
)
E2E_PYTHON_SYMBOLS = frozenset({
    "assert_transcript",
    "NeededAnswers",
    "oracle_executor",
    "Transcripts",
})

ALLOWED_RUST: dict[str, str] = {
    "crates/quail/src/images.rs": "Qwen 32px-multiple image resize and aspect math",
    "crates/quail/src/request.rs": "IEEE-754 signed zero and NaN equality key math",
    "crates/quail-datafusion/src/region/derive/partial.rs": (
        "Three-valued partial string and interval predicate evaluator"
    ),
    "crates/quail-datafusion/src/region/derive/similar.rs": (
        "Edit-distance prompt typo and spelling similarity math"
    ),
    "crates/quail-datafusion/src/rules/substring.rs": (
        "SQL LIKE escape and wildcard literal-run parsing"
    ),
    "crates/quail-planner/src/cost/mod.rs": (
        "Built-in TOML spec schema, precision bytes, and commit-SHA invariants"
    ),
    "crates/quail-planner/src/cost/statistics.rs": (
        "128-bit single-rounding integer division math"
    ),
    "crates/quail-planner/src/cost/work.rs": (
        "Compensated summation and Quantity array broadcasting math"
    ),
    "crates/quail-planner/src/expressions.rs": (
        "Python repr float and string escaping format parity"
    ),
    "crates/quail-planner/src/inputs/tokenizer.rs": (
        "Byte-level and SentencePiece byte mapping, offsets, and regex splitting"
    ),
    "crates/quail-planner/src/plan/explain/values.rs": (
        "Python general-float and thousands-grouping number formatting"
    ),
    "crates/quail-planner/src/pricing/search.rs": (
        "Join-order search optimality against exhaustive enumeration"
    ),
    "crates/quail-planner/src/pricing/sol.rs": (
        "Exact graph survivor math for join trees and cycles"
    ),
    "crates/quail-planner/src/pricing/statistics.rs": (
        "Disjunction RowFlow survival and short-circuit probability math"
    ),
}

ALLOWED_PYTHON: dict[str, str] = {
    "tests/baselines/test_request_backends.py": (
        "Stock vLLM baseline backend interface without a GPU"
    ),
    "tests/baselines/test_request_scheduling.py": (
        "Stock vLLM baseline async scheduling loop without a GPU"
    ),
    "tests/bench/test_classify_labels.py": (
        "Prefix log-probability summation math for benchmark labeling"
    ),
    "tests/bench/test_labeling.py": (
        "QUAIL-B corpus identity hashing and label part compaction"
    ),
    "tests/bench/test_plan_snapshots.py": (
        "Saved plan snapshot regression check across QUAIL-B queries"
    ),
    "tests/bench/test_profile_flamegraph.py": (
        "Nested interval and GPU overlap elapsed-time accounting math"
    ),
    "tests/bench/test_quailb.py": (
        "QUAIL-B query compilation and planning check across all queries"
    ),
    "tests/calibrate/test_calibrate.py": (
        "Calibration input validation and saved spec math"
    ),
    "tests/engine/test_answer_censoring.py": (
        "Kaplan-Meier survival curve and decode cost math"
    ),
    "tests/engine/test_copy_decode.py": (
        "Differential copy-decoding parity against host reference token rule"
    ),
    "tests/engine/test_cuda_graphs.py": (
        "Piecewise CUDA graph bucket sizing and padding isolation"
    ),
    "tests/engine/test_gdn_launch_batches.py": (
        "GDN recurrence kernel launch batching math"
    ),
    "tests/engine/test_image_positions.py": (
        "Qwen 3D rotary image-grid position math"
    ),
    "tests/engine/test_kernel_dispatch.py": (
        "GPU attention and FP8 GEMM capability dispatch without a GPU"
    ),
    "tests/engine/test_kv_handles.py": (
        "GPU page and checkpoint lifetimes across cancellation and failed acquisition"
    ),
    "tests/engine/test_mammoth_model.py": (
        "Decision-model prompt layout, LetterReadout, and DecisionRows"
    ),
    "tests/engine/test_map_decode.py": (
        "MapDecoder and HeadroomAdmission eviction and recomputation invariants"
    ),
    "tests/engine/test_model_loading.py": (
        "NVFP4 dequantization math and retained answer-head weight sharing"
    ),
    "tests/engine/test_qwen3_5_pieces.py": (
        "Tiny CPU PyTorch Qwen3.5 captured pieces vs eager forward pass"
    ),
    "tests/engine/test_qwen4.py": (
        "Tiny CPU PyTorch Qwen4 MoE forward pass vs reference"
    ),
    "tests/engine/test_set_attention_executor.py": (
        "Set-attention pointer span readout and mask math"
    ),
    "tests/engine/test_worker_boot.py": (
        "GPU worker boot, reuse, and release lifecycle without a GPU"
    ),
    "tests/planner/test_classify_cost.py": (
        "Trie-decode classification expected-work cost math"
    ),
    "tests/planner/test_draft_policy.py": (
        "Adaptive speculative draft-length gain math"
    ),
    "tests/planner/test_extract_cost.py": (
        "Round-by-round extraction expected-work cost math"
    ),
    "tests/planner/test_qwen3_spec.py": (
        "Qwen3 spec formula against hand-written checkpoint specs"
    ),
    "tests/planner/test_rust_cost.py": (
        "Rust vs Python CostModel summation and alias summary parity"
    ),
    "tests/planner/test_set_attention_cost.py": (
        "Set-attention pass-group cost partitioning math"
    ),
    "tests/planner/test_sol_estimate.py": (
        "Public speed_of_light_estimate math across model layouts"
    ),
    "tests/planner/test_spec_files.py": (
        "TOML spec file loading and commit-SHA pinning invariants"
    ),
    "tests/planner/test_specs_budgets.py": (
        "KV, activation, and chunk memory budget arithmetic"
    ),
}


def _rust_inline_tests(path: Path, parser: Parser) -> list[tuple[int, str]]:
    raw = path.read_bytes()
    tree = parser.parse(raw)
    found: list[tuple[int, str]] = []
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type == "attribute_item":
            text = raw[node.start_byte:node.end_byte].decode("utf-8", "replace").strip()
            if RUST_TEST_ATTR.match(text):
                found.append((node.start_point[0] + 1, _item_name(node, raw)))
            continue
        for child in reversed(node.children):
            stack.append(child)
    return found


def _is_rust_src(key_path: str) -> bool:
    parts = Path(key_path).parts
    return "src" in parts and "tests" not in parts


def _is_python_e2e(path: Path, key_path: str) -> bool:
    if key_path.startswith(E2E_PYTHON_PREFIXES):
        return True
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in E2E_PYTHON_SYMBOLS:
            return True
        if isinstance(node, ast.ImportFrom) and node.module == "helpers.oracle":
            return True
    return False


def _has_python_tests(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
        for node in ast.walk(tree)
    )


def find_disallowed(
    paths: list[str] | tuple[str, ...],
    allowed_rust: dict[str, str] | None = None,
    allowed_python: dict[str, str] | None = None,
    check_stale: bool = False,
) -> list[str]:
    """Return formatted findings for unit tests outside the allowlists.

    Args:
        paths: Files or directories to scan.
        allowed_rust: Mapping of allowlisted Rust `src/` file paths to reasons.
        allowed_python: Mapping of allowlisted Python unit test paths to reasons.
        check_stale: Report allowlist entries absent from the scanned paths.

    Returns:
        Formatted error strings for disallowed unit tests or stale allowlist entries.
    """
    rust_allow = ALLOWED_RUST if allowed_rust is None else allowed_rust
    python_allow = ALLOWED_PYTHON if allowed_python is None else allowed_python
    parser = _rust_parser()
    findings: list[str] = []
    seen_rust: set[str] = set()
    seen_python: set[str] = set()
    scanned_rust = False
    scanned_python = False

    for entry in paths:
        root = Path(entry)
        if not root.is_absolute() and (ROOT / root).exists():
            root = ROOT / root
        files = [root] if root.is_file() else sorted(
            path for path in root.rglob("*") if path.is_file()
        )
        for path in files:
            key_path = _key_path(path)
            if path.suffix == ".rs" and _is_rust_src(key_path):
                scanned_rust = True
                tests = _rust_inline_tests(path, parser)
                if tests:
                    seen_rust.add(key_path)
                    if key_path not in rust_allow:
                        lineno, name = tests[0]
                        findings.append(
                            f"{key_path}:{lineno}: inline Rust unit test {name} "
                            "is outside ALLOWED_RUST; fix: write an SQL e2e test "
                            "in crates/quail-datafusion/tests/ or "
                            "crates/quail-python/tests/embedded/ instead"
                        )
            elif path.suffix == ".py" and path.name.startswith("test_"):
                scanned_python = True
                if not _has_python_tests(path):
                    continue
                if _is_python_e2e(path, key_path):
                    continue
                seen_python.add(key_path)
                if key_path not in python_allow:
                    findings.append(
                        f"{key_path}: unit test file is outside ALLOWED_PYTHON; "
                        "fix: write an SQL e2e test in tests/api/ using "
                        "helpers.oracle or helpers.transcript instead"
                    )

    if check_stale and scanned_rust:
        for key_path in sorted(set(rust_allow) - seen_rust):
            findings.append(
                f"stale Rust allowlist entry: {key_path}; "
                "remove it from ALLOWED_RUST in tools/check_unit_tests.py"
            )
    if check_stale and scanned_python:
        for key_path in sorted(set(python_allow) - seen_python):
            findings.append(
                f"stale Python allowlist entry: {key_path}; "
                "remove it from ALLOWED_PYTHON in tools/check_unit_tests.py"
            )
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", default=list(DEFAULT_PATHS))
    arguments = parser.parse_args(argv)
    check_stale = tuple(arguments.paths) == DEFAULT_PATHS
    findings = find_disallowed(arguments.paths, check_stale=check_stale)
    for finding in findings:
        print(finding)
    if findings:
        print(f"{len(findings)} disallowed unit test errors", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
