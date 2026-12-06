"""Flag Rust clippy suppressions outside an explicit, justified allowlist.

Quail keeps Rust code free of `#[allow(clippy::...)]` suppressions except at
unavoidable FFI boundaries listed in `ALLOWED`. Each new suppression fails with
the refactoring that removes the warning.

    uv run --no-sync python tools/check_clippy_allows.py [paths...]

Exits 1 when an unallowlisted suppression or a stale allowlist entry appears.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import tree_sitter_rust
from tree_sitter import Language, Node, Parser

DEFAULT_PATHS = ("crates",)

ROOT = Path(__file__).resolve().parents[1]
SUPPRESSION_PATTERN = re.compile(r"\b(?:allow|expect)\s*\(")
CLIPPY_LINT_PATTERN = re.compile(r"clippy::[a-z0-9_]+")

ALLOWED: dict[tuple[str, str, str], str] = {
    (
        "crates/quail-python/src/native/budgets.rs",
        "draft_gains",
        "clippy::too_many_arguments",
    ): "PyO3 pyfunction binding matches Python positional ABI",
    (
        "crates/quail-python/src/native/budgets.rs",
        "draft_lengths",
        "clippy::too_many_arguments",
    ): "PyO3 pyfunction binding matches Python positional ABI",
    (
        "crates/quail-python/src/native/cost.rs",
        "choose_pass_groups",
        "clippy::too_many_arguments",
    ): "PyO3 pymethods binding matches Python positional ABI",
    (
        "crates/quail-python/src/native/cost.rs",
        "classify_estimate",
        "clippy::too_many_arguments",
    ): "PyO3 pymethods binding matches Python positional ABI",
    (
        "crates/quail-python/src/native/cost.rs",
        "extract_estimate",
        "clippy::too_many_arguments",
    ): "PyO3 pymethods binding matches Python positional ABI",
    (
        "crates/quail-python/src/native/cost.rs",
        "extract_document_work",
        "clippy::too_many_arguments",
    ): "PyO3 pymethods binding matches Python positional ABI",
    (
        "crates/quail-python/src/native/cost.rs",
        "extract_table_work",
        "clippy::too_many_arguments",
    ): "PyO3 pymethods binding matches Python positional ABI",
    (
        "crates/quail-python/src/native/mod.rs",
        "register_files",
        "clippy::too_many_arguments",
    ): "PyO3 pymethods binding matches Python positional ABI",
    (
        "crates/quail-python/src/native/mod.rs",
        "bind_prompt",
        "clippy::too_many_arguments",
    ): "PyO3 pyfunction binding matches Python positional ABI",
    (
        "crates/quail-python/src/native/workers.rs",
        "run_region",
        "clippy::too_many_arguments",
    ): "PyO3 pymethods binding matches Python positional ABI",
}

FIX_HINTS: dict[str, str] = {
    "clippy::too_many_arguments": (
        "group related parameters into a small struct instead of suppressing "
        "clippy::too_many_arguments"
    ),
    "clippy::type_complexity": (
        "add a named type alias instead of suppressing clippy::type_complexity"
    ),
}


def _rust_parser() -> Parser:
    return Parser(Language(tree_sitter_rust.language()))


def _item_name(node: Node, raw: bytes) -> str:
    sibling = node.next_named_sibling
    while sibling is not None and sibling.type in (
        "attribute_item",
        "line_comment",
        "block_comment",
    ):
        sibling = sibling.next_named_sibling
    if sibling is None:
        return "<module>"
    name = sibling.child_by_field_name("name")
    if name is not None:
        return raw[name.start_byte:name.end_byte].decode("utf-8", "replace")
    return sibling.type


def _clippy_lints(text: str) -> list[str]:
    """Return the clippy lints an attribute's `allow` and `expect` lists name.

    A list ends at its closing parenthesis, so a reason that holds
    parentheses, such as `reason = "FFI (PyO3)"`, hides no lint.
    """
    found = []
    for match in SUPPRESSION_PATTERN.finditer(text):
        depth, end = 1, match.end()
        while end < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        found.extend(CLIPPY_LINT_PATTERN.findall(text[match.end():end]))
    return found


def _key_path(path: Path) -> str:
    """Return a file's path from the repository root, or as given outside it."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _file_suppressions(
    path: Path,
    parser: Parser,
) -> list[tuple[int, str, str]]:
    raw = path.read_bytes()
    tree = parser.parse(raw)
    found: list[tuple[int, str, str]] = []
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type in ("attribute_item", "inner_attribute_item"):
            text = raw[node.start_byte:node.end_byte].decode("utf-8", "replace")
            lints = _clippy_lints(text)
            if lints:
                item = (
                    "<crate>"
                    if node.type == "inner_attribute_item"
                    else _item_name(node, raw)
                )
                lineno = node.start_point[0] + 1
                for lint in lints:
                    found.append((lineno, item, lint))
            continue
        for child in reversed(node.children):
            stack.append(child)
    return found


def _fix_hint(lint: str) -> str:
    return FIX_HINTS.get(
        lint,
        f"address the warning instead of suppressing {lint}",
    )


def find_disallowed(
    paths: list[str] | tuple[str, ...],
    allowed: dict[tuple[str, str, str], str] | None = None,
    check_stale: bool = False,
) -> list[str]:
    """Return formatted findings for unallowlisted clippy suppressions.

    Args:
        paths: Rust files or directories to scan.
        allowed: Explicit `(path, item, lint) -> reason` allowlist. An
            entry covers one item: a second item of the same name in the
            file is reported.
        check_stale: Report allowlist entries missing from the scanned files.

    Returns:
        Formatted error strings for disallowed or stale suppressions.
    """
    allowlist = ALLOWED if allowed is None else allowed
    parser = _rust_parser()
    findings: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for entry in paths:
        root = Path(entry)
        if not root.exists() and not root.is_absolute():
            root = ROOT / root
        files = (
            [root]
            if root.is_file()
            else sorted(
                path for path in root.rglob("*.rs") if path.is_file()
            )
        )
        for path in files:
            key_path = _key_path(path)
            for lineno, item, lint in _file_suppressions(path, parser):
                key = (key_path, item, lint)
                if key not in allowlist or key in seen:
                    findings.append(
                        f"{key_path}:{lineno}: {item} suppresses {lint}; "
                        f"fix: {_fix_hint(lint)}"
                    )
                seen.add(key)
    if check_stale:
        for key in sorted(set(allowlist) - seen):
            key_path, item, lint = key
            findings.append(
                f"stale allowlist entry: {key_path} {item} ({lint}); "
                "remove it from ALLOWED in tools/check_clippy_allows.py"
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
        print(f"{len(findings)} clippy suppression errors", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
