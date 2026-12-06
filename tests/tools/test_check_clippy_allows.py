"""Tests for tools/check_clippy_allows.py."""

from __future__ import annotations

import textwrap

from tools import check_clippy_allows


def test_flags_unallowlisted_suppressions_and_names_the_fix(tmp_path):
    file = tmp_path / "sample.rs"
    source_text = textwrap.dedent("""\
        #![allow(clippy::all)]

        #[allow(clippy::too_many_arguments, clippy::type_complexity)]
        #[inline]
        fn build(a: i32) -> i32 {
            let text = "#[allow(clippy::too_many_arguments)]";
            let _ = text;
            a
        }

        #[cfg_attr(test, expect(clippy::needless_return))]
        fn helper() -> i32 {
            return 1;
        }
        """)
    file.write_text(source_text)
    findings = check_clippy_allows.find_disallowed([str(file)], allowed={})
    assert findings == [
        f"{file}:1: <crate> suppresses clippy::all; "
        "fix: address the warning instead of suppressing clippy::all",
        f"{file}:3: build suppresses clippy::too_many_arguments; "
        "fix: group related parameters into a small struct instead of "
        "suppressing clippy::too_many_arguments",
        f"{file}:3: build suppresses clippy::type_complexity; "
        "fix: add a named type alias instead of suppressing "
        "clippy::type_complexity",
        f"{file}:11: helper suppresses clippy::needless_return; "
        "fix: address the warning instead of suppressing "
        "clippy::needless_return",
    ]


def test_allows_explicit_entries_and_flags_stale_entries(tmp_path):
    file = tmp_path / "ffi.rs"
    file.write_text(
        "#[allow(clippy::too_many_arguments)]\n"
        "#[pyo3(signature = (a))]\n"
        "fn binding(a: i32) -> i32 { a }\n"
    )
    allowed = {
        (file.as_posix(), "binding", "clippy::too_many_arguments"): "FFI ABI",
        (file.as_posix(), "removed", "clippy::too_many_arguments"): "gone",
    }
    assert check_clippy_allows.find_disallowed([str(file)], allowed=allowed) == []
    stale = check_clippy_allows.find_disallowed(
        [str(file)], allowed=allowed, check_stale=True
    )
    assert stale == [
        f"stale allowlist entry: {file.as_posix()} removed "
        "(clippy::too_many_arguments); remove it from ALLOWED in "
        "tools/check_clippy_allows.py"
    ]


def test_crates_tree_has_no_unallowlisted_or_stale_clippy_suppressions():
    findings = check_clippy_allows.find_disallowed(["crates"], check_stale=True)
    assert findings == []


def test_main_returns_zero_on_clean_tree_and_one_on_suppression(tmp_path):
    clean = tmp_path / "clean.rs"
    clean.write_text("#[allow(dead_code)]\nfn ok() {}\n")
    assert check_clippy_allows.main([str(clean)]) == 0
    dirty = tmp_path / "dirty.rs"
    dirty.write_text("#[allow(clippy::type_complexity)]\nfn bad() {}\n")
    assert check_clippy_allows.main([str(dirty)]) == 1
