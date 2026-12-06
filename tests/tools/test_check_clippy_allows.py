"""Tests for tools/check_clippy_allows.py."""

from __future__ import annotations

import textwrap

from tools import check_clippy_allows


def test_a_suppression_off_the_allowlist_is_reported_with_its_fix(tmp_path):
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


def test_an_allowlisted_suppression_passes_and_a_stale_entry_is_reported(tmp_path):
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


def test_the_crates_hold_no_suppression_off_the_allowlist_and_no_stale_entry(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert check_clippy_allows.find_disallowed(["crates"], check_stale=True) == []
    crates = check_clippy_allows.ROOT / "crates"
    assert check_clippy_allows.find_disallowed([str(crates)], check_stale=True) == []


def test_a_reason_with_parentheses_hides_no_suppression(tmp_path):
    file = tmp_path / "reason.rs"
    file.write_text(
        '#[allow(clippy::too_many_arguments, reason = "FFI (PyO3) binding")]\n'
        "fn wide() {}\n")
    assert len(check_clippy_allows.find_disallowed([str(file)], allowed={})) == 1


def test_an_allowlist_entry_covers_one_item_of_its_name(tmp_path):
    file = tmp_path / "twice.rs"
    binding = "#[allow(clippy::too_many_arguments)]\nfn binding() {}\n"
    file.write_text(binding + "mod inner {\n" + binding + "}\n")
    allowed = {(file.as_posix(), "binding", "clippy::too_many_arguments"): "FFI"}
    findings = check_clippy_allows.find_disallowed([str(file)], allowed=allowed)
    assert [finding.split(": ")[0] for finding in findings] == [f"{file}:4"]


def test_the_check_exits_zero_on_a_clean_file_and_one_on_a_suppression(tmp_path):
    clean = tmp_path / "clean.rs"
    clean.write_text("#[allow(dead_code)]\nfn ok() {}\n")
    assert check_clippy_allows.main([str(clean)]) == 0
    dirty = tmp_path / "dirty.rs"
    dirty.write_text("#[allow(clippy::type_complexity)]\nfn bad() {}\n")
    assert check_clippy_allows.main([str(dirty)]) == 1
