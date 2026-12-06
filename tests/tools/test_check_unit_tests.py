"""Tests for tools/check_unit_tests.py."""

from __future__ import annotations

from tools import check_unit_tests


def test_an_unallowlisted_rust_inline_unit_test_reports_the_e2e_fix(tmp_path):
    src = tmp_path / "crate" / "src"
    src.mkdir(parents=True)
    file = src / "helper.rs"
    file.write_text("#[cfg(test)]\nmod tests {\n    #[test]\n    fn check() {}\n}\n")
    findings = check_unit_tests.find_disallowed([str(file)], allowed_rust={})
    assert findings == [
        f"{file.as_posix()}:3: inline Rust unit test check is outside "
        "ALLOWED_RUST; fix: write an SQL e2e test in "
        "crates/quail-datafusion/tests/ or "
        "crates/quail-python/tests/embedded/ instead"
    ]


def test_an_unallowlisted_python_unit_test_reports_the_e2e_fix(tmp_path):
    file = tmp_path / "test_widget.py"
    file.write_text("def test_internal_helper():\n    assert 1 == 1\n")
    findings = check_unit_tests.find_disallowed([str(file)], allowed_python={})
    assert findings == [
        f"{file.as_posix()}: unit test file is outside ALLOWED_PYTHON; "
        "fix: write an SQL e2e test in tests/api/ using "
        "helpers.oracle or helpers.transcript instead"
    ]


def test_e2e_transcript_tests_and_allowlisted_modules_pass_while_stale_entries_fail(
        tmp_path):
    transcript = tmp_path / "test_flow.py"
    transcript.write_text(
        "from helpers.transcript import assert_transcript\n"
        "def test_query():\n    assert_transcript('', '')\n"
    )
    assert check_unit_tests.find_disallowed([str(transcript)], allowed_python={}) == []

    unit = tmp_path / "test_math.py"
    unit.write_text("def test_formula():\n    assert 2 + 2 == 4\n")
    allowed = {
        unit.as_posix(): "pure math",
        (tmp_path / "test_removed.py").as_posix(): "gone",
    }
    assert check_unit_tests.find_disallowed([str(unit)], allowed_python=allowed) == []
    stale = check_unit_tests.find_disallowed(
        [str(unit)], allowed_python=allowed, check_stale=True
    )
    assert stale == [
        f"stale Python allowlist entry: {(tmp_path / 'test_removed.py').as_posix()}; "
        "remove it from ALLOWED_PYTHON in tools/check_unit_tests.py"
    ]


def test_the_repository_has_no_unallowlisted_unit_tests_and_no_stale_entries(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert check_unit_tests.find_disallowed(
        ["crates", "tests"], check_stale=True
    ) == []


def test_the_check_exits_zero_on_e2e_and_one_on_disallowed_unit_tests(tmp_path):
    clean = tmp_path / "test_clean.py"
    clean.write_text(
        "from helpers.oracle import oracle_executor\n"
        "def test_ok():\n    assert oracle_executor\n"
    )
    assert check_unit_tests.main([str(clean)]) == 0
    dirty = tmp_path / "test_dirty.py"
    dirty.write_text("def test_bad():\n    assert True\n")
    assert check_unit_tests.main([str(dirty)]) == 1
