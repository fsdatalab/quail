"""Tests for tools/check_names.py."""

from __future__ import annotations

import textwrap

from tools import check_names


def test_a_forbidden_word_alone_is_flagged(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text(
        textwrap.dedent("""\
            def _guard(doc, configuration):
                guarded = doc
                arm = configuration
                return guarded, arm
            """)
    )
    modules = list(check_names._modules([str(sample)]))
    assert check_names.synonyms(modules) == [
        f"synonym: {sample}:1 _guard (the project says _precondition)",
        f"synonym: {sample}:1 doc (the project says document)",
        f"synonym: {sample}:1 configuration (the project says config)",
        f"synonym: {sample}:2 guarded (the project says preconditioned)",
        f"synonym: {sample}:3 arm (the project says run)",
    ]


def test_a_count_or_a_number_alone_and_an_underscore_stay_allowed(tmp_path):
    sample = tmp_path / "clean.py"
    sample.write_text(
        textwrap.dedent("""\
            def slice_rows(n, number):
                _ = number
                return n
            """)
    )
    assert check_names.main([str(sample)]) == 0


def test_a_count_or_a_precondition_synonym_inside_a_longer_name_fails(tmp_path):
    sample = tmp_path / "bad_prefix.py"
    sample.write_text(
        textwrap.dedent("""\
            def count_rows(n_docs, guard_rows):
                return n_docs, guard_rows
            """)
    )
    modules = list(check_names._modules([str(sample)]))
    assert check_names.synonyms(modules) == [
        f"synonym: {sample}:1 n_docs (the project says num_documents)",
        f"synonym: {sample}:1 guard_rows (the project says precondition_rows)",
    ]
    assert check_names.main([str(sample)]) == 1


def test_a_forbidden_word_is_flagged_in_a_constant_a_class_and_an_alias(tmp_path):
    sample = tmp_path / "cased.py"
    sample.write_text(
        "import json as cfg\n\nGUARD_TOKENS = 4\nTILE_N = 8\n\n\n"
        "class DocGuard:\n    pass\n")
    modules = list(check_names._modules([str(sample)]))
    assert set(check_names.synonyms(modules)) == {
        f"synonym: {sample}:1 cfg (the project says config)",
        f"synonym: {sample}:3 GUARD_TOKENS (the project says PRECONDITION_TOKENS)",
        f"synonym: {sample}:7 DocGuard (the project says DocumentPrecondition)",
    }


def test_a_whole_name_the_project_renamed_is_flagged(tmp_path):
    sample = tmp_path / "renamed.py"
    sample.write_text("gpu_count = 2\nexpected_survival = 0.5\n")
    modules = list(check_names._modules([str(sample)]))
    assert check_names.synonyms(modules) == [
        f"synonym: {sample}:1 gpu_count (the project says gpus)",
        f"synonym: {sample}:2 expected_survival (the project says survival)",
    ]
