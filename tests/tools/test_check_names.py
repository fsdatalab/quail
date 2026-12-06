"""Tests for tools/check_names.py."""

from __future__ import annotations

import textwrap

from tools import check_names


def test_single_word_and_guard_synonyms_are_flagged(tmp_path):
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


def test_multiword_only_words_and_underscores_stay_allowed_alone(tmp_path):
    sample = tmp_path / "clean.py"
    sample.write_text(
        textwrap.dedent("""\
            def slice_rows(n, number):
                _ = number
                return n
            """)
    )
    assert check_names.main([str(sample)]) == 0


def test_multiword_synonyms_with_multiword_only_prefixes_still_fail(tmp_path):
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
