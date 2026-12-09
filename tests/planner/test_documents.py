"""An AI function reads its document columns, then its instruction.

One column is one document. Columns of two tables are a pair, and the
instruction may name each by position. Columns of one table form one
document. Each test's transcript shows the plan, the questions the model
answered, and the rows (helpers/transcript.py).
"""

import pyarrow as pa
import pytest
from helpers.transcript import Transcripts, assert_transcript

REVIEWS = pa.table({
    "id": ["r0", "r1", "r2"],
    "title": ["t0", "t1", "t2"],
    "body": ["b0", "b1", "b2"],
})
NOTES = pa.table({"id": ["n0", "n1"], "body": ["c0", "c1"]})


def _answer(kind, prompt, rows):
    """Keep review r1, and each pair of a review and the note of its parity."""
    notes = [row for row in rows if row.startswith("n")]
    review = next(row for row in rows if row.startswith("r"))
    if notes:
        return int(review[1:]) % 2 == int(notes[0][1:])
    return review == "r1"


def _transcript(*queries) -> str:
    with Transcripts({"reviews": REVIEWS, "notes": NOTES}, _answer) as runs:
        return "\n".join(runs.query(sql) for sql in queries)


def test_a_join_reads_one_column_of_each_table_before_a_plain_instruction():
    assert_transcript(_transcript(
        "SELECT r.id, n.id FROM reviews r JOIN notes n "
        "ON AI.IF(r.body, n.body, 'Does the note answer the review?')"), """\
--- SELECT r.id, n.id FROM reviews r JOIN notes n ON AI.IF(r.body, n.body, 'Does the
    note answer the review?') ---
plan
  __quail_answer_1 = ai_filter(r.body, n.body, 'Does the note answer the review?'),
      inline_predicate: __quail_answer_1, returns: []
asked 6 of 6
  'Does the note answer the review?': n0+r0 TRUE, n0+r1 FALSE, n0+r2 TRUE, n1+r0 FALSE,
      n1+r1 TRUE, n1+r2 FALSE
rows 3
  r0, n0
  r1, n1
  r2, n0
""")


def test_two_columns_of_one_table_form_one_document():
    assert_transcript(_transcript(
        "SELECT r.id FROM reviews r "
        "WHERE AI.IF(r.title, r.body, 'Does the title fit?')"), """\
--- SELECT r.id FROM reviews r WHERE AI.IF(r.title, r.body, 'Does the title fit?') ---
plan
  __quail_answer_1 = ai_filter(r.column_3, 'Does the title fit?')
asked 3 of 3
  'Does the title fit?': r0+r0 FALSE, r1+r1 TRUE, r2+r2 FALSE
rows 1
  r1
""")


@pytest.mark.parametrize("call, message", [
    ("AI.CLASSIFY(r.body, n.body, ['a', 'b'], {'task_description': 'Is {5} so?'})",
     "placeholders [5] do not match 2 document(s)"),
    ("AI.CLASSIFY(r.body, ['a', 'b'], {'task_description': 'The mood of {0}'})",
     "must not contain a {N} placeholder"),
    ("AI.CLASSIFY(r.body, ['a', 'b'], ['c', 'd'])",
     "AI.CLASSIFY needs document columns and their categories."),
    ("AI.IF(r.body, 'Is it kind?', {'selectivity': 0.3}, 'extra')",
     "AI.IF takes document columns, then an instruction string"),
])
def test_a_misplaced_argument_or_placeholder_is_an_error(call, message):
    with pytest.raises(RuntimeError) as error:
        _transcript("SELECT r.id, n.id FROM reviews r CROSS JOIN notes n "
                    f"WHERE {call} IS NOT NULL")
    assert message in str(error.value)
