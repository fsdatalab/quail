"""An AI operator under a join asks the model only about rows the join can keep.

semi_join_reduction puts a semi join under the AI operators of a join
input. The semi join keeps the rows whose join key the other input holds,
read without that input's AI operators, so no model call is spent on a row
the join drops. Each test's transcript shows the plan's AI operators, the
questions the model answered, and the rows (helpers/transcript.py).
"""

import pyarrow as pa
from helpers.transcript import Transcripts, assert_transcript

# s1 and s2 belong to the baseline run r1; s3 belongs to r3, which is no
# baseline run; the baseline run r2 has no steps and shares r1's run_key
TABLES = {
    "steps": pa.table({"id": ["s1", "s2", "s3"], "run_id": ["r1", "r1", "r3"],
                       "text": ["first", "second", "third"]}),
    "runs": pa.table({"id": ["r1", "r2", "r3"], "run_key": ["r1", "r1", "r3"],
                      "name": ["one", "two", "three"],
                      "baseline": [True, True, False]}),
}
STEP = "AI.IF(PROMPT('step ok? {0}', s.text))"
RUN = "AI.IF(PROMPT('run ok? {0}', r.name))"
PAIR = "AI.IF(PROMPT('pair ok? {0} {1}', s.text, r.name))"


def _transcript(*queries) -> str:
    with Transcripts(TABLES, lambda kind, prompt, rows: True) as runs:
        return "\n".join(runs.query(query) for query in queries)


def test_a_step_filter_asks_only_the_steps_of_a_baseline_run():
    assert_transcript(_transcript(
        f"SELECT s.id, r.name FROM steps s JOIN runs r ON s.run_id = r.id "
        f"WHERE r.baseline AND {STEP}",
        f"SELECT s.id, r.name FROM runs r JOIN steps s ON s.run_id = r.id "
        f"WHERE r.baseline AND {STEP}"), """\
--- SELECT s.id, r.name FROM steps s JOIN runs r ON s.run_id = r.id WHERE r.baseline AND
    AI.IF(PROMPT('step ok? {0}', s.text)) ---
plan
  __quail_answer_1 = ai_filter('step ok? {0}', s.column_2), inline_predicate:
      __quail_answer_1, returns: []
asked 2 of 2
  'step ok? {0}': s1 TRUE, s2 TRUE
rows 2
  s1, 'one'
  s2, 'one'

--- SELECT s.id, r.name FROM runs r JOIN steps s ON s.run_id = r.id WHERE r.baseline AND
    AI.IF(PROMPT('step ok? {0}', s.text)) ---
plan
  __quail_answer_1 = ai_filter('step ok? {0}', s.column_2), inline_predicate:
      __quail_answer_1, returns: []
asked 2 of 2
  'step ok? {0}': s1 TRUE, s2 TRUE
rows 2
  s1, 'one'
  s2, 'one'
""")


def test_a_filter_on_each_table_asks_only_the_rows_the_other_table_matches():
    assert_transcript(_transcript(
        f"SELECT s.id FROM steps s JOIN runs r ON s.run_id = r.id "
        f"WHERE r.baseline AND {STEP} AND {RUN}",
        f"SELECT s.id FROM runs r JOIN steps s ON s.run_id = r.id "
        f"WHERE r.baseline AND {STEP} AND {RUN}"), """\
--- SELECT s.id FROM steps s JOIN runs r ON s.run_id = r.id WHERE r.baseline AND
    AI.IF(PROMPT('step ok? {0}', s.text)) AND AI.IF(PROMPT('run ok? {0}', r.name)) ---
plan
  __quail_answer_1 = ai_filter('step ok? {0}', s.column_2), inline_predicate:
      __quail_answer_1, returns: []
  __quail_answer_2 = ai_filter('run ok? {0}', r.column_1), inline_predicate:
      __quail_answer_2, returns: []
asked 3 of 4
  'step ok? {0}': s1 TRUE, s2 TRUE
  'run ok? {0}': r1 TRUE
rows 2
  s1
  s2

--- SELECT s.id FROM runs r JOIN steps s ON s.run_id = r.id WHERE r.baseline AND
    AI.IF(PROMPT('step ok? {0}', s.text)) AND AI.IF(PROMPT('run ok? {0}', r.name)) ---
plan
  __quail_answer_2 = ai_filter('run ok? {0}', r.column_1), inline_predicate:
      __quail_answer_2, returns: []
  __quail_answer_1 = ai_filter('step ok? {0}', s.column_2), inline_predicate:
      __quail_answer_1, returns: []
asked 3 of 4
  'run ok? {0}': r1 TRUE
  'step ok? {0}': s1 TRUE, s2 TRUE
rows 2
  s1
  s2
""")


def test_a_repeated_join_key_asks_about_each_document_once():
    assert_transcript(_transcript(
        f"SELECT s.id, r.id FROM steps s JOIN runs r ON s.run_id = r.run_key "
        f"WHERE r.baseline AND {STEP} AND {RUN}"), """\
--- SELECT s.id, r.id FROM steps s JOIN runs r ON s.run_id = r.run_key WHERE r.baseline
    AND AI.IF(PROMPT('step ok? {0}', s.text)) AND AI.IF(PROMPT('run ok? {0}', r.name))
    ---
plan
  __quail_answer_1 = ai_filter('step ok? {0}', s.column_2), inline_predicate:
      __quail_answer_1, returns: []
  __quail_answer_2 = ai_filter('run ok? {0}', r.column_2), inline_predicate:
      __quail_answer_2, returns: []
asked 4 of 8
  'step ok? {0}': s1 TRUE, s2 TRUE
  'run ok? {0}': r1 TRUE, r2 TRUE
rows 4
  s1, r1
  s1, r2
  s2, r1
  s2, r2
""")


def test_a_left_join_asks_about_every_row_of_the_table_it_keeps():
    assert_transcript(_transcript(
        # the join keeps every step, so the step filter reads every step
        f"SELECT s.id, r.name FROM steps s LEFT JOIN runs r "
        f"ON s.run_id = r.id AND r.baseline WHERE {STEP}",
        # the join drops a step with no baseline run
        f"SELECT r.id, s.id FROM runs r LEFT JOIN steps s "
        f"ON s.run_id = r.id AND {STEP} WHERE r.baseline"), """\
--- SELECT s.id, r.name FROM steps s LEFT JOIN runs r ON s.run_id = r.id AND r.baseline
    WHERE AI.IF(PROMPT('step ok? {0}', s.text)) ---
plan
  __quail_answer_1 = ai_filter('step ok? {0}', s.text), inline_predicate:
      __quail_answer_1, returns: []
asked 3 of 3
  'step ok? {0}': s1 TRUE, s2 TRUE, s3 TRUE
rows 3
  s1, 'one'
  s2, 'one'
  s3, NULL

--- SELECT r.id, s.id FROM runs r LEFT JOIN steps s ON s.run_id = r.id AND
    AI.IF(PROMPT('step ok? {0}', s.text)) WHERE r.baseline ---
plan
  __quail_call_1 = ai_filter('step ok? {0}', s.column_2), inline_predicate:
      __quail_call_1, returns: []
asked 2 of 2
  'step ok? {0}': s1 TRUE, s2 TRUE
rows 3
  r1, s1
  r1, s2
  r2, NULL
""")


def test_a_filter_under_a_cross_table_ai_call_stays_in_its_model_region():
    sql = (f"SELECT s.id FROM steps s JOIN runs r ON s.run_id = r.id "
           f"WHERE r.baseline AND {STEP} AND {PAIR}")
    with Transcripts(TABLES, lambda kind, prompt, rows: True) as runs:
        assert runs.session.sql(sql).num_regions == 1
