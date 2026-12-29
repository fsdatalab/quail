"""Model operators over copied documents are asked once per distinct text.

The transcript names a text several reviews hold by
all of them, such as ``r0/r2/r4``, and compares the questions asked
with those of the run without deduplication (helpers/transcript.py).
"""

import pyarrow as pa
from helpers.transcript import Transcripts, assert_transcript

BODIES = ["noisy room", "cold room", "noisy room", "slow lift", "noisy room",
          "cold room"]
REVIEWS = pa.table({
    "id": [f"r{index}" for index in range(len(BODIES))],
    "body": BODIES,
    # a copy of a review can sit in another hotel than its first
    "hotel": ["h1", "h2", "h2", "h1", "h3", "h1"],
})


def _answer(kind, prompt, rows):
    """A review is short unless slow; two reviews agree when both are of rooms."""
    bodies = [BODIES[int(row.split("/")[0][1:])] for row in rows]
    if kind == "label":
        return "room" if "room" in bodies[0] else "lift"
    if kind in ("map", "extract"):
        return bodies[0].split()[0]
    if len(bodies) == 1:
        return not bodies[0].startswith("slow")
    return all("room" in body for body in bodies)


def test_a_filter_asks_once_per_text_and_a_join_once_per_pair_of_texts():
    short = ("SELECT r.id FROM reviews r "
             "WHERE AI_FILTER(PROMPT('Is {0} short?', r.body))")
    self_join = ("SELECT a.id, b.id FROM reviews a JOIN reviews b "
                 "ON a.hotel = b.hotel "
                 "AND AI_FILTER(PROMPT('Do {0} and {1} agree?', a.body, b.body))")
    with Transcripts({"reviews": REVIEWS}, _answer) as runs:
        filtered = runs.query(short)
    with Transcripts({"reviews": REVIEWS}, _answer) as runs:
        joined = runs.query(self_join)
    assert_transcript(filtered + "\n" + joined, """\
--- SELECT r.id FROM reviews r WHERE AI_FILTER(PROMPT('Is {0} short?', r.body)) ---
plan
  __quail_answer_1 = ai_filter('Is {0} short?', r.body), inline_predicate:
      __quail_answer_1, returns: []
asked 3 of 6
  'Is {0} short?': r0/r2/r4 TRUE, r1/r5 TRUE, r3 FALSE
rows 5
  r0
  r1
  r2
  r4
  r5

--- SELECT a.id, b.id FROM reviews a JOIN reviews b ON a.hotel = b.hotel AND
    AI_FILTER(PROMPT('Do {0} and {1} agree?', a.body, b.body)) ---
plan
  __quail_answer_1 = ai_filter('Do {0} and {1} agree?', a.body, b.body),
      inline_predicate: __quail_answer_1, returns: []
asked 9 of 14
  'Do {0} and {1} agree?': r0/r2/r4+r0/r2/r4 TRUE, r0/r2/r4+r1/r5 TRUE, r0/r2/r4+r3
      FALSE, r1/r5+r0/r2/r4 TRUE, r1/r5+r1/r5 TRUE, r1/r5+r3 FALSE, r3+r0/r2/r4 FALSE,
      r3+r1/r5 FALSE, r3+r3 FALSE
rows 9
  r0, r0
  r0, r5
  r1, r1
  r1, r2
  r2, r1
  r2, r2
  r4, r4
  r5, r0
  r5, r5
""")


def test_a_guarded_pipeline_asks_once_per_text_and_verdict_of_its_preconditions():
    place = "AI_CLASSIFY(PROMPT('place: {0}', r.body), ['room', 'lift'])"
    with Transcripts({"reviews": REVIEWS}, _answer) as runs:
        transcript = runs.query(
            f"SELECT r.id, CASE WHEN r.hotel = 'h1' THEN {place} END AS p, "
            "AI_MAP(r.body, 'Summarize.') AS s FROM reviews r")
    assert_transcript(transcript, """\
--- SELECT r.id, CASE WHEN r.hotel = 'h1' THEN AI_CLASSIFY(PROMPT('place: {0}', r.body),
    ['room', 'lift']) END AS p, AI_MAP(r.body, 'Summarize.') AS s FROM reviews r ---
plan
  s = ai_map(r.body, 'Summarize.')
  __quail_call_1 = ai_classify('place: {0}', r.body, make_array('room', 'lift')),
      precondition: r.hotel = 'h1' IS TRUE
asked 8 of 12
  'place: {0}': r0/r2/r4 'room', r1/r5 'room', r3 'lift'
  'Summarize.': r0/r2/r4 'noisy', r0/r2/r4 'noisy', r1/r5 'cold', r1/r5 'cold', r3
      'slow'
rows 6
  r0, 'room', 'noisy'
  r1, NULL, 'cold'
  r2, NULL, 'noisy'
  r3, 'lift', 'slow'
  r4, NULL, 'noisy'
  r5, 'room', 'cold'
""")


def test_deduplication_runs_with_conditional_ai_extract():
    place = "AI_CLASSIFY(PROMPT('place: {0}', r.body), ['room', 'lift'])"
    extract = "AI.EXTRACT(r.body, {'w': 'Which word?'})"
    with Transcripts({"reviews": REVIEWS}, _answer) as runs:
        outside = runs.query(
            f"SELECT r.id, {place} AS p, "
            f"CASE WHEN r.hotel = 'h1' THEN {extract} END AS e FROM reviews r")
        classified = runs.query(
            f"SELECT r.id, {place} AS p, "
            f"CASE WHEN {place} != 'lift' THEN {extract} END AS e FROM reviews r")
    assert_transcript(outside + "\n" + classified, """\
--- SELECT r.id, AI_CLASSIFY(PROMPT('place: {0}', r.body), ['room', 'lift']) AS p, CASE
    WHEN r.hotel = 'h1' THEN AI.EXTRACT(r.body, {'w': 'Which word?'}) END AS e FROM
    reviews r ---
plan
  __quail_call_1 = ai_extract(r.body, named_struct('w', 'Which word?')), precondition:
      r.hotel = 'h1' IS TRUE, returns: [__quail_call_1]
  p = ai_classify('place: {0}', r.body, make_array('room', 'lift'))
asked 8 of 12
  'place: {0}': r0/r2/r4 'room', r0/r2/r4 'room', r1/r5 'room', r1/r5 'room', r3 'lift'
  'Which word?': r0/r2/r4 'noisy', r1/r5 'cold', r3 'slow'
rows 6
  r0, 'room', {'w': 'noisy'}
  r1, 'room', NULL
  r2, 'room', NULL
  r3, 'lift', {'w': 'slow'}
  r4, 'room', NULL
  r5, 'room', {'w': 'cold'}

--- SELECT r.id, AI_CLASSIFY(PROMPT('place: {0}', r.body), ['room', 'lift']) AS p, CASE
    WHEN AI_CLASSIFY(PROMPT('place: {0}', r.body), ['room', 'lift']) != 'lift' THEN
    AI.EXTRACT(r.body, {'w': 'Which word?'}) END AS e FROM reviews r ---
plan
  __quail_call_2 = ai_extract(r.body, named_struct('w', 'Which word?')), precondition: p
      != 'lift' IS TRUE, returns: [__quail_call_2]
  p = ai_classify('place: {0}', r.body, make_array('room', 'lift'))
asked 5 of 12
  'place: {0}': r0/r2/r4 'room', r1/r5 'room', r3 'lift'
  'Which word?': r0/r2/r4 'noisy', r1/r5 'cold'
rows 6
  r0, 'room', {'w': 'noisy'}
  r1, 'room', {'w': 'cold'}
  r2, 'room', {'w': 'noisy'}
  r3, 'lift', NULL
  r4, 'room', {'w': 'noisy'}
  r5, 'room', {'w': 'cold'}
""")
