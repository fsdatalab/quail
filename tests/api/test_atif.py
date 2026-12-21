"""Agent traces in the ATIF format become tables that SQL queries.

The traces in ``fixtures/atif`` are the example of the ATIF v2.0
specification, as a trajectory file and as the event log it comes from, and
an ATIF v1.6 trajectory.
"""

import json
from pathlib import Path

import atif
import pyarrow.parquet as pq
import pytest
from helpers.transcript import Transcripts, assert_transcript

from quail.atif import export_atif, import_atif

TRACES = Path(__file__).resolve().parents[1] / "fixtures" / "atif"


@pytest.fixture
def tables(tmp_path):
    return import_atif(TRACES, tmp_path / "tables")


def test_a_query_asks_about_tool_output_by_the_tools_arguments(tables):
    found = {"actions": (pq.read_table(tables["actions"]), "action_id"),
             "fields": (pq.read_table(tables["fields"]), "path")}
    with Transcripts(found, lambda _kind, _prompt, rows: "call-1" in rows[0]) as runs:
        assert_transcript(runs.query(
            "SELECT a.action_id, a.name, f.value FROM actions a JOIN fields f "
            "ON a.trajectory_id = f.trajectory_id AND a.action_id = f.action_id "
            "WHERE f.path = '/arguments/command' "
            "AND a.file <> 'log/session.atif-e.jsonl' "
            "AND AI_FILTER(PROMPT('failed: {0}', a.output_text))"), """\
--- SELECT a.action_id, a.name, f.value FROM actions a JOIN fields f ON a.trajectory_id
    = f.trajectory_id AND a.action_id = f.action_id WHERE f.path = '/arguments/command'
    AND a.file <> 'log/session.atif-e.jsonl' AND AI_FILTER(PROMPT('failed: {0}',
    a.output_text)) ---
plan
  __quail_answer_1 = ai_filter('failed: {0}', a.column_3), inline_predicate:
      __quail_answer_1, returns: []
asked 2 of 3
  'failed: {0}': call-1 TRUE, toolu_01 FALSE
rows 1
  call-1, 'Bash', 'pytest test_login.py'
""")


def test_an_import_and_export_restores_every_atif_record(tables, tmp_path):
    written = export_atif(tables["steps"].parent, tmp_path / "restored")
    consolidated, log, version_1 = (
        [json.loads(line) for line in path.read_text().splitlines()]
        for path in sorted(written, key=lambda path: len(path.parts)))
    original = (TRACES / "session.atif.jsonl").read_text().splitlines()
    assert consolidated == [json.loads(line) for line in original]
    for source, found in (("log/session.atif-e.jsonl", log),
                          ("version_1/trajectory.json", version_1)):
        expected = atif.dumps(atif.load_trajectories(TRACES / source))
        assert found == [json.loads(line) for line in expected.splitlines()]


def test_an_import_reads_one_file_of_each_trace(tmp_path):
    traces = tmp_path / "traces"
    traces.mkdir()
    for path in ("session.atif.jsonl", "log/session.atif-e.jsonl"):
        (traces / Path(path).name).write_bytes((TRACES / path).read_bytes())
    steps = pq.read_table(import_atif(traces, tmp_path / "tables")["steps"])
    assert set(steps["file"].to_pylist()) == {"session.atif.jsonl"}


def test_an_import_refuses_a_folder_with_no_trace(tmp_path):
    with pytest.raises(FileNotFoundError, match="no ATIF file"):
        import_atif(tmp_path, tmp_path / "tables")
