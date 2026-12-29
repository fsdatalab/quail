"""Transcripts of what Quail asks the model, for a person to read.

A transcript test runs a query on an oracle model and writes, as text,
what Quail did: each AI operator of the plan with its precondition,
inline_predicate, and row_limit; each question the model answered, by
prompt and row, in the order the operators asked; and the rows the query
returned. The test passes when the text matches the expected transcript,
a string literal written in the test itself as the second argument of
``assert_transcript``. A change in what Quail asks shows up as a diff of
the test, which a reviewer reads in place of counts.

Each query also runs with every pushdown off. The transcript fails if the
two return different rows, and says how many of that run's questions
Quail asked.

Run ``QUAIL_UPDATE_TRANSCRIPTS=1 uv run pytest ...`` to write each
expected transcript into its test from the current behavior, then read
the diff. A new test passes ``""`` as its expected transcript first.
"""

from __future__ import annotations

import ast
import inspect
import os
import re
import textwrap
import threading
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import pyarrow as pa

import quail
from helpers.oracle import HINT_WAIT_SECONDS, Oracle, finish, oracle_executor
from helpers.sessions import CONFIG, TOKENIZER
from quail.api.context import SessionContext
from quail.builtins import LOGICAL_RULES, PHYSICAL_RULES, built_in_registry

# Quail's logical rewrites, and the executor's ways to ask fewer rows
QUAIL_RULES = ("merge_repeated_ai_calls", "derive", "place_ai_nodes",
               "semi_join_reduction")
EARLY_STOPS = ("should_stop_answers_early", "should_deduplicate",
               "should_push_down_limit")
UPDATE = "QUAIL_UPDATE_TRANSCRIPTS"
# how a document of several is shown, numbered from 0
PAIR_LAYOUT = "\n\nDOCUMENT {}:\n"


class _Stopped(NamedTuple):
    """A map or extraction answer the executor stopped before its end."""

    answer: str
    written: str


def _shown(answer) -> str:
    if isinstance(answer, _Stopped):
        return f"{answer.answer!r} stopped at {answer.written!r}"
    if answer is True:
        return "TRUE"
    if answer is False:
        return "FALSE"
    if answer is None:
        return "NULL"
    return repr(answer)


def _unheld(text) -> str:
    """How a transcript names a document no table holds.

    A computed text is quoted; computed images, such as pages
    AI.PDF_PAGES renders, are counted and named by a hash of their bytes.
    """
    if isinstance(text, bytes) and text.startswith((b"\x89PNG", b"\xff\xd8\xff")):
        import hashlib

        # a JPEG is one image; joined pages are one PNG per header
        count = text.count(b"IHDR") if text.startswith(b"\x89PNG") else 1
        return f"<{count} images {hashlib.sha256(text).hexdigest()[:8]}>"
    if isinstance(text, bytes) and text.startswith(b"RIFF") and text[8:12] == b"WAVE":
        import hashlib

        count = text.count(b"RIFF")
        return f"<{count} audio {hashlib.sha256(text).hexdigest()[:8]}>"
    return repr(text)


def _plan_line(line: str) -> str:
    line = line.strip().removeprefix("AiNode: ")
    while (start := line.find('prompt(Utf8("')) >= 0:
        # drop prompt( and its closing parenthesis, outside quoted text
        depth, quoted = 0, False
        for end in range(start + len("prompt"), len(line)):
            if line[end] == '"':
                quoted = not quoted
            elif not quoted and line[end] in "()":
                depth += 1 if line[end] == "(" else -1
                if depth == 0:
                    break
        line = line[:start] + line[start + len("prompt("):end] + line[end + 1:]
    return re.sub(r'Utf8\("(.*?)"\)', r"'\1'", line)


class Transcripts:
    """Runs queries over ``tables`` on an oracle model and writes transcripts.

    Args:
        tables: Each table by name, or (table, id column) when its id
            column is not ``id``; its other text columns hold its
            documents. A text several rows hold names them all, as
            ``r0/r1``.
        answer: Callable(kind, prompt, rows) -> the model's answer. ``kind``
            is "filter", "join", "label", "score", "map", "extract", or
            "features"; ``prompt`` is the SQL string literal the question was written
            with, such as ``'kind: {0}'``; ``rows`` holds the id of each
            document asked about, or the quoted text of a document no
            table holds, such as a computed one.
        rules: The logical rules of the optimized run; every rule when None.
        config: The sessions' engine configuration; ``CONFIG`` when None.
        model: A custom model spec to register and boot on the workers.
        written: Whether to show where the executor stopped each map or
            extraction answer, and how many answer tokens the model wrote
            of those the run with every pushdown off wrote.
        chunk_tokens: The model's forward pass size, in place of the
            plan's; a small one shows where the executor stops early.
    """

    def __init__(self, tables: dict[str, pa.Table], answer, rules=None, *,
                 config=None, model=None, written=False, chunk_tokens=None):
        self._answer = answer
        self._chunk_tokens = chunk_tokens
        self._written = written
        self._oracles = {}
        self._unwritten: list[int] = []
        self._tokens_written = 0
        self._config = config or CONFIG
        tables = {name: found if isinstance(found, tuple) else (found, "id")
                  for name, found in tables.items()}
        holders: dict[str, list] = {}
        self._rows = set()
        for table, id_column in tables.values():
            ids = table.column(id_column).to_pylist()
            self._rows.update(ids)
            for name in table.column_names:
                kind = table.schema.field(name).type
                # a text or image column holds documents
                parts = pa.types.is_list(kind) and (
                    pa.types.is_binary(kind.value_type)
                    or pa.types.is_struct(kind.value_type))
                if name != id_column and (pa.types.is_string(kind)
                                          or pa.types.is_binary(kind) or parts):
                    values = table.column(name).to_pylist()
                    if parts:
                        values = [None if found is None else b"".join(
                            (part.get("image") or part.get("audio"))
                            if isinstance(part, dict) else part
                            for part in found) for found in values]
                    for row, text in zip(ids, values, strict=True):
                        if text is not None and row not in holders.get(text, []):
                            holders.setdefault(text, []).append(row)
        self._ids = {text: "/".join(map(str, rows))
                     for text, rows in holders.items()}
        self._prompts: list[str] = []
        self._asked: list[tuple[str, tuple, object]] = []
        self._sessions = []
        everything = built_in_registry(
            logical_rules=tuple(rules) if rules is not None else LOGICAL_RULES)
        nothing = built_in_registry(
            logical_rules=tuple(rule for rule in LOGICAL_RULES
                                if rule not in QUAIL_RULES),
            physical_rules=tuple(rule for rule in PHYSICAL_RULES
                                 if rule not in EARLY_STOPS))
        self._model = model
        if model is not None:
            self._config = replace(self._config, model=model.name)
            everything.register_model(model)
            nothing.register_model(model)
        self.session, self._optimized = self._context(tables, everything)
        _, self._plain = self._context(tables, nothing)

    def close(self) -> None:
        """Close the sessions."""
        for session in self._sessions:
            session.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def _context(self, tables, registry):
        session = quail.Session(self._config, tokenizer=TOKENIZER,
                                registry=registry)
        self._sessions.append(session)
        oracle = Oracle(truth=self._truth, chunk_tokens=self._chunk_tokens)
        oracle.features = lambda spec, document: self._truth(
            "features", spec.query_template,
            oracle._texts(spec.aliases[:1], [document]))
        oracle.catalog = session.catalog
        if self._written:
            oracle._written = self._stopped
        context = SessionContext(
            session, physical_executor=oracle_executor(oracle))
        self._oracles[id(context)] = oracle
        for name, (table, id_column) in tables.items():
            context.register(
                name, quail.DocumentProvider.from_table(table, id_col=id_column))
        return session, context

    def _prompt(self, question: str) -> str:
        """The SQL string literal a question was written with."""
        found = [literal for literal in self._prompts
                 if (pieces := [piece.strip() for piece in
                                re.split(r"\{\d\}", literal) if piece.strip()])
                 and all(piece in question for piece in pieces)]
        return max(found, key=len) if found else "?"

    def _truth(self, kind, question, texts):
        if (len(texts) == 1 and isinstance(texts[0], str)
                and texts[0].startswith(PAIR_LAYOUT.format(0))):
            # a pair asked as one document, by the run with every pushdown off
            texts = tuple(re.split(PAIR_LAYOUT.format(r"\d+"), texts[0])[1:])
        if (len(texts) == 1 and isinstance(texts[0], bytes)
                and texts[0].startswith(PAIR_LAYOUT.format(0).encode())):
            texts = tuple(re.split(PAIR_LAYOUT.format(r"\d+").encode(), texts[0])[1:])
        rows = tuple(self._ids.get(text, _unheld(text)) for text in texts)
        prompt = self._prompt(question)
        answer = self._answer(kind, prompt, rows)
        if kind in ("map", "extract"):
            self._unwritten.append(len(self._asked))
        self._asked.append((prompt, rows, answer))
        return answer

    def _stopped(self, node, text, found) -> None:
        """Mark an answer the executor stopped before its end.

        The oracle reports map and extraction answers in the order it
        asked for them.
        """
        index = self._unwritten.pop(0)
        if found != text:
            prompt, rows, _ = self._asked[index]
            self._asked[index] = (prompt, rows, _Stopped(text, found))

    def _run(self, context, sql: str, dialect: str, ordered: bool):
        self._asked = []
        self._unwritten = []
        oracle = self._oracles[id(context)]
        before = oracle.answer_tokens
        if self._model is None:
            table = context.sql(sql, dialect)
        else:
            table = finish(context.session.sql(sql, dialect=dialect), oracle).collect()
        self._tokens_written = oracle.answer_tokens - before
        self._schema = table.schema
        rows = list(zip(*(column.to_pylist() for column in table.columns)))
        return (rows if ordered else sorted(rows, key=repr)), self._asked

    def _holders(self, text: str) -> set:
        """The rows that hold a document's text, or each of its parts' texts."""
        parts = (re.split(PAIR_LAYOUT.format(r"\d+"), text)[1:]
                 if text.startswith(PAIR_LAYOUT.format(0)) else [text])
        held = [set(self._ids[part].split("/")) for part in parts
                if part in self._ids]
        return set.intersection(*held) if held else set()

    def query(self, sql: str, dialect: str = "snowflake",
              ordered: bool = False, columns: bool = False) -> str:
        """Run a query and return its transcript.

        Args:
            sql: The query.
            dialect: The SQL dialect it is written in.
            ordered: Whether to show the rows in the order the query
                returns them; they are sorted otherwise.
            columns: Whether to show each returned column's name and type.

        Raises:
            AssertionError: The run with every pushdown off returns
                other rows.
        """
        self._prompts = re.findall(r"'((?:[^']|'')*)'", sql)
        plain_rows, plain_asked = self._run(self._plain, sql, dialect, ordered)
        plain_tokens = self._tokens_written
        rows, asked = self._run(self._optimized, sql, dialect, ordered)
        assert rows == plain_rows, (sql, rows, plain_rows)
        query = self.session.sql(sql, dialect=dialect)
        regions = query.regions() if hasattr(query, "regions") else [query]
        lines = [f"--- {sql} ---", "plan"]
        for region in regions:
            lines += [f"  {_plan_line(line)}" for line in region.logical.splitlines()
                      if "AiNode:" in line]
        asked_by: dict[str, list] = {}
        for prompt, ids, answer in asked:
            asked_by.setdefault(prompt, []).append((ids, answer))
        lines.append(f"asked {len(asked)} of {len(plain_asked)}")
        for prompt, answers in asked_by.items():
            shown = ", ".join(f"{'+'.join(ids)} {_shown(answer)}"
                              for ids, answer in sorted(answers, key=repr))
            lines.append(f"  '{prompt}': {shown}")
        if self._written:
            lines.append(f"wrote {self._tokens_written} of {plain_tokens} "
                         "answer tokens")
        if columns:
            lines.append("columns " + ", ".join(
                f"{field.name} {field.type}" for field in self._schema))
        lines.append(f"rows {len(rows)}{', in order' if ordered else ''}")
        lines += ["  " + ", ".join(
            value if isinstance(value, str) and value in self._rows
            else _shown(value) for value in row) for row in rows]
        return "\n".join(_wrapped(line) for line in lines) + "\n"

    def stream(self, sql: str, dialect: str = "snowflake") -> str:
        """Stream a query's rows and return the transcript of when each arrived.

        The worker waits after it sends each batch of a model operator's
        finished rows until the reader has received those rows, so the
        transcript shows each batch the reader received, named by its
        first column, between the questions the model answered before and
        after it. The streamed rows must be the rows the query collects.

        Args:
            sql: The query; its first column names each row.
            dialect: The SQL dialect it is written in.

        Raises:
            AssertionError: A batch did not reach the reader within
                HINT_WAIT_SECONDS of the worker sending it, or the
                streamed rows differ from the collected ones.
        """
        self._prompts = re.findall(r"'((?:[^']|'')*)'", sql)
        collected, _ = self._run(self._optimized, sql, dialect, ordered=False)
        oracle = self._oracles[id(self._optimized)]
        received, lock = set(), threading.Condition()

        def wait_for(alias, documents):
            # a text several rows hold names them all; one received row
            # of it is enough
            names = [self._holders(oracle._texts([alias], [document])[0])
                     for document in documents]

            def missing():
                return sorted("/".join(sorted(name)) for name in names
                              if not name & received)

            with lock:
                if not lock.wait_for(lambda: not missing(),
                                     timeout=HINT_WAIT_SECONDS):
                    raise AssertionError(
                        f"the reader did not receive {missing()} "
                        "while the region ran")

        self._asked, events, rows = [], [], []
        oracle.reader = wait_for
        try:
            query = self.session.sql(sql, dialect=dialect)
            reader = query.execute_stream(physical_executor=oracle_executor(oracle))
            for batch in reader:
                found = list(zip(*(column.to_pylist() for column in batch.columns)))
                with lock:
                    events.append((len(self._asked), [row[0] for row in found]))
                    received.update(row[0] for row in found)
                    lock.notify_all()
                rows += found
        finally:
            oracle.reader = None
        assert sorted(rows, key=repr) == collected, (sql, rows, collected)
        lines = [f"--- {sql} ---", "streamed"]
        shown = 0
        for asked, names in [*events, (len(self._asked), None)]:
            lines += [f"  asked '{prompt}': {'+'.join(ids)} {_shown(answer)}"
                      for prompt, ids, answer in self._asked[shown:asked]]
            shown = asked
            if names is not None:
                lines.append(f"  received {', '.join(map(str, names))}")
        lines.append(f"rows {len(rows)}")
        return "\n".join(_wrapped(line) for line in lines) + "\n"


def _wrapped(line: str) -> str:
    """A line in rows of at most 88 characters, the later ones indented."""
    indent = " " * (len(line) - len(line.lstrip()) + 4)
    return "\n".join(textwrap.wrap(
        line, 88, subsequent_indent=indent, break_long_words=False,
        break_on_hyphens=False)) or line


def assert_transcript(text: str, expected: str) -> None:
    """Compare a transcript with the expected one written in the test.

    With QUAIL_UPDATE_TRANSCRIPTS set, write the transcript into the
    calling test's source as this call's second argument instead.

    Args:
        text: The transcript.
        expected: The expected transcript, a string literal.
    """
    if os.environ.get(UPDATE):
        if text != expected:
            caller = inspect.stack()[1]
            _write_expected(Path(caller.filename), caller.function, text)
        return
    assert text == expected, f"the transcript differs; run with {UPDATE}=1 and diff"


def _write_expected(path: Path, test: str, text: str) -> None:
    """Replace the expected transcript of a test's assert_transcript call."""
    source = path.read_text()
    function = next(
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == test)
    (call,) = [
        node for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "assert_transcript"]
    literal = call.args[1]
    lines = source.splitlines(keepends=True)
    start = sum(map(len, lines[:literal.lineno - 1])) + len(
        lines[literal.lineno - 1].encode()[:literal.col_offset].decode())
    end = sum(map(len, lines[:literal.end_lineno - 1])) + len(
        lines[literal.end_lineno - 1].encode()[:literal.end_col_offset].decode())
    body = text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    # the literal opens on a line of its own when the call's line is full
    before = source[:start].rstrip(" ")
    opening = len(before) - before.rfind("\n") + 4
    gap = " " if opening <= 88 else "\n" + " " * (function.col_offset + 8)
    gap = "" if before.endswith("\n") else gap
    path.write_text(f'{before}{gap}"""\\\n{body}"""{source[end:]}')
