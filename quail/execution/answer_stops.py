from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Stop(Enum):
    CONTINUE = "continue"
    REJECTED = "rejected"
    ACCEPTED = "accepted"


@dataclass(frozen=True)
class AnswerStop:
    answer: str
    stop_tests: tuple
    when_true: bool
    hint: object = None

    def decide(self, prefix: str, *, may_be_null: bool = False,
               tails: list[str] | None = None,
               max_chars: int | None = None) -> Stop:
        return self.decide_any([dict(prefix=prefix, may_be_null=may_be_null,
                                     tails=tails, max_chars=max_chars)])

    def decide_any(self, completions: list[dict]) -> Stop:
        if not completions:
            return Stop.CONTINUE
        decided = []
        for test in self.stop_tests:
            found = {test.decide(self.answer, **completion)
                     if hasattr(test, "decide") else "undecided"
                     for completion in completions}
            decided.append(found.pop() if len(found) == 1 else "undecided")
        if "not true" in decided:
            return Stop.REJECTED
        if self.hint is not None and all(
                self.hint.rejects_answer(self.answer, **completion)
                for completion in completions):
            return Stop.REJECTED
        if self.when_true and decided and all(found == "true" for found in decided):
            return Stop.ACCEPTED
        return Stop.CONTINUE


def answer_stop(node, hint=None) -> AnswerStop | None:
    stop_tests = tuple(getattr(node, "stop_tests", ()))
    if hint is not None and not hint.reads_answer(node.spec.name):
        hint = None
    if not stop_tests and hint is None:
        return None
    return AnswerStop(node.spec.name, stop_tests,
                      bool(getattr(node, "stop_when_true", False)), hint)


def copied_completions(text: str, spans) -> list[dict]:
    completions = []
    for start, end in spans:
        span = text[start:end]
        prefix = span.strip()
        if prefix:
            tail = text[start + len(span.rstrip()):]
        else:
            tail = text[start:].lstrip()
        completions.append(dict(prefix=prefix, tails=[tail]))
    return completions
