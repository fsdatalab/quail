import json

import _quail_native

from quail.common.expressions import CompileError, Prompt
from quail.physical import decode_plan_value

Turn = tuple[str, str]


def _bind(kind: str, template: str, args, *, turn: Turn = ("", ""),
          layout: str = "ai-if", labels=(), descriptions=(),
          task_description: str = "") -> Prompt:
    found, message = _quail_native.bind_prompt(
        kind, template, json.dumps([json.loads(arg.to_json()) for arg in args]),
        list(labels), list(descriptions), task_description, tuple(turn), layout)
    if message is not None:
        raise CompileError(message)
    return decode_plan_value(found)


def bind_prompt(template: str, args: tuple, turn: Turn = ("", ""),
                layout: str = "ai-if") -> Prompt:
    return _bind("filter", template, args, turn=turn, layout=layout)


def bind_join_prompt(template: str, args: tuple, turn: Turn = ("", ""),
                     layout: str = "ai-if") -> Prompt:
    return _bind("join", template, args, turn=turn, layout=layout)


def bind_classify_prompt(template: str, args: tuple, labels, descriptions=(),
                         turn: Turn = ("", ""), task_description: str = "",
                         layout: str = "ai-if") -> Prompt:
    return _bind("label", template, args, turn=turn, layout=layout,
                 labels=labels, descriptions=descriptions,
                 task_description=task_description)


def bind_extract_prompt(args: tuple, question: str, turn: Turn = ("", ""),
                        layout: str = "ai-if") -> Prompt:
    return _bind("extract", question, args, turn=turn, layout=layout)


def bind_map_prompt(args: tuple, instruction: str,
                    turn: Turn = ("", "")) -> Prompt:
    return _bind("map", instruction, args, turn=turn)


def bind_score_prompt(template: str, args: tuple) -> Prompt:
    return _bind("score", template, args)


def bind_sae_features_prompt(template: str, args: tuple,
                             turn: Turn = ("", "")) -> Prompt:
    return _bind("features", template, args, turn=turn)
