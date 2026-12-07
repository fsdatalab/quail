from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from quail.common.expressions import CompileError, Prompt
from quail.physical import decode_plan_value

_WORDS = 1 << 40


class Vocabulary:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids, self.words = {}, {}

    def intern(self, token):
        if isinstance(token, (int, np.integer)) and not isinstance(token, bool):
            return int(token)
        if token not in self.ids:
            self.ids[token] = _WORDS | len(self.ids)
            self.words[self.ids[token]] = token
        return self.ids[token]

    def word(self, token):
        return self.words.get(token, token)

    def tokens(self, text):
        return [self.intern(token) for token in self.tokenizer(text)]

    def decoder(self):
        decode = getattr(self.tokenizer, "decode", None)
        if decode is None:
            return None

        def decoded(ids):
            text = decode([self.word(token) for token in ids])
            return (text.decode("utf-8", errors="replace")
                    if isinstance(text, bytes) else str(text))

        return decoded


@dataclass(frozen=True)
class LoweredPrompt:
    prompt: Prompt
    preamble_token_ids: tuple
    tail_token_ids: tuple
    frame_tokens: int
    label_token_ids: tuple = ()
    lettered: "LoweredPrompt | None" = None

    @property
    def preamble_tokens(self) -> int | None:
        return None if self.prompt.kind == "score" else len(self.preamble_token_ids)

    @property
    def tail_tokens(self) -> int | None:
        return None if self.prompt.kind == "score" else len(self.tail_token_ids)

    @property
    def labels(self) -> tuple:
        return tuple((alias, len(label), len(frame))
                     for alias, label, frame in self.label_token_ids)

    @property
    def template(self) -> str:
        return self.prompt.template

    @property
    def args(self) -> tuple:
        return self.prompt.args

    @property
    def preamble(self) -> str:
        return self.prompt.preamble

    @property
    def tail(self) -> str:
        return self.prompt.tail

    @property
    def layout(self) -> str:
        return self.prompt.layout

    @property
    def tail_segments(self) -> tuple:
        return self.prompt.tail_segments

    @property
    def label_prefix(self) -> str:
        return self.prompt.label_prefix

    @property
    def letters(self) -> tuple:
        return self.prompt.letters


def _decode_prompt(value):
    return decode_plan_value(json.dumps(value))


def _lowered(found: dict, vocabulary: Vocabulary) -> LoweredPrompt:
    def words(ids):
        return tuple(vocabulary.word(token) for token in ids)

    return LoweredPrompt(
        prompt=_decode_prompt(found["prompt"]),
        preamble_token_ids=words(found["preamble_token_ids"]),
        tail_token_ids=words(found["tail_token_ids"]),
        frame_tokens=found["frame_tokens"],
        label_token_ids=tuple((alias, words(label), words(frame))
                              for alias, label, frame in found["label_token_ids"]),
        lettered=(None if found.get("lettered") is None
                  else _lowered(found["lettered"], vocabulary)))


def _call(name: str, arguments: list, tokenizer):
    import _quail_native

    vocabulary = Vocabulary(tokenizer)
    found, message = _quail_native.prompt_lowering(
        name, json.dumps(arguments), vocabulary.tokens)
    if message is not None:
        raise CompileError(message)
    return json.loads(found), vocabulary


def model_fields(model) -> dict:
    return {"role": model.role,
            "answer_spellings": [list(words) for words in model.answer_spellings],
            "turn": list(model.turn), "prompt_layout": model.prompt_layout}


def lower_prompt(prompt: Prompt, tokenizer) -> LoweredPrompt:
    found, vocabulary = _call("lower_prompt", [json.loads(prompt.to_json())],
                             tokenizer)
    return _lowered(found, vocabulary)


def answer_ids(model, tokenizer) -> tuple[list, list]:
    (true_ids, false_ids), vocabulary = _call(
        "answer_ids", [model_fields(model)], tokenizer)
    return ([vocabulary.word(token) for token in true_ids],
            [vocabulary.word(token) for token in false_ids])


def option_aliases(codes, tokenizer) -> tuple[str, ...]:
    found, _ = _call("option_aliases", [list(codes)], tokenizer)
    return tuple(found)


MAX_LETTERS = 255


def code_letters(count: int, tokenizer, opener: str) -> tuple[str, ...]:
    found, _ = _call("code_letters", [count, opener], tokenizer)
    return tuple(found)


def option_spellings(codes, tokenizer) -> tuple[tuple, ...]:
    found, vocabulary = _call("option_spellings", [list(codes)], tokenizer)
    return tuple(tuple(vocabulary.word(token) for token in ids) for ids in found)


def read_slot_offsets(segment: str, names, tokenizer) -> tuple[int, ...]:
    found, _ = _call("read_slot_offsets", [segment, list(names)], tokenizer)
    return tuple(found)


def set_question_parts(prompt: Prompt, tokenizer) -> dict:
    (state_tail, header), vocabulary = _call(
        "set_question_parts", [json.loads(prompt.to_json()), prompt.layout], tokenizer)
    return dict(state_tail_tokens=state_tail,
                question_header_token_ids=tuple(
                    vocabulary.word(token) for token in header))


def prompt_layout(name: str) -> dict:
    import _quail_native

    return json.loads(_quail_native.prompt_layout(name))
