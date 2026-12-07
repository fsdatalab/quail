import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np

from quail.backends.quail.executor.model_loading import full_output_head
from quail.backends.quail.executor.readout import (
    AsyncDecisionChoices,
    AsyncLabelLogprobs,
)
from quail.backends.quail.executor.stages import Stage
from quail.backends.quail.executor.state import QueryExecutionState
from quail.common.tokens import concat_tokens
from quail.execution.labels import (
    GreedyDecoder,
    best_label,
    letter_scores,
    path_reads,
    tree_scores,
    trie_paths,
)
from quail.labels import DECISION_SCORING, decode_runs, read_nodes
from quail.specs.base import CANVAS_ENTROPY_NATS, CANVAS_SEED

logger = logging.getLogger("quail")


@dataclass(frozen=True)
class LabelRequests:
    frame: list
    suffixes: list
    targets: list
    read_all_rows: bool
    score: Callable[[np.ndarray], np.ndarray] | None
    paths: list | None = None
    read_mask: list | None = None
    rounds: int = 0


def label_requests(spec, targets=None) -> LabelRequests:
    head, tail = spec.prompt_token_parts
    if len(tail) < 1:
        raise ValueError("AI.CLASSIFY needs a question after the document")
    cue, frame = tail[-1], list(tail[:-1])
    ids = spec.label_token_ids
    if targets is None:
        targets = sorted({token for label in ids for token in label})
    if spec.scoring == "trie_tree":
        read = read_nodes(ids)
        paths = trie_paths(ids, read)
        tokens = [cue if node == () else node[-1]
                  for nodes, _, _ in paths for node in nodes]
        return LabelRequests(
            frame, [tokens], targets, True,
            lambda logprobs: tree_scores(ids, paths, targets, logprobs[0], read),
            paths=paths, read_mask=path_reads(paths, read))
    if spec.scoring == "letters":
        return LabelRequests(
            frame, [[cue]], targets, True,
            lambda logprobs: letter_scores(ids, targets, logprobs[0, 0]))
    if spec.scoring == "trie_decode":
        runs = decode_runs(ids)
        return LabelRequests(
            frame, [[cue, *runs.runs[0]], *runs.runs[1:]], targets, False,
            None, rounds=runs.rounds)
    raise ValueError(f"unknown label scoring rule {spec.scoring!r}")


@dataclass
class JoinPartners:
    ids: list
    documents: list
    kept: Callable[[int], list]


def _label_readout(state: QueryExecutionState, targets, rows: int, normalize: bool):
    readout = state.loaded_model.label_readout
    if (readout is None or list(readout.targets.tolist()) != targets
            or readout.rows != rows
            or readout.normalize != normalize):
        torch = state.torch
        head = full_output_head(state.loaded_model.model)
        readout = AsyncLabelLogprobs(
            torch, torch.nn.functional, head, targets, rows=rows,
            normalize=normalize)
        state.loaded_model.label_readout = readout
        logger.debug("label readout: head %s x %s in %s, %s targets, "
                    "%s rows per request, %s", *head.shape,
                    str(head.dtype).replace("torch.", ""), len(targets),
                    rows, "normalized" if normalize else "targets' logits")
    return readout


def _softmax(scores) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return scores / scores.sum(axis=-1, keepdims=True)


class ClassifyStages:
    canvas_rows = 0
    draws = 1
    probabilities = None
    seeds = None
    partners = None
    pair_labels = None

    choice = None

    def __init__(self, state: QueryExecutionState, spec, count, index_of, on_label=None,
                 partners=None):
        self.spec = spec
        self.index_of = index_of
        if spec.scoring == DECISION_SCORING:
            self._choice_stages(state, spec, count, on_label, partners)
            return
        if spec.partner is not None:
            self._joined_stages(state, spec, count, partners)
            return
        targets = sorted({token for ids in spec.label_token_ids for token in ids})
        self.request = request = label_requests(spec, targets)
        read_all = request.read_all_rows
        self.read_all = read_all
        self.readout_rows = readout_rows = (
            sum(request.read_mask) if request.read_mask is not None
            else max(map(len, request.suffixes)) if read_all else 1)
        answer_canvas = state.loaded_model.model_spec.answer_canvas
        if spec.scoring == "letters" and answer_canvas is not None:
            self.canvas_rows = answer_canvas.rows
            self.readout_rows = readout_rows = self.canvas_rows
            self.draws = max(1, spec.draws)
        same_rows = all(len(ids) == 1 for ids in spec.label_token_ids)
        self.readout = readout = _label_readout(state, targets, readout_rows,
                                                not same_rows)
        self.labels = np.full(count, None, dtype=object)
        if spec.probabilities:
            self.probabilities = np.full((count, len(spec.labels)), np.nan)
        self.decoder = None
        self.stages = []
        if not request.rounds:
            def whole(anchor, row):
                if self.draws > 1:
                    self._first_draw(anchor, row, on_label)
                else:
                    self._choose(anchor, _softmax(self._scores(row)), on_label)
                return True

            canvas = self._letter_canvas(state) if self.canvas_rows else None
            self.stages.append(Stage(
                suffixes=request.suffixes, readout=readout,
                frame=request.frame, decide=whole,
                read_all_rows=read_all, label=spec.name,
                paths=request.paths, read_mask=request.read_mask,
                **({} if canvas is None else dict(
                    single=True, canvas=lambda anchor: canvas(anchor, 0),
                    canvas_rows=self.canvas_rows))))
            if self.draws > 1:
                self.stages.append(self._more_draws(canvas, on_label))
            return
        self.decoder = decoder = GreedyDecoder(
            spec.label_token_ids, targets, count, cue=request.suffixes[0][0])

        def ask(key):
            nodes = decoder.requests(self.index_of(key))
            return Stage.SKIP if nodes is None else nodes

        def round_read(anchor, row):
            decoder.update(anchor, np.asarray(row).reshape(-1))
            if decoder.label[anchor] >= 0:
                self._set(anchor, spec.labels[decoder.label[anchor]], on_label)
            return True

        for round in range(request.rounds):
            self.stages.append(Stage(
                suffixes=request.suffixes, readout=readout,
                frame=request.frame, requests=ask, decide=round_read,
                read_all_rows=False, single=True, append=True,
                label=f"{spec.name} round {round}"))

    def _joined_stages(self, state: QueryExecutionState, spec, count, partners):
        if spec.scoring != "letters":
            raise ValueError("a classification of joined rows reads letters, "
                             f"not {spec.scoring!r}")
        if partners is None:
            raise ValueError(
                "a classification of joined rows needs the join's partners")
        note, partner_label = spec.join_layout
        targets = sorted({token for ids in spec.label_token_ids for token in ids})
        request = label_requests(spec, targets)
        self.request = request
        self.readout_rows = 1
        self.readout = readout = _label_readout(state, targets, 1, False)
        self.read_all = True
        self.partners = partners
        self.pair_labels = {}
        self.labels = np.full(count, None, dtype=object)
        self.decoder = None
        question = request.frame
        (cue,) = request.suffixes[0]
        suffixes = [concat_tokens(document, question, (cue,))
                    for document in partners.documents]
        self.block_tokens = [len(tokens) - 1 for tokens in suffixes]

        def ask(key):
            return list(partners.kept(self.index_of(key)))

        def score(anchor, row):
            kept = partners.kept(anchor)
            logprobs = np.asarray(row).reshape(len(kept), -1)
            for position, partner in enumerate(kept):
                self.pair_labels[(anchor, partner)] = spec.labels[best_label(
                    letter_scores(spec.label_token_ids, targets,
                                  logprobs[position]))]
            return True

        self.stages = [Stage(
            suffixes=suffixes, readout=readout,
            frame=list(note) + list(partner_label),
            requests=ask, decide=score, read_all_rows=True,
            read_rows=[1] * len(suffixes), label=spec.name)]

    def _choice_stages(self, state: QueryExecutionState, spec, count, on_label,
                       partners):
        head = state.loaded_model.decision_head
        if head is None:
            raise ValueError("the decision_choice rule needs a decision model")
        _, tail = spec.prompt_token_parts
        frame, request = list(tail[:spec.frame_tokens]), list(tail[spec.frame_tokens:])
        if spec.label_token_ids:
            ends = np.cumsum([len(block) for block in spec.label_token_ids])
            offsets = [len(request) - int(end) for end in ends] + [0]
        else:
            offsets = [0] * (len(spec.labels) + 1)
        self.readout = readout = AsyncDecisionChoices(state.torch, head, offsets)
        self.labels = np.full(count, None, dtype=object)
        if spec.probabilities:
            self.probabilities = np.full((count, len(spec.labels)), np.nan)
        self.decoder = None
        self.choice = (frame, request)
        if partners is None:
            def whole(anchor, row):
                self._choose(anchor, _softmax(np.asarray(row).reshape(-1)), on_label)
                return True

            self.stages = [Stage(suffixes=[request], readout=readout, frame=frame,
                                 decide=whole, label=spec.name)]
            return
        note, partner_label = spec.join_layout
        self.partners = partners
        self.pair_labels = {}
        blocks = [concat_tokens(document, frame, request)
                  for document in partners.documents]
        self.block_tokens = [len(tokens) - 1 for tokens in blocks]

        def ask(key):
            return list(partners.kept(self.index_of(key)))

        def score(anchor, row):
            kept = partners.kept(anchor)
            scores = np.asarray(row).reshape(len(kept), -1)
            for position, partner in enumerate(kept):
                self.pair_labels[(anchor, partner)] = spec.labels[
                    best_label(scores[position])]
            return True

        self.stages = [Stage(
            suffixes=blocks, readout=readout,
            frame=list(note) + list(partner_label),
            requests=ask, decide=score, label=spec.name)]

    def _letter_canvas(
            self, state: QueryExecutionState) -> Callable[[int, int], np.ndarray]:
        model_spec = state.loaded_model.model_spec
        settings = model_spec.answer_canvas
        template = np.full(settings.rows, settings.pad_id, dtype=np.int64)
        template[1] = settings.turn_close_id

        def canvas(anchor, draw):
            rng = np.random.default_rng((CANVAS_SEED, self.seed(anchor), draw))
            ids = template.copy()
            ids[0] = rng.integers(0, model_spec.vocab)
            return ids

        return canvas

    def _more_draws(self, canvas, on_label) -> Stage:
        more = self.draws - 1
        self.draw_probs = {}
        self.extended = 0

        def ask(key):
            return (Stage.SKIP if self.labels[self.index_of(key)] is not None
                    else None)

        def average(anchor, row):
            probs = self._probs(row, more)[0]
            self.extended += 1
            mean = (self.draw_probs[anchor] + probs.sum(axis=0)) / self.draws
            self._choose(anchor, mean, on_label)
            return True

        return Stage(
            suffixes=self.request.suffixes * more, readout=self.readout,
            frame=self.request.frame, requests=ask, decide=average,
            read_all_rows=True, label=f"{self.spec.name} draws",
            canvas=lambda anchor: np.stack(
                [canvas(anchor, draw) for draw in range(1, self.draws)]),
            canvas_rows=self.canvas_rows)

    def _probs(self, logits, draws) -> tuple[np.ndarray, np.ndarray]:
        logits = np.asarray(logits).reshape(draws, self.readout_rows, -1)
        probs = _softmax(np.stack([self.request.score(logits[draw:draw + 1])
                                   for draw in range(draws)]))
        entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-30)), axis=1)
        return probs, entropy

    def _first_draw(self, anchor, row, on_label) -> None:
        probs, entropy = self._probs(row, 1)
        self.draw_probs[anchor] = probs[0]
        if entropy[0] <= CANVAS_ENTROPY_NATS:
            self._choose(anchor, probs[0], on_label)

    def seed(self, anchor) -> int:
        return int(anchor if self.seeds is None else self.seeds[anchor])

    def _set(self, anchor, label, on_label):
        self.labels[anchor] = label
        if on_label is not None:
            on_label(anchor, label)

    def _choose(self, anchor, probs, on_label):
        if self.probabilities is not None:
            self.probabilities[anchor] = probs
        self._set(anchor, self.spec.labels[best_label(probs)], on_label)

    def _scores(self, logprobs):
        if self.read_all:
            logprobs = logprobs.reshape(
                len(self.request.suffixes), self.readout_rows, -1)
        return self.request.score(logprobs)

    def finish(self, answers, *, frame_tokens=None) -> tuple[int, int]:
        if frame_tokens is None:
            frame_tokens = len(self.stages[0].frame)
        if self.partners is not None:
            streamed = sum(1 + self.block_tokens[partner]
                           for _, partner in self.pair_labels)
            anchors = {anchor for anchor, _ in self.pair_labels}
            streamed += len(anchors) * frame_tokens
            return len(self.pair_labels), streamed
        first = answers[0]
        if self.choice is not None:
            _, request = self.choice
            for anchor, scores in first.items():
                if self.labels[anchor] is None:
                    self._choose(anchor, _softmax(np.asarray(scores)), None)
            suffix_tokens = len(first) * len(request)
            return suffix_tokens, suffix_tokens + len(first) * frame_tokens
        if self.decoder is not None:
            suffix_tokens = self.decoder.tokens
        else:
            for anchor, logprobs in first.items():
                if self.labels[anchor] is None:
                    self._choose(anchor, _softmax(self._scores(logprobs)), None)
            read = sum(map(len, self.request.suffixes)) + self.canvas_rows
            suffix_tokens = len(first) * read
            if self.draws > 1:
                suffix_tokens += self.extended * (self.draws - 1) * read
        return suffix_tokens, suffix_tokens + len(first) * frame_tokens

