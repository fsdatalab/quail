"""The fake model of the end-to-end tests: a forward pass that answers from truth.

``load`` binds a production QuailModelExecution to a CPU arena and to a
pipeline with no weights; ``PlantedModel.forward_chunk`` is the
pipeline's forward pass for one region. The production operators, GPU
loop, chunk packer, decoder, and label readout run as they do on a
GPU.

The forward pass reads each packed chunk as a model does: it follows
every read row's tokens back through the KV the row reads, finds the
operator whose prompt those tokens are and the documents in it, and
returns the row's next-token scores from the oracle's truth
(helpers/oracle.py). The head is the identity, so a row's hidden state
is its scores over the vocabulary.
"""

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from quail.backends.quail import QuailModelExecution
from quail.backends.quail.executor.arena import KVArena
from quail.backends.quail.executor.chunk import InputStaging
from quail.backends.quail.executor.extract.vocabulary import same_word
from quail.backends.quail.executor.models.diffusion_gemma import canvas_token_ids
from quail.backends.quail.executor.readout import LetterReadout
from quail.backends.quail.executor.sae import SaeEncoder
from quail.backends.quail.prompts import join_request
from quail.physical import (
    AiClassify,
    AiExtract,
    AiFilter,
    AiJoin,
    AiMap,
    AiSaeFeatures,
    AiScore,
)

# the token that ends an answer: the tests' tokenizer has none of its own
STOP = 0
# a token the model does not choose
UNLIKELY = -100.0
# a false answer's score, above every planted AI.SCORE value
SURE = 2.0
# the share of probability a classification gives the planted label
LABEL_SHARE = 0.8
# the arena's pages and tokens per page, and the features a row keeps
PAGES, PAGE_TOKENS, KEPT_FEATURES = 1 << 14, 16, 8


def _alias(name):
    """The scan alias in a document's arena key name.

    A map's branch is keyed (name, map index) and an extraction's own
    documents ("extract", alias).
    """
    while isinstance(name, tuple):
        name = name[1] if name[0] == "extract" else name[0]
    return name


class PlantedModel:
    """A forward pass that answers each read row from an oracle's truth.

    Args:
        oracle: The Oracle.
        graph: The region's physical graph.
        gpu: The worker's loaded resources: its arena and vocabulary.
        settings: The plan's settings, with its true and false token ids.
    """

    def __init__(self, oracle, graph, gpu, settings):
        self.oracle = oracle
        self.arena = gpu.arena
        self.pipeline = gpu.pipeline
        self.spec = gpu.spec
        self.vocabulary = gpu.execution.loaded_model.vocabulary
        self.yes = min(settings["true_ids"])
        self.no = min(settings["false_ids"])
        # a letter readout's option tokens, in option order
        self.letters = gpu.letters
        self.pages = {}         # arena page -> the prefix tokens it holds
        self.kv = {}            # arena key -> the tokens its KV holds
        self.prefix_tokens = {}  # arena key -> the tokens before its questions
        self.memo = {}          # (node id, ids) -> the planted answer
        self.called = {}        # node id -> the rows the oracle scored or labeled
        self.writes = []        # (node, document, planted text), as asked
        self.by_tokens = {}     # alias -> document tokens -> document
        self.state_pos = {}     # GDN checkpoint slot -> last covered position
        canvas = getattr(gpu.pipeline, "canvas_ids", ())
        answer_row = getattr(gpu.pipeline, "canvas_answer_row", 0)
        self.canvas_prefix = tuple(canvas[:answer_row + 1]) if canvas else ()
        # node id -> each node the model answers for
        self.asking = {node.node_id: node for node in graph.nodes if isinstance(
            node, (AiFilter, AiJoin, AiClassify, AiMap, AiExtract, AiSaeFeatures,
                   AiScore))}

    # ---- reading a chunk ------------------------------------------

    def forward_chunk(self, chunk):
        """Return each read row's scores over the vocabulary."""
        ids = chunk.input_ids.tolist()
        positions = chunk.positions.tolist()
        if self.oracle.check_kv:
            self._check_chunk_meta(chunk, len(ids), positions)
        page = self.arena.page_tokens
        # a document may borrow pages a document later in the chunk writes
        for key, row0, suffix0, _ in chunk.row_spans:
            if suffix0 > row0 and self.arena.is_resident(key):
                owned = self.arena.owned_pages(key)
                for row in range(row0, suffix0):
                    held = self.pages.setdefault(owned[positions[row] // page],
                                                 [None] * page)
                    held[positions[row] % page] = ids[row]
        prompts = {}    # read row -> (its arena key, the tokens up to it)
        for span in chunk.row_spans:
            self._follow(ids, positions, *span, prompts)
        decode = chunk.decode_rows
        if decode is not None:
            # an answer's rows continue the tokens its KV holds
            first = len(ids) - len(decode)
            bounds = decode.sequence_offsets.tolist()
            for begin, end in zip(bounds, bounds[1:]):
                key = self.arena.answer_keys[int(decode.slots[begin])]
                held = self.kv[key][:int(decode.positions[begin])]
                for row in range(first + begin, first + end):
                    held = [*held, ids[row]]
                    prompts[row] = (key, held)
                self.kv[key] = held
        finals = chunk.final_indices.tolist()
        out = torch.full((len(finals), len(self.vocabulary.vocab)), UNLIKELY)
        for index, row in enumerate(finals):
            self._answer(out[index], *prompts[row])
        return out

    def _check_chunk_meta(self, chunk, num_rows, positions) -> None:
        """Verify recurrent checkpoint phases and sliding-window bounds."""
        meta = chunk.meta
        if self.arena.num_state_slots:
            phases = meta.get("gdn")
            assert phases, "a hybrid chunk has no recurrent phases"
            outputs = set()
            for phase in phases:
                rows = phase.rows.tolist()
                bounds = phase.cu_seqlens.tolist()
                reads = ([-1] * len(phase.lengths)
                         if phase.read_slots is None else [
                             self.state_pos.get(int(slot), -2)
                             for slot in phase.read_slots.tolist()])
                writes = []
                for index, (begin, end) in enumerate(zip(bounds, bounds[1:])):
                    position = reads[index]
                    assert position >= -1, "a recurrent phase reads an unwritten slot"
                    for row in rows[begin:end]:
                        assert positions[row] == position + 1, (
                            f"recurrent row at {positions[row]} follows "
                            f"state at {position}")
                        position += 1
                        if phase.output:
                            assert row not in outputs
                            outputs.add(row)
                    writes.append(position)
                if phase.write_slots is not None:
                    for slot, position in zip(phase.write_slots.tolist(), writes):
                        self.state_pos[int(slot)] = position
            assert outputs == set(range(num_rows)), "recurrent outputs omit rows"
        if (self.arena.has_sliding and chunk.attention_mode == "unified"
                and "sliding" in meta.get("unified", {})):
            unified = meta["unified"]
            cu = unified["cu_q"].tolist()
            s_used = unified["sliding"]["used"].tolist()
            for index in range(len(cu) - 1):
                count = cu[index + 1] - cu[index]
                first = positions[cu[index]]
                origin = first - (s_used[index] - count)
                lowest = max(0, first - self.arena.window + 1)
                assert lowest >= origin, (
                    f"row at {first} needs window row {lowest}; "
                    f"sliding pages start at {origin}")

    def _follow(self, ids, positions, key, row0, suffix0, end, prompts):
        """Follow one group's rows through the KV they read.

        Args:
            ids: The chunk's token ids.
            positions: Each row's position in its sequence.
            key: The group's arena key.
            row0: The group's first row, of its prefix.
            suffix0: Its first row after the prefix.
            end: The row after its last.
            prompts: Row -> (key, the tokens up to the row), filled here.
        """
        if suffix0 > row0:
            # a prefix follows the pages before it: its own, or borrowed
            start, page = positions[row0], self.arena.page_tokens
            owned = self.arena.owned_pages(key) if start else ()
            borrowed = [self.pages[owned[at // page]][at % page]
                        for at in range(start)]
            self.kv[key] = borrowed + ids[row0:suffix0]
            self.prefix_tokens[key] = len(self.kv[key])
        # a row follows the latest row before it at the position before
        # its own: the row before it in its suffix, or its trie parent
        latest = {}
        first = True
        for row in range(suffix0, end):
            at = positions[row]
            before = latest.get(at - 1)
            held = [*(self.kv[key][:at] if before is None else before), ids[row]]
            latest[at] = held
            prompts[row] = (key, held)
            last = row + 1 == end or positions[row + 1] != at + 1
            if first and last:
                # the first suffix's tokens are the ones a group may keep
                self.kv[key] = held
            first = first and not last

    # ---- answering a row ------------------------------------------

    def _answer(self, row, key, tokens) -> None:
        """Write the scores of the row whose prompt so far is tokens.

        Raises:
            KeyError: No operator of the region asks the prompt.
        """
        if not isinstance(key, tuple):
            return self._answer_set(row, tokens)
        alias, document = _alias(key[0]), int(key[1])
        after = tuple(tokens[self.prefix_tokens[key]:])
        if (self.canvas_prefix and len(after) >= len(self.canvas_prefix)
                and after[-len(self.canvas_prefix):] == self.canvas_prefix):
            after = after[:-len(self.canvas_prefix)]
        frame = answered = False
        # a score with a filter's prompt reads the same row; the score writes last
        for node in sorted(self.asking.values(),
                           key=lambda node: isinstance(node, AiScore)):
            if not node.document_aliases or alias != node.document_aliases[0]:
                continue
            if answered and not isinstance(node, AiScore):
                continue
            head = self._head(node)
            if after[:len(head)] == head and self._asked(
                    row, node, document, after[len(head):]):
                answered = True
            frame = frame or head[:len(after)] == after
        if answered:
            return None
        if not frame:
            raise KeyError(f"no operator of {alias!r} asks {self._text(after)!r}")
        # a frame's own row: nothing reads it
        return None

    def _answer_set(self, row, tokens) -> None:
        """Answer one slot row of a set-attention pass (whole_sequences)."""
        seq = tuple(tokens)
        for node in sorted(self.asking.values(),
                           key=lambda node: isinstance(node, AiScore)):
            if not node.document_aliases:
                continue
            alias = node.document_aliases[0]
            if isinstance(node, AiFilter):
                cut = node.state_tail_tokens
                q_tokens = tuple(node.question_token_ids[cut:])
                head = tuple(node.document_head)
                tail = tuple(node.question_token_ids[:cut])
            elif isinstance(node, (AiClassify, AiScore)):
                spec = node.spec
                if isinstance(node, AiClassify) and spec.partner is not None:
                    continue
                cut = spec.state_tail_tokens
                q_tokens = tuple(spec.prompt_token_parts[1][cut:])
                head = tuple(spec.prompt_token_parts[0])
                tail = tuple(spec.prompt_token_parts[1][:cut])
            else:
                continue
            if not q_tokens or seq[-len(q_tokens):] != q_tokens:
                continue
            by_tokens = self.by_tokens.get(alias)
            if by_tokens is None:
                by_tokens = self.by_tokens[alias] = {}
                for doc_id, found in enumerate(self.oracle.documents[alias]):
                    by_tokens.setdefault(tuple(int(t) for t in found), doc_id)
            if seq[:len(head)] != head:
                continue
            body = seq[len(head):]
            document = None
            for length in sorted({len(found) for found in by_tokens}, reverse=True):
                if length <= len(body):
                    found = by_tokens.get(body[:length])
                    if found is not None and body[length:length + len(tail)] == tail:
                        document = found
                        break
            if document is None:
                continue
            if isinstance(node, AiFilter):
                self._bit(row, self._planted(
                    node, (document,),
                    lambda n=node, d=document: self.oracle._filter_answer(n, d)))
            elif isinstance(node, AiScore):
                score = self._planted(
                    node, (document,),
                    lambda n=node, d=document: self.oracle.score(n.spec, (d,)))
                temp = self.spec.answer_temperature
                row[self.yes] = temp * math.log(max(min(score, 1.0 - 1e-6), 1e-6))
                row[self.no] = temp * math.log(
                    max(min(1.0 - score, 1.0 - 1e-6), 1e-6))
            elif isinstance(node, AiClassify):
                self._label(row, node, (document,), ())
            return None
        raise KeyError(f"no set-attention operator asks {self._text(seq[-40:])!r}")

    @staticmethod
    def _head(node) -> tuple:
        """The tokens a node's prompt has straight after its document."""
        if isinstance(node, AiFilter):
            return tuple(node.question_token_ids)
        if isinstance(node, AiJoin):
            return tuple(join_request(node)["frame"])
        if isinstance(node, AiClassify) and node.spec.partner is not None:
            note, partner_label = node.spec.join_layout
            return (*note, *partner_label)
        return tuple(node.spec.prompt_token_parts[1])

    def _asked(self, row, node, document, rest) -> bool:
        """Answer a node's prompt about a document; False if rest is not its.

        Args:
            row: The row's scores, written here.
            node: The node whose prompt starts the tokens after the document.
            document: The document.
            rest: The prompt's tokens after ``_head(node)``.
        """
        oracle, spec = self.oracle, getattr(node, "spec", None)
        if isinstance(node, AiFilter):
            if rest:
                return False
            self._bit(row, self._planted(
                node, (document,), lambda: oracle._filter_answer(node, document)))
        elif isinstance(node, AiJoin):
            request = join_request(node)
            partners = self._documents(
                rest, [(alias, request["labels"][alias]) for alias in node.partners],
                tuple(request["tail"]))
            if partners is None:
                return False
            self._bit(row, self._planted(
                node, (document, *partners),
                lambda: oracle._join_answer(node, document, partners)))
        elif isinstance(node, AiScore):
            partners = self._documents(
                rest, [(alias, ()) for alias in spec.aliases[1:]],
                tuple(spec.prompt_token_parts[-1]) if spec.aliases[1:] else ())
            if partners is None:
                return False
            ids = (document, *partners)
            score = self._planted(node, ids, lambda: oracle.score(spec, ids))
            if self.letters:
                # the readout takes the sigmoid of yes's score over no's
                row[self.letters[0]] = math.log(score / (1 - score))
                row[self.letters[1]] = 0.0
            else:
                row[self.yes] = score
        elif isinstance(node, AiClassify) and spec.partner is not None:
            partners = self._documents(rest, [(spec.partner, ())],
                                       tuple(spec.prompt_token_parts[1]))
            if partners is None:
                return False
            self._label(row, node, (document, *partners), ())
        elif isinstance(node, AiClassify):
            if (self.spec.answer_canvas is not None
                    and spec.scoring == "letters"
                    and len(rest) <= self.spec.answer_canvas.rows):
                rest = ()
            self._label(row, node, (document,), rest)
        elif isinstance(node, AiSaeFeatures):
            if rest:
                return False
            # the SAE reads the row itself: each feature's strength
            row[:] = 0.0
            for found in self._planted(node, (document,), lambda:
                                       oracle.feature_list(spec, document)):
                row[int(found["feature"])] = float(found["strength"])
        elif isinstance(node, AiMap):
            text = self._planted(node, (document,), lambda:
                                 oracle.written(spec, document))
            self._next(row, self.vocabulary.tokenizer(text), rest)
        else:
            self._next(row, self._copied(node, document), rest)
        return True

    def _planted(self, node, ids, ask):
        """The oracle's answer about a node's row, asked once."""
        key = (node.node_id, ids)
        if key not in self.memo:
            if isinstance(node, (AiScore, AiClassify)):
                if node.node_id not in self.called:
                    self.called[node.node_id] = []
                    self.oracle.calls.append(
                        (node.spec.name, self.called[node.node_id]))
                self.called[node.node_id].append(list(ids))
            self.memo[key] = ask()
            if isinstance(node, (AiMap, AiExtract)):
                self.writes.append((node, ids[0], self.memo[key]))
        return self.memo[key]

    def _documents(self, tokens, slots, tail):
        """The documents a prompt names after its anchor, or None.

        Args:
            tokens: The prompt's tokens after its frame.
            slots: Per document, its alias and the label before it.
            tail: The tokens after the last document.
        """
        if not slots:
            return () if tuple(tokens) == tail else None
        (alias, label), rest = slots[0], slots[1:]
        if tuple(tokens[:len(label)]) != tuple(label):
            return None
        tokens = tokens[len(label):]
        by_tokens = self.by_tokens.get(alias)
        if by_tokens is None:
            by_tokens = self.by_tokens[alias] = {}
            for document, found in enumerate(self.oracle.documents[alias]):
                by_tokens.setdefault(tuple(int(token) for token in found), document)
        for length in sorted({len(found) for found in by_tokens}, reverse=True):
            document = by_tokens.get(tuple(tokens[:length]))
            if document is None or length > len(tokens):
                continue
            later = self._documents(tokens[length:], rest, tail)
            if later is not None:
                return (document, *later)
        return None

    def _bit(self, row, answer) -> None:
        if self.letters:
            # a filter lists yes under the first letter and no under the second
            row[self.letters[0 if answer else 1]] = 0.0
            return
        row[self.yes if answer else self.no] = 0.0 if answer else SURE

    def _label(self, row, node, ids, path) -> None:
        """Write the planted label's next token after the path so far.

        The label's token has LABEL_SHARE of the probability and the
        other labels' tokens share the rest.

        Raises:
            ValueError: The planted label is not one of the labels.
        """
        spec = node.spec
        label = self._planted(node, ids, lambda: self.oracle.label(spec, ids))
        if label not in spec.labels:
            # the executor's readout always chooses one of the labels
            raise ValueError(f"{spec.name!r} has no label {label!r}; the model "
                             f"answers one of {list(spec.labels)}")
        if self.letters and not spec.label_token_ids:
            row[self.letters[spec.labels.index(label)]] = 0.0
            return
        label_ids = [tuple(found) for found in spec.label_token_ids]
        path = tuple(path)
        wanted = label_ids[spec.labels.index(label)]
        children = {found[len(path)] for found in label_ids
                    if len(found) > len(path) and found[:len(path)] == path}
        if len(wanted) > len(path) and wanted[:len(path)] == path:
            others = children - {wanted[len(path)]}
            row[wanted[len(path)]] = math.log(LABEL_SHARE if others else 1.0)
            for token in others:
                row[token] = math.log((1 - LABEL_SHARE) / len(others))
        elif wanted != path:
            # a path the label does not take: any of its tokens
            for token in children:
                row[token] = -math.log(len(children))

    def _next(self, row, answer, written) -> None:
        """Write the answer's next token, or the stop once it is written."""
        words, fed = self._words(answer), self._words(written)
        on_answer = fed == words[:len(fed)] and len(fed) < len(words)
        row[answer[len(fed)] if on_answer else STOP] = 0.0

    def _text(self, tokens) -> str:
        """The text of token ids, for an error message."""
        return self.vocabulary.tokenizer.decode([int(token) for token in tokens])

    def _words(self, tokens) -> list:
        """Each token's word, as the decoder matches a copied token."""
        vocab = self.vocabulary.vocab
        return [same_word(vocab[int(token)]) or int(token) for token in tokens]

    def _copied(self, node, document) -> list:
        """The tokens of the text the model answers an extraction with.

        The model says the planted text, as its document spells it when
        the document holds it; the executor's decoder decides what of
        it is an answer.
        """
        spec = node.spec
        text = self._planted(node, (document,), lambda:
                             self.oracle.extracted(spec, document))
        if not text:
            return []
        source = self.oracle._texts([spec.alias], [document])[0]
        start = source.find(text)
        # a word after a space is one token with its space
        spaced = start > 0 and source[start - 1] == " "
        return self.vocabulary.tokenizer((" " if spaced else "") + text)


class _HostTensor(torch.Tensor):
    """A host tensor that is its own pinned copy and its own copy on the GPU."""

    def pin_memory(self):
        return self

    def to(self, *args, **options):
        options.pop("non_blocking", None)
        args = tuple(found for found in args if found != "cuda")
        return super().to(*args, **options) if args or options else self


def host_torch():
    """CPU torch for the executor: the host stands for the GPU too."""
    def event(**options):
        return SimpleNamespace(record=lambda: None, query=lambda: True,
                               synchronize=lambda: None,
                               elapsed_time=lambda other: 2.0)

    def on_host(make):
        def made(*args, pin_memory=False, device=None, **options):
            return make(*args, **options).as_subclass(_HostTensor)
        return made

    host = SimpleNamespace(**{name: getattr(torch, name) for name in dir(torch)
                              if not name.startswith("_")})
    host.cuda = SimpleNamespace(
        Event=event, synchronize=lambda: None, max_memory_allocated=lambda: 0,
        reset_peak_memory_stats=lambda: None)
    for name in ("empty", "tensor", "as_tensor", "from_numpy"):
        setattr(host, name, on_host(getattr(torch, name)))
    return host


class HostStaging(InputStaging):
    """Chunk input buffers that stay on the host."""

    def host(self, name, count, dtype):
        self.buffers[name] = self.torch.empty(count, dtype=dtype)
        return self.buffers[name]

    def upload(self, name, count):
        return self.buffers[name][:count]


class StoppingTokenizer:
    """The tests' tokenizer with a token that ends an answer."""

    stop_ids = [STOP]
    eos_token_id = STOP

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def __len__(self):
        return len(self.tokenizer)

    def __call__(self, text):
        return self.tokenizer(text)


# loaded resources no worker is using, by what they were loaded for
_IDLE = {}


def load(spec, device, gpu_index, gpus, *, arena_pages=None,
         sliding_pages=None, state_slots=None):
    """Bind a production model execution to a CPU arena and an identity head.

    A worker that ends puts what it loaded in ``idle`` for the next one.

    Args:
        spec: The model's spec.
        device: The GPUs' device spec.
        gpu_index: Which of the run's GPUs the worker stands for.
        gpus: How many GPUs the run has.
        arena_pages: Override full-attention KV pool pages for memory pressure.
        sliding_pages: Override sliding-window KV pool pages.
        state_slots: Override recurrent checkpoint slots for hybrid models.

    Returns:
        The worker's torch, arena, pipeline, and execution.
    """
    from helpers.fakes import fake_pipeline
    from helpers.sessions import encoder

    key = (spec, device, gpu_index, gpus,
           arena_pages, sliding_pages, state_slots)
    idle = _IDLE.setdefault(key, [])
    try:
        return idle.pop()
    except IndexError:
        pass
    tokenizer = StoppingTokenizer(encoder())
    pages = arena_pages or PAGES
    arena_kwargs = {}
    if spec.sliding_window:
        arena_kwargs.update(
            num_layers=2,
            layer_kv=[(1, 1), (1, 1)],
            sliding_layers=(1,),
            sliding_window=spec.sliding_window,
            num_sliding_pages=sliding_pages or pages,
        )
    else:
        arena_kwargs["num_layers"] = 1
    if spec.state_layers:
        arena_kwargs.update(
            num_state_slots=state_slots or 256,
            gdn_state_shape=(1, 1, 1, 1),
            conv_state_shape=(1, 1, 1),
        )
    arena = KVArena(num_pages=pages, page_tokens=PAGE_TOKENS,
                    num_kv_heads=1, d_head=1, dtype=torch.float32,
                    device="cpu", **arena_kwargs)
    pipeline_kwargs = {"spec": spec}
    if spec.state_layers:
        pipeline_kwargs["tree_attention"] = False
    if spec.vision_tower and spec.role != "decision" and not spec.checkpoint_layers:
        pipeline_kwargs["images"] = None
    if spec.audio_tower and spec.role != "decision" and not spec.checkpoint_layers:
        pipeline_kwargs["audio"] = None
    if spec.attention_mask == "set":
        pipeline_kwargs["whole_sequences"] = True
    if spec.arch in ("diffusion_gemma", "gemma4", "qwen3_omni"):
        pipeline_kwargs["needs_pages"] = True
        pipeline_kwargs["tree_attention"] = False
        if spec.canvas_tokens:
            pipeline_kwargs["canvas_ids"] = canvas_token_ids(
                len(tokenizer), spec.canvas_tokens)
            pipeline_kwargs["canvas_answer_row"] = spec.canvas_answer_row
    pipeline = fake_pipeline(**pipeline_kwargs)
    execution = QuailModelExecution(SimpleNamespace(
        model=spec, device=device, gpu_index=gpu_index, gpus=gpus))
    head = torch.eye(len(tokenizer))
    letters, decision_head = (), None
    if spec.readout == "slot_lm":
        from quail.physical.lowering import code_letters

        # the tests' tokenizer keeps 30 one-token codes
        letters = tuple(
            tokenizer(letter)[0] for letter in code_letters(
                26, encoder(), spec.turn_suffix))
        decision_head = LetterReadout(F, head[list(letters)])
    execution.bind_loaded_model(
        model=SimpleNamespace(quail_full_head=head), arena=arena,
        pipeline=pipeline, tokenizer=tokenizer, decision_head=decision_head)
    loaded = execution.loaded_model
    host = host_torch()
    loaded.input_staging = HostStaging(host)
    loaded.sae = SaeEncoder(host, F, head.to(torch.bfloat16),
                            torch.zeros(len(tokenizer)), KEPT_FEATURES)
    return SimpleNamespace(torch=host, arena=arena, pipeline=pipeline,
                           execution=execution, spec=spec, idle=idle,
                           letters=letters)
