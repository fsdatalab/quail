"""Readouts: what an operator takes from the final hidden states.

The forward pass returns the final-normed hidden state of each answer
row. A readout scores it against the retained answer rows of the
output head and turns the scores into what the operator needs: a
TRUE/FALSE bit for AI_FILTER and AI_JOIN, a yes-against-no sigmoid
for AI.SCORE. A decision model has no answer rows; its own head
scores the rows that end its no and yes options against the prompt's
last row. Each readout copies its result off the GPU without
stalling the stream; result() waits on that copy.
"""

import math
from pathlib import Path

import numpy as np

from quail.backends.quail.executor.model_loading import answer_weights
from quail.common.budgets import READOUT_BLOCK_ROWS

HEAD_TENSORS = ("lm_head.weight", "model.language_model.embed_tokens.weight")


class AnswerRows:
    """The retained output rows for one query's two answer classes.

    Args:
        torch: The torch module.
        F: torch.nn.functional.
        model: The loaded model holding the retained answer rows.
        true_ids: Token ids of the first class (TRUE, or yes).
        false_ids: Token ids of the second class (FALSE, or no).
    """

    def __init__(self, torch, F, model, true_ids, false_ids):
        self.F = F
        self.allowed = sorted(set(true_ids) | set(false_ids))
        self.weights = answer_weights(model, self.allowed)
        self.true_cols = torch.tensor(
            [i for i, t in enumerate(self.allowed) if t in set(true_ids)],
            device="cuda")
        self.false_cols = torch.tensor(
            [i for i, t in enumerate(self.allowed) if t in set(false_ids)],
            device="cuda")

    def logits(self, normed):
        """Per row, the best logit of each class over its spellings."""
        scores = self.F.linear(normed, self.weights)
        return (scores.index_select(1, self.true_cols).amax(dim=1),
                scores.index_select(1, self.false_cols).amax(dim=1))

    def __call__(self, normed):
        """TRUE/FALSE bits read synchronously, for tests and probes."""
        t, f = self.logits(normed)
        return (t > f).int().cpu().tolist()


class AsyncAnswers:
    """Non-blocking TRUE/FALSE readout for AI_FILTER and AI_JOIN.

    submit() returns an event and pinned host buffer; result() waits on
    the event and reads the answers without stalling the GPU stream.
    """

    dtype = None
    trailing_rows = 1
    normalize = False

    def __init__(self, torch, rows):
        self.torch = torch
        self.rows = rows
        self.available = []

    def submit(self, normed):
        torch = self.torch
        t, f = self.rows.logits(normed)
        bits = (t > f).to(torch.uint8)
        count = bits.shape[0]
        host = self.available.pop() if self.available else None
        if host is None or host.shape[0] < count:
            host = torch.empty(max(count, 64), dtype=torch.uint8,
                               pin_memory=bits.is_cuda)
        host[:count].copy_(bits, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        return event, host, count

    def result(self, handle):
        event, host, count = handle
        event.synchronize()
        values = [int(b) for b in host[:count].tolist()]
        self.available.append(host)
        return values


def answer_rows(rows_per_answer) -> tuple[np.ndarray, np.ndarray]:
    """Return each read row's answer and its row within that answer.

    Args:
        rows_per_answer: The rows each answer reads, in order.

    Returns:
        (answer index, row index), one entry per read row.
    """
    counts = np.asarray(rows_per_answer, dtype=np.int64)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    return (np.repeat(np.arange(len(counts)), counts),
            np.arange(int(counts.sum())) - starts)


class _HostReadout:
    """Copy readout tensors asynchronously using reusable pinned buffers."""

    trailing_rows = 1
    normalize = False

    def __init__(self, torch):
        self.torch = torch
        self.available = []

    def _copy(self, values):
        host = self.available.pop() if self.available else None
        if host is None or host.shape[0] < values.shape[0]:
            host = self.torch.empty(values.shape, dtype=values.dtype, pin_memory=True)
        host[:values.shape[0]].copy_(values, non_blocking=True)
        event = self.torch.cuda.Event()
        event.record()
        return event, host, values.shape[0]

    def result(self, handle, *, copy=True):
        """Read completed values; an uncopied view expires when its buffer is reused."""
        event, host, count = handle
        event.synchronize()
        values = host[:count].numpy()
        if copy:
            values = values.copy()
        self.available.append(host)
        return values


class AsyncLabelLogprobs(_HostReadout):
    """Asynchronous readout of selected tokens' log probabilities or logits.

    With normalize=True, each token's log probability is normalized over
    the full vocabulary at temperature 1. Computation uses blocks of rows
    to bound memory usage. With normalize=False, only the selected output
    head rows are evaluated and the results are unnormalized logits.

    Args:
        torch: Torch module.
        F: Torch functional module.
        head: Full output head with shape (vocabulary, hidden size).
        targets: Token IDs to return, in column order.
        rows: Maximum rows per answer. Unused rows are filled with NaN.
        normalize: Whether to normalize against the full vocabulary.
    """

    BLOCK_ROWS = READOUT_BLOCK_ROWS

    def __init__(self, torch, F, head, targets, rows=1, normalize=True):
        super().__init__(torch)
        self.F = F
        self.head = head
        self.targets = torch.tensor(list(targets), device=head.device,
                                    dtype=torch.long)
        self.rows = rows
        self.normalize = normalize
        self.head_rows = None if normalize else head.index_select(
            0, self.targets)
        self.dtype = np.dtype((np.float32, (rows, len(targets)) if rows > 1
                               else (len(targets),)))

    def logprobs(self, normed):
        """Compute selected token values from normalized hidden states.

        Args:
            normed: Hidden states with shape (rows, hidden size).

        Returns:
            A float32 device tensor with shape (rows, targets). Values are
            full-vocabulary log probabilities when normalize is enabled and
            unnormalized logits otherwise.
        """
        torch = self.torch
        if not self.normalize:
            return self.F.linear(normed.to(self.head.dtype),
                                 self.head_rows).float()
        out = torch.empty((normed.shape[0], len(self.targets)),
                          dtype=torch.float32, device=normed.device)
        for start in range(0, normed.shape[0], self.BLOCK_ROWS):
            block = normed[start:start + self.BLOCK_ROWS]
            logits = self.F.linear(block.to(self.head.dtype), self.head).float()
            norm = torch.logsumexp(logits, dim=1, keepdim=True)
            out[start:start + block.shape[0]] = (
                logits.index_select(1, self.targets) - norm)
        return out

    def submit(self, normed, rows_per_answer=None):
        torch = self.torch
        values = self.logprobs(normed)
        if self.rows > 1:
            if rows_per_answer is None:
                rows_per_answer = [1] * values.shape[0]
            if max(rows_per_answer) > self.rows:
                raise ValueError(
                    f"a suffix has {max(rows_per_answer)} rows to read; "
                    f"the readout holds {self.rows}")
            answers = torch.full((len(rows_per_answer), self.rows,
                                  values.shape[1]), float("nan"),
                                 dtype=torch.float32, device=values.device)
            answer_index, row_index = (
                torch.from_numpy(index).pin_memory().to(
                    values.device, non_blocking=True)
                for index in answer_rows(rows_per_answer))
            answers[answer_index, row_index] = values
            values = answers
        elif rows_per_answer is not None and any(
                n != 1 for n in rows_per_answer):
            raise ValueError("this readout holds one row per answer")
        return self._copy(values)


class AsyncTopLogprobs(_HostReadout):
    """Asynchronous readout of each row's likeliest tokens' log probabilities.

    A row's values are the log probabilities of the extra tokens, then
    the ids of its k likeliest tokens, then their log probabilities,
    all normalized over the full vocabulary at temperature 1. A token
    outside the k likeliest has no value: the reader treats it as
    impossible.

    Args:
        torch: Torch module.
        F: Torch functional module.
        head: Full output head with shape (vocabulary, hidden size).
        gpus: How many likeliest tokens each row returns.
        extras: Token ids whose log probability every row returns. An
            entry that is a tuple of ids returns one value, the log
            probability of any of them.
        ragged: Whether answers have several rows each: submit then
            takes rows_per_answer and result returns one (rows, width)
            array per answer, in an object array.
    """

    BLOCK_ROWS = AsyncLabelLogprobs.BLOCK_ROWS

    def __init__(self, torch, F, head, k, extras, ragged=False):
        super().__init__(torch)
        self.F = F
        self.head = head
        self.k = k
        ids, self.groups = [], []
        for extra in extras:
            members = list(extra) if isinstance(extra, tuple) else [extra]
            self.groups.append(slice(len(ids), len(ids) + len(members)))
            ids.extend(members)
        self.extras = torch.tensor(
            ids, dtype=torch.long, pin_memory=head.is_cuda
        ).to(head.device, non_blocking=True)
        self.width = len(extras) + 2 * k
        self.ragged = ragged
        self.dtype = (np.dtype(object) if ragged
                      else np.dtype((np.float32, (self.width,))))

    def values(self, normed):
        """Compute each row's values from normalized hidden states."""
        torch = self.torch
        out = torch.empty((normed.shape[0], self.width), dtype=torch.float32,
                          device=normed.device)
        for start in range(0, normed.shape[0], self.BLOCK_ROWS):
            block = normed[start:start + self.BLOCK_ROWS]
            logits = self.F.linear(block.to(self.head.dtype), self.head)
            out[start:start + block.shape[0]] = self.from_logits(logits)
        return out

    def from_logits(self, logits):
        """Return compact top-token values from a full-vocabulary projection."""
        torch = self.torch
        logits = logits.float()
        logits = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        picked = logits.index_select(1, self.extras)
        extras = [torch.logsumexp(picked[:, group], dim=1)[:, None]
                  for group in self.groups]
        top, ids = torch.topk(logits, self.k, dim=1)
        return torch.cat([*extras, ids.float(), top], dim=1)

    def submit(self, normed, rows_per_answer=None):
        return (*self._copy(self.values(normed)), rows_per_answer)

    def result(self, handle):
        *transfer, rows_per_answer = handle
        values = super().result(transfer)
        return split_rows(values, rows_per_answer) if self.ragged else values


def split_rows(values, rows_per_answer):
    """Split stacked answer rows into one array per answer, in an object array."""
    if rows_per_answer is None:
        rows_per_answer = [1] * len(values)
    out = np.empty(len(rows_per_answer), dtype=object)
    row = 0
    for index, count in enumerate(rows_per_answer):
        out[index] = values[row:row + count]
        row += count
    return out


class AsyncScores(_HostReadout):
    """Non-blocking yes-against-no sigmoid readout for AI.SCORE.

    Args:
        torch: The torch module.
        rows: The AnswerRows of the query's yes and no tokens.
        temperature: Divides the yes-against-no margin before the sigmoid.
    """

    dtype = np.float32

    def __init__(self, torch, rows, temperature=1.0):
        super().__init__(torch)
        self.rows = rows
        self.weights = rows.weights.float()
        self.temperature = temperature

    def submit(self, normed):
        torch, rows = self.torch, self.rows
        logits = rows.F.linear(normed.float(), self.weights)
        yes = logits.index_select(1, rows.true_cols).amax(dim=1)
        no = logits.index_select(1, rows.false_cols).amax(dim=1)
        return self._copy(torch.sigmoid((yes - no) / self.temperature))

    def result(self, handle):
        return super().result(handle, copy=False)


class _SlotReadout(_HostReadout):
    """A set-attention pass's readout, whose answer is one row per question.

    The result is an object array holding each answer's rows in order.
    """

    dtype = np.dtype(object)

    def result(self, handle):
        *transfer, rows_per_answer = handle
        return split_rows(super().result(transfer), rows_per_answer)


class AsyncSlotMargins(_SlotReadout):
    """Each read row's best true logit minus its best false logit, per answer.

    Args:
        torch: The torch module.
        rows: The AnswerRows of the query's true and false tokens.
    """

    def __init__(self, torch, rows):
        super().__init__(torch)
        self.rows = rows
        self.weights = rows.weights.float()

    def submit(self, normed, rows_per_answer=None):
        rows = self.rows
        logits = rows.F.linear(normed.float(), self.weights)
        margins = (logits.index_select(1, rows.true_cols).amax(dim=1)
                   - logits.index_select(1, rows.false_cols).amax(dim=1))
        return (*self._copy(margins), rows_per_answer)


def pointer_spans(torch, F, rows, queries, firsts, states, span_tokens):
    """Every read's span in a chunk, computed together.

    A read has a start and an end slot. Each slot scores its answer's
    document rows by dot product over the square root of the width; the
    first document row stands for nothing. A read is found when its
    start's probability off the first row is at least one half; its span
    is then the likeliest start and end at most span_tokens rows apart.

    Args:
        torch: The torch module.
        F: torch.nn.functional.
        rows: (read rows, width) float32 rows of the chunk's answers.
        queries: (reads * 2, width) the slot rows, start then end, read by read.
        firsts: Per read, its answer's first row in rows.
        states: Per read, its answer's document rows.
        span_tokens: The longest span, in rows.

    Returns:
        (reads, 3): each read's first and last document row, (0, 0) for
        nothing, and its raw P(found).
    """
    widest = int(states.max())
    device = rows.device

    def tensor(array):
        return torch.from_numpy(np.ascontiguousarray(array)).to(device)

    scores = queries @ rows.T / math.sqrt(rows.shape[-1])
    valid = np.arange(widest)[None, :] < states[:, None]
    columns = np.where(valid, firsts[:, None] + np.arange(widest), 0)
    logits = scores.gather(1, tensor(np.repeat(columns, 2, axis=0)))
    logits = logits.masked_fill(~tensor(np.repeat(valid, 2, axis=0)), -math.inf)
    start, end = logits.log_softmax(-1).view(-1, 2, widest).unbind(1)
    found = -torch.expm1(start[:, 0])
    if widest == 1:
        return torch.cat((torch.zeros_like(start).repeat(1, 2), found[:, None]), -1)
    cap = min(span_tokens, widest - 1)
    windows, indices = F.max_pool1d(
        F.pad(end[:, None, 1:], (0, cap - 1), value=-math.inf),
        cap, stride=1, return_indices=True)
    index = (start[:, 1:] + windows[:, 0]).argmax(-1)
    last = indices[:, 0].gather(1, index[:, None])[:, 0] + 1
    at = torch.stack((index + 1, last), -1).float()
    nothing = (found < 0.5) | tensor(states == 1)
    at = torch.where(nothing[:, None], torch.zeros_like(at), at)
    return torch.cat((at, found[:, None]), -1)


class AsyncPassReadout(_SlotReadout):
    """A set-attention pass's answers to questions of any kind, per document.

    An answer's rows are, when the pass holds a read, its document rows,
    then its slot rows in question order. A code slot (a yes/no or an
    option-code question's last row) is projected through the output
    head's rows for the targets. A read's start and end slots point at
    the document rows (pointer_spans). Each answer's result is one row:
    the code slots' target logits, then each read's first row, last row,
    and raw P(found).

    Args:
        torch: The torch module.
        F: torch.nn.functional.
        head: The model's full output head.
        targets: The token ids the code slots are read for, in column order.
        slot_kinds: Per slot row of an answer, "code", "start", or "end";
            None reads every row as a code slot, answers of any number
            of rows, each answer's result its rows' target logits.
        span_tokens: The longest span a read returns, in rows.
    """

    def __init__(self, torch, F, head, targets, slot_kinds, span_tokens=0):
        super().__init__(torch)
        self.F = F
        self.weights = head.index_select(0, torch.tensor(
            list(targets), device=head.device)).float()
        self.ragged = slot_kinds is None
        kinds = np.asarray(() if slot_kinds is None else slot_kinds)
        self.slots = len(kinds)
        self.code = np.flatnonzero(kinds == "code")
        self.read = np.flatnonzero((kinds == "start") | (kinds == "end"))
        self.span_tokens = span_tokens

    def submit(self, normed, rows_per_answer=None):
        torch = self.torch
        rows = normed.float()
        if self.ragged:
            return (*self._copy(rows @ self.weights.T), rows_per_answer)
        counts = np.asarray(rows_per_answer, dtype=np.int64)
        firsts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        states = counts - self.slots
        slot_rows = (firsts + states)[:, None] + np.arange(self.slots)

        def take(columns):
            index = np.ascontiguousarray(slot_rows[:, columns].reshape(-1))
            return rows.index_select(0, torch.from_numpy(index).to(rows.device))

        answers = len(counts)
        parts = []
        if len(self.code):
            parts.append((take(self.code) @ self.weights.T).view(answers, -1))
        if len(self.read):
            reads = len(self.read) // 2
            spans = pointer_spans(
                torch, self.F, rows, take(self.read), np.repeat(firsts, reads),
                np.repeat(states, reads), self.span_tokens)
            parts.append(spans.view(answers, -1))
        return (*self._copy(torch.cat(parts, -1)), None)


class DecisionHead:
    """The option-scoring head of a Decision 2.0 checkpoint, in fp32.

    Each option's row and the prompt's last row pass through their own
    LayerNorm; an option's score is a bilinear term plus a GELU MLP
    term over the two.

    Args:
        torch: The torch module.
        F: torch.nn.functional.
        weights: The tensors of decision_head.safetensors by name.

    Raises:
        ValueError: The weights are not exactly TENSORS.
    """

    TENSORS = frozenset((
        "candidate_norm.weight", "candidate_norm.bias", "query_norm.weight",
        "query_norm.bias", "key.weight", "query.weight", "candidate_mlp.weight",
        "candidate_mlp.bias", "query_mlp.weight", "scalar.weight"))

    def __init__(self, torch, F, weights):
        if missing := self.TENSORS - weights.keys():
            raise ValueError(f"the decision head is missing {sorted(missing)}")
        if unknown := weights.keys() - self.TENSORS:
            raise ValueError(f"the decision head does not use {sorted(unknown)}")
        self.torch = torch
        self.F = F
        self.w = {name: t.float() for name, t in weights.items()}
        self.head_dim = self.w["key.weight"].shape[0]

    @classmethod
    def load(cls, torch, F, path, device="cuda"):
        """Load decision_head.safetensors from a Decision 2.0 package."""
        from safetensors.torch import load_file

        return cls(torch, F, load_file(
            str(Path(path) / "decision_head.safetensors"),
            device=device))

    def scores(self, options, last):
        """Per prompt, one score per option.

        Args:
            options: (prompts, options, hidden) rows that end each option.
            last: (prompts, hidden) last rows of the prompts.

        Returns:
            (prompts, options) float32 scores.
        """
        F, w = self.F, self.w
        hidden = options.shape[-1]
        option = F.layer_norm(options.float(), (hidden,),
                              w["candidate_norm.weight"], w["candidate_norm.bias"])
        query = F.layer_norm(last.float(), (hidden,),
                             w["query_norm.weight"], w["query_norm.bias"])
        bilinear = (F.linear(option, w["key.weight"])
                    * F.linear(query, w["query.weight"])[:, None, :]).sum(-1)
        mlp = F.linear(
            F.gelu(F.linear(option, w["candidate_mlp.weight"],
                            w["candidate_mlp.bias"])
                   + F.linear(query, w["query_mlp.weight"])[:, None, :]),
            w["scalar.weight"]).squeeze(-1)
        return bilinear / math.sqrt(self.head_dim) + mlp


class DeciderReadout:
    """Read answer codes from the marker row using the checkpoint temperature."""

    def __init__(self, F, path):
        import json

        from safetensors.torch import load_file

        path = Path(path)
        config = json.loads((path / "decision_config.json").read_text())
        rows = load_file(str(path / "readout.safetensors"), device="cuda")
        self.weight = rows["weight"].bfloat16()
        self.temperature = config["temperature"]
        self.F = F

    def logits(self, last, count):
        if count > len(self.weight):
            raise ValueError(f"Decider supports at most {len(self.weight)} choices")
        return self.F.linear(last, self.weight[:count]).float() / self.temperature

    def scores(self, options, last):
        return self.logits(last, options.shape[1])


class LetterReadout:
    """The slot_lm readout of mammoth-1 and elephant-1, in fp32.

    Every option is scored at the prompt's last row: option i's score is
    the last row times the output head's row of option i's letter. The
    readout implements the DecisionHead interface, so decision readouts
    read every option at offset 0.

    Args:
        F: torch.nn.functional.
        weight: The (letters, hidden) rows of the output head.
        softcap: The cap c of a model that reads tanh(x / c) * c of
            its logits, as Gemma 4 does; 0 reads the logits.
    """

    def __init__(self, F, weight, softcap=0.0):
        self.F = F
        self.weight = weight.float()
        self.softcap = softcap

    @classmethod
    def load(cls, torch, F, path, letters=None, *, turn_suffix="",
             device="cuda"):
        """Read the output head's rows of the option letters.

        Args:
            torch: The torch module.
            F: torch.nn.functional.
            path: The checkpoint directory, with tokenizer.json and
                either a safetensors index naming the output head's
                shard or one model.safetensors holding it. A checkpoint
                with a tied head stores the embedding table alone. Its
                config.json names the logit cap, final_logit_softcapping.
            letters: The option letters in option order, or None to
                select MAX_LETTERS codes with code_letters.
            turn_suffix: The assistant turn opener code_letters checks.
            device: Where the readout lives.
        """
        import json

        from safetensors import safe_open
        from tokenizers import Tokenizer

        from quail.physical.lowering import MAX_LETTERS, code_letters

        path = Path(path)
        tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))

        def encode(text):
            return tokenizer.encode(text, add_special_tokens=False).ids

        if letters is None:
            letters = code_letters(MAX_LETTERS, encode, turn_suffix)
        ids = [encode(letter) for letter in letters]
        assert all(len(token) == 1 for token in ids)
        index_path = path / "model.safetensors.index.json"
        shards = (json.loads(index_path.read_text())["weight_map"]
                  if index_path.exists() else {})
        shard = next((shards[name] for name in HEAD_TENSORS if name in shards),
                     "model.safetensors")
        with safe_open(str(path / shard), framework="pt") as tensors:
            head = tensors.get_slice(next(
                name for name in HEAD_TENSORS if name in tensors.keys()))
            rows = torch.cat([head[token:token + 1] for (token,) in ids])
        config_path = path / "config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        softcap = config.get("text_config", config).get("final_logit_softcapping")
        return cls(F, rows.to(device), softcap or 0.0)

    def reordered(self, order):
        """Return a LetterReadout with rows taken in the given order."""
        return type(self)(self.F, self.weight[list(order)], self.softcap)

    def logits(self, last, count):
        """Per prompt, one float32 score for each of the first count options."""
        scores = self.F.linear(last.float(), self.weight[:count])
        if self.softcap:
            return (scores / self.softcap).tanh() * self.softcap
        return scores

    def scores(self, options, last):
        """Per prompt, one score per option.

        Args:
            options: (prompts, options, hidden) rows; only their count is read.
            last: (prompts, hidden) last rows of the prompts.

        Returns:
            (prompts, options) float32 scores.
        """
        return self.logits(last, options.shape[1])


class DecisionRows:
    """The rows a decision head reads from each answer's trailing rows.

    A stage reads the last ``trailing_rows`` rows of each suffix (its
    ``read_rows``); the head reads, from each answer's rows, the rows at
    ``offsets`` before its last row: one per option, then the last row.
    An answer with another row count, such as a frame entry's single
    row, reads its last row for every position; the stage discards it.

    Args:
        torch: The torch module.
        head: The model's DecisionHead.
        offsets: Distances before the last row, options first, ending in 0.
        num_options: Option count for single-row readout heads without offsets.
    """

    normalize = False

    def __init__(self, torch, head, offsets=None, *, num_options=None):
        self.torch = torch
        self.head = head
        if num_options is not None:
            self.offsets = np.zeros(num_options + 1, dtype=np.int64)
            self.num_options = num_options
            self.trailing_rows = 1
        else:
            self.offsets = np.asarray(offsets, dtype=np.int64)
            self.num_options = len(self.offsets) - 1
            self.trailing_rows = int(self.offsets.max()) + 1

    def scores(self, normed, rows_per_answer=None):
        """Per answer, one float32 score per option."""
        if self.trailing_rows == 1 and hasattr(self.head, "logits"):
            if rows_per_answer is not None and normed.shape[0] != len(rows_per_answer):
                last = np.cumsum(np.asarray(rows_per_answer, dtype=np.int64)) - 1
                index = self.torch.from_numpy(last).to(
                    normed.device, non_blocking=True)
                normed = normed.index_select(0, index)
            return self.head.logits(normed, self.num_options)
        if rows_per_answer is None:
            rows_per_answer = [self.trailing_rows] * (
                normed.shape[0] // self.trailing_rows)
        counts = np.asarray(rows_per_answer, dtype=np.int64)
        last = np.cumsum(counts) - 1
        full = counts == self.trailing_rows
        index = last[:, None] - np.where(full[:, None], self.offsets[None, :], 0)
        index = self.torch.from_numpy(index.reshape(-1)).to(
            normed.device, non_blocking=True)
        rows = normed.index_select(0, index).view(
            len(counts), len(self.offsets), normed.shape[-1])
        return self.head.scores(rows[:, :-1], rows[:, -1])

    def _copy(self, values, dtype):
        torch = self.torch
        host = torch.empty(values.shape, dtype=dtype, pin_memory=True)
        host.copy_(values, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        return event, host


class AsyncDecisions(DecisionRows):
    """Non-blocking yes/no readout of a decision head, for AI_FILTER and AI_JOIN.

    The options are No then Yes; the bit is 1 when Yes scores above No.
    """

    dtype = None

    def submit(self, normed, rows_per_answer=None):
        scores = self.scores(normed, rows_per_answer)
        return self._copy((scores[:, 1] > scores[:, 0]).to(self.torch.uint8),
                          self.torch.uint8)

    @staticmethod
    def result(handle):
        event, host = handle
        event.synchronize()
        return [int(b) for b in host.tolist()]


class AsyncDecisionScores(DecisionRows):
    """Non-blocking AI.SCORE readout of a decision head: P(Yes) over No and Yes."""

    dtype = np.float32
    rows = None

    def submit(self, normed, rows_per_answer=None):
        scores = self.scores(normed, rows_per_answer)
        return self._copy(self.torch.sigmoid(scores[:, 1] - scores[:, 0]),
                          self.torch.float32)

    @staticmethod
    def result(handle):
        event, host = handle
        event.synchronize()
        return host.numpy()


class AsyncDecisionChoices(DecisionRows):
    """Non-blocking AI.CLASSIFY readout of a decision head: one score per label."""

    def __init__(self, torch, head, offsets=None, *, num_options=None):
        super().__init__(torch, head, offsets, num_options=num_options)
        self.dtype = np.dtype((np.float32, (self.num_options,)))

    def submit(self, normed, rows_per_answer=None):
        return self._copy(self.scores(normed, rows_per_answer), self.torch.float32)

    result = staticmethod(AsyncDecisionScores.result)
