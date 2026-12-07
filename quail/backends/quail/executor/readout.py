import math
from pathlib import Path

import numpy as np

from quail.backends.quail.executor.model_loading import answer_weights
from quail.common.budgets import READOUT_BLOCK_ROWS


class AnswerRows:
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
        scores = self.F.linear(normed, self.weights)
        return (scores.index_select(1, self.true_cols).amax(dim=1),
                scores.index_select(1, self.false_cols).amax(dim=1))

    def __call__(self, normed):
        t, f = self.logits(normed)
        return (t > f).int().cpu().tolist()


class AsyncAnswers:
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
    counts = np.asarray(rows_per_answer, dtype=np.int64)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    return (np.repeat(np.arange(len(counts)), counts),
            np.arange(int(counts.sum())) - starts)


class _HostReadout:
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
        event, host, count = handle
        event.synchronize()
        values = host[:count].numpy()
        if copy:
            values = values.copy()
        self.available.append(host)
        return values


class AsyncLabelLogprobs(_HostReadout):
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
        torch = self.torch
        out = torch.empty((normed.shape[0], self.width), dtype=torch.float32,
                          device=normed.device)
        for start in range(0, normed.shape[0], self.BLOCK_ROWS):
            block = normed[start:start + self.BLOCK_ROWS]
            logits = self.F.linear(block.to(self.head.dtype), self.head)
            out[start:start + block.shape[0]] = self.from_logits(logits)
        return out

    def from_logits(self, logits):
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
    if rows_per_answer is None:
        rows_per_answer = [1] * len(values)
    out = np.empty(len(rows_per_answer), dtype=object)
    row = 0
    for index, count in enumerate(rows_per_answer):
        out[index] = values[row:row + count]
        row += count
    return out


class AsyncScores(_HostReadout):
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
    dtype = np.dtype(object)

    def result(self, handle):
        *transfer, rows_per_answer = handle
        return split_rows(super().result(transfer), rows_per_answer)


class AsyncSlotMargins(_SlotReadout):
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
        from safetensors.torch import load_file

        return cls(torch, F, load_file(
            str(Path(path) / "decision_head.safetensors"),
            device=device))

    def scores(self, options, last):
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


class LetterReadout:
    def __init__(self, F, weight):
        self.F = F
        self.weight = weight.float()

    @classmethod
    def load(cls, torch, F, path, letters=None, *, turn_suffix="",
             device="cuda"):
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
        shard = (json.loads(index_path.read_text())["weight_map"]["lm_head.weight"]
                 if index_path.exists() else "model.safetensors")
        with safe_open(str(path / shard), framework="pt") as tensors:
            head = tensors.get_slice("lm_head.weight")
            rows = torch.cat([head[token:token + 1] for (token,) in ids])
        return cls(F, rows.to(device))

    def reordered(self, order):
        return type(self)(self.F, self.weight[list(order)])

    def scores(self, options, last):
        return self.F.linear(last.float(), self.weight[:options.shape[1]])


class DecisionRows:
    normalize = False

    def __init__(self, torch, head, offsets):
        self.torch = torch
        self.head = head
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.trailing_rows = int(self.offsets.max()) + 1

    def scores(self, normed, rows_per_answer=None):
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
    def __init__(self, torch, head, offsets):
        super().__init__(torch, head, offsets)
        self.dtype = np.dtype((np.float32, (len(self.offsets) - 1,)))

    def submit(self, normed, rows_per_answer=None):
        return self._copy(self.scores(normed, rows_per_answer), self.torch.float32)

    result = staticmethod(AsyncDecisionScores.result)
