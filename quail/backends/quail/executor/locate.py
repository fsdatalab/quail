"""Decider Locate over Quail's packed Qwen forward pass."""

import math
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import groupby

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from quail.backends.quail.executor.chunk import Chunk, _Rows, _staged, joined_ids
from quail.backends.quail.executor.gdn import plan_phases
from quail.backends.quail.executor.models.set_attention import plan_set_rows
from quail.backends.quail.executor.operators.set_extract import (
    SetReads,
    extraction_inputs,
    read_result,
)

_DECIDER_SPECIAL = re.compile(r"<(\|[A-Za-z0-9_|]*\||tts_[A-Za-z0-9_|]*)>")


def escape_decider_text(text: str) -> str:
    """Replace Decider control tokens with fullwidth brackets."""
    if "<|" not in text and "<tts_" not in text:
        return text
    return _DECIDER_SPECIAL.sub(lambda m: f"＜{m.group(1)}＞", text)


@dataclass
class DeciderPass:
    row: int
    prefix: list
    questions: list


@dataclass
class Document(DeciderPass):
    text: str
    positions: list
    offsets: list
    fields: tuple
    rows: tuple = ()

    def states(self, hidden, start):
        first, stop = self.positions[0], self.positions[-1] + 1
        if stop - first == len(self.positions):
            return hidden[start + first:start + stop]
        indices = torch.tensor(self.positions, device=hidden.device)
        return hidden[start:].index_select(0, indices)


class Locate:
    """The tokenizer and span head shared by a worker's queries."""

    def __init__(self, path, config):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.marker = config["marker_id"]
        self.separator = self.tokenizer.token_to_id("<|fim_middle|>")
        self.weights = load_file(str(path / "locate-span/head.safetensors"),
                                 device="cuda")
        self.width = config["head"]["width"]
        self.scale = math.sqrt(self.width)
        self.limit = config["head"]["max_span"]
        self.proposals = config["head"]["proposals"]
        self.threshold = config["thresholds"]["default"]
        self.cutoff_bias = math.log(self.threshold / (1.0 - self.threshold))
        weights = self.weights
        self.token_weight = torch.cat(
            (weights["ts.weight"], weights["te.weight"]), dim=0)
        self.token_bias = torch.cat(
            (weights["ts.bias"], weights["te.bias"]), dim=0)
        self.query_weight = torch.cat(
            (weights["qs.weight"], weights["qe.weight"],
             weights["qp.weight"], weights["thresholds.weight"]), dim=0)
        self.query_bias = torch.cat(
            (weights["qs.bias"], weights["qe.bias"],
             weights["qp.bias"], weights["thresholds.bias"]), dim=0)

    def escaped(self, text):
        return escape_decider_text(text)

    def question(self, text):
        prompt = "Question:\nLocate verbatim spans:\n" + escape_decider_text(text)
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        return tokens.ids + [self.marker]

    def documents(self, items, prefix, questions):
        """Batch-tokenize unique documents with character offsets."""
        if not items:
            return []
        prompts = [prefix + escape_decider_text(text) for _, text, _ in items]
        encoded = self.tokenizer.encode_batch(prompts, add_special_tokens=False)
        begin = len(prefix)
        result = []
        for (rows, text, fields), tokens in zip(items, encoded, strict=True):
            positions, offsets = [], []
            for i, (a, b) in enumerate(tokens.offsets):
                if a < b and b > begin:
                    positions.append(i)
                    offsets.append((max(a - begin, 0), b - begin))
            if positions:
                result.append(Document(
                    rows[0], tokens.ids + [self.separator],
                    [questions[i] for i in fields], text, positions,
                    offsets, fields, rows))
        return result

    def _score_projected(self, ts, te, qs, qe, qp, cutoff):
        """Score candidate token spans from pre-projected token and marker tensors."""
        weights = self.weights
        k = min(self.proposals, len(ts))
        starts = qs @ ts.T / self.scale + weights["start_bias"]
        ends = qe @ te.T / self.scale + weights["end_bias"]
        start, si = starts.topk(k, dim=-1)
        end, ei = ends.topk(k, dim=-1)
        pairs = ts[si] * qp.tanh()[:, None, :]
        scores = pairs @ te[ei].transpose(1, 2) / self.scale
        widths = ei[:, None, :] - si[:, :, None] + 1
        buckets = widths.clamp_min(1).float().log2().long().clamp_max(31)
        scores = (scores + start[:, :, None] + end[:, None, :]
                  + weights["width_bias.weight"][buckets, 0])
        scores.masked_fill_((widths <= 0) | (widths > self.limit), -torch.inf)
        return si, ei, scores - cutoff[:, None, None]

    def _predict_projected(self, ts, te, qs, qe, qp, cutoff):
        si, ei, margin = self._score_projected(ts, te, qs, qe, qp, cutoff)
        k = si.shape[1]
        best, index = margin.flatten(1).max(dim=1, keepdim=True)
        a = si.gather(1, index // k).masked_fill(best < self.cutoff_bias, -1)
        return torch.cat((a, ei.gather(1, index % k)), dim=1)

    def score(self, document, markers):
        """Return the candidate token pairs and margins above the learned cutoff."""
        ts, te = torch.nn.functional.linear(
            document, self.token_weight, self.token_bias).split(self.width, dim=-1)
        qs, qe, qp, thresholds = torch.nn.functional.linear(
            markers, self.query_weight, self.query_bias).split(
                (self.width, self.width, self.width, 3), dim=-1)
        return self._score_projected(ts, te, qs, qe, qp, thresholds[:, 2])

    def predict(self, document, markers):
        """Return inclusive document token pairs, or a negative start for NULL."""
        ts, te = torch.nn.functional.linear(
            document, self.token_weight, self.token_bias).split(self.width, dim=-1)
        qs, qe, qp, thresholds = torch.nn.functional.linear(
            markers, self.query_weight, self.query_bias).split(
                (self.width, self.width, self.width, 3), dim=-1)
        return self._predict_projected(ts, te, qs, qe, qp, thresholds[:, 2])

    def predict_batch(self, hidden, labels, batch, row_spans):
        """Fuse token and marker linear projections once across a batch."""
        token_slices = [document.states(hidden, start)
                        for document, (_, start, _, _) in zip(
                            batch, row_spans, strict=True)]
        lengths = [len(part) for part in token_slices]
        packed_tokens = (token_slices[0] if len(token_slices) == 1
                         else torch.cat(token_slices, dim=0))
        ts_all, te_all = torch.nn.functional.linear(
            packed_tokens, self.token_weight, self.token_bias).split(
                self.width, dim=-1)
        qs_all, qe_all, qp_all, thresholds_all = torch.nn.functional.linear(
            labels, self.query_weight, self.query_bias).split(
                (self.width, self.width, self.width, 3), dim=-1)
        cutoff_all = thresholds_all[:, 2]
        predictions = []
        token_cursor = 0
        label_cursor = 0
        for document, length in zip(batch, lengths, strict=True):
            token_end = token_cursor + length
            label_end = label_cursor + len(document.fields)
            predictions.append(self._predict_projected(
                ts_all[token_cursor:token_end],
                te_all[token_cursor:token_end],
                qs_all[label_cursor:label_end],
                qe_all[label_cursor:label_end],
                qp_all[label_cursor:label_end],
                cutoff_all[label_cursor:label_end]))
            token_cursor = token_end
            label_cursor = label_end
        return torch.cat(predictions)


def batches(state, documents):
    """Group documents within token and GDN checkpoint limits without KV pages."""
    arena = state.loaded_model.arena
    max_slots = getattr(arena, "num_state_slots", 0)
    batch, tokens, branched = [], 0, False
    for document in documents:
        length = len(document.prefix)
        size = length + sum(map(len, document.questions))
        needs_slot = len(document.questions) > 1
        if size > state.chunk_tokens:
            raise ValueError(f"Decider input of {size} tokens exceeds the batch budget")
        if needs_slot and max_slots < 1:
            raise ValueError("Decider multi-question pass needs a GDN checkpoint slot")
        next_branched = branched or needs_slot
        slot_full = next_branched and max_slots and len(batch) >= max_slots
        if batch and (tokens + size > state.chunk_tokens or slot_full):
            yield batch
            batch, tokens, branched = [], 0, False
        batch.append(document)
        tokens += size
        branched = branched or needs_slot
    if batch:
        yield batch


def _staging_for(state):
    """Return InputStaging when running on CUDA with a bound QueryExecutionState."""
    if not torch.cuda.is_available():
        return None
    if not hasattr(state, "torch") or not hasattr(state.loaded_model, "input_staging"):
        return None
    from quail.backends.quail.executor.model_operator import input_staging

    return input_staging(state)


@contextmanager
def packed(state, batch):
    """Pack complete documents for set attention and GDN without allocating KV pages."""
    arena, pipeline = state.loaded_model.arena, state.loaded_model.pipeline
    needs_slots = any(len(document.questions) > 1 for document in batch)
    id_parts, final_rows = [], []
    positions = _Rows()
    row_spans, passes, gdn_groups, layout = [], [], [], []
    bounds = [0]
    cursor = 0
    with ExitStack() as stack:
        for document in batch:
            key = ("locate", document.row)
            if needs_slots and getattr(arena, "num_state_slots", 0):
                got = arena.acquire(key, 0)
                if got is None:
                    raise RuntimeError(
                        "Decider could not acquire a document checkpoint")
                stack.callback(arena.release, got[0])
            prefix = document.prefix
            prefix_length = len(prefix)
            row0 = cursor
            prefix_end = row0 + prefix_length
            id_parts.append(prefix)
            positions.run(0, prefix_length)
            cursor = prefix_end
            begins, ends, question_lengths = [], [], []
            for question in document.questions:
                question_length = len(question)
                begins.append(cursor)
                id_parts.append(question)
                positions.run(prefix_length, question_length)
                cursor += question_length
                ends.append(cursor)
                final_rows.append(cursor - 1)
                question_lengths.append(question_length)
            bounds.append(cursor)
            row_spans.append((key, row0, prefix_end, cursor))
            passes.append((row0, prefix_end, tuple(question_lengths)))
            layout.append((key, len(document.questions)))
            gdn_groups.append(dict(
                key=key, fresh=True, f=prefix_length, start=0,
                row0=row0, prefix_end=prefix_end, kept=0,
                suffix_spans=(np.asarray(begins, dtype=np.int64),
                              np.asarray(ends, dtype=np.int64)),
                transient_state=len(document.questions) == 1))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        staging = _staging_for(state)

        def stage(name, values, dtype):
            if staging is not None:
                return staging.copy(f"locate_{name}", values, dtype)
            if device == "cuda":
                return _staged(torch, values, dtype, pinned=True)
            return torch.as_tensor(np.asarray(values), dtype=dtype)

        gdn = (plan_phases(arena, gdn_groups, stage)
               if getattr(arena, "num_state_slots", 0) else None)
        cu_a = stage("cu_a", np.asarray(bounds, dtype=np.int32), torch.int32)
        meta = dict(
            layer=0, gdn=gdn, cu_a=cu_a, passes=tuple(passes),
            max_a=int(np.diff(bounds).max()))
        chunk = Chunk(
            input_ids=stage("input_ids", joined_ids(id_parts), torch.int64),
            positions=stage("positions", positions.joined(), torch.int64),
            final_indices=stage("finals", np.asarray(final_rows, dtype=np.int64),
                                torch.int64),
            meta=meta, attention_mode="unified", tokens=cursor,
            layout=layout, row_spans=tuple(row_spans))
        chunk.meta["set_rows"] = plan_set_rows(
            pipeline.engine, chunk, chunk.meta, stage=stage)
        yield chunk


def _record_spans(batch, spans, reads):
    """Apply predicted token span pairs to each field's SetReads."""
    entries = iter(spans)
    for document in batch:
        target_rows = document.rows or (document.row,)
        for field, question in zip(document.fields, document.questions, strict=True):
            read = reads[field]
            read.suffix_tokens += len(question) * len(target_rows)
            first, last = next(entries)
            if first < 0:
                continue
            start, end = document.offsets[first][0], document.offsets[last][1]
            while start < end and document.text[start].isspace():
                start += 1
            while start < end and document.text[end - 1].isspace():
                end -= 1
            if start < end:
                value = document.text[start:end]
                for target in target_rows:
                    read.answers[target] = value
                    read.spans[target] = (start, end)


def _launch_locate(state, batch, head, available=None):
    """Run one Locate chunk and queue an asynchronous D2H copy of its spans."""
    use_cuda = torch.cuda.is_available()
    timed = bool(getattr(state, "gpu_timing", False)) and use_cuda
    e0 = torch.cuda.Event(enable_timing=True) if timed else None
    e1 = torch.cuda.Event(enable_timing=True) if timed else None
    with packed(state, batch) as chunk:
        markers = chunk.meta["locate_markers"] = chunk.final_indices
        chunk.final_indices = None
        if timed:
            e0.record()
        hidden = head.pipeline.forward_chunk(chunk)
        labels = hidden.index_select(0, markers)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predicted = head.predict_batch(hidden, labels, batch, chunk.row_spans)
        if timed:
            e1.record()
        count = predicted.shape[0]
        if use_cuda and predicted.is_cuda:
            host = available.pop() if available else None
            if (host is None or host.shape[0] < count
                    or host.shape[1:] != predicted.shape[1:]
                    or host.dtype != predicted.dtype):
                host = torch.empty(predicted.shape, dtype=predicted.dtype,
                                   pin_memory=True)
            host[:count].copy_(predicted, non_blocking=True)
            done = torch.cuda.Event()
            done.record()
        else:
            host, done = predicted.cpu(), None
    return batch, host, count, done, chunk.tokens, e0, e1


def forward(state, batch, head, reads):
    """Run one Locate batch synchronously and populate reads."""
    _, host, count, done, tokens, _, _ = _launch_locate(state, batch, head)
    if done is not None:
        done.synchronize()
    _record_spans(batch, host[:count].tolist(), reads)
    return tokens


def _deduplicated(requested):
    """Collapse identical (text, fields) requests while preserving first-seen order."""
    grouped = {}
    for row, text, fields in requested:
        grouped.setdefault((text, fields), []).append(row)
    return [(tuple(rows), text, fields) for (text, fields), rows in grouped.items()]


def _tokenized_documents(head, items, prefix, questions, chunk_size=128):
    """Overlap Rust batch tokenization with GPU forward passes on large tables."""
    if len(items) <= chunk_size:
        yield from head.documents(items, prefix, questions)
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(head.documents, items[:chunk_size], prefix, questions)
        for start in range(chunk_size, len(items), chunk_size):
            ready = pending.result()
            pending = pool.submit(
                head.documents, items[start:start + chunk_size], prefix, questions)
            yield from ready
        yield from pending.result()


@torch.inference_mode()
def execute_locate(state, nodes, inputs, context):
    """Share a document's hidden states among the requested extraction fields."""
    spec = state.loaded_model.model_spec
    head = state.loaded_model.model.locate
    results = {}
    for _, group in groupby(nodes, key=lambda node: node.pass_group):
        members = list(group)
        ids, requested = extraction_inputs(
            members, inputs, context, pipeline_size=len(nodes), lead=nodes[0])
        questions = [np.asarray(head.question(node.spec.question), dtype=np.int64)
                     for node in members]
        documents = _tokenized_documents(
            head, _deduplicated(requested), spec.turn_prefix, questions)
        reads = [SetReads([None] * len(ids), [None] * len(ids)) for _ in members]
        available = []
        pending = None

        def settle(entry):
            entry_batch, host, count, done, tokens, e0, e1 = entry
            if done is not None:
                done.synchronize()
            _record_spans(entry_batch, host[:count].tolist(), reads)
            if done is not None:
                available.append(host)
            reads[0].tokens += tokens
            reads[0].chunks += 1
            if e0 is not None and e1 is not None:
                reads[0].gpu_s += e0.elapsed_time(e1) / 1000.0

        for batch in batches(state, documents):
            launched = _launch_locate(state, batch, head, available)
            if pending is not None:
                settle(pending)
            pending = launched
        if pending is not None:
            settle(pending)
        for node, read in zip(members, reads, strict=True):
            result = read_result(node, ids, read)
            results[node.node_id] = result
            if context is not None:
                context.hold_answers(result.outputs)
    return results
