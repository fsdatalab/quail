"""Decider Locate over Quail's packed Qwen forward pass."""

import math
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from quail.backends.quail.executor.chunk import pack_chunk
from quail.backends.quail.executor.models.set_attention import plan_set_rows
from quail.backends.quail.executor.operators.set_extract import (
    SetReads,
    extraction_inputs,
    read_result,
)


@dataclass
class DeciderPass:
    row: int
    prefix: list
    questions: list

    def group(self):
        return dict(key=("locate", self.row), prefix=self.prefix, f=len(self.prefix),
                    suffixes=self.questions, questions=tuple(map(len, self.questions)),
                    transient_state=len(self.questions) == 1)


@dataclass
class Document(DeciderPass):
    text: str
    positions: list
    offsets: list
    fields: tuple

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
        special = self.tokenizer.get_added_tokens_decoder()
        self.escape = {t.content for t in special.values() if t.special}
        self.escape.update((config["marker"], "<|fim_middle|>", "<|fim_suffix|>"))
        self.weights = load_file(str(path / "locate-span/head.safetensors"),
                                 device="cuda")
        self.scale = math.sqrt(config["head"]["width"])
        self.limit = config["head"]["max_span"]
        self.proposals = config["head"]["proposals"]
        self.threshold = config["thresholds"]["default"]

    def escaped(self, text):
        if "<" in text:
            for token in self.escape:
                text = text.replace(token, token.replace("<", "＜").replace(">", "＞"))
        return text

    def question(self, text):
        prompt = "Question:\nLocate verbatim spans:\n" + self.escaped(text)
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        return tokens.ids + [self.marker]

    def document(self, row, text, prefix, fields, questions):
        prompt = prefix + self.escaped(text)
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        begin = len(prefix)
        positions, offsets = [], []
        for i, (a, b) in enumerate(tokens.offsets):
            if a < b and b > begin:
                positions.append(i)
                offsets.append((max(a - begin, 0), b - begin))
        return Document(row, tokens.ids + [self.separator],
                        [questions[i] for i in fields], text, positions,
                        offsets, fields)

    def score(self, document, markers):
        """Return the candidate token pairs and margins above the learned cutoff."""
        weights = self.weights

        def project(name, x):
            return torch.nn.functional.linear(
                x, weights[name + ".weight"], weights[name + ".bias"])

        ts, te = project("ts", document), project("te", document)
        k = min(self.proposals, len(document))
        starts = project("qs", markers) @ ts.T / self.scale + weights["start_bias"]
        ends = project("qe", markers) @ te.T / self.scale + weights["end_bias"]
        start, si = starts.topk(k, dim=-1)
        end, ei = ends.topk(k, dim=-1)
        pairs = ts[si] * project("qp", markers).tanh()[:, None, :]
        scores = pairs @ te[ei].transpose(1, 2) / self.scale
        widths = ei[:, None, :] - si[:, :, None] + 1
        buckets = widths.clamp_min(1).float().log2().long().clamp_max(31)
        scores = (scores + start[:, :, None] + end[:, None, :]
                  + weights["width_bias.weight"][buckets, 0])
        scores.masked_fill_((widths <= 0) | (widths > self.limit), -torch.inf)
        cutoff = project("thresholds", markers)[:, 2, None, None]
        return si, ei, scores - cutoff

    def predict(self, document, markers):
        """Return inclusive document token pairs, or a negative start for NULL."""
        si, ei, margin = self.score(document, markers)
        k = si.shape[1]
        confidence = margin.sigmoid()
        best, index = confidence.flatten(1).max(dim=1, keepdim=True)
        a = si.gather(1, index // k).masked_fill(best < self.threshold, -1)
        return torch.cat((a, ei.gather(1, index % k)), dim=1)


def batches(state, documents):
    arena = state.loaded_model.arena
    batch, tokens, pages = [], 0, 0
    for document in documents:
        length = len(document.prefix)
        size = length + sum(map(len, document.questions))
        needed = arena.pages_needed(length) + sum(
            arena.pages_needed(length % arena.page_tokens + len(q))
            for q in document.questions)
        if size > state.chunk_tokens or needed > arena.free_pages:
            raise ValueError(f"Decider input of {size} tokens exceeds the batch budget")
        if (tokens + size > state.chunk_tokens or pages + needed > arena.free_pages
                or len(batch) == arena.num_state_slots):
            yield batch
            batch, tokens, pages = [], 0, 0
        batch.append(document)
        tokens += size
        pages += needed
    if batch:
        yield batch


@contextmanager
def packed(state, batch):
    """Pack complete documents and branch the recurrent state at each question."""
    arena, pipeline = state.loaded_model.arena, state.loaded_model.pipeline
    groups = [document.group() for document in batch]
    with ExitStack() as stack:
        for group in groups:
            got = arena.acquire(group["key"], group["f"])
            if got is None:
                raise RuntimeError("Decider could not acquire a document checkpoint")
            stack.callback(arena.release, got[0])
        chunk = pack_chunk(torch, arena, groups, attention_mode="unified",
                           resources=stack, mask="document_isolated")
        if state.loaded_model.model_spec.decider_attention != "two_block":
            bounds = [0] + [end for _, _, _, end in chunk.row_spans]
            chunk.meta.update(
                cu_a=torch.tensor(bounds, dtype=torch.int32, device="cuda"),
                max_a=int(np.diff(bounds).max()),
                set_rows=plan_set_rows(pipeline.engine, chunk, chunk.meta))
        yield chunk


def forward(state, batch, head, reads):
    with packed(state, batch) as chunk:
        markers = chunk.meta["locate_markers"] = chunk.final_indices
        chunk.final_indices = None
        hidden = head.pipeline.forward_chunk(chunk)
        labels = hidden.index_select(0, markers)
        predictions = []
        cursor = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for document, (_, start, _, _) in zip(batch, chunk.row_spans, strict=True):
                end = cursor + len(document.fields)
                predictions.append(head.predict(document.states(hidden, start),
                                                labels[cursor:end]))
                cursor = end
        spans = iter(torch.cat(predictions).tolist())
    for document in batch:
        for field, question in zip(document.fields, document.questions, strict=True):
            read = reads[field]
            read.suffix_tokens += len(question)
            first, last = next(spans)
            if first < 0:
                continue
            start, end = document.offsets[first][0], document.offsets[last][1]
            while start < end and document.text[start].isspace():
                start += 1
            while start < end and document.text[end - 1].isspace():
                end -= 1
            if start < end:
                read.answers[document.row] = document.text[start:end]
                read.spans[document.row] = (start, end)
    return chunk.tokens


@torch.inference_mode()
def execute_locate(state, nodes, inputs, context):
    """Share a document's hidden states among the requested extraction fields."""
    spec = state.loaded_model.model_spec
    head = state.loaded_model.model.locate
    ids, requested = extraction_inputs(nodes, inputs, context)
    questions = [head.question(node.spec.question) for node in nodes]

    def documents():
        for row, text, fields in requested:
            document = head.document(row, text, spec.turn_prefix, fields, questions)
            if document.positions:
                yield document

    reads = [SetReads([None] * len(ids), [None] * len(ids)) for _ in nodes]
    for batch in batches(state, documents()):
        start = time.perf_counter()
        reads[0].tokens += forward(state, batch, head, reads)
        reads[0].gpu_s += time.perf_counter() - start
        reads[0].chunks += 1
    return {node.node_id: read_result(node, ids, read)
            for node, read in zip(nodes, reads, strict=True)}
