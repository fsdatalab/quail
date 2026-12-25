"""Cloudflare Clairic's parallel-ar-json-scalar-v1 text protocol on Quail.

Prompt and grounding rules adapted from Cloudflare/clairic, Apache-2.0.
"""

import hashlib
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass

import numpy as np
import torch
import xgrammar as xgr
from transformers import AutoTokenizer

from quail.backends.quail.executor.chunk import pack_chunk
from quail.backends.quail.executor.extract.trace import trace_path
from quail.backends.quail.executor.operators.set_extract import extraction_inputs
from quail.backends.quail.executor.stage_executor import forward_chunk
from quail.common.answers import prior_survival, survival_rows
from quail.common.draft_policy import (
    LIVE_BUCKETS,
    draft_gains,
    draft_lengths,
    fit_drafts,
    live_buckets,
)
from quail.execution.metrics import NodeMetrics, NodeResult
from quail.execution.rows import extraction_rows

LIMIT = 256
MAX_PROMPT = 65273
MAX_BATCH = 16
VERIFY_ROWS = 256
EXTRACT_PROMPT = (
    "Extract the requested value from the supplied input, following the field "
    "instructions and scope.")
RETRY_PROMPT = (
    "Answer the requested field using the supplied input and field instructions. "
    "Perform any required arithmetic, reasoning, normalization, or unit conversion. "
    "A computable answer is available even when it is not written literally in the "
    "source.")
FIELD_PROMPT = (
    " Return exactly one JSON scalar matching the field schema: quote and escape "
    "strings, write numbers without digit-group separators, and use null only when "
    "the value is unavailable and null is allowed. Zero is a present number. "
    "Preserve repeated source words and list entries. End immediately after the value."
    '\nField: {name}\nSchema: {{"type":["string","null"]}}\nInstructions: {question}')
EXACT = re.compile(
    r"\b(?:verbatim|raw|literal\w*|print\w*|exact\w*|characters?|digits?|whitespace|"
    r"spacing|newlines?)\b|\b(?:line\s+breaks?|white\s+space|do\s+not\s+normaliz\w*)\b",
    re.I)


def source_rules(text, name):
    """Build a suffix automaton for every nonempty JSON-escaped source substring."""
    edges, fallback, depth = [{}], [-1], [0]
    tail = 0
    for char in text:
        current = len(edges)
        edges.append({})
        depth.append(depth[tail] + 1)
        fallback.append(0)
        state = tail
        while state != -1 and char not in edges[state]:
            edges[state][char] = current
            state = fallback[state]
        if state != -1:
            child = edges[state][char]
            if depth[child] == depth[state] + 1:
                fallback[current] = child
            else:
                clone = len(edges)
                edges.append(edges[child].copy())
                depth.append(depth[state] + 1)
                fallback.append(fallback[child])
                fallback[child] = fallback[current] = clone
                while state >= 0 and edges[state].get(char) == child:
                    edges[state][char] = clone
                    state = fallback[state]
        tail = current
    quote = json.dumps('"')
    literals = {}
    for i, transitions in enumerate(edges):
        choices = [quote] if i else []
        for char, child in transitions.items():
            if char not in literals:
                value = json.dumps(char, ensure_ascii=False)[1:-1]
                literals[char] = json.dumps(value, ensure_ascii=False)
            choices.append(f"{literals[char]} {name}{child}")
        yield f"{name}{i} ::= " + " | ".join(choices)


def source_grammar(text, normalized):
    starts = ['"null"', json.dumps('"') + ' s0']
    rules = list(source_rules(text, "s"))
    if normalized and normalized != text:
        starts.append(json.dumps('"') + ' n0')
        rules.extend(source_rules(normalized, "n"))
    return "\n".join(["root ::= " + " | ".join(starts), *rules])


def source_span(text, value, normalized):
    """Map a string back to the earliest matching source span."""
    if not value:
        return None
    start = text.find(value)
    if start >= 0:
        return start, start + len(value)
    if normalized:
        start = normalized.find(value)
        if start >= 0:
            pieces = list(re.finditer(r"\s+|\S", text))
            return pieces[start].start(), pieces[start + len(value) - 1].end()
    return None


@dataclass
class Field:
    row: int
    index: int
    text: str
    normalized: str
    prompt: list
    retry: list
    prefix: int
    retry_prefix: int
    sources: tuple
    grammar: object = None

    def share_key(self, page_tokens):
        length = min(self.prefix, len(self.prompt) - 2)
        return tuple(self.prompt[:length // page_tokens * page_tokens])


def continuation(sources, raw, cap):
    """Count overlapping source positions and follow the first matching prefix."""
    if not raw.startswith('"') or len(raw) < 3 or raw.endswith('"'):
        return "", 0
    prefix = raw[1:]
    rest, num_streams = "", 0
    for source in sources:
        position = source.find(prefix)
        while position >= 0:
            if not num_streams:
                end = position + len(prefix)
                rest = source[end:end + max(128, 8 * cap)]
            num_streams += 1
            position = source.find(prefix, position + 1)
    return rest, num_streams


class DraftPolicy:
    """Estimate answer lengths and source ambiguity per field for one query."""

    def __init__(self, specs, knee_rows=0):
        self.specs = specs
        self.knee_rows = knee_rows
        self.prior = np.stack([prior_survival(s.expected_answer_tokens, LIMIT)
                               for s in specs])
        self.ended = np.zeros_like(self.prior, dtype=np.int64)
        self.trials = np.zeros((len(specs), len(LIVE_BUCKETS)), dtype=np.int64)
        self.accepts = np.zeros_like(self.trials)

    def observe(self, q, num_streams, matched):
        if num_streams > 1:
            bucket = live_buckets([num_streams])[0]
            self.trials[q, bucket] += 1
            self.accepts[q, bucket] += int(matched)

    def sizes(self, items, written, num_streams, available, room):
        """Charge each answer for its KV and a share of the weight read."""
        if not any(available):
            return available
        fields = np.array([item.index for item in items])
        written, num_streams = np.asarray(written), np.asarray(num_streams)
        sizes = np.minimum(available, LIMIT - written - 1)
        counts = self.ended.copy()
        np.add.at(counts, (fields, written), 1)
        curves = survival_rows(counts, self.ended, self.prior,
                               np.full(len(self.specs), LIMIT))
        adaptive = {}
        for q in np.unique(fields[sizes > 0]):
            spec = self.specs[q]
            if spec.draft_policy != "adaptive":
                continue
            mine = np.flatnonzero((fields == q) & (sizes > 0))
            adaptive[q] = mine
            weight = self.knee_rows / len(items)
            rho = [weight + spec.round_cost_per_token * len(items[i].prompt)
                   for i in mine]
            lengths = draft_lengths(
                spec.draft_tokens, LIMIT, curves[q], written[mine], num_streams[mine],
                rho, self.trials[q], self.accepts[q])
            sizes[mine] = np.minimum(sizes[mine], lengths)
        if sizes.sum() <= room:
            return sizes
        width = int(sizes.max())
        gains = np.ones((len(items), width)) / np.arange(1, width + 1)
        for q, mine in adaptive.items():
            gains[mine] = draft_gains(
                width, LIMIT, curves[q], written[mine], num_streams[mine],
                self.trials[q], self.accepts[q])
        return fit_drafts(gains, sizes, room)


def verified(chosen, proposal):
    """Keep consecutive greedy matches and the correction or bonus token."""
    for rank, token in enumerate(chosen):
        if rank == len(proposal) or token != proposal[rank]:
            return chosen[:rank + 1]
    raise ValueError("Verification needs a bonus row")


class Clairic:
    """The tokenizer and grammar compiler shared by a worker's text fields."""

    def __init__(self, loaded):
        retry = os.environ.get("QUAIL_CLAIRIC_RETRY", "ungrounded")
        if retry not in ("all", "ungrounded"):
            raise ValueError(f"Unknown Clairic retry policy {retry!r}")
        self.retry_null = retry == "all"
        model = loaded.model
        self.spec = loaded.model_spec
        self.tokenizer = AutoTokenizer.from_pretrained(
            model.quail_vllm_config.model_config.model, local_files_only=True)
        self.eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.output = model.quail_full_head
        info = xgr.TokenizerInfo.from_huggingface(
            self.tokenizer, vocab_size=len(self.output), stop_token_ids=[self.eos])
        self.compiler = xgr.GrammarCompiler(info, max_threads=4, cache_enabled=False)
        self.schema = self.compiler.compile_json_schema({"type": ["string", "null"]})
        self.matcher = xgr.BatchGrammarMatcher(max_threads=4)

    def encode(self, text, *, split_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=False,
                                     split_special_tokens=split_special_tokens)

    def fields(self, nodes, requested):
        footer = self.encode(self.spec.turn_suffix)
        instructions = []
        for node in nodes:
            name = node.spec.name.split(".", 1)[-1]
            question = node.spec.question
            schema = FIELD_PROMPT.format(name=name, question=question)
            prompts = [self.encode(self.spec.turn_prefix + intro + schema
                                   + "\n\nDocument:\n")
                       for intro in (EXTRACT_PROMPT, RETRY_PROMPT)]
            instructions.append((prompts, not EXACT.search(question)))
        for row, text, fields in requested:
            source = self.encode(text, split_special_tokens=True)
            escaped = json.dumps(text, ensure_ascii=False)[1:-1]
            normalized = re.sub(r"\s+", " ", text) if any(
                instructions[i][1] for i in fields) else ""
            variants = (escaped,)
            if normalized and normalized != text:
                variants += (json.dumps(normalized, ensure_ascii=False)[1:-1],)
            for index in fields:
                parts, normalize = instructions[index]
                yield Field(row, index, text, normalized if normalize else "",
                            parts[0] + source + footer, parts[1] + source + footer,
                            len(parts[0]), len(parts[1]),
                            variants if normalize else (escaped,))

    def prepare(self, batch):
        """Compile each short document grammar once per batch."""
        grammars = {}
        for item in batch:
            item.grammar = self.schema
            if len(item.text) <= 4096:
                key = item.text, item.normalized or item.text
                if key not in grammars:
                    grammars[key] = self.compiler.compile_grammar(source_grammar(*key))
                item.grammar = grammars[key]
        return batch

    def prepared(self, state, fields):
        """Compile the next batch during the current batch's GPU passes."""
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = None
            for batch in batches(state, fields):
                ready = pending.result() if pending else None
                pending = pool.submit(self.prepare, batch)
                if ready:
                    yield ready
            if pending:
                yield pending.result()

    def extract(self, state, initial, stats, policy):
        limit = min(MAX_PROMPT, state.chunk_tokens)
        pending = (initial,)
        for retry in (False, True):
            again = []
            for batch in pending:
                for i, value in self.generate(state, batch, stats, policy):
                    item = batch[i]
                    span = source_span(item.text, value, item.normalized)
                    if span:
                        yield item, span
                    elif (not retry and (value is not None or self.retry_null)
                          and len(item.retry) <= limit):
                        item.prompt, item.prefix = item.retry, item.retry_prefix
                        again.append(item)
                        stats["retries"] += 1
                    elif value is not None:
                        stats["ungrounded"] += 1
                        record_failure(item, "ungrounded")
            pending = batches(state, again)

    def generate(self, state, batch, stats, policy):
        arena = state.loaded_model.arena
        stats["batches"] += 1
        stats["max_batch"] = max(stats["max_batch"], len(batch))
        groups = []
        parents = {}
        prefixes = [item.share_key(arena.page_tokens) for item in batch]
        counts = Counter(prefixes)
        with ExitStack() as stack:
            for i, item in enumerate(batch):
                size = len(item.prompt)
                prefix = prefixes[i]
                shared = len(prefix) if counts[prefix] > 1 else 0
                parent = parents.get(prefix) if shared else None
                start = shared if parent else 0
                key = ("clairic", i)
                points = (shared,) if shared and not start else ()
                got = arena.acquire(key, size + LIMIT, tokens=size, extension=True,
                                    parent=(parent, start) if parent else None,
                                    share_points=points)
                if got is None:
                    raise RuntimeError("Cannot allocate Clairic answer pages")
                stack.callback(arena.release, got[0])
                parents.setdefault(prefix, got[0])
                stats["input_tokens"] += size
                stats["cached_tokens"] += start
                stats["kv_hits"] += int(bool(start))
                groups.append(dict(key=key, prefix=item.prompt[start:-1], f=size - 1,
                                   start=start,
                                   borrow_key=parent.key if parent else None,
                                   share_points=points, suffixes=[item.prompt[-1:]],
                                   write_suffix_tokens=1))
            budget = min(VERIFY_ROWS, state.chunk_tokens)
            yield from self.decode(state.loaded_model, batch, groups, stats,
                                   policy, budget)

    def draft(self, item, tokens, cap):
        """Propose source tokens only after the model starts a JSON string."""
        cap = min(cap, LIMIT - len(tokens) - 1)
        if cap <= 0 or not tokens:
            return [], 0
        raw = self.tokenizer.decode(tokens, skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
        rest, num_streams = continuation(item.sources, raw, cap)
        if not rest:
            return [], num_streams
        return self.encode(rest, split_special_tokens=True)[:cap], num_streams

    def project(self, hidden):
        """Produce one vocabulary row per greedy or speculative check."""
        return torch.nn.functional.linear(hidden, self.output)

    def choose(self, logits, checks):
        """Select the highest scoring token allowed by each matcher."""
        from quail.backends.quail.executor.masked_argmax import masked_argmax

        mask = xgr.allocate_token_bitmask(len(checks), len(self.output))
        self.matcher.batch_fill_next_token_bitmask(checks, mask)
        return masked_argmax(logits, mask.to(logits.device)).tolist()

    def decode(self, loaded, batch, groups, stats, policy, budget):
        active = list(range(len(batch)))
        matchers = [xgr.GrammarMatcher(item.grammar) for item in batch]
        tokens = [[] for _ in batch]
        committed = [0] * len(batch)
        complete = set()
        while active:
            plans = []
            checks = []
            indices = []
            cursor = 0
            items = [batch[i] for i in active]
            drafts = (self.draft(item, tokens[i], policy.specs[item.index].draft_tokens)
                      for item, i in zip(items, active, strict=True))
            candidates, num_streams = zip(*drafts, strict=True)
            written = [len(tokens[i]) for i in active]
            room = budget - sum(max(1, len(tokens[i]) - committed[i]) for i in active)
            sizes = policy.sizes(items, written, num_streams,
                                 list(map(len, candidates)), room)
            for i, candidate, size in zip(active, candidates, sizes, strict=True):
                current = matchers[i]
                checks.append(current)
                proposal = []
                for token in candidate[:size]:
                    child = current.fork()
                    if not child.accept_token(token):
                        break
                    current = child
                    checks.append(child)
                    proposal.append(token)
                plans.append(proposal)
                if tokens[i]:
                    at = committed[i]
                    feed = tokens[i][at:]
                    groups.append(dict(key=("clairic", i), f=len(batch[i].prompt) + at,
                                       suffixes=[feed + proposal], read_all_rows=True,
                                       write_suffix_tokens=len(feed)))
                    committed[i] = len(tokens[i])
                    cursor += len(feed) - 1
                indices.extend(range(cursor, cursor + len(proposal) + 1))
                cursor += len(proposal) + 1
                if proposal:
                    stats["draft_rounds"] += 1
                    stats["proposed_tokens"] += len(proposal)
                    stats["max_draft"] = max(stats["max_draft"], len(proposal))
            with ExitStack() as stack:
                chunk = pack_chunk(torch, loaded.arena, groups,
                                   attention_mode="unified", resources=stack)
                if cursor > len(indices):
                    chunk.final_indices = chunk.final_indices.index_select(
                        0, torch.tensor(indices, device="cuda"))
                hidden = forward_chunk(loaded.pipeline, loaded.arena, chunk)
                stats["chunks"] += 1
                stats["fresh_tokens"] += chunk.tokens
                chosen = self.choose(self.project(hidden), checks)
            groups = []
            remaining = []
            cursor = 0
            for i, proposal, n in zip(active, plans, num_streams, strict=True):
                count = len(proposal) + 1
                confirmed = verified(chosen[cursor:cursor + count], proposal)
                if proposal:
                    policy.observe(batch[i].index, n, len(confirmed) > 1)
                    stats["accepted_tokens"] += len(confirmed) - 1
                for token in confirmed:
                    if not matchers[i].accept_token(token):
                        raise ValueError("Clairic generated an invalid JSON token")
                    if token == self.eos:
                        complete.add(i)
                        break
                    tokens[i].append(token)
                cursor += count
                if i not in complete and len(tokens[i]) < LIMIT:
                    remaining.append(i)
                else:
                    policy.ended[batch[i].index, len(tokens[i])] += 1
            active = remaining
        for i, ids in enumerate(tokens):
            if i not in complete:
                stats["incomplete"] += 1
                record_failure(batch[i], "incomplete")
                continue
            raw = self.tokenizer.decode(ids, skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
            yield i, json.loads(raw)


def batches(state, fields):
    """Reserve two checkpoints per answer and one per prefix with borrowers."""
    arena = state.loaded_model.arena
    if arena.num_state_slots < 2:
        raise ValueError("Clairic needs two recurrent checkpoint slots")
    batch, pages, tokens, slots = [], 0, 0, 0
    counts = Counter()
    for item in fields:
        size = len(item.prompt)
        cost = arena.pages_needed(size + LIMIT)
        if size > min(state.chunk_tokens, MAX_PROMPT) or cost > arena.free_pages:
            raise ValueError(f"Clairic prompt of {size} tokens exceeds batch budget")
        prefix = item.share_key(arena.page_tokens)
        needed = 2 + int(bool(prefix) and counts[prefix] == 1)
        if (len(batch) == MAX_BATCH or tokens + size > state.chunk_tokens
                or pages + cost > arena.free_pages
                or slots + needed > arena.num_state_slots):
            yield batch
            batch, tokens, pages, slots = [], 0, 0, 0
            counts.clear()
            needed = 2
        batch.append(item)
        counts[prefix] += 1
        slots += needed
        pages += cost
        tokens += size
    if batch:
        yield batch


def record_failure(item, reason):
    path = trace_path()
    if path:
        digest = hashlib.sha256(item.text.encode()).hexdigest()
        with open(path, "a", encoding="utf-8") as output:
            print(json.dumps(dict(source=digest, field=item.index, reason=reason)),
                  file=output)


@torch.inference_mode()
def execute_clairic(state, nodes, inputs, context):
    """Extract grounded text with one retry for ungrounded output."""
    loaded = state.loaded_model
    if not hasattr(loaded.model, "clairic"):
        loaded.model.clairic = Clairic(loaded)
    decoder = loaded.model.clairic
    ids, requested = extraction_inputs(nodes, inputs, context)
    answers = [[None] * len(ids) for _ in nodes]
    offsets = [[None] * len(ids) for _ in nodes]
    policy = DraftPolicy([node.spec for node in nodes], state.knee_rows)
    stats = dict(batches=0, max_batch=0, draft_rounds=0, max_draft=0,
                 chunks=0, fresh_tokens=0, cached_tokens=0, kv_hits=0,
                 input_tokens=0,
                 retries=0, incomplete=0, ungrounded=0,
                 proposed_tokens=0, accepted_tokens=0)
    start = time.perf_counter()
    fields = decoder.fields(nodes, requested)
    with closing(decoder.prepared(state, fields)) as ready:
        for initial in ready:
            for item, span in decoder.extract(state, initial, stats, policy):
                offsets[item.index][item.row] = span
                answers[item.index][item.row] = item.text[slice(*span)]
    stats["gpu_s"] = time.perf_counter() - start
    results = {}
    for node, values, spans in zip(nodes, answers, offsets, strict=True):
        spec = node.spec
        rows = extraction_rows(spec.alias, spec.name, spec.span_name,
                               ids, values, spans)
        metrics = NodeMetrics.from_scalars(dict(
            input_rows=len(ids), output_rows=len(ids),
            evaluated_documents=len(ids), **stats))
        results[node.node_id] = NodeResult({node.rows_port: rows}, metrics)
        stats = {}
    return results
