"""Cloudflare Clairic's parallel-ar-json-scalar-v1 text protocol on Quail.

Prompt and grounding rules adapted from Cloudflare/clairic, Apache-2.0.
"""

import hashlib
import json
import os
import re
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoTokenizer

from quail.backends.quail.executor.chunk import pack_chunk
from quail.backends.quail.executor.extract.trace import trace_path
from quail.backends.quail.executor.model_operator import input_staging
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
from quail.common.tokens import Tokenizer
from quail.execution.metrics import NodeMetrics, NodeResult
from quail.execution.rows import extraction_rows
from quail.specs.files import tokenizer_file_in

LIMIT = 256
MAX_PROMPT = 65273
MAX_BATCH = 16
VERIFY_ROWS = 256
TOP_K = 128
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
_NEEDS_ESCAPE = re.compile(r'[\x00-\x1f"\\\x80-\U0010ffff]')


def encode_source(text: str) -> tuple[bytes, bytearray, int]:
    """JSON-escape text to UTF-8 bytes with character boundaries and nonblank end."""
    if not text:
        return b"", bytearray(b"\x01"), 0
    if not _NEEDS_ESCAPE.search(text):
        raw = text.encode("ascii")
        return raw, bytearray(b"\x01") * (len(raw) + 1), len(text.rstrip())
    escaped = {}
    parts = []
    for char in text:
        encoded = escaped.get(char)
        if encoded is None:
            encoded = json.dumps(char, ensure_ascii=False)[1:-1].encode("utf-8")
            escaped[char] = encoded
        parts.append(encoded)
    raw = b"".join(parts)
    boundaries = bytearray(len(raw) + 1)
    offset = 0
    nonblank_end = 0
    boundaries[0] = 1
    for char, part in zip(text, parts, strict=True):
        offset += len(part)
        boundaries[offset] = 1
        if not char.isspace():
            nonblank_end = offset
    return raw, boundaries, nonblank_end


def _closing_quote_index(prefix: bytes, piece: bytes) -> int:
    """Return the first unescaped quote offset in piece, or -1 if none."""
    position = piece.find(b'"')
    if position < 0:
        return -1
    joined = prefix + piece
    base = len(prefix)
    while position >= 0:
        backslashes = 0
        cursor = base + position - 1
        while cursor >= 0 and joined[cursor] == 92:
            backslashes += 1
            cursor -= 1
        if backslashes % 2 == 0:
            return position
        position = piece.find(b'"', position + 1)
    return -1


def _has_boundary_match(sources, needle: bytes, need_end: bool) -> bool:
    """Return whether needle matches at a live character boundary in sources."""
    length = len(needle)
    for source, boundaries, nonblank_end in sources:
        if nonblank_end <= 0:
            continue
        position = source.find(needle)
        while 0 <= position < nonblank_end:
            if boundaries[position] and (not need_end or boundaries[position + length]):
                return True
            position = source.find(needle, position + 1)
    return False


def _is_nonblank_json_body(body: bytes) -> bool:
    """Return whether a JSON-escaped body decodes to nonblank text."""
    try:
        return bool(json.loads(b'"' + body + b'"').strip())
    except ValueError:
        return False


def _transition(sources, raw: bytes, piece: bytes) -> tuple[bool, bytes, bool]:
    """Validate and advance JSON string or null state by one token's bytes."""
    if not piece:
        return False, raw, False
    if not raw:
        if piece == b"null":
            return True, b"null", True
        if b"null".startswith(piece):
            return True, piece, False
        if not piece.startswith(b'"'):
            return False, raw, False
        rest = piece[1:]
        if not rest:
            if any(nonblank_end > 0 for _, _, nonblank_end in sources):
                return True, b'"', False
            return False, raw, False
        prefix = b""
        piece = rest
    elif raw[0] == 110:
        joined = raw + piece
        if joined == b"null":
            return True, b"null", True
        if b"null".startswith(joined):
            return True, joined, False
        return False, raw, False
    else:
        prefix = raw[1:]
    quote = _closing_quote_index(prefix, piece)
    if quote < 0:
        joined = prefix + piece
        if _has_boundary_match(sources, joined, False):
            return True, b'"' + joined, False
        return False, raw, False
    if quote != len(piece) - 1:
        return False, raw, False
    body = prefix + piece[:-1]
    if not body:
        return False, raw, False
    if _has_boundary_match(sources, body, True) and _is_nonblank_json_body(body):
        return True, b'"' + body + b'"', True
    return False, raw, False


class SourceVocabulary:
    """Byte-level token index for exact O(1)-setup JSON substring masking."""

    def __init__(self, token_bytes, eos: int):
        self.eos = int(eos)
        cleaned = []
        null_tokens = {b"": [], b"n": [], b"nu": [], b"nul": []}
        open_quote_tokens = []
        trie = {}
        for token, piece in enumerate(token_bytes):
            if token == self.eos or not piece:
                cleaned.append(None)
                continue
            raw = bytes(piece)
            cleaned.append(raw)
            for prefix, bucket in null_tokens.items():
                if b"null".startswith(prefix + raw):
                    bucket.append(token)
            if raw == b'"':
                open_quote_tokens.append(token)
            node = trie
            for byte in raw:
                child = node.get(byte)
                if child is None:
                    child = {}
                    node[byte] = child
                node = child
            entries = node.get(-1)
            if entries is None:
                node[-1] = [token]
            else:
                entries.append(token)
        self.token_bytes = tuple(cleaned)
        self.null_tokens = {key: tuple(values) for key, values in null_tokens.items()}
        self.open_quote_tokens = tuple(open_quote_tokens)
        self.trie = trie

    def _walk_trie(self, root, source: bytes, boundaries: bytearray,
                   start: int, prefix_len: int, allowed: set):
        node = root
        limit = len(source)
        offset = start
        while offset < limit:
            node = node.get(source[offset])
            if node is None:
                break
            offset += 1
            entries = node.get(-1)
            if entries is not None:
                allowed.update(entries)
            if boundaries[offset] and prefix_len + (offset - start) > 0:
                close = node.get(34)
                if close is not None:
                    close_entries = close.get(-1)
                    if close_entries is not None:
                        allowed.update(close_entries)

    def allowed_tokens(self, matcher: "SourceMatcher") -> list[int]:
        """Return every vocabulary token allowed from matcher's current state."""
        if matcher.done:
            return [self.eos]
        raw = matcher.raw
        if not raw:
            allowed = set(self.null_tokens[b""])
            if any(nonblank_end > 0 for _, _, nonblank_end in matcher.sources):
                allowed.update(self.open_quote_tokens)
                quote_root = self.trie.get(34)
                if quote_root is not None:
                    for source, boundaries, nonblank_end in matcher.sources:
                        for position in range(nonblank_end):
                            if boundaries[position]:
                                self._walk_trie(
                                    quote_root, source, boundaries,
                                    position, 0, allowed)
            return sorted(token for token in allowed if matcher.allows(token))
        if raw[0] == 110:
            return list(self.null_tokens.get(raw, ()))
        prefix = raw[1:]
        prefix_len = len(prefix)
        allowed = set()
        if not prefix_len:
            for source, boundaries, nonblank_end in matcher.sources:
                for position in range(nonblank_end):
                    if boundaries[position]:
                        self._walk_trie(
                            self.trie, source, boundaries, position, 0, allowed)
        else:
            close_root = self.trie.get(34)
            close_entries = (None if close_root is None
                             else close_root.get(-1))
            for source, boundaries, nonblank_end in matcher.sources:
                if nonblank_end <= 0:
                    continue
                position = source.find(prefix)
                while 0 <= position < nonblank_end:
                    if boundaries[position]:
                        end = position + prefix_len
                        if boundaries[end] and close_entries is not None:
                            allowed.update(close_entries)
                        self._walk_trie(
                            self.trie, source, boundaries,
                            end, prefix_len, allowed)
                    position = source.find(prefix, position + 1)
        return sorted(token for token in allowed if matcher.allows(token))


class SourceMatcher:
    """Exact JSON string-or-null matcher constrained to source substrings."""

    def __init__(self, vocab: SourceVocabulary, sources, raw: bytes = b"",
                 done: bool = False):
        self.vocab = vocab
        self.sources = sources
        self.raw = raw
        self.done = done

    def fork(self) -> "SourceMatcher":
        return SourceMatcher(self.vocab, self.sources, self.raw, self.done)

    def allows(self, token: int) -> bool:
        if self.done:
            return token == self.vocab.eos
        if token < 0 or token >= len(self.vocab.token_bytes):
            return False
        piece = self.vocab.token_bytes[token]
        if piece is None:
            return False
        return _transition(self.sources, self.raw, piece)[0]

    def accept_token(self, token: int) -> bool:
        if self.done:
            return token == self.vocab.eos
        if token < 0 or token >= len(self.vocab.token_bytes):
            return False
        piece = self.vocab.token_bytes[token]
        if piece is None:
            return False
        ok, next_raw, next_done = _transition(self.sources, self.raw, piece)
        if not ok:
            return False
        self.raw = next_raw
        self.done = next_done
        return True

    def accept_string(self, text: str) -> bool:
        """Accept raw UTF-8 bytes one byte at a time, for byte-vocab tests."""
        for byte in text.encode("utf-8"):
            if not self.accept_token(byte):
                return False
        return True


def source_span(text, value, normalized):
    """Map a nonblank string back to the earliest matching source span."""
    if not value or not value.strip():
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
    source_bytes: tuple = ()
    rows: tuple = ()

    def share_key(self, page_tokens):
        length = min(self.prefix, len(self.prompt) - 2)
        return tuple(self.prompt[:length // page_tokens * page_tokens])


def continuation(sources, raw, cap):
    """Count overlapping source positions and follow the first matching prefix."""
    if not raw.startswith('"') or len(raw) < 4 or raw.endswith('"'):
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
        if room <= 0 or not any(available):
            return np.zeros(len(items), dtype=np.int64)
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


def _staging_for(state):
    """Return InputStaging when running on CUDA with a bound QueryExecutionState."""
    if not torch.cuda.is_available():
        return None
    if not hasattr(state, "torch") or not hasattr(state.loaded_model, "input_staging"):
        return None
    return input_staging(state)


class Clairic:
    """The tokenizer and source-substring vocabulary shared by a worker's fields."""

    def __init__(self, loaded):
        retry = os.environ.get("QUAIL_CLAIRIC_RETRY", "ungrounded")
        if retry not in ("all", "ungrounded"):
            raise ValueError(f"Unknown Clairic retry policy {retry!r}")
        self.retry_null = retry == "all"
        model = loaded.model
        self.spec = loaded.model_spec
        model_dir = model.quail_vllm_config.model_config.model
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, local_files_only=True)
        self.eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.output = model.quail_full_head
        raw_bytes = Tokenizer(tokenizer_file_in(model_dir)).token_bytes()
        special_ids = set(self.tokenizer.all_special_ids)
        vocab_size = len(self.output)
        token_bytes = [
            None if (token in special_ids or token == self.eos
                     or token >= len(raw_bytes) or not raw_bytes[token])
            else raw_bytes[token]
            for token in range(vocab_size)
        ]
        self.vocab = SourceVocabulary(token_bytes, self.eos)
        self._topk_host = None

    def _topk_buffer(self, rows: int, width: int):
        if (self._topk_host is None or self._topk_host.shape[0] < rows
                or self._topk_host.shape[1] != width):
            capacity = max(rows, MAX_BATCH * 4)
            self._topk_host = torch.empty(
                (capacity, width), dtype=torch.int32, pin_memory=True)
        return self._topk_host[:rows]

    def encode(self, text, *, split_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=False,
                                     split_special_tokens=split_special_tokens)

    def _encode_batch(self, texts):
        if len(texts) == 1:
            return [self.encode(texts[0], split_special_tokens=True)]
        return self.tokenizer(
            texts, add_special_tokens=False, return_attention_mask=False,
            split_special_tokens=True)["input_ids"]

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
        grouped = _deduplicated_fields(requested)
        if not grouped:
            return
        sources = self._encode_batch([text for text, _ in grouped])
        per_field = [[] for _ in nodes]
        for (text, field_rows), source in zip(grouped, sources, strict=True):
            raw_source = encode_source(text)
            escaped = raw_source[0].decode("utf-8")
            normalized = re.sub(r"\s+", " ", text) if any(
                instructions[index][1] for index, _ in field_rows) else ""
            variants = (escaped,)
            byte_variants = (raw_source,)
            if normalized and normalized != text:
                norm_source = encode_source(normalized)
                variants += (norm_source[0].decode("utf-8"),)
                byte_variants += (norm_source,)
            for index, rows in field_rows:
                parts, normalize = instructions[index]
                per_field[index].append(Field(
                    rows[0], index, text, normalized if normalize else "",
                    parts[0] + source + footer, parts[1] + source + footer,
                    len(parts[0]), len(parts[1]),
                    variants if normalize else (escaped,),
                    byte_variants if normalize else (raw_source,), rows=rows))
        for group in per_field:
            yield from group

    def extract(self, state, initial, stats, policy):
        arena = state.loaded_model.arena
        limit = min(MAX_PROMPT, state.chunk_tokens)
        pending = (initial,)
        for retry in (False, True):
            again = []
            for batch in pending:
                generated = list(self.generate(state, batch, stats, policy))
                for i, value in generated:
                    item = batch[i]
                    span = source_span(item.text, value, item.normalized)
                    if span:
                        yield item, span
                    elif (not retry and (value is not None or self.retry_null)
                          and len(item.retry) <= limit
                          and arena.pages_needed(len(item.retry) + LIMIT)
                          <= arena.free_pages):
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
                got = arena.acquire(key, size + LIMIT, tokens=size,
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
            yield from self.decode(state, batch, groups, stats, policy, budget)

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

    def choose(self, logits, checks, *, end_event=None):
        """Select the highest scoring token allowed by each matcher."""
        if all(check.done for check in checks):
            if end_event is not None:
                end_event.record()
            return [self.eos] * len(checks)
        width = min(TOP_K, logits.shape[1])
        top_ids = logits.topk(width, dim=-1).indices.to(torch.int32)
        if end_event is not None:
            end_event.record()
        if top_ids.is_cuda:
            host = self._topk_buffer(len(checks), width)
            host.copy_(top_ids, non_blocking=False)
            candidates = host.tolist()
        else:
            candidates = top_ids.tolist()
        chosen = []
        for row, (check, top_row) in enumerate(
                zip(checks, candidates, strict=True)):
            if check.done:
                chosen.append(self.eos)
                continue
            picked = None
            for token in top_row:
                if check.allows(token):
                    picked = token
                    break
            if picked is None:
                allowed = self.vocab.allowed_tokens(check)
                if not allowed:
                    raise ValueError("Clairic matcher has no allowed tokens")
                index = torch.tensor(
                    allowed, dtype=torch.int64, device=logits.device)
                picked = allowed[
                    int(logits[row].index_select(0, index).argmax().item())]
            chosen.append(picked)
        return chosen

    def decode(self, state, batch, groups, stats, policy, budget):
        loaded = state.loaded_model
        staging = _staging_for(state)
        timed = (bool(getattr(state, "gpu_timing", False))
                 and torch.cuda.is_available())
        active = list(range(len(batch)))
        matchers = [SourceMatcher(self.vocab, item.source_bytes) for item in batch]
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
                                   attention_mode="unified", resources=stack,
                                   staging=staging)
                if cursor > len(indices):
                    row_indices = (
                        staging.copy("clairic_indices",
                                     np.asarray(indices, dtype=np.int64), torch.int64)
                        if staging is not None
                        else torch.tensor(indices, device=chunk.final_indices.device))
                    chunk.final_indices = chunk.final_indices.index_select(
                        0, row_indices)
                e0 = torch.cuda.Event(enable_timing=True) if timed else None
                e1 = torch.cuda.Event(enable_timing=True) if timed else None
                if timed:
                    e0.record()
                hidden = forward_chunk(loaded.pipeline, loaded.arena, chunk)
                logits = self.project(hidden)
                chosen = self.choose(logits, checks, end_event=e1)
                if timed:
                    e1.synchronize()
                    stats["gpu_s"] += e0.elapsed_time(e1) / 1000.0
                stats["chunks"] += 1
                stats["fresh_tokens"] += chunk.tokens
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
    """Reserve one checkpoint per answer and one per prefix with borrowers."""
    arena = state.loaded_model.arena
    if arena.num_state_slots < 1:
        raise ValueError("Clairic needs a recurrent checkpoint slot")
    batch, pages, tokens, slots = [], 0, 0, 0
    counts = Counter()
    for item in fields:
        size = len(item.prompt)
        cost = arena.pages_needed(size + LIMIT)
        if size > min(state.chunk_tokens, MAX_PROMPT) or cost > arena.free_pages:
            raise ValueError(f"Clairic prompt of {size} tokens exceeds batch budget")
        prefix = item.share_key(arena.page_tokens)
        needed = 1 + int(bool(prefix) and counts[prefix] == 1)
        if (len(batch) == MAX_BATCH or tokens + size > state.chunk_tokens
                or pages + cost > arena.free_pages
                or slots + needed > arena.num_state_slots):
            yield batch
            batch, tokens, pages, slots = [], 0, 0, 0
            counts.clear()
            needed = 1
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


def _deduplicated_fields(requested):
    """Group duplicate texts and field indices while preserving first-seen order."""
    by_text = {}
    for row, text, fields in requested:
        entry = by_text.setdefault(text, {})
        for index in fields:
            entry.setdefault(index, []).append(row)
    return [
        (text, tuple((index, tuple(rows)) for index, rows in entry.items()))
        for text, entry in by_text.items()
    ]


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
                 input_tokens=0, gpu_s=0.0,
                 retries=0, incomplete=0, ungrounded=0,
                 proposed_tokens=0, accepted_tokens=0)
    for initial in batches(state, decoder.fields(nodes, requested)):
        for item, span in decoder.extract(state, initial, stats, policy):
            value = item.text[slice(*span)]
            for target in item.rows or (item.row,):
                offsets[item.index][target] = span
                answers[item.index][target] = value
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
