"""Decider passes over fresh documents or retained document checkpoints."""

from itertools import groupby

import numpy as np
import torch

from quail.backends.quail.executor.label_stages import _softmax
from quail.backends.quail.executor.locate import DeciderPass, batches, packed
from quail.backends.quail.executor.model_operator import ColumnOperator, ModelOperator
from quail.backends.quail.executor.pass_groups import GroupAnswers, node_question
from quail.backends.quail.executor.readout import AsyncDecisionChoices
from quail.backends.quail.executor.stages import Stage
from quail.physical import AiClassify, AiFilter, AiScore


def _width(node):
    return len(node.spec.labels) if isinstance(node, AiClassify) else 2


class DeciderGroup:
    """Read one marker per question, sharing the backbone across the group."""

    def __init__(self, state, members):
        self.state = state
        self.questions = [node_question(member) for member in members]
        self.suffixes = [
            np.asarray(q.state_tail + q.tokens, dtype=np.int64)
            for q in self.questions
        ]
        self.widths = [_width(member) for member in members]
        self.filters = [
            (i, member.negated) for i, member in enumerate(members)
            if isinstance(member, AiFilter) and member.answer is None
        ]

    def _decode(self, logits, result):
        for i, question in enumerate(self.questions):
            scores = logits[:, i, :self.widths[i]]
            if question.kind == "yes_no":
                values = scores[:, 1] - scores[:, 0]
            elif question.kind == "score":
                values = _softmax(scores)[:, 1]
            else:
                values = _softmax(scores)
            result.answers.append(values)
        return result

    @torch.inference_mode()
    def ask(self, prefixes, stop_groups=None, limit=None, num_key_survivors=1):
        """Ask every question in the group, stopping early on LIMIT or stop groups."""
        loaded = self.state.loaded_model
        count = len(prefixes)
        width = max(self.widths)
        early_stop = limit is not None or stop_groups is not None
        if not early_stop:
            result = GroupAnswers(
                np.arange(count), [],
                [count * len(q) for q in self.suffixes])
            documents = (DeciderPass(i, prefix, self.suffixes)
                         for i, prefix in enumerate(prefixes))
            parts = []
            events = []
            timed = (bool(getattr(self.state, "gpu_timing", False))
                     and torch.cuda.is_available())
            for batch in batches(self.state, documents):
                with packed(self.state, batch) as chunk:
                    if timed:
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e0.record()
                    hidden = loaded.pipeline.forward_chunk(chunk)
                    parts.append(loaded.decision_head.logits(hidden, width))
                    if timed:
                        e1.record()
                        events.append((e0, e1))
                    result.tokens += chunk.tokens
                    result.chunks += 1
            shape = (count, len(self.questions), width)
            logits = (torch.cat(parts).view(shape).cpu().numpy() if count
                      else np.empty(shape, dtype=np.float32))
            if events:
                torch.cuda.synchronize()
                result.gpu_s = sum(
                    e0.elapsed_time(e1) for e0, e1 in events) / 1000.0
            return self._decode(logits, result)
        return self._ask_stopping(prefixes, width, stop_groups, limit,
                                  num_key_survivors)

    def _ask_stopping(self, prefixes, width, stop_groups, limit, num_key_survivors):
        loaded = self.state.loaded_model
        use_cuda = torch.cuda.is_available()
        stopped = set()
        group_counts = {}
        answered = []
        logit_chunks = []
        events = []
        available = []
        num_survivors = 0
        tokens = 0
        chunks = 0
        timed = bool(getattr(self.state, "gpu_timing", False)) and use_cuda
        cursor = 0
        total = 0 if limit is not None and limit <= 0 else len(prefixes)
        num_questions = len(self.questions)

        def launch(batch):
            with packed(self.state, batch) as chunk:
                e0 = torch.cuda.Event(enable_timing=True) if timed else None
                e1 = torch.cuda.Event(enable_timing=True) if timed else None
                if timed:
                    e0.record()
                hidden = loaded.pipeline.forward_chunk(chunk)
                logits_gpu = loaded.decision_head.logits(hidden, width).view(
                    len(batch), num_questions, width)
                if timed:
                    e1.record()
                    events.append((e0, e1))
                count = len(batch)
                if use_cuda and logits_gpu.is_cuda:
                    host = available.pop() if available else None
                    if (host is None or host.shape[0] < count
                            or host.shape[1:] != logits_gpu.shape[1:]
                            or host.dtype != logits_gpu.dtype):
                        host = torch.empty(logits_gpu.shape,
                                           dtype=logits_gpu.dtype,
                                           pin_memory=True)
                    host[:count].copy_(logits_gpu, non_blocking=True)
                    done = torch.cuda.Event()
                    done.record()
                else:
                    host, done = logits_gpu.cpu(), None
            return batch, host, count, done, chunk.tokens

        def finish(entry, *, consume=True):
            nonlocal num_survivors, tokens, chunks
            batch, host, count, done, chunk_tokens = entry
            if done is not None:
                done.synchronize()
            tokens += chunk_tokens
            chunks += 1
            if not consume:
                if done is not None:
                    available.append(host)
                return False
            batch_logits = host[:count].numpy()
            if done is not None:
                batch_logits = batch_logits.copy()
                available.append(host)
            passed_mask = np.ones(count, dtype=bool)
            for i, negated in self.filters:
                passed_mask &= (
                    batch_logits[:, i, 1] > batch_logits[:, i, 0]) != negated
            if stop_groups is None:
                if limit is None:
                    answered.extend(document.row for document in batch)
                    num_survivors += int(passed_mask.sum())
                    logit_chunks.append(batch_logits)
                    return False
                remaining = limit - num_survivors
                if remaining <= 0:
                    return True
                if not self.filters:
                    num_kept = min(count, remaining)
                    answered.extend(
                        document.row for document in batch[:num_kept])
                    num_survivors += num_kept
                    logit_chunks.append(batch_logits[:num_kept])
                    return num_survivors >= limit
                survivor_offsets = np.flatnonzero(passed_mask)
                if len(survivor_offsets) >= remaining:
                    num_kept = int(survivor_offsets[remaining - 1]) + 1
                    answered.extend(
                        document.row for document in batch[:num_kept])
                    num_survivors += remaining
                    logit_chunks.append(batch_logits[:num_kept])
                    return True
                answered.extend(document.row for document in batch)
                num_survivors += len(survivor_offsets)
                logit_chunks.append(batch_logits)
                return False
            num_kept = count
            for row_offset, document in enumerate(batch):
                answered.append(document.row)
                if passed_mask[row_offset]:
                    num_survivors += 1
                    key = stop_groups[document.row]
                    group_counts[key] = group_counts.get(key, 0) + 1
                    if group_counts[key] >= num_key_survivors:
                        stopped.add(key)
                    if limit is not None and num_survivors >= limit:
                        num_kept = row_offset + 1
                        break
            logit_chunks.append(batch_logits[:num_kept])
            return limit is not None and num_survivors >= limit

        while cursor < total:
            if limit is not None:
                remaining = max(1, limit - num_survivors)
                if not self.filters:
                    max_documents = remaining
                elif not answered:
                    max_documents = max(remaining * 2, 16)
                else:
                    rate = max(num_survivors / len(answered), 0.1)
                    max_documents = max(remaining, int(-(-remaining // rate)))
            else:
                max_documents = None
            window = []
            while cursor < total and (
                    max_documents is None or len(window) < max_documents):
                if stop_groups is None or stop_groups[cursor] not in stopped:
                    window.append(DeciderPass(cursor, prefixes[cursor], self.suffixes))
                cursor += 1
            if not window:
                break
            reached = False
            if stop_groups is None:
                pending = None
                for batch in batches(self.state, window):
                    launched = launch(batch)
                    if pending is not None and finish(pending):
                        finish(launched, consume=False)
                        pending = None
                        reached = True
                        break
                    pending = launched
                if pending is not None:
                    reached = finish(pending)
            else:
                for batch in batches(self.state, window):
                    batch = [document for document in batch
                             if stop_groups[document.row] not in stopped]
                    if not batch:
                        continue
                    if finish(launch(batch)):
                        reached = True
                        break
            if reached:
                break
        num_answered = len(answered)
        shape = (num_answered, num_questions, width)
        logits = (np.concatenate(logit_chunks, axis=0) if logit_chunks
                  else np.empty(shape, dtype=np.float32))
        if events:
            torch.cuda.synchronize()
        gpu_s = (sum(e0.elapsed_time(e1) for e0, e1 in events) / 1000.0
                 if events else 0.0)
        result = GroupAnswers(
            np.asarray(answered, dtype=np.int64), [],
            [num_answered * len(q) for q in self.suffixes],
            tokens=tokens, gpu_s=gpu_s, chunks=chunks)
        return self._decode(logits, result)


def group_columns(state, operators):
    """Keep filters and dependent columns separate at the planner's pass boundaries."""
    def key(operator):
        if len(operator.nodes) == 1 and operator.precondition_gate is None:
            node = operator.nodes[0]
            if isinstance(node, (AiClassify, AiScore)) and node.pass_group >= 0:
                return node.pass_group
        return operator

    result = []
    for _, group in groupby(operators, key):
        members = list(group)
        result.append(members[0] if len(members) == 1
                      else DeciderColumns(state, members))
    return result


class DeciderColumns(ColumnOperator, ModelOperator):
    """Branch each question from the same checkpoint and read all markers together."""

    def __init__(self, state, members):
        self.members = members
        self.costs = [0] * len(members)
        self.nodes = tuple(member.node for member in members)
        stages = [member.stages[0] for member in members]
        widths = [_width(node) for node in self.nodes]
        head = state.loaded_model.decision_head
        readout = AsyncDecisionChoices(state.torch, head, num_options=max(widths))

        def decide(anchor, row):
            for i, stage in enumerate(stages):
                scores = row[i, :widths[i]]
                if isinstance(self.nodes[i], AiScore):
                    scores = _softmax(scores)[1:]
                stage.decide(anchor, scores)
            return True

        self.stages = [Stage(
            suffixes=[stage.frame + list(stage.suffixes[0]) for stage in stages],
            readout=readout, decide=decide, together=True,
            label=" + ".join(stage.label for stage in stages))]

    def column_values(self, index, positions):
        return self.members[index].column_values(0, positions)

    def settle(self, document, survived, row):
        for member in self.members:
            member.settle(document, survived, row)

    def take_finished(self):
        return [table for member in self.members for table in member.take_finished()]

    def read_answers(self, every):
        self.costs = [member.read_answers(every) for member in self.members]
        return sum(self.costs)

    def close(self, tokens, spans, stats, offset):
        self.costs[0] += tokens - sum(self.costs)
        results = {}
        for member, cost in zip(self.members, self.costs, strict=True):
            results.update(member.close(cost, spans, stats, offset))
            spans, stats = [], {}
        return results

    def results(self):
        return {key: value for member in self.members
                for key, value in member.results().items()}

    def keep_results(self, results):
        for member in self.members:
            member.keep_results(results)
