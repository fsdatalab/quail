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
from quail.physical import AiClassify, AiScore


def _width(node):
    return len(node.spec.labels) if isinstance(node, AiClassify) else 2


class DeciderGroup:
    """Read one marker per question, sharing the backbone across the group."""

    def __init__(self, state, members):
        self.state = state
        self.questions = [node_question(member) for member in members]
        self.suffixes = [q.state_tail + q.tokens for q in self.questions]
        self.widths = [_width(member) for member in members]
        self.yes_no_indices = [
            i for i, question in enumerate(self.questions)
            if question.kind == "yes_no"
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
        stopped = set()
        group_counts = {}
        answered = []
        logit_chunks = []
        events = []
        num_survivors = 0
        tokens = 0
        chunks = 0
        timed = (bool(getattr(self.state, "gpu_timing", False))
                 and torch.cuda.is_available())
        cursor = 0
        total = 0 if limit is not None and limit <= 0 else len(prefixes)
        while cursor < total:
            if limit is not None:
                remaining = max(1, limit - num_survivors)
                if not self.yes_no_indices:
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
            for batch in batches(self.state, window):
                if stop_groups is not None:
                    batch = [document for document in batch
                             if stop_groups[document.row] not in stopped]
                    if not batch:
                        continue
                with packed(self.state, batch) as chunk:
                    if timed:
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e0.record()
                    hidden = loaded.pipeline.forward_chunk(chunk)
                    logits_gpu = loaded.decision_head.logits(hidden, width).view(
                        len(batch), len(self.questions), width)
                    if timed:
                        e1.record()
                        events.append((e0, e1))
                    batch_logits = logits_gpu.cpu().numpy()
                    tokens += chunk.tokens
                    chunks += 1
                num_kept = len(batch)
                for row_offset, document in enumerate(batch):
                    passed = all(
                        batch_logits[row_offset, i, 1] > batch_logits[row_offset, i, 0]
                        for i in self.yes_no_indices
                    )
                    answered.append(document.row)
                    if passed:
                        num_survivors += 1
                        if stop_groups is not None:
                            key = stop_groups[document.row]
                            group_counts[key] = group_counts.get(key, 0) + 1
                            if group_counts[key] >= num_key_survivors:
                                stopped.add(key)
                        if limit is not None and num_survivors >= limit:
                            num_kept = row_offset + 1
                            break
                logit_chunks.append(batch_logits[:num_kept])
                if limit is not None and num_survivors >= limit:
                    break
            if limit is not None and num_survivors >= limit:
                break
        num_answered = len(answered)
        shape = (num_answered, len(self.questions), width)
        logits = (np.concatenate(logit_chunks, axis=0) if logit_chunks
                  else np.empty(shape, dtype=np.float32))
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
