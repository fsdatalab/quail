"""Decider passes over fresh documents or retained document checkpoints."""

import time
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

    @torch.inference_mode()
    def ask(self, prefixes):
        loaded = self.state.loaded_model
        count = len(prefixes)
        result = GroupAnswers(np.arange(count), [],
                              [count * len(q) for q in self.suffixes])
        documents = (DeciderPass(i, prefix, self.suffixes)
                     for i, prefix in enumerate(prefixes))
        width = max(self.widths)
        parts = []
        start = time.perf_counter()
        for batch in batches(self.state, documents):
            with packed(self.state, batch) as chunk:
                hidden = loaded.pipeline.forward_chunk(chunk)
                parts.append(loaded.decision_head.logits(hidden, width))
                result.tokens += chunk.tokens
                result.chunks += 1
        shape = (count, len(self.questions), width)
        logits = (torch.cat(parts).view(shape).cpu().numpy() if count
                  else np.empty(shape, dtype=np.float32))
        result.gpu_s = time.perf_counter() - start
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
        self.nodes = tuple(member.node for member in members)
        stages = [member.stages[0] for member in members]
        widths = [_width(node) for node in self.nodes]
        head = state.loaded_model.decision_head
        readout = AsyncDecisionChoices(state.torch, head, [0] * (max(widths) + 1))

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
