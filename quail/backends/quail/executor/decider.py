"""Decider questions that need the entire document and question in one pass."""

import time

import numpy as np
import torch

from quail.backends.quail.executor.label_stages import _softmax
from quail.backends.quail.executor.locate import DeciderPass, batches, packed
from quail.backends.quail.executor.pass_groups import GroupAnswers, node_question
from quail.physical import AiClassify


class DeciderGroup:
    """Read one marker per question, sharing the backbone across the group."""

    def __init__(self, state, members):
        self.state = state
        self.questions = [node_question(member) for member in members]
        self.suffixes = [q.state_tail + q.tokens for q in self.questions]
        self.widths = [len(m.spec.labels) if isinstance(m, AiClassify) else 2
                       for m in members]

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
