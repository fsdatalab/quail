"""Run one DiffusionGemma forward pass with Quail's batching and KV.

A filter's or join's prompt ends with a fixed canvas token, and the
answer comes from TRUE/FALSE scores at that position. A classification
packs a seeded answer canvas and reads its first row. Canvas rows run
one denoising step with zero self-conditioning input, as vLLM's first
step does, through the self-conditioning module's output norm.
"""

import numpy as np

from quail.backends.quail.executor.attention import Engine
from quail.backends.quail.executor.models.gemma4 import Gemma4Pipeline
from quail.specs.base import CANVAS_SEED


def canvas_token_ids(vocab: int, tokens: int, seed: int = CANVAS_SEED) -> tuple:
    """Return fixed random canvas tokens for filter and join requests.

    The same tokens are reused for every document to keep answers reproducible.
    """
    rng = np.random.default_rng(seed)
    return tuple(int(i) for i in rng.integers(0, vocab, tokens))


class DiffusionGemmaPipeline(Gemma4Pipeline):
    """Forward passes for DiffusionGemma checkpoints loaded by vLLM.

    Args:
        model: vLLM's DiffusionGemmaForConditionalGeneration module.
        arena: KVArena with one pool per layer at that layer's KV
            geometry (spec.kv_shapes).
        spec: The ModelSpec, for the vocabulary size, the canvas
            length, and the denoising settings, which must match the
            checkpoint's.
        engine_class: Engine class, replaceable by tests.
    """

    def __init__(self, model, arena, *, spec, engine_class=Engine):
        super().__init__(model, arena, spec=spec, engine_class=engine_class)
        self.conditioning = model.self_conditioning
        self.canvas_ids = canvas_token_ids(spec.vocab, spec.canvas_tokens)
        self.canvas_answer_row = (spec.canvas_answer_row
                                  if spec.canvas_tokens else 0)

    def embedded_rows(self, chunk):
        """Every row's embedding, a canvas row's through the conditioning norm."""
        hidden = super().embedded_rows(chunk)
        canvas = chunk.meta.get("canvas")
        if canvas is not None:
            rows = canvas["rows"]
            x = hidden.index_select(0, rows)
            hidden.index_copy_(0, rows, self._norm(x, self.conditioning.post_norm))
        return hidden
