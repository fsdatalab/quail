from __future__ import annotations

from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper


class Decision2ForCausalLM(Qwen3ForCausalLM):
    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"": "model."})

    def load_weights(self, weights):
        loader = AutoWeightsLoader(
            self, skip_prefixes=(["lm_head."] if self.config.tie_word_embeddings
                                 else None))
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
