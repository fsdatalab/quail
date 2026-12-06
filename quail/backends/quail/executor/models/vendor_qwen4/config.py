# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Copyright contributors to the vLLM project.
"""Vendored Qwen4 MoE configuration classes for transformers 5.15 and vLLM 0.29.

Adapted from:
- huggingface/transformers@08641c5b43
  (src/transformers/models/qwen4_moe/configuration_qwen4_moe.py)
- vllm-project/vllm@937ab3837e (PR #71659, vllm/transformers_utils/config.py)

Delete this package once Quail pins transformers and vLLM releases that
include native Qwen4MoeConfig and Qwen4MoeForConditionalGeneration support.
"""

from __future__ import annotations

from typing import Any, ClassVar

from transformers import PretrainedConfig
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLVisionConfig,
)
from vllm.transformers_utils.configs.qwen3_next import Qwen3NextConfig

_QSA_FIELDS = (
    "indexer_n_heads",
    "indexer_kv_heads",
    "indexer_head_dim",
    "indexer_budget",
    "indexer_compress_ratio",
)


class Qwen4MoeVisionConfig(Qwen3VLVisionConfig):
    """Vision encoder configuration for Qwen4 MoE checkpoints."""

    model_type = "qwen4_moe_vision"
    base_config_key = "vision_config"


class Qwen4MoeTextConfig(Qwen3NextConfig):
    """Language backbone configuration for Qwen4 MoE checkpoints."""

    model_type = "qwen4_moe_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["past_key_values"]
    ignore_keys_at_rope_validation = {"mrope_section", "mrope_interleaved"}

    def __init__(
        self,
        hc_lowrank: int = 320,
        ple_layer_ids: list[int] | None = None,
        ple_embed_dim: int | None = None,
        ple_conv_kernel_size: int = 4,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ngram_vocab_size_base: int = 20_000_000,
        make_ngram_vocab_size_divisible_by: int = 128,
        output_gate_type: str = "sigmoid",
        rope_parameters: dict[str, Any] | None = None,
        layer_types: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        num_streams = int(kwargs.pop("hc_count", 4))
        if num_streams <= 1:
            raise ValueError(f"Qwen4 MoE requires hc_count > 1, got {num_streams}")
        if rope_parameters is not None:
            if kwargs.get("rope_scaling") is None:
                kwargs["rope_scaling"] = rope_parameters
            if kwargs.get("rope_theta") is None and "rope_theta" in rope_parameters:
                kwargs["rope_theta"] = rope_parameters["rope_theta"]
            if (kwargs.get("partial_rotary_factor") is None
                    and "partial_rotary_factor" in rope_parameters):
                kwargs["partial_rotary_factor"] = rope_parameters[
                    "partial_rotary_factor"
                ]
        rope_scaling = kwargs.get("rope_scaling")
        rope_theta = kwargs.get("rope_theta", 10_000_000.0)
        if layer_types is not None:
            layer_types = [
                "full_attention" if kind == "indexed_attention" else kind
                for kind in layer_types
            ]
        super().__init__(layer_types=layer_types, **kwargs)
        normalized_rope = self.rope_parameters
        self.rope_scaling = rope_scaling or rope_parameters or normalized_rope
        self.rope_parameters = rope_parameters or normalized_rope
        self.rope_theta = rope_theta
        setattr(self, "hc_count", num_streams)
        self.hc_lowrank = int(hc_lowrank)
        self.ple_layer_ids = sorted(set(ple_layer_ids or []))
        self.ple_embed_dim = (
            self.hidden_size if ple_embed_dim is None else int(ple_embed_dim)
        )
        self.ple_conv_kernel_size = int(ple_conv_kernel_size)
        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.ngram_vocab_size_base = int(ngram_vocab_size_base)
        self.make_ngram_vocab_size_divisible_by = int(
            make_ngram_vocab_size_divisible_by
        )
        self.output_gate_type = output_gate_type
        self._validate_ple()
        self._validate_qsa()

    def _validate_ple(self) -> None:
        if self.hc_lowrank <= 0:
            raise ValueError(f"hc_lowrank must be positive, got {self.hc_lowrank}")
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(
                f"heads_per_ngram must be positive, got {self.heads_per_ngram}"
            )
        ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.ple_embed_dim <= 0 or self.ple_embed_dim % ngram_heads:
            raise ValueError(
                f"ple_embed_dim {self.ple_embed_dim} must be positive and "
                f"divisible by {ngram_heads}"
            )
        if self.ple_conv_kernel_size <= 0:
            raise ValueError("ple_conv_kernel_size must be positive")
        invalid = [
            layer_id for layer_id in self.ple_layer_ids
            if not 1 <= int(layer_id) <= self.num_hidden_layers
        ]
        if invalid:
            raise ValueError(
                f"ple_layer_ids {invalid} outside [1, {self.num_hidden_layers}]"
            )

    def _validate_qsa(self) -> None:
        configured = {name: getattr(self, name, None) for name in _QSA_FIELDS}
        if all(value is None for value in configured.values()):
            return
        missing = [name for name, value in configured.items() if value is None]
        if missing:
            raise ValueError(f"QSA config is missing required fields: {missing}")
        values = {name: int(value) for name, value in configured.items()}
        if any(value <= 0 for value in values.values()):
            raise ValueError(f"QSA config values must be positive: {values}")
        if values["indexer_kv_heads"] != 1:
            raise ValueError("QSA requires indexer_kv_heads=1")
        if values["indexer_budget"] % values["indexer_compress_ratio"] != 0:
            raise ValueError(
                "indexer_budget must be divisible by indexer_compress_ratio"
            )
        rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        if rotary_dim > values["indexer_head_dim"]:
            raise ValueError(
                f"QSA indexer_head_dim {values['indexer_head_dim']} < "
                f"rotary_dim {rotary_dim}"
            )

    @property
    def layers_block_type(self) -> list[str]:
        return [
            "attention" if kind == "full_attention" else kind
            for kind in self.layer_types
        ]

    @property
    def short_conv_layer_ids(self) -> list[int]:
        return sorted({int(layer_id) - 1 for layer_id in self.ple_layer_ids})

    @property
    def short_conv_state_shape(self) -> tuple[int, int] | None:
        if not self.short_conv_layer_ids:
            return None
        state_len = (self.ple_conv_kernel_size - 1) * self.ngram_size
        channels = self.hidden_size * int(getattr(self, "hc_count", 4))
        return channels, state_len

    @property
    def ngram_context_len(self) -> int:
        if not self.ple_layer_ids:
            return 0
        return max(int(self.ngram_size) - 1, 0)


class Qwen4MoeConfig(PretrainedConfig):
    """Top-level multimodal configuration for Qwen4 MoE checkpoints."""

    model_type = "qwen4_moe"
    sub_configs: ClassVar[dict[str, type[PretrainedConfig]]] = {
        "vision_config": Qwen4MoeVisionConfig,
        "text_config": Qwen4MoeTextConfig,
    }
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        text_config: Qwen4MoeTextConfig | dict[str, Any] | None = None,
        vision_config: Qwen4MoeVisionConfig | dict[str, Any] | None = None,
        image_token_id: int = 248056,
        video_token_id: int = 248057,
        vision_start_token_id: int = 248053,
        vision_end_token_id: int = 248054,
        tie_word_embeddings: bool = False,
        rope_parameters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if text_config is not None:
            kwargs.pop("split_ngram_parts", None)
        text_kwargs = (
            dict(kwargs)
            if text_config is None and "hidden_size" in kwargs
            and "num_hidden_layers" in kwargs
            else {}
        )
        if isinstance(vision_config, dict):
            self.vision_config = self.sub_configs["vision_config"](**vision_config)
        elif vision_config is None:
            self.vision_config = self.sub_configs["vision_config"]()
        else:
            self.vision_config = vision_config
        if isinstance(text_config, dict):
            self.text_config = self.sub_configs["text_config"](**text_config)
        elif text_config is None:
            self.text_config = self.sub_configs["text_config"](**text_kwargs)
        else:
            self.text_config = text_config
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.rope_parameters = rope_parameters or getattr(
            self.text_config, "rope_parameters", {}
        )
        super().__init__(**kwargs, tie_word_embeddings=tie_word_embeddings)


__all__ = ["Qwen4MoeConfig", "Qwen4MoeTextConfig", "Qwen4MoeVisionConfig"]
