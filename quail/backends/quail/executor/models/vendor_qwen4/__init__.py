# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the vLLM project.
"""Registration entry point for vendored Qwen4 MoE config and model loader.

Vendored from:
- vllm-project/vllm@937ab3837e (PR #71659)
- huggingface/transformers@08641c5b43

Remove this package once Quail updates its vLLM and transformers pins to
releases with native Qwen4 MoE support.
"""

from __future__ import annotations

MODEL_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"
MODEL_MODULE = "quail.backends.quail.executor.models.vendor_qwen4.model"

_REGISTERED = False


def register_qwen4() -> None:
    """Register vendored Qwen4 MoE configs and model with transformers and vLLM."""
    global _REGISTERED
    if _REGISTERED:
        return
    from transformers import AutoConfig
    from vllm import ModelRegistry
    from vllm.transformers_utils import config as vllm_config

    from .config import (
        Qwen4MoeConfig,
        Qwen4MoeTextConfig,
        Qwen4MoeVisionConfig,
    )

    for model_type, cls in (
        ("qwen4_moe", Qwen4MoeConfig),
        ("qwen4_moe_text", Qwen4MoeTextConfig),
        ("qwen4_moe_vision", Qwen4MoeVisionConfig),
    ):
        AutoConfig.register(model_type, cls, exist_ok=True)
        vllm_config._CONFIG_REGISTRY[model_type] = cls
    ModelRegistry.register_model(
        MODEL_ARCHITECTURE, f"{MODEL_MODULE}:{MODEL_ARCHITECTURE}"
    )
    _REGISTERED = True


__all__ = ["MODEL_ARCHITECTURE", "MODEL_MODULE", "register_qwen4"]
