from __future__ import annotations

BACKBONE_ARCHITECTURE = "Decision2ForCausalLM"
BACKBONE_MODULE = "quail.backends.quail.executor.models.decision2_vllm"


def register_backbone() -> None:
    from vllm import ModelRegistry

    if BACKBONE_ARCHITECTURE not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            BACKBONE_ARCHITECTURE, f"{BACKBONE_MODULE}:{BACKBONE_ARCHITECTURE}")
