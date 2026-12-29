"""One forward pass per model architecture.

ModelSpec.arch names the file; build_pipeline picks it. Adding an
architecture is adding a file here and a registry line.
"""

from quail.backends.quail.executor.models.base import ModelPipeline
from quail.backends.quail.executor.models.diffusion_gemma import (
    DiffusionGemmaPipeline,
)
from quail.backends.quail.executor.models.gemma4 import Gemma4Pipeline
from quail.backends.quail.executor.models.lfm2 import Lfm2Pipeline
from quail.backends.quail.executor.models.lfm3 import Lfm3Pipeline
from quail.backends.quail.executor.models.qwen3 import Qwen3Pipeline
from quail.backends.quail.executor.models.qwen3_5 import Qwen35Pipeline
from quail.backends.quail.executor.models.qwen3_omni import Qwen3OmniPipeline
from quail.backends.quail.executor.models.qwen4 import Qwen4Pipeline

PIPELINES = {"qwen3": Qwen3Pipeline,
             "qwen3_5": Qwen35Pipeline,
             "qwen3_omni": Qwen3OmniPipeline,
             "qwen4": Qwen4Pipeline,
             "lfm2": Lfm2Pipeline,
             "lfm3": Lfm3Pipeline,
             "gemma4": Gemma4Pipeline,
             "diffusion_gemma": DiffusionGemmaPipeline}


def supported_archs() -> frozenset:
    return frozenset(PIPELINES)


def build_pipeline(spec, model, arena, **kwargs) -> ModelPipeline:
    """Build the forward pass for spec.arch over a loaded model and arena."""
    try:
        cls = PIPELINES[spec.arch]
    except KeyError:
        raise ValueError(
            f"no forward pass for architecture {spec.arch!r}; "
            f"known: {sorted(PIPELINES)}") from None
    mask = "document_isolated" if spec.bidirectional else "causal"
    if mask not in cls.masks:
        raise ValueError(f"the {spec.arch} forward pass runs only the "
                         f"{', '.join(cls.masks)} mask, not {spec.name}'s "
                         f"{mask}")
    return cls(model, arena, spec=spec, **kwargs)


__all__ = ["ModelPipeline", "PIPELINES", "build_pipeline", "supported_archs"]
