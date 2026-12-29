"""The engine configuration a session runs on."""

from dataclasses import dataclass

from quail.physical.plan import Refusal
from quail.specs import MODELS


def resolve_model(name: str, models=None):
    """Return a ModelSpec by name, or a Refusal if unknown."""
    if models is None:
        models = MODELS
    if name in models:
        return models[name]
    return Refusal(
        reasons=(f"unknown model {name!r}; registered models: "
                 f"{sorted(models)}",),
        constraint="unknown_model", needed=1, available=0, unit="specs")


@dataclass(frozen=True, kw_only=True)
class EngineConfig:
    """Top-level engine configuration.

    `model` and `device` have no defaults: they name the hardware and
    weights the query runs on. `gpus` counts model copies on one host.
    `decider_attention` chooses how grouped follow-ups read surviving
    documents. `native` recomputes them. `two_block` reuses document KV
    and recurrent state from the filter. `image_max_pixels` caps each
    image's pixels (default: 512 visual tokens for plain images, model
    ceiling for PDF pages from `AI.PDF_PAGES`).
    """
    model: str
    device: str
    gpus: int = 1
    backend: str = "quail"
    gpu_timing: bool = False
    canvas_draws: int = 4
    attention: str | None = None
    decider_attention: str | None = None
    image_max_pixels: int | None = None
