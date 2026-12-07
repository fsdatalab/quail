from dataclasses import dataclass

from quail.physical.plan import Refusal
from quail.specs import MODELS


def resolve_model(name: str, models=None):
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
    model: str
    device: str
    gpus: int = 1
    backend: str = "quail"
    gpu_timing: bool = False
    canvas_draws: int = 4
    attention: str | None = None
