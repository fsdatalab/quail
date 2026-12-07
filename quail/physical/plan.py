import json
from dataclasses import dataclass, field
from typing import Any, Mapping

import _quail_native

from quail.physical import PhysicalGraph, PortRef


@dataclass(frozen=True)
class Refusal:
    reasons: tuple
    constraint: str
    needed: float
    available: float
    unit: str


def refusal_from_fields(fields: dict) -> Refusal:
    return Refusal(**{**fields, "reasons": tuple(fields["reasons"])})


class RefusalError(RuntimeError):
    def __init__(self, refusal: Refusal):
        self.refusal = refusal
        super().__init__(
            f"{refusal.constraint}: needed {refusal.needed} "
            f"{refusal.unit}, available {refusal.available}. "
            + " ".join(refusal.reasons))


def _estimates(estimates: dict) -> dict:
    return {node_id: {key: tuple(value) if isinstance(value, list) else value
                      for key, value in entry.items()}
            for node_id, entry in estimates.items()}


def graph_from_envelope(envelope: Mapping[str, Any]) -> PhysicalGraph:
    text = json.dumps(envelope)
    _quail_native.read_and_write_plan(text)
    return PhysicalGraph.from_json(json.dumps(envelope["graph"]))


def plan_from_json(found: dict):
    if "refusal" in found:
        return refusal_from_fields(found["refusal"])
    envelope = found["envelope"]
    graph = PhysicalGraph.from_json(json.dumps(envelope["graph"]))
    settings = dict(envelope["settings"])
    if "candidates" in settings:
        settings["candidates"] = tuple(
            {**candidate, "rewrites": tuple(candidate["rewrites"])}
            for candidate in settings["candidates"])
    pricing = {"fields": found["fields"]} if "fields" in found else None
    return PhysicalPlan(
        model=envelope["model"], device=envelope["device"], gpus=envelope["gpus"],
        backend=envelope["backend"],
        estimated_seconds=found.get("estimated_seconds", 0.0),
        nodes=graph.nodes, settings=settings, root=graph.root,
        estimates=_estimates(found.get("estimates", {})), pricing=pricing,
        operators=found.get("operators"))


@dataclass(frozen=True)
class PhysicalPlan:
    model: str
    device: str
    gpus: int
    backend: str = "quail"
    estimated_seconds: float = 0.0
    nodes: tuple = ()
    settings: Mapping[str, Any] = field(default_factory=dict, repr=False)
    root: PortRef | None = None
    estimates: Mapping[str, Mapping[str, float]] = field(
        default_factory=dict, repr=False)
    pricing: Mapping[str, Any] | None = field(default=None, repr=False,
                                              compare=False)
    operators: str | None = field(default=None, repr=False, compare=False)
    graph: PhysicalGraph = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.nodes:
            raise ValueError("a physical plan needs at least one node")
        root = self.root or PortRef(
            self.nodes[-1].node_id, self.nodes[-1].outputs[0].name
        )
        graph = PhysicalGraph(tuple(self.nodes), root)
        graph.validate()
        object.__setattr__(self, "nodes", graph.nodes)
        object.__setattr__(self, "root", graph.root)
        object.__setattr__(self, "graph", graph)

    def to_envelope(self) -> dict:
        self.graph.validate_backend(self.backend)
        return {
            "backend": self.backend,
            "model": self.model,
            "device": self.device,
            "gpus": self.gpus,
            "settings": dict(self.settings),
            "graph": json.loads(self.graph.to_json()),
        }
