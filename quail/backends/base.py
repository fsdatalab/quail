from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

from quail.physical import PhysicalNode
from quail.specs import DeviceSpec, ModelSpec, SupportResult


@dataclass(frozen=True)
class GpuContext:
    gpu_index: int
    gpus: int
    model: ModelSpec
    device: DeviceSpec
    query_settings: Mapping[str, Any]


@dataclass(frozen=True)
class BackendExecutionContext:
    request: Any
    graph: Any
    registry: Any
    gpus: int
    runtime_state: dict[Any, Any]


class ModelExecution(Protocol):
    def execute(
        self,
        node: PhysicalNode,
        inputs: Mapping[str, Any],
    ) -> Any: ...


class ModelBackend(Protocol):
    name: str
    engine_name: str
    reads_document_text: bool
    locates_answers_in_text: bool

    def supports(
        self,
        model: ModelSpec,
        device: DeviceSpec,
        gpus: int,
    ) -> SupportResult: ...

    def start(self, context: GpuContext) -> ModelExecution: ...

    def execute_request(
        self,
        context: BackendExecutionContext,
    ) -> Any:
        ...

    def release_request(self, state: dict[Any, Any]) -> None:
        ...
