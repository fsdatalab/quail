from __future__ import annotations

from quail.backends.base import GpuContext
from quail.backends.quail.executor.operators import operator_types
from quail.backends.quail.executor.region import region_of
from quail.backends.quail.executor.state import LoadedModelState, QueryExecutionState
from quail.common.budgets import compute_knee
from quail.common.decode import DecodeCost


class QuailModelExecution:
    groups_operators = True

    def __init__(self, context: GpuContext):
        self.context = context
        self.loaded_model: LoadedModelState | None = None
        self._query: QueryExecutionState | None = None
        self.operator_types = operator_types()

    @property
    def query(self) -> QueryExecutionState:
        if self._query is None:
            raise RuntimeError("Quail model execution has no bound query")
        return self._query

    def bind_loaded_model(self, *, model, arena, pipeline,
                          decision_head=None, tokenizer=None) -> None:
        from quail.backends.quail.executor.extract import Vocabulary

        self.close()
        self.loaded_model = LoadedModelState(
            model=model, arena=arena, pipeline=pipeline,
            model_spec=self.context.model,
            decision_head=decision_head, tokenizer=tokenizer,
            vocabulary=None if tokenizer is None else Vocabulary(tokenizer))

    def close(self) -> None:
        self._query = None
        self.loaded_model = None

    def bind_query(self, *, torch, async_answers, answer_rows,
                   chunk_tokens: int, async_scores=None) -> None:
        loaded = self.loaded_model
        if loaded is None:
            raise RuntimeError("Quail model execution has no loaded model")
        device = getattr(self.context, "device", None)
        decode_cost = (None if device is None else DecodeCost.from_specs(
            self.context.model, device))
        self._query = QueryExecutionState(
            loaded_model=loaded,
            torch=torch,
            async_answers=async_answers,
            answer_rows=answer_rows,
            chunk_tokens=chunk_tokens,
            score_readout=async_scores,
            knee_rows=self._knee_rows(), decode_cost=decode_cost,
        )

    def _knee_rows(self) -> int:
        device = getattr(self.context, "device", None)
        return 0 if device is None else int(compute_knee(self.context.model, device))

    def execute_pipeline(self, nodes, inputs, context) -> dict:
        return region_of(self, context).run(nodes, inputs)

