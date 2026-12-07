from __future__ import annotations

import json
from collections.abc import Callable

import _quail_native
import pyarrow as pa

from quail.api.execute import execute_query


def engine_description(engine) -> dict:
    from quail.api.query import backend_refusal
    from quail.physical.plan import RefusalError

    refusal = backend_refusal(engine.session)
    if refusal is not None:
        raise RefusalError(refusal)
    return {
        "turn": list(engine.turn), "layout": engine.layout,
        "rules": engine.rules, "tokenizer_file": engine.tokenizer_file,
        "settings": json.loads(engine.settings),
    }


class Engine:
    def __init__(self, session, physical_executor: Callable | None = None, *,
                 order: str | None = None, run_query: Callable | None = None,
                 owns_session: bool = False):
        self.session = session
        self._physical_executor = physical_executor
        self._order = order
        self._run_query = run_query
        self._owns_session = owns_session

    @classmethod
    def open(cls, model: str, device: str, gpus: int = 1,
             backend: str = "quail") -> Engine:
        from quail.api.config import EngineConfig
        from quail.api.session import Session

        config = EngineConfig(model=model, device=device, gpus=gpus, backend=backend)
        return cls(Session(config), owns_session=True)

    @property
    def turn(self) -> tuple[str, str]:
        return tuple(self.session.model.turn)

    @property
    def layout(self) -> str:
        return self.session.model.prompt_layout

    @property
    def rules(self) -> list[str]:
        return [rule.name for rule in self.session.registry.logical_rules.values()]

    @property
    def tokenizer_file(self) -> str:
        return self.session.tokenizer_file

    @property
    def settings(self) -> str | None:
        from quail.api.query import backend_refusal, planning_settings

        if backend_refusal(self.session) is not None:
            return None
        return json.dumps(planning_settings(self.session, self._order))

    def execute(self, planned: tuple[str, dict], tables: dict | None = None,
                on_rows: Callable | None = None, hint=None) -> pa.Table | None:
        from quail.api.region_inputs import region_query
        from quail.physical.plan import RefusalError, refusal_from_fields

        text, scans = planned
        found = json.loads(text)
        if "refusal" in found:
            raise RefusalError(refusal_from_fields(found["refusal"]))
        query = region_query(self.session, found["operators"],
                             logical=found.get("logical", ""), order=self._order,
                             tables=tables, keep_order=True,
                             region_id=found.get("region_id"))
        query.adopt_plan(found, scans)
        return self._run(query, on_rows, hint)

    def _run(self, query, on_rows: Callable | None = None,
             hint=None) -> pa.Table | None:
        if self._run_query is not None:
            table = self._run_query(query, on_rows, hint)
        else:
            table = execute_query(query, physical_executor=self._physical_executor,
                                  on_rows=on_rows, hint=hint).collect()
        return None if on_rows is not None else table

    def run_region(self, payload: str, tables: dict | None = None,
                   fetch: int | None = None) -> pa.Table:
        from quail.api.region_inputs import region_query

        found = json.loads(payload)
        operators = found["operators"]
        if fetch is not None:
            operators = _quail_native.limited_operators(operators, fetch)
        query = region_query(self.session, operators, logical=found["logical"],
                             order=self._order, tables=tables,
                             region_id=found.get("region_id"))
        return self._run(query)

    def close(self) -> None:
        if self._owns_session:
            self.session.close()
