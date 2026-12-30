"""Tests that close_operators exports pass_work (including pass_sol_s) on all chains."""

from types import SimpleNamespace

from quail.backends.quail.executor.model_operator import close_operators
from quail.execution.metrics import NodeMetrics, NodeResult, scalar_node_metrics


class _DummyOp:
    def __init__(self, node_id: str, has_stage: bool = True, extension=None):
        self.node_id = node_id
        self.stages = [object()] if has_stage else []
        self._ext = dict(extension or {})

    def read_answers(self, _every):
        return 100

    def close(self, tokens, _spans, _stats, _offset):
        return {
            self.node_id: NodeResult(
                outputs={},
                metrics=NodeMetrics(fresh_tokens=tokens, extension=self._ext),
            )
        }

    def keep_results(self, _results):
        pass


def test_close_operators_attaches_pass_work_to_non_map_chain_head():
    head = _DummyOp("ai_filter:r", has_stage=True)
    tail = _DummyOp("ai_join:r", has_stage=True)
    stats = {
        "pass_work": {
            "passes": 3,
            "prefill_tokens": 4740,
            "pairs": 120000,
            "kv_read": 0,
            "sol_s": 0.0184,
        }
    }
    results = close_operators([head, tail], [[], []], [], 4740, stats)
    scalars = scalar_node_metrics(results)
    assert scalars["ai_filter:r"]["pass_sol_s"] == 0.018
    assert scalars["ai_filter:r"]["pass_passes"] == 3
    assert scalars["ai_filter:r"]["pass_prefill_tokens"] == 4740
    assert "pass_sol_s" not in scalars["ai_join:r"]


def test_close_operators_preserves_existing_map_pass_work():
    head = _DummyOp("ai-map:0", has_stage=True, extension={"pass_sol_s": 12.345})
    stats = {"pass_work": {"passes": 5, "sol_s": 99.999}}
    results = close_operators([head], [[]], [], 500, stats)
    scalars = scalar_node_metrics(results)
    assert scalars["ai-map:0"]["pass_sol_s"] == 12.345
    assert scalars["ai-map:0"]["pass_passes"] == 5
