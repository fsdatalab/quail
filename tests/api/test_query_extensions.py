"""Query execution with custom providers and extensions."""

import pyarrow as pa
import pyarrow.parquet as pq
from helpers.sessions import TOKENIZER, encoder
from modal._serialization import deserialize, serialize

import quail
from quail.api import execute as runtime
from quail.execution.metrics import NodeMetrics, NodeResult, RunResult
from quail.execution.result import filter_answer_table
from quail.execution.types import PhysicalResponse, export_physical_outputs
from quail.physical import AiFilter, Scan
from quail.physical.plan import graph_from_envelope


def test_query_scans_provider_and_preserves_extension_objects(
    tmp_path, monkeypatch
):
    path = tmp_path / "documents.parquet"
    pq.write_table(pa.table({
        "id": ["a", "b"],
        "body": ["first document", "second document"],
        "unused": [1, 2],
    }), path)
    session = quail.Session(
        quail.EngineConfig(gpus=1, model="qwen3-4b-fp8", backend="quail",
                           device="h100-sxm"),
        tokenizer=TOKENIZER,
    )
    calls = []

    def execute(physical):
        calls.append("execute")
        assert "extensions" not in physical.plan
        assert physical.plan["device"] == session.config.device
        graph = graph_from_envelope(physical.plan)
        source = next(node for node in graph.nodes if isinstance(node, Scan))
        documents = physical.inputs[source.input_id].documents
        assert [list(document) for document in documents] == [
            encoder()("first document"), encoder()("second document")]
        filter_node = next(node for node in graph.nodes if isinstance(node, AiFilter))
        run = RunResult(None, {filter_node.node_id: NodeResult({
            "rows:d": [0],
            "filter_answers:d": filter_answer_table(
                "d", [0, 1], [filter_node.written_position] * 2, [True, False]),
        })}, NodeMetrics())
        return PhysicalResponse(
            export_physical_outputs(graph, run),
            {"wall_s": 1.0, "boot_s": 0.0, "fresh_tokens": 4},
        )

    original = runtime.execute_query
    # Query.run binds execute_query at import, so patch it there
    monkeypatch.setattr(
        "quail.api.query.execute_query",
        lambda q, physical_executor=None: original(q, physical_executor=execute))

    session.register(
        "documents", quail.DocumentProvider.from_parquet(path, id_col="id")
    )
    response = session.sql(
        "SELECT d.id FROM documents d WHERE AI_FILTER(PROMPT('keep {0}', d.body))"
    ).run()
    materialized = quail.QueryResult.from_table(response.collect(), response.report)
    materialized.plan = response.plan
    materialized.node_metrics = response.node_metrics
    received = deserialize(serialize(materialized), None)

    assert response.collect().to_pydict() == {"d.id": ["a"]}
    assert response.report["fresh_tokens"] == 4
    assert calls == ["execute"]
    assert received.collect().equals(response.collect())
    assert received.plan == response.plan
    assert received.node_metrics == response.node_metrics
    session.close()


def test_extension_registration_rollback_and_custom_backend(monkeypatch):
    import sys
    import types

    import pytest

    from quail.api.execute import _execute_physical
    from quail.builtins import built_in_registry
    from quail.execution.types import PhysicalRequest, document_input
    from quail.extensions import PhysicalRule
    from quail.physical import ExtensionNode, OutputPort, PhysicalGraph, PortRef
    from quail.physical.plan import PhysicalPlan

    class ExampleBackend:
        name = "test.example"

        def execute_request(self, context):
            nodes = [node.node_id for node in context.graph.nodes]
            return PhysicalResponse({}, {"backend": self.name, "nodes": nodes})

    module = types.ModuleType("test_quail_extension")
    module.register_quail_extension = lambda reg: (
        reg.register_backend(ExampleBackend()),
        reg.register_physical_rule(PhysicalRule("custom_rule")),
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    registry = built_in_registry().load_extension(module)
    assert "custom_rule" in registry.rules

    bad = types.ModuleType("test_failed_extension")
    bad.register_quail_extension = lambda reg: (
        reg.register_physical_rule(PhysicalRule("added")),
        reg.register_physical_rule(PhysicalRule("custom_rule")),
    )
    monkeypatch.setitem(sys.modules, bad.__name__, bad)
    with pytest.raises(ValueError, match="duplicate physical_rule"):
        registry.load_extension(bad)
    assert "added" not in registry.rules

    scan = Scan(node_id="input:d", alias="d", input_id="d", num_documents=2)
    plan = PhysicalPlan(model="qwen3-4b-fp8", device="h100-sxm", gpus=1,
                        backend=ExampleBackend.name, nodes=(scan,))
    request = PhysicalRequest(
        plan.to_envelope(), {"d": document_input(pa.array([[1], [2]]))})
    response = _execute_physical(request, registry)
    assert response.metrics == {"backend": "test.example", "nodes": ["input:d"]}

    node = ExtensionNode(
        "test.custom", "custom",
        outputs=(OutputPort("rows:d", quail.physical.ValueType.ROWS, schema=("d",)),),
        alias="d", input_id="d")
    graph = PhysicalGraph((node,), PortRef("custom", "rows:d"))
    assert PhysicalGraph.from_json(graph.to_json()) == graph


def test_worker_loads_extension_modules_for_a_custom_model(monkeypatch):
    import sys
    import types
    from pathlib import Path

    from helpers.oracle import Oracle, finish

    from quail.extensions import ExtensionRegistry
    from quail.specs import qwen3_spec

    config = Path(__file__).parents[1] / "fixtures/qwen3_configs/qwen3-4b-fp8.json"
    spec = qwen3_spec("custom-qwen3-4b", "Example/Custom-Qwen3-4B", config=config)
    child = types.ModuleType("test_custom_qwen3_child_extension")
    child.register_quail_extension = lambda registry: registry.register_model(spec)
    parent = types.ModuleType("test_custom_qwen3_extension")
    parent.register_quail_extension = (
        lambda registry: registry.load_extension(child.__name__)
    )
    monkeypatch.setitem(sys.modules, child.__name__, child)
    monkeypatch.setitem(sys.modules, parent.__name__, parent)

    registry = ExtensionRegistry.with_built_ins().load_extension(parent.__name__)
    oracle = Oracle(filters={"d": {"keep": [True, False]}})
    with quail.Session(
        quail.EngineConfig(model=spec.name, device="h100-sxm"),
        tokenizer=TOKENIZER,
        registry=registry,
    ) as session:
        session.register(
            "documents",
            pa.table({
                "id": ["a", "b"],
                "body": ["first document", "second document"],
            }),
            id_col="id",
        )
        result = finish(
            session.sql(
                "SELECT d.id FROM documents d "
                "WHERE AI_FILTER(PROMPT('keep {0}', d.body))"
            ),
            oracle,
        )
    assert result.collect().to_pydict() == {"d.id": ["a"]}
