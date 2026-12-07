import json
from collections.abc import Mapping
from dataclasses import asdict, fields, is_dataclass

import _quail_native

from quail.physical.plan import Refusal


def _json(value) -> str:
    return json.dumps(value, default=str)


def _shown(value):
    if isinstance(value, Mapping):
        return {str(key): _shown(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], Mapping):
        return [_shown(item) for item in value]
    return str(value)


def _metrics(node_metrics) -> dict:
    return {
        node_id: ([(field.name, getattr(measured, field.name))
                   for field in fields(measured)]
                  if is_dataclass(measured) else list(dict(measured).items()))
        for node_id, measured in node_metrics.items()
    }


def _model_spec(model: str):
    from quail.specs import MODELS

    spec = MODELS.get(model)
    return None if spec is None else asdict(spec)


def explain(logical, operators, physical, *, verbose: bool = False, result=None,
            usd_per_hour: float | None = None, rules=None) -> str:
    request = {
        "logical": logical,
        "operators": json.loads(operators),
        "verbose": verbose,
        "usd_per_hour": usd_per_hour,
        "rules": (None if rules is None
                  else [[rule.name, rule.kind] for rule in rules]),
    }
    if isinstance(physical, Refusal):
        request["refusal"] = asdict(physical)
    else:
        request["physical"] = {
            "backend": physical.backend, "model": physical.model,
            "device": physical.device, "gpus": physical.gpus,
            "settings": list(physical.settings.items()),
            "shown_settings": [(name, _shown(value))
                               for name, value in physical.settings.items()],
            "graph": json.loads(physical.graph.to_json()),
            "estimates": list((physical.estimates or {}).items()),
        }
        request["model_spec"] = _model_spec(physical.model)
        if result is not None:
            request["run"] = {"report": result.report,
                              "metrics": _metrics(result.node_metrics)}
    return _quail_native.explain_plan(_json(request))


def physical_tree(graph, *, verbose: bool = False, node_metrics=None,
                  report=None) -> str:
    request = {
        "tree_only": True,
        "verbose": verbose,
        "physical": {"graph": json.loads(graph.to_json())},
        "run": {"report": report or {},
                "metrics": _metrics(node_metrics or {})},
    }
    return _quail_native.explain_plan(_json(request))
