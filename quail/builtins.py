import _quail_native

from quail.backends import QuailBackend
from quail.backends.quail import quail_runtimes
from quail.baselines import register_baselines
from quail.execution.runtimes import built_in_runtimes
from quail.extensions import ExtensionRegistry, LogicalRule, PhysicalRule
from quail.specs import DEVICES, MODELS

LOGICAL_RULES = tuple(_quail_native.LOGICAL_RULES)
PHYSICAL_RULES = tuple(_quail_native.PHYSICAL_RULES)
DERIVE_OPTIONS = (
    "derive.inline_predicates",
    "derive.row_limit",
    "derive.field_pruning",
    "derive.precondition",
)


def logical_rules_without(name: str) -> tuple[str, ...]:
    if name not in DERIVE_OPTIONS:
        return tuple(rule for rule in LOGICAL_RULES if rule != name)
    kept = tuple(option for option in DERIVE_OPTIONS if option != name)
    rules = []
    for rule in LOGICAL_RULES:
        rules.extend(kept if rule == "derive" else (rule,))
    return tuple(rules)


def built_in_registry(logical_rules=LOGICAL_RULES,
                      physical_rules=None) -> ExtensionRegistry:
    registry = ExtensionRegistry()
    for model in MODELS.values():
        registry.register_model(model)
    for device in DEVICES.values():
        registry.register_device(device)
    registry.register_backend(QuailBackend())
    for name in logical_rules:
        registry.register_logical_rule(LogicalRule(name))
    for name in PHYSICAL_RULES if physical_rules is None else physical_rules:
        registry.register_physical_rule(PhysicalRule(name))
    for runtimes in (built_in_runtimes(), quail_runtimes()):
        for runtime_key, runtime in runtimes.items():
            registry.register_runtime(runtime, key=runtime_key)
    return register_baselines(registry)
