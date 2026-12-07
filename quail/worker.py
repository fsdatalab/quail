import sys

from quail.api.engine import Engine, engine_description
from quail.backends.quail.worker import main
from quail.builtins import built_in_registry


def worker_registry(extensions):
    registry = built_in_registry()
    for module in extensions:
        registry.load_extension(module)
    return registry


def describe(config: dict) -> dict:
    engine = Engine.open(config["model"], config["device"], config["gpus"],
                         config["backend"])
    try:
        return engine_description(engine)
    finally:
        engine.close()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), worker_registry, describe)
