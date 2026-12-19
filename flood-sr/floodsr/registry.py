from collections.abc import Callable
from typing import Any

from floodsr.errors import UnknownNameError

_REGISTRIES: dict[str, dict[str, Any]] = {"model": {}, "preparer": {}, "dataset": {}}


def _register(kind: str, name: str) -> Callable[[Any], Any]:
    def deco(obj: Any) -> Any:
        _REGISTRIES[kind][name] = obj
        return obj

    return deco


def _get(kind: str, name: str) -> Any:
    table = _REGISTRIES[kind]
    if name not in table:
        raise UnknownNameError(f"unknown {kind} '{name}', known: {sorted(table)}")
    return table[name]


def register_model(name: str):
    return _register("model", name)


def get_model_cls(name: str):
    return _get("model", name)


def register_preparer(source: str):
    return _register("preparer", source)


def get_preparer(source: str):
    return _get("preparer", source)


def register_dataset(source: str):
    return _register("dataset", source)


def get_dataset_cls(source: str):
    return _get("dataset", source)
