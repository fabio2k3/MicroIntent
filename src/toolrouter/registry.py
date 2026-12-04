"""Registro de técnicas por nombre, para armar pipelines desde un JSON de configuración.

    @register("decider", "setfit")
    class SetFitDecider(Decider): ...

    build("decider", "setfit", model="...")

Un spec es un nombre ("lexical") o {"name": ..., "kwargs": {...}}. Si un kwarg es a su
vez un dict con "name", se construye recursivamente del MISMO tipo (para cascadas e
híbridos):  {"name": "cascade", "kwargs": {"primary": {"name": "lexical"}, "fallback": {...}}}
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Union

_REG: Dict[str, Dict[str, type]] = {"decider": {}, "extractor": {}, "joint": {}}


def register(kind: str, name: str) -> Callable[[type], type]:
    def deco(cls: type) -> type:
        if name in _REG[kind]:
            raise ValueError(f"{kind} {name!r} ya registrado")
        cls.name = name  # type: ignore[attr-defined]
        _REG[kind][name] = cls
        return cls
    return deco


def available(kind: str) -> list:
    return sorted(_REG[kind])


def build(kind: str, name: str, **kwargs: Any):
    if name not in _REG[kind]:
        raise KeyError(f"{kind} {name!r} no existe. Disponibles: {available(kind)}")
    return _REG[kind][name](**kwargs)


def build_from_spec(kind: str, spec: Union[str, Dict[str, Any]]):
    if isinstance(spec, str):
        return build(kind, spec)
    kwargs = {}
    for k, v in spec.get("kwargs", {}).items():
        kwargs[k] = build_from_spec(kind, v) if isinstance(v, dict) and "name" in v else v
    return build(kind, spec["name"], **kwargs)
