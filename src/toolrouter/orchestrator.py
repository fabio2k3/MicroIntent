"""Orquestador determinista (etapa 3): ES CÓDIGO, NO UN MODELO, y es el mismo
para todos los pipelines.

Dado (herramienta, valores crudos extraídos, perfil del usuario):
  1. completa desde el perfil los parámetros vacíos que tienen ``memory_key``;
  2. normaliza y valida contra el esquema;
  3. calcula M (obligatorios sin valor válido), los ordena por criticidad;
  4. formula UNA pregunta con plantilla.

Nunca inventa valores: lo que no está ni en la consulta ni en memoria queda en M.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from .contracts import Result
from .elicitation import build_question, rank_missing
from .memory import UserProfile
from .schema import ToolCatalog
from .validation import is_empty, validate_args


class Orchestrator:
    def __init__(self, catalog: ToolCatalog) -> None:
        self.catalog = catalog

    def finalize(self, tool_name: str, raw_values: Dict[str, Any],
                 profile: Optional[UserProfile] = None) -> Result:
        tool = self.catalog.get(tool_name)
        values = {k: v for k, v in raw_values.items() if k in tool.param_names}
        provenance: Dict[str, str] = {k: "query" for k, v in values.items() if not is_empty(v)}

        if profile is not None:
            for p in tool.params:
                if p.memory_key and is_empty(values.get(p.name)):
                    stored = profile.get(p.memory_key)
                    if not is_empty(stored):
                        values[p.name] = stored
                        provenance[p.name] = "profile"

        args, invalid, missing = validate_args(tool, values)
        provenance = {k: v for k, v in provenance.items() if k in args}

        ranked = rank_missing(tool, missing)
        return Result(
            status="missing" if ranked else "complete",
            tool=tool_name,
            args=args,
            missing=ranked,
            invalid=invalid,
            question=build_question(tool, ranked, invalid),
            provenance=provenance,
        )
