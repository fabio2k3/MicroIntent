"""Orquestador determinista (etapa 3): ES CÓDIGO, NO UN MODELO, y es el mismo
para todos los pipelines.

Dado (herramienta, valores crudos extraídos, perfil del usuario):
  1. completa los parámetros vacíos, en este orden de prioridad:
       mensaje  >  memoria del usuario (``Param.memory_key``)  >  valor por defecto (``Param.default``);
  2. normaliza y valida contra el esquema;
  3. calcula M (obligatorios sin valor válido), los ordena por criticidad;
  4. formula UNA pregunta con plantilla.

Nunca inventa valores: lo que no está ni en la consulta, ni en la memoria, ni es un valor por
defecto declarado en el esquema, queda en M. Cada argumento de salida lleva su procedencia
(``contracts.PROVENANCES``).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from .contracts import PROV_DEFAULT, PROV_MEMORY, PROV_MESSAGE, PROVENANCES, Result
from .elicitation import build_question, rank_missing
from .memory import UserProfile
from .schema import ToolCatalog
from .validation import is_empty, validate_args


class Orchestrator:
    def __init__(self, catalog: ToolCatalog) -> None:
        self.catalog = catalog

    def finalize(self, tool_name: str, raw_values: Dict[str, Any],
                 profile: Optional[UserProfile] = None,
                 sources: Optional[Dict[str, str]] = None) -> Result:
        """Convierte los valores crudos de la extracción en un ``Result``.

        Parámetros
        ----------
        tool_name : herramienta ya elegida por el decider.
        raw_values : valores crudos devueltos por el extractor (``Extraction.values``).
        profile : perfil del usuario para completar con memoria; ``None`` si no hay.
        sources : procedencia de los valores de ``raw_values`` cuando no vienen del mensaje actual,
            ``{parámetro: origen}`` con origen en ``PROVENANCES``. Por defecto todos son
            ``"message"``. Sirve para que un rastreador de diálogo marque como ``"answer"`` los
            valores que el usuario dio al responder una pregunta.
        """
        tool = self.catalog.get(tool_name)
        sources = sources or {}
        bad = {o for o in sources.values() if o not in PROVENANCES}
        if bad:
            raise ValueError(f"procedencia desconocida: {sorted(bad)}; válidas: {list(PROVENANCES)}")

        values = {k: v for k, v in raw_values.items() if k in tool.param_names}
        provenance: Dict[str, str] = {k: sources.get(k, PROV_MESSAGE) for k, v in values.items() if not is_empty(v)}

        for p in tool.params:
            if not is_empty(values.get(p.name)):
                continue
            if profile is not None and p.memory_key:
                stored = profile.get(p.memory_key)
                if not is_empty(stored):
                    values[p.name] = stored
                    provenance[p.name] = PROV_MEMORY
                    continue
            if p.default is not None:
                values[p.name] = p.default
                provenance[p.name] = PROV_DEFAULT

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
