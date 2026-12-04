"""Elicitación: ordena los slots pendientes (cola de prioridad) y formula la
pregunta con plantillas deterministas. Un SLM para redactar la pregunta sería
una variante opcional que se enchufa aquí."""
from __future__ import annotations

from typing import Dict, List, Optional

from .schema import Tool


def rank_missing(tool: Tool, missing: List[str]) -> List[str]:
    order = {p.name: i for i, p in enumerate(tool.params)}
    return sorted(missing, key=lambda n: (tool.param(n).priority, order[n]))


def build_question(tool: Tool, ranked_missing: List[str], invalid: Dict[str, str]) -> Optional[str]:
    """Pregunta por UN slot a la vez (el más crítico)."""
    if not ranked_missing:
        return None
    p = tool.param(ranked_missing[0])
    base = p.question or f"¿Cuál es {p.description[:1].lower()}{p.description[1:]}?"
    if p.name in invalid:
        return f"No pude usar ese valor: {invalid[p.name]}. {base}"
    return base
