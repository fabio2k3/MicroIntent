"""Políticas que COMPONEN componentes (no son modelos). Sirven para probar que el
contrato es suficiente: una cascada es un Decider y un híbrido es un Extractor,
así que el resto del sistema no se entera.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from .contracts import Context, Decision, Extraction
from .interfaces import Decider, Extractor
from .registry import register
from .schema import Tool, ToolCatalog
from .validation import is_empty


@register("decider", "cascade")
class CascadeDecider(Decider):
    """Cascada por incertidumbre: si ``primary`` tiene confianza < umbral, escala a ``fallback``.
    Lleva la cuenta de escalamientos: costo esperado = costo(primary) + tasa * costo(fallback)."""

    def __init__(self, primary: Decider, fallback: Decider, threshold: float = 0.7) -> None:
        self.primary, self.fallback, self.threshold = primary, fallback, threshold
        self.calls = 0
        self.escalations = 0

    def fit(self, train, catalog, dev=None):
        self.primary.fit(train, catalog, dev)
        self.fallback.fit(train, catalog, dev)

    def decide(self, query: str, catalog: ToolCatalog, ctx: Context) -> Decision:
        self.calls += 1
        d = self.primary.decide(query, catalog, ctx)
        if d.confidence >= self.threshold:
            d.meta["escalated"] = False
            return d
        self.escalations += 1
        d2 = self.fallback.decide(query, catalog, ctx)
        d2.meta["escalated"] = True
        return d2

    def cost_info(self) -> Dict[str, Any]:
        rate = self.escalations / self.calls if self.calls else None
        return {"primary": self.primary.cost_info(), "fallback": self.fallback.cost_info(),
                "escalation_rate": rate}


@register("extractor", "hybrid")
class HybridExtractor(Extractor):
    """``primary`` (p. ej. GLiNER) extrae lo literal; ``fallback`` (p. ej. SLM) solo se
    invoca si quedan slots OBLIGATORIOS (o los de ``fallback_slots``) sin valor."""

    def __init__(self, primary: Extractor, fallback: Extractor,
                 fallback_slots: Optional[Sequence[str]] = None) -> None:
        self.primary, self.fallback = primary, fallback
        self.fallback_slots = set(fallback_slots) if fallback_slots else None
        self.calls = 0
        self.fallback_calls = 0

    def fit(self, train, catalog, dev=None):
        self.primary.fit(train, catalog, dev)
        self.fallback.fit(train, catalog, dev)

    def extract(self, query: str, tool: Tool, ctx: Context) -> Extraction:
        self.calls += 1
        ex = self.primary.extract(query, tool, ctx)
        wanted = self.fallback_slots or set(tool.required_names)
        todo = [n for n in tool.param_names if n in wanted and is_empty(ex.values.get(n))]
        if not todo:
            return ex
        self.fallback_calls += 1
        ex2 = self.fallback.extract(query, tool, ctx)
        for n in todo:
            if not is_empty(ex2.values.get(n)):
                ex.values[n] = ex2.values[n]
                ex.confidences[n] = ex2.confidences.get(n, 0.0)
                if n in ex2.spans:
                    ex.spans[n] = ex2.spans[n]
        ex.meta["fallback_used"] = True
        return ex

    def cost_info(self) -> Dict[str, Any]:
        rate = self.fallback_calls / self.calls if self.calls else None
        return {"primary": self.primary.cost_info(), "fallback": self.fallback.cost_info(),
                "fallback_rate": rate}
