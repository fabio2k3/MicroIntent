"""NLU (comprensión de lenguaje natural) = etapas 1 y 2 detrás de una sola interfaz.

Convierte UN mensaje en una interpretación: qué herramienta se pide y qué valores trae. Es una
función sin memoria: no ve el perfil del usuario ni la conversación (siempre recibe un
``Context()`` vacío). Interpretar una respuesta corta ("la de ...") usando la última pregunta del
sistema es trabajo del DST, que llama a esta clase con la herramienta ya conocida.

Se construye con (decider + extractor) o con un JointModel (una sola pasada para ambas etapas).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from .contracts import Context, Decision, Example, Extraction
from .interfaces import Component, Decider, Extractor, JointModel
from .schema import ToolCatalog


@dataclass
class Interpretation:
    """Salida de ``NLU.interpret``: la decisión y, si hay herramienta, sus valores crudos."""
    decision: Decision
    extraction: Optional[Extraction] = None


class NLU:
    def __init__(self, catalog: ToolCatalog, decider: Optional[Decider] = None,
                 extractor: Optional[Extractor] = None, joint: Optional[JointModel] = None) -> None:
        if joint is None and (decider is None or extractor is None):
            raise ValueError("NLU necesita (decider y extractor) o un joint")
        if joint is not None and (decider is not None or extractor is not None):
            raise ValueError("usa joint O (decider + extractor), no ambos")
        self.catalog = catalog
        self.decider, self.extractor, self.joint = decider, extractor, joint
        self._ctx = Context()  # la NLU interpreta solo el mensaje: contexto siempre vacío

    def components(self) -> List[Component]:
        return [c for c in (self.decider, self.extractor, self.joint) if c is not None]

    def fit(self, train: Sequence[Example], dev: Optional[Sequence[Example]] = None) -> None:
        for c in self.components():
            c.fit(train, self.catalog, dev)

    def cost_info(self) -> Dict[str, Any]:
        return {c.name: c.cost_info() for c in self.components()}

    def _sanitize(self, decision: Decision) -> Decision:
        """Una herramienta que no está en el catálogo se trata como OOS."""
        if decision.tool is not None and decision.tool not in self.catalog:
            return Decision(None, decision.confidence, decision.scores,
                            {**decision.meta, "unknown_tool": decision.tool})
        return decision

    def detect(self, message: str) -> Decision:
        """Etapa 1: ¿qué herramienta pide el mensaje (o ninguna)?"""
        if self.joint is not None:
            return self._sanitize(self.joint.predict(message, self.catalog, self._ctx)[0])
        assert self.decider is not None
        return self._sanitize(self.decider.decide(message, self.catalog, self._ctx))

    def extract(self, message: str, tool_name: str) -> Extraction:
        """Etapa 2 con la herramienta ya conocida (p. ej. la de la tarea abierta)."""
        if self.joint is not None:
            return self.joint.predict(message, self.catalog, self._ctx, force_tool=tool_name)[1]
        assert self.extractor is not None
        return self.extractor.extract(message, self.catalog.get(tool_name), self._ctx)

    def interpret(self, message: str) -> Interpretation:
        """Etapas 1 y 2 sobre un mensaje nuevo. Con un joint es una sola pasada del modelo."""
        if self.joint is not None:
            decision, extraction = self.joint.predict(message, self.catalog, self._ctx)
            decision = self._sanitize(decision)
            return Interpretation(decision, None if decision.is_oos else extraction)
        decision = self.detect(message)
        if decision.is_oos:
            return Interpretation(decision)
        return Interpretation(decision, self.extract(message, decision.tool))  # type: ignore[arg-type]
