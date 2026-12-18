"""Interfaces base. TODA técnica del banco implementa una de estas tres.

    Decider   (etapa 1)  query                -> Decision   (herramienta u OOS)
    Extractor (etapa 2)  query + herramienta  -> Extraction (valores crudos de slots)
    JointModel(1+2)      query                -> (Decision, Extraction)   p. ej. SLM LoRA / destilado

Reglas del contrato (para que las comparaciones sean justas):
  * Un Decider NO extrae argumentos; un Extractor NO decide la herramienta
    (recibe la herramienta ya elegida).
  * Los Extractor devuelven valores CRUDOS. Normalizar, completar desde el
    perfil, validar y preguntar lo que falta es trabajo de BusinessLogic,
    idéntico para todos los pipelines.
  * Si un componente no encuentra un slot, NO lo incluye (no inventa).
  * Los tres son NLU: interpretan SOLO el mensaje actual. No ven la memoria del usuario ni la
    conversación: ``Pipeline`` y el runner les pasan siempre un ``Context()`` vacío (el argumento
    ``ctx`` se conserva en la firma por compatibilidad). La memoria la usa solo BusinessLogic.
  * ``fit`` es opcional (las técnicas zero-shot lo dejan vacío).
  * ``cost_info`` reporta lo que el componente sabe de su costo (parámetros,
    dispositivo, ...). La latencia la mide el runner desde afuera.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .contracts import Context, Decision, Example, Extraction
from .schema import Tool, ToolCatalog


class Component(ABC):
    name: str = "component"

    def fit(self, train: Sequence[Example], catalog: ToolCatalog,
            dev: Optional[Sequence[Example]] = None) -> None:
        """Entrena/calibra. Por defecto no hace nada (zero-shot)."""

    def cost_info(self) -> Dict[str, Any]:
        """Ej.: {"params": 66_000_000, "device": "cpu"}."""
        return {}


class Decider(Component):
    @abstractmethod
    def decide(self, query: str, catalog: ToolCatalog, ctx: Context) -> Decision:
        ...

    def decide_batch(self, queries: Sequence[str], catalog: ToolCatalog,
                     ctxs: Optional[Sequence[Context]] = None) -> List[Decision]:
        ctxs = ctxs or [Context() for _ in queries]
        return [self.decide(q, catalog, c) for q, c in zip(queries, ctxs)]


class Extractor(Component):
    @abstractmethod
    def extract(self, query: str, tool: Tool, ctx: Context) -> Extraction:
        ...

    def extract_batch(self, queries: Sequence[str], tools: Sequence[Tool],
                      ctxs: Optional[Sequence[Context]] = None) -> List[Extraction]:
        ctxs = ctxs or [Context() for _ in queries]
        return [self.extract(q, t, c) for q, t, c in zip(queries, tools, ctxs)]


class JointModel(Component):
    """Un solo modelo que hace las dos etapas (SLM con LoRA, destilado, gramática...)."""

    @abstractmethod
    def predict(self, query: str, catalog: ToolCatalog, ctx: Context,
                force_tool: Optional[str] = None) -> Tuple[Decision, Extraction]:
        """``force_tool`` fija la herramienta (para evaluar solo la etapa 2 con gold)."""

    def as_decider(self) -> Decider:
        return _JointAsDecider(self)

    def as_extractor(self, catalog: ToolCatalog) -> Extractor:
        return _JointAsExtractor(self, catalog)


class _JointAsDecider(Decider):
    def __init__(self, joint: JointModel) -> None:
        self.joint = joint
        self.name = f"{joint.name}/decider"

    def fit(self, train, catalog, dev=None):  # el fit lo hace el JointModel original
        pass

    def decide(self, query, catalog, ctx):
        return self.joint.predict(query, catalog, ctx)[0]

    def cost_info(self):
        return self.joint.cost_info()


class _JointAsExtractor(Extractor):
    def __init__(self, joint: JointModel, catalog: ToolCatalog) -> None:
        self.joint = joint
        self.catalog = catalog
        self.name = f"{joint.name}/extractor"

    def fit(self, train, catalog, dev=None):
        pass

    def extract(self, query, tool, ctx):
        return self.joint.predict(query, self.catalog, ctx, force_tool=tool.name)[1]

    def cost_info(self):
        return self.joint.cost_info()
