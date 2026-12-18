"""Pipeline de UNA pasada = NLU (decider + extractor, o joint) + lógica de negocio.

Es la ruta con la que se evalúan las técnicas de las etapas 1 y 2 (un mensaje -> ``Result``).
El diálogo de varios turnos (DST, política, NLG) vive en ``dialogue.DialogueSystem``, que
reutiliza esta misma NLU y esta misma lógica de negocio.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .business import BusinessLogic
from .contracts import Context, Example, Result
from .interfaces import Component, Decider, Extractor, JointModel
from .nlu import NLU
from .schema import ToolCatalog


class Pipeline:
    def __init__(self, catalog: ToolCatalog, decider: Optional[Decider] = None,
                 extractor: Optional[Extractor] = None, joint: Optional[JointModel] = None,
                 name: str = "pipeline", business: Optional[BusinessLogic] = None) -> None:
        self.catalog = catalog
        self.nlu = NLU(catalog, decider, extractor, joint)
        if not self.nlu.is_complete:
            raise ValueError("Pipeline necesita (decider y extractor) o un joint")
        self.decider, self.extractor, self.joint = decider, extractor, joint
        self.business = business or BusinessLogic(catalog)
        self.name = name

    def components(self) -> List[Component]:
        return self.nlu.components()

    def fit(self, train: Sequence[Example], dev: Optional[Sequence[Example]] = None) -> None:
        self.nlu.fit(train, dev)

    def run(self, query: str, ctx: Optional[Context] = None) -> Result:
        """Procesa una consulta. ``ctx`` (perfil del usuario) lo usa SOLO la lógica de negocio:
        la NLU recibe siempre un contexto vacío (interpreta únicamente el mensaje)."""
        ctx = ctx or Context()
        interp = self.nlu.interpret(query)
        if interp.decision.is_oos:
            return Result(status="oos", trace={"decision": interp.decision})
        extraction = interp.extraction
        assert extraction is not None
        res = self.business.finalize(interp.decision.tool, extraction.values, ctx.profile,  # type: ignore[arg-type]
                                     references=extraction.references)
        res.trace = {"decision": interp.decision, "extraction": extraction}
        return res

    def cost_info(self) -> Dict[str, Any]:
        return self.nlu.cost_info()
