"""Pipeline = (Decider + Extractor) o JointModel, más el Orchestrator común."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .contracts import Context, Decision, Example, Extraction, Result
from .interfaces import Component, Decider, Extractor, JointModel
from .orchestrator import Orchestrator
from .schema import ToolCatalog


class Pipeline:
    def __init__(self, catalog: ToolCatalog, decider: Optional[Decider] = None,
                 extractor: Optional[Extractor] = None, joint: Optional[JointModel] = None,
                 name: str = "pipeline") -> None:
        if joint is None and (decider is None or extractor is None):
            raise ValueError("Pipeline necesita (decider y extractor) o un joint")
        if joint is not None and (decider is not None or extractor is not None):
            raise ValueError("usa joint O (decider + extractor), no ambos")
        self.catalog = catalog
        self.decider, self.extractor, self.joint = decider, extractor, joint
        self.orchestrator = Orchestrator(catalog)
        self.name = name

    def components(self) -> List[Component]:
        return [c for c in (self.decider, self.extractor, self.joint) if c is not None]

    def fit(self, train: Sequence[Example], dev: Optional[Sequence[Example]] = None) -> None:
        for c in self.components():
            c.fit(train, self.catalog, dev)

    def run(self, query: str, ctx: Optional[Context] = None) -> Result:
        ctx = ctx or Context()
        extraction: Optional[Extraction] = None
        if self.joint is not None:
            decision, extraction = self.joint.predict(query, self.catalog, ctx)
        else:
            assert self.decider is not None and self.extractor is not None
            decision = self.decider.decide(query, self.catalog, ctx)

        if decision.tool is not None and decision.tool not in self.catalog:
            decision = Decision(None, decision.confidence, decision.scores,
                                {**decision.meta, "unknown_tool": decision.tool})
        if decision.is_oos:
            return Result(status="oos", trace={"decision": decision})

        if extraction is None:
            assert self.extractor is not None
            extraction = self.extractor.extract(query, self.catalog.get(decision.tool), ctx)
        res = self.orchestrator.finalize(decision.tool, extraction.values, ctx.profile)
        res.trace = {"decision": decision, "extraction": extraction}
        return res

    def cost_info(self) -> Dict[str, Any]:
        return {c.name: c.cost_info() for c in self.components()}
