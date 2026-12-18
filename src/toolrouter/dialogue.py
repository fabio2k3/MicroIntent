"""Sistema de diálogo completo: NLU -> DST -> lógica de negocio -> política -> NLG, más memoria.

    mensaje ──► DST (usa la NLU y la última acción) ──► estado s_t
                                                          │
                       memoria ──► BusinessLogic ──► Result (args, faltantes, procedencia)
                                                          │
                                       Policy ──► SystemAct ──► NLG ──► texto

Un ``DialogueSystem`` no guarda estado de conversación: el estado (``DialogueState``) lo lleva quien
llama y se pasa en cada ``step``, de modo que un mismo sistema atiende a muchos usuarios.
La operación NO se ejecuta: la acción ``execute`` devuelve el JSON ``{"tool", "args"}`` listo para
ejecutar, y solo entonces se actualiza la memoria (con datos confirmados).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

from .business import BusinessLogic
from .contracts import Example, Result
from .dst import DialogueStateTracker
from .memory import UserProfile, write_back
from .nlg import NLG
from .nlu import NLU
from .pipeline import Pipeline
from .policy import Policy
from .replies import ReplyClassifier
from .state import ACT_EXECUTE, STATUS_ACTIVE, STATUS_CANCELLED, STATUS_DONE, DialogueState, SystemAct


@dataclass
class TurnOutput:
    """Lo que devuelve un turno.

    state : estado tras el turno (el mismo objeto que se pasó, ya actualizado).
    act : acción elegida por la política.
    text : respuesta en lenguaje natural (NLG).
    result : análisis de negocio del turno (args normalizados, faltantes, procedencia).
    memory_updates : ``{clave_de_memoria: valor}`` escrito en este turno (solo al ejecutar).
    """
    state: DialogueState
    act: SystemAct
    text: str
    result: Result
    memory_updates: Dict[str, Any] = field(default_factory=dict)


class DialogueSystem:
    def __init__(self, nlu: NLU, business: Optional[BusinessLogic] = None, policy: Optional[Policy] = None,
                 nlg: Optional[NLG] = None, tracker: Optional[DialogueStateTracker] = None,
                 classifier: Optional[ReplyClassifier] = None, write_memory: bool = True) -> None:
        self.nlu = nlu
        self.catalog = nlu.catalog
        self.business = business or BusinessLogic(self.catalog)
        self.policy = policy or Policy()
        self.nlg = nlg or NLG(self.catalog)
        self.tracker = tracker or DialogueStateTracker(nlu, classifier)
        self.write_memory = write_memory

    @classmethod
    def from_pipeline(cls, pipeline: Pipeline, **kw: Any) -> "DialogueSystem":
        """Monta el diálogo sobre la misma NLU y lógica de negocio de un ``Pipeline`` (las
        técnicas que se compararon en una pasada se usan tal cual en el diálogo)."""
        return cls(pipeline.nlu, business=pipeline.business, **kw)

    def fit(self, train: Sequence[Example], dev: Optional[Sequence[Example]] = None) -> None:
        self.nlu.fit(train, dev)

    def new_state(self, user_id: Optional[str] = None) -> DialogueState:
        return DialogueState(user_id=user_id)

    def step(self, message: str, state: DialogueState, profile: Optional[UserProfile] = None) -> TurnOutput:
        """Procesa un mensaje del usuario. ``profile`` es la memoria del usuario (se actualiza al ejecutar)."""
        self.tracker.update(state, message)

        if state.tool is not None and state.status in (STATUS_ACTIVE, STATUS_CANCELLED):
            result = self.business.finalize(state.tool, state.values(), profile, sources=state.sources(),
                                            references=state.references, blocked=state.blocked)
        else:
            result = Result(status="oos")

        act = self.policy.decide(state, result)
        updates: Dict[str, Any] = {}
        if act.kind == ACT_EXECUTE:
            state.status = STATUS_DONE
            if self.write_memory and profile is not None:
                updates = write_back(profile, self.catalog.get(act.tool), act.payload["args"],  # type: ignore[arg-type,index]
                                     result.provenance)
        state.last_act = act
        text = self.nlg.render(act)
        state.history.append({"speaker": "system", "text": text})
        return TurnOutput(state, act, text, result, updates)
