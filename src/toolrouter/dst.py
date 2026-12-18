"""DST (seguimiento del estado del diálogo): mantiene el estado entre turnos.

Dado el estado anterior, la última acción del sistema y el mensaje nuevo, decide qué significa
el mensaje y actualiza el estado:

  * Sin tarea abierta           -> el mensaje inicia una tarea (NLU completa: herramienta + valores).
  * Tras una pregunta (ASK)     -> el mensaje es, ante todo, la RESPUESTA: se extrae con la
                                   herramienta ya conocida y los valores del parámetro preguntado
                                   se marcan con procedencia ``answer``. Si no se extrae nada se
                                   intenta leer el mensaje entero como valor del parámetro
                                   preguntado. Si tampoco sirve y la NLU detecta otra herramienta,
                                   el usuario cambió de tema y se empieza una tarea nueva.
  * Tras una confirmación       -> afirmar fija los valores mostrados como confirmados; negar los
                                   descarta (y desactiva su relleno automático); cualquier otra cosa
                                   se lee como corrección.
  * Cancelar                    -> cierra la tarea.

El DST NO decide qué hacer después (eso es la política) ni normaliza o valida (eso es la lógica
de negocio). Para interpretar una respuesta usa la NLU con la herramienta de la tarea abierta,
así que la calidad de las respuestas cortas depende del extractor.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional, Set

from .contracts import Extraction
from .nlu import NLU
from .provenance import PROV_ANSWER, PROV_MESSAGE
from .replies import REPLY_AFFIRM, REPLY_CANCEL, REPLY_DENY, LexicalReplyClassifier, ReplyClassifier
from .schema import Param
from .state import (ACT_CONFIRM, STATUS_ACTIVE, STATUS_CANCELLED, STATUS_REJECTED, DialogueState,
                    SlotValue)
from .text import norm_text
from .validation import is_empty, normalize_value


@dataclass
class TrackerConfig:
    """Parámetros del DST.

    switch_confidence : confianza mínima del decider para aceptar un cambio de tema mientras hay
        una pregunta abierta sin respuesta.
    bare_answer : si ``True``, tras una pregunta se intenta leer el mensaje entero como el valor.
    max_bare_words : un mensaje más largo que esto no se acepta como valor de un parámetro texto.
    max_retries : turnos consecutivos sin progreso antes de cancelar la tarea.
    """
    switch_confidence: float = 0.6
    bare_answer: bool = True
    max_bare_words: int = 6
    max_retries: int = 2


class DialogueStateTracker:
    def __init__(self, nlu: NLU, classifier: Optional[ReplyClassifier] = None,
                 config: Optional[TrackerConfig] = None) -> None:
        if not nlu.is_complete:
            raise ValueError("el DST necesita una NLU con decider y extractor (o un joint)")
        self.nlu = nlu
        self.catalog = nlu.catalog
        self.classifier = classifier or LexicalReplyClassifier()
        self.cfg = config or TrackerConfig()

    # ------------------------------------------------------------------ API
    def update(self, state: DialogueState, message: str) -> DialogueState:
        """Aplica un mensaje del usuario al estado (lo modifica y lo devuelve)."""
        state.turn += 1
        state.history.append({"speaker": "user", "text": message})
        if not state.is_open:
            return self._start_task(state, message)

        kind = self.classifier.classify(message)
        if kind == REPLY_CANCEL:
            return self._close(state, STATUS_CANCELLED, "user_cancel")
        act = state.last_act
        assert act is not None
        if act.kind == ACT_CONFIRM:
            return self._on_confirm(state, act, message, kind)
        return self._on_answer(state, act, message)

    # ------------------------------------------------------------------ casos
    def _start_task(self, state: DialogueState, message: str, interp=None) -> DialogueState:
        state.reset_task()
        interp = interp or self.nlu.interpret(message)
        if interp.decision.is_oos:
            state.status = STATUS_REJECTED
            return state
        state.status, state.tool = STATUS_ACTIVE, interp.decision.tool
        self._merge(state, interp.extraction, asked=None)
        return state

    def _on_answer(self, state: DialogueState, act, message: str) -> DialogueState:
        tool = self.catalog.get(state.tool)  # type: ignore[arg-type]
        asked = act.slot
        if asked is not None and act.options:  # elegir entre candidatos tiene prioridad ("2" no es una cantidad)
            choice = self._pick_option(act.options, message)
            if choice is not None:
                state.set_slot(asked, choice, PROV_ANSWER)
                state.blocked.discard(asked)
                return self._after(state, True)

        changed = self._merge(state, self.nlu.extract(message, tool.name), asked)
        progress = bool(changed)
        if asked is not None and asked not in changed:  # la pregunta sigue sin respuesta
            if not progress:  # ¿cambio de tema?
                dec = self.nlu.detect(message)
                if dec.tool not in (None, state.tool) and dec.confidence >= self.cfg.switch_confidence:
                    return self._start_task(state, message, self.nlu.interpret(message))
            if self.cfg.bare_answer:
                val = self._bare_value(tool.param(asked), message)
                if val is not None:
                    state.set_slot(asked, val, PROV_ANSWER)
                    state.blocked.discard(asked)
                    progress = True
        return self._after(state, progress)

    def _on_confirm(self, state: DialogueState, act, message: str, kind: str) -> DialogueState:
        if kind == REPLY_AFFIRM:
            for s in act.slots:  # los valores mostrados pasan a formar parte del estado, confirmados
                state.slots[s] = SlotValue(act.values[s], act.provenance[s], confirmed=True)
            state.execution_confirmed = True
            state.retries = 0
            return state
        ext = self.nlu.extract(message, state.tool)  # type: ignore[arg-type]
        if kind == REPLY_DENY:
            for s in act.slots:
                state.slots.pop(s, None)
                state.blocked.add(s)
            self._merge(state, ext, asked=None)
            state.execution_confirmed = False
            state.retries = 0
            return state
        return self._after(state, bool(self._merge(state, ext, asked=None)))  # corrección

    # ------------------------------------------------------------------ utilidades
    def _after(self, state: DialogueState, progress: bool) -> DialogueState:
        if progress:
            state.retries = 0
            return state
        state.retries += 1
        if state.retries > self.cfg.max_retries:
            return self._close(state, STATUS_CANCELLED, "no_progress")
        return state

    def _close(self, state: DialogueState, status: str, reason: str) -> DialogueState:
        state.status, state.cancel_reason = status, reason
        return state

    def _merge(self, state: DialogueState, ext: Optional[Extraction], asked: Optional[str]) -> Set[str]:
        """Incorpora los valores extraídos. Devuelve los parámetros que cambió. Un valor nuevo
        reemplaza al anterior (corrección) y reactiva el relleno automático de ese parámetro."""
        if ext is None:
            return set()
        tool = self.catalog.get(state.tool)  # type: ignore[arg-type]
        n: Set[str] = set()
        for name, val in ext.values.items():
            if name in tool.param_names and not is_empty(val):
                state.set_slot(name, val, PROV_ANSWER if name == asked else PROV_MESSAGE)
                state.blocked.discard(name)
                state.references.pop(name, None)
                n.add(name)
        for name, expr in ext.references.items():
            if name in tool.param_names and name not in state.slots:
                state.references[name] = expr
                state.blocked.discard(name)
                n.add(name)
        return n

    def _pick_option(self, options, message: str) -> Optional[Any]:
        """Elige entre candidatos: por número ("2") o porque el mensaje nombra a uno solo."""
        m = re.fullmatch(r"\s*(\d+)\s*", message)
        if m and 1 <= int(m.group(1)) <= len(options):
            return options[int(m.group(1)) - 1]
        nm = norm_text(message)
        hits = [o for o in options if re.search(rf"\b{re.escape(norm_text(o))}\b", nm)]
        return hits[0] if len(hits) == 1 else None

    def _bare_value(self, param: Param, message: str) -> Optional[Any]:
        """Lee el mensaje como valor del parámetro preguntado. ``None`` si no se puede."""
        msg = message.strip()
        if param.type == "enum":
            nm = norm_text(msg)
            found = {c for c in param.enum
                     if any(re.search(rf"\b{re.escape(norm_text(x))}\b", nm)
                            for x in [c, *param.synonyms.get(c, [])])}
            return found.pop() if len(found) == 1 else None
        if param.type in ("number", "integer"):
            m = re.search(r"\d[\d.,]*", msg)
            cand = m.group(0).rstrip(".,") if m else None
        else:
            cand = msg if 0 < len(msg.split()) <= self.cfg.max_bare_words else None
        if cand is None:
            return None
        try:
            normalize_value(param, cand)
        except ValueError:
            return None
        return cand
