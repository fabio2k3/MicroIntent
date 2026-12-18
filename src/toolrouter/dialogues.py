"""Datos de evaluación multi-turno: un diálogo guionado con su gold por turno y su desenlace.

Formato (una línea JSON por diálogo en un ``.jsonl``)::

    {"id": "d001", "user_id": "u00", "tags": ["pregunta+confirmacion"],
     "turns": [
        {"user": "...", "gold": {"act": "ask", "tool": "t", "slots": {"p": 1}, "provenance": {"p": "message"}}},
        {"user": "...", "gold": {"act": "execute", "tool": "t", "slots": {...}, "provenance": {...}}}],
     "outcome": {"status": "executed", "tool": "t", "args": {...}, "memory": {"clave": "valor"}}}

Gold por turno (todas las claves son opcionales; solo se evalúa lo que esté presente):
  act        : acción del sistema tras el turno (``state.ACTS``).
  tool       : herramienta de la tarea tras el turno (``None`` si OOS).
  slots      : lo que debe tener ``Result.args`` tras el turno (valores normalizados, incluidos los
               que llegan de memoria o de defecto).
  provenance : ``{parámetro: procedencia}`` esperada para esos valores.
Desenlace: ``status`` en ``executed`` | ``rejected`` | ``cancelled``; con ``executed`` también
``tool`` y ``args``; ``memory`` (opcional) = lo que debe escribirse en la memoria del usuario.

Los diálogos son GUIONADOS: los mensajes del usuario son fijos. Si el sistema pregunta algo distinto
de lo previsto, el diálogo probablemente falle; eso se mide como fallo de la tarea.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class DialogueTurn:
    user: str
    gold: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DialogueExample:
    """Un diálogo de evaluación. ``user_id`` referencia un perfil de memoria (opcional)."""
    id: str
    turns: List[DialogueTurn]
    outcome: Dict[str, Any]
    user_id: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    split: str = "test"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DialogueExample":
        d = dict(d)
        d["turns"] = [DialogueTurn(**t) for t in d["turns"]]
        return cls(**d)


OUTCOMES = ("executed", "rejected", "cancelled")


def load_dialogues(path: str | Path) -> List[DialogueExample]:
    """Lee un ``.jsonl`` de diálogos."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(DialogueExample.from_dict(json.loads(line)))
    return out


def save_dialogues(path: str | Path, dialogues: Sequence[DialogueExample]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for d in dialogues:
            f.write(json.dumps(d.to_dict(), ensure_ascii=False) + "\n")


def validate_dialogue(d: DialogueExample) -> List[str]:
    """Problemas de formato de un diálogo (lista vacía si está bien)."""
    from .state import ACTS
    errs = []
    if not d.turns:
        errs.append("sin turnos")
    if d.outcome.get("status") not in OUTCOMES:
        errs.append(f"outcome.status debe ser uno de {list(OUTCOMES)}")
    if d.outcome.get("status") == "executed" and not (d.outcome.get("tool") and "args" in d.outcome):
        errs.append("outcome 'executed' necesita tool y args")
    for i, t in enumerate(d.turns):
        if not t.user.strip():
            errs.append(f"turno {i}: mensaje vacío")
        if "act" in t.gold and t.gold["act"] not in ACTS:
            errs.append(f"turno {i}: act {t.gold['act']!r} desconocida")
    return errs
