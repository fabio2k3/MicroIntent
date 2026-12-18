"""NLG (generación de lenguaje natural): convierte una ``SystemAct`` en texto con PLANTILLAS.

Determinista y sin modelo: el texto sale de plantillas fijas, por lo que no puede alucinar valores.
Las plantillas se pueden reemplazar (otro idioma, otro tono) pasando un diccionario parcial.
Un SLM que reescriba la pregunta sería una variante opcional que se enchufa aquí.
"""
from __future__ import annotations

from typing import Dict, Optional

from .elicitation import build_question
from .schema import ToolCatalog
from .state import ACT_ASK, ACT_CANCEL, ACT_CONFIRM, ACT_EXECUTE, ACT_REJECT, SystemAct

DEFAULT_TEMPLATES: Dict[str, str] = {
    "confirm": "Voy a usar {items}. ¿Es correcto?",
    "confirm_all": "Voy a ejecutar «{tool}» con {items}. ¿Confirmas?",
    "execute": "Listo: «{tool}» con {items}.",
    "reject": "No puedo ayudarte con eso.",
    "cancel": "De acuerdo, lo dejamos aquí.",
    "cancel_no_progress": "No logré entenderte, lo dejamos aquí.",
}

DEFAULT_PROVENANCE_LABELS: Dict[str, str] = {"memory": "guardado", "default": "por defecto"}


class NLG:
    """Renderiza acciones del sistema.

    Parámetros
    ----------
    catalog : ToolCatalog
        Para obtener las preguntas por parámetro (``Param.question``).
    templates : dict | None
        Plantillas que sustituyen a las de ``DEFAULT_TEMPLATES`` (claves iguales; las que falten se
        toman del defecto). Campos disponibles: ``{tool}``, ``{items}``.
    provenance_labels : dict | None
        Etiqueta mostrada junto a los valores que no dijo el usuario (``memory``, ``default``).
    """

    def __init__(self, catalog: ToolCatalog, templates: Optional[Dict[str, str]] = None,
                 provenance_labels: Optional[Dict[str, str]] = None) -> None:
        self.catalog = catalog
        self.t = {**DEFAULT_TEMPLATES, **(templates or {})}
        self.labels = {**DEFAULT_PROVENANCE_LABELS, **(provenance_labels or {})}

    def _items(self, values: Dict[str, object], provenance: Dict[str, str]) -> str:
        parts = []
        for k, v in values.items():
            label = self.labels.get(provenance.get(k, ""), "")
            parts.append(f"{k} = {v}" + (f" ({label})" if label else ""))
        return ", ".join(parts)

    def render(self, act: SystemAct) -> str:
        if act.kind == ACT_ASK:
            tool = self.catalog.get(act.tool)  # type: ignore[arg-type]
            amb = {act.slot: act.options} if act.options else None
            return build_question(tool, [act.slot], act.invalid, amb) or ""  # type: ignore[list-item]
        if act.kind == ACT_CONFIRM:
            key = "confirm_all" if act.reason == "all" else "confirm"
            return self.t[key].format(tool=act.tool, items=self._items(act.values, act.provenance))
        if act.kind == ACT_EXECUTE:
            args = act.payload["args"] if act.payload else {}
            return self.t["execute"].format(tool=act.tool, items=self._items(args, {}))
        if act.kind == ACT_REJECT:
            return self.t["reject"]
        if act.kind == ACT_CANCEL:
            return self.t["cancel_no_progress" if act.reason == "no_progress" else "cancel"]
        raise ValueError(act.kind)
