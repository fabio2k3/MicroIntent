"""Estado del diálogo y acciones del sistema (lo que mantiene el DST y lo que decide la política).

    DialogueState : qué tarea está abierta, qué valores hay (con su procedencia) y qué se confirmó.
    SystemAct     : la acción que el sistema elige en un turno (preguntar, confirmar, ejecutar...).

Son datos puros: no contienen lógica de decisión. El DST los actualiza (``dst.py``), la política
elige la acción (``policy.py``) y el NLG la convierte en texto (``nlg.py``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

# --- tipos de acción del sistema
ACT_ASK = "ask"          # pedir un parámetro (o elegir entre candidatos si hay ``options``)
ACT_CONFIRM = "confirm"  # pedir confirmación de valores que el usuario no dijo (memoria/defecto)
ACT_EXECUTE = "execute"  # devolver la llamada estructurada (tool, args) lista para ejecutar
ACT_REJECT = "reject"    # la consulta no corresponde a ninguna herramienta (OOS)
ACT_CANCEL = "cancel"    # cerrar la tarea sin ejecutar (el usuario canceló o no hubo progreso)
ACTS = (ACT_ASK, ACT_CONFIRM, ACT_EXECUTE, ACT_REJECT, ACT_CANCEL)

# --- estado de la tarea en curso
STATUS_IDLE = "idle"            # todavía no hay mensajes
STATUS_ACTIVE = "active"        # hay una herramienta elegida y la tarea sigue abierta
STATUS_DONE = "done"            # se ejecutó
STATUS_REJECTED = "rejected"    # OOS
STATUS_CANCELLED = "cancelled"  # cancelada por el usuario o por falta de progreso
STATUSES = (STATUS_IDLE, STATUS_ACTIVE, STATUS_DONE, STATUS_REJECTED, STATUS_CANCELLED)


@dataclass
class SlotValue:
    """Un valor del estado del diálogo.

    Atributos
    ---------
    value : Any
        Valor tal como se recibió (crudo). La normalización y validación las hace ``BusinessLogic``
        cada turno, por lo que un valor inválido puede corregirse más adelante.
    provenance : str
        Origen del valor, uno de ``provenance.PROVENANCES``.
    confirmed : bool
        ``True`` si el usuario aceptó explícitamente este valor. Solo importa para los valores que
        el usuario no dijo (``memory`` y ``default``): la política no los ejecuta sin confirmarlos.
    """
    value: Any
    provenance: str
    confirmed: bool = False


@dataclass
class SystemAct:
    """Acción elegida por la política en un turno.

    Atributos
    ---------
    kind : str
        Uno de ``ACTS``.
    tool : str | None
        Herramienta de la tarea (``None`` en ``reject``).
    slot : str | None
        ``ask``: parámetro por el que se pregunta.
    slots : list[str]
        ``confirm``: parámetros cuyos valores se muestran para confirmar.
    values : dict
        ``confirm``: ``{parámetro: valor_normalizado}`` de los valores mostrados.
    provenance : dict
        ``confirm``: ``{parámetro: procedencia}`` de los valores mostrados.
    options : list
        ``ask``: candidatos entre los que el usuario debe elegir (vacío si es una pregunta abierta).
    invalid : dict
        ``ask``: ``{parámetro: motivo}`` si el valor anterior fue rechazado por la validación.
    payload : dict | None
        ``execute``: ``{"tool": ..., "args": {...}}``, la salida estructurada final.
    reason : str | None
        ``reject``/``cancel``: ``"oos"``, ``"user_cancel"`` o ``"no_progress"``.
        ``confirm``: ``"all"`` si se confirma la ejecución completa (``PolicyConfig.confirm_always``).
    """
    kind: str
    tool: Optional[str] = None
    slot: Optional[str] = None
    slots: List[str] = field(default_factory=list)
    values: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, str] = field(default_factory=dict)
    options: List[Any] = field(default_factory=list)
    invalid: Dict[str, str] = field(default_factory=dict)
    payload: Optional[Dict[str, Any]] = None
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.kind not in ACTS:
            raise ValueError(f"acción desconocida {self.kind!r}; válidas: {list(ACTS)}")


@dataclass
class DialogueState:
    """Estado s_t del diálogo para UN usuario (lo que el DST conserva entre turnos).

    Atributos
    ---------
    user_id : str | None
        Usuario al que pertenece la conversación (informativo).
    status : str
        Estado de la tarea, uno de ``STATUSES``. Un mensaje nuevo con la tarea cerrada
        (``done``, ``rejected``, ``cancelled``) empieza una tarea nueva.
    tool : str | None
        Herramienta de la tarea abierta (el objetivo g_t).
    slots : dict[str, SlotValue]
        Valores recogidos hasta ahora, con su procedencia y si fueron confirmados.
    references : dict[str, str]
        Referencias a memoria detectadas por la NLU (``{parámetro: expresión}``) aún sin resolver.
    blocked : set[str]
        Parámetros cuyo relleno automático (memoria/defecto) está desactivado porque el usuario
        rechazó el valor propuesto: si faltan, se preguntan.
    execution_confirmed : bool
        ``True`` si el usuario aceptó la ejecución completa (solo se usa con
        ``PolicyConfig.confirm_always``). Se anula cuando cambia cualquier valor.
    last_act : SystemAct | None
        Última acción del sistema: el DST la usa para interpretar la respuesta corta del usuario.
    retries : int
        Turnos consecutivos sin progreso en la tarea abierta.
    cancel_reason : str | None
        Motivo del cierre cuando ``status == "cancelled"``.
    turn : int
        Número de mensajes del usuario procesados.
    history : list[dict]
        ``[{"speaker": "user"|"system", "text": ...}]``. Informativo (el DST no lo necesita).
    """
    user_id: Optional[str] = None
    status: str = STATUS_IDLE
    tool: Optional[str] = None
    slots: Dict[str, SlotValue] = field(default_factory=dict)
    references: Dict[str, str] = field(default_factory=dict)
    blocked: Set[str] = field(default_factory=set)
    execution_confirmed: bool = False
    last_act: Optional[SystemAct] = None
    retries: int = 0
    cancel_reason: Optional[str] = None
    turn: int = 0
    history: List[Dict[str, str]] = field(default_factory=list)

    @property
    def is_open(self) -> bool:
        """``True`` si hay una tarea abierta a la espera de la respuesta del usuario."""
        return (self.status == STATUS_ACTIVE and self.tool is not None and self.last_act is not None
                and self.last_act.kind in (ACT_ASK, ACT_CONFIRM))

    def values(self) -> Dict[str, Any]:
        """``{parámetro: valor_crudo}`` de los valores del estado."""
        return {k: v.value for k, v in self.slots.items()}

    def sources(self) -> Dict[str, str]:
        """``{parámetro: procedencia}`` de los valores del estado."""
        return {k: v.provenance for k, v in self.slots.items()}

    def set_slot(self, name: str, value: Any, provenance: str, confirmed: bool = False) -> None:
        """Pone (o reemplaza) un valor y anula la confirmación global de la ejecución."""
        self.slots[name] = SlotValue(value, provenance, confirmed)
        self.execution_confirmed = False

    def reset_task(self) -> None:
        """Olvida la tarea actual (se conserva la identidad, el turno y el historial)."""
        self.status, self.tool = STATUS_IDLE, None
        self.slots, self.references, self.blocked = {}, {}, set()
        self.execution_confirmed, self.retries, self.cancel_reason = False, 0, None
