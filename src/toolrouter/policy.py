"""Política de diálogo: elige la acción del sistema a partir del estado y del análisis de negocio.

Es determinista (código, no un modelo) y la misma para todos los pipelines. Reglas, en orden:

  1. tarea OOS                           -> REJECT
  2. tarea cancelada                     -> CANCEL
  3. parámetro ambiguo o faltante        -> ASK por el más crítico (uno por turno)
  4. valores que el usuario NO dijo
     (memoria / defecto) sin confirmar   -> CONFIRM
  5. todo completo y confirmado          -> EXECUTE (devuelve ``{"tool", "args"}``)

Con ``confirm_always`` se pide confirmar la ejecución completa aunque el usuario lo haya dicho todo.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .contracts import Result
from .provenance import PROV_DEFAULT, PROV_MEMORY
from .state import (ACT_ASK, ACT_CANCEL, ACT_CONFIRM, ACT_EXECUTE, ACT_REJECT, STATUS_CANCELLED, STATUS_REJECTED,
                    DialogueState, SystemAct)


@dataclass
class PolicyConfig:
    """Parámetros de la política.

    confirm_provenances : procedencias que exigen confirmación antes de ejecutar (por defecto los
        valores tomados de memoria o del defecto del esquema: el usuario no los dijo).
    confirm_always : si ``True``, siempre se confirma la ejecución completa antes de ejecutar.
    """
    confirm_provenances: Tuple[str, ...] = (PROV_MEMORY, PROV_DEFAULT)
    confirm_always: bool = False


class Policy:
    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.cfg = config or PolicyConfig()

    def decide(self, state: DialogueState, result: Result) -> SystemAct:
        if state.status == STATUS_REJECTED:
            return SystemAct(ACT_REJECT, reason="oos")
        if state.status == STATUS_CANCELLED:
            return SystemAct(ACT_CANCEL, tool=state.tool, reason=state.cancel_reason or "user_cancel")

        tool = result.tool
        if result.missing:
            slot = result.missing[0]
            return SystemAct(ACT_ASK, tool=tool, slot=slot, options=list(result.ambiguous.get(slot, [])),
                             invalid={k: v for k, v in result.invalid.items() if k == slot})

        pending = [s for s, prov in result.provenance.items()
                   if prov in self.cfg.confirm_provenances
                   and not (s in state.slots and state.slots[s].confirmed)]
        if pending or (self.cfg.confirm_always and not state.execution_confirmed):
            shown = list(result.args) if not pending else pending
            return SystemAct(ACT_CONFIRM, tool=tool, slots=shown,
                             values={s: result.args[s] for s in shown},
                             provenance={s: result.provenance[s] for s in shown},
                             reason=None if pending else "all")

        return SystemAct(ACT_EXECUTE, tool=tool, payload={"tool": tool, "args": dict(result.args)})
