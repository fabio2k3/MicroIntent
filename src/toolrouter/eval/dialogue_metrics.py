"""Métricas de diálogo (la "tabla 3" del diseño): éxito de la tarea, estado, acciones, procedencia,
memoria y esfuerzo del usuario. Python puro.

Una ``DialogueRun`` es el resultado de reproducir un diálogo guionado sobre el sistema.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from ..dialogue import TurnOutput
from ..dialogues import DialogueExample
from ..schema import ToolCatalog
from ..state import ACT_ASK, ACT_CANCEL, ACT_CONFIRM, ACT_EXECUTE, ACT_REJECT
from ..validation import normalize_loose
from .cost import percentile
from .metrics import bootstrap_ci

_STATUS_OF_ACT = {ACT_EXECUTE: "executed", ACT_REJECT: "rejected", ACT_CANCEL: "cancelled"}


@dataclass
class DialogueRun:
    """Salidas del sistema para un diálogo (una por turno reproducido) y latencias en ms."""
    example: DialogueExample
    outputs: List[TurnOutput]
    latencies_ms: List[float] = field(default_factory=list)

    @property
    def final_status(self) -> str:
        """``executed`` | ``rejected`` | ``cancelled``, o ``open`` si el guion terminó con la tarea abierta."""
        return _STATUS_OF_ACT.get(self.outputs[-1].act.kind, "open") if self.outputs else "open"

    @property
    def memory_written(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for o in self.outputs:
            out.update(o.memory_updates)
        return out


def _same_args(catalog: ToolCatalog, tool: Optional[str], a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    if tool is None or tool not in catalog:
        return a == b
    t = catalog.get(tool)
    return normalize_loose(t, a) == normalize_loose(t, b)


def task_success(run: DialogueRun, catalog: ToolCatalog) -> bool:
    """El desenlace coincide con el gold: mismo estado final y, si se ejecutó, misma herramienta y argumentos."""
    out = run.example.outcome
    if run.final_status != out["status"]:
        return False
    if out["status"] != "executed":
        return True
    payload = run.outputs[-1].act.payload or {}
    return payload.get("tool") == out["tool"] and _same_args(catalog, out["tool"], payload.get("args", {}), out["args"])


def dialogue_metrics(runs: Sequence[DialogueRun], catalog: ToolCatalog) -> Dict[str, Any]:
    n = len(runs)
    success: List[float] = []
    wrong_exec = 0
    by_tag: Dict[str, List[float]] = defaultdict(list)
    turns = questions = confirms = 0
    jga_ok = jga_n = act_ok = act_n = prov_ok = prov_n = 0
    mem_ok = mem_n = 0

    for r in runs:
        ok = task_success(r, catalog)
        success.append(float(ok))
        by_tag[f"outcome:{r.example.outcome['status']}"].append(float(ok))
        for tag in r.example.tags:
            by_tag[tag].append(float(ok))
        wrong_exec += (r.final_status == "executed" and not ok)
        turns += len(r.outputs)
        questions += sum(o.act.kind == ACT_ASK for o in r.outputs)
        confirms += sum(o.act.kind == ACT_CONFIRM for o in r.outputs)

        for turn, o in zip(r.example.turns, r.outputs):
            g = turn.gold
            if "act" in g:
                act_n += 1
                act_ok += o.act.kind == g["act"]
            if "tool" in g or "slots" in g:
                jga_n += 1
                tool_ok = ("tool" not in g) or (o.state.tool == g["tool"]) or (g["tool"] is None and o.state.tool is None)
                slots_ok = ("slots" not in g) or _same_args(catalog, g.get("tool") or o.state.tool, o.result.args, g["slots"])
                jga_ok += bool(tool_ok and slots_ok)
            for slot, prov in g.get("provenance", {}).items():
                prov_n += 1
                prov_ok += o.result.provenance.get(slot) == prov
        if "memory" in r.example.outcome:
            mem_n += 1
            mem_ok += r.memory_written == r.example.outcome["memory"]

    lat = sorted(x for r in runs for x in r.latencies_ms)
    return {
        "n": n,
        "task_success": bootstrap_ci(success),
        "wrong_execution_rate": wrong_exec / n if n else 0.0,
        "joint_goal_accuracy": jga_ok / jga_n if jga_n else None,
        "act_accuracy": act_ok / act_n if act_n else None,
        "provenance_accuracy": prov_ok / prov_n if prov_n else None,
        "memory_exact": mem_ok / mem_n if mem_n else None,
        "avg_user_turns": turns / n if n else 0.0,
        "avg_questions": questions / n if n else 0.0,
        "avg_confirmations": confirms / n if n else 0.0,
        "latency_per_turn": {"mean_ms": sum(lat) / len(lat) if lat else 0.0,
                             "p50_ms": percentile(lat, 0.5), "p95_ms": percentile(lat, 0.95)},
        "by_tag": {k: {"n": len(v), "success": sum(v) / len(v)} for k, v in sorted(by_tag.items())},
    }
