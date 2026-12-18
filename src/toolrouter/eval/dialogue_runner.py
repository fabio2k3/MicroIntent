"""Evalúa un pipeline en DIÁLOGO: reproduce diálogos guionados y calcula las métricas multi-turno.

    python -m toolrouter.eval.dialogue_runner --data <dominio> --config configs/baseline.json \\
           --dialogues test_dialogues

``--dialogues`` es el nombre (sin ``.jsonl``) de un archivo de diálogos dentro de la carpeta del
dominio. Cada pipeline de la config puede traer una clave opcional ``"policy"`` (por ejemplo
``{"confirm_always": true}``). Se entrena igual que en ``runner`` (mismo ``train``/``dev``).
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..contracts import Example
from ..data import Domain
from ..dialogue import DialogueSystem
from ..dialogues import DialogueExample, validate_dialogue
from ..policy import Policy, PolicyConfig
from ..state import ACT_CANCEL, ACT_EXECUTE, ACT_REJECT
from .dialogue_metrics import DialogueRun, dialogue_metrics
from .runner import build_pipeline

_CLOSING = (ACT_EXECUTE, ACT_REJECT, ACT_CANCEL)


def replay(system: DialogueSystem, dialogue: DialogueExample, domain: Domain) -> DialogueRun:
    """Reproduce un diálogo con estado y memoria NUEVOS (la memoria se copia: no se filtra entre diálogos).
    Se detiene en cuanto el sistema cierra la tarea (ejecutar, rechazar o cancelar)."""
    profile = domain.profiles.get(dialogue.user_id) if dialogue.user_id else None
    profile = copy.deepcopy(profile) if profile is not None else None
    state = system.new_state(dialogue.user_id)
    outputs, lat = [], []
    for turn in dialogue.turns:
        t0 = time.perf_counter()
        out = system.step(turn.user, state, profile)
        lat.append((time.perf_counter() - t0) * 1000)
        outputs.append(out)
        if out.act.kind in _CLOSING:
            break
    return DialogueRun(dialogue, outputs, lat)


def eval_dialogue_spec(spec: Dict[str, Any], domain: Domain, train: Sequence[Example], dev: Sequence[Example],
                       dialogues: Sequence[DialogueExample], fit: bool = True) -> Dict[str, Any]:
    bad = {d.id: e for d in dialogues if (e := validate_dialogue(d))}
    if bad:
        raise ValueError(f"diálogos mal formados: {bad}")
    pipe = build_pipeline(spec, domain)
    if fit:
        pipe.fit(list(train), list(dev))
    pol = spec.get("policy")
    if pol and "confirm_provenances" in pol:
        pol = {**pol, "confirm_provenances": tuple(pol["confirm_provenances"])}
    system = DialogueSystem.from_pipeline(pipe, policy=Policy(PolicyConfig(**pol)) if pol else None)
    runs = [replay(system, d, domain) for d in dialogues]
    return {"name": spec["name"], "dialogue": dialogue_metrics(runs, domain.catalog), "cost_info": pipe.cost_info()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dialogues", required=True, help="nombre del .jsonl de diálogos (sin extensión)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-fit", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()

    domain = Domain.load(a.data)
    train, dev, dials = domain.split("train"), domain.split("dev"), domain.dialogues(a.dialogues)
    specs = json.loads(Path(a.config).read_text(encoding="utf-8"))["pipelines"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        if a.only and spec["name"] not in a.only:
            continue
        r = eval_dialogue_spec(spec, domain, train, dev, dials, fit=not a.no_fit)
        r.update({"dialogues": a.dialogues, "n_train": len(train)})
        fname = f"{spec['name']}__{a.dialogues}.json"
        (out / fname).write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        m = r["dialogue"]
        print(f"[{spec['name']}] success={m['task_success']['mean']:.3f} "
              f"(IC95 {m['task_success']['lo']:.3f}-{m['task_success']['hi']:.3f}) "
              f"wrong_exec={m['wrong_execution_rate']:.3f} turns={m['avg_user_turns']:.2f} -> {fname}")


if __name__ == "__main__":
    main()
