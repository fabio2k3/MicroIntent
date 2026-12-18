"""Conversa por consola con un pipeline de la config (para probar el diálogo a mano).

    python scripts/chat.py --data <dominio> --config configs/baseline.json --pipeline <nombre> [--user u00]

Escribe un mensaje por línea; ``:estado`` muestra el estado del diálogo, ``:salir`` termina.
La memoria del usuario se actualiza en memoria (no se guarda en disco).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toolrouter.data import Domain  # noqa: E402
from toolrouter.dialogue import DialogueSystem  # noqa: E402
from toolrouter.eval.runner import build_pipeline  # noqa: E402
from toolrouter.policy import Policy, PolicyConfig  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--pipeline", required=True, help="nombre de un pipeline de la config")
    ap.add_argument("--user", default=None, help="user_id de un perfil de profiles.json")
    ap.add_argument("--confirm-always", action="store_true")
    ap.add_argument("--no-fit", action="store_true")
    a = ap.parse_args()

    domain = Domain.load(a.data)
    specs = {s["name"]: s for s in json.loads(Path(a.config).read_text(encoding="utf-8"))["pipelines"]}
    if a.pipeline not in specs:
        print(f"pipeline desconocido; disponibles: {sorted(specs)}")
        return 1
    pipe = build_pipeline(specs[a.pipeline], domain)
    if not a.no_fit:
        pipe.fit(domain.split("train"), domain.split("dev"))
    system = DialogueSystem.from_pipeline(pipe, policy=Policy(PolicyConfig(confirm_always=a.confirm_always)))
    profile = copy.deepcopy(domain.profiles.get(a.user)) if a.user else None
    state = system.new_state(a.user)

    print("(escribe ':estado' o ':salir')")
    while True:
        try:
            msg = input("tú> ").strip()
        except EOFError:
            break
        if msg == ":salir":
            break
        if msg == ":estado":
            print({k: (v.value, v.provenance, v.confirmed) for k, v in state.slots.items()},
                  "| tool:", state.tool, "| status:", state.status)
            continue
        if not msg:
            continue
        out = system.step(msg, state, profile)
        print(f"sistema> {out.text}")
        if out.act.payload:
            print(json.dumps(out.act.payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
