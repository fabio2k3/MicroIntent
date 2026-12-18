"""Valida un dataset JSONL contra el catálogo. Úsalo SIEMPRE antes de entrenar, sobre todo
con datos generados por un LLM teacher.

    python scripts/validate_dataset.py --data <carpeta_del_dominio>

Comprueba: herramienta existente, slots que pertenecen a la herramienta y son válidos,
gold (args/missing) idéntico a lo que da la lógica de negocio con los slots dados, spans que
coinciden con el valor, duplicados y fuga de consultas entre splits.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toolrouter.data import SPLITS, Domain  # noqa: E402
from toolrouter.business import BusinessLogic  # noqa: E402
from toolrouter.text import norm_text  # noqa: E402
from toolrouter.validation import normalize_value  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", nargs="*", default=list(SPLITS))
    a = ap.parse_args()

    dom = Domain.load(a.data)
    orch = BusinessLogic(dom.catalog)
    errors, owner = [], {}
    for sp in a.splits:
        if not (dom.root / f"{sp}.jsonl").exists():
            print(f"(omito {sp}: no existe)")
            continue
        rows = dom.split(sp)
        dist = Counter(r.tool or "OOS" for r in rows)
        print(f"{sp}: {len(rows)} filas  {dict(sorted(dist.items()))}")
        for r in rows:
            where = f"{sp}/{r.id}"
            if not r.query.strip():
                errors.append(f"{where}: consulta vacía")
            if r.query in owner and owner[r.query] != sp:
                errors.append(f"{where}: consulta repetida en {owner[r.query]} (fuga entre splits)")
            owner.setdefault(r.query, sp)
            if r.profile_id and r.profile_id not in dom.profiles:
                errors.append(f"{where}: profile_id desconocido {r.profile_id}")
            if r.tool is None:
                if r.slots or r.args or r.missing:
                    errors.append(f"{where}: OOS con slots/args/missing")
                continue
            if r.tool not in dom.catalog:
                errors.append(f"{where}: herramienta desconocida {r.tool}")
                continue
            tool = dom.catalog.get(r.tool)
            bad = set(r.slots) - set(tool.param_names)
            if bad:
                errors.append(f"{where}: slots que no son de {r.tool}: {sorted(bad)}")
            res = orch.finalize(r.tool, r.slots, dom.profiles.get(r.profile_id) if r.profile_id else None)
            if res.args != r.args:
                errors.append(f"{where}: args gold != business({r.slots})")
            if set(res.missing) != set(r.missing):
                errors.append(f"{where}: missing gold {r.missing} != {res.missing}")
            for name, (s, e) in r.spans.items():
                surface = r.query[s:e]
                try:
                    ok = normalize_value(tool.param(name), surface) == normalize_value(tool.param(name), r.slots[name])
                except (ValueError, KeyError):
                    ok = norm_text(surface) == norm_text(r.slots.get(name, ""))
                if not ok:
                    errors.append(f"{where}: span de {name} {surface!r} no coincide con {r.slots.get(name)!r}")
    if errors:
        print(f"\n{len(errors)} problemas (primeros 20):")
        for e in errors[:20]:
            print("  -", e)
        return 1
    print("\nOK: dataset consistente")
    return 0


if __name__ == "__main__":
    sys.exit(main())
