"""Evalúa SOLO la etapa 2 (herramienta gold). Sirve para cualquier extractor registrado.

Guarda cada predicción al momento: si se corta (cuota, red), al relanzar continúa donde quedó.
Usa --fresh tras cambiar el prompt o el modelo.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toolrouter import Context, registry 
from toolrouter.contracts import load_jsonl 
from toolrouter.eval.cost import percentile 
from toolrouter.eval.metrics import slot_metrics  
from toolrouter.schema import ToolCatalog  


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--extractor", default="gemini")
    ap.add_argument("--kwargs", default="{}", help='JSON, p. ej. {"min_interval_s": 4}')
    ap.add_argument("--out", default="results")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--price-in", type=float, default=0.30, help="USD por 1M tokens de entrada")
    ap.add_argument("--price-out", type=float, default=2.50, help="USD por 1M tokens de salida")
    a = ap.parse_args()

    catalog = ToolCatalog.from_json(Path(a.data) / "tools.json")
    rows = [e for e in load_jsonl(Path(a.data) / f"{a.split}.jsonl") if e.tool is not None]
    extractor = registry.build("extractor", a.extractor, **json.loads(a.kwargs))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.extractor}__{Path(a.data).name}__{a.split}"
    preds_path = out / f"{stem}.preds.jsonl"
    done = {}
    if preds_path.exists() and not a.fresh:
        for line in preds_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[(r["id"], r["query"], r["tool"])] = r

    with preds_path.open("a" if done else "w", encoding="utf-8") as f:
        for i, e in enumerate(rows, 1):
            key = (e.id, e.query, e.tool)
            if key in done:
                continue
            t0 = time.perf_counter()
            x = extractor.extract(e.query, catalog.get(e.tool), Context())
            elapsed = (time.perf_counter() - t0) * 1000
            done[key] = {"id": e.id, "query": e.query, "tool": e.tool, "gold": e.slots,
                         "pred": x.values, "references": x.references,
                         "meta": {"api_latency_ms": elapsed, **x.meta}}
            f.write(json.dumps(done[key], ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(rows)} {e.id}: {x.values}")

    results = [done[(e.id, e.query, e.tool)] for e in rows]
    lat = sorted(r["meta"]["api_latency_ms"] for r in results)
    tin = sum(r["meta"].get("input_tokens", 0) for r in results)
    tout = sum(r["meta"].get("output_tokens", 0) for r in results)
    report = {
        "extractor": a.extractor, "split": a.split, "cost_info": extractor.cost_info(),
        "metrics": slot_metrics(rows, [r["pred"] for r in results], catalog),
        "latency": {"p50_ms": percentile(lat, 0.5), "p95_ms": percentile(lat, 0.95)},
        "tokens": {"input": tin, "output": tout},
        "cost_usd": (tin * a.price_in + tout * a.price_out) / 1e6,
        "parse_errors": sum("parse_error" in r["meta"] for r in results),
    }
    (out / f"{stem}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    m = report["metrics"]
    print(f"\nn={m['n']} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
          f"exact={m['slot_exact_match']:.3f} p50={report['latency']['p50_ms']:.0f}ms "
          f"cost=${report['cost_usd']:.5f} parse_errors={report['parse_errors']}")


if __name__ == "__main__":
    main()