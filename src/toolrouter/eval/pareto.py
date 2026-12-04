"""Frente de Pareto costo-precisión y regla de selección.

Uso:  python -m toolrouter.eval.pareto results/*.json [--tolerance 0.02]
"""
from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List


def pareto_front(points: List[Dict[str, Any]], cost_key: str = "cost", quality_key: str = "quality") -> List[Dict[str, Any]]:
    """Puntos no dominados (menor costo y mayor calidad)."""
    front = []
    for p in points:
        dominated = any(
            q is not p and q[cost_key] <= p[cost_key] and q[quality_key] >= p[quality_key]
            and (q[cost_key] < p[cost_key] or q[quality_key] > p[quality_key])
            for q in points
        )
        if not dominated:
            front.append(p)
    return sorted(front, key=lambda p: p[cost_key])


def pick(points: List[Dict[str, Any]], tolerance: float = 0.02, cost_key: str = "cost",
         quality_key: str = "quality") -> Dict[str, Any]:
    """Regla explícita: el más barato cuya calidad esté a <= ``tolerance`` del mejor."""
    best = max(p[quality_key] for p in points)
    ok = [p for p in points if p[quality_key] >= best - tolerance]
    return min(ok, key=lambda p: p[cost_key])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--tolerance", type=float, default=0.02)
    a = ap.parse_args()
    pts = []
    for f in a.files:
        r = json.loads(open(f, encoding="utf-8").read())
        e2e = r["pipeline"]
        pts.append({"name": r["name"], "quality": e2e["metrics"]["exact_match"]["mean"],
                    "cost": e2e["latency"]["p50_ms"]})
    front = pareto_front(pts)
    print("Frente de Pareto (exact match e2e vs latencia p50 ms):")
    for p in front:
        print(f"  {p['name']:<30} EM={p['quality']:.3f}  p50={p['cost']:.2f} ms")
    chosen = pick(pts, a.tolerance)
    print(f"\nElegido (más barato a <= {a.tolerance} del mejor): {chosen['name']}")


if __name__ == "__main__":
    main()
