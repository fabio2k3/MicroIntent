"""Medición de latencia por llamada (la latencia se mide desde afuera, no la reporta el componente)."""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Sequence, Tuple


def percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    i = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


def timed_map(fn: Callable[[Any], Any], items: Sequence[Any], warmup: int = 3) -> Tuple[List[Any], Dict[str, float]]:
    """Aplica ``fn`` a cada item midiendo ms/llamada. Devuelve (salidas, estadísticas)."""
    for it in items[:warmup]:
        fn(it)
    outs, lat = [], []
    for it in items:
        t0 = time.perf_counter()
        outs.append(fn(it))
        lat.append((time.perf_counter() - t0) * 1000)
    s = sorted(lat)
    return outs, {"n": len(lat), "mean_ms": sum(lat) / len(lat) if lat else 0.0,
                  "p50_ms": percentile(s, 0.5), "p95_ms": percentile(s, 0.95)}
