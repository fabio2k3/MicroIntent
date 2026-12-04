"""Métricas por etapa y de extremo a extremo. Python puro."""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

from ..contracts import Example, Result
from ..schema import OOS_LABEL, ToolCatalog
from ..validation import normalize_loose


def _lab(x: Optional[str]) -> str:
    return OOS_LABEL if x is None else x


def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def bootstrap_ci(correct: Sequence[float], n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> Dict[str, float]:
    """IC por bootstrap de una media de aciertos (0/1) por ejemplo."""
    n = len(correct)
    if n == 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0}
    rng = random.Random(seed)
    means = sorted(sum(correct[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"mean": sum(correct) / n, "lo": means[int(alpha / 2 * n_boot)],
            "hi": means[int((1 - alpha / 2) * n_boot) - 1]}


# ---------------------------------------------------------------- etapa 1
def intent_metrics(gold: Sequence[Optional[str]], pred: Sequence[Optional[str]],
                   catalog: ToolCatalog) -> Dict[str, Any]:
    n = len(gold)
    g = [_lab(x) for x in gold]
    p = [_lab(x) for x in pred]
    per: Dict[str, Dict[str, float]] = {}
    for lab in catalog.labels(with_oos=True):
        tp = sum(a == b == lab for a, b in zip(g, p))
        fp = sum(b == lab and a != lab for a, b in zip(g, p))
        fn = sum(a == lab and b != lab for a, b in zip(g, p))
        per[lab] = {**_prf(tp, fp, fn), "support": sum(a == lab for a in g)}
    supported = [v["f1"] for v in per.values() if v["support"] > 0]
    n_oos = sum(a == OOS_LABEL for a in g)
    n_in = n - n_oos
    return {
        "n": n,
        "accuracy": sum(a == b for a, b in zip(g, p)) / n if n else 0.0,
        "macro_f1": sum(supported) / len(supported) if supported else 0.0,
        # OOS dejado pasar como si fuera una herramienta
        "oos_false_accept": (sum(a == OOS_LABEL and b != OOS_LABEL for a, b in zip(g, p)) / n_oos) if n_oos else None,
        # consulta válida rechazada como OOS
        "oos_false_reject": (sum(a != OOS_LABEL and b == OOS_LABEL for a, b in zip(g, p)) / n_in) if n_in else None,
        "per_class": per,
    }


def recall_at_k(gold: Sequence[Optional[str]], ranked: Sequence[Sequence[str]], k: int) -> Optional[float]:
    items = [(g, r) for g, r in zip(gold, ranked) if g is not None and r]
    if not items:
        return None
    return sum(g in r[:k] for g, r in items) / len(items)


# ---------------------------------------------------------------- etapa 2
def slot_metrics(examples: Sequence[Example], preds: Sequence[Dict[str, Any]],
                 catalog: ToolCatalog) -> Dict[str, Any]:
    """Compara valores extraídos (crudos) vs ``Example.slots`` con la herramienta gold.
    Un par (slot, valor) cuenta como acierto si coincide tras normalizar."""
    tp = fp = fn = 0
    exact = n = 0
    per: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])
    for ex, pv in zip(examples, preds):
        if ex.tool is None:
            continue
        tool = catalog.get(ex.tool)
        g = normalize_loose(tool, ex.slots)
        p = normalize_loose(tool, pv)
        n += 1
        exact += g == p
        for k, v in p.items():
            if g.get(k) == v:
                tp += 1
                per[k][0] += 1
            else:
                fp += 1
                per[k][1] += 1
        for k, v in g.items():
            if p.get(k) != v:
                fn += 1
                per[k][2] += 1
    return {"n": n, "slot_exact_match": exact / n if n else 0.0, **_prf(tp, fp, fn),
            "per_slot": {k: _prf(*v) for k, v in sorted(per.items())}}


# ---------------------------------------------------------------- extremo a extremo
def _kind(tool: Optional[str], missing: Sequence[str]) -> str:
    return "oos" if tool is None else ("missing" if missing else "complete")


def pipeline_metrics(examples: Sequence[Example], results: Sequence[Result]) -> Dict[str, Any]:
    n = len(examples)
    exact: List[float] = []
    tool_ok = status_ok = 0
    m_tp = m_fp = m_fn = 0
    invented = n_with_missing = 0
    by_tag: Dict[str, List[float]] = defaultdict(list)
    for ex, r in zip(examples, results):
        gk = _kind(ex.tool, ex.missing)
        t_ok = r.tool == ex.tool
        s_ok = r.status == gk
        a_ok = r.args == ex.args if ex.tool is not None else True
        m_ok = set(r.missing) == set(ex.missing)
        e = float(t_ok and s_ok and a_ok and m_ok)
        exact.append(e)
        tool_ok += t_ok
        status_ok += s_ok
        for tag in ex.tags:
            by_tag[tag].append(e)
        by_tag[f"kind:{gk}"].append(e)
        if ex.tool is not None and r.tool == ex.tool:
            gm, pm = set(ex.missing), set(r.missing)
            m_tp += len(gm & pm)
            m_fp += len(pm - gm)
            m_fn += len(gm - pm)
        if ex.missing:
            n_with_missing += 1
            # "inventó": dio un valor válido para un slot que debía quedar pendiente
            invented += any(k in r.args for k in ex.missing)
    return {
        "n": n,
        "exact_match": bootstrap_ci(exact),
        "tool_accuracy": tool_ok / n if n else 0.0,
        "status_accuracy": status_ok / n if n else 0.0,
        "missing": _prf(m_tp, m_fp, m_fn),
        "invented_rate": invented / n_with_missing if n_with_missing else None,
        "by_tag": {k: {"n": len(v), "exact_match": sum(v) / len(v)} for k, v in sorted(by_tag.items())},
    }
