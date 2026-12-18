"""Evalúa pipelines definidos en un JSON de configuración, por etapas y de extremo a extremo.

    python -m toolrouter.eval.runner --data <carpeta_del_dominio> \
        --config configs/baseline.json --split test_iid --out results/

Para cada pipeline reporta:
  decider   : etapa 1 aislada (accuracy, macro-F1, OOS, recall@3, latencia)
  extractor : etapa 2 aislada con la herramienta GOLD (F1 de slots, latencia)
  pipeline  : extremo a extremo con la lógica de negocio común (exact match, faltantes, "inventó", latencia)

La config puede traer "decider"+"extractor" o un "joint". Los joints se evalúan por
etapas mediante los adaptadores as_decider()/as_extractor() (con force_tool = gold).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import registry
from ..contracts import Context, Example
from ..data import Domain, few_shot_subset
from ..pipeline import Pipeline
from .cost import timed_map
from .metrics import intent_metrics, pipeline_metrics, recall_at_k, slot_metrics


def build_pipeline(spec: Dict[str, Any], domain: Domain) -> Pipeline:
    name = spec["name"]
    if "joint" in spec:
        return Pipeline(domain.catalog, joint=registry.build_from_spec("joint", spec["joint"]), name=name)
    return Pipeline(domain.catalog,
                    decider=registry.build_from_spec("decider", spec["decider"]),
                    extractor=registry.build_from_spec("extractor", spec["extractor"]), name=name)


def eval_pipeline_spec(spec: Dict[str, Any], domain: Domain, train: List[Example],
                       dev: List[Example], test: List[Example], fit: bool = True) -> Dict[str, Any]:
    pipe = build_pipeline(spec, domain)
    if fit:
        pipe.fit(train, dev)
    cat = domain.catalog
    decider = pipe.decider or pipe.joint.as_decider()  # type: ignore[union-attr]
    extractor = pipe.extractor or pipe.joint.as_extractor(cat)  # type: ignore[union-attr]

    # La NLU (etapas 1 y 2) interpreta solo el mensaje: contexto vacío. El perfil lo usa solo la
    # lógica de negocio, dentro de pipe.run (igual que en producción).
    nlu_ctx = Context()

    # --- etapa 1
    decs, lat1 = timed_map(lambda e: decider.decide(e.query, cat, nlu_ctx), test)
    gold_tools = [e.tool for e in test]
    s1 = intent_metrics(gold_tools, [d.tool for d in decs], cat)
    s1["recall_at_3"] = recall_at_k(gold_tools, [d.ranked() for d in decs], 3)

    # --- etapa 2 (con herramienta gold)
    in_dom = [e for e in test if e.tool is not None]
    exts, lat2 = timed_map(lambda e: extractor.extract(e.query, cat.get(e.tool), nlu_ctx), in_dom)
    s2 = slot_metrics(in_dom, [x.values for x in exts], cat)

    # --- extremo a extremo
    res, lat3 = timed_map(lambda e: pipe.run(e.query, domain.context(e)), test)
    s3 = pipeline_metrics(test, res)

    return {
        "name": spec["name"],
        "decider": {"metrics": s1, "latency": lat1},
        "extractor": {"metrics": s2, "latency": lat2},
        "pipeline": {"metrics": s3, "latency": lat3},
        "cost_info": pipe.cost_info(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test_iid")
    ap.add_argument("--out", default="results")
    ap.add_argument("--k-per-class", type=int, default=None, help="few-shot: k ejemplos por clase en train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-fit", action="store_true")
    ap.add_argument("--only", nargs="*", help="nombres de pipelines a correr")
    a = ap.parse_args()

    domain = Domain.load(a.data)
    train, dev, test = domain.split("train"), domain.split("dev"), domain.split(a.split)
    if a.k_per_class:
        train = few_shot_subset(train, a.k_per_class, a.seed)
    specs = json.loads(Path(a.config).read_text(encoding="utf-8"))["pipelines"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        if a.only and spec["name"] not in a.only:
            continue
        r = eval_pipeline_spec(spec, domain, train, dev, test, fit=not a.no_fit)
        r.update({"split": a.split, "k_per_class": a.k_per_class, "seed": a.seed, "n_train": len(train)})
        fname = f"{spec['name']}__{a.split}" + (f"__k{a.k_per_class}" if a.k_per_class else "") + f"__s{a.seed}.json"
        (out / fname).write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        m1, m2, m3 = r["decider"]["metrics"], r["extractor"]["metrics"], r["pipeline"]["metrics"]
        print(f"[{spec['name']}] intent_acc={m1['accuracy']:.3f} slot_f1={m2['f1']:.3f} "
              f"e2e_EM={m3['exact_match']['mean']:.3f} (IC95 {m3['exact_match']['lo']:.3f}-{m3['exact_match']['hi']:.3f}) "
              f"invented={m3['invented_rate']} p50={r['pipeline']['latency']['p50_ms']:.2f}ms -> {fname}")


if __name__ == "__main__":
    main()
