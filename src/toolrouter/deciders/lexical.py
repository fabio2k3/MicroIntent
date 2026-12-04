"""Baseline léxico (TF-IDF + coseno) con umbral de OOS.

NO es una de las técnicas candidatas del proyecto: existe para (a) probar el
contrato Decider de punta a punta sin dependencias y (b) dar una cota inferior
barata contra la que comparar todo lo demás.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Optional, Sequence

from ..contracts import Context, Decision, Example
from ..interfaces import Decider
from ..registry import register
from ..schema import ToolCatalog
from ..text import tokenize

_STOP = {"de", "la", "el", "los", "las", "un", "una", "a", "al", "en", "y", "o", "que", "me", "mi",
         "mis", "te", "se", "por", "para", "con", "del", "lo", "le", "es", "como", "quiero", "puedes",
         "favor", "hola", "oye", "necesito", "dime"}


@register("decider", "lexical")
class LexicalDecider(Decider):
    def __init__(self, threshold: float = 0.12, use_train: bool = True, prefix: int = 5) -> None:
        self.threshold, self.use_train, self.prefix = threshold, use_train, prefix
        self._catalog_id: Optional[int] = None
        self._vecs: Dict[str, Dict[str, float]] = {}
        self._idf: Dict[str, float] = {}

    # --- construcción de los "documentos" por herramienta ---
    def _toks(self, text: str) -> List[str]:
        return [t[: self.prefix] for t in tokenize(text) if t not in _STOP and not t.isdigit()]

    def _build(self, catalog: ToolCatalog, train: Sequence[Example] = ()) -> None:
        docs: Dict[str, List[str]] = {}
        for t in catalog:
            toks = self._toks(t.name.replace("_", " ") + " " + t.description + " " + " ".join(t.examples))
            docs[t.name] = toks
        if self.use_train:
            for e in train:
                if e.tool in docs:
                    docs[e.tool] += self._toks(e.query)
        n = len(docs)
        df = Counter(tok for toks in docs.values() for tok in set(toks))
        self._idf = {tok: math.log((n + 1) / (c + 1)) + 1.0 for tok, c in df.items()}
        self._vecs = {name: self._vec(toks) for name, toks in docs.items()}
        self._catalog_id = id(catalog)

    def _vec(self, toks: List[str]) -> Dict[str, float]:
        tf = Counter(toks)
        v = {tok: (1 + math.log(c)) * self._idf.get(tok, 1.0) for tok, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {k: x / norm for k, x in v.items()}

    def scores(self, query: str) -> Dict[str, float]:
        q = self._vec(self._toks(query))
        return {name: sum(w * d.get(tok, 0.0) for tok, w in q.items()) for name, d in self._vecs.items()}

    # --- contrato ---
    def fit(self, train, catalog, dev=None):
        self._build(catalog, train)
        tune = list(dev) if dev else list(train)
        if not tune:
            return
        best_t, best_acc = self.threshold, -1.0
        sc = [self.scores(e.query) for e in tune]
        for t in [x / 100 for x in range(2, 60, 2)]:
            ok = 0
            for e, s in zip(tune, sc):
                top = max(s, key=s.get)
                pred = top if s[top] >= t else None
                ok += pred == e.tool
            if ok / len(tune) > best_acc:
                best_acc, best_t = ok / len(tune), t
        self.threshold = best_t

    def decide(self, query: str, catalog: ToolCatalog, ctx: Context) -> Decision:
        if self._catalog_id != id(catalog):
            self._build(catalog)
        s = self.scores(query)
        top = max(s, key=s.get)
        tool = top if s[top] >= self.threshold else None
        return Decision(tool, confidence=s[top], scores=s)

    def cost_info(self):
        return {"params": 0, "device": "cpu", "trainable": False}
