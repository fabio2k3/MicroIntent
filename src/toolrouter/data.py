"""Carga de un dominio (catálogo + perfiles + splits) y utilidades de muestreo."""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from .contracts import Context, Example, load_jsonl
from .dialogues import DialogueExample, load_dialogues
from .memory import UserProfile, load_profiles
from .schema import ToolCatalog

SPLITS = ("train", "dev", "test_iid", "test_ood")


@dataclass
class Domain:
    root: Path
    catalog: ToolCatalog
    profiles: Dict[str, UserProfile]

    @classmethod
    def load(cls, root: str | Path) -> "Domain":
        root = Path(root)
        return cls(root, ToolCatalog.from_json(root / "tools.json"),
                   load_profiles(root / "profiles.json"))

    def split(self, name: str) -> List[Example]:
        return load_jsonl(self.root / f"{name}.jsonl")

    def dialogues(self, name: str) -> List[DialogueExample]:
        """Diálogos de evaluación de ``<name>.jsonl`` (ver ``dialogues.py``)."""
        return load_dialogues(self.root / f"{name}.jsonl")

    def context(self, ex: Example) -> Context:
        return Context(profile=self.profiles.get(ex.profile_id) if ex.profile_id else None)


def few_shot_subset(examples: Sequence[Example], k_per_class: int, seed: int = 0) -> List[Example]:
    """k ejemplos por clase (herramienta u OOS) para las curvas de aprendizaje."""
    rng = random.Random(seed)
    by_class: Dict[str, List[Example]] = defaultdict(list)
    for e in examples:
        by_class[e.tool or "__oos__"].append(e)
    out: List[Example] = []
    for items in by_class.values():
        rng.shuffle(items)
        out.extend(items[:k_per_class])
    rng.shuffle(out)
    return out
