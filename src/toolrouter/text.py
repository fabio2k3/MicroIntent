"""Utilidades de texto compartidas (normalización, tokenización)."""
from __future__ import annotations

import re
import unicodedata
from typing import List


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def norm_text(s: str) -> str:
    """minúsculas, sin acentos, espacios colapsados."""
    return re.sub(r"\s+", " ", strip_accents(str(s)).lower()).strip()


def tokenize(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", norm_text(s))
