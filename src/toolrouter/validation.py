"""Validación de argumentos contra el esquema (Argument Validation).

Tipos soportados: string, integer, number, enum. Añadir un tipo nuevo implica
agregarlo a ``PARAM_TYPES`` (schema.py) y a ``normalize_value``.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from .schema import Param, Tool
from .text import norm_text


def _parse_number(v: Any) -> float:
    if isinstance(v, bool):
        raise ValueError("no es un número")
    if isinstance(v, (int, float)):
        return float(v)
    s = re.sub(r"[a-z$]+", "", norm_text(v)).replace(" ", "")
    if not s or not re.fullmatch(r"[\d.,]+", s):
        raise ValueError("no es un número")
    if "," in s and "." in s:
        s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".") if re.search(r",\d{1,2}$", s) else s.replace(",", "")
    elif "." in s and re.fullmatch(r"\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        raise ValueError("no es un número") from None


def normalize_value(param: Param, value: Any) -> Any:
    """Devuelve el valor canónico o lanza ValueError con el motivo (en español)."""
    if value is None:
        raise ValueError("vacío")
    t = param.type
    if t == "string":
        s = str(value).strip()
        if not s:
            raise ValueError("vacío")
        return s
    if t in ("number", "integer"):
        x = _parse_number(value)
        if x <= 0:
            raise ValueError("debe ser mayor que cero")
        if t == "integer":
            if not x.is_integer():
                raise ValueError("debe ser un entero")
            return int(x)
        return int(x) if x.is_integer() else round(x, 2)
    if t == "enum":
        nv = norm_text(value)
        for canon in param.enum:
            cands = [canon] + list(param.synonyms.get(canon, []))
            if nv in {norm_text(c) for c in cands}:
                return canon
        raise ValueError(f"valor fuera de {list(param.enum)}")
    raise ValueError(f"tipo no soportado: {t}")


def is_empty(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def validate_args(tool: Tool, raw: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str], List[str]]:
    """-> (args_válidos_normalizados, inválidos{nombre: motivo}, obligatorios_sin_valor_válido)."""
    clean: Dict[str, Any] = {}
    invalid: Dict[str, str] = {}
    missing: List[str] = []
    for p in tool.params:
        v = raw.get(p.name)
        if is_empty(v):
            if p.required:
                missing.append(p.name)
            continue
        try:
            clean[p.name] = normalize_value(p, v)
        except ValueError as e:
            invalid[p.name] = str(e)
            if p.required:
                missing.append(p.name)
    return clean, invalid, missing


def normalize_loose(tool: Tool, values: Dict[str, Any]) -> Dict[str, Any]:
    """Para comparar en evaluación: normaliza si puede; si no, texto sin acentos/minúsculas."""
    out: Dict[str, Any] = {}
    for name, v in values.items():
        if is_empty(v) or name not in tool.param_names:
            continue
        try:
            out[name] = normalize_value(tool.param(name), v)
        except ValueError:
            out[name] = norm_text(v)
    return out
