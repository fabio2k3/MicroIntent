"""Memoria del usuario: un diccionario clave -> valor que la lógica de negocio consulta ANTES de
preguntar y que se actualiza SOLO con datos confirmados al ejecutar una operación.

La búsqueda es guiada por slot: se busca el valor del parámetro que falta (``Param.memory_key``),
no por similitud semántica.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .provenance import PROV_DEFAULT
from .schema import Tool


@dataclass
class UserProfile:
    """Datos almacenados de un usuario que sirven para completar parámetros que la consulta no trae.

    Atributos
    ---------
    user_id : str
        Identificador único del usuario (es lo que referencia ``Example.profile_id``).
    data : dict[str, Any]
        Pares ``{clave: valor}``. Un parámetro con ``memory_key == k`` se completa con ``data[k]``
        cuando la consulta no lo menciona.
    """
    user_id: str
    data: Dict[str, Any] = field(default_factory=dict)

    def get(self, key: str) -> Optional[Any]:
        """Valor guardado para ``key``, o ``None`` si no existe."""
        return self.data.get(key)

    def set(self, key: str, value: Any) -> None:
        """Guarda (o reemplaza) el valor de ``key``."""
        self.data[key] = value


def write_back(profile: UserProfile, tool: Tool, args: Mapping[str, Any],
               provenance: Mapping[str, str]) -> Dict[str, Any]:
    """Actualiza la memoria con los argumentos de una operación ya CONFIRMADA y ejecutada.

    Solo se guardan los parámetros que declaran ``memory_key`` y cuyo valor no vino del defecto del
    esquema (un valor por defecto es de todos, no una preferencia del usuario). Devuelve lo que
    se escribió, ``{clave_de_memoria: valor}``, para poder auditarlo y evaluarlo.

    Importante: esta función no decide si los datos están confirmados; quien la llama (el sistema
    de diálogo) debe invocarla únicamente tras una acción de ejecución.
    """
    written: Dict[str, Any] = {}
    for p in tool.params:
        if p.memory_key and p.name in args and provenance.get(p.name) != PROV_DEFAULT:
            profile.set(p.memory_key, args[p.name])
            written[p.memory_key] = args[p.name]
    return written


def load_profiles(path: str | Path) -> Dict[str, UserProfile]:
    """Carga ``[{"user_id": ..., "data": {...}}, ...]`` como ``{user_id: UserProfile}``.
    Si el archivo no existe devuelve ``{}`` (los perfiles son opcionales)."""
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {r["user_id"]: UserProfile(**r) for r in raw}


def save_profiles(path: str | Path, profiles: Mapping[str, UserProfile]) -> None:
    """Escribe los perfiles en el mismo formato que lee ``load_profiles``."""
    rows = [{"user_id": u.user_id, "data": u.data} for u in profiles.values()]
    Path(path).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
