"""Perfil estructurado del usuario (etapa 3): un diccionario clave -> valor que el
orquestador consulta ANTES de preguntar. La búsqueda es guiada por slot: se busca el
valor del parámetro que falta (``Param.memory_key``), no por similitud semántica."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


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


def load_profiles(path: str | Path) -> Dict[str, UserProfile]:
    """Carga ``[{"user_id": ..., "data": {...}}, ...]`` como ``{user_id: UserProfile}``.
    Si el archivo no existe devuelve ``{}`` (los perfiles son opcionales)."""
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {r["user_id"]: UserProfile(**r) for r in raw}
