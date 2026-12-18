"""Definición formal del problema (esquema de herramientas).

Correspondencia con el enunciado:

    T  = {t_1, ..., t_n}                      ->  ToolCatalog   (conjunto cerrado y conocido de herramientas)
    t_i = (nombre_i, descripción_i, P_i)      ->  Tool
    p_ij = (nombre_ij, tipo_ij, descripción_ij, r_ij)   ->  Param

Extensiones respecto al enunciado (necesarias para la etapa 3, orquestación):
    - ``Param.memory_key``  : de qué clave del perfil del usuario se puede completar el valor.
    - ``Param.question`` / ``Param.priority`` : cómo y en qué orden se pregunta si falta.
    - ``Param.synonyms``    : formas superficiales alternativas de un valor ``enum``.
    - ``Param.default``     : valor por defecto del parámetro (v_0(s)), igual para todos los usuarios.
    - ``Tool.examples``     : frases semilla opcionales (útiles para routers por embeddings).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

PARAM_TYPES = ("string", "integer", "number", "enum")
"""Tipos de dato soportados para un parámetro (ver ``validation.normalize_value``):
    string  : texto libre no vacío.
    integer : entero positivo.
    number  : número positivo (entero o decimal).
    enum    : uno de los valores de ``Param.enum`` (admite sinónimos).
"""

OOS_LABEL = "__oos__"
"""Etiqueta de la clase "ninguna herramienta aplicable" (out-of-scope), para los clasificadores
que necesitan una clase explícita. En las salidas del sistema, OOS se representa con ``tool=None``."""


@dataclass
class Param:
    """Un parámetro de una herramienta: p_ij = (nombre, tipo, descripción, requerido).

    Describe QUÉ dato necesita la herramienta, no su valor. El valor concreto de una consulta
    se representa como un par (nombre -> valor) en ``Extraction.values`` / ``Result.args``.

    Atributos
    ---------
    name : str
        Identificador del parámetro dentro de su herramienta (único por herramienta).
        Es la clave que usan los extractores en ``Extraction.values`` y la clave de ``Result.args``.
    type : str
        Tipo de dato esperado; uno de ``PARAM_TYPES``. Determina cómo se normaliza y valida el valor.
    description : str
        Significado del parámetro y del valor que debe contener, en lenguaje natural. Es la
        información semántica que pueden aprovechar los modelos (p. ej. GLiNER la usa como etiqueta,
        un SLM la incluye en el prompt) y la base de la pregunta por defecto si falta el valor.
    required : bool
        ``True`` si es obligatorio (r_ij = 1): sin un valor válido la llamada no está completa y el
        parámetro pasa a ``Result.missing``. ``False`` si es opcional (r_ij = 0): si falta, simplemente
        no aparece en ``Result.args``.
    enum : tuple[str, ...]
        Solo para ``type == "enum"``: los valores canónicos permitidos. Obligatorio en ese caso.
    synonyms : dict[str, list[str]]
        Solo para ``enum``: formas alternativas con las que el usuario puede escribir cada valor
        canónico, ``{valor_canónico: [sinónimo, ...]}``. Al normalizar, un sinónimo se convierte
        en su valor canónico.
    memory_key : str | None
        Si no es ``None``, y la consulta no trae este parámetro, la lógica de negocio intenta completarlo
        con ``UserProfile.data[memory_key]`` antes de preguntarle al usuario.
    question : str | None
        Pregunta de aclaración (plantilla determinista) que se formula si este parámetro falta.
        Si es ``None`` se genera una a partir de ``description``.
    priority : int
        Criticidad para decidir qué preguntar primero cuando faltan varios (cola de prioridad):
        menor número = se pregunta antes. Los empates se resuelven por orden de declaración.
    default : Any | None
        Valor por defecto v_0(s): lo que se asume si el usuario no lo dice y la memoria tampoco
        lo aporta. Es parte del esquema, por lo tanto igual para todos los usuarios (a diferencia
        de ``memory_key``, que es específico de cada usuario). Debe ser válido para el tipo del
        parámetro: ``ToolCatalog`` lo comprueba al construirse. Un valor tomado del defecto lleva
        la procedencia ``"default"`` en ``Result.provenance``. ``None`` = sin valor por defecto.
        Orden de relleno: mensaje > memoria del usuario > defecto.
    """

    name: str
    type: str
    description: str
    required: bool = True
    enum: Tuple[str, ...] = ()
    synonyms: Dict[str, List[str]] = field(default_factory=dict)
    memory_key: Optional[str] = None
    question: Optional[str] = None
    priority: int = 100
    default: Optional[Any] = None

    def __post_init__(self) -> None:
        if self.type not in PARAM_TYPES:
            raise ValueError(f"tipo de parámetro desconocido: {self.type!r} ({self.name})")
        if self.type == "enum" and not self.enum:
            raise ValueError(f"el parámetro enum {self.name!r} necesita valores")
        self.enum = tuple(self.enum)

    def json_schema(self) -> Dict[str, Any]:
        """Este parámetro como fragmento de JSON Schema (``{"type", "description", ["enum"], ["default"]}``)."""
        t = {"string": "string", "integer": "integer", "number": "number", "enum": "string"}[self.type]
        d: Dict[str, Any] = {"type": t, "description": self.description}
        if self.type == "enum":
            d["enum"] = list(self.enum)
        if self.default is not None:
            d["default"] = self.default
        return d


@dataclass
class Tool:
    """Una herramienta (acción que el sistema puede preparar): t_i = (nombre, descripción, P_i).

    El sistema NO ejecuta la herramienta; solo decide cuál corresponde a la consulta y con qué
    argumentos. Cada ``Tool`` es una clase posible para la etapa de detección de intención.

    Atributos
    ---------
    name : str
        Identificador único de la herramienta dentro del catálogo. Es lo que devuelve un
        ``Decider`` en ``Decision.tool`` y aparece en ``Result.tool``.
    description : str
        Descripción semántica de lo que hace la herramienta. Es la señal principal para los
        decididores sin entrenamiento (zero-shot, embeddings, retrieval) y para los prompts de SLM.
    params : list[Param]
        Parámetros P_i que recibe la herramienta, tanto obligatorios como opcionales. El orden de
        la lista se usa como desempate al ordenar los parámetros faltantes.
    examples : list[str]
        Frases semilla opcionales de cómo un usuario pediría esta herramienta. No son datos de
        entrenamiento; sirven para construir representaciones (p. ej. el vector de la herramienta
        en un router por embeddings) o como ejemplos en un prompt.
    """

    name: str
    description: str
    params: List[Param]
    examples: List[str] = field(default_factory=list)

    def param(self, name: str) -> Param:
        """Devuelve el parámetro con ese nombre; ``KeyError`` si la herramienta no lo tiene."""
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(f"{self.name} no tiene el parámetro {name!r}")

    @property
    def param_names(self) -> List[str]:
        """Nombres de todos los parámetros, en orden de declaración."""
        return [p.name for p in self.params]

    @property
    def required_names(self) -> List[str]:
        """Nombres de los parámetros obligatorios (``required=True``)."""
        return [p.name for p in self.params if p.required]

    def json_schema(self) -> Dict[str, Any]:
        """La herramienta en formato estilo function-calling (``name``, ``description``,
        ``parameters`` como objeto JSON Schema con ``properties`` y ``required``).
        Útil para prompts de SLM y para derivar la gramática de la decodificación restringida."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {p.name: p.json_schema() for p in self.params},
                "required": self.required_names,
                "additionalProperties": False,
            },
        }


class ToolCatalog:
    """El conjunto T de herramientas: cerrado (no cambia en tiempo de ejecución) y conocido
    (todas las técnicas lo reciben completo).

    Es la fuente de verdad del problema: los deciders lo usan para saber entre qué elegir, los
    extractores para saber qué slots buscar y la lógica de negocio para validar y calcular los faltantes.

    Parámetros
    ----------
    tools : list[Tool]
        Herramientas del catálogo; sus nombres deben ser únicos.
    domain : str
        Etiqueta informativa del dominio al que pertenece el catálogo (no se usa en la lógica).
    """

    def __init__(self, tools: List[Tool], domain: str = "") -> None:
        names = [t.name for t in tools]
        if len(set(names)) != len(names):
            raise ValueError("nombres de herramienta duplicados")
        from .validation import normalize_value  # import tardío: validation importa este módulo

        for t in tools:  # un defecto inválido se detecta al construir el catálogo, no en producción
            for p in t.params:
                if p.default is not None:
                    try:
                        normalize_value(p, p.default)
                    except ValueError as e:
                        raise ValueError(f"valor por defecto inválido en {t.name}.{p.name}: {e}") from None
        self.domain = domain
        self._tools: Dict[str, Tool] = {t.name: t for t in tools}

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def get(self, name: str) -> Tool:
        """Herramienta por nombre; ``KeyError`` si no existe."""
        return self._tools[name]

    @property
    def names(self) -> List[str]:
        """Nombres de las herramientas, en orden de declaración."""
        return list(self._tools)

    def labels(self, with_oos: bool = True) -> List[str]:
        """Etiquetas de clasificación: los nombres de las herramientas y, si ``with_oos``,
        la clase ``OOS_LABEL`` ("ninguna herramienta aplicable")."""
        return self.names + ([OOS_LABEL] if with_oos else [])

    def json_schemas(self) -> List[Dict[str, Any]]:
        """Todas las herramientas en formato function-calling (ver ``Tool.json_schema``)."""
        return [t.json_schema() for t in self]

    @classmethod
    def from_json(cls, path: str | Path) -> "ToolCatalog":
        """Carga el catálogo desde un JSON ``{"domain": str, "tools": [{"name", "description",
        "examples"?, "params": [{...campos de Param...}]}]}``."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        tools = []
        for t in raw["tools"]:
            params = [Param(**p) for p in t["params"]]
            tools.append(Tool(t["name"], t["description"], params, t.get("examples", [])))
        return cls(tools, domain=raw.get("domain", ""))
