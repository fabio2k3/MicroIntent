"""Lógica de negocio (el mismo CÓDIGO para todos los pipelines; no es un modelo).

Dado (herramienta, valores crudos, memoria del usuario) calcula el estado de los argumentos:

  1. completa los parámetros vacíos, en este orden de prioridad:
       mensaje  >  referencia a memoria  >  memoria del usuario (``Param.memory_key``)
                >  valor por defecto (``Param.default``);
  2. normaliza y valida contra el esquema;
  3. resuelve entidades (opcional, ver ``EntityResolver``): valor -> entidad canónica, o ambiguo;
  4. calcula M (obligatorios sin valor válido), los ordena por criticidad;
  5. formula UNA pregunta con plantilla (para el uso de una sola pasada).

Nunca inventa valores: lo que no está ni en el mensaje, ni en la memoria, ni es un defecto
declarado en el esquema, queda en M. Cada argumento de salida lleva su procedencia
(``provenance.PROVENANCES``).

No decide qué hacer a continuación (preguntar, confirmar, ejecutar): eso es la política.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Container, Dict, List, Mapping, Optional

from .contracts import Result
from .elicitation import build_question, rank_missing
from .memory import UserProfile
from .provenance import PROV_DEFAULT, PROV_MEMORY, PROV_MESSAGE, PROVENANCES
from .schema import Param, Tool, ToolCatalog
from .validation import is_empty, validate_args

RES_OK, RES_AMBIGUOUS, RES_UNKNOWN = "ok", "ambiguous", "unknown"


@dataclass
class Resolution:
    """Resultado de resolver un valor contra las entidades conocidas (κ en el diseño).

    ``status`` es ``"ok"`` (``value`` es la entidad canónica), ``"ambiguous"`` (``candidates``
    son las entidades posibles) o ``"unknown"`` (no corresponde a ninguna).
    """
    status: str
    value: Any = None
    candidates: List[Any] = field(default_factory=list)


class EntityResolver:
    """Interfaz opcional: convierte un valor válido en una entidad concreta del sistema.

    Sirve para parámetros cuyo valor debe existir en algún registro (p. ej. un nombre que hay
    que buscar entre los contactos del usuario). El esqueleto no trae implementaciones: el dominio
    define la suya. Debe ser idempotente: resolver una entidad ya canónica devuelve ``"ok"``.
    """

    def resolve(self, tool: Tool, param: Param, value: Any, profile: Optional[UserProfile]) -> Resolution:
        return Resolution(RES_OK, value)


class ReferenceResolver:
    """Interfaz opcional: resuelve una referencia a memoria detectada por la NLU.

    ``resolve`` recibe la expresión (``Extraction.references[param]``) y devuelve el valor, o
    ``None`` si no puede resolverla. La implementación por defecto toma el valor que la memoria
    guarda para ``Param.memory_key`` (cualquier referencia a ese parámetro significa «el que ya
    tengo guardado»).
    """

    def resolve(self, tool: Tool, param: Param, expression: str, profile: Optional[UserProfile]) -> Any:
        if profile is not None and param.memory_key:
            return profile.get(param.memory_key)
        return None


class BusinessLogic:
    """Lógica de negocio común: relleno, validación, resolución de entidades y faltantes.

    Parámetros
    ----------
    catalog : ToolCatalog
        Catálogo de herramientas.
    entity_resolver, reference_resolver : opcionales
        Ver ``EntityResolver`` y ``ReferenceResolver``.
    """

    def __init__(self, catalog: ToolCatalog, entity_resolver: Optional[EntityResolver] = None,
                 reference_resolver: Optional[ReferenceResolver] = None) -> None:
        self.catalog = catalog
        self.entities = entity_resolver
        self.references = reference_resolver or ReferenceResolver()

    def finalize(self, tool_name: str, raw_values: Dict[str, Any],
                 profile: Optional[UserProfile] = None,
                 sources: Optional[Dict[str, str]] = None,
                 references: Optional[Mapping[str, str]] = None,
                 blocked: Container[str] = ()) -> Result:
        """Convierte los valores crudos en un ``Result``.

        Parámetros
        ----------
        tool_name : herramienta ya elegida.
        raw_values : valores crudos (``Extraction.values`` o los del estado del diálogo).
        profile : memoria del usuario; ``None`` si no hay.
        sources : procedencia de los valores de ``raw_values`` cuando no vienen del mensaje actual,
            ``{parámetro: origen}`` con origen en ``PROVENANCES`` (por defecto ``"message"``).
            El DST marca así las respuestas del usuario (``"answer"``) y lo ya aportado por memoria.
        references : ``{parámetro: expresión}`` detectadas por la NLU (ver ``Extraction.references``).
        blocked : parámetros cuyo relleno automático está desactivado (el usuario rechazó el valor
            propuesto): si faltan, quedan pendientes aunque haya memoria o defecto.
        """
        tool = self.catalog.get(tool_name)
        sources = sources or {}
        bad = {o for o in sources.values() if o not in PROVENANCES}
        if bad:
            raise ValueError(f"procedencia desconocida: {sorted(bad)}; válidas: {list(PROVENANCES)}")

        values = {k: v for k, v in raw_values.items() if k in tool.param_names}
        provenance: Dict[str, str] = {k: sources.get(k, PROV_MESSAGE) for k, v in values.items() if not is_empty(v)}

        for p in tool.params:
            if not is_empty(values.get(p.name)) or p.name in blocked:
                continue
            if references and p.name in references:
                ref = self.references.resolve(tool, p, references[p.name], profile)
                if not is_empty(ref):
                    values[p.name], provenance[p.name] = ref, PROV_MEMORY
                    continue
            if profile is not None and p.memory_key:
                stored = profile.get(p.memory_key)
                if not is_empty(stored):
                    values[p.name], provenance[p.name] = stored, PROV_MEMORY
                    continue
            if p.default is not None:
                values[p.name], provenance[p.name] = p.default, PROV_DEFAULT

        args, invalid, missing = validate_args(tool, values)
        ambiguous: Dict[str, List[Any]] = {}
        if self.entities is not None:
            for name in list(args):
                res = self.entities.resolve(tool, tool.param(name), args[name], profile)
                if res.status == RES_OK:
                    args[name] = res.value
                    continue
                del args[name]
                if res.status == RES_AMBIGUOUS:
                    ambiguous[name] = list(res.candidates)
                else:
                    invalid[name] = f"no se encontró «{values[name]}»"
                if tool.param(name).required:
                    missing.append(name)
        provenance = {k: v for k, v in provenance.items() if k in args}

        ranked = rank_missing(tool, missing)
        return Result(
            status="missing" if ranked else "complete",
            tool=tool_name,
            args=args,
            missing=ranked,
            invalid=invalid,
            ambiguous=ambiguous,
            question=build_question(tool, ranked, invalid, ambiguous),
            provenance=provenance,
        )
