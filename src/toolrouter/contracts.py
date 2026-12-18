"""Tipos de datos que cruzan las fronteras entre componentes.

    Decider      ->  Decision      (qué herramienta)
    Extractor    ->  Extraction    (valores crudos de los parámetros)
    BusinessLogic ->  Result       (la salida estructurada O(u) del enunciado)

Además: ``Context`` (lo que se sabe aparte de la consulta) y ``Example`` (una fila del dataset).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .memory import UserProfile
from .provenance import PROV_ANSWER, PROV_DEFAULT, PROV_MEMORY, PROV_MESSAGE, PROVENANCES  # noqa: F401


@dataclass
class Context:
    """Información disponible además del texto de la consulta, para la lógica de negocio.

    Los componentes de comprensión (``Decider``, ``Extractor``, ``JointModel``) NO reciben este
    contexto: ``Pipeline`` les pasa siempre un ``Context()`` vacío, porque la NLU interpreta solo el
    mensaje actual (no ve la memoria ni la conversación). La memoria la usa únicamente la lógica de negocio (``BusinessLogic``).

    Atributos
    ---------
    profile : UserProfile | None
        Datos almacenados del usuario con los que la lógica de negocio puede completar parámetros
        antes de preguntar. ``None`` si no hay perfil.
    history : list[str]
        Turnos previos de la conversación (reservado).
    """
    profile: Optional[UserProfile] = None
    history: List[str] = field(default_factory=list)


@dataclass
class Decision:
    """Salida de la etapa 1 (``Decider``): qué herramienta corresponde a la consulta.

    Atributos
    ---------
    tool : str | None
        Nombre de la herramienta elegida, o ``None`` si ninguna aplica (OOS).
    confidence : float
        Confianza del decididor en su elección. Las políticas como la cascada por incertidumbre
        la usan para decidir si escalar a un modelo más caro. Convención: mayor = más seguro.
    scores : dict[str, float]
        Puntaje por herramienta (opcional). Permite medir recall@k y reordenar candidatos.
    meta : dict
        Datos auxiliares libres (p. ej. si hubo escalamiento). No afectan al resultado.
    """
    tool: Optional[str]
    confidence: float = 1.0
    scores: Dict[str, float] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_oos(self) -> bool:
        """``True`` si el decididor concluyó que ninguna herramienta aplica."""
        return self.tool is None

    def ranked(self) -> List[str]:
        """Herramientas ordenadas de mayor a menor puntaje (vacío si no hay ``scores``)."""
        return [k for k, _ in sorted(self.scores.items(), key=lambda kv: -kv[1])]


@dataclass
class Extraction:
    """Salida de la etapa 2 (``Extractor``): valores CRUDOS de los parámetros de una herramienta.

    "Crudo" significa tal como aparece en el texto o como lo infiere el modelo, sin normalizar:
    la normalización, el relleno desde el perfil y la validación son trabajo dla lógica de negocio.
    Un parámetro que el extractor no encuentra simplemente no aparece (no se inventa).

    Atributos
    ---------
    values : dict[str, Any]
        ``{nombre_del_parámetro: valor_crudo}``.
    confidences : dict[str, float]
        Confianza por parámetro (opcional). La usan políticas como el extractor híbrido.
    spans : dict[str, tuple[int, int]]
        Posición ``[inicio, fin)`` en la consulta del texto de cada valor, para los extractores
        que extraen fragmentos (opcional).
    references : dict[str, str]
        Referencias a información guardada que el usuario menciona en vez de dar el valor
        (``{parámetro: expresión}``, p. ej. una expresión tipo "lo de siempre"). El extractor solo
        las DETECTA; resolverlas contra la memoria es trabajo de ``BusinessLogic``. Opcional:
        un extractor que no las soporta las deja vacías.
    meta : dict
        Datos auxiliares libres.
    """
    values: Dict[str, Any] = field(default_factory=dict)
    confidences: Dict[str, float] = field(default_factory=dict)
    spans: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    references: Dict[str, str] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Result:
    """Salida final del sistema, O(u) del enunciado: ``(t, A)`` | ``(t, M)`` | ∅.

    Atributos
    ---------
    status : str
        ``"complete"``: herramienta identificada y todos los obligatorios con valor válido, (t, A).
        ``"missing"`` : herramienta identificada pero faltan obligatorios, (t, M).
        ``"oos"``     : ninguna herramienta aplica, ∅.
    tool : str | None
        Herramienta elegida (``None`` si ``status == "oos"``).
    args : dict
        Asignaciones A: ``{parámetro: valor_normalizado}`` solo con valores válidos (venga de la
        consulta o del perfil). Nunca contiene valores inventados.
    missing : list[str]
        Conjunto M: parámetros obligatorios sin valor válido, ordenados por criticidad
        (el primero es el que se pregunta primero).
    invalid : dict[str, str]
        Parámetros que SÍ tenían un valor pero no pasó la validación: ``{parámetro: motivo}``.
    ambiguous : dict[str, list]
        Parámetros cuyo valor la resolución de entidades no pudo decidir: ``{parámetro: candidatos}``.
        Esos parámetros NO están en ``args`` y cuentan como faltantes (hay que preguntar cuál).
    question : str | None
        Pregunta de aclaración por el parámetro más crítico de ``missing`` (``None`` si no falta nada).
    provenance : dict[str, str]
        De dónde salió cada argumento de ``args``; uno de ``PROVENANCES``: ``"message"``, ``"answer"``,
        ``"memory"`` o ``"default"``. Los valores que NO dijo el usuario (``memory`` y ``default``)
        son los que una política de diálogo querría confirmar antes de ejecutar.
    trace : dict
        Salidas intermedias (``Decision``, ``Extraction``) para depurar. No forma parte de la salida lógica.
    """
    status: str
    tool: Optional[str] = None
    args: Dict[str, Any] = field(default_factory=dict)
    missing: List[str] = field(default_factory=list)
    invalid: Dict[str, str] = field(default_factory=dict)
    ambiguous: Dict[str, List[Any]] = field(default_factory=dict)
    question: Optional[str] = None
    provenance: Dict[str, str] = field(default_factory=dict)
    trace: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """La salida lógica como dict JSON-able: ``{"tool": None}`` (OOS), ``{"tool", "args"}``
        (completo) o ``{"tool", "args", "missing", "question"}`` (faltantes)."""
        if self.status == "oos":
            return {"tool": None}
        d: Dict[str, Any] = {"tool": self.tool, "args": self.args}
        if self.status == "missing":
            d["missing"] = self.missing
            d["question"] = self.question
        return d


@dataclass
class Example:
    """Una fila del dataset (una línea de un ``.jsonl``): una consulta con su gold.

    Atributos
    ---------
    id : str
        Identificador único de la fila.
    query : str
        Consulta del usuario en lenguaje natural (el elemento u de U).
    tool : str | None
        Herramienta correcta; ``None`` si la consulta es OOS. Gold de la etapa 1.
    slots : dict
        Valores de parámetros que aparecen literalmente en la consulta, normalizados
        (``{parámetro: valor}``). Gold de la etapa 2 (extracción).
    args : dict
        Argumentos finales esperados tras completar desde el perfil y validar. Gold del pipeline.
    missing : list[str]
        Obligatorios que deben quedar pendientes (conjunto M esperado). Gold de la elicitación.
    profile_id : str | None
        ``user_id`` del perfil de usuario asociado a la consulta, o ``None`` si no hay perfil.
    tags : list[str]
        Etiquetas libres del tipo de caso (ruido, parámetros faltantes, OOS cercano...) para
        desglosar las métricas.
    split : str
        Partición a la que pertenece (p. ej. ``train``, ``dev``, ``test_iid``, ``test_ood``).
    template_id : str | None
        Identificador de la plantilla o fuente de la que salió la consulta (para separar
        formulaciones vistas y no vistas).
    spans : dict[str, list[int]]
        ``{parámetro: [inicio, fin)}`` del valor dentro de ``query``. Sirve para entrenar y
        evaluar extractores por fragmentos.
    """
    id: str
    query: str
    tool: Optional[str]
    slots: Dict[str, Any] = field(default_factory=dict)
    args: Dict[str, Any] = field(default_factory=dict)
    missing: List[str] = field(default_factory=list)
    profile_id: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    split: str = "train"
    template_id: Optional[str] = None
    spans: Dict[str, List[int]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Example":
        return cls(**d)


def load_jsonl(path: str | Path) -> List[Example]:
    """Lee un ``.jsonl`` (una ``Example`` por línea)."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(Example.from_dict(json.loads(line)))
    return out


def save_jsonl(path: str | Path, examples: Sequence[Example]) -> None:
    """Escribe una ``Example`` por línea."""
    with open(path, "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")
