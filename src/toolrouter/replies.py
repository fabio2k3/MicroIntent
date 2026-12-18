"""Clasificación de la ACTITUD de una respuesta del usuario (sí / no / cancelar / otra cosa).

El DST la necesita para interpretar respuestas cortas a una confirmación ("sí", "no, esa no") o
detectar que el usuario abandona la tarea. Es una interfaz: el esqueleto trae una versión léxica
simple (listas de palabras, español) y se puede sustituir por un modelo pequeño sin tocar el DST.
"""
from __future__ import annotations

from typing import Iterable, Tuple

from .text import tokenize

REPLY_AFFIRM, REPLY_DENY, REPLY_CANCEL, REPLY_OTHER = "affirm", "deny", "cancel", "other"
REPLY_KINDS = (REPLY_AFFIRM, REPLY_DENY, REPLY_CANCEL, REPLY_OTHER)


class ReplyClassifier:
    """Interfaz: ``classify(message) -> uno de REPLY_KINDS``."""

    def classify(self, message: str) -> str:
        raise NotImplementedError


class LexicalReplyClassifier(ReplyClassifier):
    """Clasificador por listas de palabras (sin acentos, minúsculas).

    Reglas, en orden:
      * ``cancel``: el mensaje (corto, hasta ``max_cancel_tokens`` palabras) contiene alguna de
        las expresiones de cancelación.
      * ``deny``  : empieza con una palabra de negación.
      * ``affirm``: empieza con una palabra de afirmación y es corto (hasta ``max_affirm_tokens``
        palabras); un "sí, pero ..." largo se trata como ``other`` porque suele traer una corrección.
      * ``other`` : cualquier otra cosa.

    Parámetros
    ----------
    affirm, deny : palabras sueltas (sin acentos).
    cancel : expresiones (una o varias palabras, sin acentos).
    """

    def __init__(self, affirm: Iterable[str] = ("si", "ok", "okay", "vale", "dale", "correcto", "confirmo",
                                                "confirmado", "claro", "exacto", "adelante", "perfecto"),
                 deny: Iterable[str] = ("no", "nop", "nope", "incorrecto", "negativo"),
                 cancel: Iterable[str] = ("cancela", "cancelar", "cancelalo", "olvidalo", "olvida", "salir",
                                          "detente", "dejalo", "ya no", "no quiero", "mejor no"),
                 max_affirm_tokens: int = 3, max_cancel_tokens: int = 5) -> None:
        self.affirm = set(affirm)
        self.deny = set(deny)
        self.cancel: Tuple[Tuple[str, ...], ...] = tuple(tuple(c.split()) for c in cancel)
        self.max_affirm_tokens = max_affirm_tokens
        self.max_cancel_tokens = max_cancel_tokens

    def _has_phrase(self, toks: list, phrase: Tuple[str, ...]) -> bool:
        n = len(phrase)
        return any(tuple(toks[i:i + n]) == phrase for i in range(len(toks) - n + 1))

    def classify(self, message: str) -> str:
        toks = tokenize(message)
        if not toks:
            return REPLY_OTHER
        if len(toks) <= self.max_cancel_tokens and any(self._has_phrase(toks, c) for c in self.cancel):
            return REPLY_CANCEL
        if toks[0] in self.deny:
            return REPLY_DENY
        if toks[0] in self.affirm and len(toks) <= self.max_affirm_tokens:
            return REPLY_AFFIRM
        return REPLY_OTHER
