"""Importar un módulo aquí lo registra en el registry. Las técnicas con dependencias
pesadas (setfit, transformers...) se importan de forma perezosa dentro de su clase."""
from . import lexical  # noqa: F401
