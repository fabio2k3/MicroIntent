"""Extractor vacío: no extrae nada. Solo sirve para probar el montaje (contrato, lógica de negocio,
evaluación) sin depender de ningún dominio ni modelo."""
from __future__ import annotations

from ..contracts import Context, Extraction
from ..interfaces import Extractor
from ..registry import register
from ..schema import Tool


@register("extractor", "null")
class NullExtractor(Extractor):
    def extract(self, query: str, tool: Tool, ctx: Context) -> Extraction:
        return Extraction()

    def cost_info(self):
        return {"params": 0, "device": "cpu", "trainable": False}
