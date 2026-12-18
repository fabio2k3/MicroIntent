"""Componentes de juguete para probar el diálogo (sin dominio real)."""
import re

from toolrouter import (NLU, Decider, Decision, DialogueSystem, EntityResolver, Extraction, Extractor, Param,
                        Resolution, Tool, ToolCatalog)
from toolrouter.text import norm_text


def make_catalog():
    return ToolCatalog([
        Tool("tool_t", "herramienta con varios parámetros", [
            Param("dest", "string", "destinatario", priority=0, question="¿A quién?"),
            Param("amount", "number", "cantidad", priority=1, question="¿Cuánto?"),
            Param("origin", "enum", "origen", enum=("uno", "dos"), synonyms={"uno": ["primera"]},
                  memory_key="k_origin", priority=2, question="¿Desde qué origen?"),
            Param("currency", "enum", "moneda", enum=("c1", "c2"), default="c1"),
        ]),
        Tool("tool_q", "herramienta de un parámetro", [Param("target", "string", "objetivo", question="¿Qué?")]),
    ])


class KwDecider(Decider):
    name = "kw"

    def decide(self, query, catalog, ctx):
        q = norm_text(query)
        if "enviar" in q:
            return Decision("tool_t", 0.9)
        if "consultar" in q:
            return Decision("tool_q", 0.9)
        return Decision(None, 0.9)


class ReExtractor(Extractor):
    """Extractor de juguete por expresiones regulares; ``slots`` limita lo que sabe extraer."""
    name = "re"

    def __init__(self, slots=("dest", "amount", "origin", "currency")):
        self.slots = slots
        self.calls = []

    def extract(self, query, tool, ctx):
        self.calls.append(tool.name)
        v, refs, q = {}, {}, norm_text(query)
        if tool.name == "tool_q":
            m = re.search(r"consultar\s+(\w+)", q)
            return Extraction({"target": m.group(1)} if m else {})
        if "amount" in self.slots and (m := re.search(r"\d[\d.,]*", q)):
            v["amount"] = m.group(0)
        if "dest" in self.slots and (m := re.search(r"\ba\s+([a-z]+)", q)):
            v["dest"] = m.group(1)
        if "origin" in self.slots and (m := re.search(r"\b(uno|dos)\b", q)):
            v["origin"] = m.group(1)
        if "currency" in self.slots and (m := re.search(r"\b(c1|c2)\b", q)):
            v["currency"] = m.group(1)
        if "de siempre" in q:
            refs["origin"] = "lo de siempre"
        return Extraction(v, references=refs)


class ToyEntities(EntityResolver):
    book = {"ana": ["Ana Lopez", "Ana Perez"], "luis": ["Luis Gil"]}

    def resolve(self, tool, param, value, profile):
        if param.name != "dest":
            return Resolution("ok", value)
        every = [c for cs in self.book.values() for c in cs]
        if value in every:
            return Resolution("ok", value)
        cands = self.book.get(str(value).lower(), [])
        if not cands:
            return Resolution("unknown")
        return Resolution("ok", cands[0]) if len(cands) == 1 else Resolution("ambiguous", candidates=cands)



def make_system(catalog, slots=("dest", "amount", "origin", "currency"), policy=None, business=None):
    ext = ReExtractor(slots)
    nlu = NLU(catalog, decider=KwDecider(), extractor=ext)
    return DialogueSystem(nlu, business=business, policy=policy), ext
