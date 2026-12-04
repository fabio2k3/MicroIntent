"""Tests del esqueleto con un catálogo de juguete."""
import pytest

import toolrouter  # noqa: F401  (registra componentes)
from toolrouter import Context, Decision, Decider, Extraction, Extractor, JointModel, Pipeline, registry
from toolrouter.combinators import CascadeDecider, HybridExtractor
from toolrouter.memory import UserProfile
from toolrouter.orchestrator import Orchestrator
from toolrouter.schema import Param, Tool, ToolCatalog
from toolrouter.validation import normalize_value


@pytest.fixture(scope="module")
def catalog():
    return ToolCatalog([
        Tool("tool_a", "herramienta de prueba A", [
            Param("p1", "string", "primer parámetro", priority=0, question="¿p1?"),
            Param("p2", "number", "segundo parámetro", priority=1, question="¿p2?"),
            Param("p3", "string", "tercer parámetro", memory_key="k3", priority=2),
            Param("p4", "string", "parámetro opcional", required=False),
        ]),
        Tool("tool_b", "herramienta de prueba B", [
            Param("kind", "enum", "tipo", enum=("uno", "dos"), synonyms={"uno": ["primero"]}),
            Param("count", "integer", "entero opcional", required=False),
        ]),
    ])


def test_validation_types(catalog):
    a, b = catalog.get("tool_a").param, catalog.get("tool_b").param
    assert normalize_value(a("p2"), "1,500") == 1500
    assert normalize_value(a("p2"), "1.500") == 1500
    assert normalize_value(a("p2"), "2,5") == 2.5
    assert normalize_value(b("kind"), "Primero") == "uno"
    assert normalize_value(b("count"), "5") == 5
    for bad in ("0", "abc", None):
        with pytest.raises(ValueError):
            normalize_value(a("p2"), bad)
    with pytest.raises(ValueError):
        normalize_value(b("kind"), "tres")
    with pytest.raises(ValueError):
        normalize_value(b("count"), "2.5")


def test_orchestrator_memory_and_missing(catalog):
    prof = UserProfile("u", data={"k3": "valor_guardado"})
    orch = Orchestrator(catalog)
    r = orch.finalize("tool_a", {"p1": "x", "p2": "500"}, prof)
    assert r.status == "complete" and r.args == {"p1": "x", "p2": 500, "p3": "valor_guardado"}
    assert r.provenance["p3"] == "profile"

    r = orch.finalize("tool_a", {"p2": 100}, None)  # sin perfil: no inventa
    assert r.status == "missing" and r.missing == ["p1", "p3"]  # ordenados por prioridad
    assert r.question == "¿p1?"

    r = orch.finalize("tool_a", {"p1": "x", "p2": "abc"}, prof)
    assert r.missing == ["p2"] and "p2" in r.invalid


def test_pipeline_contract_with_dummy_components(catalog):
    class FixedDecider(Decider):
        def decide(self, query, catalog, ctx):
            return Decision("tool_b", 1.0)

    class FixedExtractor(Extractor):
        def extract(self, query, tool, ctx):
            return Extraction({"kind": "dos", "no_existe": 1})

    r = Pipeline(catalog, FixedDecider(), FixedExtractor()).run("x")
    assert r.to_dict() == {"tool": "tool_b", "args": {"kind": "dos"}}

    class Oos(Decider):
        def decide(self, query, catalog, ctx):
            return Decision(None)

    assert Pipeline(catalog, Oos(), FixedExtractor()).run("x").to_dict() == {"tool": None}

    class Hallucinated(Decider):
        def decide(self, query, catalog, ctx):
            return Decision("inventada")

    assert Pipeline(catalog, Hallucinated(), FixedExtractor()).run("x").status == "oos"

    with pytest.raises(ValueError):
        Pipeline(catalog, decider=Oos())


def test_joint_adapters(catalog):
    class J(JointModel):
        def predict(self, query, catalog, ctx, force_tool=None):
            return Decision(force_tool or "tool_b"), Extraction({"kind": "uno"})

    j = J()
    assert Pipeline(catalog, joint=j).run("x").args == {"kind": "uno"}
    assert j.as_decider().decide("x", catalog, Context()).tool == "tool_b"
    assert j.as_extractor(catalog).extract("x", catalog.get("tool_a"), Context()).values == {"kind": "uno"}


def test_cascade_and_hybrid(catalog):
    class Low(Decider):
        def decide(self, q, c, x):
            return Decision("tool_a", 0.1)

    class High(Decider):
        def decide(self, q, c, x):
            return Decision("tool_b", 0.9)

    cas = CascadeDecider(Low(), High(), threshold=0.5)
    assert cas.decide("x", catalog, Context()).tool == "tool_b"
    assert cas.cost_info()["escalation_rate"] == 1.0

    class Empty(Extractor):
        def extract(self, q, t, c):
            return Extraction({})

    class Full(Extractor):
        def extract(self, q, t, c):
            return Extraction({"kind": "uno"})

    hy = HybridExtractor(Empty(), Full())
    assert hy.extract("x", catalog.get("tool_b"), Context()).values == {"kind": "uno"}
    assert hy.cost_info()["fallback_rate"] == 1.0


def test_registry_spec():
    d = registry.build_from_spec("decider", {"name": "cascade", "kwargs": {"primary": {"name": "lexical"}, "fallback": "lexical"}})
    assert isinstance(d, CascadeDecider)
    assert "null" in registry.available("extractor")


def test_lexical_decider_runs_on_toy_catalog(catalog):
    d = registry.build("decider", "lexical", threshold=0.0)
    dec = d.decide("herramienta de prueba A", catalog, Context())
    assert dec.tool == "tool_a" and set(dec.scores) == {"tool_a", "tool_b"}
