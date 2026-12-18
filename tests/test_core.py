"""Tests del esqueleto con un catálogo de juguete."""
import pytest

import toolrouter  # noqa: F401  (registra componentes)
from toolrouter import Context, Decision, Decider, Extraction, Extractor, JointModel, Pipeline, registry
from toolrouter.combinators import CascadeDecider, HybridExtractor
from toolrouter.memory import UserProfile
from toolrouter.business import BusinessLogic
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
        Tool("tool_c", "herramienta de prueba C (con valores por defecto)", [
            Param("q1", "string", "obligatorio sin defecto", priority=0),
            Param("q2", "enum", "obligatorio con defecto y memoria", enum=("uno", "dos"),
                  default="uno", memory_key="k_q2", priority=1),
            Param("q3", "number", "opcional con defecto", required=False, default=10),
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


def test_business_logic_memory_and_missing(catalog):
    prof = UserProfile("u", data={"k3": "valor_guardado"})
    orch = BusinessLogic(catalog)
    r = orch.finalize("tool_a", {"p1": "x", "p2": "500"}, prof)
    assert r.status == "complete" and r.args == {"p1": "x", "p2": 500, "p3": "valor_guardado"}
    assert r.provenance == {"p1": "message", "p2": "message", "p3": "memory"}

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
    assert dec.tool == "tool_a" and set(dec.scores) == {"tool_a", "tool_b", "tool_c"}


# ---------------------------------------------------------------- cambio 1: valores por defecto
def test_default_fills_when_message_and_memory_are_silent(catalog):
    r = BusinessLogic(catalog).finalize("tool_c", {"q1": "x"}, None)
    assert r.status == "complete"
    assert r.args == {"q1": "x", "q2": "uno", "q3": 10}
    assert r.provenance == {"q1": "message", "q2": "default", "q3": "default"}


def test_precedence_message_over_memory_over_default(catalog):
    orch = BusinessLogic(catalog)
    prof = UserProfile("u", data={"k_q2": "dos"})
    # memoria gana al defecto
    r = orch.finalize("tool_c", {"q1": "x"}, prof)
    assert r.args["q2"] == "dos" and r.provenance["q2"] == "memory"
    # el mensaje gana a la memoria
    r = orch.finalize("tool_c", {"q1": "x", "q2": "uno", "q3": 5}, prof)
    assert r.args["q2"] == "uno" and r.provenance["q2"] == "message" and r.args["q3"] == 5


def test_invalid_default_is_rejected_when_building_the_catalog():
    with pytest.raises(ValueError, match="por defecto"):
        ToolCatalog([Tool("t", "d", [Param("p", "enum", "x", enum=("a", "b"), default="c")])])
    with pytest.raises(ValueError, match="por defecto"):
        ToolCatalog([Tool("t", "d", [Param("p", "number", "x", default=-1)])])


def test_default_appears_in_json_schema(catalog):
    props = catalog.get("tool_c").json_schema()["parameters"]["properties"]
    assert props["q2"]["default"] == "uno" and props["q3"]["default"] == 10 and "default" not in props["q1"]


# ---------------------------------------------------------------- cambio 2: procedencia
def test_provenance_sources_can_mark_answers(catalog):
    r = BusinessLogic(catalog).finalize("tool_a", {"p1": "x", "p2": 5, "p3": "z"}, None, sources={"p2": "answer"})
    assert r.provenance == {"p1": "message", "p2": "answer", "p3": "message"}


def test_unknown_provenance_is_rejected(catalog):
    with pytest.raises(ValueError, match="procedencia"):
        BusinessLogic(catalog).finalize("tool_a", {"p1": "x"}, None, sources={"p1": "profile"})


def test_provenance_only_lists_valid_args(catalog):
    r = BusinessLogic(catalog).finalize("tool_a", {"p1": "x", "p2": "abc"}, None)
    assert "p2" not in r.provenance and r.provenance == {"p1": "message"}


# ---------------------------------------------------------------- cambio 3: la NLU no ve la memoria
def test_nlu_components_never_see_profile_or_history(catalog):
    seen = []

    class SpyDecider(Decider):
        def decide(self, query, catalog, ctx):
            seen.append(("decider", ctx))
            return Decision("tool_a", 1.0)

    class SpyExtractor(Extractor):
        def extract(self, query, tool, ctx):
            seen.append(("extractor", ctx))
            return Extraction({"p1": "x", "p2": 1})

    class SpyJoint(JointModel):
        def predict(self, query, catalog, ctx, force_tool=None):
            seen.append(("joint", ctx))
            return Decision("tool_a"), Extraction({"p1": "x", "p2": 1})

    prof = UserProfile("u", data={"k3": "valor_guardado"})
    ctx = Context(profile=prof, history=["turno previo"])
    r1 = Pipeline(catalog, SpyDecider(), SpyExtractor()).run("q", ctx)
    r2 = Pipeline(catalog, joint=SpyJoint()).run("q", ctx)

    assert [k for k, _ in seen] == ["decider", "extractor", "joint"]
    assert all(c.profile is None and c.history == [] for _, c in seen)
    # ...pero la lógica de negocio SÍ usa la memoria
    assert r1.args["p3"] == "valor_guardado" and r1.provenance["p3"] == "memory"
    assert r2.args["p3"] == "valor_guardado"
