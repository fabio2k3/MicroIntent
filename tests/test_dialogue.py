"""Tests del diálogo multi-turno (NLU -> DST -> negocio -> política -> NLG) con componentes de juguete."""
import pytest
from toys import ToyEntities, make_catalog, make_system

from toolrouter import BusinessLogic, Policy, PolicyConfig
from toolrouter.memory import UserProfile
from toolrouter.state import (ACT_ASK, ACT_CANCEL, ACT_CONFIRM, ACT_EXECUTE, ACT_REJECT, STATUS_ACTIVE,
                              STATUS_DONE)


@pytest.fixture(scope="module")
def catalog():
    return make_catalog()


def system(catalog, **kw):
    return make_system(catalog, **kw)


def run(sys_, msgs, profile=None):
    st, outs = sys_.new_state("u"), []
    for m in msgs:
        outs.append(sys_.step(m, st, profile))
    return st, outs


def test_ask_answer_confirm_default_execute_and_memory_write(catalog):
    s, ext = system(catalog, slots=("dest", "amount"))  # 'origin' solo puede salir como respuesta suelta
    prof = UserProfile("u")
    st, (o1, o2, o3) = run(s, ["enviar 500 a ana", "la dos", "sí"], prof)

    assert o1.act.kind == ACT_ASK and o1.act.slot == "origin" and o1.text == "¿Desde qué origen?"
    assert o2.act.kind == ACT_CONFIRM and o2.act.slots == ["currency"]  # el defecto no lo dijo el usuario
    assert "currency = c1 (por defecto)" in o2.text
    assert o2.result.provenance["origin"] == "answer" and o2.result.provenance["dest"] == "message"
    assert o3.act.kind == ACT_EXECUTE and st.status == STATUS_DONE
    assert o3.act.payload == {"tool": "tool_t", "args": {"dest": "ana", "amount": 500, "origin": "dos", "currency": "c1"}}
    assert o3.memory_updates == {"k_origin": "dos"} and prof.get("k_origin") == "dos"


def test_memory_value_is_confirmed_denied_and_asked_again(catalog):
    s, _ = system(catalog)
    prof = UserProfile("u", {"k_origin": "dos"})
    st, (o1, o2, o3, o4) = run(s, ["enviar 100 a luis", "no", "uno", "c2"], prof)

    assert o1.act.kind == ACT_CONFIRM and set(o1.act.slots) == {"origin", "currency"}
    assert o1.act.provenance == {"origin": "memory", "currency": "default"}
    assert o2.act.kind == ACT_ASK and o2.act.slot == "origin"      # lo rechazado NO se rellena de nuevo
    assert o3.act.kind == ACT_ASK and o3.act.slot == "currency"
    assert o4.act.kind == ACT_EXECUTE and o4.act.payload["args"]["origin"] == "uno"
    assert prof.get("k_origin") == "uno"                            # la memoria se actualiza con lo confirmado


def test_affirm_pins_memory_value_so_it_is_not_asked_twice(catalog):
    s, _ = system(catalog)
    prof = UserProfile("u", {"k_origin": "dos"})
    st, (o1, o2) = run(s, ["enviar 100 a luis", "sí"], prof)
    assert o1.act.kind == ACT_CONFIRM and o2.act.kind == ACT_EXECUTE
    assert st.slots["origin"].confirmed and st.slots["origin"].provenance == "memory"
    assert o2.result.provenance["origin"] == "memory"


def test_correction_while_confirming(catalog):
    s, _ = system(catalog)
    prof = UserProfile("u", {"k_origin": "dos"})
    _, (o1, o2, o3) = run(s, ["enviar 100 a luis", "mejor 700", "sí"], prof)
    assert o2.act.kind == ACT_CONFIRM and o2.result.args["amount"] == 700   # corrigió y vuelve a confirmar
    assert o3.act.kind == ACT_EXECUTE and o3.act.payload["args"]["amount"] == 700


def test_topic_switch_while_asking(catalog):
    s, _ = system(catalog, slots=("dest", "amount"))
    st, (o1, o2) = run(s, ["enviar 500 a ana", "consultar saldo"])
    assert o1.act.kind == ACT_ASK
    assert o2.act.kind == ACT_EXECUTE and o2.act.payload == {"tool": "tool_q", "args": {"target": "saldo"}}


def test_extractor_is_called_with_the_open_tool_on_replies(catalog):
    s, ext = system(catalog, slots=("dest", "amount"))
    run(s, ["enviar 500 a ana", "la dos"])
    assert ext.calls == ["tool_t", "tool_t"]  # 2.º turno: extractor con la herramienta ya conocida, sin re-detectar


def test_cancel_and_no_progress(catalog):
    s, _ = system(catalog, slots=("dest", "amount"))
    _, (o1, o2) = run(s, ["enviar 500 a ana", "olvídalo"])
    assert o2.act.kind == ACT_CANCEL and o2.act.reason == "user_cancel" and o2.text == "De acuerdo, lo dejamos aquí."

    _, outs = run(s, ["enviar 500 a ana", "blablabla", "blablabla", "blablabla"])
    assert [o.act.kind for o in outs] == [ACT_ASK, ACT_ASK, ACT_ASK, ACT_CANCEL]
    assert outs[-1].act.reason == "no_progress"


def test_oos_is_rejected_and_next_message_starts_a_new_task(catalog):
    s, _ = system(catalog)
    st, (o1, o2) = run(s, ["hola, qué tal", "consultar saldo"])
    assert o1.act.kind == ACT_REJECT and o2.act.kind == ACT_EXECUTE and st.status == STATUS_DONE


def test_confirm_always_asks_even_when_everything_was_said(catalog):
    s, _ = system(catalog, policy=Policy(PolicyConfig(confirm_always=True)))
    _, (o1, o2) = run(s, ["enviar 500 a ana dos c2", "sí"])
    assert o1.act.kind == ACT_CONFIRM and o1.act.reason == "all" and o1.text.startswith("Voy a ejecutar «tool_t»")
    assert o2.act.kind == ACT_EXECUTE


def test_reference_to_memory_is_resolved_and_confirmed(catalog):
    s, _ = system(catalog)
    _, (o1,) = run(s, ["enviar 500 a ana, lo de siempre c2"], UserProfile("u", {"k_origin": "uno"}))
    assert o1.act.kind == ACT_CONFIRM and o1.act.provenance["origin"] == "memory"
    _, (o2,) = run(s, ["enviar 500 a ana, lo de siempre c2"])  # sin memoria no se inventa: se pregunta
    assert o2.act.kind == ACT_ASK and o2.act.slot == "origin"


def test_ambiguous_entity_is_asked_with_options_and_picked_by_number(catalog):
    s, _ = system(catalog, business=BusinessLogic(catalog, entity_resolver=ToyEntities()))
    prof = UserProfile("u", {"k_origin": "dos"})
    st, (o1, o2, o3) = run(s, ["enviar 500 a ana c2", "2", "sí"], prof)
    assert o1.act.kind == ACT_ASK and o1.act.slot == "dest" and o1.act.options == ["Ana Lopez", "Ana Perez"]
    assert "Ana Lopez, Ana Perez" in o1.text
    assert o2.act.kind == ACT_CONFIRM and o2.result.args["dest"] == "Ana Perez"
    assert o3.act.kind == ACT_EXECUTE and o3.act.payload["args"]["dest"] == "Ana Perez"


def test_unknown_entity_is_invalid_and_asked_again(catalog):
    s, _ = system(catalog, business=BusinessLogic(catalog, entity_resolver=ToyEntities()))
    _, (o1,) = run(s, ["enviar 500 a zoe dos c2"])
    assert o1.act.kind == ACT_ASK and o1.act.slot == "dest" and "zoe" in o1.text


def test_state_is_per_conversation_not_per_system(catalog):
    s, _ = system(catalog, slots=("dest", "amount"))
    a, b = s.new_state("a"), s.new_state("b")
    s.step("enviar 500 a ana", a)
    out = s.step("consultar saldo", b)  # otra conversación: no hay pregunta abierta
    assert out.act.kind == ACT_EXECUTE and a.status == STATUS_ACTIVE and a.tool == "tool_t"


# ---------------------------------------------------------------- NLU con componentes parciales
def test_nlu_with_a_single_component_and_chained_mode(catalog):
    from toys import KwDecider, ReExtractor

    from toolrouter import NLU, MissingComponentError
    only_dec, only_ext = NLU(catalog, decider=KwDecider()), NLU(catalog, extractor=ReExtractor())
    both = NLU(catalog, decider=KwDecider(), extractor=ReExtractor())

    assert only_dec.detect("enviar 5 a ana").tool == "tool_t" and not only_dec.can_extract
    assert only_ext.extract("enviar 5 a ana", "tool_t").values["dest"] == "ana" and not only_ext.can_detect
    with pytest.raises(MissingComponentError):
        only_dec.extract("x", "tool_t")
    with pytest.raises(MissingComponentError):
        only_ext.detect("x")
    with pytest.raises(MissingComponentError):
        only_dec.interpret("x")
    with pytest.raises(ValueError):
        NLU(catalog)

    i = both.interpret("enviar 5 a ana")  # decider -> extractor
    assert i.decision.tool == "tool_t" and i.extraction.values["dest"] == "ana"
    assert both.interpret("hola").extraction is None  # OOS: el extractor no corre


def test_pipeline_and_dialogue_still_require_both_stages(catalog):
    from toys import KwDecider

    from toolrouter import NLU, DialogueStateTracker, Pipeline
    with pytest.raises(ValueError):
        Pipeline(catalog, decider=KwDecider())
    with pytest.raises(ValueError):
        DialogueStateTracker(NLU(catalog, decider=KwDecider()))
