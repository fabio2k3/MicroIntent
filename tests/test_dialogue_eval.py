"""Tests de la evaluación multi-turno (formato de diálogos, reproducción y métricas)."""
import json
from pathlib import Path

import pytest
from toys import make_catalog, make_system

from toolrouter.data import Domain
from toolrouter.dialogues import DialogueExample, DialogueTurn, load_dialogues, save_dialogues, validate_dialogue
from toolrouter.eval.dialogue_metrics import dialogue_metrics, task_success
from toolrouter.eval.dialogue_runner import eval_dialogue_spec, replay
from toolrouter.memory import UserProfile


@pytest.fixture(scope="module")
def setup():
    cat = make_catalog()
    system, _ = make_system(cat, slots=("dest", "amount"))
    dom = Domain(Path("."), cat, {"u": UserProfile("u")})
    return cat, system, dom


def ok_dialogue():
    return DialogueExample("ok", user_id="u", tags=["ask+confirm"], turns=[
        DialogueTurn("enviar 500 a ana", {"act": "ask", "tool": "tool_t",
                                          "slots": {"dest": "ana", "amount": 500, "currency": "c1"},
                                          "provenance": {"dest": "message", "currency": "default"}}),
        DialogueTurn("la dos", {"act": "confirm", "provenance": {"origin": "answer"}}),
        DialogueTurn("sí", {"act": "execute"}),
    ], outcome={"status": "executed", "tool": "tool_t",
                "args": {"dest": "ana", "amount": 500, "origin": "dos", "currency": "c1"},
                "memory": {"k_origin": "dos"}})


def test_replay_and_metrics_on_a_perfect_dialogue(setup):
    cat, system, dom = setup
    run = replay(system, ok_dialogue(), dom)
    assert run.final_status == "executed" and task_success(run, cat)
    m = dialogue_metrics([run], cat)
    assert m["task_success"]["mean"] == 1.0 and m["wrong_execution_rate"] == 0.0
    assert m["joint_goal_accuracy"] == 1.0 and m["act_accuracy"] == 1.0
    assert m["provenance_accuracy"] == 1.0 and m["memory_exact"] == 1.0
    assert m["avg_user_turns"] == 3 and m["avg_questions"] == 1 and m["avg_confirmations"] == 1
    assert m["by_tag"]["ask+confirm"] == {"n": 1, "success": 1.0}


def test_replay_does_not_leak_memory_between_dialogues(setup):
    _, system, dom = setup
    replay(system, ok_dialogue(), dom)
    assert dom.profiles["u"].get("k_origin") is None  # se trabajó sobre una copia


def test_wrong_execution_is_counted(setup):
    cat, system, dom = setup
    bad = DialogueExample("bad", user_id="u", turns=[DialogueTurn("consultar saldo")],
                          outcome={"status": "rejected"})  # el sistema ejecuta, el gold decía rechazar
    run = replay(system, bad, dom)
    m = dialogue_metrics([run, replay(system, ok_dialogue(), dom)], cat)
    assert run.final_status == "executed" and not task_success(run, cat)
    assert m["task_success"]["mean"] == 0.5 and m["wrong_execution_rate"] == 0.5


def test_rejected_and_open_outcomes(setup):
    cat, system, dom = setup
    oos = DialogueExample("oos", turns=[DialogueTurn("hola", {"act": "reject", "tool": None})],
                          outcome={"status": "rejected"})
    unfinished = DialogueExample("open", turns=[DialogueTurn("enviar 500 a ana")], outcome={"status": "executed",
                                 "tool": "tool_t", "args": {}})
    r1, r2 = replay(system, oos, dom), replay(system, unfinished, dom)
    assert task_success(r1, cat) and r1.final_status == "rejected"
    assert r2.final_status == "open" and not task_success(r2, cat)


def test_dialogue_file_roundtrip_and_validation(tmp_path):
    p = tmp_path / "d.jsonl"
    save_dialogues(p, [ok_dialogue()])
    back = load_dialogues(p)
    assert back[0].turns[1].gold["provenance"] == {"origin": "answer"} and validate_dialogue(back[0]) == []
    bad = DialogueExample("x", turns=[DialogueTurn(" ", {"act": "nope"})], outcome={"status": "executed"})
    errs = validate_dialogue(bad)
    assert len(errs) == 3


def test_eval_dialogue_spec_runs_from_a_domain_folder(tmp_path):
    (tmp_path / "tools.json").write_text(json.dumps({"domain": "toy", "tools": [
        {"name": "tool_a", "description": "alfa uno", "params": [{"name": "p", "type": "string", "description": "d"}]},
        {"name": "tool_b", "description": "beta dos", "params": []}]}), encoding="utf-8")
    (tmp_path / "profiles.json").write_text(json.dumps([{"user_id": "u", "data": {}}]), encoding="utf-8")
    row = {"id": "1", "query": "alfa uno", "tool": "tool_a", "split": "train"}
    for name in ("train", "dev"):
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    save_dialogues(tmp_path / "dlg.jsonl", [DialogueExample("d", user_id="u", turns=[DialogueTurn("alfa uno")],
                                                            outcome={"status": "cancelled"})])
    dom = Domain.load(tmp_path)
    spec = {"name": "lex+null", "decider": "lexical", "extractor": "null", "policy": {"confirm_always": True}}
    r = eval_dialogue_spec(spec, dom, dom.split("train"), dom.split("dev"), dom.dialogues("dlg"))
    assert r["name"] == "lex+null" and r["dialogue"]["n"] == 1 and "task_success" in r["dialogue"]
    bad = DialogueExample("b", turns=[], outcome={"status": "?"})
    with pytest.raises(ValueError, match="mal formados"):
        eval_dialogue_spec(spec, dom, [], [], [bad])
