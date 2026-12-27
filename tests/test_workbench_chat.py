"""The chat beside the Script editor, against a scripted provider: a proposed script waits for Apply, one with
errors goes back once and is then dropped, and nothing the model says changes a project or starts a run."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("scipy")

from orbitopt.agent.providers import MockProvider  # noqa: E402
from orbitopt.agent.providers.base import ProviderUnavailableError  # noqa: E402
from orbitopt.viz.optimize import backend  # noqa: E402
from orbitopt.viz.workbench.chat import SYSTEM, ask  # noqa: E402
from orbitopt.viz.workbench.script import parse  # noqa: E402
from test_e16_09_robust_studio_workspace import page, run, settle  # noqa: E402, F401
from test_workbench_script import SMALL, shown  # noqa: E402


def reply(text: str, script: str | None = None) -> str:
    return json.dumps({"reply": text, "script": script})


@pytest.fixture
def model(page, monkeypatch):  # noqa: F811
    """The page connected to a model that answers from ``model.answers``; ``model.seen`` are its requests."""
    class Model:
        answers: list = []
        seen: list = []

    fake = Model()
    fake.answers, fake.seen = [], []

    def answer(request):
        fake.seen.append(request)
        item = fake.answers.pop(0)
        return item(request) if callable(item) else item

    monkeypatch.setattr(backend, "build_chat_provider", lambda choice, script=None: MockProvider(answer))
    page.session.set_connection(backend.ProviderChoice("custom", "local", "test-model"), "rule")
    return fake


def say(page, text: str) -> None:  # noqa: F811
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    page.chat.edit.setPlainText(text)
    QTest.keyClick(page.chat.edit, Qt.Key_Return)
    settle(page)


def asked(request) -> str:
    return request.messages[1].content


# ------------------------------------------------------------------------------------------------- one turn
def test_the_format_the_model_is_told_is_the_format_scripts_have():
    from orbitopt.viz.robust.config import LIMITS, RISK_CRITERIA
    from orbitopt.viz.robust.uncertainty_editor import LAW_FIELDS

    example = SYSTEM.split("The script format:\n")[1].split("\n\nThe criterion")[0]
    lines = [line.split("   (")[0].rstrip() for line in example.splitlines()]
    script = parse("\n".join(lines))
    assert script.spec["criterion"] == "cvar" and len(script.problem["constraints"]) == 1
    assert all(name in SYSTEM for name in RISK_CRITERIA) and str(LIMITS["budget"][1]) in SYSTEM
    assert all(f"{law} ({', '.join(fields)})" in SYSTEM for law, fields in LAW_FIELDS.items())


def test_a_script_with_errors_goes_back_once_with_its_lines():
    seen = []
    answers = [reply("done", SMALL.replace("upper: 2", "upper: wide")), reply("done", SMALL)]

    def model_(request):
        seen.append(request)
        return answers[len(seen) - 1]

    answer = ask(MockProvider(model_), "make it", script="script: orbitopt.optimize/1\n")
    assert answer.script == SMALL and not answer.errors and len(seen) == 2 and answer.tokens > 0
    assert "line 7" in seen[1].messages[-1].content

    broken = reply("done", "problem: [")
    answer = ask(MockProvider([broken, broken]), "make it", script="")
    assert answer.script is None and answer.reply == "done" and "YAML" in answer.errors[0]


# ------------------------------------------------------------------------------------------------- the page
def test_the_offline_mock_has_no_chat(page):  # noqa: F811
    page.show_node("script")
    assert not page.chat.edit.isEnabled() and not page.chat.send_button.isEnabled()
    assert "needs a model" in page.chat.note.text() and page.chat.settings_button.isVisible()


def test_a_proposed_script_waits_for_apply(page, model):  # noqa: F811
    page.load_robust_example()
    page.show_node("script")
    draft, before = page.session.draft, shown(page)
    model.answers = [reply("The need is now 12 t.", before.replace("rhs: 10.0", "rhs: 12.0"))]
    say(page, "At least 12 tonnes")
    assert "test-model" in page.chat.note.text() and not page.chat.settings_button.isVisible()
    assert before in asked(model.seen[0]) and "At least 12 tonnes" in asked(model.seen[0])
    assert page.session.draft is draft and page.script.pending
    assert page.primary_button.text() == "Apply script" and "1 line(s) changed" in page.script.note.text()
    marks = page.script.edit.extraSelections()
    assert [mark.cursor.block().text().strip() for mark in marks] == ["rhs: 12.0"]
    assert page.script.edit.textCursor().block().text().strip() == "rhs: 12.0"         # scrolled to the change
    assert "The need is now 12 t." in page.chat.view.toPlainText()

    # a second message builds on the text that waits, and repeats the conversation
    model.answers = [reply("Twenty.", shown(page).replace("rhs: 12.0", "rhs: 13.0"))]
    say(page, "Make it 13")
    assert "rhs: 12.0" in asked(model.seen[1]) and "The need is now 12 t." in asked(model.seen[1])
    assert "1 line(s) changed" in page.script.note.text()           # against the project, not the last proposal
    page.primary_button.click()
    assert page.session.draft.doc["constraints"][0]["rhs"] == 13.0 and page.runner.outputs == {}

    page.uncertainty.samples.setValue(64)
    run(page)
    model.answers = [reply("The robust plan buys more on contract.")]
    page.show_node("script")
    say(page, "What did it find?")
    assert "Robust plan: x1" in asked(model.seen[2]) and "VERIFIED" in asked(model.seen[2])
    assert not page.script.pending


def test_a_project_can_start_in_the_chat(page, model):  # noqa: F811
    model.answers = [reply("How large may x be?"), reply("Here it is.", SMALL)]
    page._start_chat()
    say(page, "Minimize (x-1)^2")
    assert not page.script.pending and page.session.draft is None
    say(page, "At most 2")
    page.primary_button.click()
    assert page.session.draft.doc["id"] == "small" and page.primary_button.text() == "Confirm and solve"
    assert "How large may x be?" in page.chat.view.toPlainText()         # applying keeps the conversation
    page.new()
    assert page.chat.transcript() == []


def test_a_bad_script_and_a_failed_call_change_nothing(page, model):  # noqa: F811
    page.load_robust_example()
    page.show_node("script")
    before = shown(page)
    bad = reply("Done.", before.replace("samples: 384", "samples: 5"))

    def down(_request):
        raise ProviderUnavailableError("no route to the server")

    model.answers = [bad, bad, down]
    say(page, "Fewer samples")
    assert shown(page) == before and not page.script.pending
    assert "samples must be from 32" in page.chat.view.toPlainText()
    say(page, "Again")
    assert "no route to the server" in page.chat.view.toPlainText() and page.chat.edit.isEnabled()
    assert shown(page) == before and page.primary_button.text() == "Confirm and solve"


def test_text_of_the_model_is_shown_as_text(page, model):  # noqa: F811
    page.show_node("script")
    model.answers = [reply("<img src='http://example.com/x.png'> <b>bold</b>")]
    say(page, "Hello")
    assert "<b>bold</b>" in page.chat.view.toPlainText() and "<img" in page.chat.view.toPlainText()


def test_an_agent_run_reaches_the_model_with_its_best_point(page, model):  # noqa: F811
    page.open_script(SMALL)
    run(page)
    page.show_node("script")
    model.answers = [reply("x is 1.")]
    say(page, "What is x?")
    assert "Best point: {" in asked(model.seen[0]) and '"x"' in asked(model.seen[0]), asked(model.seen[0])


def test_a_plan_shows_no_negative_zero():
    from orbitopt.viz.robust.run_view import _fmt

    assert _fmt(-0.0) == "0" and _fmt(-2.5) == "-2.5"


def test_numbers_the_user_did_not_give_are_listed(page, model):  # noqa: F811
    from orbitopt.viz.workbench.chat import own_numbers

    assert own_numbers("rhs: 12.0\nx1**2 + 7*x2\nsamples: 384\nlower: 1e-3", "买12吨", "0.001", "384") == ["7"]
    page.load_robust_example()
    page.show_node("script")
    law = "      kind: uniform\n      lower: 2.5\n      upper: 4.5\n"
    assert law in shown(page)
    model.answers = [reply("Normal now.", shown(page).replace(law, "      kind: normal\n      mean: 3.0\n"
                                                                   "      sd: 0.55\n"))] * 2
    say(page, "p1 改成正态分布")
    assert "chose or worked out itself: 0.55." in page.chat.view.toPlainText()
    page.script.discard()
    page.chat.clear()
    say(page, "p1 改成正态分布，标准差0.55")
    assert "worked out itself" not in page.chat.view.toPlainText()
