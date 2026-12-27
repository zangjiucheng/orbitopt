"""Research scripts, model preferences and the boundary between two tasks."""
import json
import os

import pytest

pytest.importorskip("PySide6")

import test_research_page as research
import test_research_script as scripts
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog, QMessageBox

from orbitopt import llm_env
from orbitopt.viz.optimize.settings import research_overrides
from orbitopt.viz.research.config import ModelCaps, RunConfig
from orbitopt.viz.research.runs import Runs

no_provider = research.no_provider
qapp = research.qapp
open_research = research.open_page
fake_model = scripts.model


@pytest.mark.parametrize("draft", ["invalid: [", "# keep this exact comment\n", "edited"])
def test_cancel_or_save_before_replacing(open_research, tmp_path, monkeypatch, draft):
    page = open_research(tmp_path)
    page.open_script(scripts.TOUR)
    script = page.script_page
    editor = script.script.edit
    if draft == "edited":
        draft = editor.toPlainText().replace("mars", "saturn")
    elif draft.startswith("#"):
        draft += editor.toPlainText()
    editor.setPlainText(draft)
    script.chat.add("you", "tour only")
    page.open_orbit(scripts.ORBIT)
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Cancel)
    page.orbit_card.chat_button.click()
    assert page.stack.currentWidget() is page._orbit_card_page
    assert editor.toPlainText() == draft and script.chat.transcript()
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Save)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: ("", ""))
    page.orbit_card.chat_button.click()
    assert editor.toPlainText() == draft
    saved = tmp_path / "draft.yaml"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(saved), ""))
    page.orbit_card.chat_button.click()
    assert saved.read_text() == draft
    assert script.script.script == scripts.Task(scripts.ORBIT)
    assert not script.chat.transcript() and not editor.document().isUndoAvailable()


def test_different_task_does_not_send_previous_chat(open_research, tmp_path, fake_model):
    page = open_research(tmp_path)
    page.open_script(scripts.TOUR)
    script = page.script_page
    script.chat.add("you", "unique-previous-instruction")
    script.chat.edit.setPlainText("unsent draft")
    page.open_script(scripts.TOUR)
    assert script.chat.transcript()
    page.open_script(scripts.ORBIT)
    assert not script.chat.edit.toPlainText()
    fake_model.answers = [scripts.reply("ready")]
    scripts.say(page, "current question")
    page.pump(lambda: len(script.chat.transcript()) == 2)
    assert "unique-previous-instruction" not in str(fake_model.seen[0].messages)


def test_open_file_and_failed_save(open_research, tmp_path, monkeypatch):
    page = open_research(tmp_path)
    page.open_script(scripts.TOUR)
    script = page.script_page
    script.chat.add("you", "earlier")
    other = tmp_path / "orbit.yaml"
    other.write_text(scripts.render(scripts.Task(scripts.ORBIT)))
    script.script.edit.appendPlainText("# unsaved")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(other), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Save)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(tmp_path), ""))
    script.script.open_button.click()
    assert script.script.edit.toPlainText().endswith("# unsaved") and script.chat.transcript()
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Discard)
    script.script.open_button.click()
    assert script.script.script == scripts.Task(scripts.ORBIT) and not script.chat.transcript()


def test_connection_shared_without_global_changes(open_research, tmp_path, monkeypatch, fake_model):
    settings = QSettings(str(tmp_path / "prefs.ini"), QSettings.IniFormat)
    assert research_overrides(settings) is None
    settings.setValue("optimize/connection", json.dumps({"source": "local", "model": "other", "timeout": "20"}))
    overrides = research_overrides(settings)
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid")
    page = open_research(tmp_path)
    page.open_card(RunConfig("demo", "demo", ModelCaps(7, 9000)))
    page.set_connection(overrides)
    assert page.card.config().model == ModelCaps(7, 9000)
    assert "other" in page.card.proposer.currentText()
    page.open_script(scripts.TOUR)
    seen = []
    mock = llm_env.provider_from_env()
    monkeypatch.setattr(llm_env, "provider_from_env", lambda env: seen.append(env["LLM_MODEL"]) or mock)
    fake_model.answers = [scripts.reply("done")]
    scripts.say(page, "go")
    page.pump(lambda: len(page.script_page.chat.transcript()) == 2)
    assert seen == ["other"]
    child = {}

    class Process:
        pid = 123

    def spawn(*args, **kw):
        child.update(kw["env"])
        return Process()

    monkeypatch.setattr("subprocess.Popen", spawn)
    Runs().start(tmp_path, page.card.config(), overrides)
    assert child["LLM_MODEL"] == "other" and not child["LLM_BASE_URL"]
    assert child["LLM_TIMEOUT_S"] == "20.0" and os.environ["LLM_MODEL"] == "test-model"
    settings.setValue("optimize/connection", '{"source": "mock"}')
    page.set_connection(research_overrides(settings))
    assert not page.script_page.chat.edit.isEnabled()
    assert not page.card.start_button.isEnabled() and not page.script_page.chat.transcript()


def test_window_applies_connection_and_guards_reviewed_script(qapp, tmp_path, monkeypatch):
    pytest.importorskip("pyvista")
    pytest.importorskip("pyvistaqt")
    import PySide6.QtCore

    from orbitopt.flightlab.ui import nav
    from orbitopt.viz.app import MissionControlWindow

    class Settings(QSettings):
        def __init__(self, *args, **kwargs):
            super().__init__(str(tmp_path / "app.ini"), QSettings.IniFormat)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ORBITOPT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(PySide6.QtCore, "QSettings", Settings)
    monkeypatch.setattr(nav, "QSettings", Settings)
    Settings().setValue("optimize/connection", '{"source":"local","model":"saved-model"}')
    window = MissionControlWindow()
    window.show()
    try:
        page = window.research_page
        page.open_script(scripts.TOUR)
        script = page.script_page
        assert script.overrides["LLM_MODEL"] == "saved-model"
        script.chat.settings_button.click()
        assert window.preferences.isVisible()
        settings = window.optimize_workspace.settings_page
        settings.model.setText("new-model")
        settings.apply_button.click()
        window.preferences.close()
        assert page.card.provider.label == "local · new-model"
        assert script.overrides["LLM_MODEL"] == "new-model" and script.chat.edit.isEnabled()
        script.script.edit.appendPlainText("# unsaved")
        script.review_button.click()
        assert page.stack.currentWidget() is not script
        monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Cancel)
        assert not window.close()
        assert window.isVisible() and script.script.edit.toPlainText().endswith("# unsaved")
    finally:
        monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Discard)
        window.close()


def test_resume_checks_model_before_launch(open_research, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from orbitopt.viz.research.runs import Run, State

    page = open_research(tmp_path)
    run = Run(tmp_path, State.INTERRUPTED, 0, 0,
              report={"proposer": {"by": "llm", "provider": "local", "model": "original"}})
    page._snapshot = SimpleNamespace(selected=run, runs=(run,))
    launched = []
    worker = SimpleNamespace(resume=lambda *args: launched.append(args))
    monkeypatch.setattr(page, "_submit", lambda job: job(worker))
    monkeypatch.setattr("orbitopt.viz.research.page.confirm_model_use", lambda *_: True)
    page._resume()
    assert not launched and "config.json" in page.notice.text()
    config = tmp_path / "config.json"
    config.write_text('{"launched_with":{"provider":{"kind":"env"}}}')
    page.set_connection({"LLM_KIND": "local", "LLM_MODEL": "wrong"})
    page._resume()
    assert not launched and "original" in page.notice.text()
    expected = {"LLM_KIND": "local", "LLM_MODEL": "original"}
    page.set_connection(expected)
    page._resume()
    assert launched == [(tmp_path, expected)]
    config.write_text('{"launched_with":{"provider":{"kind":"local"}}}')
    page._resume()
    assert launched[-1] == (tmp_path, None)
