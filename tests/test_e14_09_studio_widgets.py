"""E14-09 Optimize workspace widgets, offscreen: every state renders through the real job threads, on the
offline mock provider. The states are the ones ``scripts/capture_optimization_studio.py`` photographs."""
from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("scipy")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "capture_optimization_studio.py"
CAPTURE = runpy.run_path(str(SCRIPT))


def _has_ink(widget) -> bool:
    image = widget.grab().toImage()
    seen = {image.pixel(x, y) for x in range(0, image.width(), 7) for y in range(0, image.height(), 7)}
    return len(seen) > 8


def _badge(badge) -> str:
    return badge._label.text()


@pytest.fixture
def workspace(tmp_path):
    app, ws = CAPTURE["make_workspace"](tmp_path)
    yield app, ws
    CAPTURE["finish"](app, ws)


def test_the_science_tab_paints_on_the_app_black(workspace):
    """The Science page sits in a scroll area, which fills its page with the platform's (light) window colour
    unless the workspace style names the page: the light strip this guards against."""
    from PySide6.QtGui import QColor

    app, ws = workspace
    ws.pages.setCurrentIndex(1)  # the Science tab; showing it starts its first replay
    CAPTURE["pump"](app, lambda: ws.science_page._replayed is not None and ws.science_page._thread is None, 180.0)
    image = ws.grab().toImage()
    values = [QColor(image.pixel(x, y)).lightness()
              for x in range(0, image.width(), 9) for y in range(0, image.height(), 9)]
    assert sum(value > 200 for value in values) / len(values) < 0.03


@pytest.mark.parametrize("name", list(CAPTURE["STATES"]))
def test_every_state_renders(workspace, name):
    app, ws = workspace
    driver, phase = CAPTURE["STATES"][name]
    driver(app, ws)
    app.processEvents()
    assert ws.session.phase.value == phase
    assert _has_ink(ws)
    assert "OFFLINE" in ws.banner.text() and ws.banner.property("offline") == "true"
    statuses = {name: _badge(badge) for name, (badge, _reason) in ws.status_rows.items()}
    assert len(statuses) == 4                                    # never one combined check mark
    if name == "idle":
        assert not ws.run_button.isEnabled() and not ws.confirm_button.isEnabled()
        assert ws.prompt_edit.toPlainText().startswith("Minimize x squared")
    elif name == "settings":
        assert ws.settings_page.apply_button.isVisible()
        assert ws.settings_page.endpoint.placeholderText() == "Default Ollama endpoint"
    elif name == "clarification":
        assert ws.questions_box.isVisibleTo(ws) and len(ws.answer_edits) == 1
        assert "unit cost" in ws.questions_form.itemAt(0).widget().text()
        assert "not valid IR" in ws.digest_label.text()
    elif name == "editing-error":
        assert "/variables/0/upper" in ws.issues_label.text() and not ws.confirm_button.isEnabled()
        cell = ws.tables["variables"].item(0, 3)
        assert cell.text() == "ten" and cell.toolTip()
    elif name == "running":
        assert ws.cancel_button.isEnabled() and not ws.run_button.isEnabled()
        assert _badge(ws.run_badge) == "RUNNING" and ws.iteration_table.rowCount() == 2
        assert not ws.settings_page.provider_combo.isEnabled() and not ws.compile_button.isEnabled()
    elif name == "finished-verified":
        assert _badge(ws.run_badge) == "INDEPENDENT AGREEMENT"   # E14C-04: the claim, never a bare VERIFIED
        assert statuses == {"solver_converged": "PASSED", "constraints_satisfied": "PASSED",
                            "independently_verified": "PASSED", "optimality_certified": "NOT ASSESSED"}
        assert "CONFIRMED" in ws.digest_label.text() and "unchanged" in ws.violations_label.text()
    elif name == "finished-unverified":
        assert _badge(ws.run_badge) == "LOCAL OPTIMALITY CHECKED" and ws.chart.view.best_label == "iteration-0001"
        assert not ws.chart.view.verified and statuses["independently_verified"] == "NOT ASSESSED"
    elif name == "policy-violation":
        assert "problem_edit" in ws.violations_label.text() and "never applied" in ws.violations_label.text()
        assert ws.iteration_table.item(0, 1).text() == "rejected"
    elif name == "cancelled":
        assert _badge(ws.run_badge) == "CANCELLED" and ws.replay_button.isEnabled()
    elif name == "replay":
        assert _badge(ws.replay_badge) == "EQUAL" and ws.step_slider.isEnabled()
        assert ws.iteration_table.rowCount() == 1 and "iteration 1 of 2" in ws.step_label.text()


def test_a_cancelled_run_replays_equal_from_the_ui(workspace):
    app, ws = workspace
    CAPTURE["cancelled"](app, ws)
    ws.replay_button.click()
    CAPTURE["pump"](app, lambda: not ws.busy)
    assert ws.session.replay_result.equal and _badge(ws.replay_badge) == "EQUAL"


def test_the_connection_strip_opens_preferences_on_the_connection(workspace):
    """The page tabs are the work (Experiment, Science); the connection settings live in Preferences, which
    the Settings… button on the provider strip opens on its Connection section. A running job disables both
    the button and the connection page."""
    app, ws = workspace
    assert [ws.pages.tabText(i) for i in range(ws.pages.count())] == ["Experiment", "Science"]
    assert ws.settings_button.isVisible() and not ws.preferences.isVisible()
    assert ws.settings_button.parentWidget() is ws.banner.parentWidget()
    ws.settings_button.click()
    app.processEvents()
    assert ws.preferences.isVisible() and ws.preferences.windowTitle() == "Preferences"
    assert ws.preferences.sections.currentItem().text() == "Connection"
    assert ws.settings_page.apply_button.isVisible()
    ws.preferences.close()
    CAPTURE["running"](app, ws)
    assert not ws.settings_button.isEnabled() and not ws.settings_page.isEnabled()


@pytest.mark.parametrize("name, primary", [("idle", "Compile"), ("clarification", "Answer and compile"),
                                           ("editing-error", "Recompile (revision)"),
                                           ("finished-verified", "Run")])
def test_one_primary_button_marks_the_next_step(workspace, name, primary):
    """The Experiment page styles exactly one button as primary: the step that moves the problem on."""
    from PySide6.QtWidgets import QPushButton

    app, ws = workspace
    CAPTURE["STATES"][name][0](app, ws)
    app.processEvents()
    marked = [b.text() for b in ws.pages.widget(0).findChildren(QPushButton) if b.objectName() == "primaryAction"]
    assert marked == [primary]


def test_model_settings_validate_and_restore_without_storing_credentials(workspace, tmp_path):
    app, ws = workspace
    ws.settings_button.click()
    page = ws.settings_page
    page.provider_combo.setCurrentIndex(page.provider_combo.findData("openai_compat"))
    page.model.setText("test-model")
    page.endpoint.setText("https://user:secret@example.test/v1")
    page.apply_button.click()
    assert "without credentials" in page.result.text()
    assert not ws.session.real_provider
    assert not ws._settings.contains("optimize/connection")

    page.endpoint.setText("https://example.test/v1")
    page.timeout.setText("nan")
    page.apply_button.click()
    assert "positive timeout" in page.result.text()
    page.timeout.setText("15")
    page.planner_combo.setCurrentIndex(page.planner_combo.findData("llm"))
    page.apply_button.click()
    assert ws.session.provider.model == "test-model" and ws.session.planner == "llm"
    assert "test-model" in ws.banner.text() and "LLM planner" in ws.banner.text()
    assert not ws.replies_button.isVisibleTo(ws.pages.widget(0))
    ws._settings.sync()
    assert "secret" not in (tmp_path / "settings.ini").read_text()

    _, reopened = CAPTURE["make_workspace"](tmp_path)
    try:
        assert reopened.session.provider == ws.session.provider
        assert reopened.session.provider.timeout_s == 15.0
        assert reopened.session.planner == "llm"
    finally:
        CAPTURE["finish"](app, reopened)


def test_the_table_editor_round_trips_through_the_validator(workspace):
    app, ws = workspace
    CAPTURE["_compile"](app, ws, "halfplane")
    table = ws.tables["constraints"]
    table.item(0, 3).setText("2")                                # rhs, typed in the cell
    CAPTURE["pump"](app, lambda: ws.session.draft.doc["constraints"][0]["rhs"] == 2.0)
    assert "changed_locked_constraint" in ws.protected_label.text()
    combo = ws.tables["objectives"].cellWidget(0, 2)
    combo.setCurrentText("maximize")
    CAPTURE["pump"](app, lambda: ws.session.draft.doc["objectives"][0]["sense"] == "maximize")
    assert ws.tables["objectives"].cellWidget(0, 2) is combo     # reused, never rebuilt under the user
    ws.confirm_button.click()
    assert ws.session.phase.value == "confirmed" and not ws.tables["constraints"].editTriggers()


def test_export_and_reopen_with_the_digest_kept_out_of_band(workspace, tmp_path):
    app, ws = workspace
    CAPTURE["finished_verified"](app, ws)
    doc = ws.export_report(tmp_path / "report.json", tmp_path / "report.html")
    assert doc["run_status"] == "verified" and json.loads((tmp_path / "report.json").read_text()) == doc
    assert "Independently verified" in (tmp_path / "report.html").read_text()
    exp = ws.session.result.experiment_dir
    assert ws._digests()[str(exp.resolve())] == ws.session.result.manifest_digest
    ws.reset_button.click()
    CAPTURE["pump"](app, lambda: ws.session.phase.value == "idle")
    ws.open_run(exp)
    CAPTURE["pump"](app, lambda: not ws.busy)
    assert ws.session.replay_result.digest_checked and ws.session.replay_result.equal


def test_without_the_agent_extras_the_workspace_shows_an_install_hint(monkeypatch):
    from PySide6.QtWidgets import QApplication

    from orbitopt.viz.optimize import backend
    from orbitopt.viz.optimize.workspace import OptimizationWorkspace

    QApplication.instance() or QApplication([])
    monkeypatch.setattr(backend, "missing_extras", lambda: ("scipy",))
    ws = OptimizationWorkspace()
    assert ws.session is None and "orbitopt[agent]" in ws.hint_label.text() and "scipy" in ws.hint_label.text()
    assert _has_ink(ws)
