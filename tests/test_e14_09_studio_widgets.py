"""E14-09 Optimize workbench widgets, offscreen: every state renders through the real job threads, on the
offline mock provider, driven through the page's one primary action. The states are the ones
``scripts/capture_optimization_studio.py`` photographs."""
from __future__ import annotations

import json
import runpy
import shutil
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


def _primary_buttons(ws):
    from PySide6.QtWidgets import QPushButton

    return [b.text() for b in ws.findChildren(QPushButton) if b.objectName() == "primaryAction" and b.isVisibleTo(ws)]


def _copy_out_of_the_project(ws, tmp_path) -> Path:
    """The page's latest run, copied where the old Optimize area kept runs: outside any project folder."""
    old = tmp_path / "runs-optimization" / ws.session.result.experiment_dir.name
    shutil.copytree(ws.session.result.experiment_dir, old)
    return old


@pytest.fixture
def workspace(tmp_path):
    app, ws = CAPTURE["make_page"](tmp_path)
    yield app, ws
    CAPTURE["finish"](app, ws)


def test_the_science_studies_paint_on_the_app_black(workspace):
    """Library > Science studies sits in a scroll area, which fills its page with the platform's (light) window
    colour unless the workbench style names the page: the light strip this guards against."""
    from PySide6.QtGui import QColor

    app, ws = workspace
    ws.show_node("science")  # Library > Science studies; showing it starts its first replay
    assert ws.breadcrumb.text().endswith("LIBRARY  ›  SCIENCE STUDIES")
    CAPTURE["pump"](app, lambda: ws.science_page._replayed is not None and ws.science_page._thread is None, 180.0)
    image = ws.grab().toImage()
    values = [QColor(image.pixel(x, y)).lightness()
              for x in range(0, image.width(), 9) for y in range(0, image.height(), 9)]
    assert sum(value > 200 for value in values) / len(values) < 0.03


def test_every_library_page_paints_on_the_app_black(workspace):
    """A new Library panel that is not named in the workbench stylesheet shows the platform's light window colour."""
    from PySide6.QtGui import QColor

    app, ws = workspace
    ws.resize(1500, 950)
    for key in ("subsystems", "constellation", "od", "ssa"):
        ws.show_node(key)
        for _ in range(30):
            app.processEvents()
        image = ws.grab().toImage()
        values = [QColor(image.pixel(x, y)).lightness()
                  for x in range(260, image.width(), 9) for y in range(80, 700, 9)]
        assert sum(value > 200 for value in values) / len(values) < 0.03, key


@pytest.mark.parametrize("name", list(CAPTURE["STATES"]))
def test_every_state_renders(workspace, name):
    app, ws = workspace
    driver, phase = CAPTURE["STATES"][name]
    driver(app, ws)
    app.processEvents()
    assert ws.session.phase.value == phase
    assert _has_ink(ws)
    assert "OFFLINE" in ws.banner.text() and ws.banner.property("offline") == "true"
    st, pr, run = ws.statement, ws.problem, ws.run
    statuses = {name: _badge(badge) for name, (badge, _reason) in run.status_rows.items()}
    assert len(statuses) == 4                                    # never one combined check mark
    if name == "idle":
        assert ws.primary_button.text() == "Compile" and ws.primary_button.isEnabled()   # not Confirm, not Run
        assert st.prompt_edit.toPlainText().startswith("Minimize x squared")
    elif name == "settings":
        assert ws.settings_page.apply_button.isVisible()
        assert ws.settings_page.endpoint.placeholderText() == "Default Ollama endpoint"
    elif name == "clarification":
        assert st.questions_box.isVisibleTo(st) and len(st.answer_edits) == 1
        assert "unit cost" in st.questions_form.itemAt(0).widget().text()
        assert "not valid IR" in pr.digest_label.text()
    elif name == "editing-error":
        assert "/variables/0/upper" in pr.issues_label.text() and not ws.primary_button.isEnabled()
        cell = pr.tables["variables"].item(0, 3)
        assert cell.text() == "ten" and cell.toolTip()
    elif name == "running":
        assert run.cancel_button.isEnabled() and not ws.primary_button.isEnabled()
        assert _badge(run.run_badge) == "RUNNING" and run.iteration_table.rowCount() == 2
        assert not ws.settings_page.provider_combo.isEnabled() and ws.primary_button.text() == "Solving…"
    elif name == "finished-verified":
        assert _badge(run.run_badge) == "INDEPENDENT AGREEMENT"   # E14C-04: the claim, never a bare VERIFIED
        assert statuses == {"solver_converged": "PASSED", "constraints_satisfied": "PASSED",
                            "independently_verified": "PASSED", "optimality_certified": "NOT ASSESSED"}
        assert "CONFIRMED" in pr.digest_label.text() and "unchanged" in run.violations_label.text()
    elif name == "finished-unverified":
        assert _badge(run.run_badge) == "LOCAL OPTIMALITY CHECKED" and ws.chart.view.best_label == "iteration-0001"
        assert not ws.chart.view.verified and statuses["independently_verified"] == "NOT ASSESSED"
    elif name == "policy-violation":
        assert "problem_edit" in run.violations_label.text() and "never applied" in run.violations_label.text()
        assert run.iteration_table.item(0, 1).text() == "rejected"
    elif name == "cancelled":
        assert _badge(run.run_badge) == "CANCELLED" and run.replay_button.isEnabled()
    elif name == "replay":
        assert _badge(run.replay_badge) == "EQUAL" and run.step_slider.isEnabled()
        assert run.iteration_table.rowCount() == 1 and "iteration 1 of 2" in run.step_label.text()


def test_the_convergence_chart_lives_in_the_output_dock_only(workspace):
    from orbitopt.viz.workbench.editors import ConvergenceChart

    app, ws = workspace
    CAPTURE["finished_verified"](app, ws)
    assert ws.findChildren(ConvergenceChart) == [ws.chart] and ws.dock.indexOf(ws.chart) == 1
    assert ws.chart.view is not None and ws.chart.view.verified


def test_a_cancelled_run_replays_equal_from_the_ui(workspace):
    app, ws = workspace
    CAPTURE["cancelled"](app, ws)
    ws.run.replay_button.click()
    CAPTURE["pump"](app, lambda: not ws.busy)
    assert ws.session.replay_result.equal and _badge(ws.run.replay_badge) == "EQUAL"


def test_the_connection_strip_opens_preferences_on_the_connection(workspace):
    """The page is the work (a project tree, with the science studies under Library); the connection settings
    live in Preferences, which the gear on the stage strip opens on its Connection section. A running job
    disables both the button and the connection page."""
    from PySide6.QtWidgets import QTabWidget

    app, ws = workspace
    library = next(ws.tree.topLevelItem(i) for i in range(ws.tree.topLevelItemCount())
                   if ws.tree.topLevelItem(i).text(0) == "LIBRARY")
    assert [library.child(i).text(0) for i in range(library.childCount())] == [
        "Report", "Science studies", "Subsystem budgets", "Constellation coverage", "Orbit determination",
        "Conjunction screening",
    ]
    assert [t.objectName() for t in ws.findChildren(QTabWidget) if t.objectName()] == ["outputDock"]  # no page tabs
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
                                           ("editing-error", "Confirm and solve"),
                                           ("finished-verified", "Replay")])
def test_one_primary_button_marks_the_next_step(workspace, name, primary):
    """The workbench styles exactly one button as primary: the step that moves the problem on."""
    app, ws = workspace
    CAPTURE["STATES"][name][0](app, ws)
    app.processEvents()
    assert _primary_buttons(ws) == [primary] and ws.primary_button.text() == primary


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
    settings = page.settings
    assert not settings.contains("optimize/connection")

    page.endpoint.setText("https://example.test/v1")
    page.timeout.setText("nan")
    page.apply_button.click()
    assert "positive timeout" in page.result.text()
    page.timeout.setText("15")
    page.planner_combo.setCurrentIndex(page.planner_combo.findData("llm"))
    page.apply_button.click()
    assert ws.session.provider.model == "test-model" and ws.session.planner == "llm"
    assert "test-model" in ws.banner.text() and "LLM planner" in ws.banner.text()
    assert not ws.statement.replies_button.isVisibleTo(ws.statement)
    settings.sync()
    assert "secret" not in (tmp_path / "settings.ini").read_text()

    _, reopened = CAPTURE["make_page"](tmp_path)
    try:
        assert reopened.session.provider == ws.session.provider
        assert reopened.session.provider.timeout_s == 15.0
        assert reopened.session.planner == "llm"
    finally:
        CAPTURE["finish"](app, reopened)


def test_the_table_editor_round_trips_through_the_validator(workspace):
    app, ws = workspace
    CAPTURE["_compile"](app, ws, "halfplane")
    pr = ws.problem
    table = pr.tables["constraints"]
    table.item(0, 3).setText("2")                                # rhs, typed in the cell
    CAPTURE["pump"](app, lambda: ws.session.draft.doc["constraints"][0]["rhs"] == 2.0)
    assert "changed_locked_constraint" in pr.protected_label.text()
    combo = pr.tables["objectives"].cellWidget(0, 2)
    combo.setCurrentText("maximize")
    CAPTURE["pump"](app, lambda: ws.session.draft.doc["objectives"][0]["sense"] == "maximize")
    assert pr.tables["objectives"].cellWidget(0, 2) is combo     # reused, never rebuilt under the user
    ws.primary_button.click()                                    # Confirm and solve: the edited problem freezes
    CAPTURE["pump"](app, lambda: not ws.busy and ws.runner.next().action not in ("run", "running"))
    doc = ws.session.confirmed.to_dict()
    assert doc["constraints"][0]["rhs"] == 2.0 and doc["objectives"][0]["sense"] == "maximize"
    assert not pr.tables["constraints"].editTriggers()


def test_export_and_reopen_against_the_digest_the_project_pins(workspace, tmp_path):
    from orbitopt.viz.workbench import project as P

    app, ws = workspace
    CAPTURE["finished_verified"](app, ws)
    doc = ws.run.export_report(tmp_path / "report.json", tmp_path / "report.html")
    assert doc["run_status"] == "verified" and json.loads((tmp_path / "report.json").read_text()) == doc
    assert "Independently verified" in (tmp_path / "report.html").read_text()
    exp = ws.session.result.experiment_dir
    (record,) = P.load(ws.folder).runs                           # the pin lives in project.json, not the settings
    assert (ws.folder / record.dir).resolve() == exp.resolve()
    assert record.manifest_digest == ws.session.result.manifest_digest
    assert not ws.settings_page.settings.contains("optimize/manifest_digests")
    ws.reset_button.click()
    CAPTURE["pump"](app, lambda: ws.session.phase.value == "idle")
    ws.open_run(exp)
    CAPTURE["pump"](app, lambda: not ws.busy)
    assert ws.session.replay_result.digest_checked and ws.session.replay_result.equal
    assert _badge(ws.run.replay_badge) == "EQUAL"


def test_a_run_no_project_pins_replays_unverified_never_equal(workspace, tmp_path):
    """A run folder from the old Optimize area (outside any project, no pin kept) still opens and replays, and
    reads UNVERIFIED: its own manifest, which whoever edits the run can rewrite, is all it was checked against."""
    app, ws = workspace
    CAPTURE["finished_verified"](app, ws)
    old = _copy_out_of_the_project(ws, tmp_path)
    ws.reset_button.click()
    ws.open_run(old)
    CAPTURE["pump"](app, lambda: not ws.busy)
    result = ws.session.replay_result
    assert result.equal and not result.digest_checked and result.status == "UNVERIFIED"
    assert _badge(ws.run.replay_badge) == "UNVERIFIED" and ws.run.replay_badge._state == "warning"
    assert "replay: UNVERIFIED (no pinned digest)" in ws.log.toPlainText()


def test_a_digest_the_optimize_tabs_kept_in_the_settings_still_pins_its_run(tmp_path):
    """The one-time read of the old settings key: a run the Optimize tabs made replays against the pin they kept."""
    from PySide6.QtCore import QSettings

    from orbitopt.viz.workbench.page import LEGACY_PINS

    app, ws = CAPTURE["make_page"](tmp_path / "first")
    try:
        CAPTURE["finished_verified"](app, ws)
        old, digest = _copy_out_of_the_project(ws, tmp_path), ws.session.result.manifest_digest
    finally:
        CAPTURE["finish"](app, ws)
    (tmp_path / "second").mkdir()
    kept = QSettings(str(tmp_path / "second" / "settings.ini"), QSettings.IniFormat)
    kept.setValue(LEGACY_PINS, json.dumps({str(old.resolve()): digest}))
    kept.sync()
    app, ws = CAPTURE["make_page"](tmp_path / "second")
    try:
        ws.open_run(old)
        CAPTURE["pump"](app, lambda: not ws.busy)
        assert ws.session.replay_result.digest_checked and ws.session.replay_result.status == "EQUAL"
    finally:
        CAPTURE["finish"](app, ws)


def test_without_the_agent_extras_the_workspace_shows_an_install_hint(monkeypatch):
    from PySide6.QtWidgets import QApplication

    from orbitopt.viz.optimize import backend
    from orbitopt.viz.workbench.page import WorkbenchPage

    QApplication.instance() or QApplication([])
    monkeypatch.setattr(backend, "missing_extras", lambda: ("scipy",))
    ws = WorkbenchPage()
    assert ws.session is None and "orbitopt[agent]" in ws.hint_label.text() and "scipy" in ws.hint_label.text()
    assert _has_ink(ws)
