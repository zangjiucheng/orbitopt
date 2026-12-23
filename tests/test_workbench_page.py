"""M3 of the modular workbench: the Optimize workbench page, offscreen, through its real job threads.

Wireframes A (empty project), B (compiled, confirm needed) and C (verified run) of
docs/design/ui-modular-workspace.md are driven by clicks on the offline mock: the bundled half-plane example
reaches a VERIFIED chip in four clicks on the page (the fifth, in the window, is Optimize on the workspace bar).
"""
from __future__ import annotations

import json
import time

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("scipy")


def pump(app, cond, timeout: float = 120.0) -> None:
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError(f"timed out waiting for {cond}")
        app.processEvents()
        time.sleep(0.005)


def _badge(badge) -> str:
    return badge._label.text()


def _strip(page) -> dict[str, str]:
    return {kind: chip.text().split(" · ")[1] for kind, chip in page.stage_chips.items()}


def _primary_buttons(page):
    from PySide6.QtWidgets import QPushButton

    return [b.text() for b in page.findChildren(QPushButton)
            if b.objectName() == "primaryAction" and b.isVisibleTo(page)]


@pytest.fixture
def workbench(tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from orbitopt.viz.optimize.session import StudioSession
    from orbitopt.viz.theme import stylesheet
    from orbitopt.viz.workbench.page import WorkbenchPage

    app = QApplication.instance() or QApplication([])
    session = StudioSession(root=tmp_path / "elsewhere", environ={}, scratch=tmp_path / "scratch")
    page = WorkbenchPage(session, folder=tmp_path / "project",
                         settings=QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat))
    page.setStyleSheet(stylesheet() + page.styleSheet())
    page.resize(1600, 1000)
    page.show()
    app.processEvents()
    yield app, page
    pump(app, lambda: not page.busy)
    page.shutdown()
    page.preferences.close()
    page.close()


def _compile(app, page, key: str = "halfplane") -> None:
    page.example_buttons[key].click()
    page.primary_button.click()
    pump(app, lambda: not page.busy)


def _solve(app, page) -> None:
    page.primary_button.click()
    pump(app, lambda: not page.busy and page.runner.next().action not in ("run", "running"))


def test_wireframe_a_an_empty_project_offers_the_examples(workbench, tmp_path):
    app, page = workbench
    tree = {page.tree.topLevelItem(i).text(0): [page.tree.topLevelItem(i).child(j).text(0)
                                                for j in range(page.tree.topLevelItem(i).childCount())]
            for i in range(page.tree.topLevelItemCount())}
    assert tree == {"RESOURCES": ["Statement", "Problem", "+ Add uncertainty", "Solver setup", "Connection"],
                    "SEQUENCE": ["Compile", "Confirm", "Solve (agent)", "Verify"], "RUNS": ["(none)"],
                    "LIBRARY": ["Report", "Science studies", "Subsystem budgets", "Constellation coverage",
                                "Orbit determination", "Conjunction screening"]}
    assert page._items["statement"].text(1) == "empty" and page._items["connection"].text(1) == "mock"
    assert page.editors.currentWidget() is page._pages["start"]
    assert page.breadcrumb.text() == "OPTIMIZE  ›  UNTITLED PROJECT"
    assert _badge(page.chip) == "NOT RUN"
    assert page.primary_button.text() == "Compile" and not page.primary_button.isEnabled()
    assert _primary_buttons(page) == ["Example: Convex QP, bounded (verifies)"]     # the next step is an example
    assert set(_strip(page).values()) == {"not run"}
    assert "No model is called" in page.log.toPlainText()
    assert [page.dock.tabText(i) for i in range(page.dock.count())] == ["Log", "Convergence", "Verification"]
    assert page.verification_label.text().startswith("<b>NOT RUN</b>")
    assert not (tmp_path / "project").exists()         # an untitled project is written on its first run only


def test_library_report_before_any_run_says_not_run(workbench):
    """E33-01: the Report node is first in LIBRARY and empty sections read not run, never blank success."""
    app, page = workbench
    page.show_node("report")
    app.processEvents()
    assert page.editors.currentWidget() is page._pages["report"]
    assert page.breadcrumb.text().endswith("LIBRARY  ›  REPORT")
    panel = page._pages["report"].widget()
    text = panel.text()
    for heading in ("Inputs", "Assumptions", "Budgets", "Outputs", "Independent verdicts", "Limitations", "Replay"):
        assert heading in text
    assert "not run / none recorded" in text
    assert "Independent verdict not run" in text
    assert "no model is called" in text
    assert panel.report.verdicts == () and panel.report.budgets == ()
    assert not panel.replay_button.isEnabled()


def test_library_report_after_a_verified_run_shows_inputs_budgets_and_verdicts(workbench):
    """E33-01: after the halfplane run the report shows what was asked, cost and independent verdicts."""
    app, page = workbench
    _compile(app, page)
    _solve(app, page)
    page.show_node("report")
    app.processEvents()
    panel = page._pages["report"].widget()
    text = panel.text()
    assert "Minimize x squared" in text                      # Inputs: the statement
    assert "Iterations" in text and "Tokens" in text         # Budgets: run-view meters
    assert "Run status" in text                              # Outputs
    assert panel.report.verdicts and all(v.source == "independent guard re-grade" for v in panel.report.verdicts)
    assert "independent guard re-grade" in text              # Independent verdicts, sourced
    assert "Limitations" in text
    assert "Replay" in text and panel.replay_button.isEnabled()
    assert page.breadcrumb.text().endswith("LIBRARY  ›  REPORT")


def test_library_subsystem_budgets_opens_and_computes(workbench):
    """E22-01: LIBRARY > Subsystem budgets renders the typed reference budgets."""
    app, page = workbench
    page.show_node("subsystems")
    app.processEvents()
    assert "subsystems" in page._pages
    panel = page._pages["subsystems"].widget()
    panel.compute_button.click()
    assert panel.report["consumer"]["consumer_id"] == "leo-reference-bus"
    assert panel.summary_table.rowCount() == 18


def test_library_constellation_coverage_opens_and_computes(workbench):
    app, page = workbench
    page.show_node("constellation")
    app.processEvents()
    assert page.editors.currentWidget() is page._pages["constellation"]
    panel = page._pages["constellation"].widget()
    panel.kind_combo.setCurrentIndex(1)
    panel.end_s.setValue(600.0)
    panel.compute_button.click()
    assert panel.report["kind"] == "coverage-artifact"
    assert panel.summary_table.rowCount() == panel.report["metrics"]["cells_total"] > 0


def test_library_orbit_determination_opens_and_computes(workbench):
    """E24-01: LIBRARY > Orbit determination renders the registry and a batch fit."""
    app, page = workbench
    page.show_node("od")
    app.processEvents()
    assert "od" in page._pages
    panel = page._pages["od"].widget()
    assert panel.measurement_table.rowCount() == 8
    panel.compute_button.click()
    assert panel.artifact is not None and panel.artifact.converged
    assert panel.residual_table.rowCount() == 16
    assert "ORBIT DETERMINATION" in page.breadcrumb.text()


def test_library_conjunction_screening_opens_and_computes(workbench):
    """E25-01: LIBRARY > Conjunction screening renders catalog quality and encounter evidence."""
    app, page = workbench
    page.show_node("ssa")
    app.processEvents()
    assert "ssa" in page._pages
    panel = page._pages["ssa"].widget()
    assert panel.source_table.rowCount() == 2
    panel.screen_button.click()
    assert panel.report is not None and len(panel.report.encounters) == 2
    assert "CONJUNCTION SCREENING" in page.breadcrumb.text()


def test_four_clicks_reach_a_verified_chip_and_the_fifth_replays_it(workbench, tmp_path):
    """The first run of the design: an example, Compile, Confirm and solve (wireframe C), Replay."""
    from orbitopt.viz.workbench import project as P

    app, page = workbench
    page.example_buttons["halfplane"].click()                                         # click 1
    assert page.primary_button.text() == "Compile" and page.primary_button.isEnabled()
    assert page.breadcrumb.text().endswith("STATEMENT") and _primary_buttons(page) == ["Compile"]
    page.primary_button.click()                                                       # click 2
    pump(app, lambda: not page.busy)
    # wireframe B: compiled, the problem open as math, confirmation needed
    assert page.primary_button.text() == "Confirm and solve" and _primary_buttons(page) == ["Confirm and solve"]
    assert _strip(page) == {"compile": "done", "confirm": "needed", "solve.agent": "not run",
                            "verify.guard": "not run"}
    assert page.editors.currentWidget() is page._pages["problem"]
    assert page.breadcrumb.text() == "OPTIMIZE  ›  CLOSEST POINT ON A HALF-PLANE  ›  PROBLEM"
    assert page._items["problem"].text(1).startswith("valid ") and _badge(page.chip) == "NOT RUN"
    assert "compile: ACCEPTED after 1 round(s)" in page.log.toPlainText()
    page.primary_button.click()                                                       # click 3
    pump(app, lambda: not page.busy and page.runner.next().kind is None)
    # wireframe C: every stage done, the guard's re-grade in the chip and the dock
    status = page.runner.global_status()
    assert status.label == "VERIFIED" and _badge(page.chip) == f"VERIFIED {status.passed}/4"
    assert status.passed >= 3 and status.text in page.verification_label.text()
    assert set(_strip(page).values()) == {"done"}
    assert page.breadcrumb.text().startswith("OPTIMIZE  ›  CLOSEST POINT ON A HALF-PLANE  ›  RUN ")
    assert page.breadcrumb.text().endswith("VERIFICATION") and page.dock.currentIndex() == 2
    assert page.primary_button.text() == "Replay" and _primary_buttons(page) == ["Replay"]
    assert page.chart.view is not None and page.chart.view.points
    project = P.load(tmp_path / "project")
    (run,) = project.runs
    assert run.manifest_digest == page.session.result.manifest_digest and run.verdict == "verified"
    assert project.run_state(run) == P.CURRENT and project.name == "Closest point on a half-plane"
    assert (tmp_path / "project" / "prompt.txt").read_text().startswith("Minimize x squared")
    run_node = page._items[f"run:{run.dir}"]
    assert run_node.text(1) == "verified" and run_node.childCount() == 4
    page.primary_button.click()                                                       # click 4: Replay
    pump(app, lambda: not page.busy)
    replay = page.session.replay_result
    assert replay.equal and replay.digest_checked and _badge(page.run.replay_badge) == "EQUAL"
    assert set(_strip(page).values()) == {"done"} and _badge(page.chip) == f"VERIFIED {status.passed}/4"
    assert page.breadcrumb.text().endswith("REPLAY")


def test_an_edit_after_the_run_reads_stale_until_it_is_solved_again(workbench, tmp_path):
    from orbitopt.viz.workbench import project as P

    app, page = workbench
    _compile(app, page)
    _solve(app, page)
    first = page.session.result.experiment_dir
    page.problem.edit_button.click()
    page.problem.tables["variables"].item(0, 3).setText("8")      # upper bound of x, typed in the cell
    pump(app, lambda: page.session.draft.doc["variables"][0]["upper"] == 8.0)
    assert _strip(page) == {"compile": "done", "confirm": "stale", "solve.agent": "stale", "verify.guard": "stale"}
    assert _badge(page.chip).endswith("· STALE") and page.chip._state == "warning"
    assert "stale" in page.verification_label.text()
    assert page.primary_button.text() == "Confirm and solve" and page.primary_button.isEnabled()
    (record,) = P.load(tmp_path / "project").runs
    assert page._items[f"run:{record.dir}"].text(1) == "verified · stale"
    _solve(app, page)
    assert set(_strip(page).values()) == {"done"} and not page.runner.global_status().stale
    assert "STALE" not in _badge(page.chip) and page.session.result.experiment_dir != first
    assert len(P.load(tmp_path / "project").runs) == 2


def test_an_unverified_best_never_reads_verified(workbench):
    app, page = workbench
    _compile(app, page, "fc001")
    _solve(app, page)
    status = page.runner.global_status()
    assert status.label == "UNVERIFIED" and _badge(page.chip).startswith("UNVERIFIED")
    assert "VERIFIED" not in _badge(page.chip).replace("UNVERIFIED", "")
    assert page.chip._state == "warning" and "independent check not assessed" in page.verification_label.text()


def test_the_compiler_s_questions_make_the_primary_answer_and_compile(workbench):
    app, page = workbench
    _compile(app, page, "clarify")
    assert page.primary_button.text() == "Answer and compile" and page.primary_button.isEnabled()
    assert _strip(page)["compile"] == "questions" and page._items["statement"].text(1) == "needs answers"
    assert page.editors.currentWidget() is page._pages["statement"]
    assert len(page.statement.answer_edits) == 1
    page.statement.answer_edits[0].setText("c = 3")
    page.primary_button.click()
    pump(app, lambda: not page.busy)
    assert page.session.phase.value == "editing" and "c = 3" in page.session.prompt
    assert _strip(page)["compile"] == "done" and page.primary_button.text() == "Confirm and solve"


def test_write_by_hand_skips_compile_and_waits_for_a_valid_problem(workbench):
    app, page = workbench
    page.write_by_hand()
    assert page.editors.currentWidget() is page._pages["problem"]
    assert page.primary_button.text() == "Confirm and solve"
    assert page.primary_button.isEnabled() == page.session.draft.valid
    page.session.set_cell("variables", 0, "upper", "ten")              # not a number: no valid problem, no confirm
    app.processEvents()
    assert page.primary_button.text() == "Confirm and solve" and not page.primary_button.isEnabled()
    assert _strip(page)["compile"] == "not run" and page._items["problem"].text(1) == "invalid"


def test_the_narrow_window_keeps_the_primary_action_and_the_chip_on_screen(workbench):
    app, page = workbench
    _compile(app, page)
    page.resize(1100, 700)
    app.processEvents()
    assert page.minimumSizeHint().width() <= 1100
    for widget in (page.primary_button, page.chip_button, page.settings_button, page.banner):
        rect = widget.rect().translated(widget.mapTo(page, widget.rect().topLeft()))
        assert page.rect().contains(rect), widget
    assert page.breadcrumb.text().endswith("PROBLEM")             # elided on screen, whole in text()


def test_the_dock_toggles_and_the_shortcut_runs_the_primary_action(workbench):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    app, page = workbench
    page.example_buttons["halfplane"].click()
    page.toggle_dock()
    assert not page.dock.isVisible()
    page.toggle_dock()
    assert page.dock.isVisible()
    page.activateWindow()   # the shortcut fires only in the active window; on X11 activation lands asynchronously
    pump(app, lambda: app.activeWindow() is page, timeout=10.0)
    page.statement.prompt_edit.setFocus()
    QTest.keyClick(page.statement.prompt_edit, Qt.Key_Return, Qt.ControlModifier)
    pump(app, lambda: not page.busy and page.runner.records.get("compile") is not None)
    assert page.runner.states()["compile"].state.value == "done"


def test_the_page_records_runs_in_project_json_and_reopens_them_against_the_pinned_digest(workbench, tmp_path):
    app, page = workbench
    _compile(app, page)
    _solve(app, page)
    run_dir = page.session.result.experiment_dir
    assert run_dir.parent == tmp_path / "project" / "runs"
    record = json.loads((tmp_path / "project" / "project.json").read_text())["runs"][0]
    assert record["manifest_digest"] == page.session.result.manifest_digest
    page.new()
    assert page.editors.currentWidget() is page._pages["start"] and page.runner.records == {}
    page.open_run(run_dir)
    pump(app, lambda: not page.busy)
    assert page.session.replay_result.digest_checked and page.session.replay_result.equal


def test_double_click_renames_the_project_and_persists_it(workbench, tmp_path):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QKeyEvent, QMouseEvent

    from orbitopt.viz.workbench import project as projects

    def dblclick():
        # Offscreen QTest does not deliver a double-click, so drive the same
        # MouseButtonDblClick the eventFilter handles, with a real event.
        event = QMouseEvent(QEvent.MouseButtonDblClick, QPointF(10, 10), QPointF(10, 10),
                            QPointF(10, 10), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        assert page.eventFilter(page.project_label, event)

    app, page = workbench
    assert page.project_label.text() == "UNTITLED PROJECT"
    projects.save(page.project, page.folder)   # a run would have written project.json
    dblclick()
    assert page.project_edit.isVisible() and page.project_edit.text() == ""   # placeholder, not a name
    page.project_edit.setText("  Mars 2020 replay  ")
    page.project_edit.editingFinished.emit()   # Enter / focus loss commits
    assert page.project.name == "Mars 2020 replay" and page._renamed
    assert page.project_label.text() == "MARS 2020 REPLAY"
    assert json.loads((page.folder / projects.PROJECT_FILE).read_text())["name"] == "Mars 2020 replay"

    # Esc cancels: the committed name stays.
    dblclick()
    page.project_edit.setText("Discarded")
    assert page.eventFilter(page.project_edit, QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    assert page.project.name == "Mars 2020 replay"

    # A blank commit keeps the previous name.
    dblclick()
    page.project_edit.setText("   ")
    page.project_edit.editingFinished.emit()
    assert page.project.name == "Mars 2020 replay"
