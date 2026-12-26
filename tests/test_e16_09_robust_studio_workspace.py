"""E16-09 in the Optimize workbench, offscreen: an uncertainty turns the sequence into the robust pair, the pair runs
through the real widgets and worker threads, its panels render the sealed artifacts, and a stored pair opens again
with its problem and its uncertainty."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("scipy")

from test_e16_09_robust_studio import LOSS_DOC  # noqa: E402

AGENT = ["compile", "confirm", "solve.agent", "verify.guard"]
ROBUST = ["compile", "confirm", "solve.robust-pair", "verify.guard", "verify.statistical"]


@pytest.fixture
def page(tmp_path):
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
    yield page
    settle(page)
    page.shutdown()
    page.preferences.close()
    page.close()


def settle(page, seconds: float = 180.0) -> None:
    """Until the click's jobs are over: the page starts each stage of a Run after the one before it."""
    from PySide6.QtWidgets import QApplication

    deadline = time.monotonic() + seconds
    while page.busy:
        assert time.monotonic() < deadline, page.log.toPlainText()
        QApplication.processEvents()
        time.sleep(0.005)


def run(page) -> None:
    page.primary_button.click()
    settle(page)


def choose(page, criterion: str) -> None:
    page.uncertainty.criterion.setCurrentIndex(page.uncertainty.criterion.findData(criterion))


def cell(page, row: int, field: str):
    return page.uncertainty.parameters.cellWidget(row, 2).edits[field]


def badges(page, column: int = 1) -> dict[str, str]:
    table = page.robust.table_badges
    return {table.item(r, 0).text(): table.item(r, column).text() for r in range(table.rowCount())}


def pair_on_screen(page) -> bool:
    return page.editors.currentWidget() is page.robust and page.robust.results.currentWidget() is page.robust.tabs


def test_adding_an_uncertainty_swaps_the_solve_stage_and_removing_it_swaps_it_back(page):
    form = page.uncertainty
    page.show_node("uncertainty")
    assert page._items["uncertainty"].text(0) == "+ Add uncertainty" and not form.toggle_button.isEnabled()
    assert "no parameters" in form.note.text() and not form.form.isVisible()

    page.load_problem(LOSS_DOC)
    assert page.breadcrumb.text().endswith("PROBLEM") and list(page.stage_chips) == AGENT
    page.show_node("uncertainty")
    form.toggle_button.click()
    assert list(page.stage_chips) == ROBUST and form.form.isVisible() and form.parameters.rowCount() == 2
    assert [page._sequence_section.child(i).text(0) for i in range(5)] == [
        "Compile", "Confirm", "Solve (robust pair)", "Verify", "Statistical audit"]
    assert page._items["uncertainty"].text(1) == "expectation · 2 of 2"
    assert page.primary_button.text() == "Confirm and solve" and page.primary_button.isEnabled()
    assert (form.samples.value(), form.budget.value(), form.seed.value()) == (384, 200000, 0)
    # a level or a risk aversion shows only for the criterion that reads it
    for key, alpha, aversion in (("cvar", True, False), ("chance", True, False), ("mean-variance", False, True),
                                 ("dro", False, False), ("expectation", False, False)):
        choose(page, key)
        assert (form.alpha.isVisible(), form.risk_aversion.isVisible()) == (alpha, aversion), key

    form.toggle_button.click()
    assert list(page.stage_chips) == AGENT and not form.form.isVisible() and page.runner.uncertainty is None


def test_a_form_that_cannot_run_stops_the_run_and_says_why(page):
    page.load_robust_example()
    form = page.uncertainty
    cell(page, 0, "lower").setText("")
    assert not page.primary_button.isEnabled() and "p1" in form.error_label.text()
    assert page._items["uncertainty"].text(1) == "invalid"
    cell(page, 0, "lower").setText("9")                     # above the upper bound
    assert not page.primary_button.isEnabled() and form.error_label.text() == page.primary_button.toolTip()
    cell(page, 0, "lower").setText("2.5")
    assert page.primary_button.isEnabled() and not form.error_label.isVisible()
    for row in range(2):
        form.parameters.cellWidget(row, 0).setChecked(False)
    assert not page.primary_button.isEnabled() and "at least one" in form.error_label.text()


@pytest.mark.parametrize("law, fields", [("normal", {"mean", "sd"}), ("lognormal", {"median", "sigma_log"}),
                                         ("truncated-normal", {"mean", "sd", "lower", "upper"}),
                                         ("exponential", {"rate"})])
def test_each_law_asks_for_its_own_numbers_and_runs(page, law, fields):
    page.load_robust_example()
    page.uncertainty.samples.setValue(32)
    page.uncertainty.parameters.cellWidget(0, 1).setCurrentText(law)
    assert set(page.uncertainty.parameters.cellWidget(0, 2).edits) == fields
    assert page.primary_button.isEnabled(), page.uncertainty.error_label.text()
    run(page)
    assert pair_on_screen(page), page.log.toPlainText()
    (first, _second) = page.robust.view["document"]["uncertainty"]["parameters"]
    assert first["distribution"]["kind"] == law


def test_the_table_follows_the_problem_and_keeps_what_was_set(page):
    page.load_robust_example()
    page.session.add_item("parameters")
    form = page.uncertainty
    assert form.parameters.rowCount() == 3 and cell(page, 0, "upper").text() == "4.5"
    page.session.remove_item("parameters", 2)
    assert form.parameters.rowCount() == 2 and cell(page, 1, "upper").text() == "3.6"


def test_the_bundled_example_is_valid_ir_and_loads_ready_to_run(page):
    from importlib import resources

    from orbitopt.optimization.uncertainty import parse_uncertain_problem
    from orbitopt.viz.workbench.page import ROBUST_EXAMPLE

    document = json.loads(resources.files("orbitopt").joinpath("data", "robust", ROBUST_EXAMPLE).read_text())
    assert parse_uncertain_problem(document).xi_names == ("p1", "p2")   # the schema and the E16-01 value rules
    page.robust_example_button.click()
    rows = {page.uncertainty.parameters.cellWidget(r, 0).text(): (
        page.uncertainty.parameters.cellWidget(r, 0).isChecked(), cell(page, r, "lower").text(),
        cell(page, r, "upper").text()) for r in range(2)}
    assert rows == {"p1": (True, "2.5", "4.5"), "p2": (True, "2.8", "3.6")}
    assert page.uncertainty.criterion.currentData() == "expectation" and page.primary_button.isEnabled()
    assert "cannot show" not in page.log.toPlainText()      # the form holds the whole file


@pytest.mark.parametrize("criterion", ["expectation", "worst-case"])
def test_the_example_runs_to_a_verified_pair_that_moves_off_the_cheap_quote(page, criterion):
    """Both criteria buy 2 t spot and 8 t on contract (the quotes alone say 6 and 4), both sides pass the guard, and
    the robust plan has the lower mean and the lower 95% CVaR on common samples."""
    page.load_robust_example()
    choose(page, criterion)
    page.uncertainty.samples.setValue(128)
    run(page)
    assert pair_on_screen(page) and page.breadcrumb.text().endswith("DISTRIBUTIONS")
    view = page.robust.view
    assert view["deterministic"]["x"] == pytest.approx({"x1": 6.0, "x2": 4.0}, abs=1e-6)
    assert view["robust"]["x"] == pytest.approx({"x1": 2.0, "x2": 8.0}, abs=1e-6)
    assert "x1 = 2, x2 = 8" in page.robust.plans.text()
    found = badges(page)
    assert found["deterministic"] == found["robust"] == "PASSED" and "FAILED" not in found.values()
    designs = view["validation"]["designs"]
    assert designs["robust"]["mean"] < designs["deterministic"]["mean"]
    assert designs["robust"]["cvar95"] < designs["deterministic"]["cvar95"]
    assert page.robust.table_tails.rowCount() == 5 and len(page.robust.pareto._points) == 2
    # the audit is a stage: its mark is what it found, never a bare "done"
    status = "qualified" if criterion == "worst-case" else "not assessed"
    assert page.stage_chips["verify.statistical"].text() == f"Statistical audit · {status}"
    assert page.robust.audit_note.text().lower().startswith(status) and page.robust.table_audit.rowCount() > 0


def test_the_pair_is_recorded_replayed_and_goes_stale_with_its_uncertainty(page, tmp_path):
    from orbitopt.viz.workbench import project as projects

    page.load_robust_example()
    page.uncertainty.samples.setValue(64)
    run(page)
    project = projects.load(tmp_path / "project")
    (record,) = project.runs
    assert record.format == projects.ROBUST_FORMAT and record.verdict == "passed"
    assert project.solver.mode == "robust-pair" and [s.kind for s in project.sequence] == ROBUST
    section = json.loads((tmp_path / "project" / "uncertainty.json").read_text())
    assert project.has("uncertainty") and "parameters" in section
    node = page._items[f"run:{record.dir}"]
    assert [node.child(i).text(0) for i in range(node.childCount())] == [
        "Distributions", "Pareto", "Worst cases", "Sensitivity", "Verification", "Statistical audit", "Replay"]
    page.show_node(f"run:{record.dir}#pareto")
    assert page.robust.tabs.currentWidget() is page.robust.pareto

    assert page.primary_button.text() == "Replay"
    run(page)
    assert page.robust.replay_note.text().startswith("EQUAL") and page.breadcrumb.text().endswith("REPLAY")
    page.show_node("report")
    assert "Robust pair recorded" in page.report_panel.text()

    cell(page, 0, "upper").setText("5")
    assert page.runner.global_status().stale
    assert page._items[f"run:{record.dir}"].text(1) == "passed · stale"
    assert page.primary_button.text() == "Run" and page.primary_button.isEnabled()
    run(page)
    assert not page.runner.global_status().stale
    assert len(projects.load(tmp_path / "project").runs) == 2       # a second pair never overwrites the first


def test_a_stored_pair_opens_with_its_problem_its_uncertainty_and_its_audit(page):
    page.load_robust_example()
    choose(page, "cvar")
    page.uncertainty.alpha.setValue(0.8)
    page.uncertainty.samples.setValue(64)
    page.uncertainty.seed.setValue(3)
    run(page)
    stored = page.runner.outputs["run"].path
    page.new()
    assert list(page.stage_chips) == AGENT and not page.uncertainty.on and page.robust.view is None

    page.open_run(stored)
    assert pair_on_screen(page) and page.primary_button.text() == "Replay"
    form = page.uncertainty
    assert (form.criterion.currentData(), form.alpha.value(), form.samples.value(), form.seed.value()) == \
        ("cvar", 0.8, 64, 3)
    assert page.robust.table_audit.rowCount() > 0 and page.runner.global_status().label == "VERIFIED"

    (stored / "validation.json").write_text((stored / "validation.json").read_text() + "\n")
    page.open_run(stored)                                            # not the bytes the project recorded
    assert "changed since the project recorded it" in page.message_label.text()


def test_a_problem_file_that_is_not_one_changes_nothing(page):
    page.load_robust_example()
    before = page.session.draft
    assert not page.load_problem({"title": "no variables here"})
    assert "names no variables" in page.message_label.text() and page.session.draft is before
