"""E16-09: the Robust Studio page, offscreen. One pair runs end to end through
the real widgets and worker thread, the history reopens it from disk, and every
panel — tails, Pareto, verification — renders from the sealed artifacts; the
replay button re-derives both stored answers."""
from __future__ import annotations

import os
import time

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("scipy")

from test_e16_09_robust_studio import LOSS_DOC  # noqa: E402


@pytest.fixture
def qapp(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def workspace(qapp, tmp_path):
    from orbitopt.viz.robust.workspace import RobustWorkspace

    ws = RobustWorkspace(root=tmp_path)
    yield ws
    ws.shutdown()


def _settle(qapp, ws, predicate, seconds=90.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _light_fraction(widget) -> float:
    """Share of sampled pixels near white: text is a sliver, a light form or table is a block."""
    from PySide6.QtGui import QColor

    image = widget.grab().toImage()
    values = [QColor(image.pixel(x, y)).lightness()
              for x in range(0, image.width(), 9) for y in range(0, image.height(), 9)]
    return sum(value > 200 for value in values) / len(values)


def test_before_a_problem_the_page_shows_defaults_a_disabled_run_and_an_empty_state(workspace, qapp):
    ws = workspace
    ws.resize(1300, 800)
    ws.show()
    qapp.processEvents()
    # every knob holds its default rather than reading blank
    assert ws.criterion.currentText() == "Expectation" and ws.alpha.value() == 0.9
    assert (ws.samples.value(), ws.budget.value(), ws.seed.value()) == (384, 200000, 0) and ws.name.text()
    # nothing to run, replay or export yet, and the page says why
    assert not ws.run_button.isEnabled() and "Load the example" in ws.run_button.toolTip()
    assert not ws.replay_button.isEnabled() and not ws.export_button.isEnabled()
    assert ws.import_button.isEnabled() and ws.reload_button.isEnabled()
    assert ws.results.currentWidget() is ws.empty_state and "No experiments" in ws.empty_state.text()
    assert not ws.history.isVisible()
    # the page is dark: no light form, table or tab strip on the black app
    assert _light_fraction(ws) < 0.03

    # the first step is the one primary button; the knobs a first run leaves alone are folded away
    assert ws.example_button.objectName() == "primaryAction" and ws.run_button.objectName() != "primaryAction"
    assert not ws.samples.isVisible() and not ws.seed.isVisible() and not ws.folder_label.isVisible()
    ws.advanced_button.click()
    assert ws.samples.isVisible() and ws.budget.isVisible() and ws.folder_label.isVisible()
    assert not ws.alpha.isEnabled()                       # the level only reaches CVaR and chance
    assert not ws.risk_aversion.isVisible()               # risk aversion only for mean-variance
    for key, alpha, aversion in (("cvar", True, False), ("chance", True, False), ("mean-variance", False, True),
                                 ("dro", False, False), ("expectation", False, False)):
        ws.criterion.setCurrentIndex(ws.criterion.findData(key))
        assert (ws.alpha.isEnabled(), ws.risk_aversion.isVisible()) == (alpha, aversion), key
    assert "waiting" not in " ".join(ws.criterion.itemText(i) for i in range(ws.criterion.count()))

    ws.set_problem(LOSS_DOC)
    assert ws.run_button.isEnabled() and ws.parameters.rowCount() == 2
    assert ws.run_button.objectName() == "primaryAction" and ws.example_button.objectName() != "primaryAction"


def test_run_replay_and_panels_smoke(workspace, qapp):
    ws = workspace
    ws.set_problem(LOSS_DOC)
    ws.name.setText("smoke loss")
    ws.samples.setValue(96)
    ws.seed.setValue(7)
    assert ws.parameters.rowCount() == 2 and ws.parameters.cellWidget(0, 0).isChecked()

    ws._run()
    assert _settle(qapp, ws, lambda: ws.history.count() == 1 and ws._thread is None), ws.status.text()
    assert "sealed" in ws.status.text()
    assert ws._view is not None
    assert ws.results.currentWidget() is ws.tabs and ws.replay_button.isEnabled()

    # The pair opened itself: tails row per moment, one badge per side, both passed, and no guard check failed.
    assert ws.table_tails.rowCount() == 5
    badges = {ws.table_badges.item(r, 0).text(): ws.table_badges.item(r, 1).text()
              for r in range(ws.table_badges.rowCount())}
    assert badges["deterministic"] == badges["robust"] == "PASSED"
    assert "FAILED" not in badges.values()
    assert len(ws.pareto._points) == 2
    assert ws.table_sensitivity.rowCount() == 2

    ws._replay()
    ws._replay()  # a second worker would replace, and so destroy, the running QThread
    assert ws.status.text() == "a run is already in flight"
    assert _settle(qapp, ws, lambda: "replay" in ws.status.text() and "replaying" not in ws.status.text(),
                   seconds=120.0), ws.status.text()
    assert "reproduced" in ws.status.text()


def test_the_bundled_example_is_valid_ir_and_loads_ready_to_run(workspace, qapp):
    """Load example fills the page from the packaged wrapped document: only its uncertain parameters are
    ticked, at its bounds, under its criterion, and Run is enabled with no file dialog."""
    import json
    from importlib import resources

    from orbitopt.optimization.uncertainty import parse_uncertain_problem
    from orbitopt.viz.robust.workspace import EXAMPLE

    document = json.loads(resources.files("orbitopt").joinpath("data", "robust", EXAMPLE).read_text())
    assert parse_uncertain_problem(document).xi_names == ("p1", "p2")   # the schema and the E16-01 value rules
    ws = workspace
    assert not ws.run_button.isEnabled()
    ws.example_button.click()
    assert ws.run_button.isEnabled() and "two suppliers" in ws.problem_label.text().lower()
    assert "Worst case" in ws.problem_label.text()          # the description says which criteria run
    rows = {ws.parameters.cellWidget(r, 0).text(): (ws.parameters.cellWidget(r, 0).isChecked(),
                                                    ws.parameters.cellWidget(r, 2).text(),
                                                    ws.parameters.cellWidget(r, 3).text())
            for r in range(ws.parameters.rowCount())}
    assert rows == {"p1": (True, "2.5", "4.5"), "p2": (True, "2.8", "3.6")}
    assert ws.criterion.currentData() == "expectation"


@pytest.mark.parametrize("criterion", ["expectation", "worst-case"])
def test_the_example_runs_to_a_verified_pair_that_moves_off_the_cheap_quote(workspace, qapp, criterion):
    """Both runnable criteria buy 2 t spot and 8 t on contract (the quotes alone say 6 and 4), both sides
    pass the guard, and the robust plan has the lower mean and the lower 95% CVaR on common samples."""
    ws = workspace
    ws.load_example()
    ws.criterion.setCurrentIndex(ws.criterion.findData(criterion))
    ws.samples.setValue(128)
    ws.run_button.click()
    assert _settle(qapp, ws, lambda: ws.history.count() == 1 and ws._thread is None), ws.status.text()
    view = ws._view
    assert view["deterministic"]["x"] == pytest.approx({"x1": 6.0, "x2": 4.0}, abs=1e-6)
    assert view["robust"]["x"] == pytest.approx({"x1": 2.0, "x2": 8.0}, abs=1e-6)
    assert view["robust"]["termination"] == "converged"
    badges = {ws.table_badges.item(r, 0).text(): ws.table_badges.item(r, 1).text()
              for r in range(ws.table_badges.rowCount())}
    assert badges["deterministic"] == badges["robust"] == "PASSED" and "FAILED" not in badges.values()
    designs = view["validation"]["designs"]
    assert designs["robust"]["mean"] < designs["deterministic"]["mean"]
    assert designs["robust"]["cvar95"] < designs["deterministic"]["cvar95"]
