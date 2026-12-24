"""E20-09 workspace: the Environment Comparison page, offscreen. Defaults, the
run button's two gate conditions, one comparison through the real worker and
worker thread, every panel rendered from the sealed artifacts, and the replay
button re-deriving the stored series."""
from __future__ import annotations

import os
import time

import pytest

pytest.importorskip("PySide6")


@pytest.fixture
def qapp(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def workspace(qapp, tmp_path):
    from orbitopt.viz.envcompare.workspace import EnvironmentWorkspace

    ws = EnvironmentWorkspace(root=tmp_path)
    yield ws
    ws.shutdown()


def _settle(qapp, ws, predicate, seconds=120.0):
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


SPEC = {"name": "page smoke",
        "orbit": {"altitude_km": 400.0, "inclination_deg": 51.6},
        "spacecraft": {"mass_kg": 1000.0, "reference_area_m2": 20.0, "drag_cd": 2.2, "radiation_cr": 1.5},
        "stacks": [{"label": "A", "enabled": ["earth-two-body", "earth-j2"], "scenario": "quiet"},
                   {"label": "B", "enabled": ["earth-two-body", "earth-j2", "earth-drag-exponential"],
                    "scenario": "storm"}],
        "samples": 96, "revolutions": 1}


def _box(ws, row, column):
    from PySide6.QtWidgets import QCheckBox

    return ws.stack_table.cellWidget(row, column).findChild(QCheckBox)


def test_defaults_run_gate_and_empty_state(workspace, qapp):
    ws = workspace
    ws.resize(1300, 800)
    ws.show()
    qapp.processEvents()
    # the form reads out real defaults, and the registry drives the model list
    assert (ws.altitude.value(), ws.inclination.value(), ws.revolutions.value()) == (500.0, 51.6, 2)
    assert (ws.mass.value(), ws.cd.value(), ws.cr.value()) == (1000.0, 2.2, 1.5)
    assert ws.scenario_a.currentData() == "moderate" and ws.scenario_b.currentData() == "moderate"
    assert ws.stack_table.rowCount() >= 4 and ws.name.text()
    # the shipped default ticks gravity in both stacks and drag on B: runnable as given
    assert ws.run_button.isEnabled() and ws.run_button.objectName() == "primaryAction"
    assert not ws.replay_button.isEnabled() and ws.reload_button.isEnabled()
    # nothing sealed yet: one honest empty state, no history list
    assert ws.results.currentWidget() is ws.empty_state and "No comparison experiments" in ws.empty_state.text()
    assert not ws.history.isVisible()
    # the page is dark: no light form, table or tab strip on the black app
    assert _light_fraction(ws) < 0.03
    assert not ws.samples.isVisible() and not ws.folder_label.isVisible()
    ws.advanced_button.click()
    assert ws.samples.isVisible() and ws.folder_label.isVisible()

    # an empty stack is the one refusal the page makes
    for row in range(ws.stack_table.rowCount()):  # clear every A tick
        _box(ws, row, 1).setChecked(False)
    assert not ws.run_button.isEnabled() and "each stack" in ws.run_button.toolTip()
    assert ws.run_button.objectName() != "primaryAction"
    _box(ws, ws._models.index("earth-two-body"), 1).setChecked(True)
    assert ws.run_button.isEnabled() and ws.run_button.objectName() == "primaryAction"


def test_run_panels_replay_and_reopen(workspace, qapp):
    ws = workspace
    ws.set_spec(SPEC)
    assert (ws.scenario_a.currentData(), ws.scenario_b.currentData()) == ("quiet", "storm")
    assert ws.altitude.value() == 400.0 and ws.samples.value() == 96 and ws.name.text() == "page smoke"
    b_drag = ws._models.index("earth-drag-exponential")
    assert not _box(ws, b_drag, 1).isChecked() and _box(ws, b_drag, 2).isChecked()

    ws._run()
    assert _settle(qapp, ws, lambda: ws.history.count() == 1 and ws._thread is None), ws.status.text()
    assert "sealed" in ws.status.text()
    assert ws._view is not None and ws.results.currentWidget() is ws.tabs and ws.replay_button.isEnabled()

    # budget rows for every model of both stacks; one A-B pair; one verification row per stack
    assert ws.table_budget.rowCount() == 5 and ws.table_divergence.rowCount() == 1
    assert ws.table_verification.rowCount() == 2
    digests = {ws.table_verification.item(r, 0).text(): ws.table_verification.item(r, 1).text()
               for r in range(2)}
    assert digests == {"A": "Quiet", "B": "Storm"}
    # a storm drag stack against a quiet gravity-only one drifts in-track
    assert float(ws.table_divergence.item(0, 1).text()) > 100.0
    assert ws.table_eclipse.rowCount() >= 1

    ws._replay()
    ws._replay()  # a second worker would replace, and so destroy, the running QThread
    assert ws.status.text() == "a run is already in flight"
    assert _settle(qapp, ws, lambda: "replaying" not in ws.status.text() and "replay" in ws.status.text()), \
        ws.status.text()
    assert "reproduced" in ws.status.text()

    # reopening from disk restores the same panels from the sealed artifacts alone
    ws._refresh_history()
    assert ws.history.count() == 1 and ws.history.item(0).text().startswith("page smoke")
    assert ws._view is not None and ws.table_budget.rowCount() == 5
    assert "replay:" in ws.replay_label.text()  # the note survives a re-render


def test_a_weather_driven_drag_stack_runs_and_shows_its_indices(workspace, qapp):
    from orbitopt.environment.error_budget import WEATHER_QUIET, WEATHER_STORM

    weather_drag = "earth-drag-empirical-thermosphere"
    enabled = ["earth-two-body", "earth-drag-harris-priester", weather_drag]
    ws = workspace
    ws.set_spec({**SPEC, "name": "weather smoke", "samples": 40,
                 "stacks": [{"label": "A", "enabled": enabled, "scenario": "quiet"},
                            {"label": "B", "enabled": enabled, "scenario": "storm"}]})
    ws._run()
    assert _settle(qapp, ws, lambda: ws.history.count() == 1 and ws._thread is None), ws.status.text()
    assert "sealed" in ws.status.text() and "space-weather" not in ws.status.text()
    applies = {ws.selection_table.item(r, 0).text(): ws.selection_table.item(r, 1).text()
               for r in range(ws.selection_table.rowCount())}
    assert applies[weather_drag] == "yes"  # the page supplies the space weather the model needs
    rows = {ws.table_verification.item(r, 0).text(): ws.table_verification.item(r, 2).text()
            for r in range(ws.table_verification.rowCount())}
    for label, weather in (("A", WEATHER_QUIET), ("B", WEATHER_STORM)):
        assert f"F10.7 {weather.f107_sfui:g}" in rows[label] and f"Ap {weather.ap_index:g}" in rows[label]


def test_the_environment_tab_in_the_window(qapp):
    """The workspace bar, the breadcrumb and the full-page chrome, driven the
    way a user drives them (the Robust tab's pattern)."""
    import orbitopt.viz.app as studio_app
    from orbitopt.viz.workspace_nav import ENVIRONMENTS, MISSIONS

    window = studio_app.MissionControlWindow()
    try:
        window.workspace_bar.entries[ENVIRONMENTS].trigger()
        qapp.processEvents()
        assert window._current_workspace() == ENVIRONMENTS
        assert window.center_stack.currentIndex() == window._environment_index
        assert window.environment_workspace is not None and window.environment_workspace.run_button.isEnabled()
        assert "ENVIRONMENT" in window.breadcrumb_label.text()
        assert window.scene_title_label.text() == "Environment Comparison"
        assert window.left_stack.isHidden() and window.workspace_bar.entries[ENVIRONMENTS].isChecked()
        window.workspace_bar.entries[MISSIONS].trigger()
        qapp.processEvents()
        assert window._current_workspace() == MISSIONS and not window.left_stack.isHidden()
        assert window.center_stack.currentWidget() is not window.environment_host
    finally:
        if window._plotter is not None:  # the property would build the viewport just to ask (VTK)
            window.plotter.close()  # release the VTK context before Qt tears the window down
        window.close()  # closeEvent stops the timers and shuts the pages down
