"""E17-09: the Multi-body Science Workspace page, offscreen. One study runs end
to end through the real widgets and worker thread, every panel renders from the
sealed study, the frame toggle re-reads the stored states, the replay button
re-derives the stored verdict, and a fresh page reopens the study from disk."""
from __future__ import annotations

import os
import time

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("scipy")


@pytest.fixture
def qapp(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def workspace(qapp, tmp_path):
    from orbitopt.viz.multibody.workspace import MultiBodyWorkspace

    ws = MultiBodyWorkspace(root=tmp_path)
    yield ws
    ws.shutdown()


def _settle(qapp, ws, predicate, seconds=180.0):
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


def _tune_small_run(ws):
    """A small-but-real configuration: short window, cheap grids, three members."""
    ws.name.setText("Workspace study")
    ws.t1.setValue(8.0)
    ws.nodes.setValue(121)
    ws.hill_grid.setValue(61)
    ws.hill_extent.setValue(1.8)
    ws.family_count.setValue(3)
    ws.state["vz"].setValue(0.02)      # a small out-of-plane kick: z oscillates, the section fills


def test_before_a_study_the_page_shows_defaults_and_an_empty_state(workspace, qapp):
    ws = workspace
    ws.resize(1300, 800)
    ws.show()
    qapp.processEvents()
    assert ws.preset.currentText() == "earth-moon"
    assert (ws.nodes.value(), ws.t1.value()) == (401, 10.0)
    assert ws.family.isChecked() and ws.poincare.isChecked()
    # a run is always possible, but there is nothing to replay, export or switch frames of
    assert ws.run_button.isEnabled() and ws.reload_button.isEnabled()
    assert not ws.replay_button.isEnabled() and not ws.export_button.isEnabled()
    assert not ws.frame_button.isEnabled()
    assert ws.results.currentWidget() is ws.empty_state and "No studies" in ws.empty_state.text()
    assert not ws.history.isVisible()
    assert _light_fraction(ws) < 0.03
    # the custom preset reveals its four fields and hides them again
    ws.preset.setCurrentText("custom…")
    assert ws.custom_gm1.isVisible() and ws.custom_distance.isVisible()
    ws.preset.setCurrentText("earth-moon")
    assert not ws.custom_gm1.isVisible()


def test_full_study_workflow_through_the_widgets(tmp_path, qapp):
    from orbitopt.viz.multibody.workspace import MultiBodyWorkspace

    ws = MultiBodyWorkspace(root=tmp_path)
    try:
        ws.resize(1300, 800)
        ws.show()
        qapp.processEvents()
        _tune_small_run(ws)
        ws.run_button.click()
        assert _settle(qapp, ws, lambda: ws._view is not None)
        assert "sealed" in ws.status.text()

        # history holds exactly the new study, and the panels replaced the empty state
        assert ws.history.count() == 1 and ws.history.currentItem().text().startswith("Workspace-study")
        assert ws.results.currentWidget() is ws.tabs and ws.history.isVisible()

        # the trajectory panel drew a real path, in the synodic frame by default
        path = ws.trajectory_chart._paths[0][0]
        assert len(path) == 121 and any(abs(x) > 0.01 for x, _y in path)
        assert "synodic" in ws.trajectory_chart._title

        # the frame toggle is a pure re-read: same sample count, different picture, inertial title
        synodic = [tuple(pt) for pt in path]
        ws.frame_button.click()
        qapp.processEvents()
        inertial = [tuple(pt) for pt in ws.trajectory_chart._paths[0][0]]
        assert len(inertial) == len(synodic) and "inertial" in ws.trajectory_chart._title
        assert any(abs(a[0] - b[0]) + abs(a[1] - b[1]) > 1.0e-6
                   for a, b in zip(synodic, inertial, strict=True))
        ws.frame_button.click()

        # Hill, section and family panels are all populated from the sealed analysis
        assert ws.hill_chart._paths and "zero-velocity" in ws.hill_chart._title
        section_points = ws.section_chart._paths[0][0]
        assert section_points and "Poincare section" in ws.section_chart._title
        assert ws.family_chart._rows and len(ws.family_chart._rows) == 3
        assert ws.table_family.rowCount() == 3

        # the Study tab states the verdict, and it is the sealed one
        values = [ws.table_study.item(r, 1).text() for r in range(ws.table_study.rowCount())]
        keys = [ws.table_study.item(r, 0).text() for r in range(ws.table_study.rowCount())]
        assert "PASSED" in values[keys.index("verification")]

        # Replay & verify re-derives the numbers and agrees
        ws.replay_button.click()
        assert _settle(qapp, ws, lambda: "replay reproduced" in ws.status.text()
                       or "disagrees" in ws.status.text())
        assert "replay reproduced" in ws.status.text()
        assert _settle(qapp, ws, lambda: ws._thread is None)  # the finished thread is gone
        qapp.processEvents()                                  # ...and the buttons re-enabled

        # an impossible spec is refused in the status line, before any thread starts
        # (the spin boxes clamp out-of-range knobs, so the refusal test is a field inversion)
        ws.preset.setCurrentText("custom…")
        ws.custom_gm2.setText("9.0e9")
        ws.run_button.click()
        qapp.processEvents()
        assert "at least as much GM" in ws.status.text() and ws._thread is None
    finally:
        ws.shutdown()

    # a fresh page over the same folder reopens the sealed study from disk
    reopened = MultiBodyWorkspace(root=tmp_path)
    try:
        assert reopened.history.count() == 1
        reopened.history.setCurrentRow(0)
        qapp.processEvents()
        assert reopened._view is not None
        assert reopened.table_study.rowCount() > 5 and reopened.family_chart._rows
    finally:
        reopened.shutdown()
