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
