"""E24-01 Workbench surface: orbit-determination panel, offscreen.

Driven by clicks on its real widgets; the registry and the numbers it
shows come from the Qt-free orbitopt.od core.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("PySide6")


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def panel(app):
    from orbitopt.viz.workbench.od_panel import OrbitDeterminationPanel

    widget = OrbitDeterminationPanel()
    widget.show()
    app.processEvents()
    yield widget
    widget.close()


def test_panel_shows_registered_measurements_and_stages(panel):
    assert panel.measurement_table.rowCount() == 8
    assert panel.stage_table.rowCount() == 4
    kinds = {panel.measurement_table.item(r, 0).text() for r in range(8)}
    assert {"range_m", "pseudorange_m", "azimuth_rad"} <= kinds
    assert panel.measurement_table.item(0, 1).text() == "m"


def test_panel_compute_shows_state_covariance_and_residuals(panel):
    panel.compute_button.click()
    assert panel.artifact is not None and panel.artifact.converged
    assert panel.state_table.rowCount() == 6
    assert float(panel.state_table.item(0, 1).text()) == pytest.approx(7.0e6, abs=1.0)
    assert panel.covariance_text.toPlainText().count("position_x_m:") == 1
    assert panel.residual_table.rowCount() == 16
    assert "converged=True" in panel.status_label.text()
    assert "chi_square=" in panel.status_label.text()


def test_panel_export_requires_a_compute_and_writes_artifact(panel, tmp_path):
    with pytest.raises(RuntimeError):
        panel.export_json(tmp_path / "artifact.json")
    panel.compute_button.click()
    path = panel.export_json(tmp_path / "artifact.json")
    loaded = json.loads(path.read_text())
    assert loaded["kind"] == "estimation-artifact"
    assert loaded["stage"]["kind"] == "batch_least_squares"
    assert len(loaded["covariance"]) == 36
