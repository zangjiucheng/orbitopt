"""E26-01 Workbench surface: constellation coverage panel, offscreen.

The panel is driven by clicks on its real widgets; the numbers it shows
come from the Qt-free constellation core, so a wrong control mapping or
a missing refusal fails here, not just in the core tests.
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
    from orbitopt.viz.workbench.constellation_panel import ConstellationCoveragePanel

    widget = ConstellationCoveragePanel()
    widget.show()
    app.processEvents()
    yield widget
    widget.close()


def _set_single_equatorial(panel):
    panel.num_planes.setValue(1)
    panel.satellites_per_plane.setValue(1)
    panel.inclination.setValue(0.0)
    panel.end_s.setValue(600.0)


def test_panel_access_compute_renders_interval(panel):
    _set_single_equatorial(panel)
    panel.compute_button.click()
    assert panel.report["kind"] == "access-artifact"
    assert panel.summary_table.rowCount() == 1
    assert panel.summary_table.item(0, 0).text() == "plane-0-sat-0"
    assert "interval" in panel.status_label.text()
    assert "j2_and_perturbations" in panel.details.toPlainText()


def test_panel_coverage_compute_renders_cells(panel):
    _set_single_equatorial(panel)
    panel.kind_combo.setCurrentIndex(1)
    panel.end_s.setValue(3600.0)
    panel.sample_step.setValue(60.0)
    panel.grid_step.setValue(30.0)
    panel.compute_button.click()
    assert panel.report["kind"] == "coverage-artifact"
    assert panel.summary_table.rowCount() == 9
    assert panel.summary_table.horizontalHeaderItem(0).text() == "Cell"
    assert "cells meet" in panel.status_label.text()


def test_panel_envelope_refusal_is_shown_not_raised(panel):
    panel.num_planes.setValue(64)
    panel.satellites_per_plane.setValue(256)  # 16384 satellites: over the envelope
    panel.compute_button.click()
    assert panel.report is None
    assert panel.status_label.text().startswith("Refused:")


def test_panel_export_requires_a_compute_and_writes_json(panel, tmp_path):
    with pytest.raises(RuntimeError):
        panel.export_json(tmp_path / "artifact.json")
    _set_single_equatorial(panel)
    panel.compute_button.click()
    path = panel.export_json(tmp_path / "artifact.json")
    loaded = json.loads(path.read_text())
    assert loaded["schema_version"] == "constellation-stage-1.0"
    assert loaded["kind"] == "access-artifact"
