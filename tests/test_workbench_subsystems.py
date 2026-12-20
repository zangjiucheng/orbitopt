"""E22-01 Workbench surface: subsystem budgets panel, offscreen.

The panel is driven by clicks on its real widgets; the numbers it shows
come from the Qt-free subsystem core, so a wrong channel or a missing
assumption fails here, not just in the core tests.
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
    from orbitopt.viz.workbench.subsystems_panel import SubsystemBudgetsPanel

    widget = SubsystemBudgetsPanel()
    widget.show()
    app.processEvents()
    yield widget
    widget.close()


def test_panel_computes_typed_budgets_and_states_assumptions(panel):
    panel.compute_button.click()
    assert panel.report["consumer"]["consumer_id"] == "leo-reference-bus"
    assert panel.summary_table.rowCount() == 7 + 4 + 7  # power + thermal + comms channels
    channels = {(panel.summary_table.item(r, 0).text(), panel.summary_table.item(r, 1).text())
                for r in range(panel.summary_table.rowCount())}
    assert ("lumped-solar-power", "battery_soc_fraction") in channels
    assert ("lumped-node-thermal", "temperature_k") in channels
    assert ("free-space-link-budget", "link_margin_db") in channels
    text = panel.assumptions.toPlainText()
    assert "Nadir-pointing panels" in text
    assert "Free-space loss only" in text
    assert "Computed for LEO reference bus" in panel.status_label.text()


def test_panel_consumer_switch_changes_the_report(panel):
    panel.compute_button.click()
    panel.consumer_combo.setCurrentIndex(1)
    panel.compute_button.click()
    assert panel.report["consumer"]["consumer_id"] == "geo-reference-bus"


def test_panel_export_requires_a_compute_and_writes_json(panel, tmp_path):
    with pytest.raises(RuntimeError):
        panel.export_json(tmp_path / "report.json")
    panel.compute_button.click()
    path = panel.export_json(tmp_path / "report.json")
    loaded = json.loads(path.read_text())
    assert loaded["schema_version"] == "subsystem-budget-report-1.0"
