"""E25-01 Workbench surface: conjunction-screening panel, offscreen.

Driven by clicks on its real widgets; the catalog declarations and the
numbers it shows come from the Qt-free orbitopt.ssa core.
"""
from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("PySide6")


@pytest.fixture
def app(monkeypatch):
    # Not at import: collection would switch the whole session to offscreen, and
    # the locked pyvistaqt 0.12 crashes there in test_app.py's real window.
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def panel(app):
    from orbitopt.viz.workbench.ssa_panel import ConjunctionScreeningPanel

    widget = ConjunctionScreeningPanel()
    widget.show()
    app.processEvents()
    yield widget
    widget.close()


def test_panel_shows_reference_catalog_sources(panel):
    assert panel.source_table.rowCount() == 2
    assert {panel.source_table.item(r, 0).text() for r in range(2)} == {
        "civil-public-1", "civil-public-old"}


def test_panel_screen_shows_encounter_evidence_and_exclusions(panel):
    panel.screen_button.click()
    assert panel.report is not None
    assert panel.encounter_table.rowCount() == 2
    assert panel.encounter_table.item(0, 1).text() == "debris"
    assert "—" in panel.encounter_table.item(0, 5).text()  # nominal: Pc withheld
    assert "nominal_only" in panel.encounter_table.item(0, 6).text()
    assert "sec-stale" in panel.excluded_text.toPlainText()
    assert "stale_catalog" in panel.excluded_text.toPlainText()
    assert "2 encounter(s)" in panel.status_label.text()


def test_panel_export_requires_a_screen_and_writes_report(panel, tmp_path):
    assert not panel.export_button.isEnabled()
    with pytest.raises(RuntimeError):
        panel.export_json(tmp_path / "report.json")
    panel.screen_button.click()
    assert panel.export_button.isEnabled()
    assert all(e.provenance == "workbench" for e in panel.report.encounters)
    path = panel.export_json(tmp_path / "report.json")
    loaded = json.loads(path.read_text())
    assert loaded["kind"] == "screening-report"
    assert loaded["n_catalog_entries"] == 4
    assert len(loaded["encounters"]) == 2
