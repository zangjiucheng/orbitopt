"""Library > Constellation coverage: E26-01 access and coverage stages.

Geometry, scale and envelope are plain spin-box controls; Compute plans
the typed stage through the Qt-free :class:`ConstellationWorkbench`
model and renders the artifact summary and rows. Computation is
synchronous and envelope-gated: the defaults run in milliseconds, and
an over-envelope control set is refused with the envelope's reason
instead of starting a long run. Access renders intervals; coverage
renders per-cell results.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
                               QLabel, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout,
                               QWidget)

from orbitopt.viz.theme import INK_MUTED, INK_SECONDARY
from orbitopt.viz.ui_kit import data_table, fill_table
from orbitopt.viz.workbench.constellation import ConstellationWorkbench

from .editors import button, esc, header, muted

__all__ = ["ConstellationCoveragePanel"]


def _double(name: str, value: float, *, step: float = 1.0, lo: float = -180.0,
            hi: float = 3600.0) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setObjectName(name)
    box.setRange(lo, hi)
    box.setValue(value)
    box.setSingleStep(step)
    box.setDecimals(3 if abs(value) < 10 else 1)
    return box


def _integer(name: str, value: int, *, lo: int = 1, hi: int = 4096) -> QSpinBox:
    box = QSpinBox()
    box.setObjectName(name)
    box.setRange(lo, hi)
    box.setValue(value)
    return box


class ConstellationCoveragePanel(QWidget):
    """No-code access/coverage controls over the constellation planner."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("constellationPanel")
        self.workbench = ConstellationWorkbench()
        self.report: dict | None = None
        col = QVBoxLayout(self)
        col.setContentsMargins(20, 14, 20, 14)
        col.setSpacing(10)
        col.addWidget(header("Constellation access and coverage"))
        col.addWidget(muted(
            "Walker-delta geometry, a time window and a ground target or grid. "
            "Access lists refined passes; coverage reports every grid cell. "
            "Keplerian two-body, spherical Earth -- see the not-modelled list."))
        form = QFormLayout()
        self.kind_combo = QComboBox()
        self.kind_combo.setObjectName("constellationKind")
        for kind in self.workbench.controls()["stage_kinds"]:
            self.kind_combo.addItem(kind)
        form.addRow("Stage", self.kind_combo)
        self.num_planes = _integer("constellationPlanes", 3, hi=64)
        self.satellites_per_plane = _integer("constellationSatsPerPlane", 4, hi=256)
        self.inclination = _double("constellationInclination", 53.0, step=1.0, lo=0.0, hi=180.0)
        self.altitude = _double("constellationAltitude", 550.0, step=10.0, lo=100.0, hi=20000.0)
        self.phase_offset = _integer("constellationPhase", 0, lo=0, hi=4095)
        form.addRow("Planes", self.num_planes)
        form.addRow("Satellites per plane", self.satellites_per_plane)
        form.addRow("Inclination (deg)", self.inclination)
        form.addRow("Altitude (km)", self.altitude)
        form.addRow("Phase offset F", self.phase_offset)
        self.end_s = _double("constellationEnd", 3600.0, step=60.0, lo=60.0, hi=86400.0)
        self.sample_step = _double("constellationStep", 30.0, step=5.0, lo=1.0, hi=600.0)
        self.min_elevation = _double("constellationMinElevation", 10.0, step=1.0, lo=0.0, hi=89.0)
        form.addRow("Window end (s)", self.end_s)
        form.addRow("Sample step (s)", self.sample_step)
        form.addRow("Min elevation (deg)", self.min_elevation)
        self.ground_lat = _double("constellationGroundLat", 0.0, step=5.0, lo=-90.0, hi=90.0)
        self.ground_lon = _double("constellationGroundLon", 0.0, step=5.0, lo=-180.0, hi=180.0)
        self.grid_step = _double("constellationGridStep", 15.0, step=5.0, lo=1.0, hi=90.0)
        self.required_multiplicity = _integer("constellationMultiplicity", 1, hi=16)
        form.addRow("Ground latitude (deg)", self.ground_lat)
        form.addRow("Ground longitude (deg)", self.ground_lon)
        form.addRow("Grid step (deg)", self.grid_step)
        form.addRow("Required multiplicity", self.required_multiplicity)
        col.addLayout(form)
        row = QHBoxLayout()
        self.compute_button = button("Compute", "Plan the stage the controls describe")
        self.compute_button.setObjectName("constellationCompute")
        self.compute_button.clicked.connect(self.compute)
        row.addWidget(self.compute_button)
        row.addStretch(1)
        col.addLayout(row)
        self.status_label = muted("Not computed yet.", color=INK_MUTED)
        col.addWidget(self.status_label)
        self.summary_table = data_table(("Satellite", "Ground", "Start (s)", "End (s)", "Max elev (deg)"))
        self.summary_table.setObjectName("constellationSummary")
        col.addWidget(self.summary_table)
        self.details = QPlainTextEdit()
        self.details.setObjectName("constellationDetails")
        self.details.setReadOnly(True)
        self.details.setMinimumHeight(120)
        col.addWidget(self.details, 1)

    def values(self) -> dict:
        """The control values as the Qt-free model reads them."""
        step = self.grid_step.value()
        return {"kind": str(self.kind_combo.currentText()),
                "num_planes": self.num_planes.value(),
                "satellites_per_plane": self.satellites_per_plane.value(),
                "inclination_deg": self.inclination.value(),
                "altitude_km": self.altitude.value(),
                "phase_offset": self.phase_offset.value(),
                "start_s": 0.0, "end_s": self.end_s.value(),
                "sample_step_s": self.sample_step.value(),
                "min_elevation_deg": self.min_elevation.value(),
                "ground_lat_deg": self.ground_lat.value(),
                "ground_lon_deg": self.ground_lon.value(),
                "lat_min_deg": -30.0, "lat_max_deg": 30.0,
                "lon_min_deg": -30.0, "lon_max_deg": 30.0,
                "lat_step_deg": step, "lon_step_deg": step,
                "required_multiplicity": self.required_multiplicity.value()}

    def compute(self) -> dict | None:
        """Plan the controlled stage; render it, or show the refusal reason."""
        try:
            self.report = self.workbench.run(self.values())
        except Exception as exc:  # envelope / contract refusals are user-facing
            self.report = None
            self.status_label.setText(f"Refused: {esc(str(exc))}")
            self.details.setPlainText("")
            fill_table(self.summary_table, [])
            return None
        summary = self.workbench.summary(self.report)
        if summary["kind"] == "access-artifact":
            self.summary_table.setColumnCount(5)
            self.summary_table.setHorizontalHeaderLabels(
                ("Satellite", "Ground", "Start (s)", "End (s)", "Max elev (deg)"))
            rows = [[i["satellite_id"], i["ground_id"], f"{i['start_s']:.1f}",
                     f"{i['end_s']:.1f}", f"{i['max_elevation_deg']:.1f}"]
                    for i in self.report["intervals"]]
            fill_table(self.summary_table, rows)
            self.status_label.setText(
                f"{summary['interval_count']} interval(s), "
                f"{summary['total_access_s']:.1f} s total access "
                f"({summary['satellites']} satellites).")
        else:
            self.summary_table.setColumnCount(6)
            self.summary_table.setHorizontalHeaderLabels(
                ("Cell", "Lat (deg)", "Lon (deg)", "Covered fraction", "Max multiplicity", "Meets"))
            rows = [[c["point_id"], str(c["lat_deg"]), str(c["lon_deg"]),
                     f"{c['covered_fraction']:.3f}", str(c["max_multiplicity"]),
                     "yes" if c["meets_requirement"] else "no"]
                    for c in self.report["cells"]]
            fill_table(self.summary_table, rows)
            self.status_label.setText(
                f"{summary['cells_meeting']}/{summary['cells_total']} cells meet the requirement; "
                f"mean covered fraction {summary['mean_covered_fraction']:.3f}.")
        self.details.setPlainText(
            "Summary: " + json.dumps(summary, sort_keys=True, indent=2)
            + "\n\nNot modelled:\n" + "\n".join(f"  - {n}" for n in summary["not_modelled"]))
        return self.report

    def export_json(self, path: Path | str) -> Path:
        """Write the last computed artifact as strict JSON; refuse before a compute."""
        if self.report is None:
            raise RuntimeError("compute before exporting")
        path = Path(path)
        path.write_text(json.dumps(self.report, sort_keys=True, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
        return path
