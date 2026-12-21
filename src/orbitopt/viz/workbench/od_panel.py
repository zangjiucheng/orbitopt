"""Library > Orbit determination: E24-01 registered observations and
estimation stages in the Workbench.

The registry tables come straight from :mod:`orbitopt.od.contracts` (kind,
unit, frame requirement, supported bias models; estimator kinds and their
process-noise rule), so the panel cannot drift from what an
:class:`~orbitopt.od.EstimationStage` accepts. ``Compute reference
estimate`` fits the labelled reference batch
(:func:`orbitopt.od.estimation.reference_case`) with the batch
least-squares solver and shows the estimated state with its 1-sigma,
the full 6x6 covariance, and every residual with its normalized form and
outlier flag. Other estimator kinds are registered here; their solvers
land in later E24 tasks, and the panel says so instead of approximating
them.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPlainTextEdit, QVBoxLayout, QWidget

from orbitopt.od import (BIAS_KINDS, ESTIMATION_KINDS, INERTIAL_FRAMES, MEASUREMENT_TYPES,
                         STATE_COMPONENTS, EstimationArtifact)
from orbitopt.od.estimation import estimate_batch, reference_case
from orbitopt.od.planner import capability_report
from orbitopt.viz.theme import INK_MUTED
from orbitopt.viz.ui_kit import data_table, fill_table

from .editors import button, header, muted

__all__ = ["OrbitDeterminationPanel"]


class OrbitDeterminationPanel(QWidget):
    """Registry tables plus a reference batch fit with covariance/residuals."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("orbitDeterminationPanel")
        self.artifact: EstimationArtifact | None = None
        col = QVBoxLayout(self)
        col.setContentsMargins(20, 14, 20, 14)
        col.setSpacing(10)
        col.addWidget(header("Orbit determination"))
        col.addWidget(muted(
            "Registered measurement types, bias models and estimation stages (E24-01). "
            "State frames are inertial only; the reference batch fit below is the one "
            "solver implemented so far -- ekf, ukf and rts_smoother are registered, "
            "not yet solved."))
        col.addWidget(header("Measurements"))
        self.measurement_table = data_table(("Kind", "Unit", "Frame requirement", "Supported bias models"))
        self.measurement_table.setObjectName("odMeasurements")
        fill_table(self.measurement_table,
                   [[m.kind, m.unit, m.frame_requirement, ", ".join(m.supported_bias_kinds)]
                    for m in MEASUREMENT_TYPES.values()])
        col.addWidget(self.measurement_table)
        col.addWidget(header("Estimation stages"))
        self.stage_table = data_table(("Kind", "Requires process noise", "Description"))
        self.stage_table.setObjectName("odStages")
        fill_table(self.stage_table,
                   [[spec.kind, "yes" if spec.requires_process_noise else "no", spec.description]
                    for spec in ESTIMATION_KINDS.values()])
        col.addWidget(self.stage_table)
        col.addWidget(muted(
            f"Bias models: {', '.join(BIAS_KINDS)} · Inertial state frames: "
            f"{', '.join(INERTIAL_FRAMES)} · State components: {', '.join(STATE_COMPONENTS)}.",
            color=INK_MUTED))
        self.compute_button = button("Compute reference estimate",
                                     "Fit the labelled reference batch with batch least squares")
        self.compute_button.setObjectName("odCompute")
        self.compute_button.clicked.connect(self.compute)
        col.addWidget(self.compute_button, alignment=Qt.AlignLeft)
        self.status_label = muted("Not computed yet.", color=INK_MUTED)
        col.addWidget(self.status_label)
        col.addWidget(header("Estimated state (value, 1-sigma)"))
        self.state_table = data_table(("Component", "Value", "1-sigma", "Unit"))
        self.state_table.setObjectName("odState")
        col.addWidget(self.state_table)
        col.addWidget(header("State covariance (row-major 6x6)"))
        self.covariance_text = QPlainTextEdit()
        self.covariance_text.setObjectName("odCovariance")
        self.covariance_text.setReadOnly(True)
        self.covariance_text.setMinimumHeight(120)
        col.addWidget(self.covariance_text)
        col.addWidget(header("Residuals"))
        self.residual_table = data_table(
            ("Observation", "Kind", "Unit", "Observed", "Predicted", "Residual",
             "Normalized", "Outlier"))
        self.residual_table.setObjectName("odResiduals")
        col.addWidget(self.residual_table)
        self.export_button = button("Export artifact JSON", "Write the last computed artifact")
        self.export_button.setObjectName("odExport")
        self.export_button.clicked.connect(
            lambda: self.export_json(Path.home() / "od-artifact.json"))
        col.addWidget(self.export_button, alignment=Qt.AlignLeft)
        col.addStretch(1)

    def compute(self) -> EstimationArtifact:
        """Fit the reference batch; render state, covariance and residuals."""
        stage, observations, _truth = reference_case()
        self.artifact = estimate_batch(stage, observations, provenance="workbench")
        art = self.artifact
        units = ("m", "m", "m", "m/s", "m/s", "m/s")
        fill_table(self.state_table,
                   [[name, f"{value:.10g}", f"{sigma:.10g}", unit]
                    for name, value, sigma, unit in
                    zip(STATE_COMPONENTS, art.state, art.sigmas, units)])
        lines = []
        for i, name in enumerate(STATE_COMPONENTS):
            lines.append(f"{name}: " + " ".join(
                f"{art.covariance[i * 6 + j]: .10g}" for j in range(6)))
        self.covariance_text.setPlainText("\n".join(lines))
        fill_table(self.residual_table,
                   [[r.observation_id, r.measurement_kind, r.unit, f"{r.observed:.10g}",
                     f"{r.predicted:.10g}", f"{r.residual:.10g}",
                     f"{r.normalized_residual:.10g}", "yes" if r.outlier else "no"]
                    for r in art.residuals])
        self.status_label.setText(
            f"Reference batch: converged={art.converged} after {art.n_iterations} iteration(s), "
            f"chi_square={art.chi_square:.6g} over {len(art.residuals)} observations, "
            f"stage {art.stage.kind} in {art.stage.frame}/{art.stage.timescale}. "
            f"Not modelled: {', '.join(art.not_modelled)}.")
        return art

    def export_json(self, path: Path | str) -> Path:
        """Write the last computed artifact as strict JSON; refuse before a compute."""
        if self.artifact is None:
            raise RuntimeError("compute the reference estimate before exporting")
        path = Path(path)
        path.write_text(json.dumps(self.artifact.to_dict(), sort_keys=True, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
        return path

    @staticmethod
    def capability() -> dict:
        """The planner capability report this panel's tables are drawn from."""
        return capability_report()
