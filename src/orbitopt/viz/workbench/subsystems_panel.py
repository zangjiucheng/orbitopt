"""Library > Subsystem budgets: the E22-01 reference models in the Workbench.

One named consumer (``leo-reference-bus`` or ``geo-reference-bus``) drives
one orbit history; every registered reference model folds it into a typed
:class:`~orbitopt.subsystems.ports.BudgetSeries`. The panel shows each
channel's min/max/mean and, beside it, the model's assumptions and
provenance -- a budget without its stated simplifications is not shown
bare. Computation is synchronous: 36 analytic samples cost milliseconds,
so no job thread is needed.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QPlainTextEdit,
                               QPushButton, QTableWidget, QVBoxLayout, QWidget)

from orbitopt.subsystems import CONSUMERS, budget_report, default_registry
from orbitopt.viz.theme import INK_MUTED, INK_SECONDARY
from orbitopt.viz.ui_kit import data_table, fill_table

from .editors import button, esc, header, muted

__all__ = ["SubsystemBudgetsPanel"]

SAMPLES = 36


class SubsystemBudgetsPanel(QWidget):
    """Consumer selector, typed budget summary, and stated assumptions."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("subsystemBudgetsPanel")
        self.report: dict | None = None
        col = QVBoxLayout(self)
        col.setContentsMargins(20, 14, 20, 14)
        col.setSpacing(10)
        col.addWidget(header("Subsystem budgets"))
        col.addWidget(muted(
            "Reference power, thermal and communications budgets over one orbit for a named "
            "consumer. Every number is a lumped analytic model; the assumptions under each "
            "model are part of the result."))
        row = QHBoxLayout()
        row.addWidget(muted("Consumer", wrap=False, color=INK_SECONDARY))
        self.consumer_combo = QComboBox()
        self.consumer_combo.setObjectName("subsystemsConsumer")
        for consumer in CONSUMERS:
            self.consumer_combo.addItem(f"{consumer.label} ({consumer.consumer_id})", consumer.consumer_id)
        self.compute_button = button("Compute budgets", "Fold one orbit history through every reference model")
        self.compute_button.setObjectName("subsystemsCompute")
        self.compute_button.clicked.connect(self.compute)
        row.addWidget(self.consumer_combo)
        row.addWidget(self.compute_button)
        row.addStretch(1)
        col.addLayout(row)
        self.status_label = muted("Not computed yet.", color=INK_MUTED)
        col.addWidget(self.status_label)
        self.summary_table = data_table(("Model", "Channel", "Unit", "Min", "Max", "Mean"))
        self.summary_table.setObjectName("subsystemsSummary")
        col.addWidget(self.summary_table)
        col.addWidget(header("Assumptions and provenance"))
        self.assumptions = QPlainTextEdit()
        self.assumptions.setObjectName("subsystemsAssumptions")
        self.assumptions.setReadOnly(True)
        self.assumptions.setMinimumHeight(160)
        col.addWidget(self.assumptions, 1)

    def consumer_id(self) -> str:
        return str(self.consumer_combo.currentData())

    def compute(self) -> dict:
        """Run every reference model for the selected consumer; render it."""
        registry = default_registry()
        consumer_id = self.consumer_id()
        self.report = budget_report(registry, consumer_id, samples=SAMPLES)
        rows = []
        for entry in self.report["models"]:
            for row in entry["series"]["channels"]:
                values = row["values"]
                rows.append([entry["model_id"], row["name"], row["unit"],
                             f"{min(values):.6g}", f"{max(values):.6g}", f"{sum(values) / len(values):.6g}"])
        fill_table(self.summary_table, rows)
        lines = []
        for entry in self.report["models"]:
            meta = entry["metadata"]
            lines.append(f"{entry['model_id']} ({meta['kind']}, fidelity: {meta['fidelity']})")
            lines.append(f"  Accuracy: {meta['accuracy']}")
            lines.append(f"  Reference: {meta['reference']}")
            lines.append("  Assumptions:")
            lines.extend(f"    - {a}" for a in meta["assumptions"])
            lines.append("  Provenance:")
            lines.extend(f"    - {p['item']} [{p['provenance']}] {p['source']}"
                         for p in meta["provenance"])
            lines.append(f"  Series digest: {entry['series_digest'][:16]}…")
            lines.append("")
        self.assumptions.setPlainText("\n".join(lines))
        self.status_label.setText(
            f"Computed for {self.report['consumer']['label']} "
            f"({consumer_id}) over {SAMPLES} samples, one orbit.")
        return self.report

    def export_json(self, path: Path | str) -> Path:
        """Write the last computed report as strict JSON; refuse before a compute."""
        if self.report is None:
            raise RuntimeError("compute the budgets before exporting")
        path = Path(path)
        path.write_text(json.dumps(self.report, sort_keys=True, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
        return path
