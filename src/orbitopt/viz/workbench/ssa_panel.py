"""Library > Conjunction screening: E25-01 civil catalog declarations
and encounter evidence in the Workbench.

The tables come straight from :mod:`orbitopt.ssa.contracts` (catalog
sources and their declared quality, covariance kinds and applicability),
so the panel cannot drift from what a
:class:`~orbitopt.ssa.ScreeningRequest` accepts. ``Screen reference
catalog`` runs :func:`orbitopt.ssa.screening.reference_case` through
linear closest-approach screening and shows the typed encounter
evidence: TCA, miss distance and RIC miss vector, covariance
applicability per object, and the collision probability only where both
covariances were applicable -- withheld encounters show their reason
instead of a number.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPlainTextEdit, QVBoxLayout, QWidget

from orbitopt.ssa import CATALOG_SOURCE_KINDS, COVARIANCE_KINDS, ScreeningReport
from orbitopt.ssa.planner import capability_report
from orbitopt.ssa.screening import reference_case, screen_conjunctions
from orbitopt.viz.theme import INK_MUTED
from orbitopt.viz.ui_kit import data_table, fill_table

from .editors import button, header, muted

__all__ = ["ConjunctionScreeningPanel"]


class ConjunctionScreeningPanel(QWidget):
    """Catalog declarations plus a reference screening with encounter evidence."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("conjunctionScreeningPanel")
        self.report: ScreeningReport | None = None
        col = QVBoxLayout(self)
        col.setContentsMargins(20, 14, 20, 14)
        col.setSpacing(10)
        col.addWidget(header("Conjunction screening"))
        col.addWidget(muted(
            "Civil catalog quality and covariance applicability (E25-01). "
            "Screening is linear closest approach; a collision probability "
            "is published only when both covariances are applicable at the "
            "time of closest approach."))
        col.addWidget(header("Catalog sources (reference case)"))
        self.source_table = data_table(("Source", "Provider", "Kind", "Quality", "Completeness",
                                        "Epoch (s)", "Max age (s)"))
        self.source_table.setObjectName("ssaSources")
        sources = {}
        for entry in reference_case().catalog_entries:
            sources[entry.source.source_id] = entry.source
        fill_table(self.source_table,
                   [[s.source_id, s.provider, s.source_kind, s.quality, f"{s.completeness:.3g}",
                     f"{s.epoch_s:.10g}", f"{s.max_age_s:.10g}"] for s in sources.values()])
        col.addWidget(self.source_table)
        col.addWidget(muted(
            f"Source kinds: {', '.join(CATALOG_SOURCE_KINDS)} · Covariance kinds: "
            f"{', '.join(COVARIANCE_KINDS)} (nominal is declared, never used for Pc).",
            color=INK_MUTED))
        self.screen_button = button("Screen reference catalog",
                                    "Screen the labelled reference catalog against the primary")
        self.screen_button.setObjectName("ssaScreen")
        self.screen_button.clicked.connect(self.screen)
        col.addWidget(self.screen_button, alignment=Qt.AlignLeft)
        self.status_label = muted("Not screened yet.", color=INK_MUTED)
        col.addWidget(self.status_label)
        col.addWidget(header("Encounter evidence"))
        self.encounter_table = data_table(("Secondary", "Class", "TCA (s)", "Miss (m)",
                                           "Miss RIC (m)", "Pc", "Pc applicable", "Flagged"))
        self.encounter_table.setObjectName("ssaEncounters")
        col.addWidget(self.encounter_table)
        col.addWidget(header("Excluded entries"))
        self.excluded_text = QPlainTextEdit()
        self.excluded_text.setObjectName("ssaExcluded")
        self.excluded_text.setReadOnly(True)
        self.excluded_text.setMinimumHeight(60)
        col.addWidget(self.excluded_text)
        self.export_button = button("Export report JSON", "Write the last screened report")
        self.export_button.setObjectName("ssaExport")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._export_default)
        col.addWidget(self.export_button, alignment=Qt.AlignLeft)
        col.addStretch(1)

    def _export_default(self) -> None:
        try:
            written = self.export_json(Path.home() / "conjunction-report.json")
        except (RuntimeError, OSError) as exc:
            self.status_label.setText(f"Export failed: {exc}")
            return
        self.status_label.setText(f"Exported report JSON to {written}")

    def screen(self) -> ScreeningReport:
        """Screen the reference catalog; render encounter evidence and exclusions."""
        self.report = screen_conjunctions(reference_case(), provenance="workbench")
        rep = self.report
        self.export_button.setEnabled(True)
        fill_table(self.encounter_table,
                   [[e.secondary_id, e.object_class, f"{e.tca_s:.10g}", f"{e.miss_distance_m:.10g}",
                     ", ".join(f"{c:.10g}" for c in e.miss_vector_ric_m),
                     (f"{e.collision_probability:.10g}" if e.collision_probability is not None else "—"),
                     "yes" if e.pc_applicable else f"no ({e.pc_reason})",
                     "yes" if e.flagged else "no"]
                    for e in rep.encounters])
        self.excluded_text.setPlainText(
            "\n".join(f"{x.object_id}: {x.reason} -- {x.detail}" for x in rep.excluded) or "(none)")
        self.status_label.setText(
            f"Reference screening: {len(rep.encounters)} encounter(s) of {rep.n_in_window} in-window "
            f"from {rep.n_screened} of {rep.n_catalog_entries} catalog entries, "
            f"{len(rep.flagged_encounters)} flagged. Not modelled: {', '.join(rep.not_modelled)}.")
        return rep

    def export_json(self, path: Path | str) -> Path:
        """Write the last screened report as strict JSON; refuse before a screen."""
        if self.report is None:
            raise RuntimeError("screen the reference catalog before exporting")
        path = Path(path)
        path.write_text(json.dumps(self.report.to_dict(), sort_keys=True, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
        return path

    @staticmethod
    def capability() -> dict:
        """The planner capability report this panel's tables are drawn from."""
        return capability_report()
