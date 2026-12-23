"""Library > Report: the guided flow's scientific report, rendered from :mod:`.report`.

The panel is a view only. :meth:`ReportPanel.refresh` rebuilds the pure
:class:`~orbitopt.viz.workbench.report.ScientificReport` and re-renders the
seven sections; the Replay button emits :data:`replay_requested` for the
page to run, and Export writes the same report as JSON and HTML. Nothing
here grades, solves or replays on its own, so a verdict on screen is
always one the sequence already produced.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from orbitopt.viz.ui_kit import StatusBadge

from .editors import button, esc, header, muted
from .report import build_report, write_report

__all__ = ["ReportPanel"]


class ReportPanel(QWidget):
    """Inputs, assumptions, budgets, outputs, verdicts, limitations and replay for one project."""

    replay_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("workbenchReportPanel")
        self.report = None
        self._folder: Path | None = None
        col = QVBoxLayout(self)
        col.setContentsMargins(20, 14, 20, 14)
        col.setSpacing(10)
        col.addWidget(header("Scientific report"))
        col.addWidget(muted("What was asked, what was assumed, what it cost, what it produced, "
                            "what an independent check found, what it does not prove, and how to replay it. "
                            "Verdicts show their source; an empty section means not run, not passed."))
        row = QHBoxLayout()
        self.badge = StatusBadge("idle", "no verdicts")
        self.replay_button = button("Replay", "Re-run the finished run with no model call")
        self.replay_button.setObjectName("reportReplay")
        self.replay_button.clicked.connect(self.replay_requested.emit)
        self.export_button = button("Export report…", "Write the report as JSON and HTML")
        self.export_button.setObjectName("reportExport")
        self.export_button.clicked.connect(self._export)
        row.addWidget(self.badge)
        row.addWidget(self.replay_button)
        row.addWidget(self.export_button)
        row.addStretch(1)
        col.addLayout(row)
        self._sections: dict[str, QLabel] = {}
        for name in ("Inputs", "Assumptions", "Budgets", "Outputs", "Independent verdicts", "Limitations",
                     "Replay"):
            col.addWidget(header(name))
            label = muted("")
            self._sections[name] = label
            col.addWidget(label)
        col.addStretch(1)

    def text(self) -> str:
        """All label text in the panel (for tests)."""
        return "\n".join(w.text() for w in self.findChildren(QLabel) if w.parent() is not None)

    def refresh(self, session, runner, project=None, folder=None) -> None:
        """Rebuild the report from the current session and runner and re-render every section."""
        self.report = build_report(session, runner, project, folder=folder)
        self._folder = None if folder is None else Path(folder)
        report = self.report
        self._sections["Inputs"].setText(_pairs_html(report.inputs) or _empty())
        self._sections["Assumptions"].setText(_lines_html(report.assumptions))
        self._sections["Budgets"].setText(_budgets_html(report.budgets))
        self._sections["Outputs"].setText(_lines_html(report.outputs))
        self._sections["Independent verdicts"].setText(_verdicts_html(report.verdicts))
        self._sections["Limitations"].setText(_lines_html(report.limitations))
        replay = report.replay
        self._sections["Replay"].setText(
            f"Available: {esc('yes' if replay.available else 'no')}<br>"
            f"Status: {esc(replay.status)} · manifest digest checked: "
            f"{esc('yes' if replay.digest_checked else 'no')}<br>{esc(replay.detail)}")
        passed = sum(1 for v in report.verdicts if v.outcome == "passed")
        if not report.verdicts:
            self.badge.set_state("idle", "no verdicts")
        elif passed == len(report.verdicts):
            self.badge.set_state("verified", f"{passed}/{len(report.verdicts)} verdicts passed")
        else:
            self.badge.set_state("warning", f"{passed}/{len(report.verdicts)} verdicts passed")
        self.replay_button.setEnabled(report.replay.available)

    def _export(self) -> None:
        if self.report is None:
            return
        default = str(self._folder / "report.json") if self._folder is not None else "report.json"
        path, _filter = QFileDialog.getSaveFileName(
            self, "Export scientific report", default,
            "Scientific report (*.json *.html);;JSON (*.json);;HTML (*.html)")
        if not path:
            return
        path = Path(path)
        if path.suffix.lower() == ".html":
            write_report(self.report, path.with_suffix(".json"), path)
        else:
            write_report(self.report, path, path.with_suffix(".html"))


def _empty() -> str:
    return "not run / none recorded"


def _pairs_html(pairs) -> str:
    return "<br>".join(f"{esc(label)}: {esc(value)}" for label, value in pairs)


def _lines_html(lines) -> str:
    return "<br>".join(f"• {esc(line)}" for line in lines) if lines else _empty()


def _budgets_html(budgets) -> str:
    if not budgets:
        return _empty()
    rows = []
    for budget in budgets:
        unit = f" {esc(budget.unit)}" if budget.unit else ""
        rows.append(f"{esc(budget.label)}: {esc(_num(budget.used))} / {esc(_num(budget.limit))}{unit}")
    return "<br>".join(rows)


def _verdicts_html(verdicts) -> str:
    if not verdicts:
        return _empty()
    rows = []
    for verdict in verdicts:
        reason = f": {esc(verdict.reason)}" if verdict.reason else ""
        rows.append(f"{esc(verdict.claim)} — {esc(verdict.outcome)} ({esc(verdict.source)}){reason}")
    return "<br>".join(rows)


def _num(value) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:g}"
    return str(value)
