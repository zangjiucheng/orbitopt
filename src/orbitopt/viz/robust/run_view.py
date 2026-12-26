"""One stored deterministic-vs-robust pair: its two plans, distributions, risks, grades, audit and replay (E16-09).

Every panel renders stored bytes through :mod:`orbitopt.viz.robust.analysis`. The view
solves nothing: the workbench (:mod:`orbitopt.viz.workbench.page`) runs the jobs and hands
the results to :meth:`RobustRunView.show_view`, :meth:`~RobustRunView.show_audit` and
:meth:`~RobustRunView.show_replay`.
"""
from __future__ import annotations

from typing import Any, Mapping

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from orbitopt.viz.charts import _CachedChart, _font, nice_ticks
from orbitopt.viz.theme import HAIRLINE, INK_MUTED, INK_PRIMARY, INK_SECONDARY, PANEL_RAISED
from orbitopt.viz.ui_kit import data_table, fill_table

OUTPUTS = (("distributions", "Distributions"), ("pareto", "Pareto"), ("worst", "Worst cases"),
           ("sensitivity", "Sensitivity"), ("verification", "Verification"), ("statistical", "Statistical audit"),
           ("replay", "Replay"))
"""The panels of a pair, in tab order: the workbench's tree lists the same ones under the run."""
_DET = QColor(INK_MUTED)
_ROB = QColor(INK_PRIMARY)
_GRID = QColor(HAIRLINE)
_EMPTY = "No robust pair yet. Set the uncertain parameters, then Confirm and solve."


class _HistogramChart(_CachedChart):
    """Overlaid histograms of both designs' output objectives on the validation samples."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._det: dict[str, Any] = {}
        self._rob: dict[str, Any] = {}
        self._title = ""

    def set_data(self, det: dict[str, Any], rob: dict[str, Any], title: str):
        self._det, self._rob, self._title = det, rob, title
        self.invalidate()

    def paint_static(self, p: QPainter):
        if not self._det.get("histogram") and not self._rob.get("histogram"):
            return self._empty(p, "run an experiment to see the output distributions")
        rect = self.plot_rect()
        histos = [h["histogram"] for h in (self._det, self._rob) if h.get("histogram")]
        lo = min(h["edges"][0] for h in histos)
        hi = max(h["edges"][-1] for h in histos)
        top = max(max(h["counts"]) for h in histos) or 1.0
        for hist, color in ((self._det.get("histogram"), _DET), (self._rob.get("histogram"), _ROB)):
            if not hist:
                continue
            fill = QColor(color)
            fill.setAlpha(60 if color is _ROB else 110)
            p.setBrush(QBrush(fill))
            p.setPen(QPen(color, 1.0))
            edges, counts = hist["edges"], hist["counts"]
            for i, count in enumerate(counts):
                x0 = rect.left() + rect.width() * (edges[i] - lo) / max(hi - lo, 1e-12)
                x1 = rect.left() + rect.width() * (edges[i + 1] - lo) / max(hi - lo, 1e-12)
                h = rect.height() * count / top
                p.drawRect(QRectF(x0, rect.bottom() - h, max(x1 - x0, 0.5), h))
        _labelled_axes(p, rect, self._title or "output objective", "value",
                       lo, hi, 0.0, top)


class _CdfChart(_CachedChart):
    """Empirical CDFs of both designs: the tail that VaR/CVaR are read off."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._det: dict[str, Any] = {}
        self._rob: dict[str, Any] = {}
        self._title = ""

    def set_data(self, det: dict[str, Any], rob: dict[str, Any], title: str):
        self._det, self._rob, self._title = det, rob, title
        self.invalidate()

    def paint_static(self, p: QPainter):
        if not self._det.get("cdf") and not self._rob.get("cdf"):
            return self._empty(p, "run an experiment to see the output CDFs")
        rect = self.plot_rect()
        curves = [(self._det.get("cdf"), _DET), (self._rob.get("cdf"), _ROB)]
        xs = [c["x"] for c, _ in curves if c]
        lo, hi = min(min(x) for x in xs), max(max(x) for x in xs)
        for cdf, color in curves:
            if not cdf:
                continue
            path = QPainterPath(QPointF(rect.left(), rect.bottom()))
            for i, (x, prob) in enumerate(zip(cdf["x"], cdf["p"])):
                px = rect.left() + rect.width() * (x - lo) / max(hi - lo, 1e-12)
                py = rect.bottom() - rect.height() * prob
                if i:
                    path.lineTo(px, rect.bottom() - rect.height() * cdf["p"][i - 1])
                path.lineTo(px, py)
            p.setPen(QPen(color, 1.6))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
        _labelled_axes(p, rect, f"{self._title} — empirical CDF", "value", lo, hi, 0.0, 1.0)


class _ParetoChart(_CachedChart):
    """The nominal-vs-tail-risk pair of points: what robustness costs, and buys."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._points: list[dict[str, Any]] = []
        self._sense = "minimize"

    def set_data(self, points: list[dict[str, Any]], sense: str):
        self._points, self._sense = points, sense
        self.invalidate()

    def paint_static(self, p: QPainter):
        if not self._points:
            return self._empty(p, "no experiment selected")
        rect = self.plot_rect()
        xs = [pt["nominal"] for pt in self._points]
        ys = [pt["robust"] for pt in self._points]
        lo_x, hi_x = min(xs), max(xs)
        lo_y, hi_y = min(ys), max(ys)
        lo_x, hi_x = _pad(lo_x, hi_x)
        lo_y, hi_y = _pad(lo_y, hi_y)
        _labelled_axes(p, rect, f"nominal vs 95% CVaR ({self._sense})", "nominal", lo_x, hi_x,
                       lo_y, hi_y)
        for pt in self._points:
            px = rect.left() + rect.width() * (pt["nominal"] - lo_x) / max(hi_x - lo_x, 1e-12)
            py = rect.bottom() - rect.height() * (pt["robust"] - lo_y) / max(hi_y - lo_y, 1e-12)
            dominated = bool(pt.get("dominated_by"))
            p.setPen(QPen(_ROB if not dominated else _DET, 1.8))
            p.setBrush(QBrush(_DET if dominated else QColor(PANEL_RAISED)))
            p.drawEllipse(QRectF(px - 6, py - 6, 12, 12))
            p.setPen(QColor(INK_SECONDARY))
            p.setFont(_font(9))
            suffix = " (dominated)" if dominated else ""
            p.drawText(QRectF(px + 10, py - 8, 150, 16), Qt.AlignLeft, f"{pt['label']}{suffix}")


def _pad(lo: float, hi: float) -> tuple[float, float]:
    span = (hi - lo) or abs(hi) or 1.0
    return lo - 0.1 * span, hi + 0.15 * span


def _labelled_axes(p: QPainter, rect: QRectF, title: str, xlabel: str, lo_x: float, hi_x: float,
                   lo_y: float, hi_y: float):
    """Frame, gridlines at nice ticks, and the axis numbers, in the house style."""
    p.setPen(QPen(_GRID, 1.0))
    for t in nice_ticks(lo_y, hi_y, 4):
        y = rect.bottom() - rect.height() * (t - lo_y) / max(hi_y - lo_y, 1e-12)
        p.drawLine(int(rect.left()), int(y), int(rect.right()), int(y))
        p.setPen(QColor(INK_MUTED))
        p.setFont(_font(8))
        p.drawText(QRectF(2, y - 7, rect.left() - 6, 14), Qt.AlignRight | Qt.AlignVCenter, f"{t:.4g}")
        p.setPen(QPen(_GRID, 1.0))
    p.setPen(QPen(_GRID, 1.4))
    p.setBrush(Qt.NoBrush)
    p.drawRect(rect)
    for t in nice_ticks(lo_x, hi_x, 4):
        x = rect.left() + rect.width() * (t - lo_x) / max(hi_x - lo_x, 1e-12)
        p.setPen(QColor(INK_MUTED))
        p.setFont(_font(8))
        p.drawText(QRectF(x - 30, rect.bottom() + 2, 60, 14), Qt.AlignCenter, f"{t:.4g}")
    p.setPen(QColor(INK_SECONDARY))
    p.setFont(_font(10, bold=True))
    p.drawText(QRectF(rect.left(), 0, rect.width(), 14), Qt.AlignCenter, title)
    p.setPen(QColor(INK_MUTED))


class RobustRunView(QWidget):
    """The outputs of one pair in tabs (:data:`OUTPUTS`), or a note while there is none."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("workbenchNote")
        self.view: dict[str, Any] | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 12)
        bar = QHBoxLayout()
        self.plans = QLabel("")
        self.plans.setWordWrap(True)
        self.plans.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.plans.setStyleSheet(f"color: {INK_SECONDARY}")
        bar.addWidget(self.plans, 1)
        self.replay_button = QPushButton("Replay")
        self.replay_button.setToolTip("Solve both sides again from the record and compare with the stored answers")
        self.export_button = QPushButton("Export…")
        self.export_button.setToolTip("Copy the whole run to a new folder")
        bar.addWidget(self.replay_button)
        bar.addWidget(self.export_button)
        layout.addLayout(bar)

        self.tabs = QTabWidget()
        distributions = QWidget()
        row = QHBoxLayout(distributions)
        charts = QSplitter(Qt.Horizontal)
        charts.setObjectName("mainSplitter")
        self.histogram, self.cdf, self.pareto = _HistogramChart(), _CdfChart(), _ParetoChart()
        charts.addWidget(self.histogram)
        charts.addWidget(self.cdf)
        row.addWidget(charts, 3)
        self.table_tails = data_table(["metric", "deterministic", "robust", "delta"])
        row.addWidget(self.table_tails, 1)
        self.table_worst = data_table(["item", "axis", "worst", "nominal", "deviation"])
        self.table_sensitivity = data_table(["axis", "score"])
        self.table_badges = data_table(["run", "verdict", "manifest digest", "note"])
        self.table_audit = data_table(["check", "status", "detail"])
        self.table_replay = data_table(["side", "result", "solver", "change in x", "change in objective",
                                        "termination"])
        sensitivity, self.sensitivity_note = _noted(self.table_sensitivity)
        audit, self.audit_note = _noted(self.table_audit)
        replay, self.replay_note = _noted(self.table_replay)
        pages = {"distributions": distributions, "pareto": self.pareto, "worst": self.table_worst,
                 "sensitivity": sensitivity, "verification": self.table_badges, "statistical": audit,
                 "replay": replay}
        for key, label in OUTPUTS:
            self.tabs.addTab(pages[key], label)
        self.empty_state = QLabel(_EMPTY)
        self.empty_state.setObjectName("emptyState")
        self.empty_state.setAlignment(Qt.AlignCenter)
        self.empty_state.setWordWrap(True)
        self.results = QStackedWidget()
        self.results.addWidget(self.empty_state)
        self.results.addWidget(self.tabs)
        layout.addWidget(self.results, 1)
        self.show_view(None)

    def show_output(self, key: str) -> None:
        self.tabs.setCurrentIndex([k for k, _label in OUTPUTS].index(key))

    def show_view(self, view: dict[str, Any] | None) -> None:
        """Render ``view`` (``studio.load_experiment``); its audit and replay read as not run until shown."""
        self.view = view
        self.results.setCurrentWidget(self.empty_state if view is None else self.tabs)
        self.set_idle(True)
        self.show_audit(None)
        self.show_replay(None)
        self.plans.setText("" if view is None else _plans(view))
        if view is not None:
            self._render(view)

    def set_idle(self, idle: bool) -> None:
        """Export needs a run on screen; Replay also needs the two sides a verification-only import lacks."""
        self.export_button.setEnabled(idle and self.view is not None)
        self.replay_button.setEnabled(idle and self.view is not None and not self.view.get("verification_only"))

    def _render(self, view: dict[str, Any]) -> None:
        from orbitopt.viz.robust import analysis

        validation = view.get("validation") or {}
        designs = validation.get("designs") or {}
        objective = view.get("objective", "objective")
        det = analysis.tail_summary((designs.get("deterministic") or {}).get("values") or [])
        rob = analysis.tail_summary((designs.get("robust") or {}).get("values") or [])
        self.histogram.set_data(det, rob, f"{objective}: grey deterministic, white robust")
        self.cdf.set_data(det, rob, objective)
        compare = analysis.compare_summaries(det, rob)
        tails = []
        if compare.get("available"):
            tails = [[key, _fmt(compare[key]["deterministic"]), _fmt(compare[key]["robust"]),
                      _fmt(compare[key]["delta"], True)] for key in ("mean", "sd", "var", "cvar")]
            tails.append(["count", str(det.get("count", 0)), str(rob.get("count", 0)), ""])
        fill_table(self.table_tails, tails)
        pair = analysis.pareto_points(view)
        self.pareto.set_data(pair["points"], pair["sense"])
        worst = analysis.worst_case_rows(view.get("robust") or {}, view.get("nominals") or {})
        fill_table(self.table_worst, [[row["item"], row["axis"], _fmt(row["worst"]), _fmt(row["nominal"]),
                                       _fmt(row["deviation"], True)] for row in worst])
        sensitivity = analysis.sensitivity_rows(validation)
        fill_table(self.table_sensitivity, [[row["axis"], _fmt(row["score"], True)] for row in sensitivity["rows"]])
        self.sensitivity_note.setText(f"{sensitivity['method']}: {sensitivity['note']}")
        fill_table(self.table_badges, [[b["run"], b["verdict"].upper(), b["digest"], b["note"]]
                                       for b in analysis.verification_badges(view)])

    def show_audit(self, document: Mapping[str, Any] | None) -> None:
        """The statistical audit (``statistical_verification``): its verdict, why, and every check."""
        if document is None:
            self.audit_note.setText("Not run. The Statistical audit stage draws new samples and checks the robust "
                                    "design against its own uncertainty model.")
            fill_table(self.table_audit, [])
            return
        reasons = [f["message"] for f in document.get("findings", ())]
        reasons += [g["message"] for g in (document.get("contract") or {}).get("gaps", ())]
        self.audit_note.setText(f"{document['status'].replace('_', ' ').upper()}. {'; '.join(reasons)}")
        fill_table(self.table_audit, [[c["id"], str(c.get("status", "")), str(c.get("detail", ""))]
                                      for c in document.get("checks", ())])

    def show_replay(self, report: Mapping[str, Any] | None, error: str = "") -> None:
        if report is None:
            self.replay_note.setText(error and f"The replay stopped: {error}" or "Not replayed yet.")
            fill_table(self.table_replay, [])
            return
        self.replay_note.setText("EQUAL. Both stored answers were found again." if report["consistent"] else
                                 "DIVERGED. A side found another answer than the stored one.")
        fill_table(self.table_replay, [[side, "equal" if r["equal"] else "diverged", r["solver_id"],
                                        _fmt(r["dx"]), _fmt(r["d_objective"]), r["termination"]]
                                       for side, r in report["sides"].items()])


def _noted(table: QWidget) -> tuple[QWidget, QLabel]:
    """A page with a note above ``table``."""
    page = QWidget()
    layout = QVBoxLayout(page)
    note = QLabel("")
    note.setWordWrap(True)
    note.setStyleSheet(f"color: {INK_SECONDARY}")
    layout.addWidget(note)
    layout.addWidget(table, 1)
    return page, note


def _plans(view: Mapping[str, Any]) -> str:
    if view.get("verification_only"):
        return f"{view['name']}: one sealed run, graded from its bytes. It holds no robust side."
    lines = []
    for side in ("deterministic", "robust"):
        x = view[side].get("x") or {}
        lines.append(f"{side.capitalize()} plan: " + (", ".join(f"{k} = {_fmt(v)}" for k, v in x.items())
                                                      or "none found"))
    return "\n".join(lines)


def _fmt(value: Any, signed: bool = False) -> str:
    if value is None:
        return ""
    return f"{value:+.6g}" if signed else f"{value + 0.0:.6g}"      # + 0.0 turns -0 into 0
