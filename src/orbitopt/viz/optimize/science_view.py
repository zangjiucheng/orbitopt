"""The Science tab: the four E15-01 cases as the record wrote them, replayed against itself.

One row of controls — case, sliced input, plotted model, replay — and one
rule: **a number is either from the record or from the replay, and the tab
never lets you forget which.** The scorecard and reference tables render the
committed E15-03 report as stored; the design points, the truth curve and the
surrogate curves are evaluations and fits the replay itself spends, with the
replay digest compared against the record's, so "consistent with the record"
is a measured statement, not a claim.

Surrogate and truth are drawn apart on purpose (the task's third acceptance
point): real evaluations are blue — filled and hollow dots, solid truth curve
— the surrogate model's mean is a dashed green line with its own shaded 95%
interval, and the acquisition — a preference over unobserved points, not an
observation — gets its own amber panel below.
"""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from orbitopt.viz.charts import _CachedChart, _font, nice_ticks
from orbitopt.viz.optimize import science
from orbitopt.viz.theme import HAIRLINE, INK_MUTED, INK_PRIMARY, INFO, SUCCESS, WARNING
from orbitopt.viz.ui_kit import ElidedLabel, MetricRow, StatusBadge, data_table, fill_table

__all__ = ["AcquisitionChart", "ScienceChart", "SciencePanel"]

_Z95 = 1.959_964  # two-sided 95% normal interval, for the surrogate's shaded band
_TRUTH = INFO     # real evaluations: dots and the truth curve
_MODEL = SUCCESS  # the surrogate's opinion, kept a hue away from measurement
_ACQ = WARNING    # what the model would ask next


def _fmt(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}g}"


def _tint(hex_color: str, alpha: int) -> QColor:
    color = QColor(hex_color)
    color.setAlpha(alpha)
    return color


def _header(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("sectionHeader")
    return label


def _muted(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(f"color: {INK_MUTED};")
    return label


def _caption(text: str) -> QLabel:
    label = QLabel(text.upper())
    label.setObjectName("viewLabel")
    return label


def _fit_rows(table: QTableWidget) -> None:
    """Show every row: the page scrolls, so a table never needs a scroll bar of its own."""
    table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    rows = sum(table.rowHeight(r) for r in range(table.rowCount()))
    table.setFixedHeight(table.horizontalHeader().sizeHint().height() + rows + 2 * table.frameWidth())


# --------------------------------------------------------------------------------------------- the charts

class ScienceChart(_CachedChart):
    """One input across its design window: real evaluations, the simulator's truth, and the surrogate on top.

    Filled dots are the replayed training design points and hollow ones the
    held-out test rows — all *real* evaluations of the simulator, the same
    evaluator the solid truth curve comes from. The dashed line and its shaded
    band are the fitted surrogate's mean and 95% interval: a model's opinion,
    drawn so a reader cannot mistake it for a measurement.
    """

    MARGINS = (66, 60, 18, 34)  # top: the title line and two legend rows sit above the plot

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(260)
        self._replayed: science.ReplayedCase | None = None
        self._slice: science.CaseSlice | None = None

    def set_view(self, replayed: science.ReplayedCase | None, sliced: science.CaseSlice | None) -> None:
        self._replayed, self._slice = replayed, sliced
        self.invalidate()

    def paint_static(self, p: QPainter) -> None:
        if self._replayed is None or self._slice is None:
            self._empty(p, "Replay a case to see its design, truth and surrogate")
            return
        replayed, sliced = self._replayed, self._slice
        rect = self.plot_rect()
        column = replayed.record.input_names.index(sliced.input)
        scale = sliced.si_scale or 1.0
        xs_design = [row.x_si[column] / scale for row in replayed.design]
        ys_design = [row.y for row in replayed.design]
        splits = [row.split for row in replayed.design]
        xs = [row.x_si / scale for row in sliced.rows]
        truth = [row.truth for row in sliced.rows]
        means = [row.mean for row in sliced.rows]
        band_lo, band_hi = [], []
        for row in sliced.rows:
            if row.std is not None:
                band_lo.append(row.mean - _Z95 * row.std)
                band_hi.append(row.mean + _Z95 * row.std)
        lo_x, hi_x = min(xs + xs_design), max(xs + xs_design)
        ys = ys_design + truth + means + band_lo + band_hi
        lo_y, hi_y = min(ys), max(ys)
        pad = (hi_y - lo_y) * 0.08 or abs(hi_y) * 1e-9 or 1e-9
        lo_y, hi_y = lo_y - pad, hi_y + pad

        def px(x: float) -> float:
            return rect.left() + rect.width() * (x - lo_x) / ((hi_x - lo_x) or 1.0)

        def py(y: float) -> float:
            return rect.bottom() - rect.height() * (y - lo_y) / ((hi_y - lo_y) or 1.0)

        p.setFont(_font(9.5, True))
        p.setPen(QColor(INK_PRIMARY))
        title = (f"{replayed.record.title} — {replayed.record.output} ({sliced.unit}) vs {sliced.input}"
                 f" [{sliced.unit}] · solid: real simulator · dashed: surrogate {sliced.model_label}")
        p.drawText(QRectF(8, 4, self.width() - 16, 16), Qt.AlignLeft | Qt.AlignVCenter,
                   p.fontMetrics().elidedText(title, Qt.ElideRight, max(0, self.width() - 16)))
        self._legend(p)
        p.setPen(QPen(QColor(HAIRLINE), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(rect)
        p.setFont(_font(8.5))
        for yv in nice_ticks(lo_y, hi_y, 4):
            p.setPen(QPen(QColor(HAIRLINE), 1, Qt.DotLine))
            p.drawLine(QPointF(rect.left(), py(yv)), QPointF(rect.right(), py(yv)))
            p.setPen(QColor(INK_MUTED))
            p.drawText(QRectF(0, py(yv) - 8, self.MARGINS[0] - 6, 16), Qt.AlignRight | Qt.AlignVCenter, f"{yv:.4g}")
        for xv in nice_ticks(lo_x, hi_x, 5):
            p.setPen(QColor(INK_MUTED))
            p.drawText(QRectF(px(xv) - 34, rect.bottom() + 4, 68, 14), Qt.AlignCenter, f"{xv:.4g}")

        if band_lo:  # the surrogate's 95% interval: filled once, under the lines
            edge = [(x, lo, hi) for row, x in zip(sliced.rows, xs) if row.std is not None
                    for lo, hi in [(row.mean - _Z95 * row.std, row.mean + _Z95 * row.std)]]
            band = QPainterPath()
            band.moveTo(px(edge[0][0]), py(edge[0][2]))
            for x, _lo, hi in edge[1:]:
                band.lineTo(px(x), py(hi))
            for x, lo, _hi in reversed(edge):
                band.lineTo(px(x), py(lo))
            band.closeSubpath()
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(_tint(_MODEL, 45)))
            p.drawPath(band)

        path = QPainterPath()  # the real simulator's truth curve: solid, unbroken
        for i, (x, y) in enumerate(zip(xs, truth)):
            (path.moveTo if i == 0 else path.lineTo)(px(x), py(y))
        p.setPen(QPen(QColor(_TRUTH), 1.6))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

        mean = QPainterPath()  # the surrogate's mean: dashed, so it cannot read as measured
        for i, (x, y) in enumerate(zip(xs, means)):
            (mean.moveTo if i == 0 else mean.lineTo)(px(x), py(y))
        p.setPen(QPen(QColor(_MODEL), 1.6, Qt.DashLine))
        p.drawPath(mean)

        for x, y, side in zip(xs_design, ys_design, splits):  # real evaluations, train/test by fill
            c = QPointF(px(x), py(y))
            if side == "train":
                p.setPen(Qt.NoPen)
                p.setBrush(QBrush(QColor(_TRUTH)))
                p.drawEllipse(c, 4.0, 4.0)
            else:
                p.setPen(QPen(QColor(_TRUTH), 1.5))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(c, 4.0, 4.0)

    def _legend(self, p: QPainter) -> None:
        p.setFont(_font(8.5))
        entries = ((QPen(QColor(_TRUTH), 1.5), _tint(_TRUTH, 255), "real evaluation (train)"),
                   (QPen(QColor(_TRUTH), 1.5), None, "real evaluation (held out)"),
                   (QPen(QColor(_TRUTH), 1.6), "line", "real simulator (slice)"),
                   (QPen(QColor(_MODEL), 1.6, Qt.DashLine), "line", "surrogate mean (dashed)"),
                   (QPen(Qt.NoPen), _tint(_MODEL, 45), "surrogate 95% interval"))
        # Row one is the real evaluations, row two the surrogate; columns as wide as the longest entry.
        column_width = 14 + max(p.fontMetrics().horizontalAdvance(text) for *_, text in entries) + 24
        for i, (pen, swatch, text) in enumerate(entries):
            x, y = 12 + column_width * (i % 3), 24 + 14 * (i // 3)
            p.setPen(pen)
            if swatch == "line":
                p.drawLine(QPointF(x - 2, y + 7), QPointF(x + 10, y + 7))
            elif i == len(entries) - 1:  # the interval: a band swatch, the band's own tint
                p.setBrush(QBrush(swatch))
                p.drawRect(QRectF(x - 2, y + 3, 12, 8))
            else:
                p.setBrush(Qt.NoBrush if swatch is None else QBrush(swatch))
                p.drawEllipse(QPointF(x + 4, y + 7), 3.5, 3.5)
            p.setPen(QColor(INK_MUTED))
            p.drawText(QRectF(x + 14, y, column_width - 14, 14), Qt.AlignLeft | Qt.AlignVCenter, text)


class AcquisitionChart(_CachedChart):
    """What the surrogate would ask next: expected improvement along the same slice, in amber.

    An acquisition is a model's preference over unobserved points, not an
    observation — so it gets its own panel rather than a line on the response
    plot. Flat zero means the fitted model sees nothing worth exploring here.
    """

    MARGINS = (66, 24, 18, 34)
    _PLOT_HEIGHT = 150
    _NOTE_HEIGHT = 44  # a title and one line: no plot to draw, so no plot-sized void

    def __init__(self, parent=None):
        super().__init__(parent)
        self._slice: science.CaseSlice | None = None
        self.set_slice(None)

    @property
    def flat(self) -> bool:
        """No slice yet, or expected improvement zero everywhere on it: the panel shrinks to a note."""
        return self._slice is None or max(row.acq for row in self._slice.rows) <= 0.0

    def set_slice(self, sliced: science.CaseSlice | None) -> None:
        self._slice = sliced
        height = self._NOTE_HEIGHT if self.flat else self._PLOT_HEIGHT
        self.setMinimumHeight(height)
        self.setMaximumHeight(height if self.flat else 16_777_215)  # QWIDGETSIZE_MAX
        self.invalidate()

    def paint_static(self, p: QPainter) -> None:
        rect = self.plot_rect()
        p.setFont(_font(9.5, True))
        p.setPen(QColor(INK_PRIMARY))
        title = (f"Acquisition — expected improvement to minimise ({self._slice.model_label})"
                 if self._slice else "Acquisition — expected improvement")
        p.drawText(QRectF(8, 2, self.width() - 16, 16), Qt.AlignLeft | Qt.AlignVCenter, title)
        if self.flat:
            p.setFont(_font(9))
            p.setPen(QColor(INK_MUTED))
            note = ("Replay a case first" if self._slice is None else
                    "Flat: the fitted model sees nothing worth asking about on this slice (EI = 0 everywhere)")
            p.drawText(QRectF(8, 20, self.width() - 16, 18), Qt.AlignLeft | Qt.AlignVCenter, note)
            return
        sliced = self._slice
        scale = sliced.si_scale or 1.0
        xs = [row.x_si / scale for row in sliced.rows]
        acq = [row.acq for row in sliced.rows]
        hi_y = max(acq)
        p.setPen(QPen(QColor(HAIRLINE), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(rect)
        lo_x, hi_x = min(xs), max(xs)

        def px(x: float) -> float:
            return rect.left() + rect.width() * (x - lo_x) / ((hi_x - lo_x) or 1.0)

        def py(v: float) -> float:
            return rect.bottom() - rect.height() * v / (hi_y or 1.0)

        area = QPainterPath()
        area.moveTo(px(xs[0]), py(0.0))
        for x, v in zip(xs, acq):
            area.lineTo(px(x), py(v))
        area.lineTo(px(xs[-1]), py(0.0))
        area.closeSubpath()
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(_tint(_ACQ, 50)))
        p.drawPath(area)
        p.setPen(QPen(QColor(_ACQ), 1.6))
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(QPolygonF([QPointF(px(x), py(v)) for x, v in zip(xs, acq)]))
        p.setFont(_font(8.5))
        p.setPen(QColor(INK_MUTED))
        p.drawText(QRectF(0, py(hi_y) - 8, self.MARGINS[0] - 6, 16), Qt.AlignRight | Qt.AlignVCenter,
                   f"{hi_y:.3g}")
        for xv in nice_ticks(lo_x, hi_x, 5):
            p.setPen(QColor(INK_MUTED))
            p.drawText(QRectF(px(xv) - 34, rect.bottom() + 4, 68, 14), Qt.AlignCenter, f"{xv:.4g}")


# ----------------------------------------------------------------------------------------------- the panel

class _ReplayWorker(QObject):
    """Runs one case's replay off the UI thread; the result comes back by queued signal."""

    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        try:
            self.done.emit(self._fn())
        except Exception as exc:  # a failed replay is shown, not raised onto the event loop
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            QThread.currentThread().quit()  # ends the loop from inside it: a queued quit to the main
            # thread would sit in that queue while a closing window joins this one


class SciencePanel(QWidget):
    """The Science workspace page: four recorded cases, their record, and what a replay reproduces."""

    def __init__(self, record_path: Path | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("sciencePanel")
        self._records = science.case_records(science.load_record(record_path))
        self._thread: QThread | None = None
        self._worker: _ReplayWorker | None = None
        self._replayed: science.ReplayedCase | None = None
        self._auto = True
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 12)
        outer.setSpacing(8)

        bar = QHBoxLayout()
        bar.addWidget(_caption("Case"))
        self.case_combo = QComboBox()
        self.case_combo.addItems([f"{r.model_id} — {r.title}" for r in self._records])
        self.case_combo.setToolTip("One of the four E15-01 starter cases")
        self.case_combo.currentIndexChanged.connect(self._on_case)
        bar.addWidget(self.case_combo, 1)
        bar.addWidget(_caption("Input"))
        self.input_combo = QComboBox()
        self.input_combo.setToolTip("The input swept in the slice (the others are held at the window centre)")
        self.input_combo.currentIndexChanged.connect(self._on_slice_choice)
        bar.addWidget(self.input_combo)
        bar.addWidget(_caption("Model"))
        self.model_combo = QComboBox()
        self.model_combo.setToolTip("The recorded model refitted for the slice's prediction and acquisition")
        self.model_combo.currentIndexChanged.connect(self._on_slice_choice)
        bar.addWidget(self.model_combo)
        self.replay_button = QPushButton("Replay")
        self.replay_button.setObjectName("primaryAction")   # the page's one action
        self.replay_button.setToolTip("Re-run the recorded study with its recorded parameters and seed, and "
                                      "compare every reproduced number against the record")
        self.replay_button.clicked.connect(self._start_replay)
        bar.addWidget(self.replay_button)
        self.badge = StatusBadge("idle", "not replayed")
        self.badge.setMinimumWidth(190)
        bar.addWidget(self.badge)
        outer.addLayout(bar)

        self.meters = {name: MetricRow(name) for name in
                       ("Fidelity", "Output", "Seed", "Points", "Folds", "Train / Test", "Evals spent",
                        "Replay wall")}
        meters = QGridLayout()  # two rows of four, each label beside its value; spare width goes right
        meters.setHorizontalSpacing(32)
        meters.setVerticalSpacing(4)
        for i, meter in enumerate(self.meters.values()):
            meter.setMinimumWidth(180)
            meters.addWidget(meter, i // 4, i % 4)
        meters.setColumnStretch(4, 1)
        outer.addLayout(meters)
        self.digest_label = ElidedLabel()  # one line: both digests and a count; the differences on hover
        self.digest_label.setStyleSheet(f"color: {INK_MUTED};")
        outer.addWidget(self.digest_label)

        self.chart = ScienceChart()
        outer.addWidget(self.chart, 3)
        self.acq_chart = AcquisitionChart()
        outer.addWidget(self.acq_chart, 2)

        outer.addWidget(_header("Scorecard — from the record: cross-validation and held-out test (E15-03)"))
        self.score_table = data_table(("model", "CV RMSE", "CV R²", "test RMSE", "test R²", "cov. 95% (test)",
                                       "z std (test)", "fit (s)"))
        outer.addWidget(self.score_table)
        outer.addWidget(_header("Against the independent reference — surrogate and simulator named apart"))
        self.reference_table = data_table(("model", "surrogate mean", "surrogate σ", "simulator", "reference",
                                           "surrogate − reference", "tolerance", "within"))
        outer.addWidget(self.reference_table)
        outer.addWidget(_muted(
            "Tables show the committed experiment record as stored. Points, the solid truth curve and the "
            "acquisition come from evaluations the replay itself spent; the dashed green line and its shaded "
            "band are the surrogate model's prediction and uncertainty — never the simulator's answer."))
        self._on_case(0)

    # --------------------------------------------------------------------------------------------- wiring
    def showEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().showEvent(event)
        if self._auto and self.isVisible():
            self._auto = False
            self._start_replay()

    def shutdown(self) -> None:
        """Wait for a running replay (window close); a study's CV run is not interruptible."""
        thread = self._thread
        if thread is not None:
            deadline = time.monotonic() + 120.0  # every recorded study replays well inside this
            while not thread.isFinished() and time.monotonic() < deadline:
                thread.wait(500)

    @property
    def record(self) -> science.CaseRecord:
        return self._records[self.case_combo.currentIndex()]

    def _on_case(self, _index: int) -> None:
        record = self.record
        for combo, items in ((self.input_combo, list(record.input_names)),
                             (self.model_combo, [row.model for row in record.scorecard()])):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            combo.blockSignals(False)
        self._replayed = None
        self.chart.set_view(None, None)
        self.acq_chart.set_slice(None)
        self._fill_tables(record)
        self._fill_meters(record)
        self.badge.set_state("idle", "not replayed")
        self._show_digest("")
        if not self._auto:  # before the first show, showEvent starts it: a hidden tab spends nothing
            self._start_replay()

    def _on_slice_choice(self, _index: int) -> None:
        if self._replayed is not None:
            self._show_slice()

    # --------------------------------------------------------------------------------------------- replay
    def _start_replay(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        self.badge.set_state("loading", "replaying")
        self.replay_button.setEnabled(False)
        self.case_combo.setEnabled(False)  # the running replay belongs to the case that started it
        record = self.record
        thread, worker = QThread(self), _ReplayWorker(lambda: (record, science.replay(record)))
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.done.connect(self._on_replayed)
        worker.failed.connect(self._on_replay_failed)
        self._thread, self._worker = thread, worker
        thread.start()

    def _on_replayed(self, pair: tuple) -> None:
        record, replayed = pair
        self._thread = None
        self.replay_button.setEnabled(True)
        self.case_combo.setEnabled(True)
        if record is not self.record:  # the user moved on while it ran; the newer view wins
            return
        self._replayed = replayed
        self.badge.set_state("verified" if replayed.matches_record else "warning",
                             "reproduced record" if replayed.matches_record else "record differs")
        digests = f"record {replayed.record_digest[:22]}… · replay {replayed.digest[:22]}…"
        if replayed.matches_record:
            self._show_digest(f"{digests} · identical",
                              f"record {replayed.record_digest}\nreplay {replayed.digest}")
        else:
            paths = replayed.mismatch_paths
            first = paths[0].split(": record ")[0] if paths else "—"
            shown = list(paths[:12]) + ([f"… and {len(paths) - 12} more"] if len(paths) > 12 else [])
            self._show_digest(f"{digests} · {len(paths)} difference{'s' * (len(paths) != 1)}, first {first}"
                              " (hover for the values)",
                              f"record {replayed.record_digest}\nreplay {replayed.digest}\n\n" + "\n".join(shown))
        self.meters["Train / Test"].set_value(f"{replayed.train_count} / {replayed.test_count}")
        self.meters["Replay wall"].set_value(f"{replayed.wall_time_s:.2f}", "s")
        self._show_slice()

    def _on_replay_failed(self, message: str) -> None:
        self._thread = None
        self.replay_button.setEnabled(True)
        self.case_combo.setEnabled(True)
        self.badge.set_state("failed", "replay failed")
        self._show_digest(message.splitlines()[0] if message else "", message)

    def _show_slice(self) -> None:
        if self._replayed is None:
            return
        sliced = science.slice_view(self._replayed, input_name=self.input_combo.currentText(),
                                    model_index=max(0, self.model_combo.currentIndex()))
        self.chart.set_view(self._replayed, sliced)
        self.acq_chart.set_slice(sliced)

    # --------------------------------------------------------------------------------------------- fills
    def _show_digest(self, line: str, detail: str = "") -> None:
        self.digest_label.setText(line)
        self.digest_label.setToolTip(detail)

    def _fill_meters(self, record: science.CaseRecord) -> None:
        params, source = record.params, record.source
        self.meters["Fidelity"].set_value(record.fidelity)
        self.meters["Output"].set_value(record.output, record.unit)
        self.meters["Seed"].set_value(str(params.seed))
        self.meters["Points"].set_value(str(params.n))
        self.meters["Folds"].set_value(str(params.folds))
        self.meters["Train / Test"].set_value("—")
        self.meters["Evals spent"].set_value(str(source.get("evaluations", "—")))
        self.meters["Replay wall"].set_value("—")

    def _fill_tables(self, record: science.CaseRecord) -> None:
        fill_table(self.score_table, [
            [row.model, f"fit failed: {row.failure}"] + ["—"] * 6 if row.failure is not None else
            [row.model, _fmt(row.cv_rmse), _fmt(row.cv_r2), _fmt(row.test_rmse), _fmt(row.test_r2),
             _fmt(row.coverage_95), _fmt(row.z_std), _fmt(row.fit_seconds)]
            for row in record.scorecard()])
        refs = record.reference_rows()
        fill_table(self.reference_table, [
            [row.model, "not comparable"] + ["—"] * 6 if row.reference is None else
            [row.model, _fmt(row.surrogate_mean), _fmt(row.surrogate_std), _fmt(row.simulator),
             _fmt(row.reference), _fmt(row.difference), _fmt(row.tolerance),
             "—" if row.passed is None else ("yes" if row.passed else "no")]
            for row in refs])
        for i, row in enumerate(refs):
            if row.reference is not None and row.passed is not None:
                self.reference_table.item(i, 7).setForeground(QColor(SUCCESS if row.passed else WARNING))
        _fit_rows(self.score_table)
        _fit_rows(self.reference_table)
