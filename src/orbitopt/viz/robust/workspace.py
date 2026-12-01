"""The Robust Optimization Studio page: configure, run, inspect and compare deterministic-vs-robust pairs (E16-09).

Left, the run config: the problem, which parameters are uncertain and how
they are distributed, the risk criterion and the run knobs. Centre, the
experiment history and its panels — output histograms and CDFs with VaR/CVaR,
the nominal-vs-robust Pareto pair, the worst-case scenarios the solver
recorded, per-axis sensitivity, and the verification badges, every panel
rendered from the stored artifacts via :mod:`orbitopt.viz.robust.analysis`.

Runs go on a QThread with the worker pattern of ``viz.compute`` so the page
stays responsive; the Qt-free core in :mod:`orbitopt.viz.robust.studio` does
all solving, sealing and grading, and refuses anything a merged solver cannot
score before it writes anything.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from orbitopt.viz.charts import _CachedChart, _font, nice_ticks
from orbitopt.viz.theme import HAIRLINE, INK_MUTED, INK_PRIMARY, INK_SECONDARY, PANEL_RAISED

_DET = QColor(INK_MUTED)
_ROB = QColor(INK_PRIMARY)
_GRID = QColor(HAIRLINE)


class _Worker(QObject):
    """Runs one studio call off the UI thread; the core owns all logic."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, call):
        super().__init__()
        self._call = call

    def run(self):
        try:
            self.finished.emit(self._call())
        except Exception as exc:  # the core reports refusals as messages, not codes
            self.failed.emit(f"{type(exc).__name__}: {exc}")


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


class RobustWorkspace(QWidget):
    """The Robust Studio page: config on the left, history and panels on the right."""

    def __init__(self, settings=None, parent=None, root=None):
        super().__init__(parent)
        self._settings = settings
        self._root = Path(root) if root is not None else Path(
            str((settings.value("robust/root") if settings else None)
                or (Path.home() / "orbitopt" / "robust-experiments")))
        self._problem_doc: dict[str, Any] | None = None
        self._thread: QThread | None = None
        self._worker: _Worker | None = None
        self._view: dict[str, Any] | None = None
        self._build()
        self._refresh_history()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Horizontal)
        outer.addWidget(splitter)
        splitter.addWidget(self._build_config())
        splitter.addWidget(self._build_center())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([330, 900])

    def _build_config(self) -> QWidget:
        box = QGroupBox("Run configuration")
        form = QFormLayout(box)
        form.addRow("Experiment folder", self._folder_row())
        self.problem_button = QPushButton("Load problem (.json)…")
        self.problem_button.clicked.connect(self._load_problem)
        self.problem_label = QLabel("no problem loaded")
        self.problem_label.setWordWrap(True)
        self.problem_label.setStyleSheet(f"color: {INK_MUTED}")
        form.addRow(self.problem_button, self.problem_label)
        self.parameters = QTableWidget(0, 4)
        self.parameters.setHorizontalHeaderLabels(["uncertain", "law", "lower", "upper"])
        self.parameters.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.parameters.verticalHeader().setVisible(False)
        self.parameters.setMinimumHeight(140)
        form.addRow("Parameters", self.parameters)
        self.criterion = QComboBox()
        for key in _criteria_keys():
            self.criterion.addItem(_criteria_keys()[key]["label"], key)
        self.criterion.currentIndexChanged.connect(self._on_criterion)
        form.addRow("Risk criterion", self.criterion)
        self.alpha = QDoubleSpinBox()
        self.alpha.setRange(0.5, 0.999)
        self.alpha.setSingleStep(0.05)
        self.alpha.setValue(0.9)
        form.addRow("Risk level (alpha)", self.alpha)
        self.name = QLineEdit("robust experiment")
        form.addRow("Name", self.name)
        self.samples = QSpinBox()
        self.samples.setRange(32, 8192)
        self.samples.setValue(384)
        form.addRow("Validation samples", self.samples)
        self.budget = QSpinBox()
        self.budget.setRange(200, 2000000)
        self.budget.setValue(20000)
        form.addRow("Solver budget", self.budget)
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        form.addRow("Seed", self.seed)
        self.run_button = QPushButton("Run the pair")
        self.run_button.clicked.connect(self._run)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"color: {INK_SECONDARY}")
        form.addRow(self.run_button)
        form.addRow(self.status)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(box)
        scroll.setMinimumWidth(300)
        return scroll

    def _folder_row(self) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.folder_label = QLabel(str(self._root))
        self.folder_label.setStyleSheet(f"color: {INK_MUTED}")
        button = QPushButton("Choose…")
        button.clicked.connect(self._choose_folder)
        layout.addWidget(self.folder_label, 1)
        layout.addWidget(button)
        return row

    def _build_center(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        toolbar = QHBoxLayout()
        for label, slot in (("Reload history", self._refresh_history), ("Replay", self._replay),
                            ("Export…", self._export), ("Import…", self._import)):
            button = QPushButton(label)
            button.clicked.connect(slot)
            toolbar.addWidget(button)
        toolbar.addStretch(1)
        layout.addLayout(toolbar)
        self.history = QListWidget()
        self.history.setMaximumHeight(110)
        self.history.currentItemChanged.connect(lambda *_a: self._show_selected())
        layout.addWidget(self.history)
        self.tabs = QTabWidget()
        distributions = QWidget()
        distribution_layout = QHBoxLayout(distributions)
        charts = QSplitter(Qt.Horizontal)
        self.histogram = _HistogramChart()
        self.cdf = _CdfChart()
        charts.addWidget(self.histogram)
        charts.addWidget(self.cdf)
        distribution_layout.addWidget(charts, 3)
        self.table_tails = self._make_table(["metric", "deterministic", "robust", "delta"])
        distribution_layout.addWidget(self.table_tails, 1)
        self.tabs.addTab(distributions, "Distributions")
        self.pareto = _ParetoChart()
        self.tabs.addTab(self.pareto, "Pareto")
        self.table_worst = self._make_table(["item", "axis", "worst", "nominal", "deviation"])
        self.tabs.addTab(self.table_worst, "Worst cases")
        sensitivity_page = QWidget()
        sensitivity_layout = QVBoxLayout(sensitivity_page)
        self.table_sensitivity = self._make_table(["axis", "score"])
        self.sensitivity_note = QLabel("")
        self.sensitivity_note.setWordWrap(True)
        self.sensitivity_note.setStyleSheet(f"color: {INK_MUTED}")
        sensitivity_layout.addWidget(self.table_sensitivity, 1)
        sensitivity_layout.addWidget(self.sensitivity_note)
        self.tabs.addTab(sensitivity_page, "Sensitivity")
        self.table_badges = self._make_table(["run", "verdict", "manifest digest", "note"])
        self.tabs.addTab(self.table_badges, "Verification")
        layout.addWidget(self.tabs, 1)
        return panel

    def _make_table(self, columns: list[str]) -> QTableWidget:
        table = QTableWidget(0, len(columns))
        table.setHorizontalHeaderLabels(columns)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        return table

    # ------------------------------------------------------------------ config
    def _choose_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Experiment folder", str(self._root))
        if chosen:
            self._root = Path(chosen)
            self.folder_label.setText(str(self._root))
            if self._settings is not None:
                self._settings.setValue("robust/root", str(self._root))
            self._refresh_history()

    def _load_problem(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(self, "Problem document", str(Path.home()),
                                                    "Problem JSON (*.json);;All files (*)")
        if not path:
            return
        try:
            document = json.loads(Path(path).read_text())
            self.set_problem(document, fallback_label=Path(path).name)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Problem", f"cannot read the problem: {exc}")

    def set_problem(self, document: dict[str, Any], fallback_label: str = "loaded problem") -> None:
        """Accept a plain problem document (or a wrapped one), fill the parameter table, and make it
        the document the next run is built from. Tests drive this directly; the button feeds it."""
        problem = document["problem"] if "problem" in document else document
        if "variables" not in problem:
            raise ValueError("no variables in this problem document")
        self._problem_doc = problem
        self.problem_label.setText(problem.get("title", fallback_label))
        self._fill_parameters([(p.get("name", "?"), float(p.get("value", 0.0)))
                               for p in problem.get("parameters", [])])

    def _fill_parameters(self, parameters: list[tuple[str, float]]) -> None:
        from orbitopt.viz.robust.config import LAWS, default_distribution

        self.parameters.setRowCount(len(parameters))
        for row, (name, value) in enumerate(parameters):
            check = QCheckBox(name)
            check.setChecked(True)
            self.parameters.setCellWidget(row, 0, check)
            law = QComboBox()
            law.addItems(list(LAWS))
            law.setCurrentText("uniform")
            self.parameters.setCellWidget(row, 1, law)
            defaults = default_distribution(value)
            self.parameters.setCellWidget(row, 2, QLineEdit(f"{defaults['lower']:.6g}"))
            self.parameters.setCellWidget(row, 3, QLineEdit(f"{defaults['upper']:.6g}"))

    def _on_criterion(self, _index: int) -> None:
        from orbitopt.viz.robust.config import RISK_CRITERIA

        status = RISK_CRITERIA[self.criterion.currentData()]["status"]
        self.criterion.setToolTip("" if status == "available" else status)

    def _spec(self) -> dict[str, Any]:
        uncertain = []
        for row in range(self.parameters.rowCount()):
            check = self.parameters.cellWidget(row, 0)
            if not check.isChecked():
                continue
            try:
                lower = float(self.parameters.cellWidget(row, 2).text())
                upper = float(self.parameters.cellWidget(row, 3).text())
            except ValueError as exc:
                raise ValueError(f"{check.text()}: distribution bounds must be numbers") from exc
            uncertain.append({"name": check.text(),
                              "distribution": {"kind": self.parameters.cellWidget(row, 1).currentText(),
                                               "lower": lower, "upper": upper}})
        return {"criterion": self.criterion.currentData(), "uncertain": uncertain,
                "alpha": self.alpha.value()}

    # ------------------------------------------------------------------ runs
    def _run(self) -> None:
        if self._problem_doc is None:
            self.status.setText("load a problem document first")
            return
        if self._thread is not None:
            self.status.setText("a run is already in flight")
            return
        try:
            spec = self._spec()
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        if not spec["uncertain"]:
            self.status.setText("tick at least one uncertain parameter")
            return
        self.run_button.setEnabled(False)
        self.status.setText("solving, validating and sealing…")
        from orbitopt.viz.robust.studio import run_experiment

        self._start(lambda: run_experiment(self._root, self.name.text(), self._problem_doc, spec,
                                           samples=self.samples.value(), budget=self.budget.value(),
                                           seed=self.seed.value()),
                    self._after_run, self._after_failure)

    def _after_run(self, view: dict[str, Any]) -> None:
        self.run_button.setEnabled(True)
        self.status.setText(f"sealed {view['directory']}")
        self._refresh_history(select=view["directory"])

    def _after_failure(self, message: str) -> None:
        self.run_button.setEnabled(True)
        self.status.setText(message)

    def _replay(self) -> None:
        view = self._view
        if view is None:
            self.status.setText("select an experiment first")
            return
        from orbitopt.viz.robust.studio import replay_experiment

        self.status.setText("replaying…")
        self._start(lambda: replay_experiment(view["directory"]), self._after_replay, self._after_failure)

    def _after_replay(self, report: dict[str, Any]) -> None:
        if report.get("consistent"):
            self.status.setText("replay reproduced both stored answers")
        else:
            self.status.setText(f"replay differs from the stored answers: {report.get('sides')}")

    def _export(self) -> None:
        view = self._view
        if view is None:
            return
        from orbitopt.viz.robust.studio import export_experiment

        chosen = QFileDialog.getExistingDirectory(self, "Export to (a subfolder is created)")
        if chosen:
            try:
                target = export_experiment(view["directory"], Path(chosen))
                self.status.setText(f"exported to {target}")
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Export", str(exc))

    def _import(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Import a sealed experiment or run folder")
        if not chosen:
            return
        from orbitopt.viz.robust.studio import import_experiment, import_sealed_run

        source = Path(chosen)
        call = (lambda: import_experiment(source, self._root)) if (source / "robust.json").exists() \
            else (lambda: import_sealed_run(source, self._root))
        self._start(call, self._after_import, self._after_failure)

    def _after_import(self, outcome: dict[str, Any]) -> None:
        self.status.setText(f"imported {outcome['name']} (verdict {outcome['verdict']})")
        self._refresh_history(select=outcome["directory"])

    def _start(self, call, done, fail) -> None:
        if self._thread is not None:  # replacing it would destroy a running QThread and abort the process
            self.status.setText("a run is already in flight")
            return
        self._thread = QThread()
        self._worker = _Worker(call)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(done)
        self._worker.failed.connect(fail)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._forget_thread)
        self._thread.start()

    def _forget_thread(self) -> None:
        self._thread = None
        self._worker = None

    # ------------------------------------------------------------------ history
    def _refresh_history(self, select: str | None = None) -> None:
        self.history.blockSignals(True)
        self.history.clear()
        selected = None
        if self._root.exists():
            for directory in sorted(self._root.iterdir()):
                if (directory / "robust.json").exists():
                    item = QListWidgetItem(directory.name)
                    item.setData(Qt.UserRole, str(directory))
                    self.history.addItem(item)
                    if select and str(directory) == str(Path(select)):
                        selected = item
        self.history.blockSignals(False)
        if selected is not None:
            self.history.setCurrentItem(selected)
        else:
            self._show_selected()

    def _show_selected(self) -> None:
        item = self.history.currentItem()
        self._view = None
        if item is None:
            return
        from orbitopt.viz.robust.studio import load_experiment

        try:
            view = load_experiment(item.data(Qt.UserRole))
        except (OSError, ValueError) as exc:
            self.status.setText(f"cannot open this experiment: {exc}")
            return
        self._view = view
        self._render(view)

    def _render(self, view: dict[str, Any]) -> None:
        from orbitopt.viz.robust import analysis

        validation = view.get("validation") or {}
        designs = validation.get("designs") or {}
        objective = view.get("objective", "objective")
        det = analysis.tail_summary((designs.get("deterministic") or {}).get("values") or [])
        rob = analysis.tail_summary((designs.get("robust") or {}).get("values") or [])
        self.histogram.set_data(det, rob, objective)
        self.cdf.set_data(det, rob, objective)
        compare = analysis.compare_summaries(det, rob)
        tails = []
        if compare.get("available"):
            tails = [[key, _fmt(compare[key]["deterministic"]), _fmt(compare[key]["robust"]),
                      _fmt(compare[key]["delta"], True)] for key in ("mean", "sd", "var", "cvar")]
            tails.append(["count", str(det.get("count", 0)), str(rob.get("count", 0)), ""])
        self._fill_table(self.table_tails, tails)
        pair = analysis.pareto_points(view)
        self.pareto.set_data(pair["points"], pair["sense"])
        worst = analysis.worst_case_rows(view.get("robust") or {}, view.get("nominals") or {})
        self._fill_table(self.table_worst,
                         [[row["item"], row["axis"], _fmt(row["worst"]),
                           "" if row["nominal"] is None else _fmt(row["nominal"]),
                           "" if row["deviation"] is None else _fmt(row["deviation"], True)]
                          for row in worst])
        sensitivity = analysis.sensitivity_rows(validation)
        self._fill_table(self.table_sensitivity, [[row["axis"], _fmt(row["score"], True)]
                                                  for row in sensitivity["rows"]])
        self.sensitivity_note.setText(f"{sensitivity['method']}: {sensitivity['note']}")
        self._fill_table(self.table_badges,
                         [[b["run"], b["verdict"].upper(), b["digest"], b["note"]]
                          for b in analysis.verification_badges(view)])

    def _fill_table(self, table: QTableWidget, rows: list[list[str]]) -> None:
        table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                table.setItem(r, c, QTableWidgetItem(text))

    def shutdown(self) -> None:
        """Stop the page's worker before the window closes."""
        if self._thread is not None:
            self._thread.requestInterruption()
            self._thread.quit()
            self._thread.wait(5000)


def _fmt(value: Any, signed: bool = False) -> str:
    if value is None:
        return ""
    return f"{value:+.6g}" if signed else f"{value:.6g}"


def _criteria_keys() -> dict[str, dict[str, str]]:
    from orbitopt.viz.robust.config import RISK_CRITERIA

    return {key: value for key, value in RISK_CRITERIA.items()}
