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

import html
import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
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
    QStackedWidget,
    QTableWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from orbitopt.viz.charts import _CachedChart, _font, nice_ticks
from orbitopt.viz.theme import (BG_VOID, HAIRLINE, INK_MUTED, INK_PRIMARY, INK_SECONDARY, PANEL, PANEL_RAISED,
                                WORKSPACE_QSS)
from orbitopt.viz.ui_kit import ElidedLabel, data_table, fill_table, mark_next_step

_DET = QColor(INK_MUTED)
_ROB = QColor(INK_PRIMARY)
_GRID = QColor(HAIRLINE)
_QSS = WORKSPACE_QSS + f"""
#robustWorkspace, #robustColumn {{ background: {BG_VOID}; }}
QListWidget#robustHistory {{ background: {PANEL}; border: 1px solid {HAIRLINE}; }}
"""
EXAMPLE = "two-supplier-sourcing.json"
"""The bundled example in ``orbitopt/data/robust``: a wrapped uncertain IR 1.0 document."""
_NO_PROBLEM = "No problem loaded. Load the example, or a problem document of your own, to set up and run the pair."
_NO_HISTORY = ("No experiments in this folder yet.\n\n"
               "Click Load example on the left, then Run the pair.\n"
               "Or load a problem of your own, or import a sealed experiment.")
_NO_SELECTION = "Select an experiment above to see its distributions, Pareto pair, worst cases and verification."


def _header(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("sectionHeader")
    return label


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
    """The Robust Studio page: config on the left, history and panels on the right.

    Three facts drive every enabled and empty state, in :meth:`_sync`: is a
    problem loaded, is a worker running, is an experiment open. Run needs a
    problem and no worker; Replay and Export need an experiment and no worker;
    the panels show only for an open experiment, an empty-state note otherwise.
    """

    def __init__(self, settings=None, parent=None, root=None):
        super().__init__(parent)
        self.setObjectName("robustWorkspace")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(_QSS)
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
        splitter.setObjectName("mainSplitter")
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter)
        splitter.addWidget(self._build_config())
        splitter.addWidget(self._build_center())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([400, 900])

    def _build_config(self) -> QWidget:
        """Top to bottom in the order a first run takes: the problem, what is uncertain, the risk, Run.
        The knobs a first run leaves alone (samples, budget, seed, folder) fold away under Advanced."""
        column = QWidget()
        column.setObjectName("robustColumn")
        col = QVBoxLayout(column)
        col.setContentsMargins(12, 4, 12, 12)
        col.setSpacing(8)
        col.addWidget(_header("Problem"))
        problem_row = QHBoxLayout()
        self.example_button = QPushButton("Load example")
        self.example_button.setToolTip("Two suppliers, uncertain prices: a small problem that runs in about a second")
        self.example_button.clicked.connect(self.load_example)
        self.problem_button = QPushButton("Load problem (.json)…")
        self.problem_button.clicked.connect(self._load_problem)
        problem_row.addWidget(self.example_button)
        problem_row.addWidget(self.problem_button)
        problem_row.addStretch(1)
        col.addLayout(problem_row)
        self.problem_label = QLabel(_NO_PROBLEM)
        self.problem_label.setTextFormat(Qt.RichText)
        self.problem_label.setWordWrap(True)
        self.problem_label.setStyleSheet(f"color: {INK_MUTED}")
        col.addWidget(self.problem_label)

        col.addWidget(_header("Uncertain parameters"))
        self.parameters = QTableWidget(0, 4)
        self.parameters.setHorizontalHeaderLabels(["uncertain", "law", "lower", "upper"])
        header = self.parameters.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for column_index, width in ((1, 124), (2, 64), (3, 64)):  # cell widgets: content sizing cannot see them
            header.setSectionResizeMode(column_index, QHeaderView.Fixed)
            header.resizeSection(column_index, width)
        header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.parameters.verticalHeader().setVisible(False)
        self.parameters.setMinimumHeight(140)
        col.addWidget(self.parameters)

        form = QFormLayout()  # one form, so every field starts at one x; the section headers span it
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        col.addLayout(form)
        form.addRow(_header("Risk"))
        self.criterion = QComboBox()
        for key, info in _criteria_keys().items():
            self.criterion.addItem(info["label"], key)
        self.criterion.currentIndexChanged.connect(self._on_criterion)
        form.addRow("Criterion", self.criterion)
        self.alpha = QDoubleSpinBox()
        self.alpha.setRange(0.5, 0.999)
        self.alpha.setSingleStep(0.05)
        self.alpha.setValue(0.9)
        self.alpha.setToolTip("CVaR: the tail level averaged over. Chance constraints: the probability each "
                              "constraint that reads an uncertain parameter must hold.")
        form.addRow("Level (alpha)", self.alpha)
        self.risk_aversion = QDoubleSpinBox()
        self.risk_aversion.setDecimals(3)
        self.risk_aversion.setRange(0.001, 1000.0)   # the IR needs it above 0
        self.risk_aversion.setSingleStep(0.1)
        self.risk_aversion.setValue(1.0)
        self.risk_aversion.setToolTip("Mean-variance: minimise mean + risk aversion x variance")
        form.addRow("Risk aversion", self.risk_aversion)
        self._form = form
        form.addRow(_header("Run"))
        self.name = QLineEdit("robust experiment")
        form.addRow("Name", self.name)
        self.run_button = QPushButton("Run the pair")
        self.run_button.clicked.connect(self._run)
        form.addRow(self.run_button)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"color: {INK_SECONDARY}")
        form.addRow(self.status)
        self.advanced_button = QPushButton("Show advanced")
        self.advanced_button.setCheckable(True)
        self.advanced_button.setToolTip("Validation samples, solver budget, seed and the experiment folder")
        form.addRow(self.advanced_button, QWidget())   # label column: the button keeps its own width
        self.samples = QSpinBox()
        self.samples.setRange(32, 8192)
        self.samples.setValue(384)
        form.addRow("Validation samples", self.samples)
        self.budget = QSpinBox()
        self.budget.setRange(200, 2000000)
        self.budget.setValue(200000)
        form.addRow("Solver budget", self.budget)
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        form.addRow("Seed", self.seed)
        folder = self._folder_row()
        form.addRow("Experiment folder", folder)
        advanced = (self.samples, self.budget, self.seed, folder)

        def show_advanced(on: bool) -> None:
            self.advanced_button.setText("Hide advanced" if on else "Show advanced")
            for widget in advanced:
                form.setRowVisible(widget, on)

        self.advanced_button.toggled.connect(show_advanced)
        show_advanced(False)
        self._on_criterion(0)
        col.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(column)
        scroll.setMinimumWidth(340)
        return scroll

    def _folder_row(self) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.folder_label = ElidedLabel(mode=Qt.ElideMiddle)  # the folder's own name stays in view
        self.folder_label.setStyleSheet(f"color: {INK_MUTED}")
        self._show_folder()
        button = QPushButton("Choose…")
        button.clicked.connect(self._choose_folder)
        layout.addWidget(self.folder_label, 1)
        layout.addWidget(button)
        return row

    def show_directory(self, directory: str | Path) -> None:
        """Show the saved result in ``directory``, among those beside it."""
        self._root = Path(directory).parent
        self._show_folder()
        self._refresh_history(select=str(directory))

    def _show_folder(self) -> None:
        self.folder_label.setText(str(self._root))
        self.folder_label.setToolTip(str(self._root))

    def _build_center(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 4, 12, 12)
        toolbar = QHBoxLayout()
        toolbar.addWidget(_header("Experiments"))
        toolbar.addStretch(1)
        self.reload_button, self.replay_button, self.export_button, self.import_button = (
            self._tool(label, tip, slot, toolbar) for label, tip, slot in (
                ("Reload history", "List the sealed experiments in the experiment folder again",
                 self._refresh_history),
                ("Replay", "Re-derive both stored answers of the open experiment", self._replay),
                ("Export…", "Copy the open experiment to a folder", self._export),
                ("Import…", "Bring a sealed experiment or run folder into the experiment folder", self._import)))
        layout.addLayout(toolbar)
        self.history = QListWidget()
        self.history.setObjectName("robustHistory")
        self.history.currentItemChanged.connect(lambda *_a: self._show_selected())
        layout.addWidget(self.history)
        self.tabs = QTabWidget()
        distributions = QWidget()
        distribution_layout = QHBoxLayout(distributions)
        charts = QSplitter(Qt.Horizontal)
        charts.setObjectName("mainSplitter")
        self.histogram = _HistogramChart()
        self.cdf = _CdfChart()
        charts.addWidget(self.histogram)
        charts.addWidget(self.cdf)
        distribution_layout.addWidget(charts, 3)
        self.table_tails = data_table(["metric", "deterministic", "robust", "delta"])
        distribution_layout.addWidget(self.table_tails, 1)
        self.tabs.addTab(distributions, "Distributions")
        self.pareto = _ParetoChart()
        self.tabs.addTab(self.pareto, "Pareto")
        self.table_worst = data_table(["item", "axis", "worst", "nominal", "deviation"])
        self.tabs.addTab(self.table_worst, "Worst cases")
        sensitivity_page = QWidget()
        sensitivity_layout = QVBoxLayout(sensitivity_page)
        self.table_sensitivity = data_table(["axis", "score"])
        self.sensitivity_note = QLabel("")
        self.sensitivity_note.setWordWrap(True)
        self.sensitivity_note.setStyleSheet(f"color: {INK_MUTED}")
        sensitivity_layout.addWidget(self.table_sensitivity, 1)
        sensitivity_layout.addWidget(self.sensitivity_note)
        self.tabs.addTab(sensitivity_page, "Sensitivity")
        self.table_badges = data_table(["run", "verdict", "manifest digest", "note"])
        self.tabs.addTab(self.table_badges, "Verification")
        self.empty_state = QLabel(_NO_HISTORY)
        self.empty_state.setObjectName("emptyState")
        self.empty_state.setAlignment(Qt.AlignCenter)
        self.empty_state.setWordWrap(True)
        self.results = QStackedWidget()  # the empty-state note, or the open experiment's panels
        self.results.addWidget(self.empty_state)
        self.results.addWidget(self.tabs)
        layout.addWidget(self.results, 1)
        return panel

    @staticmethod
    def _tool(label: str, tip: str, slot, toolbar: QHBoxLayout) -> QPushButton:
        button = QPushButton(label)
        button.setToolTip(tip)
        button.clicked.connect(slot)
        toolbar.addWidget(button)
        return button

    def _sync(self) -> None:
        """Every enabled and empty state, from the three facts the class docstring names."""
        busy = self._thread is not None
        has_problem = self._problem_doc is not None
        has_view = self._view is not None
        self.run_button.setEnabled(has_problem and not busy)
        self.run_button.setToolTip("" if has_problem else _NO_PROBLEM)
        mark_next_step((self.example_button, self.run_button), self.run_button if has_problem else self.example_button)
        self.parameters.setEnabled(has_problem)
        for button in (self.replay_button, self.export_button):
            button.setEnabled(has_view and not busy)
        for button in (self.reload_button, self.import_button):
            button.setEnabled(not busy)
        count = self.history.count()
        self.history.setVisible(count > 0)
        if count:  # as tall as its rows, up to four; a scroll bar past that
            self.history.setFixedHeight(min(count, 4) * self.history.sizeHintForRow(0)
                                        + 2 * self.history.frameWidth() + 4)
        self.empty_state.setText(_NO_SELECTION if self.history.count() else _NO_HISTORY)
        self.results.setCurrentWidget(self.tabs if has_view else self.empty_state)

    # ------------------------------------------------------------------ config
    def _choose_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Experiment folder", str(self._root))
        if chosen:
            self._root = Path(chosen)
            self._show_folder()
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

    def load_example(self) -> None:
        """Load the bundled example (two suppliers, uncertain prices): ready to run, no file dialog."""
        from importlib import resources

        text = resources.files("orbitopt").joinpath("data", "robust", EXAMPLE).read_text(encoding="utf-8")
        self.set_problem(json.loads(text), fallback_label=EXAMPLE)
        self.name.setText("two-supplier sourcing")

    def set_problem(self, document: dict[str, Any], fallback_label: str = "loaded problem") -> None:
        """Accept a plain problem document (or a wrapped one), fill the parameter table, and make it
        the document the next run is built from. A wrapped document's uncertainty section picks the
        uncertain parameters, their uniform bounds and the criterion; a plain one gets the defaults.
        Tests drive this directly; the buttons feed it."""
        problem = document["problem"] if "problem" in document else document
        if "variables" not in problem:
            raise ValueError("no variables in this problem document")
        uncertainty = document.get("uncertainty") if "problem" in document else None
        self._problem_doc = problem
        title = problem.get("title") or fallback_label
        description = problem.get("description", "")
        self.problem_label.setText(f"<b style='color:{INK_PRIMARY}'>{html.escape(title)}</b>"
                                   + (f"<br>{html.escape(description)}" if description else ""))
        laws = {p["name"]: p.get("distribution") or {} for p in uncertainty.get("parameters", [])} \
            if uncertainty else None
        self._fill_parameters([(p.get("name", "?"), float(p.get("value", 0.0)))
                               for p in problem.get("parameters", [])], laws)
        scored = next(iter((uncertainty or {}).get("objective_operators") or []), {})
        criterion = next((key for key, c in _criteria_keys().items() if c["operator"] == scored.get("operator")),
                         None)
        if criterion is not None:
            self.criterion.setCurrentIndex(self.criterion.findData(criterion))
        for field, box in (("alpha", self.alpha), ("risk_aversion", self.risk_aversion)):
            if scored.get(field) is not None:
                box.setValue(float(scored[field]))
        self._sync()

    def _fill_parameters(self, parameters: list[tuple[str, float]],
                         laws: dict[str, dict[str, Any]] | None = None) -> None:
        """One row per parameter; with ``laws`` (a wrapped document's), only those are ticked, at their bounds."""
        from orbitopt.viz.robust.config import LAWS, default_distribution

        self.parameters.setRowCount(len(parameters))
        for row, (name, value) in enumerate(parameters):
            check = QCheckBox(name)
            check.setChecked(laws is None or name in laws)
            self.parameters.setCellWidget(row, 0, check)
            law = QComboBox()
            law.addItems(list(LAWS))
            law.setCurrentText("uniform")
            self.parameters.setCellWidget(row, 1, law)
            given = (laws or {}).get(name, {})
            bounds = given if given.get("kind") == "uniform" else default_distribution(value)
            self.parameters.setCellWidget(row, 2, QLineEdit(f"{float(bounds['lower']):.6g}"))
            self.parameters.setCellWidget(row, 3, QLineEdit(f"{float(bounds['upper']):.6g}"))

    def _on_criterion(self, _index: int) -> None:
        key = self.criterion.currentData()
        self.alpha.setEnabled(key in ("cvar", "chance"))   # the level lands on these only (config._levels)
        self._form.setRowVisible(self.risk_aversion, key == "mean-variance")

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
                "alpha": self.alpha.value(), "risk_aversion": self.risk_aversion.value()}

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
        self.status.setText("solving, validating and sealing…")
        from orbitopt.viz.robust.studio import run_experiment

        self._start(lambda: run_experiment(self._root, self.name.text(), self._problem_doc, spec,
                                           samples=self.samples.value(), budget=self.budget.value(),
                                           seed=self.seed.value()),
                    self._after_run, self._after_failure)

    def _after_run(self, view: dict[str, Any]) -> None:
        self.status.setText(f"sealed {view['directory']}")
        self._refresh_history(select=view["directory"])

    def _after_failure(self, message: str) -> None:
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
        self._sync()

    def _forget_thread(self) -> None:
        self._thread = None
        self._worker = None
        self._sync()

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
        if item is not None:
            from orbitopt.viz.robust.studio import load_experiment

            try:
                self._view = load_experiment(item.data(Qt.UserRole))
            except (OSError, ValueError) as exc:
                self.status.setText(f"cannot open this experiment: {exc}")
            else:
                self._render(self._view)
        self._sync()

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
        fill_table(self.table_tails, tails)
        pair = analysis.pareto_points(view)
        self.pareto.set_data(pair["points"], pair["sense"])
        worst = analysis.worst_case_rows(view.get("robust") or {}, view.get("nominals") or {})
        fill_table(self.table_worst,
                         [[row["item"], row["axis"], _fmt(row["worst"]),
                           "" if row["nominal"] is None else _fmt(row["nominal"]),
                           "" if row["deviation"] is None else _fmt(row["deviation"], True)]
                          for row in worst])
        sensitivity = analysis.sensitivity_rows(validation)
        fill_table(self.table_sensitivity, [[row["axis"], _fmt(row["score"], True)]
                                                  for row in sensitivity["rows"]])
        self.sensitivity_note.setText(f"{sensitivity['method']}: {sensitivity['note']}")
        fill_table(self.table_badges,
                         [[b["run"], b["verdict"].upper(), b["digest"], b["note"]]
                          for b in analysis.verification_badges(view)])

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
