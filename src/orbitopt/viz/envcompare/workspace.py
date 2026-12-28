"""The Environment Comparison page: two force-model stacks, one orbit, side
by side (E20-09).

Left, the stacks: the registry's force models, ticked and un-ticked per
stack, each stack with its space-weather scenario, over one shared orbit
and spacecraft. Centre, the sealed answer -- per-model acceleration
magnitudes on a log profile (the perturbation budget), RIC divergence
between the stacks, the eclipse timeline and atmospheric density traces,
and the verification table -- every panel rendered from the sealed
artifacts via :mod:`orbitopt.viz.envcompare.analysis`; the Qt-free core in
:mod:`orbitopt.viz.envcompare.compare` propagates, seals and replays. Runs
go on a QThread with the worker pattern of ``viz.compute``, as on the
Robust Studio page.
"""
from __future__ import annotations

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
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from orbitopt.viz.charts import _CachedChart, _font, nice_ticks
from orbitopt.viz.theme import BG_VOID, HAIRLINE, INK_MUTED, INK_PRIMARY, INK_SECONDARY, PANEL, PANEL_RAISED, WORKSPACE_QSS
from orbitopt.viz.ui_kit import ElidedLabel, data_table, fill_table, mark_next_step

_QSS = WORKSPACE_QSS + f"""
#envWorkspace, #envColumn {{ background: {BG_VOID}; }}
QListWidget#envHistory {{ background: {PANEL}; border: 1px solid {HAIRLINE}; }}
"""
_NO_HISTORY = ("No comparison experiments in this folder yet.\n\n"
               "Tick two stacks of force models on the left and Run the comparison.\n"
               "Every run seals to disk and replays bit-for-bit.")
_NO_SELECTION = "Select an experiment above to see its force budgets, divergence, eclipse and verification."
_PALETTE = ("#a6c8ff", "#35c48b", "#f2c14e", "#ff9d6b", "#b78bff", "#7fdede")
_TOTAL_COLOR = INK_MUTED
_ORBITAL_NOTE = "1 revolution"


def _header(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("sectionHeader")
    return label


class _Worker(QObject):
    """Runs one core call off the UI thread; the core owns all logic."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, call):
        super().__init__()
        self._call = call

    def run(self):
        try:
            self.finished.emit(self._call())
        except Exception as exc:  # the core refuses with messages, not codes
            self.failed.emit(f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------- charts
def _axes(p: QPainter, rect: QRectF, title: str, lo_x: float, hi_x: float, ticks: list[float],
          tick_label) -> None:
    """Frame, horizontal gridlines at the given y ticks, x/y labels, house style."""
    p.setPen(QPen(QColor(HAIRLINE), 1.4))
    p.drawRect(rect)
    lo_y, hi_y = ticks[0], ticks[-1]
    for t in ticks:
        y = rect.bottom() - rect.height() * (t - lo_y) / max(hi_y - lo_y, 1e-300)
        p.setPen(QPen(QColor(HAIRLINE), 1.0))
        p.drawLine(int(rect.left()), int(y), int(rect.right()), int(y))
        p.setPen(QColor(INK_MUTED))
        p.setFont(_font(8))
        p.drawText(QRectF(2, y - 7, rect.left() - 6, 14), Qt.AlignRight | Qt.AlignVCenter, tick_label(t))
    for t in nice_ticks(lo_x, hi_x, 4):
        x = rect.left() + rect.width() * (t - lo_x) / max(hi_x - lo_x, 1e-300)
        p.setPen(QColor(INK_MUTED))
        p.setFont(_font(8))
        p.drawText(QRectF(x - 30, rect.bottom() + 2, 60, 14), Qt.AlignCenter, f"{t:.4g}")
    p.setPen(QColor(INK_SECONDARY))
    p.setFont(_font(10, bold=True))
    p.drawText(QRectF(rect.left(), 0, rect.width(), 14), Qt.AlignCenter, title)


def _map_x(rect: QRectF, t_min: float, lo: float, hi: float) -> float:
    return rect.left() + rect.width() * (t_min - lo) / max(hi - lo, 1e-300)


def _polyline(p: QPainter, xs, ys, color: str, dashed: bool):
    path = QPainterPath()
    started = False
    for x, y in zip(xs, ys):
        if y is None or y != y:  # noqa: PLR0124 -- a model declined this sample
            started = False
            continue
        point = QPointF(x, y)
        if started:
            path.lineTo(point)
        else:
            path.moveTo(point)
            started = True
    pen = QPen(QColor(color), 1.5)
    if dashed:
        pen.setStyle(Qt.DashLine)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)


def _legend(p: QPainter, rect: QRectF, entries: list[tuple[str, str, bool]]):
    box = QRectF(rect.left() + 8, rect.top() + 6, 168, 14 * len(entries) + 8)
    p.setPen(QPen(QColor(HAIRLINE), 1.0))
    p.setBrush(QBrush(QColor(PANEL_RAISED)))
    p.drawRoundedRect(box, 3, 3)
    p.setFont(_font(8))
    for i, (label, color, dashed) in enumerate(entries):
        y = box.top() + 6 + i * 14 + 6
        pen = QPen(QColor(color), 1.6)
        pen.setStyle(Qt.DashLine if dashed else Qt.SolidLine)
        p.setPen(pen)
        p.drawLine(int(box.left() + 6), int(y), int(box.left() + 22), int(y))
        p.setPen(QColor(INK_SECONDARY))
        p.drawText(QRectF(box.left() + 27, y - 7, box.width() - 30, 14), Qt.AlignLeft, label)


class _LogTraceChart(_CachedChart):
    """Multiple traces on a log10-y axis: the per-model acceleration
    magnitudes, where four decades separate gravity from drag."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._traces: list[dict[str, Any]] = []
        self._title = ""

    def set_data(self, traces: list[dict[str, Any]], title: str):
        self._traces, self._title = traces, title
        self.invalidate()

    def paint_static(self, p: QPainter):
        ys = [y for tr in self._traces for y in tr["y"] if y is not None and y > 0.0]
        if not ys:
            return self._empty(p, "run a comparison to see the acceleration budget")
        import math

        rect = self.plot_rect()
        lo_t = min(min(tr["x"]) for tr in self._traces) / 60.0
        hi_t = max(max(tr["x"]) for tr in self._traces) / 60.0
        log_lo, log_hi = math.floor(math.log10(min(ys))), math.ceil(math.log10(max(ys)))
        log_lo, log_hi = min(log_lo, log_hi - 1), max(log_hi, log_lo + 1)

        def to_py(v: float) -> float:
            return rect.bottom() - rect.height() * (math.log10(v) - log_lo) / (log_hi - log_lo)

        ticks = [float(10 ** decade) for decade in range(int(log_lo), int(log_hi) + 1)]
        _axes(p, rect, self._title, lo_t, hi_t, ticks, lambda t: f"{t:.0e}")
        for tr in self._traces:
            _polyline(p, [_map_x(rect, x / 60.0, lo_t, hi_t) for x in tr["x"]],
                      [None if y is None or y <= 0.0 else to_py(y) for y in tr["y"]],
                      tr["color"], tr["dash"])
        if len(self._traces) <= 10:
            _legend(p, rect, [(tr["label"], tr["color"], tr["dash"]) for tr in self._traces])


class _RicChart(_CachedChart):
    """RIC divergence of one stack against the reference: the three
    components of Δr, plus their norm, against time."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pair: dict[str, Any] | None = None
        self._t_s: list[float] = []

    def set_data(self, pair: dict[str, Any] | None, t_s: list[float]):
        self._pair, self._t_s = pair, t_s
        self.invalidate()

    def paint_static(self, p: QPainter):
        if self._pair is None or not self._t_s:
            return self._empty(p, "no comparison selected")
        import math

        rect = self.plot_rect()
        t_s = self._t_s
        lo_t, hi_t = t_s[0] / 60.0, t_s[-1] / 60.0
        dr = self._pair["ric_dr_m"]
        series = [("radial", dr["radial"], "#a6c8ff"), ("in-track", dr["intrack"], "#35c48b"),
                  ("cross-track", dr["cross"], "#f2c14e")]
        norms = [math.sqrt(a * a + b * b + c * c) for a, b, c in zip(dr["radial"], dr["intrack"], dr["cross"])]
        hi = max(max(abs(v) for v in s[1]) for s in series) or 1.0
        hi = max(hi, max(norms))
        ticks = nice_ticks(-hi, hi, 4)
        _axes(p, rect, f"Δr in the {self._pair['reference']} RIC frame", lo_t, hi_t, ticks,
              lambda t: f"{t:.3g}")

        def to_py(v: float) -> float:
            return rect.bottom() - rect.height() * (v - ticks[0]) / max(ticks[-1] - ticks[0], 1e-300)

        for label, values, color in series:
            _polyline(p, [_map_x(rect, x / 60.0, lo_t, hi_t) for x in t_s], [to_py(v) for v in values],
                      color, False)
        _polyline(p, [_map_x(rect, x / 60.0, lo_t, hi_t) for x in t_s], [to_py(v) for v in norms],
                  INK_PRIMARY, True)
        _legend(p, rect, [(f"{label} ({self._pair['other']})", color, False) for label, _, color in series]
                + [(f"|Δr| ({self._pair['other']})", INK_PRIMARY, True)])


class _EclipseChart(_CachedChart):
    """The shadow timeline: altitude in the background, one band row per
    stack, shaded where that stack's trajectory ran through the umbra."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._series: dict[str, Any] | None = None

    def set_data(self, series: dict[str, Any] | None):
        self._series = series
        self.invalidate()

    def paint_static(self, p: QPainter):
        if self._series is None or not self._series["stacks"]:
            return self._empty(p, "run a comparison to see the eclipse timeline")
        rect = self.plot_rect()
        t_s = self._series["t_s"]
        lo_t, hi_t = t_s[0] / 60.0, t_s[-1] / 60.0
        altitudes = [a for s in self._series["stacks"] for a in s["altitude_km"]]
        lo_a, hi_a = min(altitudes), max(altitudes)
        lo_a, hi_a = lo_a - 5, hi_a + 5
        _axes(p, rect, "altitude and eclipse windows", lo_t, hi_t,
              nice_ticks(lo_a, hi_a, 4), lambda t: f"{t:.4g}")
        for stack in self._series["stacks"]:  # altitude traces behind the bands
            ys = [rect.bottom() - rect.height() * (a - lo_a) / max(hi_a - lo_a, 1e-300)
                  for a in stack["altitude_km"]]
            _polyline(p, [_map_x(rect, x / 60.0, lo_t, hi_t) for x in t_s], ys, INK_MUTED, False)
        bands = self._series["eclipse_intervals"]
        rows = [s["label"] for s in self._series["stacks"]]
        row_height = min(14.0, rect.height() / max(len(rows), 1) / 2.2)
        for i, label in enumerate(rows):
            y = rect.bottom() - (i + 0.75) * row_height * 1.6
            p.setPen(QColor(INK_MUTED))
            p.setFont(_font(8))
            p.drawText(QRectF(rect.left() - 40, y - 6, 36, 12), Qt.AlignRight, label)
            p.setBrush(QBrush(QColor(INK_PRIMARY)))
            p.setPen(Qt.NoPen)
            for interval in bands:
                if interval["label"] != label:
                    continue
                x0 = _map_x(rect, interval["start_s"] / 60.0, lo_t, hi_t)
                x1 = _map_x(rect, interval["end_s"] / 60.0, lo_t, hi_t)
                p.drawRect(QRectF(x0, y - row_height / 2, max(x1 - x0, 1.0), row_height))


# ----------------------------------------------------------------------- page
class EnvironmentWorkspace(QWidget):
    """The Environment Comparison page: stack editors on the left, sealed
    experiments and their panels on the right.

    Three facts drive every enabled and empty state, as on the Robust
    Studio page: is a worker running, does each stack tick a model, is an
    experiment open.
    """

    experiment_ready = Signal()

    def __init__(self, settings=None, parent=None, root=None):
        super().__init__(parent)
        self.setObjectName("envWorkspace")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(_QSS)
        self._settings = settings
        self._root = Path(root) if root is not None else Path(
            str((settings.value("environment/root") if settings else None)
                or (Path.home() / "orbitopt" / "environment-experiments")))
        from orbitopt.environment import default_registry
        from orbitopt.viz.envcompare.compare import SCENARIOS

        self._registry = default_registry()
        self._models = list(self._registry.ids())
        self._colors = {model_id: _PALETTE[i % len(_PALETTE)] for i, model_id in enumerate(self._models)}
        self._scenarios = list(SCENARIOS)
        self._thread: QThread | None = None
        self._worker: _Worker | None = None
        self._view: dict[str, Any] | None = None
        self._replay_note = ""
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
        splitter.setSizes([420, 900])

    def _build_config(self) -> QWidget:
        column = QWidget()
        column.setObjectName("envColumn")
        col = QVBoxLayout(column)
        col.setContentsMargins(12, 4, 12, 12)
        col.setSpacing(8)
        col.addWidget(_header("Force-model stacks"))
        self.stack_table = QTableWidget(len(self._models), 3)
        self.stack_table.setHorizontalHeaderLabels(["model", "stack A", "stack B"])
        header = self.stack_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for column_index in (1, 2):
            header.setSectionResizeMode(column_index, QHeaderView.Fixed)
            header.resizeSection(column_index, 64)
        header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.stack_table.verticalHeader().setVisible(False)
        self.stack_table.setMinimumHeight(160)
        defaults = self._default_ticks()
        for row, model_id in enumerate(self._models):
            label = QLabel(model_id)
            label.setToolTip(f"{model_id} — {self._registry.metadata(model_id).summary}")
            self.stack_table.setCellWidget(row, 0, label)
            for stack, column_index in (("A", 1), ("B", 2)):
                check = QCheckBox()
                check.setToolTip(f"enable {model_id} in stack {stack}")
                check.setChecked(model_id in defaults[stack])
                check.stateChanged.connect(self._sync)
                cell = QWidget()
                cell_layout = QHBoxLayout(cell)
                cell_layout.setContentsMargins(0, 0, 0, 0)
                cell_layout.setAlignment(Qt.AlignCenter)
                cell_layout.addWidget(check)
                self.stack_table.setCellWidget(row, column_index, cell)
        self._stack_checks = {(label, stack): self._check_at(row, column)
                              for row, label in enumerate(self._models)
                              for stack, column in (("A", 1), ("B", 2))}
        col.addWidget(self.stack_table)
        col.addWidget(_header("Registered models — provenance, cost and limits"))
        self.selection_table = QTableWidget(len(self._models), 5)
        self.selection_table.setHorizontalHeaderLabels(["model", "applies", "fidelity", "cost",
                                                        "limits"])
        selection_header = self.selection_table.horizontalHeader()
        selection_header.setSectionResizeMode(0, QHeaderView.Stretch)
        for column_index in range(1, 5):
            selection_header.setSectionResizeMode(column_index, QHeaderView.ResizeToContents)
        selection_header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.selection_table.verticalHeader().setVisible(False)
        self.selection_table.setMinimumHeight(140)
        col.addWidget(self.selection_table)
        self.scenario_a, self.scenario_b = (self._scenario_row(col, stack) for stack in ("A", "B"))

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        col.addLayout(form)
        form.addRow(_header("Orbit"))
        self.altitude = QDoubleSpinBox()
        self.altitude.setRange(180.0, 2000.0)
        self.altitude.setSuffix(" km")
        self.altitude.setValue(500.0)
        form.addRow("Circular altitude", self.altitude)
        self.altitude.editingFinished.connect(self._refresh_selection)
        self.inclination = QDoubleSpinBox()
        self.inclination.setRange(0.0, 120.0)
        self.inclination.setSuffix("°")
        self.inclination.setValue(51.6)
        form.addRow("Inclination", self.inclination)
        self.revolutions = QSpinBox()
        self.revolutions.setRange(1, 6)
        self.revolutions.setValue(2)
        self.revolutions.setSuffix(" revolutions")
        form.addRow("Propagate", self.revolutions)
        form.addRow(_header("Spacecraft"))
        self.mass = QDoubleSpinBox()
        self.mass.setRange(1.0, 1.0e5)
        self.mass.setSuffix(" kg")
        self.mass.setValue(1000.0)
        form.addRow("Mass", self.mass)
        self.area = QDoubleSpinBox()
        self.area.setRange(0.01, 1.0e4)
        self.area.setSuffix(" m²")
        self.area.setValue(20.0)
        form.addRow("Reference area", self.area)
        self.cd = QDoubleSpinBox()
        self.cd.setRange(0.01, 6.0)
        self.cd.setValue(2.2)
        form.addRow("Drag Cd", self.cd)
        self.cr = QDoubleSpinBox()
        self.cr.setRange(0.01, 6.0)
        self.cr.setValue(1.5)
        form.addRow("SRP Cr", self.cr)
        form.addRow(_header("Run"))
        self.name = QLineEdit("environment comparison")
        form.addRow("Name", self.name)
        self.run_button = QPushButton("Run the comparison")
        self.run_button.clicked.connect(self._run)
        form.addRow(self.run_button)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"color: {INK_SECONDARY}")
        form.addRow(self.status)
        self.advanced_button = QPushButton("Show advanced")
        self.advanced_button.setCheckable(True)
        self.advanced_button.setToolTip("Sample count and the experiment folder")
        form.addRow(self.advanced_button, QWidget())
        self.samples = QSpinBox()
        self.samples.setRange(40, 1200)
        self.samples.setValue(240)
        form.addRow("Samples", self.samples)
        folder = self._folder_row()
        form.addRow("Experiment folder", folder)
        advanced = (self.samples, folder)

        def show_advanced(on: bool) -> None:
            self.advanced_button.setText("Hide advanced" if on else "Show advanced")
            for widget in advanced:
                form.setRowVisible(widget, on)

        self.advanced_button.toggled.connect(show_advanced)
        show_advanced(False)
        self._refresh_selection()
        col.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(column)
        scroll.setMinimumWidth(360)
        return scroll

    def _scenario_row(self, col: QVBoxLayout, stack: str) -> QComboBox:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        caption = QLabel(f"Stack {stack} space weather")
        combo = QComboBox()
        from orbitopt.viz.envcompare.compare import SCENARIOS

        for key in self._scenarios:
            combo.addItem(key.title(), key)
            tip = (f"{SCENARIOS[key]['note']}\nweather-driven models read "
                   f"{_weather_text(SCENARIOS[key]['weather'].to_dict())}")
            combo.setItemData(combo.count() - 1, tip, Qt.ToolTipRole)
        combo.setCurrentIndex(max(combo.findData("moderate"), 0))  # the sensible default if it exists
        layout.addWidget(caption)
        layout.addWidget(combo, 1)
        col.addWidget(row)
        return combo

    def _default_ticks(self) -> dict[str, set[str]]:
        """Gravity in both stacks, and the first drag-family model on B --
        the shape of the first comparison the page is for, phrased over
        whatever the registry happens to hold."""
        gravity = {model_id for model_id in self._models if "gravity" in model_id or "two-body" in model_id}
        drag = next((m for m in self._models if "drag" in m), None)
        return {"A": set(gravity), "B": set(gravity) | ({drag} if drag else set())}

    def _check_at(self, row: int, column: int) -> QCheckBox:
        return self.stack_table.cellWidget(row, column).findChild(QCheckBox)

    # --------------------------------------------------------------- selection
    def _refresh_selection(self) -> None:
        """E20-13: every registered model with its applicability at the
        current circular altitude, fidelity, measured per-evaluation cost
        and validity limits; reference, accuracy and provenance records
        live in the row tooltip."""
        from orbitopt.environment.selection import (SelectionContext, limits_summary,
                                                    selection_report)
        from orbitopt.viz.envcompare.compare import RUN_PROVIDES

        report = selection_report(self._registry,
                                  SelectionContext(altitude_km=float(self.altitude.value()),
                                                   provides=RUN_PROVIDES))
        rows = report["models"]
        self.selection_table.setRowCount(len(rows))
        for row, entry in enumerate(rows):
            provenance = [f"{item['item']}: {item['provenance']} — {item['source']}"
                          for item in entry["provenance"]]
            tooltip = "\n".join(filter(None, [entry["summary"],
                                              f"reference: {entry['reference']}",
                                              f"accuracy: {entry['accuracy']}"] + provenance))
            if entry["warnings"]:
                tooltip += "\nwarnings: " + "; ".join(entry["warnings"])
            applies = ("yes" if entry["applicable"]
                       else "no — " + "; ".join(entry["reasons"][:1]))
            values = [entry["model_id"], applies, entry["fidelity"],
                      self._cost_text(entry["cost"]), limits_summary(entry["limits"])]
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                if column == 0:
                    item.setToolTip(tooltip)
                elif column == 1:
                    item.setToolTip("; ".join(entry["reasons"]) if entry["reasons"]
                                    else f"applies at {float(self.altitude.value()):.0f} km")
                else:
                    item.setToolTip(f"{entry['model_id']}: {text}")
                self.selection_table.setItem(row, column, item)

    @staticmethod
    def _cost_text(cost: dict) -> str:
        if cost["us_per_eval"] is None:
            return "unmeasurable"
        microseconds = cost["us_per_eval"]
        value = (f"{microseconds:,.0f} µs" if microseconds < 10000.0
                 else f"{microseconds / 1000.0:,.1f} ms")
        return f"{value}/eval · {cost['cost_class']}"

    def _folder_row(self) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.folder_label = ElidedLabel(mode=Qt.ElideMiddle)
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
        self.reload_button, self.replay_button = (
            self._tool(label, tip, slot, toolbar) for label, tip, slot in (
                ("Reload history", "List the sealed experiments in the experiment folder again",
                 self._refresh_history),
                ("Replay", "Re-derive the open experiment's stored series from its record", self._replay)))
        layout.addLayout(toolbar)
        self.history = QListWidget()
        self.history.setObjectName("envHistory")
        self.history.currentItemChanged.connect(lambda *_a: self._show_selected())
        layout.addWidget(self.history)
        self.tabs = QTabWidget()
        profiles_page = QWidget()
        profiles_layout = QHBoxLayout(profiles_page)
        charts = QSplitter(Qt.Horizontal)
        charts.setObjectName("mainSplitter")
        self.profile_chart = _LogTraceChart()
        charts.addWidget(self.profile_chart)
        self.table_budget = data_table(["model", "mean", "max", "share", "stack"])
        charts.addWidget(self.table_budget)
        profiles_layout.addWidget(charts)
        self.tabs.addTab(profiles_page, "Force profiles")
        divergence_page = QWidget()
        divergence_layout = QHBoxLayout(divergence_page)
        self.ric_chart = _RicChart()
        divergence_layout.addWidget(self.ric_chart, 2)
        self.table_divergence = data_table(["pair", "max |Δr| (m)", "R", "I", "C", "max |Δv| (m/s)"])
        divergence_layout.addWidget(self.table_divergence, 1)
        self.tabs.addTab(divergence_page, "Divergence")
        environment_page = QWidget()
        environment_layout = QVBoxLayout(environment_page)
        environment_charts = QSplitter(Qt.Horizontal)
        environment_charts.setObjectName("mainSplitter")
        self.eclipse_chart = _EclipseChart()
        self.density_chart = _LogTraceChart()
        environment_charts.addWidget(self.eclipse_chart)
        environment_charts.addWidget(self.density_chart)
        environment_layout.addWidget(environment_charts, 2)
        self.table_eclipse = data_table(["stack", "umbra entry", "umbra exit", "minutes"])
        environment_layout.addWidget(self.table_eclipse, 1)
        self.tabs.addTab(environment_page, "Environment")
        verification_page = QWidget()
        verification_layout = QVBoxLayout(verification_page)
        self.table_verification = data_table(["stack", "scenario", "space weather", "canonical digest",
                                              "registry"])
        self.replay_label = QLabel("")
        self.replay_label.setWordWrap(True)
        self.replay_label.setStyleSheet(f"color: {INK_SECONDARY}")
        verification_layout.addWidget(self.table_verification, 1)
        verification_layout.addWidget(self.replay_label)
        self.tabs.addTab(verification_page, "Verification")
        self.empty_state = QLabel(_NO_HISTORY)
        self.empty_state.setObjectName("emptyState")
        self.empty_state.setAlignment(Qt.AlignCenter)
        self.empty_state.setWordWrap(True)
        self.results = QStackedWidget()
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
        busy = self._thread is not None
        enabled = self._enabled_labels()
        complete = bool(enabled["A"]) and bool(enabled["B"])
        self.run_button.setEnabled(complete and not busy)
        self.run_button.setToolTip("" if complete else "tick at least one model in each stack")
        mark_next_step((self.run_button,), self.run_button if complete else None)
        self.stack_table.setEnabled(not busy)
        self.replay_button.setEnabled(self._view is not None and not busy)
        self.reload_button.setEnabled(not busy)
        count = self.history.count()
        self.history.setVisible(count > 0)
        if count:
            self.history.setFixedHeight(min(count, 4) * self.history.sizeHintForRow(0)
                                        + 2 * self.history.frameWidth() + 4)
        self.empty_state.setText(_NO_SELECTION if count else _NO_HISTORY)
        self.results.setCurrentWidget(self.tabs if self._view is not None else self.empty_state)

    # ------------------------------------------------------------------ config
    def _enabled_labels(self) -> dict[str, set[str]]:
        out = {"A": set(), "B": set()}
        for (model_id, stack), check in self._stack_checks.items():
            if check.isChecked():
                out[stack].add(model_id)
        return out

    def _choose_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Experiment folder", str(self._root))
        if chosen:
            self._root = Path(chosen)
            self._show_folder()
            if self._settings is not None:
                self._settings.setValue("environment/root", str(self._root))
            self._refresh_history()

    # -------------------------------------------------------------------- runs
    def _spec(self) -> dict[str, Any]:
        enabled = self._enabled_labels()
        if not enabled["A"] or not enabled["B"]:
            raise ValueError("tick at least one force model in each stack")
        return {
            "orbit": {"altitude_km": self.altitude.value(), "inclination_deg": self.inclination.value(),
                      "raan_deg": 0.0},
            "spacecraft": {"mass_kg": self.mass.value(), "reference_area_m2": self.area.value(),
                           "drag_cd": self.cd.value(), "radiation_cr": self.cr.value()},
            "stacks": [{"label": "A", "enabled": sorted(enabled["A"]),
                        "scenario": self.scenario_a.currentData()},
                       {"label": "B", "enabled": sorted(enabled["B"]),
                        "scenario": self.scenario_b.currentData()}],
            "samples": self.samples.value(), "revolutions": self.revolutions.value()}

    def set_spec(self, spec: dict[str, Any]) -> None:
        """Drive the whole left column from a plain dict (tests, and any
        scripted comparison), in the order the form reads top to bottom."""
        by_label = {entry["label"]: entry for entry in spec["stacks"]}
        for (model_id, stack), check in self._stack_checks.items():
            check.setChecked(model_id in set(by_label[stack]["enabled"]))
            index = self.scenario_a.findData(by_label["A"]["scenario"]) if stack == "A" \
                else self.scenario_b.findData(by_label["B"]["scenario"])
            if index >= 0:
                (self.scenario_a if stack == "A" else self.scenario_b).setCurrentIndex(index)
        orbit, craft = spec["orbit"], spec["spacecraft"]
        self.altitude.setValue(float(orbit["altitude_km"]))
        self.inclination.setValue(float(orbit["inclination_deg"]))
        self.mass.setValue(float(craft["mass_kg"]))
        self.area.setValue(float(craft["reference_area_m2"]))
        self.cd.setValue(float(craft["drag_cd"]))
        self.cr.setValue(float(craft["radiation_cr"]))
        if "samples" in spec:
            self.samples.setValue(int(spec["samples"]))
        if "revolutions" in spec:
            self.revolutions.setValue(int(spec["revolutions"]))
        if "name" in spec:
            self.name.setText(str(spec["name"]))
        self._sync()

    def _run(self) -> None:
        try:
            spec = self._spec()
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.status.setText("propagating both stacks and sealing the experiment…")
        from orbitopt.viz.envcompare.compare import run_experiment

        self._start(lambda: run_experiment(self._root, self.name.text(),
                                           orbit=spec["orbit"], spacecraft=spec["spacecraft"],
                                           stacks=spec["stacks"], samples=spec["samples"],
                                           revolutions=spec["revolutions"]),
                    self._after_run, self._after_failure)

    def _after_run(self, view: dict[str, Any]) -> None:
        self.status.setText(f"sealed {view['directory']}")
        self._refresh_history(select=view["directory"])
        self.experiment_ready.emit()

    def _after_failure(self, message: str) -> None:
        self.status.setText(message)

    def _replay(self) -> None:
        view = self._view
        if view is None:
            self.status.setText("select an experiment first")
            return
        from orbitopt.viz.envcompare.compare import replay_experiment

        self.status.setText("replaying…")
        self._replay_note = ""
        self._start(lambda: replay_experiment(view["directory"]), self._after_replay, self._after_failure)

    def _after_replay(self, report: dict[str, Any]) -> None:
        if report.get("consistent"):
            self.status.setText("replay reproduced the stored series")
            self._replay_note = (f"replay: consistent, max relative deviation {report['max_rel_deviation']:.3g}")
        else:
            self.status.setText("replay disagrees with the stored series")
            self._replay_note = (f"replay: INCONSISTENT — worst series {report['worst_series']!r}, "
                                 f"max relative deviation {report['max_rel_deviation']:.3g}")
        selection = report.get("selection") or {}
        if selection:
            self._replay_note += ("\nsealed plan: the live registry "
                                  + ("supports" if selection.get("supported") else "REFUSES")
                                  + " every model the sealed stacks enable")
        if self._view is not None:
            self._render(self._view)

    def _start(self, call, done, fail) -> None:
        if self._thread is not None:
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

    # ----------------------------------------------------------------- history
    def _refresh_history(self, select: str | None = None) -> None:
        from orbitopt.viz.envcompare.compare import RECORD_FILE, experiment_dirs

        previous = self._view["directory"] if self._view else None
        self.history.blockSignals(True)
        self.history.clear()
        selected = None
        for directory in experiment_dirs(self._root):
            try:
                record = json.loads((directory / RECORD_FILE).read_text(encoding="utf-8"))
                caption = f"{record['name']}  ·  {record['stacks'][0]['label']} vs " \
                          f"{record['stacks'][1]['label']}  ·  {record['created']}"
            except (OSError, ValueError, KeyError):
                caption = directory.name
            item = QListWidgetItem(caption)
            item.setData(Qt.UserRole, str(directory))
            self.history.addItem(item)
            if select and str(directory) == str(Path(select)):
                selected = item
            elif previous and str(directory) == previous:
                selected = item  # a plain reload keeps the open experiment open
        if selected is None and self.history.count():
            selected = self.history.item(0)
        self.history.blockSignals(False)
        if selected is not None:
            self.history.setCurrentItem(selected)
        else:
            self._show_selected()

    def _show_selected(self) -> None:
        item = self.history.currentItem()
        self._view = None
        if item is not None:
            from orbitopt.viz.envcompare import compare

            try:
                self._view = compare.load_experiment(item.data(Qt.UserRole))
            except (OSError, ValueError, KeyError) as exc:
                self.status.setText(f"cannot open this experiment: {exc}")
            else:
                self._render(self._view)
        self._sync()

    # ------------------------------------------------------------------ render
    def _render(self, view: dict[str, Any]) -> None:
        from orbitopt.viz.envcompare import analysis

        series = view["series"]
        traces = []
        for stack in series["stacks"]:
            for trace in stack["models"]:
                if all(a is None for a in trace["a_m_s2"]):
                    continue
                traces.append({"x": series["t_s"], "y": trace["a_m_s2"],
                               "color": self._colors.get(trace["model"], INK_SECONDARY),
                               "dash": stack["label"] != series["stacks"][0]["label"],
                               "label": f"{trace['model']} ({stack['label']})"})
            traces.append({"x": series["t_s"], "y": stack["total_a_m_s2"], "color": _TOTAL_COLOR,
                           "dash": stack["label"] != series["stacks"][0]["label"],
                           "label": f"total |a| ({stack['label']})"})
        self.profile_chart.set_data(traces, "acceleration magnitude — log |a| vs time")

        budget = []
        for row in analysis.waterfall_rows(view):
            for label in analysis.stack_labels(view):
                stats = row["per_stack"].get(label)
                if stats is None:
                    continue
                share = "" if stats["share"] is None else f"{100.0 * stats['share']:.1f}%"
                budget.append([row["model"], _fmt(stats["mean"]), _fmt(stats["max"]), share, label])
        fill_table(self.table_budget, budget)

        pairs = series["pairs"]
        self.ric_chart.set_data(pairs[0] if pairs else None, series["t_s"])
        fill_table(self.table_divergence,
                   [[row["pair"], _fmt(row["peak_norm"]), _fmt(row["peak_radial"]),
                     _fmt(row["peak_intrack"]), _fmt(row["peak_cross"]), _fmt(row["peak_dv"])]
                    for row in analysis.divergence_rows(view)])

        self.eclipse_chart.set_data(series)
        density_traces = [{"x": series["t_s"], "y": stack["density_kg_m3"],
                           "color": INK_PRIMARY if i == 0 else INK_SECONDARY, "dash": i > 0,
                           "label": f"density ({stack['label']})"}
                          for i, stack in enumerate(series["stacks"])
                          if any(rho is not None for rho in stack["density_kg_m3"])]
        self.density_chart.set_data(density_traces, "atmospheric density — log kg/m³ vs time")
        fill_table(self.table_eclipse,
                   [[row["label"], _fmt(row["start_s"]), _fmt(row["end_s"]), f"{row['minutes']:.1f}"]
                    for row in analysis.eclipse_rows(view)])

        fill_table(self.table_verification,
                   [[row["label"], row["scenario"].title(), _weather_text(row["space_weather"]),
                     row["digest"][:16] + "…", row["match"].upper()]
                    for row in analysis.verification_rows(view)])
        record = view["record"]
        note = (f"{record['name']} — sealed {record['created']}; "
                f"{record['orbit']['altitude_km']:.0f} km × {record['orbit']['inclination_deg']:.1f}°; "
                f"{record['propagation']['duration_s'] / 3600.0:.2f} h; "
                f"registry digest {record['registry_digest'][:16]}…")
        self.replay_label.setText(note if not self._replay_note else f"{note}\n{self._replay_note}")

    @property
    def busy(self) -> bool:
        return self._thread is not None

    def shutdown(self) -> None:
        """Stop the page's worker before the window closes."""
        if self._thread is not None:
            self._thread.requestInterruption()
            self._thread.quit()
            self._thread.wait(5000)


def _fmt(value: Any) -> str:
    return "" if value is None else f"{value:.6g}"


def _weather_text(weather: dict[str, Any] | None) -> str:
    """The indices a stack ran under, as the verification table and the
    scenario tooltip show them; a 1.0 record sealed none."""
    if weather is None:
        return "not recorded"
    parts = [f"{name} {weather[key]:g}" for name, key in
             (("F10.7", "f107_sfui"), ("F10.7a", "f107a_sfui"), ("Ap", "ap_index"), ("Kp", "kp_index"))
             if weather.get(key) is not None]
    return " · ".join(parts)
