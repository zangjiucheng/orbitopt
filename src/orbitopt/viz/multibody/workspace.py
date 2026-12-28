"""The Multi-body Science Workspace page: a study per workflow, every panel from disk.

Config on the left, history and panels on the right, one worker thread per job. The
physics lives entirely in :mod:`orbitopt.viz.multibody`; this page builds
the spec mapping, runs the study off-thread, and renders the sealed view.

Three facts drive every enabled and empty state in :meth:`_sync`: a job
running, a study open. The frame toggle and family selection are pure
re-reads of the stored analysis -- no re-propagation, which is what makes
the synodic/inertial switch instant.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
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
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from orbitopt.viz.charts import _CachedChart, _font, nice_ticks
from orbitopt.viz.theme import (
    ACCENT_MID,
    BG_VOID,
    DANGER,
    HAIRLINE,
    INFO,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    PANEL,
    SUCCESS,
    WARNING,
    WORKSPACE_QSS,
)
from orbitopt.viz.ui_kit import ElidedLabel, data_table, fill_table, mark_next_step

_TRAJ = QColor(INFO)
_PATH = QColor(INK_PRIMARY)
_GRID = QColor(HAIRLINE)
_ZVC = {"trajectory": QColor(INFO), "L1": QColor(WARNING), "L2": QColor(WARNING)}
_QSS = WORKSPACE_QSS + f"""
#multibodyWorkspace, #multibodyColumn {{ background: {BG_VOID}; }}
QListWidget#multibodyHistory {{ background: {PANEL}; border: 1px solid {HAIRLINE}; }}
"""
_NO_HISTORY = ("No studies in this folder yet.\n\n"
               "Set the system and initial state on the left, then Run study.\n"
               "Or import a sealed study directory.")
_NO_SELECTION = "Select a study above to see its trajectory, Hill regions, Poincare section and orbit family."


def _header(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("sectionHeader")
    return label


class _Worker(QObject):
    """Runs one study call off the UI thread; the core owns all logic."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, call):
        super().__init__()
        self._call = call

    def run(self):
        try:
            self.finished.emit(self._call())
        except Exception as exc:  # noqa: BLE001 -- worker boundary: report, don't kill the thread
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class _PathChart(_CachedChart):
    """Equal-aspect planar view of orbits / points with primaries and libration
    markers, in the house chart style."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._paths: list[tuple[list, QColor]] = []
        self._scatter = False
        self._primaries: list[tuple[float, float]] = []
        self._libration: list[tuple[str, float, float]] = []
        self._title = ""
        self._empty_note = "run or open a study"

    def set_data(self, paths, primaries=(), libration=(), title="", scatter=False,
                 empty_note="run or open a study"):
        self._paths, self._primaries, self._libration = paths, list(primaries), list(libration)
        self._title, self._scatter, self._empty_note = title, scatter, empty_note
        self.invalidate()

    def paint_static(self, p: QPainter):
        if not self._paths or not any(len(row[0]) for row in self._paths):
            p.setPen(QColor(INK_MUTED))
            p.setFont(_font(10))
            p.drawText(self.plot_rect(), Qt.AlignCenter, self._empty_note)
            return
        rect = self.plot_rect()
        xs = [pt[0] for pts, _c in self._paths for pt in pts] + [m[1] for m in self._libration]
        ys = [pt[1] for pts, _c in self._paths for pt in pts] + [m[2] for m in self._libration]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0e-9) * 1.15
        cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        lo_x, hi_x, lo_y, hi_y = cx - span / 2, cx + span / 2, cy - span / 2, cy + span / 2
        p.setPen(QPen(_GRID, 1.0))
        for t in nice_ticks(lo_y, hi_y, 4):
            y = self._py(t, rect, lo_y, hi_y)
            p.drawLine(int(rect.left()), int(y), int(rect.right()), int(y))
            p.setPen(QColor(INK_MUTED))
            p.setFont(_font(8))
            p.drawText(QRectF(2, y - 7, rect.left() - 6, 14), Qt.AlignRight | Qt.AlignVCenter,
                       f"{t:.3g}")
            p.setPen(QPen(_GRID, 1.0))
        for t in nice_ticks(lo_x, hi_x, 4):
            x = self._px(t, rect, lo_x, hi_x)
            p.setPen(QColor(INK_MUTED))
            p.setFont(_font(8))
            p.drawText(QRectF(x - 30, rect.bottom() + 2, 60, 14), Qt.AlignCenter, f"{t:.3g}")
            p.setPen(QPen(_GRID, 1.4))
        p.drawRect(rect)
        if self._title:
            p.setPen(QColor(INK_SECONDARY))
            p.setFont(_font(10, bold=True))
            p.drawText(QRectF(rect.left(), 0, rect.width(), 14), Qt.AlignCenter, self._title)
        p.setPen(QPen(QColor(HAIRLINE), 1.0))
        p.drawLine(int(self._px(0.0, rect, lo_x, hi_x)), int(rect.top()),
                   int(self._px(0.0, rect, lo_x, hi_x)), int(rect.bottom()))
        p.drawLine(int(rect.left()), int(self._py(0.0, rect, lo_y, hi_y)),
                   int(rect.right()), int(self._py(0.0, rect, lo_y, hi_y)))
        p.setClipRect(rect)
        for points, color in self._paths:
            if self._scatter:
                p.setPen(QPen(color, 1.0))
                p.setBrush(QBrush(color))
                for pt in points:
                    x, y = self._px(pt[0], rect, lo_x, hi_x), self._py(pt[1], rect, lo_y, hi_y)
                    p.drawEllipse(QRectF(x - 3, y - 3, 6, 6))
                continue
            pen = QPen(color, 1.4)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            poly = [self._map(pt, rect, lo_x, hi_x, lo_y, hi_y) for pt in points]
            for a, b in pairwise(poly):
                p.drawLine(a, b)
            if len(poly) > 1:
                p.setBrush(QBrush(color))
                p.setPen(QPen(QColor(BG_VOID), 1.0))
                p.drawEllipse(QRectF(poly[0].x() - 4, poly[0].y() - 4, 8, 8))
        p.setClipping(False)
        for x, y in self._primaries:
            pos = self._map((x, y), rect, lo_x, hi_x, lo_y, hi_y)
            p.setBrush(QBrush(QColor(INK_PRIMARY)))
            p.setPen(QPen(QColor(BG_VOID), 1.0))
            p.drawEllipse(QRectF(pos.x() - 5, pos.y() - 5, 10, 10))
        for label, x, y in self._libration:
            pos = self._map((x, y), rect, lo_x, hi_x, lo_y, hi_y)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(WARNING), 1.2))
            p.drawEllipse(QRectF(pos.x() - 4, pos.y() - 4, 8, 8))
            p.setPen(QColor(INK_MUTED))
            p.setFont(_font(8))
            p.drawText(QRectF(pos.x() + 6, pos.y() - 7, 40, 14), Qt.AlignLeft, label)

    @staticmethod
    def _px(x, rect, lo_x, hi_x):
        return rect.left() + rect.width() * (x - lo_x) / max(hi_x - lo_x, 1.0e-12)

    @staticmethod
    def _py(y, rect, lo_y, hi_y):
        return rect.bottom() - rect.height() * (y - lo_y) / max(hi_y - lo_y, 1.0e-12)

    @staticmethod
    def _map(pt, rect, lo_x, hi_x, lo_y, hi_y):
        return QPointF(_PathChart._px(pt[0], rect, lo_x, hi_x),
                       _PathChart._py(pt[1], rect, lo_y, hi_y))


class _FamilyChart(_CachedChart):
    """Stability index against family amplitude: the horizontal-axis crossing
    of the planar index and the vertical index, in one plot."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows: list[list[float]] = []

    def set_data(self, rows: list[list[float]]):
        self._rows = rows
        self.invalidate()

    def paint_static(self, p: QPainter):
        if not self._rows:
            p.setPen(QColor(INK_MUTED))
            p.setFont(_font(10))
            p.drawText(self.plot_rect(), Qt.AlignCenter, "run a study with the orbit family enabled")
            return
        rect = self.plot_rect()
        xs = [r[0] for r in self._rows]
        ys = [v for r in self._rows for v in (r[1], r[2])]
        lo_x, hi_x = min(xs), max(xs)
        span_x = (hi_x - lo_x) or hi_x or 1.0
        lo_x, hi_x = lo_x - 0.1 * span_x, hi_x + 0.1 * span_x
        lo_y, hi_y = min(ys + [-1.0]), max(ys + [1.0])
        span_y = (hi_y - lo_y) or 1.0
        lo_y, hi_y = lo_y - 0.1 * span_y, hi_y + 0.1 * span_y

        def px(v):
            return rect.left() + rect.width() * (v - lo_x) / max(hi_x - lo_x, 1e-12)

        def py(v):
            return rect.bottom() - rect.height() * (v - lo_y) / max(hi_y - lo_y, 1e-12)

        p.setPen(QPen(_GRID, 1.0))
        for t in nice_ticks(lo_y, hi_y, 4):
            p.drawLine(int(rect.left()), int(py(t)), int(rect.right()), int(py(t)))
            p.setPen(QColor(INK_MUTED))
            p.setFont(_font(8))
            p.drawText(QRectF(2, py(t) - 7, rect.left() - 6, 14),
                       Qt.AlignRight | Qt.AlignVCenter, f"{t:.3g}")
            p.setPen(QPen(_GRID, 1.0))
        p.setPen(QPen(_GRID, 1.4))
        p.drawRect(rect)
        p.setPen(QPen(QColor(ACCENT_MID), 1.0, Qt.DashLine))
        p.drawLine(int(rect.left()), int(py(0.0)), int(rect.right()), int(py(0.0)))
        p.setPen(QColor(INK_SECONDARY))
        p.setFont(_font(10, bold=True))
        p.drawText(QRectF(rect.left(), 0, rect.width(), 14), Qt.AlignCenter,
                   "stability index vs amplitude (vy0)")
        for column, color, name in ((1, QColor(INFO), "planar"), (2, QColor(SUCCESS), "vertical")):
            p.setPen(QPen(color, 1.6))
            pts = [(px(r[0]), py(r[column])) for r in self._rows]
            for a, b in pairwise(pts):
                p.drawLine(int(a[0]), int(a[1]), int(b[0]), int(b[1]))
            p.setBrush(QBrush(color))
            for x, y in pts:
                p.drawEllipse(QRectF(x - 3.5, y - 3.5, 7, 7))
            last = pts[-1]
            p.setPen(QColor(INK_MUTED))
            p.setFont(_font(8))
            p.drawText(QRectF(last[0] + 6, last[1] - 7, 70, 14), Qt.AlignLeft, name)



class MultiBodyWorkspace(QWidget):
    """The Multi-body Science Workspace page (E17-09).

    Three facts drive every enabled and empty state in :meth:`_sync`: is a
    job running, is a study open. Run needs only a valid spec; Replay,
    Export and the frame toggle need an open study and no worker; the
    panels show only for an open study, an empty-state note otherwise.
    """

    study_ready = Signal()

    def __init__(self, settings=None, parent=None, root=None):
        super().__init__(parent)
        self.setObjectName("multibodyWorkspace")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(_QSS)
        self._settings = settings
        self._root = Path(root) if root is not None else Path(
            str((settings.value("multibody/root") if settings else None)
                or (Path.home() / "orbitopt" / "multibody-studies")))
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
        column = QWidget()
        column.setObjectName("multibodyColumn")
        col = QVBoxLayout(column)
        col.setContentsMargins(12, 4, 12, 12)
        col.setSpacing(8)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        col.addLayout(form)
        form.addRow(_header("System"))
        self.preset = QComboBox()
        from orbitopt.astro.multibody import preset_system_ids

        self._preset_ids = tuple(preset_system_ids())
        self.preset.addItems(self._preset_ids)
        self.preset.addItem("custom…")
        self.preset.currentIndexChanged.connect(self._on_preset)
        form.addRow("CR3BP system", self.preset)
        self.custom_name = QLineEdit("custom-system")
        self.custom_gm1 = QLineEdit("398600.435")
        self.custom_gm2 = QLineEdit("4902.8")
        self.custom_distance = QLineEdit("384400.0")
        for field, label in ((self.custom_name, "Custom name"),
                             (self.custom_gm1, "Custom gm1 (km^3/s^2)"),
                             (self.custom_gm2, "Custom gm2 (km^3/s^2)"),
                             (self.custom_distance, "Custom distance (km)")):
            field.setVisible(False)
            form.addRow(label, field)
        self._custom_fields = (self.custom_name, self.custom_gm1, self.custom_gm2,
                               self.custom_distance)
        form.addRow(_header("Initial state (canonical synodic, DU, TU)"))
        self.state = {}
        for name, value, lo, hi in (("x", 0.95, -3.0, 3.0), ("y", 0.0, -3.0, 3.0),
                                    ("z", 0.0, -3.0, 3.0), ("vx", 0.0, -10.0, 10.0),
                                    ("vy", 1.05, -10.0, 10.0), ("vz", 0.0, -10.0, 10.0)):
            box = QDoubleSpinBox()
            box.setRange(lo, hi)
            box.setDecimals(6)
            box.setSingleStep(0.05)
            box.setValue(value)
            self.state[name] = box
            form.addRow(name, box)
        form.addRow(_header("Propagation"))
        self.name = QLineEdit("CR3BP study")
        form.addRow("Name", self.name)
        self.t1 = QDoubleSpinBox()
        self.t1.setRange(0.05, 500.0)
        self.t1.setDecimals(2)
        self.t1.setValue(10.0)
        form.addRow("End time (TU)", self.t1)
        self.nodes = QSpinBox()
        self.nodes.setRange(3, 20001)
        self.nodes.setValue(401)
        form.addRow("Samples", self.nodes)
        self.method = QComboBox()
        self.method.addItems(["DOP853", "RK45"])
        form.addRow("Method", self.method)
        self.rtol = QLineEdit("1e-12")
        self.atol = QLineEdit("1e-14")
        self.rtol.setVisible(False)
        self.atol.setVisible(False)
        form.addRow("rtol", self.rtol)
        form.addRow("atol", self.atol)
        form.addRow(_header("Analysis"))
        self.poincare = QCheckBox("Poincare section on z = 0")
        self.poincare.setChecked(True)
        form.addRow(self.poincare)
        self.hill_extent = QDoubleSpinBox()
        self.hill_extent.setRange(0.6, 6.0)
        self.hill_extent.setSingleStep(0.2)
        self.hill_extent.setValue(2.6)
        form.addRow("Hill window (DU)", self.hill_extent)
        self.hill_grid = QSpinBox()
        self.hill_grid.setRange(21, 801)
        self.hill_grid.setSingleStep(20)
        self.hill_grid.setValue(201)
        form.addRow("Hill grid", self.hill_grid)
        self.family = QCheckBox("Planar Lyapunov family")
        self.family.setChecked(True)
        form.addRow(self.family)
        self.family_point = QComboBox()
        self.family_point.addItems(["L1", "L2", "L3"])
        self.family_amplitude = QDoubleSpinBox()
        self.family_amplitude.setRange(1.0e-5, 0.4)
        self.family_amplitude.setDecimals(6)
        self.family_amplitude.setSingleStep(0.005)
        self.family_amplitude.setValue(0.002)
        self.family_factor = QDoubleSpinBox()
        self.family_factor.setRange(1.01, 4.0)
        self.family_factor.setValue(1.25)
        self.family_count = QSpinBox()
        self.family_count.setRange(1, 40)
        self.family_count.setValue(5)
        for field, label in ((self.family_point, "Family point"),
                             (self.family_amplitude, "First amplitude (vy0)"),
                             (self.family_factor, "Amplitude factor"),
                             (self.family_count, "Members")):
            form.addRow(label, field)
        self._family_fields = (self.family_point, self.family_amplitude,
                               self.family_factor, self.family_count)
        self.run_button = QPushButton("Run study")
        self.run_button.clicked.connect(self._run)
        form.addRow(self.run_button)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"color: {INK_SECONDARY}")
        form.addRow(self.status)
        folder = self._folder_row()
        form.addRow("Study folder", folder)
        self._on_preset(0)
        col.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(column)
        scroll.setMinimumWidth(340)
        return scroll

    def _on_preset(self, _index: int) -> None:
        custom = self.preset.currentText() == "custom…"
        for field in self._custom_fields:
            field.setVisible(custom)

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
        toolbar.addWidget(_header("Studies"))
        toolbar.addStretch(1)
        self.reload_button, self.replay_button, self.export_button, self.import_button = (
            self._tool(label, tip, slot, toolbar) for label, tip, slot in (
                ("Reload history", "List the sealed studies in the study folder again",
                 self._refresh_history),
                ("Replay & verify", ("Re-run the numerics of the open study from its recipe "
                                     "and compare against the stored bytes"), self._replay),
                ("Export…", "Copy the open study to a folder", self._export),
                ("Import…", "Bring a sealed study directory into the study folder", self._import)))
        layout.addLayout(toolbar)
        self.history = QListWidget()
        self.history.setObjectName("multibodyHistory")
        self.history.currentItemChanged.connect(lambda *_a: self._show_selected())
        layout.addWidget(self.history)
        self.tabs = QTabWidget()
        trajectory_page = QWidget()
        trajectory_layout = QVBoxLayout(trajectory_page)
        trajectory_layout.setContentsMargins(0, 0, 0, 0)
        frame_row = QHBoxLayout()
        self.frame_button = QPushButton("Frame: synodic")
        self.frame_button.setCheckable(True)
        self.frame_button.setToolTip("Switch every trajectory view between the rotating frame "
                                     "and an inertial one (re-read of stored states, no re-run)")
        self.frame_button.toggled.connect(self._on_frame)
        frame_row.addWidget(self.frame_button)
        frame_row.addStretch(1)
        trajectory_layout.addLayout(frame_row)
        self.trajectory_chart = _PathChart()
        trajectory_layout.addWidget(self.trajectory_chart)
        self.tabs.addTab(trajectory_page, "Trajectory")
        self.hill_chart = _PathChart()
        self.tabs.addTab(self.hill_chart, "Hill region")
        self.section_chart = _PathChart()
        self.tabs.addTab(self.section_chart, "Poincare")
        families_page = QWidget()
        families_layout = QHBoxLayout(families_page)
        self.family_chart = _FamilyChart()
        families_layout.addWidget(self.family_chart, 2)
        self.table_family = data_table(["vy0", "period", "planar idx", "vertical idx",
                                        "closure", "excursion"])
        families_layout.addWidget(self.table_family, 1)
        self.tabs.addTab(families_page, "Orbit family")
        self.table_study = data_table(["item", "value"])
        self.tabs.addTab(self.table_study, "Study")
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
        """Every enabled and empty state, from the two facts the class docstring names."""
        busy = self._thread is not None
        has_view = self._view is not None
        self.run_button.setEnabled(not busy)
        for button in (self.replay_button, self.export_button):
            button.setEnabled(has_view and not busy)
        for button in (self.reload_button, self.import_button):
            button.setEnabled(not busy)
        self.frame_button.setEnabled(has_view)
        for field in self._family_fields:
            field.setEnabled(self.family.isChecked() and not busy)
        mark_next_step((self.run_button, self.replay_button),
                       self.replay_button if has_view else self.run_button)
        count = self.history.count()
        self.history.setVisible(count > 0)
        if count:  # as tall as its rows, up to four; a scroll bar past that
            self.history.setFixedHeight(min(count, 4) * self.history.sizeHintForRow(0)
                                        + 2 * self.history.frameWidth() + 4)
        self.empty_state.setText(_NO_SELECTION if self.history.count() else _NO_HISTORY)
        self.results.setCurrentWidget(self.tabs if has_view else self.empty_state)

    # ------------------------------------------------------------------ config
    def _choose_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Study folder", str(self._root))
        if chosen:
            self._root = Path(chosen)
            self._show_folder()
            if self._settings is not None:
                self._settings.setValue("multibody/root", str(self._root))
            self._refresh_history()

    def _spec(self) -> dict[str, Any]:
        """The mapping the left column describes; parse_spec is the boundary
        that turns refusals into one readable message."""
        doc: dict[str, Any] = {
            "state": [self.state[k].value() for k in ("x", "y", "z", "vx", "vy", "vz")],
            "t1_tu": self.t1.value(),
            "nodes": self.nodes.value(),
            "method": self.method.currentText(),
            "rtol": float(self.rtol.text()),
            "atol": float(self.atol.text()),
            "poincare": self.poincare.isChecked(),
            "hill_extent_du": self.hill_extent.value(),
            "hill_grid": self.hill_grid.value(),
            "family_amplitude0": self.family_amplitude.value(),
            "family_factor": self.family_factor.value(),
            "family_count": self.family_count.value(),
        }
        if self.preset.currentText() == "custom…":
            doc["custom"] = {"name": self.custom_name.text().strip() or "custom-system",
                             "gm1_km3_s2": float(self.custom_gm1.text()),
                             "gm2_km3_s2": float(self.custom_gm2.text()),
                             "distance_km": float(self.custom_distance.text())}
        else:
            doc["preset"] = self.preset.currentText()
        if self.family.isChecked():
            doc["family_point"] = self.family_point.currentText()
        return doc

    # ------------------------------------------------------------------ runs
    def _run(self) -> None:
        if self._thread is not None:
            self.status.setText("a run is already in flight")
            return
        from orbitopt.viz.multibody.config import SpecError, parse_spec

        try:
            spec = self._spec()
            parse_spec(spec)
        except (SpecError, ValueError) as exc:
            self.status.setText(str(exc))
            return
        self.status.setText("propagating, analysing and sealing…")
        from orbitopt.viz.multibody.study import run_study

        def job():
            return run_study(self._root, self.name.text(), spec)

        self._start(job, self._after_run, self._after_failure)

    def _after_run(self, directory: str) -> None:
        self.status.setText(f"sealed {Path(directory).name}")
        self._refresh_history(select=directory)
        self.study_ready.emit()

    def _after_failure(self, message: str) -> None:
        self.status.setText(message)

    def _replay(self) -> None:
        view = self._view
        if view is None:
            self.status.setText("select a study first")
            return
        from orbitopt.viz.multibody.study import replay_study

        self.status.setText("replaying…")
        self._start(lambda: replay_study(view["directory"]), self._after_replay,
                    self._after_failure)

    def _after_replay(self, report: dict[str, Any]) -> None:
        self.status.setText(
            "replay reproduced the stored study"
            if report.get("verdict") == "passed"
            else "replay disagrees with the stored bytes: "
                 + "; ".join(f"{c['name']}: {c['detail']}" for c in report["checks"] if not c["ok"]))
        self._refresh_history(select=(self._view or {}).get("directory"))

    def _export(self) -> None:
        view = self._view
        if view is None:
            return
        from orbitopt.viz.multibody.study import StudyError, export_study

        chosen = QFileDialog.getExistingDirectory(self, "Export to (a subfolder is created)")
        if chosen:
            try:
                target = export_study(view["directory"], Path(chosen))
                self.status.setText(f"exported to {target}")
            except (OSError, StudyError) as exc:
                QMessageBox.warning(self, "Export", str(exc))

    def _import(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Import a sealed study directory")
        if not chosen:
            return
        from orbitopt.viz.multibody.study import import_study

        source = Path(chosen)
        if not (source / "study.json").exists():
            self.status.setText(f"{source} is not a multi-body study directory")
            return
        self._start(lambda: import_study(source, self._root), self._after_import,
                    self._after_failure)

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
        from orbitopt.viz.multibody.study import list_studies

        self.history.blockSignals(True)
        self.history.clear()
        selected = None
        for directory in list_studies(self._root):
            item = QListWidgetItem(Path(directory).name)
            item.setData(Qt.UserRole, directory)
            self.history.addItem(item)
            if select and str(Path(directory)) == str(Path(select)):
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
            from orbitopt.viz.multibody.study import StudyError, load_study

            try:
                self._view = load_study(item.data(Qt.UserRole))
            except (OSError, ValueError, StudyError) as exc:
                self.status.setText(f"cannot open this study: {exc}")
            else:
                self._render(self._view)
        self._sync()

    # ------------------------------------------------------------------ panels
    def _frame(self) -> str:
        from orbitopt.viz.multibody.analysis import INERTIAL, SYNODIC

        return INERTIAL if self.frame_button.isChecked() else SYNODIC

    def _on_frame(self, inertial: bool) -> None:
        self.frame_button.setText("Frame: inertial" if inertial else "Frame: synodic")
        if self._view is not None:
            self._render_trajectory(self._view)

    def _render(self, view: dict[str, Any]) -> None:
        from orbitopt.viz.multibody import analysis

        self._render_trajectory(view)
        mu = view["analysis"]["system"]["mu"]
        libration = analysis.libration_series(view)
        paths = []
        for key in ("trajectory", "L1", "L2"):
            for loop in analysis.zvc_series(view, key):
                if loop:
                    paths.append((loop, _ZVC.get(key, QColor(WARNING))))
        self.hill_chart.set_data(paths, primaries=analysis.primaries("synodic", mu),
                                 libration=libration,
                                 title="zero-velocity boundaries (synodic, z = 0)")
        points_up = analysis.section_series(view, "up")
        points_down = analysis.section_series(view, "down")
        paths = [(points_up, QColor(INFO)), (points_down, QColor(DANGER))]
        self.section_chart.set_data(paths, primaries=analysis.primaries("synodic", mu),
                                    libration=libration, scatter=True,
                                    title=f"Poincare section z = 0 (up {len(points_up)}, "
                                          f"down {len(points_down)})",
                                    empty_note="no Poincare crossings in the window")
        self.family_chart.set_data(analysis.family_curve(view))
        fill_table(self.table_family,
                   [[f"{row['amplitude_vy']:.6g}", f"{row['period_tu']:.6g}",
                     f"{row['planar_index']:.6g}", f"{row['vertical_index']:.6g}",
                     f"{row['closure']:.1e}", f"{row['excursion_du']:.4g}"]
                    for row in (view["analysis"].get("family") or {}).get("members", [])])
        self._render_study_table(view)

    def _render_trajectory(self, view: dict[str, Any]) -> None:
        from orbitopt.viz.multibody import analysis

        series = analysis.trajectory_series(view, self._frame())
        frame = "inertial" if self.frame_button.isChecked() else "synodic"
        self.trajectory_chart.set_data([(series["path"], _TRAJ)],
                                       primaries=series["primaries"],
                                       libration=analysis.libration_series(view)
                                       if frame == "synodic" else (),
                                       title=f"trajectory in the {frame} frame (z = 0)")

    def _render_study_table(self, view: dict[str, Any]) -> None:
        analysis_block = view["analysis"]
        system = analysis_block["system"]
        traj = analysis_block["trajectory"]
        critical = analysis_block["critical"]
        classification = analysis_block["classification"]
        spec = view["spec"]
        drift = traj["jacobi_drift"]
        verification = view["verification"] or {}
        fam = analysis_block.get("family")
        rows = [
            ["system", f"{system['system_id']} (mu = {system['mu']:.9g})"],
            ["DU", f"{system['du_km']:.6g} km"],
            ["TU", f"{system['tu_s']:.6g} s"],
            ["integration", (f"{spec.get('method')} rtol {spec['rtol']:.0e} "
                             f"atol {spec['atol']:.0e}, {traj['times_tu'][-1]:.4g} TU")],
            ["C_J (start)", f"{traj['c_jacobi']:.12g}"],
            ["Jacobi drift", f"{drift['max_abs_drift']:.3e} (rel {drift['max_relative_drift']:.3e})"],
            ["forbidden intrusion", f"{traj['forbidden_intrusion_du']:.3e} DU"],
            ["Hill regime", classification["regime"]],
            ["C(L1)", f"{critical['jacobi_c']['L1']:.9g}"],
            ["C(L2)", f"{critical['jacobi_c']['L2']:.9g}"],
            ["C(L3)", f"{critical['jacobi_c']['L3']:.9g}"],
            ["C(L4/L5)", f"{critical['jacobi_c']['L4']:.9g}"],
            ["Poincare crossings", str(len((analysis_block.get("poincare")
                                            or {"crossings": []})["crossings"]))],
            ["orbit family", "off" if not fam else
             f"{fam['point']} x {len(fam['members'])} members"],
            ["verification", str(verification.get("verdict", "unverified")).upper()],
        ]
        for check in verification.get("checks", []):
            rows.append([f"  {check['name']}",
                         ("PASS " if check["ok"] else "FAIL ") + check["detail"]])
        fill_table(self.table_study, rows)

    @property
    def busy(self) -> bool:
        return self._thread is not None

    def shutdown(self) -> None:
        """Stop the page's worker before the window closes."""
        if self._thread is not None:
            self._thread.requestInterruption()
            self._thread.quit()
            self._thread.wait(5000)
