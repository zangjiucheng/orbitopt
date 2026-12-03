"""Poincare section charts (E17-08, task #520) -- plain QPainter, same house
rules as :mod:`orbitopt.viz.charts`: no chart library, one hue for magnitude
(the reference sequential blue), ink colours for text, dark surface.

* :class:`PoincareSectionChart` -- the return-map scatter itself, the plane's
  in-plane pair (``plot_axes`` of the section) on the axes, coloured by
  per-return Lyapunov growth, by escape time, or by manifold branch.
* :class:`PoincareSectionChart3D` -- the same points lifted to
  ``(q, qdot, log10 growth)`` on a rotatable wireframe box: the regular tori
  read as nested closed surfaces above the chaotic sea.

Both take a :class:`~orbitopt.astro.poincare.PoincareSectionDataset` (or
anything the workspace replay loaded with ``read_json_dataset``), so a chart
draws exactly what the strict-JSON artifact says -- the recomputed
integrity ledger rides the dataset, and the footer prints it.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPolygonF, QPainter, QPen
from PySide6.QtWidgets import QWidget

from orbitopt.astro.poincare import plot_axes
from orbitopt.viz.charts import _font, _ramp_rgb, nice_ticks
from orbitopt.viz.theme import (
    HAIRLINE, INK_MUTED, INK_PRIMARY, INK_SECONDARY,
)
from orbitopt.astro.poincare import _AXIS_INDEX

# manifold branch palette: unstable warm, stable cool, both bright enough
# to sit on the reference ramp without colliding with it
BRANCH_COLORS = {
    "unstable_plus": "#ff4d3d",
    "unstable_minus": "#f2704e",
    "stable_plus": "#35c48b",
    "stable_minus": "#6fd8b0",
}
COLOR_MODES = ("deviation", "escape_time", "branch")
_N_RAMP = 64


def _ramp_qcolors() -> list:
    rgb = _ramp_rgb(np.linspace(0.0, 1.0, _N_RAMP))
    return [QColor(int(r), int(g), int(b)) for r, g, b in rgb]


def _escape_qcolors() -> list:
    stops = ["#3a2a12", "#8a5a1c", "#f2c14e", "#ff8a3d", "#ff4d3d"]
    return [_mix(stops, k / (_N_RAMP - 1)) for k in range(_N_RAMP)]


def _mix(stops: list, t: float) -> QColor:
    u = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    k = min(int(u), len(stops) - 2)
    f = u - k
    a, b = QColor(stops[k]), QColor(stops[k + 1])
    return QColor(round(a.red() + (b.red() - a.red()) * f),
                  round(a.green() + (b.green() - a.green()) * f),
                  round(a.blue() + (b.blue() - a.blue()) * f))


def _point_batches(trajectories, mode: str, ramps):
    """[(QColor, np.ndarray of (x, y))] in fixed bin order -- batched so a
    100k-point section paints as 64 drawPoints calls, not 100k."""
    blue, amber = ramps
    neutral = QColor(INK_SECONDARY)
    by_color: dict = {}
    scale = _value_scale(trajectories, mode)
    for traj in trajectories:
        color = None
        if traj.group == "manifold":
            color = QColor(BRANCH_COLORS.get(traj.branch, INK_SECONDARY))
        elif mode == "branch":
            color = neutral
        pts = np.asarray([[p[0], p[1]] for p in _plot_pair(traj)])
        if color is not None:
            _append(by_color, color, pts)
            continue
        if mode == "escape_time":
            if traj.terminate != "escape":
                _append(by_color, neutral, pts)
                continue
            bins = [_bin01(traj.escape_time_tu, scale)] * len(pts)
        else:  # deviation
            vals = traj.deviation_log10
            if vals is None:
                _append(by_color, neutral, pts)
                continue
            bins = [_bin01(v, scale) for v in vals]
        for k, b in enumerate(bins):
            _append(by_color, (blue if mode == "deviation" else amber)[b],
                    pts[k:k + 1])
    return [(c, np.concatenate(p)) for _, (c, p) in sorted(by_color.items())]


def _append(by_color: dict, color, pt):
    by_color.setdefault(color.rgb(), [color, []])[1].append(pt)


def _plot_pair(traj):
    return [(p[0], p[1]) for p in traj.section_points()]


def _value_scale(trajectories, mode):
    vals = []
    for traj in trajectories:
        if traj.group == "manifold":
            continue
        if mode == "escape_time":
            if traj.terminate == "escape":
                vals.append(float(traj.escape_time_tu))
        elif traj.deviation_log10 is not None:
            vals.extend(traj.deviation_log10)
    if not vals:
        return (0.0, 1.0)
    lo, hi = min(vals), max(vals)
    return (lo, hi + 1e-12)


def _bin01(value: float, scale) -> int:
    lo, hi = scale
    t = (float(value) - lo) / (hi - lo)
    return min(max(int(t * _N_RAMP), 0), _N_RAMP - 1)


class _SectionChartBase(QWidget):
    dataset_changed = Signal()

    def __init__(self, dataset=None, *, color_mode: str = "deviation",
                 parent=None):
        super().__init__(parent)
        self._dataset = None
        self._mode = color_mode
        self.set_color_mode(color_mode)
        self.setMinimumSize(360, 300)
        if dataset is not None:
            self.set_dataset(dataset)

    def dataset(self):
        return self._dataset

    def color_mode(self) -> str:
        return self._mode

    def set_dataset(self, dataset) -> None:
        if dataset is None or not len(getattr(dataset, "trajectories", ())):
            raise ValueError("a section chart needs a non-empty "
                             "PoincareSectionDataset")
        if self._mode == "escape_time" and not any(
                t.terminate == "escape" for t in dataset.trajectories):
            raise ValueError("escape_time colouring needs at least one "
                             "escaping trajectory")
        self._dataset = dataset
        self.dataset_changed.emit()
        self.update()

    def set_color_mode(self, mode: str) -> None:
        if mode not in COLOR_MODES:
            raise ValueError(f"unknown colour mode {mode!r}, "
                             f"expected one of {COLOR_MODES}")
        self._mode = mode
        if self._dataset is not None:
            self.update()

    # -- shared chrome ------------------------------------------------------
    def _header(self, painter: QPainter, rect: QRectF) -> QRectF:
        d = self._dataset
        plane = d.plane
        title = (f"Poincare section  {plane.axis} = {plane.offset_du:g} DU, "
                 f"d{plane.axis}/dt {'>' if plane.direction > 0 else '<'} 0   "
                 f"|   C_J = {d.jacobi_c:.9f}")
        painter.setFont(_font(11, bold=True))
        painter.setPen(QPen(QColor(INK_PRIMARY)))
        painter.drawText(rect, Qt.AlignLeft | Qt.AlignTop, title)
        painter.setFont(_font(9))
        painter.setPen(QPen(QColor(INK_MUTED)))
        footer = (f"{len(d.trajectories)} trajectories, {d.n_points} points   |   "
                  f"max |plane residual| {d.max_plane_residual:.1e}   |   "
                  f"max |C - C0| {d.max_jacobi_deviation:.1e}   |   "
                  f"{d.provenance.generated_by}")
        painter.drawText(rect, Qt.AlignLeft | Qt.AlignBottom, footer)
        return rect.adjusted(0, 22, 0, -18)

    def paintEvent(self, event) -> None:
        if self._dataset is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        rect = self._header(painter, QRectF(self.rect()).adjusted(10, 6, -10, -6))
        self._plot(painter, rect)
        painter.end()

    def _plot(self, painter: QPainter, rect: QRectF) -> None:
        raise NotImplementedError


class PoincareSectionChart(_SectionChartBase):
    """2D return-map scatter with axes, ticks and a colour bar."""

    def _plot(self, painter: QPainter, rect: QRectF) -> None:
        d = self._dataset
        c1, v1, _, _ = plot_axes(d.plane)
        labels = (f"{c1} [DU]", f"{v1} [DU/TU]")
        ramps = (_ramp_qcolors(), _escape_qcolors())
        batches = _point_batches(d.trajectories, self._mode, ramps)
        if not batches:
            return
        xs = np.concatenate([p for _, p in batches])
        lo_x, hi_x = float(xs[:, 0].min()), float(xs[:, 0].max())
        lo_y, hi_y = float(xs[:, 1].min()), float(xs[:, 1].max())
        pad_x = max(hi_x - lo_x, 1e-12) * 0.04
        pad_y = max(hi_y - lo_y, 1e-12) * 0.04
        lo_x, hi_x = lo_x - pad_x, hi_x + pad_x
        lo_y, hi_y = lo_y - pad_y, hi_y + pad_y

        bar_w = 14.0 if self._mode != "branch" else 0.0
        plot = rect.adjusted(52, 6, -(10 + bar_w + (90 if any(
            t.group == "manifold" for t in d.trajectories) else 0)), -24)
        if plot.width() < 20 or plot.height() < 20:
            return

        def px(v): return plot.left() + (v - lo_x) / (hi_x - lo_x) * plot.width()
        def py(v): return plot.bottom() - (v - lo_y) / (hi_y - lo_y) * plot.height()

        painter.setPen(QPen(QColor(HAIRLINE)))
        painter.setFont(_font(9))
        for t in nice_ticks(lo_x, hi_x):
            painter.drawLine(QPointF(px(t), plot.top()),
                             QPointF(px(t), plot.bottom()))
            painter.setPen(QPen(QColor(INK_MUTED)))
            painter.drawText(QRectF(px(t) - 30, plot.bottom() + 3, 60, 14),
                             Qt.AlignHCenter | Qt.AlignTop, _tick_str(t))
            painter.setPen(QPen(QColor(HAIRLINE)))
        for t in nice_ticks(lo_y, hi_y):
            painter.drawLine(QPointF(plot.left(), py(t)),
                             QPointF(plot.right(), py(t)))
            painter.setPen(QPen(QColor(INK_MUTED)))
            painter.drawText(QRectF(plot.left() - 50, py(t) - 8, 46, 16),
                             Qt.AlignRight | Qt.AlignVCenter, _tick_str(t))
            painter.setPen(QPen(QColor(HAIRLINE)))
        painter.setPen(QPen(QColor(INK_MUTED)))
        painter.setFont(_font(10))
        painter.drawText(QRectF(plot.left(), plot.bottom() + 16,
                               plot.width(), 14), Qt.AlignHCenter, labels[0])
        painter.save()
        painter.translate(plot.left() - 40, plot.center().y())
        painter.rotate(-90)
        painter.drawText(QRectF(-plot.height() / 2, -7, plot.height(), 14),
                         Qt.AlignHCenter, labels[1])
        painter.restore()

        painter.setPen(Qt.NoPen)
        for color, pts in batches:
            painter.setBrush(color)
            painter.drawPoints([QPointF(px(a), py(b)) for a, b in pts])

        if bar_w:
            self._colorbar(painter, rect, ramps, bar_w)
        if any(t.group == "manifold" for t in d.trajectories):
            self._branch_legend(painter, rect)

    def _colorbar(self, painter, rect, ramps, bar_w):
        mode = self._mode
        scale = _value_scale(self._dataset.trajectories, mode)
        colors = ramps[0] if mode == "deviation" else ramps[1]
        x = rect.right() - (110 if any(t.group == "manifold"
                                       for t in self._dataset.trajectories)
                            else 0) - bar_w
        top, bot = rect.top() + 24, rect.top() + 24 + 120.0
        step = (bot - top) / _N_RAMP
        painter.setPen(Qt.NoPen)
        for k, c in enumerate(colors):
            painter.setBrush(c)
            painter.drawRect(QRectF(x, bot - (k + 1) * step, bar_w, step + 0.5))
        painter.setPen(QPen(QColor(INK_MUTED)))
        painter.setFont(_font(9))
        label_hi = "escape [TU]" if mode == "escape_time" else "log10 growth"
        painter.drawText(QRectF(x - 40, top - 16, bar_w + 80, 12),
                         Qt.AlignCenter, label_hi)
        painter.drawText(QRectF(x + bar_w + 4, top - 4, 70, 12),
                         Qt.AlignLeft | Qt.AlignTop, _tick_str(scale[1]))
        painter.drawText(QRectF(x + bar_w + 4, bot - 8, 70, 12),
                         Qt.AlignLeft, _tick_str(scale[0]))

    def _branch_legend(self, painter, rect):
        x = rect.right() - 96
        y = rect.bottom() - 16 * (len(BRANCH_COLORS) + 1) - 4
        painter.setFont(_font(9))
        present = {t.branch for t in self._dataset.trajectories
                   if t.group == "manifold"}
        painter.setPen(QPen(QColor(INK_MUTED)))
        painter.drawText(QRectF(x, y - 14, 96, 12), Qt.AlignLeft, "manifolds")
        for name, color in BRANCH_COLORS.items():
            if name not in present:
                continue
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(color))
            painter.drawEllipse(QPointF(x + 5, y + 6), 3.0, 3.0)
            painter.setPen(QPen(QColor(INK_SECONDARY)))
            painter.drawText(QRectF(x + 12, y, 84, 12), Qt.AlignLeft, name)
            painter.setPen(QPen(QColor(INK_MUTED)))
            y += 16


def _tick_str(t: float) -> str:
    if t == 0.0:
        return "0"
    a = abs(t)
    if a >= 1e4 or a < 1e-3:
        return f"{t:.1e}"
    return f"{t:.4g}"


class PoincareSectionChart3D(_SectionChartBase):
    """Orthographic (q, qdot, log10 growth) view on a wireframe box, drag to
    rotate. Tori stack as closed sheets; the chaotic sea fills between."""

    def __init__(self, dataset=None, *, parent=None):
        super().__init__(dataset, color_mode="deviation", parent=parent)
        self._yaw, self._pitch = 0.72, -0.42
        self._drag = None

    def _plot(self, painter: QPainter, rect: QRectF) -> None:
        d = self._dataset
        c1, v1, _, _ = plot_axes(d.plane)
        ax1, ax2 = _AXIS_INDEX[c1], 3 + _AXIS_INDEX[v1[1]]
        ramps = (_ramp_qcolors(), _escape_qcolors())
        dev = [t for t in d.trajectories if t.group == "manifold"
               or t.deviation_log10 is not None]
        if not dev:
            return
        rows = []
        for traj in dev:
            pts = np.asarray([[s[ax1], s[ax2]] for s in traj.states])
            if traj.group == "manifold":
                z = np.zeros(len(pts))
            else:
                z = np.asarray(traj.deviation_log10)
            rows.append((traj, pts, z))
        allp = np.vstack([p for _, p, _ in rows])
        allz = np.concatenate([z for _, _, z in rows])
        mins, maxs = allp.min(axis=0), allp.max(axis=0)
        z_lo, z_hi = float(allz.min()), float(allz.max()) + 1e-12
        ctr = (mins + maxs) / 2.0
        ext = (maxs - mins) / 2.0 * 1.08 + 1e-9

        def to_box(q, zz):
            u = (q[:, 0] - ctr[0]) / ext[0]
            v = (q[:, 1] - ctr[1]) / ext[1]
            w = (zz - z_lo) / (z_hi - z_lo) * 2.0 - 1.0
            return np.stack([u, v, w], axis=1)

        yaw, pitch = self._yaw, self._pitch
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        def project(P):
            x, y, z = P[:, 0], P[:, 1], P[:, 2]
            x1 = cy * x + sy * z
            z1 = -sy * x + cy * z
            y2 = cp * y - sp * z1
            return np.stack([x1, y2], axis=1)

        cx = rect.center().x()
        cy2 = rect.center().y() + 4
        r = min(rect.width(), rect.height()) * 0.34
        painter.setPen(QPen(QColor(HAIRLINE)))
        corners = {}
        for w in (-1.0, 1.0):
            zz = (z_lo + z_hi) / 2.0 + w * (z_hi - z_lo) / 2.0
            pts2 = np.array([[ctr[0] + ext[0] * a, ctr[1] + ext[1] * b]
                             for a in (-1, 1) for b in (-1, 1)])
            screen = project(to_box(pts2, np.full(4, zz))) * r
            corners[w] = [QPointF(cx + s[0], cy2 - s[1]) for s in screen]
            painter.drawPolyline(QPolygonF(corners[w]))
        for a in range(4):
            painter.drawLine(corners[-1.0][a], corners[1.0][a])

        dev_scale = _value_scale(d.trajectories, "deviation")
        painter.setPen(Qt.NoPen)
        for traj, pts, z in rows:
            if traj.group == "manifold":
                color = QColor(BRANCH_COLORS.get(traj.branch, INK_SECONDARY))
            else:
                color = ramps[0][_bin01(float(np.median(z)), dev_scale)]
            painter.setBrush(color)
            screen = project(to_box(pts, z)) * r
            painter.drawPoints([QPointF(cx + s[0], cy2 - s[1])
                                for s in screen])

    def mousePressEvent(self, event) -> None:
        self._drag = event.position()

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None:
            p = event.position()
            self._yaw += (p.x() - self._drag.x()) * 0.006
            self._pitch = min(max(self._pitch + (p.y() - self._drag.y()) * 0.006,
                                  -1.45), 1.45)
            self._drag = p
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        self._drag = None
