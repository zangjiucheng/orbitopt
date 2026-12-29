"""Small reusable chrome widgets shared by the pixel-mission-control UI.

Kept as one module (not one file per widget) because there are only a few of
them and they're each a handful of lines -- this project's existing
convention is a few cohesive modules (icons.py bundles a dozen icon
functions the same way), not one file per tiny class.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from orbitopt.viz.theme import DANGER, INFO, INK_MUTED, SUCCESS, WARNING

# Every StatusBadge state maps to exactly one semantic color -- never an
# arbitrary per-badge choice (see design brief: "colour must carry meaning").
_STATE_COLORS = {
    "idle": INK_MUTED,
    "loading": INFO,
    "ready": SUCCESS,
    "verified": SUCCESS,
    "warning": WARNING,
    "failed": DANGER,
}
_PULSE_STATES = {"loading"}
_PULSE_INTERVAL_MS = 600  # a slow, single on/off blink -- not a continuous animation


class StatusBadge(QWidget):
    """A small state dot + uppercase label, e.g. "● READY". Text is always
    shown alongside the color (never color alone) so state reads correctly
    for anyone who can't distinguish the color (design brief section 13).
    The dot pulses gently only while in a "loading"-like state, and the
    timer driving that is stopped the rest of the time -- no idle repaint
    cost for a badge that's just sitting at READY/FAILED/etc."""

    _DOT = 7

    def __init__(self, state: str = "idle", text: str | None = None, parent=None):
        super().__init__(parent)
        self._state = state
        self._pulse_on = True
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        self._dot = QWidget()
        self._dot.setFixedSize(self._DOT, self._DOT)
        self._label = QLabel()
        self._label.setObjectName("statusBadgeText")
        layout.addWidget(self._dot, alignment=Qt.AlignVCenter)
        layout.addWidget(self._label, alignment=Qt.AlignVCenter)

        self._timer = QTimer(self)
        self._timer.setInterval(_PULSE_INTERVAL_MS)
        self._timer.timeout.connect(self._on_pulse)

        self._dot.paintEvent = self._paint_dot
        self.set_state(state, text)

    def set_state(self, state: str, text: str | None = None) -> None:
        self._state = state
        self._label.setText((text or state).upper())
        self._label.setStyleSheet(f"color: {_STATE_COLORS.get(state, INK_MUTED)};")
        if state in _PULSE_STATES:
            if not self._timer.isActive():
                self._pulse_on = True
                self._timer.start()
        else:
            self._timer.stop()
            self._pulse_on = True
        self._dot.update()

    def _on_pulse(self) -> None:
        self._pulse_on = not self._pulse_on
        self._dot.update()

    def _paint_dot(self, _event) -> None:
        painter = QPainter(self._dot)
        color = QColor(_STATE_COLORS.get(self._state, INK_MUTED))
        if self._state in _PULSE_STATES and not self._pulse_on:
            color.setAlpha(90)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawRect(0, 0, self._DOT, self._DOT)
        painter.end()


class MetricRow(QWidget):
    """One "LABEL ... VALUE UNIT" line -- the same shape as the body/maneuver
    stat rows already hand-built in app.py's info panel, formalized here for
    the new compute-status cluster so that one isn't duplicating ad hoc
    QHBoxLayout code a third time."""

    def __init__(self, label: str, value: str = "—", unit: str = "", parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._label = QLabel(label.upper())
        self._label.setObjectName("metricLabel")
        self._value = QLabel(value)
        self._value.setObjectName("metricValue")
        self._unit = QLabel(unit)
        self._unit.setObjectName("metricUnit")
        layout.addWidget(self._label)
        layout.addStretch(1)
        layout.addWidget(self._value)
        layout.addWidget(self._unit)

    def set_value(self, value: str, unit: str | None = None) -> None:
        self._value.setText(value)
        if unit is not None:
            self._unit.setText(unit)


class ElidedLabel(QLabel):
    """One line that elides (at ``mode``) instead of widening its page; ``text()`` keeps the whole line."""

    def __init__(self, text: str = "", mode: Qt.TextElideMode = Qt.ElideRight, parent=None):
        super().__init__(text, parent)
        self._mode = mode
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        rect = self.contentsRect()
        p.setPen(self.palette().color(QPalette.WindowText))
        p.drawText(rect, Qt.AlignLeft | Qt.AlignVCenter, self.fontMetrics().elidedText(self.text(), self._mode,
                                                                                      rect.width()))
        p.end()


def data_table(columns: list[str] | tuple[str, ...]) -> QTableWidget:
    """A read-only table whose columns size to their content; the free width stays empty, not one wide column."""
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(list(columns))
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeToContents)
    header.setStretchLastSection(False)
    header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    return table


def _is_number(text: str) -> bool:
    try:
        float(text.replace("−", "-"))
    except ValueError:
        return False
    return True


def fill_table(table: QTableWidget, rows: list[list[str]]) -> None:
    """Fill ``table`` with text rows: numbers right-aligned, a column whose first row is a number headed right."""
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            item = QTableWidgetItem(text)
            if _is_number(text):
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            table.setItem(r, c, item)
    for c in range(table.columnCount()):
        header = table.horizontalHeaderItem(c)
        if header is not None:
            numeric = bool(rows) and c < len(rows[0]) and _is_number(rows[0][c])
            header.setTextAlignment((Qt.AlignRight if numeric else Qt.AlignLeft) | Qt.AlignVCenter)


def repolish(widget: QWidget) -> None:
    """Apply the style sheet again after a name or property that it selects on has changed.

    ``setStyle(None)`` keeps the inherited style and polishes inside Qt. Asking for ``widget.style()`` is not safe:
    PySide keeps the wrapper of a layout item that Qt has deleted, and returns it for a style at the same address.
    """
    widget.setStyle(None)


def mark_next_step(buttons, current) -> None:
    """Give ``current`` (one of ``buttons``, or ``None``) the page's single primary style.

    The style is the ``primaryAction`` object name (``theme.WORKSPACE_QSS``);
    moving it re-polishes only the buttons whose name changed.
    """
    for button in buttons:
        name = "primaryAction" if button is current else ""
        if button.objectName() != name:
            button.setObjectName(name)
            repolish(button)
