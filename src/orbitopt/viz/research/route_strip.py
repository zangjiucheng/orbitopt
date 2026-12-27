"""A schematic of the requested encounters, before there is a trajectory."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QImage,
    QImageReader,
    QPainter,
    QPainterPath,
    QRadialGradient,
)
from PySide6.QtWidgets import QAbstractButton, QComboBox, QHBoxLayout, QWidget

from orbitopt.viz.scene import COLOR, RADIUS_DISPLAY, TEXTURE
from orbitopt.viz.theme import ACCENT_MID, INK_PRIMARY, INK_SECONDARY, SURFACE_HOVER


@lru_cache(maxsize=10)
def _texture(planet: str) -> QImage:
    """Decode small thumbnails only. Some installations omit the scene textures."""
    if planet not in TEXTURE:
        return QImage()
    reader = QImageReader(str(Path(__file__).parents[1] / "assets" / "textures" / TEXTURE[planet]))
    reader.setScaledSize(QSize(192, 96))
    return reader.read()


class _Stop(QAbstractButton):
    def __init__(self, field: QComboBox):
        super().__init__()
        self.field = field
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(76)
        self.clicked.connect(self._edit)

    def _edit(self):
        self.field.setFocus()
        self.field.showPopup()

    def refresh(self, first: bool, last: bool, number: int):
        self.first, self.last = first, last
        self.planet = self.field.currentData()
        self.setVisible(bool(self.planet))
        if self.planet:
            role = "departure" if first else "destination" if last else f"flyby {number}"
            self.setText(self.field.currentText())
            self.setAccessibleName(f"Change {role}: {self.text()}")
            self.setToolTip(self.accessibleName())
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        if self.underMouse() or self.hasFocus():
            painter.fillRect(self.rect(), QColor(SURFACE_HOVER))
        if self.hasFocus():
            painter.setPen(QColor(INK_PRIMARY))
            painter.drawRect(self.rect().adjusted(1, 1, -1, -1))

        x, y = self.width() / 2, 26
        radius = 8 + RADIUS_DISPLAY[self.planet] * 1.55
        painter.setPen(QColor(ACCENT_MID))
        if not self.first:
            painter.drawLine(QPointF(0, y), QPointF(x - radius - 6, y))
        if not self.last:
            painter.drawLine(QPointF(x + radius + 6, y), QPointF(self.width(), y))
            for dy in (-3, 3):
                painter.drawLine(QPointF(self.width() - 5, y + dy), QPointF(self.width() - 1, y))

        disk = QPainterPath()
        disk.addEllipse(QPointF(x, y), radius, radius)
        painter.save()
        painter.setClipPath(disk)
        painter.fillPath(disk, QColor(COLOR[self.planet]))
        image = _texture(self.planet)
        if not image.isNull():
            painter.drawImage(disk.boundingRect(), image, QRectF(48, 0, 96, 96))
        shade = QRadialGradient(x - radius * .45, y - radius * .35, radius * 1.55)
        shade.setColorAt(0, QColor(255, 255, 255, 55))
        shade.setColorAt(.48, QColor(0, 0, 0, 10))
        shade.setColorAt(1, QColor(0, 0, 0, 225))
        painter.fillPath(disk, shade)
        painter.restore()
        painter.setPen(QColor(INK_PRIMARY if self.first or self.last else INK_SECONDARY))
        painter.drawText(0, 49, self.width(), 22, Qt.AlignCenter, self.text())


class RouteStrip(QWidget):
    def __init__(self, fields: list[QComboBox]):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.stops = [_Stop(field) for field in fields]
        for stop in self.stops:
            row.addWidget(stop, 1)
        self.refresh()

    def refresh(self):
        number = 0
        for stop in self.stops:
            stop.refresh(stop is self.stops[0], stop is self.stops[-1], number)
            number += bool(stop.planet)
