"""Training score of every program in the order tried, with the best so far and the baseline."""
from __future__ import annotations

from itertools import accumulate

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen

from orbitopt.viz.charts import _CachedChart, _font, nice_ticks
from orbitopt.viz.theme import HAIRLINE, INFO, INK_MUTED, INK_PRIMARY, INK_SECONDARY, WARNING

from .runs import Attempt


class ScoreChart(_CachedChart):
    MARGINS = (52, 30, 18, 38)
    _TICK = 7  # height of the mark of a program without a score

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(230)
        self._attempts: tuple[Attempt, ...] = ()

    def set_attempts(self, attempts: tuple[Attempt, ...]) -> None:
        if attempts != self._attempts:
            self._attempts = attempts
            self.invalidate()

    def paint_static(self, p: QPainter) -> None:
        graded = [attempt for attempt in self._attempts if attempt.training is not None]
        if not graded:
            self._empty(p, "No program has been scored yet")
            return
        rect = self.plot_rect()
        scores = [attempt.training for attempt in graded]
        baseline, low, high = scores[0], min(scores), max(scores)
        pad = (high - low) * 0.1 or 0.05
        low, high = low - pad, high + pad
        last = max(self._attempts[-1].index, 1)

        def at(index: int, score: float) -> QPointF:
            return QPointF(rect.left() + rect.width() * index / last,
                           rect.bottom() - rect.height() * (score - low) / (high - low))

        p.setFont(_font(9))
        for score in nice_ticks(low, high, 5):
            y = at(0, score).y()
            p.setPen(QPen(QColor(HAIRLINE), 1, Qt.DotLine))
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            p.setPen(QColor(INK_MUTED))
            p.drawText(QRectF(0, y - 8, self.MARGINS[0] - 8, 16), Qt.AlignRight | Qt.AlignVCenter, f"{score:.3g}")
        for index in nice_ticks(0, last, min(last, 8)):
            if index == int(index):
                p.drawText(QRectF(at(int(index), low).x() - 30, rect.bottom() + 9, 60, 14), Qt.AlignCenter,
                           str(int(index)))
        p.drawText(QRectF(rect.left(), rect.bottom() + 22, rect.width(), 14), Qt.AlignCenter, "program")

        p.setPen(QPen(QColor(INK_MUTED), 1.2))
        for attempt in self._attempts:
            if attempt.training is None:
                x = at(attempt.index, low).x()
                p.drawLine(QPointF(x, rect.bottom()), QPointF(x, rect.bottom() - self._TICK))

        p.setPen(QPen(QColor(WARNING), 1.4, Qt.DashLine))
        p.drawLine(at(0, baseline), at(last, baseline))

        steps = QPainterPath(at(graded[0].index, baseline))
        best = list(accumulate(scores, max))
        for attempt, before, now in zip(graded[1:], best, best[1:]):
            steps.lineTo(at(attempt.index, before))
            steps.lineTo(at(attempt.index, now))
        steps.lineTo(at(last, best[-1]))
        p.setPen(QPen(QColor(INK_PRIMARY), 1.8))
        p.drawPath(steps)

        p.setPen(Qt.NoPen)
        p.setBrush(QColor(INFO))
        for attempt in graded:
            p.drawEllipse(at(attempt.index, attempt.training), 3.4, 3.4)
        self._legend(p)

    def _legend(self, p: QPainter) -> None:
        x, y = float(self.MARGINS[0]), 14.0
        for text, colour, pen in (("best so far", INK_PRIMARY, Qt.SolidLine), ("baseline", WARNING, Qt.DashLine),
                                  ("one program", INFO, None), ("not scored in full", INK_MUTED, "tick")):
            p.setBrush(Qt.NoBrush)
            if pen is None:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(colour))
                p.drawEllipse(QPointF(x + 8, y), 3.4, 3.4)
            elif pen == "tick":
                p.setPen(QPen(QColor(colour), 1.2))
                p.drawLine(QPointF(x + 8, y - 4), QPointF(x + 8, y + 3))
            else:
                p.setPen(QPen(QColor(colour), 1.8, pen))
                p.drawLine(QPointF(x, y), QPointF(x + 16, y))
            p.setPen(QColor(INK_SECONDARY))
            width = p.fontMetrics().horizontalAdvance(text)
            p.drawText(QRectF(x + 22, y - 8, width + 4, 16), Qt.AlignLeft | Qt.AlignVCenter, text)
            x += 22 + width + 22
