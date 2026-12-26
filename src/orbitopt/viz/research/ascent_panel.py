"""The Ascent step of the mission card: fly the planned launch, watch the search, and see what the flight changed."""
from __future__ import annotations

import time
from typing import Mapping

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from orbitopt.viz.theme import DANGER, SUCCESS

from .card import text_label
from .detail import fill_whole, plain_table, titled_card
from .mission import (
    ascent_books, ascent_changes, ascent_gates, ascent_of, ascent_offer, ascent_progress, ascent_verdict, time_note)


class AscentPanel(QWidget):
    fly_requested = Signal(str)
    """The name of the launch."""
    stop_requested = Signal(str)
    scene_requested = Signal()
    flight_requested = Signal(str)
    """The directory of the flight."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._launch, self._flight, self._shown = "", None, None
        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(14)
        self.offer, self.result = self._build_offer(), self._build_result()
        self.changes, changes = self._build_table("What the flight changed", "", "Simple arc", "Flown")
        self.gates, gates = self._build_table("Checks of the flight", "Check", "Found", "Allowed")
        self.books, books = titled_card("The upper stage in the parking orbit")
        self.book_labels = label_pairs(books, 4)
        books.addWidget(text_label("The most payload keeps the whole mass of this flight in the parking orbit. It is "
                                   "an estimate, and a longer search may find a flight that leaves more."))
        self.changes_table, self.gates_table = changes, gates
        self.limits, limits = titled_card("What is not modelled")
        self.not_modelled = text_label()
        limits.addWidget(self.not_modelled)
        for frame in (self.offer, self.result, self.changes, self.books, self.gates, self.limits):
            page.addWidget(frame)

    # ------------------------------------------------------------------------------------------------- building
    def _build_offer(self) -> QWidget:
        frame, column = titled_card("Fly the ascent")
        self.about = text_label()
        column.addWidget(self.about)
        self.error = text_label(name="cardWarning")
        column.addWidget(self.error)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(5)
        column.addWidget(self.bar)
        self.progress = text_label()
        column.addWidget(self.progress)
        self.fly_button = QPushButton("Fly the ascent")
        self.fly_button.setObjectName("primaryAction")
        self.fly_button.clicked.connect(lambda: self.fly_requested.emit(self._launch))
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(lambda: self.stop_requested.emit(self._launch))
        self.time_note = text_label(time_note())
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(self.fly_button)
        row.addWidget(self.stop_button)
        row.addWidget(self.time_note, 1)
        row.addStretch(0)
        column.addLayout(row)
        return frame

    def _build_result(self) -> QWidget:
        frame, column = titled_card("The flight")
        self.verdict = text_label(name="verdict")
        column.addWidget(self.verdict)
        self.match = text_label()
        column.addWidget(self.match)
        self.scene_button = QPushButton("Watch from liftoff to arrival")
        self.scene_button.setObjectName("primaryAction")
        self.scene_button.clicked.connect(self.scene_requested)
        self.flight_button = QPushButton("Open the flight in Runs")
        self.flight_button.setToolTip("Replay the ascent and see its telemetry")
        self.flight_button.clicked.connect(lambda: self.flight_requested.emit(self._flight["run"]))
        row = QHBoxLayout()
        row.addWidget(self.scene_button)
        row.addWidget(self.flight_button)
        row.addStretch(1)
        column.addLayout(row)
        return frame

    @staticmethod
    def _build_table(title: str, *columns: str) -> tuple[QWidget, QWidget]:
        frame, column = titled_card(title)
        table = plain_table(*columns)
        column.addWidget(table)
        return frame, table

    # -------------------------------------------------------------------------------------------------- showing
    def show_ascent(self, record: Mapping, launches: Mapping) -> None:
        """``launches`` is that of an ``Answer``."""
        found = launches["launches"]
        ascent = ascent_of(found[0]) if found else {"state": "none", "record": None, "progress": None}
        text, possible = ascent_offer(record, found)
        flight, flying = ascent["record"] if possible else None, ascent["state"] == "flying"
        self._launch, self._flight = found[0]["name"] if found else "", flight
        self.offer.setVisible(flight is None or not flight["flown"])
        self.about.setText(text)
        self.error.setText(ascent.get("error", "") if possible else "")
        self.error.setVisible(bool(self.error.text()))
        self.fly_button.setText("Fly the ascent" if ascent["state"] == "none" else "Fly it again")
        self.fly_button.setEnabled(True)
        self.fly_button.setVisible(possible and not flying)
        self.time_note.setVisible(possible and not flying)
        for widget in (self.bar, self.progress, self.stop_button):
            widget.setVisible(flying)
        if flying:
            done, total, said = ascent_progress(ascent["progress"], time.time())
            self.bar.setRange(0, total)
            self.bar.setValue(done)
            self.progress.setText(said)
            self.stop_button.setEnabled(ascent.get("can_stop", False))
            self.stop_button.setToolTip("Nothing is kept of the ascent." if self.stop_button.isEnabled() else
                                        "This app did not start it. Stop it where it was started.")
        self.result.setVisible(flight is not None)
        whole = flight is not None and flight["flown"]
        for frame in (self.changes, self.gates, self.books, self.limits):
            frame.setVisible(whole)
        if flight is not None and flight != self._shown:
            self._show_flight(flight)
        self._shown = flight

    def show_busy(self, text: str) -> None:
        """A start or stop is on its way; the next ``show_ascent`` says how it went."""
        for button in (self.fly_button, self.stop_button):
            button.setEnabled(False)
        self.progress.setText(text)
        self.progress.setVisible(True)

    def _show_flight(self, flight: Mapping) -> None:
        self.verdict.setText(ascent_verdict(flight))
        self.verdict.setStyleSheet(f"color: {SUCCESS if flight['works'] else DANGER};")
        first = flight["model"]["match"][0]
        self.match.setText(first)
        self.scene_button.setVisible(bool(flight["scene"]))
        self.flight_button.setVisible(bool(flight["run"]))
        if flight["flown"]:
            fill_whole(self.changes_table, ascent_changes(flight))
            fill_whole(self.gates_table, ascent_gates(flight))
            for pair, texts in zip(self.book_labels, ascent_books(flight)):
                for label, text in zip(pair, texts):
                    label.setText(text)
            self.not_modelled.setText("\n".join(text for text in flight["not_modelled"] if text != first))


def label_pairs(column: QVBoxLayout, count: int) -> list[tuple[QLabel, QLabel]]:
    grid = QGridLayout()
    grid.setHorizontalSpacing(24)
    grid.setVerticalSpacing(4)
    pairs = []
    for i in range(count):
        pair = text_label(name="fieldLabel"), text_label(name="spendValue")
        for k, label in enumerate(pair):
            grid.addWidget(label, 2 * (i // 2) + k, i % 2)
        grid.setColumnStretch(i % 2, 1)
        pairs.append(pair)
    column.addLayout(grid)
    return pairs
