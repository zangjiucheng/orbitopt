"""The Reliability step of the mission card: fly the mission many times with errors, and see how often it works."""
from __future__ import annotations

from typing import Mapping

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from orbitopt.solve.reliability import (
    DEFAULT_RESERVE_M_S, ERROR_NAMES, FLOWN, MOST_RESERVE_M_S, SAMPLES_LIMITS, ReliabilityRequest, limits_text,
    reserve_text, success_text)
from orbitopt.viz.theme import INK_PRIMARY

from .card import text_label
from .detail import fill_whole, plain_table, titled_card
from .launch_panel import number_field


class ReliabilityPanel(QWidget):
    assess_requested = Signal(object)
    """A ``ReliabilityRequest``."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._shown: Mapping | None = None
        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(14)
        page.addWidget(self._build_form())
        self.result, column = titled_card("How often it stays on course")
        self.verdict = text_label(name="verdict")
        self.verdict.setStyleSheet(f"color: {INK_PRIMARY};")
        self.flown, self.mass = text_label(), text_label()
        self.needed = plain_table("Reserve that is enough for", "Corrections", wide=1)
        for widget in (self.verdict, self.flown, self.needed, self.mass):
            column.addWidget(widget)
        self.costs, column = titled_card("Where the corrections go")
        self.steps = plain_table("Corrections", "Half need less", "99% need less")
        self.alone = plain_table("One kind of error alone", "Reserve for 99% of flights", wide=1)
        column.addWidget(self.steps)
        column.addWidget(self.alone)
        self.heights, column = titled_card("How low it passes")
        self.passes = plain_table("Lowest altitude, km", "Planned", "99% of flights", "Atmosphere")
        column.addWidget(self.passes)
        self.low = text_label(name="cardWarning")
        column.addWidget(self.low)
        self.limits, column = titled_card("Where the errors come from, and what is not modelled")
        self.sources, self.not_modelled = text_label(), text_label()
        column.addWidget(self.sources)
        column.addWidget(self.not_modelled)
        self._cards = (self.result, self.costs, self.heights, self.limits)
        for frame in self._cards:
            page.addWidget(frame)

    def _build_form(self) -> QWidget:
        frame, column = titled_card("Fly it with errors")
        column.addWidget(text_label(
            "Flies the mission many times, each time with a slightly wrong launch, burns and navigation, and corrects "
            "its course five times on every leg. It takes some seconds."))
        self.reserve = number_field(" m/s", 0.0, MOST_RESERVE_M_S, 10.0)
        self.samples = number_field(" flights", *SAMPLES_LIMITS, 1000.0)
        self.reserve.setValue(DEFAULT_RESERVE_M_S)
        self.samples.setValue(ReliabilityRequest().samples)
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(4)
        for i, (text, field) in enumerate((
                (f"Reserve for corrections ({DEFAULT_RESERVE_M_S:g} is an assumption)", self.reserve),
                ("Number of flights", self.samples))):
            grid.addWidget(text_label(text, "fieldLabel"), 0, i)
            grid.addWidget(field, 1, i)
            grid.setColumnStretch(i, 1)
        column.addLayout(grid)
        self.note = text_label(name="cardWarning")
        column.addWidget(self.note)
        self.button = QPushButton("Fly them")
        self.button.setObjectName("primaryAction")
        self.button.clicked.connect(lambda: self.assess_requested.emit(self.request()))
        row = QHBoxLayout()
        row.addWidget(self.button)
        row.addStretch(1)
        column.addLayout(row)
        return frame

    def request(self) -> ReliabilityRequest:
        return ReliabilityRequest(self.reserve.value(), int(self.samples.value()))

    def show_busy(self) -> None:
        """The next ``show_reliability`` says how it went."""
        self.button.setEnabled(False)
        self.button.setText("Flying…")

    def show_reliability(self, found: Mapping) -> None:
        """``found`` is that of an ``Answer``."""
        record = found["record"]
        self.button.setEnabled(True)
        self.button.setText("Fly them")
        self.note.setText("The route or the launch is another one since the last time, so that result is not shown."
                          if found["state"] == "outdated" else "")
        self.note.setVisible(bool(self.note.text()))
        for frame in self._cards:
            frame.setVisible(record is not None)
        if record is not None and record != self._shown:
            self._show_record(record)
        self._shown = record

    def _show_record(self, record: Mapping) -> None:
        result, mass = record["result"], record["propellant"]
        self.reserve.setValue(record["request"]["reserve_m_s"])
        self.samples.setValue(record["request"]["samples"])
        self.verdict.setText(success_text(record))
        self.flown.setText(f"Flown: {FLOWN[record['mission']['from']]}.")
        self.mass.setText(f"The spacecraft has {mass['mass_at_target_kg']:,.0f} kg at the target, or "
                          f"{mass['with_reserve_spent_kg']:,.0f} kg when the whole reserve is spent." if mass else
                          "Plan a launch to see what the reserve weighs.")
        fill_whole(self.needed, [[f"{row['part']:.0%} of flights", reserve_text(row)] for row in result["needed_m_s"]])
        fill_whole(self.steps, [[row["what"].capitalize() if row["what"].startswith("into") else
                                 f"On the way {row['what']}", f"{row['median_m_s']:,.1f} m/s",
                                 f"{row['p99_m_s']:,.1f} m/s"] for row in result["steps"]])
        fill_whole(self.alone, [[ERROR_NAMES[row["error"]], reserve_text(row)] for row in result["alone"]])
        fill_whole(self.passes, [[row["planet"].capitalize(), f"{row['planned_km']:,.0f}",
                                  f"{row['low_km']:,.0f} to {row['high_km']:,.0f}", f"{row['atmosphere_km']:,.0f}"]
                                 for row in result["passes"]])
        self.low.setText(limits_text(record))
        self.low.setVisible(bool(self.low.text()))
        self.sources.setText("\n".join(record["sources"]))
        self.not_modelled.setText("Not modelled:\n" + "\n".join(record["not_modelled"]))
