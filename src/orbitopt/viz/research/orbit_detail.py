"""One launch into an orbit around Earth: how far the search is, what was flown, and the way to the 3D view."""
from __future__ import annotations

import time
from typing import Mapping

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QProgressBar, QPushButton, QVBoxLayout, QWidget

from orbitopt.viz.theme import DANGER, SUCCESS
from orbitopt.viz.ui_kit import ElidedLabel, StatusBadge

from .card import text_label
from .detail import BADGES, fill_whole, plain_table, titled_card
from .mission import ascent_gates, ascent_progress
from .runs import OrbitLaunch, State


def orbit_badge(launch: OrbitLaunch) -> tuple[str, str]:
    """The state of a ``StatusBadge`` and its text."""
    if launch.result:
        return ("ready", "works") if launch.result["works"] else ("warning", "does not work")
    return BADGES[launch.state], launch.state.value


class OrbitDetail(QWidget):
    scene_requested = Signal(str, str)
    flight_requested = Signal(str, str)
    stop_requested = Signal()
    resume_requested = Signal()
    change_requested = Signal(object)
    """The ``OrbitRequest`` to offer in the form."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._launch: OrbitLaunch | None = None
        page = QVBoxLayout(self)
        page.setContentsMargins(24, 18, 24, 24)
        page.setSpacing(14)
        head, names = QHBoxLayout(), QVBoxLayout()
        self.title = ElidedLabel()
        self.title.setObjectName("runTitle")
        self.facts = text_label()
        names.addWidget(self.title)
        names.addWidget(self.facts)
        self.badge = StatusBadge()
        self.change_button = QPushButton("Change it")
        self.change_button.setToolTip("Open the form with this launch, to fly another one")
        self.change_button.clicked.connect(lambda: self.change_requested.emit(self._launch.request))
        head.addLayout(names, 1)
        head.addWidget(self.badge)
        head.addWidget(self.change_button)
        page.addLayout(head)

        self.search, column = titled_card("The search")
        self.said = text_label()
        column.addWidget(self.said)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(5)
        column.addWidget(self.bar)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_requested)
        self.resume_button = QPushButton("Fly it again")
        self.resume_button.setObjectName("primaryAction")
        self.resume_button.clicked.connect(self.resume_requested)
        column.addLayout(_buttons(self.stop_button, self.resume_button))
        page.addWidget(self.search)

        self.flight, column = titled_card("The flight")
        self.verdict = text_label(name="verdict")
        column.addWidget(self.verdict)
        self.scene_button = QPushButton("Watch in 3D")
        self.scene_button.setObjectName("primaryAction")
        self.scene_button.clicked.connect(
            lambda: self.scene_requested.emit(self._launch.result["scene"], self._launch.name))
        self.flight_button = QPushButton("Open the flight in Runs")
        self.flight_button.setToolTip("Replay the ascent and see its telemetry")
        self.flight_button.clicked.connect(
            lambda: self.flight_requested.emit(self._launch.result["run"], self._launch.name))
        column.addLayout(_buttons(self.scene_button, self.flight_button))
        page.addWidget(self.flight)
        self.checks, column = titled_card("Checks of the flight")
        self.table = plain_table("Check", "Found", "Allowed")
        column.addWidget(self.table)
        page.addWidget(self.checks)
        self.model, column = titled_card("The rocket that was flown")
        self.notes = text_label()
        column.addWidget(self.notes)
        page.addWidget(self.model)
        page.addStretch(1)

    def show_launch(self, launch: OrbitLaunch) -> None:
        result = launch.result
        self.title.setText(launch.name)
        self.facts.setText(_facts(launch))
        self.badge.set_state(*orbit_badge(launch))
        self.change_button.setVisible(launch.request is not None)
        self.search.setVisible(result is None)
        for frame in (self.flight, self.checks, self.model):
            frame.setVisible(result is not None)
        if result is None:
            self._show_search(launch)
        elif self._launch is None or result != self._launch.result:
            self._show_result(result)
        self._launch = launch

    def show_busy(self, text: str) -> None:
        """A start or stop is on its way; the next ``show_launch`` says how it went."""
        self.badge.set_state("loading", text)
        for button in (self.stop_button, self.resume_button):
            button.setEnabled(False)

    def _show_search(self, launch: OrbitLaunch) -> None:
        flying = launch.state is State.RUNNING
        done, total, said = ascent_progress(launch.progress, time.time())
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        self.bar.setVisible(flying)
        self.said.setText(said if flying else launch.error or "The search was stopped. Nothing is kept of it.")
        self.stop_button.setVisible(flying)
        self.stop_button.setEnabled(launch.can_stop)
        self.stop_button.setToolTip("Nothing is kept of the search." if launch.can_stop else
                                    "This app did not start it. Stop it where it was started.")
        self.resume_button.setVisible(launch.state is State.INTERRUPTED)
        self.resume_button.setEnabled(True)

    def _show_result(self, result: Mapping) -> None:
        self.verdict.setText("The rocket reached the orbit and passed every check." if result["works"] else
                             "\n".join(["This launch does not work.", *result["problems"]]))
        self.verdict.setStyleSheet(f"color: {SUCCESS if result['works'] else DANGER};")
        self.scene_button.setVisible(bool(result["scene"]))
        self.flight_button.setVisible(bool(result["run"]))
        self.checks.setVisible(bool(result["gates"]))
        fill_whole(self.table, ascent_gates(result))
        self.model.setVisible(bool(result["model"]))
        self.notes.setText("\n".join(result["model"]["notes"]) if result["model"] else "")


def _facts(launch: OrbitLaunch) -> str:
    if launch.request is None:
        return str(launch.directory)
    asked = launch.request.payload_kg
    found = launch.result["payload_kg"] if launch.result and launch.result["works"] else None
    payload = (f"{asked:,.0f} kg payload" if asked is not None else
               f"most payload found {found:,.0f} kg" if found is not None else "search for the most payload")
    return f"{payload}  ·  liftoff {(launch.result or {}).get('liftoff_utc') or launch.request.date}"


def _buttons(*buttons: QPushButton) -> QHBoxLayout:
    row = QHBoxLayout()
    for button in buttons:
        row.addWidget(button)
    row.addStretch(1)
    return row
