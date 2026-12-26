"""The Arrival step of the mission card: fly the approach and the braking burn into the orbit at the target."""
from __future__ import annotations

from typing import Mapping

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from orbitopt.solve.arrival import DEFAULT_THRUST_N, THRUST_LIMITS_N, ArrivalRequest
from orbitopt.solve.arrival_commands import facts, verdict_text
from orbitopt.solve.launch import DEFAULT_ISP_S, ISP_LIMITS_S, MOST_PAYLOAD_KG
from orbitopt.viz.theme import DANGER, SUCCESS

from .ascent_panel import label_pairs
from .card import text_label
from .detail import fill_whole, plain_table, titled_card
from .launch_panel import number_field

EXAMPLE_MASS_KG = 1000.0


class ArrivalPanel(QWidget):
    arrive_requested = Signal(object)
    """An ``ArrivalRequest``."""
    scene_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._shown: Mapping | None = None
        self._filled: tuple | None = None
        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(14)
        page.addWidget(self._build_form())
        self.result, column = titled_card("The arrival")
        self.verdict = text_label(name="verdict")
        column.addWidget(self.verdict)
        self.fact_labels = label_pairs(column, 8)
        self.scene_button = QPushButton("Watch the whole mission")
        self.scene_button.setObjectName("primaryAction")
        self.scene_button.clicked.connect(self.scene_requested)
        row = QHBoxLayout()
        row.addWidget(self.scene_button)
        row.addStretch(1)
        column.addLayout(row)
        self.checks, column = titled_card("Checks of the arrival")
        self.checks_table = plain_table("Check", "Found", "Allowed")
        column.addWidget(self.checks_table)
        self.limits, column = titled_card("What is not modelled")
        self.not_modelled = text_label()
        column.addWidget(self.not_modelled)
        for frame in (self.result, self.checks, self.limits):
            page.addWidget(frame)

    def _build_form(self) -> QWidget:
        frame, column = titled_card("Fly the arrival")
        self.about = text_label()
        column.addWidget(self.about)
        self.mass = number_field(" kg", 1.0, MOST_PAYLOAD_KG, 100.0)
        self.thrust = number_field(" N", *THRUST_LIMITS_N, 100.0)
        self.isp = number_field(" s", *ISP_LIMITS_S, 5.0)
        self.tilt = number_field("°", 0.0, 180.0, 5.0)
        self.choose_tilt = QCheckBox("Choose the inclination")
        self.choose_tilt.setToolTip("Otherwise the orbit gets the smallest inclination that the approach allows")
        self.choose_tilt.toggled.connect(self.tilt.setEnabled)
        self.thrust.setValue(DEFAULT_THRUST_N)
        self.tilt.setValue(90.0)
        self.tilt.setEnabled(False)
        self.mass_label = text_label(name="fieldLabel")
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(4)
        for i, (label, field) in enumerate((
                (self.mass_label, self.mass),
                (text_label(f"Thrust of the engine ({DEFAULT_THRUST_N:,.0f} N is an assumption)", "fieldLabel"),
                 self.thrust),
                (text_label("Engine Isp", "fieldLabel"), self.isp), (self.choose_tilt, self.tilt))):
            grid.addWidget(label, 2 * (i // 2), i % 2)
            grid.addWidget(field, 2 * (i // 2) + 1, i % 2)
            grid.setColumnStretch(i % 2, 1)
        column.addLayout(grid)
        self.note = text_label(name="cardWarning")
        column.addWidget(self.note)
        self.button = QPushButton("Fly the arrival")
        self.button.setObjectName("primaryAction")
        self.button.clicked.connect(lambda: self.arrive_requested.emit(self.request()))
        row = QHBoxLayout()
        row.addWidget(self.button)
        row.addWidget(text_label("It takes up to a minute."), 1)
        column.addLayout(row)
        return frame

    def request(self) -> ArrivalRequest:
        return ArrivalRequest(self.mass.value(), self.thrust.value(), self.isp.value(),
                              self.tilt.value() if self.choose_tilt.isChecked() else None)

    def show_busy(self) -> None:
        """The next ``show_arrival`` says how it went."""
        self.button.setEnabled(False)
        self.button.setText("Flying…")

    def show_arrival(self, question: Mapping, found: Mapping) -> None:
        """``found`` is that of an ``Answer``."""
        record, craft = found["record"], found["spacecraft"]
        low, high = question["arrival_orbit_km"]
        self.about.setText(
            f"The route ends at the centre of {question['planets'][-1].capitalize()} with one instant burn. This flies "
            f"the approach beside it and a burn that takes time, into the orbit of {low:,.0f} by {high:,.0f} km that "
            "the question asks for.")
        self.mass_label.setText("Mass before the arrival" + ("" if craft else ". Plan a launch to know it"))
        # Only when something is new, or it would undo what the person is typing.
        filled = question["planets"], question["launch_from"], tuple(craft.items()), record and record["code"]
        if filled != self._filled:
            self._filled = filled
            asked = record["request"] if record else {}
            self.mass.setValue(asked.get("mass_kg", craft.get("mass_kg", EXAMPLE_MASS_KG)))
            self.isp.setValue(asked.get("isp_s", craft.get("isp_s", DEFAULT_ISP_S)))
            self.thrust.setValue(asked.get("thrust_n", DEFAULT_THRUST_N))
            self.choose_tilt.setChecked(asked.get("inclination_deg") is not None)
            if asked.get("inclination_deg") is not None:
                self.tilt.setValue(asked["inclination_deg"])
        self.button.setEnabled(True)
        self.button.setText("Fly the arrival")
        self.note.setText("The route or the launch is another one since the last time, so that arrival is not shown."
                          if found["state"] == "outdated" else "")
        self.note.setVisible(bool(self.note.text()))
        self.result.setVisible(record is not None)
        self.limits.setVisible(record is not None)
        self.checks.setVisible(bool(record and record["checks"]))
        if record is not None and record != self._shown:
            self._show_record(record)
        self._shown = record

    def _show_record(self, record: Mapping) -> None:
        self.verdict.setText(verdict_text(record))
        self.verdict.setStyleSheet(f"color: {SUCCESS if record['works'] else DANGER};")
        rows = facts(record)
        for i, pair in enumerate(self.fact_labels):
            for k, label in enumerate(pair):
                label.setVisible(i < len(rows))
                label.setText(rows[i][k] if i < len(rows) else "")
        self.scene_button.setVisible(bool(record["scene"]))
        fill_whole(self.checks_table, [[f"{'Passed' if check['passed'] else 'Failed'}: {check['name']}",
                                        check["found"], check["allowed"]] for check in record["checks"]])
        self.not_modelled.setText("\n".join(record["not_modelled"]))
