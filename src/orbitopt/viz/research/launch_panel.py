"""The Launch step of the mission card: a form, every site with every rocket, and the launch that was planned."""
from __future__ import annotations

from typing import Mapping

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from orbitopt.launch.launch_sites import default_launch_sites
from orbitopt.launch.launch_vehicles import get_launch_vehicle, known_vehicles
from orbitopt.solve.launch import DEFAULT_ISP_S, ISP_LIMITS_S, MOST_PAYLOAD_KG, LaunchRequest, option_mark
from orbitopt.viz.theme import ACCENT_DIM, DANGER, INK_MUTED, INK_PRIMARY, SUCCESS

from .card import text_label
from .detail import fill_whole, plain_table, titled_card
from .mission import ONLY_EARTH, launch_facts, launch_notes, rotation_note, short_name, site_label, starts_at_earth

EXAMPLE = LaunchRequest("cape-canaveral", "falcon-heavy", 1000)
TABLE_NOTE = ("Most payload in kg to the C3 of this route. Grey does not work; point at it to see why. Click a figure "
              "to choose it. The figures are public estimates, corrected for the speed that Earth's rotation gives "
              "from this site in this direction.")


class LaunchPanel(QWidget):
    """``set_request`` fills the form and ``request`` reads it, so anything that can make a ``LaunchRequest`` can offer
    one here for the person to check."""

    launch_requested = Signal(object)
    compare_requested = Signal()
    scene_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._options: Mapping | None = None
        self._shown: tuple | None = None
        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(14)
        self.elsewhere = text_label(name="worstCase")
        page.addWidget(self.elsewhere)
        self.form, self.result, self.table_card = self._build_form(), self._build_result(), self._build_table()
        for frame in (self.form, self.result, self.table_card):
            page.addWidget(frame)
        self.set_request(EXAMPLE)

    # ------------------------------------------------------------------------------------------------- building
    def _build_form(self) -> QWidget:
        frame, column = titled_card("Launch this route")
        column.addWidget(text_label("Finds a launch window near the route's departure and solves the route again to "
                                    "depart with that launch. The original answer stays as it is."))
        self.site, self.vehicle = QComboBox(), QComboBox()
        for site in default_launch_sites():
            self.site.addItem(site_label(site.id), site.id)
            self.site.setItemData(self.site.count() - 1, site.name, Qt.ToolTipRole)
        for key in known_vehicles():
            self.vehicle.addItem(short_name(key), key)
            self.vehicle.setItemData(self.vehicle.count() - 1, get_launch_vehicle(key).name, Qt.ToolTipRole)
        self.payload = number_field(" kg", 1.0, MOST_PAYLOAD_KG, 100.0)
        self.isp = number_field(" s", *ISP_LIMITS_S, 5.0)
        self.isp.setToolTip("Specific impulse of the spacecraft's own engine. It flies every burn after the escape.")
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(4)
        for i, (text, field) in enumerate((("Launch site", self.site), ("Rocket", self.vehicle),
                                           ("Spacecraft mass", self.payload),
                                           (f"Engine Isp ({DEFAULT_ISP_S:g} s is an assumption)", self.isp))):
            grid.addWidget(text_label(text, "fieldLabel"), 2 * (i // 2), i % 2)
            grid.addWidget(field, 2 * (i // 2) + 1, i % 2)
            grid.setColumnStretch(i % 2, 1)
        column.addLayout(grid)
        self.launch_button = QPushButton("Plan the launch")
        self.launch_button.setObjectName("primaryAction")
        self.launch_button.clicked.connect(lambda: self.launch_requested.emit(self.request()))
        row = QHBoxLayout()
        row.setContentsMargins(0, 6, 0, 0)
        row.addWidget(self.launch_button)
        row.addStretch(1)
        column.addLayout(row)
        for box in (self.site, self.vehicle):
            box.currentIndexChanged.connect(self._show_table)
        self.payload.valueChanged.connect(self._show_table)
        return frame

    def _build_result(self) -> QWidget:
        frame, column = titled_card("")
        self.result_title = frame.findChild(type(self.elsewhere), "cardTitle")
        self.verdict = text_label(name="verdict")
        column.addWidget(self.verdict)
        self.facts = QGridLayout()
        self.facts.setHorizontalSpacing(24)
        self.facts.setVerticalSpacing(4)
        self.facts.setColumnStretch(0, 1)
        self.facts.setColumnStretch(1, 1)
        self.fact_labels = []
        for i in range(8):
            pair = text_label(name="fieldLabel"), text_label(name="spendValue")
            for k, label in enumerate(pair):
                self.facts.addWidget(label, 2 * (i // 2) + k, i % 2)
            self.fact_labels.append(pair)
        column.addLayout(self.facts)
        self.scene_button = QPushButton("Watch from liftoff to arrival")
        self.scene_button.setObjectName("primaryAction")
        self.scene_button.clicked.connect(self.scene_requested)
        row = QHBoxLayout()
        row.addWidget(self.scene_button)
        row.addStretch(1)
        column.addLayout(row)
        self.masses = plain_table("Burn of the spacecraft at", "Size", "Mass after it")
        column.addWidget(self.masses)
        self.notes = text_label()
        column.addWidget(self.notes)
        return frame

    def _build_table(self) -> QWidget:
        frame, column = titled_card("Every site and rocket")
        self.table_note = text_label()
        column.addWidget(self.table_note)
        self.table = plain_table("Site", *(short_name(key).replace(" ", "\n") for key in known_vehicles()))
        self.table.horizontalHeader().setMinimumSectionSize(48)
        for i in range(1, self.table.columnCount()):
            self.table.horizontalHeader().setSectionResizeMode(i, QHeaderView.ResizeToContents)
        self.table.cellClicked.connect(self._choose)
        column.addWidget(self.table)
        return frame

    # ------------------------------------------------------------------------------------------------- the form
    def set_request(self, request: LaunchRequest) -> None:
        self.site.setCurrentIndex(self.site.findData(request.site))
        self.vehicle.setCurrentIndex(self.vehicle.findData(request.vehicle))
        self.payload.setValue(request.payload_kg)
        self.isp.setValue(request.isp_s)

    def request(self) -> LaunchRequest:
        return LaunchRequest(self.site.currentData(), self.vehicle.currentData(), self.payload.value(),
                             self.isp.value())

    def _choose(self, row: int, column: int) -> None:
        self.site.setCurrentIndex(self.site.findData(self._options["sites"][row]["site"]))
        if column:
            self.vehicle.setCurrentIndex(column - 1)

    # -------------------------------------------------------------------------------------------------- showing
    def show_launches(self, record: Mapping, launches: Mapping) -> None:
        """``launches`` is that of an ``Answer``."""
        here = starts_at_earth(record)
        self.elsewhere.setVisible(not here)
        self.elsewhere.setText(ONLY_EARTH.format(planet=record["question"]["planets"][0].capitalize()))
        for frame in (self.form, self.table_card):
            frame.setVisible(here)
        self.launch_button.setEnabled(True)
        self.launch_button.setText("Plan the launch")
        newest = launches["launches"][0] if here and launches["launches"] else None
        self.result.setVisible(newest is not None)
        if (shown := (record["directory"], newest)) != self._shown:  # otherwise keep what the person is typing
            self._shown = shown
            if newest:
                self._show_result(newest)
                self.set_request(LaunchRequest.from_dict(newest["request"]))
        self._options = launches["options"]
        self._show_table()

    def show_busy(self) -> None:
        self.launch_button.setEnabled(False)
        self.launch_button.setText("Planning…")

    def _show_result(self, launched: Mapping) -> None:
        request, works = launched["request"], launched["works"]
        self.result_title.setText(f"{short_name(request['vehicle'])} from {site_label(request['site'])} with "
                                  f"{request['payload_kg']:,.0f} kg")
        self.verdict.setText("The launch and the route agree, and the rocket can do it." if works else
                             "This launch does not work.\n" + "\n".join(f"{text}." for text in launched["problems"]))
        self.verdict.setStyleSheet(f"color: {SUCCESS if works else DANGER};")
        facts = launch_facts(launched)
        for i, pair in enumerate(self.fact_labels):
            for label, text in zip(pair, facts[i] if i < len(facts) else ("", "")):
                label.setText(text)
                label.setVisible(bool(text))
        self.scene_button.setVisible(works)
        self.masses.setVisible(bool(facts))
        self.notes.setVisible(bool(facts))
        if facts:
            fill_whole(self.masses, [[row["planet"].capitalize(), f"{row['burn_m_s']:,.1f} m/s",
                                      f"{row['mass_after_kg']:,.0f} kg"] for row in launched["masses"]])
            self.notes.setText(launch_notes(launched))

    def _show_table(self) -> None:
        self.table.setVisible(self._options is not None)
        self.table_note.setText(TABLE_NOTE if self._options else "Comparing…")
        if not self._options:
            return
        payload, sites = self.payload.value(), self._options["sites"]
        self.table.setRowCount(len(sites))
        for r, site in enumerate(sites):
            name = QTableWidgetItem(site_label(site["site"]))
            name.setToolTip(site["problem"] or site["name"])
            self.table.setItem(r, 0, name)
            options = {option["vehicle"]: option for option in site["vehicles"]}
            for c, vehicle in enumerate(known_vehicles(), 1):
                option = options.get(vehicle)
                item = QTableWidgetItem("—" if option is None or option["max_payload_kg"] is None
                                        else f"{option['max_payload_kg']:,.0f}")
                works = option is not None and not option_mark(option, payload).endswith(("*", "figure"))
                item.setForeground(QColor(INK_PRIMARY if works else INK_MUTED))
                item.setToolTip(_why(site, option, payload))
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if (site["site"], vehicle) == (self.site.currentData(), self.vehicle.currentData()):
                    item.setBackground(QColor(ACCENT_DIM))
                self.table.setItem(r, c, item)
        height = self.table.horizontalHeader().sizeHint().height() + sum(map(self.table.rowHeight, range(len(sites))))
        self.table.setFixedHeight(height + 2 * self.table.frameWidth())


def _why(site: Mapping, option: Mapping | None, payload: float) -> str:
    if option is None:
        return site["problem"]
    lines = [f"{option['name']} from {site['name']}", f"Liftoff {option['liftoff'][:16].replace('T', ' ')} UTC, route "
             f"total {option['total_dv_m_s']:,.1f} m/s", *filter(None, [rotation_note(option)]), *option["problems"]]
    if (most := option["max_payload_kg"]) is not None and payload > most:
        lines.append(f"{payload:,.0f} kg is too heavy")
    return "\n".join(lines)


def number_field(suffix: str, low: float, high: float, step: float) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setDecimals(0)
    box.setRange(low, high)
    box.setSingleStep(step)
    box.setGroupSeparatorShown(True)
    box.setButtonSymbols(QAbstractSpinBox.NoButtons)
    box.setSuffix(suffix)
    return box
