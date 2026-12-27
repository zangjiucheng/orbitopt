"""The card for a launch into an orbit around Earth: a form over one ``OrbitRequest``."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from PySide6.QtCore import QDate, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from orbitopt.launch.launch_sites import default_launch_sites, get_launch_site
from orbitopt.solve.launch import LaunchError
from orbitopt.solve.orbit import ORBIT_MODELS, REQUEST, RESULT, OrbitRequest, searches

from .card import mark_invalid, text_label
from .launch_panel import number_field
from .mission import site_label, time_note
from .solve_card import form_row

MOST_KM, MOST_PAYLOAD_KG = 40_000, 500_000


def example() -> OrbitRequest:
    """What the card opens with: an ordinary launch that works."""
    return OrbitRequest("cape-canaveral", "falcon-9", "200x200@51.6", str(date.today() + timedelta(days=30)), 5000.0)


class OrbitCard(QFrame):
    """``set_request`` fills the form and ``request`` reads it, so anything that can make an ``OrbitRequest`` can offer
    one here for the person to check. ``launch_requested`` carries the confirmed request."""

    launch_requested = Signal(object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setMaximumWidth(760)
        self._folder: Path | None = None
        self._filling = False
        column = QVBoxLayout(self)
        column.setContentsMargins(22, 18, 22, 20)
        column.setSpacing(12)
        column.addWidget(text_label("Launch to orbit", "runTitle"))
        column.addWidget(text_label("Plan an ascent to Earth orbit, verify the flight independently and view it in 3D. "
                                    "Runs locally without a model."))
        self.vehicle, self.site = QComboBox(), QComboBox()
        for key, model in ORBIT_MODELS.items():
            self.vehicle.addItem(model.name, key)
        for site in default_launch_sites():
            self.site.addItem(site_label(site.id), site.id)
        self.low, self.high = (number_field(" km", 100, MOST_KM, 10) for _ in range(2))
        self.inclination = number_field("°", 0, 180, 1)
        self.inclination.setDecimals(1)
        self.payload = number_field(" kg", 0, MOST_PAYLOAD_KG, 500)
        self.payload.setSpecialValueText("Maximize payload")
        self.day = QDateEdit()
        self.day.setDisplayFormat("yyyy-MM-dd")
        self.day.setCalendarPopup(True)
        for field, width in ((self.low, 110), (self.high, 110), (self.inclination, 110), (self.payload, 190),
                             (self.day, 150)):
            field.setFixedWidth(width)
        for field, label in ((self.low, "Lowest altitude"), (self.high, "Highest altitude"),
                             (self.inclination, "Inclination"), (self.payload, "Payload"),
                             (self.day, "Launch day, UTC"), (self.vehicle, "Rocket"), (self.site, "Launch site")):
            field.setAccessibleName(label)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(20)
        form.setVerticalSpacing(8)
        self.reach = text_label()
        for text, field in (("Rocket", self.vehicle), ("Launch from", self.site),
                            ("Altitude", form_row(self.low, "to", self.high)),
                            ("Inclination", form_row(self.inclination, self.reach)),
                            ("Payload", form_row(self.payload, "Set to 0 to maximize payload")),
                            ("Launch day, UTC", form_row(self.day))):
            label = text_label(text, "fieldLabel")
            label.setWordWrap(False)
            label.setMinimumHeight(28)
            form.addRow(label, field)
        column.addLayout(form)
        self.about = text_label()
        column.addWidget(self.about)
        self.summary = text_label(name="worstCase")
        column.addWidget(self.summary)
        self.warning = text_label(name="cardWarning")
        column.addWidget(self.warning)
        self.launch_button = QPushButton("Launch")
        self.launch_button.setObjectName("primaryAction")
        self.launch_button.clicked.connect(lambda: self.launch_requested.emit(self.request()))
        row = QHBoxLayout()
        row.addWidget(self.launch_button)
        self.chat_button = QPushButton("Change by chat")
        self.chat_button.setToolTip("Show this form as a script, with a chat that can change it")
        row.addWidget(self.chat_button)
        row.addStretch(1)
        column.addLayout(row)
        for box in (self.vehicle, self.site):
            box.currentIndexChanged.connect(self.refresh)
        for box in (self.low, self.high, self.inclination, self.payload):
            box.valueChanged.connect(self.refresh)
        self.day.dateChanged.connect(self.refresh)

    # ------------------------------------------------------------------------------------------- form and request
    def open(self, folder: Path, request: OrbitRequest | None = None) -> None:
        first, self._folder = self._folder is None, folder
        if request is not None or first:  # otherwise keep what the person was filling in
            self.set_request(request or example())
        self.refresh()

    def set_request(self, request: OrbitRequest) -> None:
        from orbitopt.flightlab.target_export import parse_orbit_spec

        low, high, inclination = parse_orbit_spec(request.orbit)
        self._filling = True
        if self.vehicle.findData(request.vehicle) < 0:  # a vehicle file, from the command line
            self.vehicle.addItem(Path(request.vehicle).stem, request.vehicle)
        self.vehicle.setCurrentIndex(self.vehicle.findData(request.vehicle))
        self.site.setCurrentIndex(self.site.findData(get_launch_site(request.site).id))
        self.low.setValue(low / 1000)
        self.high.setValue(high / 1000)
        self.inclination.setValue(inclination)
        self.payload.setValue(request.payload_kg or 0)
        self.day.setDate(QDate.fromString(request.date[:10], Qt.ISODate))
        self._filling = False
        self.refresh()

    def use(self, vehicle: str, site: str) -> None:
        """Choose this rocket or launch site, if it is not empty, and keep the rest of the form."""
        for box, key in ((self.vehicle, vehicle), (self.site, site)):
            if key:
                box.setCurrentIndex(box.findData(key))

    def request(self) -> OrbitRequest:
        return OrbitRequest(
            self.site.currentData(), self.vehicle.currentData(),
            f"{self.low.value():g}x{self.high.value():g}@{self.inclination.value():g}",
            self.day.date().toString(Qt.ISODate), self.payload.value() or None)

    # ------------------------------------------------------------------------------------------------- the notes
    def refresh(self) -> None:
        if self._filling or self._folder is None:
            return
        request, model = self.request(), ORBIT_MODELS.get(self.vehicle.currentData())
        bands = get_launch_site(request.site).reachable_inclination_intervals()
        self.reach.setText("This site reaches " + " and ".join(f"{low:.1f}° to {high:.1f}°" for low, high in bands))
        self.about.setText(model.match[0] if model else "")
        self.about.setVisible(model is not None)
        problem = ""
        unreachable = not any(low <= self.inclination.value() <= high for low, high in bands)
        reversed_bounds = self.low.value() > self.high.value()
        mark_invalid(self.inclination, unreachable)
        mark_invalid(self.low, reversed_bounds)
        mark_invalid(self.high, reversed_bounds)
        if unreachable:
            problem = "The rocket cannot reach this inclination from this launch site."
        elif reversed_bounds:
            problem = "The lowest altitude is above the highest."
        else:
            try:
                request.check()
            except LaunchError as error:
                problem = str(error)
        directory = self._folder / request.folder_name
        flown, begun = (directory / RESULT).exists(), (directory / REQUEST).exists()
        self.summary.setText("This launch was flown already." if flown else
                             "This launch was started before. Nothing was kept of it, or it is flying now." if begun
                             else time_note(searches(request.payload_kg)))
        self.summary.setVisible(not problem)
        self.warning.setText(problem)
        self.warning.setVisible(bool(problem))
        self.launch_button.setText("Show the result" if flown else "Launch")
        self.launch_button.setEnabled(not problem)
