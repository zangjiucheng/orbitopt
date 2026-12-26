"""One resource of the tree on the Research page: a rocket, a launch site or a built-in mission, and what to do with
it."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from orbitopt.launch.launch_sites import get_launch_site
from orbitopt.solve.orbit import ORBIT_MODELS
from orbitopt.viz.ui_kit import ElidedLabel

from .card import text_label
from .detail import titled_card
from .tree import ROCKET, SITE


class ResourceDetail(QWidget):
    launch_requested = Signal(str, str)
    """A key of ``ORBIT_MODELS`` and the id of a launch site for the form. One of them is empty."""
    flown_requested = Signal(str)
    """The catalog name of a rocket, to set beside a flight."""
    mission_requested = Signal(str)
    """The title of a built-in mission, to open in 3D."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._kind = self._name = self._model = ""
        page = QVBoxLayout(self)
        page.setContentsMargins(24, 18, 24, 24)
        page.setSpacing(14)
        head, names = QHBoxLayout(), QVBoxLayout()
        self.title = ElidedLabel()
        self.title.setObjectName("runTitle")
        self.about = text_label()
        names.addWidget(self.title)
        names.addWidget(self.about)
        self.flown_button = QPushButton("Compare with a flight")
        self.flown_button.setToolTip("Set the declared masses and times beside what a flight did")
        self.flown_button.clicked.connect(lambda: self.flown_requested.emit(self._name))
        self.main_button = QPushButton()
        self.main_button.setObjectName("primaryAction")
        self.main_button.clicked.connect(self._go)
        head.addLayout(names, 1)
        head.addWidget(self.flown_button)
        head.addWidget(self.main_button)
        page.addLayout(head)
        self.site, column = titled_card("The site")
        self.facts = QGridLayout()
        self.facts.setHorizontalSpacing(24)
        self.facts.setVerticalSpacing(6)
        self.facts.setColumnStretch(1, 1)
        column.addLayout(self.facts)
        page.addWidget(self.site)
        self.vehicle = None  # drawn when the first rocket is shown
        page.addStretch(0)
        self._page = page

    def show_resource(self, kind: str, name: str) -> None:
        self._kind, self._name, self._model = kind, name, ""
        self.site.setVisible(kind == SITE)
        self.flown_button.setVisible(kind == ROCKET)
        if kind == ROCKET:
            self._model = next((key for key, model in ORBIT_MODELS.items() if model.vehicle_file == name), "")
            self._show_rocket(name)
        elif kind == SITE:
            self._show_site(name)
        else:
            self.title.setText(name)
            self.about.setText("A mission that comes with OrbitOpt. It opens in the 3D window, where it is computed "
                               "the first time.")
        if self.vehicle is not None:
            self.vehicle.setVisible(kind == ROCKET)
        self.main_button.setText("Open in 3D" if kind not in (ROCKET, SITE) else "Launch to orbit…")
        self.main_button.setVisible(kind != ROCKET or bool(self._model))

    def _show_rocket(self, name: str) -> None:
        from orbitopt.flightlab.ui.vehicle_page import VehiclePage
        from orbitopt.flightlab.vehicle_catalog import catalog_paths
        from orbitopt.flightlab.vehicle_view import load_vehicle_view

        if self.vehicle is None:
            self.vehicle = VehiclePage()
            for label in (self.vehicle.title_label, self.vehicle.readonly_label):
                label.hide()  # said above it
            self._page.insertWidget(2, self.vehicle, 1)
        self.title.setText(name.replace("_", " "))
        self.about.setText("What the vehicle file declares. A rocket is changed in its file."
                           if self._model else
                           "What the vehicle file declares. The form for a launch to orbit does not offer this rocket.")
        try:
            self.vehicle.set_vehicle(load_vehicle_view(name))
        except (OSError, ValueError, KeyError) as error:
            self.vehicle.clear()
            self.about.setText(f"The vehicle file {catalog_paths()[name]} cannot be read: {error}")

    def _show_site(self, name: str) -> None:
        site = get_launch_site(name)
        self.title.setText(site.name)
        self.about.setText(site.country)
        while self.facts.count():
            self.facts.takeAt(0).widget().deleteLater()
        spans = [f"{low:.1f}° to {high:.1f}°" for low, high in site.reachable_inclination_intervals()]
        rows = [("Latitude", f"{site.latitude_deg:.3f}°"), ("Longitude", f"{site.longitude_deg:.3f}°"),
                ("Altitude", f"{site.altitude_m:,.0f} m"),
                ("Launch directions, from north", " and ".join(
                    f"{low:g}° to {high:g}°" for low, high in site.azimuth_corridors_deg)),
                ("Inclinations it reaches", " and ".join(spans)),
                ("Speed from the Earth's rotation", f"{site.rotation_speed_gain_m_s:,.0f} m/s to the east")]
        for row, (label, value) in enumerate(rows):
            text = text_label(value, "spendValue")
            text.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.facts.addWidget(text_label(label, "fieldLabel"), row, 0, Qt.AlignTop)
            self.facts.addWidget(text, row, 1)

    def _go(self) -> None:
        if self._kind == ROCKET:
            self.launch_requested.emit(self._model, "")
        elif self._kind == SITE:
            self.launch_requested.emit("", self._name)
        else:
            self.mission_requested.emit(self._name)
