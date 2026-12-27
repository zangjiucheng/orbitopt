"""The solve card: a form over one ``TourQuestion``."""
from __future__ import annotations

from datetime import date
from itertools import pairwise
from pathlib import Path

from PySide6.QtCore import QDate, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDateEdit,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QMenu,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from orbitopt.solve import commands as solving
from orbitopt.solve.tour import (
    ARRIVAL_ORBIT_KM,
    EFFORTS,
    FIRST_DAY,
    FLYBY_ALTITUDE_KM,
    LAST_DAY,
    MAX_PLANETS,
    PLANETS,
    RADIUS_KM,
    QuestionError,
    TourQuestion,
    default_leg_days,
    sphere_of_influence_km,
)

from .card import mark_invalid, text_label
from .route_strip import RouteStrip

MAX_FLYBYS = MAX_PLANETS - 2
MOST_KM, MOST_DAYS = 99_999_999, 60_000
FIELDS = {"planets": "Route", "launch_from": "First launch day", "launch_to": "Last launch day",
          "leg_days": "Leg times", "max_total_days": "Longest flight", "flyby_altitude_km": "Lowest flyby",
          "arrival_orbit_km": "Arrival orbit"}


def example() -> TourQuestion:
    """What the card opens with: a tour to Jupiter in the next few years, small enough to answer quickly."""
    year = min(max(date.today().year + 1, FIRST_DAY.year), LAST_DAY.year - 30)
    return TourQuestion(("earth", "venus", "earth", "earth", "jupiter"), f"{year}-01-01", f"{year + 2}-12-31")


def _spin(suffix: str, most: int, least: int = 0, width: int = 118) -> QSpinBox:
    box = QSpinBox()
    box.setRange(least, most)
    box.setGroupSeparatorShown(True)
    box.setButtonSymbols(QAbstractSpinBox.NoButtons)
    box.setSuffix(suffix)
    box.setFixedWidth(width)
    return box


def _planet_box(empty: str = "") -> QComboBox:
    box = QComboBox()
    if empty:
        box.addItem(empty, None)
    for planet in PLANETS:
        box.addItem(planet.capitalize(), planet)
    return box


def _day_box() -> QDateEdit:
    box = QDateEdit()
    box.setDisplayFormat("yyyy-MM-dd")
    box.setCalendarPopup(True)
    box.setDateRange(QDate(FIRST_DAY.year, FIRST_DAY.month, FIRST_DAY.day),
                     QDate(LAST_DAY.year, LAST_DAY.month, LAST_DAY.day).addDays(-1))
    box.setFixedWidth(150)
    return box


class SolveCard(QFrame):
    """``set_question`` fills the form and ``question`` reads it, so anything that can make a ``TourQuestion`` can
    offer one here for the person to check. ``solve_requested`` carries the confirmed question."""

    solve_requested = Signal(object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setMaximumWidth(760)
        self._folder = Path()
        self._filling = False
        self._route: tuple[str, ...] = ()
        column = QVBoxLayout(self)
        column.setContentsMargins(22, 18, 22, 20)
        column.setSpacing(12)
        header = QHBoxLayout()
        header.addWidget(text_label("Solve a tour", "runTitle"), 1)
        self.direct_button = QPushButton("Remove flybys")
        self.direct_button.clicked.connect(self._toggle_direct)
        column.addLayout(header)
        column.addWidget(text_label("Select a planet to edit the route. Solve runs locally in minutes without a model."))

        self.start, self.target = _planet_box(), _planet_box()
        self.flybys = [_planet_box("Remove flyby") for _ in range(MAX_FLYBYS)]
        self._saved_flybys = None
        self.preview = RouteStrip([self.start, *self.flybys, self.target])
        self.preview.setObjectName("routeStrip")
        self.preview.setAttribute(Qt.WA_StyledBackground)
        column.addWidget(self.preview)
        self.start.setAccessibleName("Launch from")
        self.target.setAccessibleName("Destination")
        self._flyby_grid = QGridLayout()
        self._flyby_grid.setContentsMargins(0, 0, 0, 0)
        self._flyby_grid.setSpacing(6)
        self.add_flyby = QPushButton("Add flyby")
        self.add_flyby.setToolTip("Append a planet before the destination")
        menu = QMenu(self.add_flyby)
        for planet in PLANETS:
            menu.addAction(planet.capitalize()).setData(planet)
        menu.triggered.connect(lambda action: self._append_flyby(action.data()))
        self.add_flyby.setMenu(menu)
        header.addWidget(self.add_flyby)
        header.addWidget(self.direct_button)
        self.direct_note = text_label("Direct flight", "fieldLabel")
        self._flyby_grid.addWidget(self.direct_note, 0, 0)
        for i, box in enumerate(self.flybys):
            self._flyby_grid.addWidget(box, i // 3, i % 3)
        self.launch_from, self.launch_to = _day_box(), _day_box()
        self.longest = _spin(" days", MOST_DAYS, width=150)
        self.longest.setSpecialValueText("No limit")
        self.arrival = [_spin(" km", MOST_KM, width=150) for _ in range(2)]
        self.effort = QComboBox()
        for name, (seeds, _) in EFFORTS.items():
            self.effort.addItem(f"{name.capitalize()}, {seeds} searches", name)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(20)
        form.setVerticalSpacing(8)
        for text, field in (("Launch from", self.start), ("Flybys", self._flyby_grid), ("Go to", self.target),
                            ("Launch between", form_row(self.launch_from, "and", self.launch_to)),
                            ("Longest flight", self.longest),
                            ("Arrival orbit", form_row(self.arrival[0], "to", self.arrival[1], "altitude")),
                            ("Effort", self.effort)):
            label = text_label(text, "fieldLabel")
            label.setWordWrap(False)
            label.setMinimumHeight(28)
            form.addRow(label, field)
        column.addLayout(form)

        self.limits_button = QPushButton()
        self.limits_button.setCheckable(True)
        self.limits_button.toggled.connect(self._show_limits)
        row = QHBoxLayout()
        row.addWidget(self.limits_button)
        row.addStretch(1)
        column.addLayout(row)
        self.limits = QWidget()
        self._limit_rows = QGridLayout(self.limits)
        self._limit_rows.setContentsMargins(0, 0, 0, 0)
        self._limit_rows.setHorizontalSpacing(10)
        self._limit_rows.setVerticalSpacing(6)
        self._limit_rows.setColumnStretch(0, 1)
        for i, heading in enumerate(("Leg", "Shortest", "Longest", "Min. flyby altitude")):
            label = text_label(heading, "fieldLabel")
            self._limit_rows.addWidget(label, 0, i)
            if i == 3:
                self._altitude_heading = label
        self._legs = []
        for i in range(MAX_PLANETS - 1):
            name = text_label(name="fieldLabel")
            name.setWordWrap(False)
            widgets = (name, _spin(" days", MOST_DAYS, 1, 106), _spin(" days", MOST_DAYS, 1, 106),
                       _spin(" km", MOST_KM, width=134))
            for k, widget in enumerate(widgets):
                self._limit_rows.addWidget(widget, i + 1, k)
            self._legs.append(widgets)
        column.addWidget(self.limits)
        self._show_limits(False)

        self.summary = text_label()
        column.addWidget(self.summary)
        self.warning = text_label(name="cardWarning")
        column.addWidget(self.warning)
        row = QHBoxLayout()
        self.solve_button = QPushButton("Solve")
        self.solve_button.setObjectName("primaryAction")
        self.solve_button.clicked.connect(lambda: self.solve_requested.emit(self.question()))
        row.addWidget(self.solve_button)
        self.chat_button = QPushButton("Change by chat")
        self.chat_button.setToolTip("Show this form as a script, with a chat that can change it")
        row.addWidget(self.chat_button)
        row.addStretch(1)
        column.addLayout(row)

        for box in (self.start, self.target, *self.flybys):
            box.currentIndexChanged.connect(self._route_changed)
        for box in (self.launch_from, self.launch_to):
            box.dateChanged.connect(self.refresh)
        self.effort.currentIndexChanged.connect(self.refresh)
        for box in (self.longest, *self.arrival, *(box for row in self._legs for box in row[1:])):
            box.valueChanged.connect(self.refresh)

    # ------------------------------------------------------------------------------------------ form and question
    def open(self, folder: Path, question: TourQuestion | None = None) -> None:
        self._folder = folder
        if question is not None or not self._route:  # otherwise keep what the person was filling in
            self.set_question(question or example())
        self.refresh()

    def set_question(self, question: TourQuestion) -> None:
        self._saved_flybys = None
        self._filling = True
        self.start.setCurrentIndex(self.start.findData(question.planets[0]))
        self.target.setCurrentIndex(self.target.findData(question.planets[-1]))
        middle = question.planets[1:-1]
        for i, box in enumerate(self.flybys):
            box.setCurrentIndex(box.findData(middle[i]) if i < len(middle) else 0)
        self.launch_from.setDate(QDate.fromString(question.launch_from, Qt.ISODate))
        self.launch_to.setDate(QDate.fromString(question.launch_to, Qt.ISODate))
        self.longest.setValue(round(question.max_total_days or 0))
        self.effort.setCurrentIndex(self.effort.findData(question.effort))
        self._fill_limits(question.planets, question.leg_days, question.flyby_altitude_km, question.arrival_orbit_km)
        self._filling = False
        self.refresh()

    def question(self) -> TourQuestion:
        """The form as a question; ``QuestionError`` when a field is wrong."""
        planets = self._planets()
        legs = self._legs[:len(planets) - 1]
        return TourQuestion(
            planets, self.launch_from.date().toString(Qt.ISODate), self.launch_to.date().toString(Qt.ISODate),
            leg_days=tuple((low.value(), high.value()) for _, low, high, _ in legs),
            max_total_days=self.longest.value() or None,
            flyby_altitude_km=tuple(altitude.value() for *_, altitude in legs[:-1]),
            arrival_orbit_km=tuple(box.value() for box in self.arrival), effort=self.effort.currentData())

    def _planets(self) -> tuple[str, ...]:
        middle = [box.currentData() for box in self.flybys if box.currentData()]
        return (self.start.currentData(), *middle, self.target.currentData())

    def _append_flyby(self, planet: str) -> None:
        """Append in flight order even when an earlier slot was cleared."""
        active = [box.currentIndex() for box in self.flybys if box.currentData()]
        if len(active) == len(self.flybys):
            return
        self._filling = True
        for i, box in enumerate(self.flybys):
            box.setCurrentIndex(active[i] if i < len(active) else 0)
        added = self.flybys[len(active)]
        added.setCurrentIndex(added.findData(planet))
        self._filling = False
        self._route_changed()
        added.setFocus()

    def _layout_flybys(self) -> None:
        active = [box for box in self.flybys if box.currentData()]
        for box in self.flybys:
            box.setVisible(bool(box.currentData()))
        for i, box in enumerate(active):
            box.setAccessibleName(f"Flyby {i + 1}")
            box.setToolTip(f"Flyby {i + 1}. Choose another planet or Remove flyby.")
            self._flyby_grid.addWidget(box, i // 3, i % 3)
        count = len(active)
        self.add_flyby.setVisible(count < MAX_FLYBYS)
        self.direct_note.setVisible(not active)
        self._altitude_heading.setVisible(bool(active))

    def _toggle_direct(self) -> None:
        """Keep the exact slots and custom limits, even for repeated encounters."""
        self._filling = True
        if self._saved_flybys is None:
            self._saved_flybys = ([box.currentIndex() for box in self.flybys],
                                  [(lo.value(), hi.value()) for _, lo, hi, _ in self._legs[:len(self._route) - 1]],
                                  [alt.value() for *_, alt in self._legs[:len(self._route) - 2]])
            for box in self.flybys:
                box.setCurrentIndex(0)
            legs, altitudes = [default_leg_days(*self._planets())], []
        else:
            slots, legs, altitudes = self._saved_flybys
            self._saved_flybys = None
            for box, index in zip(self.flybys, slots):
                box.setCurrentIndex(index)
        self._fill_limits(self._planets(), legs, altitudes, [box.value() for box in self.arrival])
        self._filling = False
        self.refresh()

    def _route_changed(self) -> None:
        """New planets bring new default limits. A leg that is still there keeps what was typed for it."""
        if self._filling:
            return
        self._saved_flybys = None
        before, planets = self._route, self._planets()
        same_target = before[-1] == planets[-1]
        typed = {}
        for i, pair in enumerate(pairwise(before)):
            _, low, high, altitude = self._legs[i]
            minimum = altitude.value() if i < len(before) - 2 else None
            typed.setdefault(pair, []).append(((low.value(), high.value()), minimum))
        legs, altitudes = [], []
        for pair in pairwise(planets):
            leg, altitude = typed[pair].pop(0) if typed.get(pair) else (default_leg_days(*pair), None)
            legs.append(leg)
            altitudes.append(FLYBY_ALTITUDE_KM[pair[1]] if altitude is None else altitude)
        self._filling = True
        self._fill_limits(planets, legs, altitudes[:-1],
                          [box.value() for box in self.arrival] if same_target else ARRIVAL_ORBIT_KM[planets[-1]])
        self._filling = False
        self.refresh()

    def _fill_limits(self, planets, legs, altitudes, orbit) -> None:
        self._route = tuple(planets)
        self._layout_flybys()
        self.preview.refresh()
        self.direct_button.setVisible(bool(altitudes) or self._saved_flybys is not None)
        self.direct_button.setText("Restore flybys" if self._saved_flybys else "Remove flybys")
        for i, (name, low, high, altitude) in enumerate(self._legs):
            there, flyby = i < len(legs), i < len(altitudes)
            for widget in (name, low, high):
                widget.setVisible(there)
            altitude.setVisible(flyby)
            if there:
                leg = f"{i + 1}. {planets[i].capitalize()} to {planets[i + 1].capitalize()}"
                name.setText(leg)
                low.setAccessibleName(f"Leg {leg}, shortest time")
                high.setAccessibleName(f"Leg {leg}, longest time")
                altitude.setAccessibleName(f"Leg {leg}, minimum flyby altitude")
                low.setValue(round(legs[i][0]))
                high.setValue(round(legs[i][1]))
            if flyby:
                altitude.setValue(round(altitudes[i]))
        for box, value in zip(self.arrival, orbit):
            box.setValue(round(value))

    # ------------------------------------------------------------------------------------------------- the notes
    def _show_limits(self, shown: bool) -> None:
        self.limits.setVisible(shown)
        self.limits_button.setText("Hide leg and flyby limits" if shown else "Show leg and flyby limits")

    def refresh(self) -> None:
        if self._filling:
            return
        try:
            question = self.question()
        except QuestionError as error:
            self._mark_errors(error.problems)
            if {"leg_days", "flyby_altitude_km"} & set(error.problems):
                self.limits_button.setChecked(True)
            return self._show(problem="\n".join(f"{FIELDS.get(name, name)}: {text}."
                                                for name, text in error.problems.items()))
        self._mark_errors({})
        directory = self._folder / solving.default_name(question)
        if (directory / solving.ANSWER).exists():
            return self._show("An answer is already saved for these settings.", button="Show the answer")
        if (directory / solving.QUESTION).exists():
            return self._show("This search was started earlier. Continue from the saved progress.",
                              button="Go on")
        self._show(f"{question.seeds} independent searches for low delta-v. Agreement does not prove optimality.")

    def _mark_errors(self, problems: dict) -> None:
        for i, (_, low, high, altitude) in enumerate(self._legs):
            reversed_bounds = i < len(self._route) - 1 and low.value() > high.value()
            mark_invalid(low, reversed_bounds)
            mark_invalid(high, reversed_bounds)
            too_high = False
            if i < len(self._route) - 2:
                planet = self._route[i + 1]
                too_high = altitude.value() > sphere_of_influence_km(planet) - RADIUS_KM[planet]
            mark_invalid(altitude, too_high)
        for name, fields in (("launch_from", [self.launch_from]), ("launch_to", [self.launch_to]),
                             ("max_total_days", [self.longest]), ("arrival_orbit_km", self.arrival)):
            for field in fields:
                mark_invalid(field, name in problems)

    def _show(self, summary: str = "", problem: str = "", button: str = "Solve") -> None:
        self.summary.setText(summary)
        self.summary.setVisible(bool(summary))
        self.warning.setText(problem)
        self.warning.setVisible(bool(problem))
        self.solve_button.setText(button)
        self.solve_button.setEnabled(not problem)


def form_row(*parts: QWidget | str) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(8)
    for part in parts:
        if isinstance(part, str):
            part = text_label(part, "fieldLabel")
            part.setWordWrap(False)
        row.addWidget(part)
    row.addStretch(1)
    return row
