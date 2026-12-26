"""One answered question on the Research page: the route and its cost first, then why to trust it and how far."""
from __future__ import annotations

import time

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from orbitopt.viz.theme import DANGER, INK_MUTED, INK_SECONDARY, SUCCESS, WARNING
from orbitopt.viz.ui_kit import ElidedLabel, StatusBadge

from .arrival_panel import ArrivalPanel
from .ascent_panel import AscentPanel
from .card import text_label
from .detail import BADGES, age, fill_whole, plain_table, titled_card
from .launch_panel import LaunchPanel
from .mission import ARRIVAL, ASCENT, LAUNCH, RELIABILITY, ROUTE, VIEW, mission_scene, mission_steps, short_name
from .mission import site_label, starts_at_earth
from .reliability_panel import ReliabilityPanel
from .runs import Answer, State

VERDICTS = {"passed": (SUCCESS, "Passed"), "failed": (DANGER, "Failed"), "not_checked": (WARNING, "Not checked")}


class AnswerDetail(QWidget):
    stop_requested = Signal()
    resume_requested = Signal()
    scene_requested = Signal(str, str)
    """The scene file and a name for it."""
    change_requested = Signal(object)
    """The question of this answer, as a dict."""
    launch_requested = Signal(object)
    compare_requested = Signal()
    fly_requested = Signal(str)
    """The name of the launch."""
    stop_flying_requested = Signal(str)
    assess_requested = Signal(object)
    """A ``ReliabilityRequest``."""
    arrive_requested = Signal(object)
    """An ``ArrivalRequest``."""
    flight_requested = Signal(str, str)
    """The directory of a Flight Lab run and a name for it."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._answer: Answer | None = None
        self.step = ROUTE
        page = QVBoxLayout(self)
        page.setContentsMargins(24, 18, 24, 24)
        page.setSpacing(14)
        page.addLayout(self._build_header())
        self.error = text_label(name="cardWarning")
        page.addWidget(self.error)
        self.progress = self._build_progress()
        page.addWidget(self.progress)
        self.nothing = text_label(name="cardWarning")
        page.addWidget(self.nothing)
        self.steps = self._build_steps()
        page.addWidget(self.steps)
        self.launch = LaunchPanel()
        self.launch.launch_requested.connect(self.launch_requested)
        self.launch.compare_requested.connect(self.compare_requested)
        self.launch.scene_requested.connect(self._open_scene)
        page.addWidget(self.launch)
        self.ascent = AscentPanel()
        self.ascent.fly_requested.connect(self.fly_requested)
        self.ascent.stop_requested.connect(self.stop_flying_requested)
        self.ascent.scene_requested.connect(self._open_scene)
        self.ascent.flight_requested.connect(self._open_flight)
        page.addWidget(self.ascent)
        self.reliability = ReliabilityPanel()
        self.reliability.assess_requested.connect(self.assess_requested)
        page.addWidget(self.reliability)
        self.arrival = ArrivalPanel()
        self.arrival.arrive_requested.connect(self.arrive_requested)
        self.arrival.scene_requested.connect(self._open_scene)
        page.addWidget(self.arrival)
        self.body = QWidget()
        page.addWidget(self.body)
        page.addStretch(1)
        grid = QGridLayout(self.body)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(14)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.addWidget(self._build_result(), 0, 0, 1, 2)
        frame, column = titled_card("The route")
        self.events = plain_table("Date", "Event", "Burn", "Altitude", wide=3)
        column.addWidget(self.events)
        grid.addWidget(frame, 1, 0, 1, 2)
        grid.addWidget(self._build_flight_check(), 2, 0)
        grid.addWidget(self._build_planet_check(), 2, 1)
        frame, column = titled_card("What is not modelled")
        self.not_modelled = text_label()
        column.addWidget(self.not_modelled)
        grid.addWidget(frame, 3, 0, 1, 2)

    # ------------------------------------------------------------------------------------------------- building
    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(12)
        names = QVBoxLayout()
        names.setSpacing(4)
        first = QHBoxLayout()
        first.setSpacing(12)
        self.title = ElidedLabel(mode=Qt.ElideMiddle)
        self.title.setObjectName("runTitle")
        self.badge = StatusBadge()
        first.addWidget(self.title, 1)
        first.addWidget(self.badge)
        names.addLayout(first)
        self.facts = text_label()
        names.addWidget(self.facts)
        row.addLayout(names, 1)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_requested)
        self.resume_button = QPushButton("Go on")
        self.resume_button.setObjectName("primaryAction")
        self.resume_button.clicked.connect(self.resume_requested)
        self.change_button = QPushButton("Change the question")
        self.change_button.clicked.connect(lambda: self.change_requested.emit(self._answer.record["question"]))
        self.scene_button = QPushButton("Open in 3D")
        self.scene_button.setObjectName("primaryAction")
        self.scene_button.clicked.connect(self._open_scene)
        for button in (self.stop_button, self.resume_button, self.change_button, self.scene_button):
            row.addWidget(button)
        return row

    def _build_steps(self) -> QFrame:
        """The mission from the route to the target."""
        frame = QFrame()
        frame.setObjectName("card")
        grid = QGridLayout(frame)
        grid.setContentsMargins(8, 6, 8, 8)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(0)
        self.step_buttons, self.step_states = {}, {}
        group = QButtonGroup(self)
        for i, name in enumerate((ROUTE, LAUNCH, ASCENT, VIEW, RELIABILITY, ARRIVAL)):
            title = self.step_buttons[name] = QPushButton(name)
            title.setObjectName("missionStep")
            title.setCheckable(name != VIEW)
            title.clicked.connect(self._open_scene if name == VIEW else lambda _=False, n=name: self.open_step(n))
            if name != VIEW:
                group.addButton(title)
            self.step_states[name] = text_label(name="missionState")
            grid.addWidget(title, 0, i)
            grid.addWidget(self.step_states[name], 1, i, Qt.AlignTop)
            grid.setColumnStretch(i, 1)
        return frame

    def _build_progress(self) -> QFrame:
        frame, column = titled_card("Independent searches")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(5)
        column.addWidget(self.bar)
        self.progress_text = text_label()
        column.addWidget(self.progress_text)
        return frame

    def _build_result(self) -> QFrame:
        frame, column = titled_card("Lowest cost found")
        grid = QGridLayout()
        grid.setHorizontalSpacing(28)
        grid.setVerticalSpacing(4)
        self.numbers: dict[str, QLabel] = {}
        for i, name in enumerate(("Total delta-v", "Flight time", "Launch", "Arrival")):
            self.numbers[name] = text_label("—", "bigNumber")
            grid.addWidget(text_label(name, "fieldLabel"), 0, i)
            grid.addWidget(self.numbers[name], 1, i)
        column.addLayout(grid)
        self.agreement = text_label(name="verdict")
        column.addWidget(self.agreement)
        self.spread = text_label()
        column.addWidget(self.spread)
        return frame

    def _build_flight_check(self) -> QFrame:
        frame, column = titled_card("Check: flown again numerically")
        self.flight_verdict = text_label(name="verdict")
        column.addWidget(self.flight_verdict)
        self.measures = plain_table("Largest error in", "Found", "Limit")
        column.addWidget(self.measures)
        column.addStretch(1)
        return frame

    def _build_planet_check(self) -> QFrame:
        frame, column = titled_card("Check: planet positions")
        self.planet_verdict = text_label(name="verdict")
        column.addWidget(self.planet_verdict)
        self.positions = plain_table("Encounter", "Apart, km", "Limit, km")
        column.addWidget(self.positions)
        column.addStretch(1)
        return frame

    # -------------------------------------------------------------------------------------------------- showing
    def open_step(self, step: str) -> None:
        self.step = step
        self._show_step()
        launches = self._answer.launches
        if step == LAUNCH and starts_at_earth(self._answer.record) and launches["options"] is None:
            self.compare_requested.emit()

    def _show_step(self) -> None:
        route = self._answer.route is not None
        self.steps.setVisible(route)
        self.body.setVisible(route and self.step == ROUTE)
        self.launch.setVisible(route and self.step == LAUNCH)
        self.ascent.setVisible(route and self.step == ASCENT)
        self.reliability.setVisible(route and self.step == RELIABILITY)
        self.arrival.setVisible(route and self.step == ARRIVAL)
        if route:
            self.step_buttons[self.step].setChecked(True)

    def _open_scene(self) -> None:
        launches, name = self._answer.launches["launches"], self._answer.name
        if launches and launches[0]["scene"]:
            name += f", from {site_label(launches[0]['request']['site'])}"
        self.scene_requested.emit(mission_scene(self._answer.record, launches, self._answer.arrival), name)

    def _open_flight(self, run: str) -> None:
        request = self._answer.launches["launches"][0]["request"]
        self.flight_requested.emit(run, f"{short_name(request['vehicle'])} class from {site_label(request['site'])}, "
                                        f"{self._answer.name}")

    def show_answer(self, answer: Answer) -> None:
        if self._answer is None or self._answer.directory != answer.directory:
            self.step = ROUTE
        self._answer, record = answer, answer.record
        closed, running = record.get("answer"), answer.state is State.RUNNING
        self.title.setText(record.get("title") or answer.name)
        self.title.setToolTip(str(answer.directory))
        self.badge.set_state(BADGES[answer.state], answer.state.value)
        self.facts.setText(self._facts(answer))
        self.stop_button.setVisible(running)
        self.stop_button.setEnabled(answer.can_stop)
        self.stop_button.setToolTip("Keeps the finished searches." if answer.can_stop else
                                    "This app did not start it. Stop it where it was started.")
        self.resume_button.setVisible(answer.state is State.INTERRUPTED)
        self.resume_button.setEnabled(True)
        self.change_button.setVisible(bool(record) and not running)
        self.scene_button.setVisible(bool(record.get("scene")))
        if answer.state is State.DAMAGED:
            self.error.setText(f"This directory cannot be read, so nothing is shown from it.\n{answer.error}")
        else:
            what = "Its launches cannot be read" if closed else "The last attempt ended with an error"
            self.error.setText(f"{what}: {answer.error}" if answer.error else "")
        self.error.setVisible(bool(self.error.text()))
        self.progress.setVisible(bool(record) and not closed)
        self._show_step()
        self.nothing.setVisible(bool(closed) and answer.route is None)
        if closed and answer.route is None:
            self.nothing.setText(f"{closed['agreement']['text']}\nAllow a longer launch window, more flight time or "
                                 "lower flybys, or try more effort.")
        if record and not closed:
            self._show_progress(answer)
        elif answer.route:
            self._show_route(answer)

    def show_busy(self, text: str) -> None:
        """A stop or resume is on its way; the next ``show_answer`` says how it went."""
        for button in (self.stop_button, self.resume_button):
            button.setEnabled(False)
        self.badge.set_state("loading", text)

    @staticmethod
    def _facts(answer: Answer) -> str:
        facts = []
        if answer.record:
            question = answer.record["question"]
            facts = [f"launch from {question['launch_from']} to {question['launch_to']}",
                     f"{question['effort']} effort"]
            if question["max_total_days"]:
                facts.append(f"at most {question['max_total_days']:,.0f} days")
        facts.append(f"asked {age(time.time() - answer.started)} ago")
        if answer.state is State.RUNNING and not answer.can_stop:
            facts.append("started outside this app")
        return "  ·  ".join(facts)

    def _show_progress(self, answer: Answer) -> None:
        done, wanted = len(answer.record["seeds"]), answer.record["seeds_wanted"]
        self.bar.setRange(0, wanted)
        self.bar.setValue(done)
        text = f"{done} of {wanted} searches done."
        if answer.lowest is not None:
            text += f" Lowest cost so far {answer.lowest:,.0f} m/s."
        if done == wanted:
            text += " Checking the best one."
        self.progress_text.setText(text)

    def _show_route(self, answer: Answer) -> None:
        for step in mission_steps(answer.record, answer.launches["launches"], answer.reliability,
                                  answer.arrival):
            label = self.step_states[step.name]
            label.setText(step.state)
            label.setStyleSheet(f"color: {DANGER if step.problem else INK_SECONDARY if step.works else INK_MUTED};")
        self.launch.show_launches(answer.record, answer.launches)
        self.ascent.show_ascent(answer.record, answer.launches)
        self.reliability.show_reliability(answer.reliability)
        self.arrival.show_arrival(answer.record["question"], answer.arrival)
        route, check, agreement = answer.route, answer.record["check"], answer.record["answer"]["agreement"]
        events = route["events"]
        for name, text in (("Total delta-v", f"{route['total_dv_m_s']:,.0f} m/s"),
                           ("Flight time", f"{route['flight_days'] / 365.25:.1f} years"),
                           ("Launch", events[0]["date"][:10]), ("Arrival", events[-1]["date"][:10])):
            self.numbers[name].setText(text)
        self.agreement.setText(agreement["text"])
        self.agreement.setStyleSheet(f"color: {SUCCESS if 2 * agreement['close'] >= agreement['seeds'] else WARNING};")
        self.spread.setText(f"Of {agreement['seeds']} searches {agreement['valid']} found a route that keeps the "
                            f"limits. Best {agreement['best_m_s']:,.0f}, median {agreement['median_m_s']:,.0f}, "
                            f"worst {agreement['worst_m_s']:,.0f} m/s. The lowest cost found is not a proven minimum.")
        fill_whole(self.events, [[event["date"][:10], f"{event['kind'].capitalize()}, {event['planet'].capitalize()}",
                                  f"{event['burn_m_s']:,.1f} m/s", _altitude(event)] for event in events])

        flight, planets = check["reflight"], check["planets"]
        _verdict(self.flight_verdict, flight["result"],
                 "Every leg was integrated around the Sun, and every burn and flyby rebuilt without the solver's "
                 "formulas." if flight["result"] == "passed" else "; ".join(flight["failures"]) + ".")
        fill_whole(self.measures, [[row["name"], f"{row['worst']:.2g} {row['unit']}", f"{row['limit']:g} {row['unit']}"]
                                   for row in flight["measures"]])
        _verdict(self.planet_verdict, planets["result"], planets["reason"] or
                 f"Compared with {planets['source']}. The limit is the planet's sphere of influence, which this model "
                 "treats as one point.")
        self.positions.setVisible(bool(planets["encounters"]))
        fill_whole(self.positions, [[f"{entry['planet'].capitalize()}, {entry['date'][:10]}",
                                     f"{entry['difference_km']:,.0f}", f"{entry['limit_km']:,.0f}"]
                                    for entry in planets["encounters"]])
        self.not_modelled.setText("\n".join(answer.record["answer"]["not_modelled"]))


def _verdict(label: QLabel, result: str, why: str) -> None:
    colour, word = VERDICTS[result]
    label.setText(f"{word}. {why}")
    label.setStyleSheet(f"color: {colour};")


def _altitude(event: dict) -> str:
    if event["kind"] == "launch":
        return "—"
    if event["kind"] == "arrival":
        return "orbit from {:,.0f} to {:,.0f} km".format(*event["orbit_km"])
    if event["altitude_km"] is None:
        return "no turn needed"
    return f"{event['altitude_km']:,.0f} km, at least {event['lowest_allowed_km']:,.0f}"
