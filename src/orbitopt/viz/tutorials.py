"""Interactive in-app tutorials across Mission Control workspaces.

Every tutorial teaches on the live UI, checks real widget or model state before
advancing, and never submits a compute job, spends model tokens, or mutates
user entries when closed.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from orbitopt.viz.theme import (
    BG_VOID,
    HAIRLINE,
    INK_PRIMARY,
    INK_SECONDARY,
    PANEL,
    PANEL_RAISED,
    SURFACE_HOVER,
    WARNING,
)
from orbitopt.viz.workspace_nav import ENVIRONMENTS, MISSIONS, MULTIBODY, OPTIMIZE, RUNS

_BANNER_QSS = f"""
QFrame#tutorialBanner {{
    background: {PANEL};
    border-bottom: 1px solid {HAIRLINE};
}}
QFrame#tutorialBanner QLabel#tutorialTitle {{
    font-size: 13px;
    font-weight: 650;
    color: {INK_PRIMARY};
}}
QFrame#tutorialBanner QLabel#tutorialBody {{
    font-size: 12px;
    color: {INK_SECONDARY};
}}
QFrame#tutorialBanner QLabel#tutorialWarning {{
    font-size: 12.5px;
    color: {WARNING};
}}
QFrame#tutorialBanner QPushButton {{
    background: {PANEL_RAISED};
    border: 1px solid {HAIRLINE};
    color: {INK_PRIMARY};
    padding: 4px 10px;
    font-size: 12px;
}}
QFrame#tutorialBanner QPushButton:hover:enabled {{
    background: {SURFACE_HOVER};
}}
QFrame#tutorialBanner QPushButton:disabled {{
    color: {INK_SECONDARY};
    background: {BG_VOID};
}}
"""


@dataclass(frozen=True)
class TutorialStep:
    """One guided step in a live workspace tutorial."""

    title: str
    body: str
    next_label: str = "Next"
    check: Callable[[], str | None] | None = None
    on_enter: Callable[[], None] | None = None


@dataclass(frozen=True)
class TutorialSpec:
    """Definition of one interactive tutorial."""

    id: str
    name: str
    steps: tuple[TutorialStep, ...]


@dataclass(frozen=True)
class TutorialEntry:
    """Catalog entry shared by the Help menu and the command palette."""

    id: str
    menu_label: str
    palette_title: str
    palette_tip: str


TUTORIAL_CATALOG: tuple[TutorialEntry, ...] = (
    TutorialEntry("first_tour", "First Tour to Mars…", "First tour to Mars",
                  "guided quickstart in Research"),
    TutorialEntry("view_3d", "3D View, Timeline && Camera…", "3D view, timeline and camera",
                  "select bodies, camera controls, timeline and time warp"),
    TutorialEntry("mission_workflow", "Launch, Ascent && Arrival…", "Launch, ascent and arrival",
                  "full mission workflow from launch site to target arrival"),
    TutorialEntry("optimize", "Optimize from Plain Language…", "Optimize from plain language",
                  "compile a problem, verify all four statuses and replay"),
    TutorialEntry("chat", "Chat && Model Configuration…", "Chat and model configuration",
                  "Research YAML script, shared Connections and Review and start"),
    TutorialEntry("environment", "Environment Comparison…", "Environment comparison",
                  "compare force-model stacks, space weather and RIC divergence"),
    TutorialEntry("multibody", "Multi-body (CR3BP) Studies…", "Multi-body (CR3BP) studies",
                  "CR3BP propagation, synodic/inertial frames and orbit families"),
)


def _label(name: str) -> QLabel:
    label = QLabel()
    label.setObjectName(name)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return label


class TutorialBanner(QFrame):
    """Window-level tutorial banner that works across every Mission Control workspace."""

    closed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("tutorialBanner")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(_BANNER_QSS)
        self._spec: TutorialSpec | None = None
        self._teardown: list[Callable[[], None]] = []
        self.step = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 10, 20, 12)
        layout.setSpacing(6)
        row = QHBoxLayout()
        self.heading = _label("tutorialTitle")
        row.addWidget(self.heading, 1)
        self.back = QPushButton("Back")
        self.next_button = QPushButton()
        self.dismiss = QPushButton("Close tutorial")
        for button in (self.back, self.next_button, self.dismiss):
            row.addWidget(button)
        layout.addLayout(row)
        self.body = _label("tutorialBody")
        layout.addWidget(self.body)
        self.feedback = _label("tutorialWarning")
        self.feedback.hide()
        layout.addWidget(self.feedback)

        self.back.clicked.connect(self._prev)
        self.next_button.clicked.connect(self._next)
        self.dismiss.clicked.connect(self.close_tutorial)
        self.hide()

    @property
    def active_id(self) -> str | None:
        return self._spec.id if self._spec is not None and not self.isHidden() else None

    @property
    def step_count(self) -> int:
        return len(self._spec.steps) if self._spec is not None else 0

    def start(self, spec: TutorialSpec, teardown: Sequence[Callable[[], None]] = ()) -> None:
        self._run_teardown()
        self._spec = spec
        self._teardown = list(teardown)
        self.show_step(0)

    def show_step(self, step: int = 0) -> None:
        if self._spec is None:
            return
        total = len(self._spec.steps)
        step = max(0, min(step, total - 1))
        self.step = step
        current = self._spec.steps[step]
        if current.on_enter is not None:
            current.on_enter()
        self.heading.setText(f"{self._spec.name}   {step + 1} / {total}     {current.title}")
        self.body.setText(current.body)
        self.feedback.hide()
        self.back.setEnabled(step > 0)
        is_last = step == total - 1
        self.next_button.setText("Finish" if is_last else current.next_label)
        self.dismiss.setVisible(not is_last)
        self.show()

    def advance_to(self, step: int) -> None:
        if self._spec is not None and not self.isHidden() and self.step < step:
            self.show_step(step)

    def close_tutorial(self) -> None:
        self._run_teardown()
        self._spec = None
        self.step = 0
        self.feedback.hide()
        self.hide()
        self.closed.emit()

    def _prev(self) -> None:
        if self._spec is not None and self.step > 0:
            self.show_step(self.step - 1)

    def _next(self) -> None:
        if self._spec is None:
            return
        current = self._spec.steps[self.step]
        if current.check is not None:
            problem = current.check()
            if problem:
                self._problem(problem)
                return
        if self.step >= len(self._spec.steps) - 1:
            self.close_tutorial()
            return
        self.show_step(self.step + 1)

    def _problem(self, text: str) -> None:
        self.feedback.setText(text)
        self.feedback.show()

    def _run_teardown(self) -> None:
        callbacks, self._teardown = self._teardown, []
        for callback in callbacks:
            try:
                callback()
            except Exception:
                pass


def _disconnect(signal, slot) -> Callable[[], None]:
    def _undo() -> None:
        try:
            signal.disconnect(slot)
        except (TypeError, RuntimeError):
            pass

    return _undo


class _ShowWatcher(QObject):
    """Records when a dialog or widget is shown without intercepting the event."""

    def __init__(self, target: QObject, callback: Callable[[], None]):
        super().__init__(target)
        self._target = target
        self._callback = callback
        target.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        if watched is self._target and event.type() == QEvent.Type.Show:
            self._callback()
        return False

    def detach(self) -> None:
        try:
            self._target.removeEventFilter(self)
        except RuntimeError:
            pass


# ----------------------------------------------------------------- P0: 3D view
def build_view_3d_tutorial(window) -> tuple[TutorialSpec, list[Callable[[], None]]]:
    """Guide through body selection, camera controls, timeline scrubbing and time warp."""
    if window.state.scene is None or window._current_workspace() not in (MISSIONS, RUNS):
        window._on_workspace(MISSIONS)

    snapshot: dict[str, object] = {}

    def enter_camera() -> None:
        snapshot.setdefault("camera", (window._tracking, window._view_axis, window._view_negative))

    def enter_time() -> None:
        snapshot.setdefault("time", window.state.time)

    def enter_warp() -> None:
        win = window.timeline_bar.track.window
        snapshot.setdefault("warp", window.timeline_bar.warp)
        snapshot.setdefault("auto_slow", window.timeline_bar.auto_slow_btn.isChecked())
        snapshot.setdefault("span", win.span if win is not None else None)

    def check_body() -> str | None:
        if window.state.scene is None:
            return "Wait for a 3D mission scene to finish loading, then select a body."
        if window.state.selected_body_id is None:
            return "Select a body in the 3D view, the Bodies strip, or the Inspector (or press Tab)."
        return None

    def check_camera() -> str | None:
        if window.state.scene is None:
            return "Open a 3D mission scene first."
        current = (window._tracking, window._view_axis, window._view_negative)
        if window._tracking or current != snapshot.get("camera"):
            return None
        return "Click Track (or press T), or snap the camera with Top, Front, Side or Iso."

    def check_time() -> str | None:
        if window.state.timeline is None:
            return "Open a mission with a timeline first."
        initial = snapshot.get("time")
        if window._playing or (initial is not None and abs(window.state.time - initial) > 1e-9):
            return None
        return "Move the playhead by scrubbing the ruler, pressing Space, stepping an event, or typing a time with G."

    def check_warp() -> str | None:
        if window.state.timeline is None:
            return "Open a mission with a timeline first."
        bar = window.timeline_bar
        win = bar.track.window
        zoomed = win is not None and (not win.is_fit or (snapshot.get("span") is not None
                                                          and abs(win.span - snapshot["span"]) > 1e-9))
        warped = (snapshot.get("warp") is not None and abs(bar.warp - snapshot["warp"]) > 1e-9)
        auto_changed = bar.auto_slow_btn.isChecked() != snapshot.get("auto_slow")
        if zoomed or warped or auto_changed:
            return None
        return "Zoom the timeline with + (or =) or change Time Warp with » (or .)."

    spec = TutorialSpec(
        id="view_3d",
        name="3D view, timeline and camera",
        steps=(
            TutorialStep(
                "Select and focus a body",
                ("Click a body in the 3D view, the Bodies strip, or the Inspector on the right "
                 "(or press Tab / Shift+Tab to cycle focus). Command/Ctrl-click a second body to measure distance."),
                next_label="Check selection",
                check=check_body,
            ),
            TutorialStep(
                "Track and snap the camera",
                ("Click Track (or press T) to keep the selected body centered as time advances, or use "
                 "Top, Front, Side or Iso in the view bar (click the same preset again to flip it). "
                 "Press M to focus and R to reset the camera."),
                next_label="Check camera",
                check=check_camera,
                on_enter=enter_camera,
            ),
            TutorialStep(
                "Move through mission time",
                ("Press Space to play (Shift+Space plays backwards), click or drag the timeline ruler "
                 "(Shift-drag scrubs ten times finer), use Shift+Left/Right to step between events, "
                 "or press G and type a time such as +30s or T+1d 00:00:00."),
                next_label="Check time",
                check=check_time,
                on_enter=enter_time,
            ),
            TutorialStep(
                "Zoom the track and set time warp",
                ("Use + / - / Fit (or = / - / 0) to zoom the timeline track, and step Time Warp with "
                 "« / » (or , and .) from 0.1× to 10M×. Click 1× (or press /) for real time, and use "
                 "the clock icon to toggle auto-slow near events."),
                next_label="Check zoom & warp",
                check=check_warp,
                on_enter=enter_warp,
            ),
            TutorialStep(
                "Inspect maneuvers and verification",
                ("Open the Verification tab on the right (or click the verification badge) to inspect checks, "
                 "assumptions and tolerances. Press L to toggle flight data labels, I to hide the inspector, "
                 "and F1 anytime for the full shortcut list."),
            ),
        ),
    )
    return spec, []


# --------------------------------------------------------- P0: Launch -> Arrival
def build_mission_workflow_tutorial(window) -> tuple[TutorialSpec, list[Callable[[], None]]]:
    """Guide through Launch, Ascent, Reliability and Arrival on a solved Earth-departing tour."""
    from orbitopt.viz.research.mission import ARRIVAL, ASCENT, LAUNCH, starts_at_earth

    window._show_home()
    page = window.research_page

    def _earth_answer():
        if page.stack.currentWidget() is not page._answer_page:
            return None
        answer = page.answer._answer
        if answer is None or answer.route is None or not starts_at_earth(answer.record):
            return None
        return answer

    def check_launch_step() -> str | None:
        if _earth_answer() is None:
            return ("Select a solved tour that starts at Earth under Missions (for example from First Tour to Mars), "
                    "then click its Launch step.")
        if page.answer.step != LAUNCH:
            return "Expand your solved Earth mission in the tree on the left and click Launch."
        return None

    def check_launch_form() -> str | None:
        if problem := check_launch_step():
            return problem
        request = page.answer.launch.request()
        if not request.site or not request.vehicle or request.payload_kg <= 0 or request.isp_s <= 0:
            return "Choose a launch site, rocket, positive spacecraft mass and engine Isp."
        return None

    def check_ascent_step() -> str | None:
        if _earth_answer() is None:
            return "Keep your solved Earth mission selected in Research."
        if page.answer.step != ASCENT:
            return "Click Ascent under your mission in the tree on the left."
        return None

    def check_arrival_step() -> str | None:
        if _earth_answer() is None:
            return "Keep your solved Earth mission selected in Research."
        if page.answer.step != ARRIVAL:
            return "Click Arrival under your mission in the tree on the left."
        return None

    spec = TutorialSpec(
        id="mission_workflow",
        name="Launch, ascent and arrival",
        steps=(
            TutorialStep(
                "Open Launch on a solved Earth tour",
                ("In the tree on the left under Missions, expand a solved tour starting at Earth "
                 "(such as your Mars route from First Tour) and click Launch. "
                 "If you have no solved tour yet, run Help › Tutorials › First Tour to Mars first."),
                next_label="Check Launch open",
                check=check_launch_step,
            ),
            TutorialStep(
                "Choose a launch site, rocket and mass",
                ("Compare options in Every site and rocket below — grey cells cannot reach this route's C3 "
                 "(hover a cell to see why; click a figure to select it). Check Launch site, Rocket, "
                 "Spacecraft mass and Engine Isp, then click Plan the launch when ready."),
                next_label="Check launch settings",
                check=check_launch_form,
            ),
            TutorialStep(
                "Open the Ascent step",
                ("Click Ascent under your mission in the tree. After a launch is planned, Fly the ascent "
                 "flies a closed-loop ascent to the parking orbit and checks stage handoffs, payload mass "
                 "and flight gates, with Open the flight for telemetry."),
                next_label="Check Ascent open",
                check=check_ascent_step,
            ),
            TutorialStep(
                "Check Reliability and open Arrival",
                ("Click Arrival under your mission in the tree. (You can also open Reliability at any time "
                 "and click Fly them to run Monte Carlo dispersion flights for course-correction reserves.)"),
                next_label="Check Arrival open",
                check=check_arrival_step,
            ),
            TutorialStep(
                "Review arrival burn and full mission",
                ("Check Mass before the arrival, Thrust of the engine, Engine Isp and optional inclination, "
                 "then click Fly the arrival to simulate the finite-burn capture into your target orbit. "
                 "Use Watch the whole mission or 3D view to replay from liftoff to arrival."),
            ),
        ),
    )
    return spec, []


# --------------------------------------------------------------- P1: Optimize
def build_optimize_tutorial(window) -> tuple[TutorialSpec, list[Callable[[], None]]]:
    """Guide through Optimize: Statement -> Compile -> Problem -> Solve -> 4-status Verification & Replay."""
    window._on_workspace(OPTIMIZE)
    workspace = window.optimize_workspace
    if workspace is None or workspace.session is None:
        spec = TutorialSpec(
            id="optimize",
            name="Optimize from plain language",
            steps=(
                TutorialStep(
                    "Install the agent extras",
                    ("The Optimize workspace needs the optional agent extras to compile and solve problems. "
                     "Install them in your checkout with: pip install -e '.[agent]' — then reopen this tutorial."),
                ),
            ),
        )
        return spec, []

    from orbitopt.viz.optimize.session import Phase

    session = workspace.session
    teardown: list[Callable[[], None]] = []

    def on_session_change() -> None:
        if window.tutorial_banner.active_id == "optimize" and window.tutorial_banner.step == 3:
            if session.phase in (Phase.FINISHED, Phase.REPLAY):
                window.tutorial_banner.advance_to(4)

    session.subscribe(on_session_change)

    def _unsubscribe() -> None:
        if on_session_change in session._listeners:
            session._listeners.remove(on_session_change)

    teardown.append(_unsubscribe)

    def check_statement() -> str | None:
        if window._current_workspace() != OPTIMIZE:
            window._on_workspace(OPTIMIZE)
        if session.prompt.strip() or session.draft is not None:
            return None
        return "Pick a bundled example on the Optimize start page, or open Statement and enter a problem description."

    def check_compiled() -> str | None:
        if session.phase == Phase.COMPILING:
            return "Wait for Compile to finish, then click Check compiled problem again."
        if session.draft is None:
            return "Click Compile at the top right (or press Ctrl/Cmd+Return) to compile the statement into math."
        return None

    def check_problem() -> str | None:
        if session.phase == Phase.CLARIFYING:
            return "Answer the compiler's clarification questions and click Answer and compile (or finish the draft in Problem)."
        if session.draft is None or not session.draft.valid:
            return "Open Problem in the tree and resolve any validation errors before solving."
        return None

    spec = TutorialSpec(
        id="optimize",
        name="Optimize from plain language",
        steps=(
            TutorialStep(
                "Pick an example or describe a problem",
                ("On the Optimize start page, pick a bundled example (such as the bounded convex QP) "
                 "or open Statement and type a problem. With Offline mock in Preferences, bundled examples "
                 "compile and solve with no API key."),
                next_label="Check statement",
                check=check_statement,
            ),
            TutorialStep(
                "Compile into the math IR",
                ("Click Compile at the top right (or press Ctrl/Cmd+Return) to turn the statement into a "
                 "structured optimization problem. If the compiler asks for missing data, answer the question "
                 "and click Answer and compile."),
                next_label="Check compiled problem",
                check=check_compiled,
            ),
            TutorialStep(
                "Review the Problem and origins",
                ("Inspect Problem in the tree: check the rendered objective, constraints, bounds, problem class, "
                 "and whether each line came from the user or the compiler. Edit any parameter directly if needed."),
                next_label="Check valid problem",
                check=check_problem,
            ),
            TutorialStep(
                "Confirm and solve",
                ("Click Confirm and solve at the top right to run the bounded solver and verification guard, "
                 "or click Preview verification guide to read how results are graded without running now."),
                next_label="Preview verification guide",
            ),
            TutorialStep(
                "Read all four verification statuses and Replay",
                ("Open the Verification dock or click the verification chip. Read all four statuses separately "
                 "(Solver converged, Constraints satisfied, Independently verified, Optimality certified) and "
                 "the VerificationClaim. Use Replay anytime to re-check from stored bytes without a model call, "
                 "or explore + Add uncertainty and Library › Science studies."),
            ),
        ),
    )
    return spec, teardown


# --------------------------------------------------------- P1: Chat & models
def build_chat_tutorial(window) -> tuple[TutorialSpec, list[Callable[[], None]]]:
    """Guide through Research YAML script, shared Connections/Preferences, budgets and Review and start."""
    from orbitopt.viz.research.script import ScriptError, parse

    window._show_home()
    page = window.research_page
    if page.stack.currentWidget() is not page.script_page:
        page.open_script()

    prefs_seen = [window.preferences.isVisible()]
    watcher = _ShowWatcher(window.preferences, lambda: prefs_seen.__setitem__(0, True))
    teardown: list[Callable[[], None]] = [watcher.detach]

    def on_reviewed(_task) -> None:
        if window.tutorial_banner.active_id == "chat" and window.tutorial_banner.step == 2:
            window.tutorial_banner.advance_to(3)

    page.script_page.review_requested.connect(on_reviewed)
    teardown.append(_disconnect(page.script_page.review_requested, on_reviewed))

    def _valid_script() -> str | None:
        try:
            parse(page.script_page.script.edit.toPlainText())
        except ScriptError as exc:
            return f"Fix the YAML script first: {exc}"
        return None

    def check_script() -> str | None:
        if page.stack.currentWidget() is not page.script_page:
            return "Open Research › New › Set up by chat to view the task script beside the chat panel."
        return _valid_script()

    def check_connections() -> str | None:
        if prefs_seen[0] or window.preferences.isVisible():
            return None
        if window.optimize_workspace is not None and window.optimize_workspace.session is None:
            return None
        return ("Click Connections… in the chat panel (or press Cmd/Ctrl+,) to inspect Preferences › Connection. "
                "No API key is required to continue.")

    def check_budgets() -> str | None:
        if page.stack.currentWidget() is page.script_page:
            return _valid_script()
        return None

    spec = TutorialSpec(
        id="chat",
        name="Chat and model configuration",
        steps=(
            TutorialStep(
                "Inspect the task script beside Chat",
                ("Research › New › Set up by chat (or Change by chat inside any form) edits one YAML task: "
                 "method, tour or orbit. Chat can propose edits with marked diff lines, never start work. "
                 "You can also edit the YAML directly without any model."),
                next_label="Check script",
                check=check_script,
            ),
            TutorialStep(
                "Review Connections and shared providers",
                ("Click Connections… in the chat panel (or press Cmd/Ctrl+,) to open Preferences › Connection. "
                 "This provider is shared by Research and Optimize: Offline mock disables live Research chat, "
                 "Environment (LLM_*) uses LLM_* variables, and keyed providers read LLM_API_KEY at call time."),
                next_label="Check Connections",
                check=check_connections,
            ),
            TutorialStep(
                "Check model budgets and draft safety",
                ("In a method script, set model: null for a zero-cost run without a language model, or verify "
                 "max_calls and max_tokens before starting. Use Save as… to write the YAML file; changing the "
                 "connection or opening another task clears the chat while keeping your script."),
                next_label="Check draft",
                check=check_budgets,
            ),
            TutorialStep(
                "Hand off with Review and start",
                ("Click Review and start below the script to copy the task into its form (nothing starts "
                 "until you press the form's own start button). If a live provider is configured, you can "
                 "also ask the chat to propose changes and review the marked lines before handing off."),
            ),
        ),
    )
    return spec, teardown


# ------------------------------------------------------------ P2: Environment
def build_environment_tutorial(window) -> tuple[TutorialSpec, list[Callable[[], None]]]:
    """Guide through force-model stack comparisons, space weather, RIC divergence and Replay."""
    window._on_workspace(ENVIRONMENTS)
    ws = window.environment_workspace
    teardown: list[Callable[[], None]] = []

    def on_experiment_ready() -> None:
        if window.tutorial_banner.active_id == "environment" and window.tutorial_banner.step == 2:
            window.tutorial_banner.advance_to(3)

    if hasattr(ws, "experiment_ready"):
        ws.experiment_ready.connect(on_experiment_ready)
        teardown.append(_disconnect(ws.experiment_ready, on_experiment_ready))

    def check_stacks() -> str | None:
        if window._current_workspace() != ENVIRONMENTS:
            window._on_workspace(ENVIRONMENTS)
        enabled = ws._enabled_labels()
        if not enabled["A"] or not enabled["B"]:
            return "Tick at least one force model in both Stack A and Stack B."
        if enabled["A"] == enabled["B"] and ws.scenario_a.currentData() == ws.scenario_b.currentData():
            return ("Make Stack A and Stack B differ (tick an extra model in one stack, or pick different "
                    "space-weather scenarios) so the comparison has a difference to measure.")
        return None

    def check_orbit() -> str | None:
        if problem := check_stacks():
            return problem
        if ws.altitude.value() < 180.0 or ws.revolutions.value() < 1:
            return "Choose a circular altitude of at least 180 km and at least 1 revolution."
        return None

    spec = TutorialSpec(
        id="environment",
        name="Environment comparison",
        steps=(
            TutorialStep(
                "Configure two force-model stacks",
                ("In Force-model stacks on the left, tick at least one model in Stack A and Stack B "
                 "(for example gravity alone in A vs. gravity + drag in B). Review the Registered models "
                 "table below for applicability, fidelity, measured cost and validity limits."),
                next_label="Check stacks",
                check=check_stacks,
            ),
            TutorialStep(
                "Set space weather, orbit and spacecraft",
                ("Select Quiet, Moderate or Storm for Stack A and Stack B (hover to inspect F10.7, Ap and Kp), "
                 "then check Circular altitude, Inclination, Propagate revolutions and spacecraft properties."),
                next_label="Check orbit & weather",
                check=check_orbit,
            ),
            TutorialStep(
                "Run the comparison",
                ("Click Run the comparison on the left to propagate both stacks and seal the record on disk, "
                 "or click Preview result tabs to read the guide without running now."),
                next_label="Preview result tabs",
            ),
            TutorialStep(
                "Inspect profiles, divergence and Verification",
                ("Explore the four result tabs: Force profiles (per-model acceleration budget), Divergence "
                 "(RIC separation between stacks), Environment (eclipse windows and atmospheric density), "
                 "and Verification (canonical digest, saved space weather and bit-for-bit Replay)."),
            ),
        ),
    )
    return spec, teardown


# ------------------------------------------------------------- P2: Multi-body
def build_multibody_tutorial(window) -> tuple[TutorialSpec, list[Callable[[], None]]]:
    """Guide through CR3BP presets, canonical state, propagation and frame switching."""
    from orbitopt.viz.multibody.config import SpecError, parse_spec

    window._on_workspace(MULTIBODY)
    ws = window.multibody_workspace
    teardown: list[Callable[[], None]] = []

    def on_study_ready() -> None:
        if window.tutorial_banner.active_id == "multibody" and window.tutorial_banner.step == 2:
            window.tutorial_banner.advance_to(3)

    if hasattr(ws, "study_ready"):
        ws.study_ready.connect(on_study_ready)
        teardown.append(_disconnect(ws.study_ready, on_study_ready))

    def check_spec() -> str | None:
        if window._current_workspace() != MULTIBODY:
            window._on_workspace(MULTIBODY)
        try:
            parse_spec(ws._spec())
        except (SpecError, ValueError) as exc:
            return f"Check the system and initial state first: {exc}"
        return None

    def check_analysis() -> str | None:
        if problem := check_spec():
            return problem
        if ws.t1.value() <= 0:
            return "Set End time (TU) to a positive value."
        return None

    spec = TutorialSpec(
        id="multibody",
        name="Multi-body (CR3BP) studies",
        steps=(
            TutorialStep(
                "Choose a CR3BP system and initial state",
                ("Pick a CR3BP system preset (such as earth-moon) or custom… on the left, then inspect "
                 "the initial state (x, y, z, vx, vy, vz) in canonical synodic units (DU, TU)."),
                next_label="Check system & state",
                check=check_spec,
            ),
            TutorialStep(
                "Configure propagation and analyses",
                ("Check End time (TU), Samples and integrator Method (DOP853 or RK45), and choose whether to "
                 "compute the z = 0 Poincare section, Hill region grid and Planar Lyapunov family (L1/L2/L3)."),
                next_label="Check study setup",
                check=check_analysis,
            ),
            TutorialStep(
                "Run the study",
                ("Click Run study on the left to integrate, analyse and seal the study on disk, "
                 "or click Preview result tabs to read the guide without running now."),
                next_label="Preview result tabs",
            ),
            TutorialStep(
                "Toggle frames and inspect all five tabs",
                ("On Trajectory, click Frame: synodic to toggle between rotating and inertial frames "
                 "instantly from stored states (no re-run). Explore Hill region, Poincare, Orbit family "
                 "(planar and vertical stability indices) and Study, then use Replay & verify to re-check bytes."),
            ),
        ),
    )
    return spec, teardown


BUILDERS: dict[str, Callable] = {
    "view_3d": build_view_3d_tutorial,
    "mission_workflow": build_mission_workflow_tutorial,
    "optimize": build_optimize_tutorial,
    "chat": build_chat_tutorial,
    "environment": build_environment_tutorial,
    "multibody": build_multibody_tutorial,
}
