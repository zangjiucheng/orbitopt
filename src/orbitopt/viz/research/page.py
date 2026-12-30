"""The Research page: everything that is on disk on the left, one entry or a card for new work on the right.

All reading and all process control happen on one background thread, one job after the other, and every job ends with
a fresh ``Snapshot``. The page asks again a moment after it has drawn the last one, and only while it is visible.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from orbitopt.records import FLIGHT, MOST_FOLDERS, Record
from orbitopt.solve.arrival import ArrivalRequest
from orbitopt.solve.launch import LaunchRequest
from orbitopt.solve.orbit import OrbitRequest
from orbitopt.solve.reliability import ReliabilityRequest
from orbitopt.solve.tour import TourQuestion
from orbitopt.viz.theme import (
    ACCENT_DIM,
    BG_VOID,
    FONT_MONO,
    HAIRLINE,
    INFO,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    PANEL,
    PANEL_RAISED,
    WARNING,
    WORKSPACE_QSS,
    with_installed_fonts,
)
from orbitopt.viz.ui_kit import ElidedLabel

from .answer_detail import AnswerDetail
from .card import NO_PRICE, RETRY_NOTE, NewRunCard, confirm_model_use, text_label
from .config import RunConfig, new_name
from .detail import RunDetail
from .message_pane import MessagePane
from .messages import Log, Message
from .mission import ASCENT, LAUNCH, ROUTE
from .orbit_card import OrbitCard
from .orbit_detail import OrbitDetail
from .record_detail import RecordDetail
from .resource_detail import ResourceDetail
from .runs import Answer, OrbitLaunch, Run, Runs, Snapshot, is_running
from .script import Task, summary
from .script_page import ScriptPage
from .solve_card import SolveCard
from .tree import ENTRY, STEP, MissionTree
from .tutorial import FirstTour

REFRESH_MS, IDLE_REFRESH_MS = 2000, 5000

QSS = WORKSPACE_QSS + f"""
QWidget#researchPage, QWidget#researchBody {{ background: {BG_VOID}; }}
QWidget#runColumn {{ background: {PANEL}; border-right: 1px solid {HAIRLINE}; }}
QFrame#firstTour {{ background: {PANEL}; border-bottom: 1px solid {HAIRLINE}; }}
QTreeWidget#missionTree {{ background: {PANEL}; border: none; color: {INK_PRIMARY}; outline: 0;
    show-decoration-selected: 1; selection-background-color: {ACCENT_DIM}; }}
QTreeWidget#missionTree::item {{ padding: 4px 6px 4px 2px; }}
QTreeWidget#missionTree::item:hover {{ background: {PANEL_RAISED}; }}
QTreeWidget#missionTree::item:selected {{ background: {ACCENT_DIM}; color: {INK_PRIMARY}; }}
QLabel#runTitle {{ font-size: 18px; font-weight: 650; color: {INK_PRIMARY}; min-height: 24px; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {HAIRLINE}; }}
QLabel#cardTitle {{ font-size: 13px; font-weight: 650; color: {INK_PRIMARY}; }}
QLabel#note {{ font-size: 12px; color: {INK_SECONDARY}; }}
QLabel#fieldLabel {{ font-size: 12px; color: {INK_SECONDARY}; }}
QLabel#bigNumber {{ font-family: {FONT_MONO}; font-size: 19px; color: {INK_PRIMARY}; }}
QLabel#spendValue {{ font-family: {FONT_MONO}; font-size: 11.5px; color: {INK_PRIMARY}; }}
QLabel#verdict, QLabel#worstCase {{ font-size: 12.5px; }}
QLabel#worstCase {{ color: {INK_PRIMARY}; }}
QLabel#cardWarning {{ font-size: 12.5px; color: {WARNING}; }}
QPushButton::menu-indicator {{ subcontrol-origin: padding; subcontrol-position: right center; right: 10px; }}
QProgressBar {{ background: {PANEL_RAISED}; border: none; }}
QProgressBar::chunk {{ background: {INFO}; }}
QPlainTextEdit#code {{ border: none; font-family: {FONT_MONO}; font-size: 12px; }}
QHeaderView::section {{ color: {INK_SECONDARY}; }}
QTableWidget::item {{ padding: 0 6px; }}
QComboBox, QLineEdit, QAbstractSpinBox {{ min-height: 20px; padding: 3px 6px; color: {INK_PRIMARY}; }}
QComboBox:focus, QLineEdit:focus, QAbstractSpinBox:focus, QPushButton:focus {{ border: 1px solid {INK_PRIMARY}; }}
QLineEdit[invalid="true"], QAbstractSpinBox[invalid="true"] {{ border: 1px solid {WARNING}; }}
QWidget#researchBody QPushButton#primaryAction:enabled {{ background: {INK_PRIMARY}; color: {BG_VOID}; min-width: 90px; }}
QWidget#researchBody QPushButton#primaryAction:hover:enabled {{ background: {INK_SECONDARY}; }}
QWidget#researchBody QPushButton#primaryAction:focus {{ border: 2px solid {INK_SECONDARY}; }}
QWidget#routeStrip {{ background: {PANEL_RAISED}; }}
QWidget#messagePane {{ background: {PANEL}; border-top: 1px solid {HAIRLINE}; }}
QWidget#messagePane QToolButton {{ border: none; color: {INK_SECONDARY}; font-size: 12px; padding: 2px 4px; }}
QWidget#messagePane QToolButton:hover, QWidget#messagePane QToolButton:focus {{ color: {INK_PRIMARY};
    background: {PANEL_RAISED}; }}
QTreeWidget#messageList {{ background: {PANEL}; border: none; border-top: 1px solid {HAIRLINE}; color: {INK_PRIMARY};
    font-size: 12px; outline: 0; }}
QTreeWidget#messageList::item {{ padding: 3px 8px; }}
QTreeWidget#messageList::item:hover {{ background: {PANEL_RAISED}; }}
QTreeWidget#messageList::item:selected {{ background: {ACCENT_DIM}; }}
QTabBar::tab:!selected {{ color: {INK_MUTED}; }}
"""


class _Reply(QObject):
    """Carries the result of a job to the window's thread. It outlives the page if the job does."""

    ready = Signal(object, object, str, object, object)
    """Snapshot, messages, error, the directory of a run that the job started, and what to do once the snapshot is
    shown."""


class ResearchPage(QWidget):
    tasks_changed = Signal()
    scene_requested = Signal(str, str)
    """A scene file to open in the 3D view, and a name for it."""
    flight_requested = Signal(str, str)
    """The directory of a Flight Lab run to open in Runs, and a name for it."""
    record_requested = Signal(str, str)
    """The kind and the directory of other work, to open on the page that made it."""
    compare_requested = Signal(str)
    """The directory of a flight to set beside another one."""
    vehicle_requested = Signal(str)
    """The catalog name of a rocket to set beside a flight."""
    mission_requested = Signal(str)
    """The title of a built-in mission to open in 3D."""
    folder_added = Signal(str)
    """A folder to show from now on, with the others."""

    def __init__(self, folder: str | Path = "runs", parent: QWidget | None = None,
                 others: Callable[[], Sequence[Path]] = tuple):
        """``others`` names more folders to show. They do not count once the person chooses a folder."""
        super().__init__(parent)
        self.setObjectName("researchPage")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(with_installed_fonts(QSS))
        self.folder = Path(folder).resolve()
        self._others = others
        self._everything = self.folder, others
        self._selected: Path | None = None
        self._snapshot: Snapshot | None = None
        self._runs, self._log = Runs(), Log()
        self._jobs = 0
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._reply = _Reply()
        self._reply.ready.connect(self._arrived)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.refresh_tasks)

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self._build_list())
        self.card = NewRunCard()
        self.card.start_requested.connect(self._start)
        self.solve_card = SolveCard()
        self.tutorial = FirstTour(self.solve_card)
        self.tutorial.form_requested.connect(self.open_question)
        self.tutorial_button.clicked.connect(lambda: self.tutorial.show_step())
        self.solve_card.solve_requested.connect(self.tutorial.submitted)
        self.solve_card.solve_requested.connect(self._solve)
        self.detail, self.answer = RunDetail(), AnswerDetail()
        for detail in (self.detail, self.answer):
            detail.stop_requested.connect(self._stop)
            detail.resume_requested.connect(self._resume)
        self.detail.change_requested.connect(self._run_again)
        self.answer.scene_requested.connect(self.scene_requested)
        self.answer.change_requested.connect(lambda data: self.open_question(TourQuestion.from_dict(data)))
        self.answer.launch_requested.connect(self._launch)
        self.answer.compare_requested.connect(self._compare)
        self.answer.fly_requested.connect(self._fly)
        self.answer.stop_flying_requested.connect(self._stop_flying)
        self.answer.assess_requested.connect(self._assess)
        self.answer.arrive_requested.connect(self._arrive)
        self.answer.flight_requested.connect(self.flight_requested)
        self.orbit_card = OrbitCard()
        self.orbit_card.launch_requested.connect(self._launch_to_orbit)
        self.orbit = OrbitDetail()
        self.orbit.stop_requested.connect(self._stop)
        self.orbit.resume_requested.connect(self._resume)
        self.orbit.change_requested.connect(self.open_orbit)
        self.orbit.scene_requested.connect(self.scene_requested)
        self.orbit.flight_requested.connect(self.flight_requested)
        self.script_page = ScriptPage(self._known_work)
        self.script_page.review_requested.connect(self._review)
        for card, read in ((self.card, self.card.config), (self.solve_card, self.solve_card.question),
                           (self.orbit_card, self.orbit_card.request)):
            card.chat_button.clicked.connect(lambda _checked=False, read=read: self._change_by_chat(read))
        self.record = RecordDetail()
        self.record.open_requested.connect(self._open_record)
        self.record.compare_requested.connect(self.compare_requested)
        self.resource = ResourceDetail()
        self.resource.launch_requested.connect(self._launch_with)
        self.resource.flown_requested.connect(self.vehicle_requested)
        self.resource.mission_requested.connect(self.mission_requested)
        self.waiting = text_label("Reading runs…")
        self.waiting.setAlignment(Qt.AlignCenter)
        self.notice = text_label(name="cardWarning")
        self.notice.setContentsMargins(24, 14, 24, 0)
        self.notice.hide()
        self._card_page, self._detail_page = _scrolled(self.card), _scrolled(self.detail)
        self._solve_page, self._answer_page = _scrolled(self.solve_card), _scrolled(self.answer)
        self._record_page = _scrolled(self.record)
        self._orbit_card_page, self._orbit_page = _scrolled(self.orbit_card), _scrolled(self.orbit)
        self.stack = QStackedWidget()
        self.stack.currentChanged.connect(self._sync_tutorial)
        for page in (self.waiting, self._card_page, self._detail_page, self._solve_page, self._answer_page,
                     self._record_page, self._orbit_card_page, self._orbit_page, self.resource, self.script_page):
            self.stack.addWidget(page)
        right = QVBoxLayout()
        right.setSpacing(0)
        right.addWidget(self.tutorial)
        right.addWidget(self.notice)
        right.addWidget(self.stack, 1)
        self.messages = MessagePane()
        self.messages.picked.connect(self._open_message)
        right.addWidget(self.messages)
        row.addLayout(right, 1)

    def _sync_tutorial(self) -> None:
        if self.stack.currentWidget() not in (self._solve_page, self._answer_page, self.waiting):
            self.tutorial.hide()

    def _build_list(self) -> QWidget:
        side = QWidget()
        side.setObjectName("runColumn")
        side.setFixedWidth(330)
        column = QVBoxLayout(side)
        column.setContentsMargins(0, 16, 0, 0)
        column.setSpacing(10)
        top = QVBoxLayout()
        top.setContentsMargins(14, 0, 14, 0)
        top.setSpacing(10)
        buttons = QHBoxLayout()
        self.new_button = QPushButton("New")
        self.new_button.setObjectName("primaryAction")
        new = QMenu(self.new_button)
        self.solve_action = new.addAction("Solve a tour\tminutes, free", lambda: self.open_question())
        self.orbit_action = new.addAction("Launch to orbit\tminutes, free", lambda: self.open_orbit())
        self.method_action = new.addAction("Improve the method\thours, may use a model", lambda: self.open_card())
        new.addSeparator()
        self.chat_action = new.addAction("Set up by chat\tasks your model", lambda: self.open_script())
        self.new_button.setMenu(new)
        self.folders_button = QPushButton("Folders")
        folders = QMenu(self.folders_button)
        folders.addAction("Add a folder…", self._add_folder)
        folders.addAction("Show one folder only…", self._choose_folder)
        self.all_action = folders.addAction("Show all folders again", self._show_everything)
        self.all_action.setEnabled(False)
        self.folders_button.setMenu(folders)
        for button in (self.new_button, self.folders_button):
            buttons.addWidget(button, 1)
        top.addLayout(buttons)
        self.folder_label = ElidedLabel(mode=Qt.ElideLeft)
        self.folder_label.setObjectName("note")
        top.addWidget(self.folder_label)
        self.partly = text_label(f"Only the nearest {MOST_FOLDERS:,} folders in this large one were searched.")
        self.partly.hide()
        top.addWidget(self.partly)
        self.empty = text_label("No saved work yet. Start with New or explore the built-in missions below.")
        self.empty.hide()
        top.addWidget(self.empty)
        self.tutorial_button = QPushButton("Tutorial · First tour to Mars")
        self.tutorial_button.hide()
        top.addWidget(self.tutorial_button)
        self.filter_box = QLineEdit()
        self.filter_box.setPlaceholderText("Filter missions, runs and resources")
        self.filter_box.setAccessibleName("Filter missions, runs and resources")
        self.filter_box.setClearButtonEnabled(True)
        self.filter_box.setToolTip("Filter by name, step or status. Press Esc to clear.")
        escape = QShortcut(Qt.Key_Escape, self.filter_box)
        escape.setContext(Qt.WidgetShortcut)
        escape.activated.connect(self.filter_box.clear)
        top.addWidget(self.filter_box)
        self.no_matches = text_label("No matches. Try another name or clear the filter.")
        self.no_matches.hide()
        top.addWidget(self.no_matches)
        column.addLayout(top)
        self.tree = MissionTree()
        self.filter_box.textChanged.connect(self.tree.filter_work)
        self.tree.no_matches.connect(self.no_matches.setVisible)
        self.tree.picked.connect(self._picked)
        column.addWidget(self.tree, 1)
        self._show_folder()
        return side

    # ------------------------------------------------------------------------------------------------- the view
    def open_card(self, config: RunConfig | None = None) -> None:
        """Offer a new run. ``config`` fills the form; nothing starts before the person presses the button."""
        self.notice.hide()
        self.card.open(self.folder, config)
        self._selected = None
        self.tree.choose(None)
        self.stack.setCurrentWidget(self._card_page)

    def open_question(self, question: TourQuestion | None = None) -> None:
        """Offer a tour question. ``question`` fills the form; nothing starts before the person presses the button."""
        self.notice.hide()
        self.solve_card.open(self.folder, question)
        self._selected = None
        self.tree.choose(None)
        self.stack.setCurrentWidget(self._solve_page)

    def open_orbit(self, request: OrbitRequest | None = None) -> None:
        """Offer a launch into orbit. ``request`` fills the form; nothing flies before the person presses the button."""
        self.notice.hide()
        self.orbit_card.open(self.folder, request)
        self._selected = None
        self.tree.choose(None)
        self.stack.setCurrentWidget(self._orbit_card_page)

    def open_script(self, value: RunConfig | TourQuestion | OrbitRequest | None = None) -> None:
        """Offer a task as a script with a chat beside it. Without ``value`` the last script is still there."""
        if not self.script_page.open(value):
            return
        self.notice.hide()
        self._selected = None
        self.tree.choose(None)
        self.stack.setCurrentWidget(self.script_page)
        self.script_page.chat.edit.setFocus()

    def set_connection(self, overrides: dict[str, str] | None) -> None:
        self.script_page.set_connection(overrides)
        self.card.set_connection(overrides)

    def _change_by_chat(self, read: Callable[[], RunConfig | TourQuestion | OrbitRequest]) -> None:
        try:
            self.open_script(read())
        except ValueError as error:  # ConfigError and QuestionError
            self._warn(f"Correct the form first. {error}")

    def _review(self, task: Task) -> None:
        """Put a script into the form of its task. A form can hold less than a script, so say what it changed."""
        value = task.for_folder(self.folder)
        show, read = {"method": (self.open_card, self.card.config), "tour": (self.open_question,
                      self.solve_card.question), "orbit": (self.open_orbit, self.orbit_card.request)}[task.kind]
        show(value)
        try:
            shown, asked = asdict(read()), asdict(value)
        except ValueError:  # the form says what is wrong
            return
        if changed := [name for name in asked if asked[name] != shown[name]]:
            self._warn(f"The form does not hold these as the script has them: {', '.join(changed)}. Check them before "
                       "you start.")

    def _run_again(self) -> None:
        config = RunConfig.of_run(self._selected)
        if config is None:
            self._warn("The settings of this run cannot be used for a new one.")
        else:
            self.open_card(replace(config, name=new_name(config.suite, self.folder)))

    def _known_work(self, task: Task | None) -> str:
        return summary(self._snapshot.runs if self._snapshot else (), task)

    def _warn(self, text: str) -> None:
        self.notice.setText(text)
        self.notice.show()

    def open_launch(self, directory: str | Path, request: LaunchRequest | None = None) -> None:
        """Show the Launch step of the answer in ``directory``. ``request`` fills the form; nothing is planned before
        the person presses the button."""
        directory = Path(directory).resolve()

        def show(snapshot: Snapshot) -> None:
            if isinstance(snapshot.selected, Answer) and snapshot.selected.route:
                self.answer.open_step(LAUNCH)
                self._mark()
                if request:
                    self.answer.launch.set_request(request)

        self.notice.hide()
        self._selected = directory
        self._submit(then=show)

    def open_ascent(self, directory: str | Path) -> None:
        """Show the Ascent step of the answer in ``directory``. Nothing is flown before the person presses the
        button."""
        def show(snapshot: Snapshot) -> None:
            if isinstance(snapshot.selected, Answer) and snapshot.selected.route:
                self.answer.open_step(ASCENT)
                self._mark()

        self.notice.hide()
        self._selected = Path(directory).resolve()
        self._submit(then=show)

    def set_folder(self, folder: str | Path) -> None:
        """Show the work of this folder alone."""
        self.all_action.setEnabled(True)
        self._show_folders(Path(folder).resolve(), tuple)

    def _show_everything(self) -> None:
        self.all_action.setEnabled(False)
        self._show_folders(*self._everything)

    def _show_folders(self, folder: Path, others: Callable[[], Sequence[Path]]) -> None:
        self.folder, self._others = folder, others
        self._selected = self._snapshot = None
        self.tasks_changed.emit()
        self._show_folder()
        self.notice.hide()
        self.stack.setCurrentWidget(self.waiting)
        self._submit()

    def _show_folder(self) -> None:
        self.filter_box.clear()
        self.folder_label.setText(str(self.folder))
        self.folder_label.setToolTip(f"New work is saved in {self.folder}")

    def _choose_folder(self) -> None:
        if folder := QFileDialog.getExistingDirectory(self, "Folder with missions and runs", str(self.folder)):
            self.set_folder(folder)

    def _add_folder(self) -> None:
        if folder := QFileDialog.getExistingDirectory(self, "Show the work of this folder too", str(self.folder)):
            self.folder_added.emit(folder)
            self._show_everything()

    def _picked(self, key: tuple) -> None:
        self.notice.hide()
        kind, what = key[0], key[1]
        if kind not in (ENTRY, STEP):
            self._selected = None
            self.resource.show_resource(kind, what)
            self.stack.setCurrentWidget(self.resource)
            return
        step = key[2] if kind == STEP else ROUTE

        def show(snapshot: Snapshot) -> None:
            chosen = snapshot.selected
            if isinstance(chosen, Answer) and chosen.directory == what and chosen.route:
                self.answer.open_step(step)
                self._mark()

        shown = self._snapshot.selected if self._snapshot else None
        if what == self._selected and shown and shown.directory == what:
            show(self._snapshot)
        else:
            self._selected = what
            self._submit(then=show)

    def _mark(self) -> None:
        """Make the tree show what is on the right."""
        key = (ENTRY, self._selected)
        if isinstance(self._snapshot.selected, Answer) and self._snapshot.selected.route:
            step = (STEP, self._selected, self.answer.step)
            if self.answer.step != ROUTE or self.tree.key == step:
                key = step
        self.tree.choose(key)

    def _launch_with(self, vehicle: str, site: str) -> None:
        """Open the form for a launch with one resource of the tree filled in."""
        self.open_orbit()
        self.orbit_card.use(vehicle, site)

    # ------------------------------------------------------------------------------------------------ the jobs
    @property
    def snapshot(self) -> Snapshot | None:
        return self._snapshot

    def open_task(self, directory: Path) -> None:
        self.filter_box.clear()
        if self._selected != directory:
            self.stack.setCurrentWidget(self.waiting)
            self.tree.choose((ENTRY, directory))
        self._picked((ENTRY, directory))

    def _open_message(self, message: Message) -> None:
        if message.step:
            self.filter_box.clear()
            self._picked((STEP, message.directory, message.step))
        else:
            self.open_task(message.directory)

    def refresh_tasks(self) -> None:
        if not self._jobs:
            self._submit()

    def _submit(self, action: Callable[[Runs], Path | None] | None = None,
                then: Callable[[Snapshot], None] | None = None) -> None:
        """Queue ``action``, then a snapshot. An action that starts a run returns its directory, to show it. ``then``
        runs in the window when the snapshot is on the page."""
        self._jobs += 1
        self._timer.stop()
        runs, log, reply = self._runs, self._log, self._reply
        folder, selected = self.folder, self._selected
        others = tuple(self._others())

        def work() -> None:
            started, error = None, ""
            if action:
                try:
                    started = action(runs)
                except (ValueError, OSError, RuntimeError) as problem:  # RunError and AnswerError are ValueErrors
                    error = str(problem)
            snapshot = runs.snapshot(folder, started or selected, others)
            if error:
                log.problem(error, snapshot.selected)
            reply.ready.emit(snapshot, log.update(snapshot.runs), error, started, then)

        self._pool.start(work)

    def _arrived(self, snapshot: Snapshot, messages: tuple[Message, ...], error: str, started: Path | None,
                 then: Callable[[Snapshot], None] | None) -> None:
        self._jobs -= 1
        if error:
            self._warn(error)
            self.card.refresh()
            self.solve_card.refresh()
            self.orbit_card.refresh()
        if snapshot.folder == self.folder:
            first, self._snapshot = self._snapshot is None, snapshot
            self.tasks_changed.emit()
            self._selected = started or self._selected
            if started:
                self.filter_box.clear()
            self.tree.show_work(snapshot.runs)
            self.messages.show_messages(messages, snapshot.runs)
            self.empty.setVisible(not snapshot.runs)
            self.tutorial_button.setVisible(not snapshot.runs)
            self.partly.setVisible(not snapshot.complete)
            if self._selected is not None and snapshot.selected and snapshot.selected.directory == self._selected:
                if isinstance(snapshot.selected, Answer):
                    self.answer.show_answer(snapshot.selected)
                    self.stack.setCurrentWidget(self._answer_page)
                elif isinstance(snapshot.selected, OrbitLaunch):
                    self.orbit.show_launch(snapshot.selected)
                    self.stack.setCurrentWidget(self._orbit_page)
                elif isinstance(snapshot.selected, Record):
                    self.record.show_record(snapshot.selected)
                    self.stack.setCurrentWidget(self._record_page)
                else:
                    self.detail.show_run(snapshot.selected, snapshot.detail)
                    self.stack.setCurrentWidget(self._detail_page)
                self._mark()
            elif first and snapshot.runs and self.stack.currentWidget() is self.waiting:
                self._selected = snapshot.runs[0].directory
                self._submit()
            elif self._selected not in [run.directory for run in snapshot.runs] and (
                    self._selected or self.stack.currentWidget() is self.waiting):
                self.open_question()
            if then:
                then(snapshot)
        if not self._jobs:
            if self._snapshot and any(map(is_running, self._snapshot.runs)):
                self._timer.start(REFRESH_MS)
            elif self.isVisible():
                self._timer.start(IDLE_REFRESH_MS)

    def _open_record(self) -> None:
        record = self._snapshot.selected
        if record.kind == FLIGHT:
            self.flight_requested.emit(str(record.directory), record.name)
        else:
            self.record_requested.emit(record.kind, str(record.directory))

    def _start(self, config: RunConfig) -> None:
        self.notice.hide()
        self.card.start_button.setEnabled(False)
        folder = self.folder
        overrides = self.card.overrides if config.model else None
        self._submit(lambda runs: runs.start(folder, config, overrides))

    def _solve(self, question: TourQuestion) -> None:
        self.notice.hide()
        self.solve_card.solve_button.setEnabled(False)
        folder = self.folder
        self._submit(lambda runs: runs.solve(folder, question))

    def _launch_to_orbit(self, request: OrbitRequest) -> None:
        self.notice.hide()
        self.orbit_card.launch_button.setEnabled(False)
        folder = self.folder
        self._submit(lambda runs: runs.launch_to_orbit(folder, request))

    def _launch(self, request: LaunchRequest) -> None:
        self.notice.hide()
        self.answer.launch.show_busy()
        directory = self._selected
        self._submit(lambda runs: runs.launch(directory, request))

    def _compare(self) -> None:
        directory = self._selected
        self._submit(lambda runs: runs.compare(directory))

    def _fly(self, launch: str) -> None:
        self.notice.hide()
        self.answer.ascent.show_busy("Starting.")
        directory = self._selected
        self._submit(lambda runs: runs.fly(directory, launch))

    def _stop_flying(self, launch: str) -> None:
        self.notice.hide()
        self.answer.ascent.show_busy("Stopping.")
        directory = self._selected
        self._submit(lambda runs: runs.stop_flying(directory, launch))

    def _assess(self, request: ReliabilityRequest) -> None:
        self.notice.hide()
        self.answer.reliability.show_busy()
        directory = self._selected
        self._submit(lambda runs: runs.assess(directory, request))

    def _arrive(self, request: ArrivalRequest) -> None:
        self.notice.hide()
        self.answer.arrival.show_busy()
        directory = self._selected
        self._submit(lambda runs: runs.arrive(directory, request))

    def _show_busy(self, text: str) -> None:
        selected = self._snapshot.selected
        (self.answer if isinstance(selected, Answer) else self.orbit if isinstance(selected, OrbitLaunch)
         else self.detail).show_busy(text)

    def _stop(self) -> None:
        directory = self._selected
        self.notice.hide()
        self._show_busy("stopping")
        self._submit(lambda runs: runs.stop(directory))

    def _resume(self) -> None:
        run = self._snapshot.selected
        overrides = None
        if isinstance(run, Run) and run.model:
            try:
                uses_env = run.uses_environment()
            except (OSError, KeyError, ValueError, TypeError):
                return self._warn("Cannot verify the original model connection. Check the run's config.json.")
            if uses_env:
                overrides = self.card.overrides
                provider = self.card.provider
                if not provider or not provider.ready or provider.label != run.model:
                    return self._warn(f"Select the original model in Connections to resume this run: {run.model}.")
            if not confirm_model_use(self, "Resume this run?", run.model, _left(run)):
                return
        self.notice.hide()
        self._show_busy("resuming")
        self._submit(lambda runs: runs.resume(run.directory, overrides))

    # ------------------------------------------------------------------------------------------------ lifecycle
    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh_tasks()

    def hideEvent(self, event) -> None:
        if not self._snapshot or not any(map(is_running, self._snapshot.runs)):
            self._timer.stop()
        super().hideEvent(event)

    def shutdown(self) -> None:
        """Stop reading. The runs go on."""
        self._timer.stop()
        self.script_page.shutdown()
        self._reply.ready.disconnect(self._arrived)
        self._pool.clear()
        self._pool.waitForDone()


def _left(run: Run) -> str:
    """What a resumed run may still use of the caps it was started with."""
    spend = run.report.get("spend") or {}
    calls, call_cap = spend.get("llm_calls") or (0, 0)
    tokens, token_cap = spend.get("llm_tokens") or (0, 0)
    return (f"At most {max(0, call_cap - calls):,} more model calls and {max(0, token_cap - tokens):,} more model "
            f"tokens. The caps for the whole run are {call_cap:,} calls and {token_cap:,} tokens. "
            f"{RETRY_NOTE}\n{NO_PRICE}")


def _scrolled(content: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    body = QWidget()
    body.setObjectName("researchBody")
    body.setAttribute(Qt.WA_StyledBackground, True)
    row = QHBoxLayout(body)
    if isinstance(content, (NewRunCard, SolveCard, OrbitCard)):
        row.setContentsMargins(24, 20, 24, 24)
        row.addWidget(content, 1, Qt.AlignTop)
        row.addStretch(0)
    else:
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(content)
    area.setWidget(body)
    return area
