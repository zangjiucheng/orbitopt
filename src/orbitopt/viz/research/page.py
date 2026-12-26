"""The Research page: everything that is on disk on the left, one entry or a card for new work on the right.

All reading and all process control happen on one background thread, one job after the other, and every job ends with
a fresh ``Snapshot``. The page asks again a moment after it has drawn the last one, and only while it is visible.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Sequence

from PySide6.QtCore import QObject, Qt, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from orbitopt.records import EVOLVE, FLIGHT, LABELS, MOST_FOLDERS, ORBIT, TOUR, Record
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
from orbitopt.viz.ui_kit import ElidedLabel, StatusBadge

from .answer_detail import AnswerDetail
from .card import NO_PRICE, RETRY_NOTE, NewRunCard, confirm_model_use, text_label
from .config import RunConfig
from .detail import BADGES, RunDetail, age, score
from .mission import ASCENT, LAUNCH
from .orbit_card import OrbitCard
from .orbit_detail import OrbitDetail, orbit_badge
from .record_detail import RecordDetail, outcome_badge
from .runs import Answer, Entry, OrbitLaunch, Run, Runs, Snapshot, State
from .solve_card import SolveCard

REFRESH_MS, IDLE_REFRESH_MS = 2000, 5000

QSS = WORKSPACE_QSS + f"""
QWidget#researchPage, QWidget#researchBody {{ background: {BG_VOID}; }}
QWidget#runColumn {{ background: {PANEL}; border-right: 1px solid {HAIRLINE}; }}
QListWidget#runList::item {{ padding: 0; margin: 0; border-left: 2px solid transparent;
    border-bottom: 1px solid {HAIRLINE}; }}
QListWidget#runList::item:selected {{ background: {ACCENT_DIM}; border-left: 2px solid {INK_PRIMARY}; }}
QLabel#runKind {{ font-size: 10.5px; color: {INK_MUTED}; }}
QLabel#runKind[answer="true"] {{ color: {INFO}; }}
QLabel#runName {{ font-size: 12.5px; font-weight: 600; color: {INK_PRIMARY}; }}
QLabel#runFacts {{ font-family: {FONT_MONO}; font-size: 11px; color: {INK_SECONDARY}; }}
QLabel#runTitle {{ font-size: 18px; font-weight: 650; color: {INK_PRIMARY}; min-height: 24px; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {HAIRLINE}; }}
QLabel#cardTitle {{ font-size: 13px; font-weight: 650; color: {INK_PRIMARY}; }}
QLabel#note {{ font-size: 12px; color: {INK_SECONDARY}; }}
QLabel#fieldLabel {{ font-size: 12px; color: {INK_SECONDARY}; }}
QLabel#bigNumber {{ font-family: {FONT_MONO}; font-size: 19px; color: {INK_PRIMARY}; }}
QLabel#spendValue {{ font-family: {FONT_MONO}; font-size: 11.5px; color: {INK_PRIMARY}; }}
QPushButton#missionStep {{ border: none; border-bottom: 2px solid transparent; background: transparent;
    text-align: left; padding: 4px 6px; font-size: 13px; font-weight: 650; color: {INK_PRIMARY}; }}
QPushButton#missionStep:hover {{ background: {PANEL_RAISED}; }}
QPushButton#missionStep:checked {{ border-bottom: 2px solid {INK_PRIMARY}; }}
QLabel#missionState {{ padding: 3px; font-size: 11.5px; }}
QLabel#verdict, QLabel#worstCase {{ font-size: 12.5px; }}
QLabel#worstCase {{ color: {INK_PRIMARY}; }}
QLabel#cardWarning {{ font-size: 12.5px; color: {WARNING}; }}
QProgressBar {{ background: {PANEL_RAISED}; border: none; }}
QProgressBar::chunk {{ background: {INFO}; }}
QPlainTextEdit#code {{ border: none; font-family: {FONT_MONO}; font-size: 12px; }}
QHeaderView::section {{ color: {INK_SECONDARY}; }}
QTableWidget::item {{ padding: 0 6px; }}
QComboBox, QLineEdit, QAbstractSpinBox {{ min-height: 20px; padding: 3px 6px; color: {INK_PRIMARY}; }}
QTabBar::tab:!selected {{ color: {INK_MUTED}; }}
"""


class _RunRow(QWidget):
    def __init__(self):
        super().__init__()
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        column = QVBoxLayout(self)
        column.setContentsMargins(12, 9, 12, 10)
        column.setSpacing(4)
        self.kind = QLabel()
        self.kind.setObjectName("runKind")
        column.addWidget(self.kind)
        self.name = ElidedLabel(mode=Qt.ElideMiddle)
        self.name.setObjectName("runName")
        column.addWidget(self.name)
        row = QHBoxLayout()
        self.badge = StatusBadge()
        self.facts = QLabel()
        self.facts.setObjectName("runFacts")
        row.addWidget(self.badge)
        row.addStretch(1)
        row.addWidget(self.facts)
        column.addLayout(row)

    def show_run(self, run: Entry) -> None:
        if isinstance(run, Record):
            self.kind.setText(LABELS[run.kind])
            self.name.setText(run.name)
            self.badge.set_state(*outcome_badge(run))
            self.facts.setText(age(time.time() - run.started))
            return
        if isinstance(run, OrbitLaunch):
            self.kind.setText(LABELS[ORBIT])
            self.kind.setProperty("answer", True)
            self.name.setText(run.name)
            self.badge.set_state(*orbit_badge(run))
            self.facts.setText(age(time.time() - run.started))
            return
        answer = isinstance(run, Answer)
        self.kind.setText(LABELS[TOUR if answer else EVOLVE])
        self.kind.setProperty("answer", answer)
        self.name.setText(run.name)
        self.badge.set_state(BADGES[run.state], run.state.value)
        best = run.lowest if answer else run.best.get("training")
        found = [] if best is None else [f"{best:,.0f} m/s" if answer else score(best)]
        self.facts.setText("  ".join(found + [age(time.time() - run.started)]))


class _Reply(QObject):
    """Carries the result of a job to the window's thread. It outlives the page if the job does."""

    ready = Signal(object, str, object, object)
    """Snapshot, error, the directory of a run that the job started, and what to do once the snapshot is shown."""


class ResearchPage(QWidget):
    scene_requested = Signal(str, str)
    """A scene file to open in the 3D view, and a name for it."""
    flight_requested = Signal(str, str)
    """The directory of a Flight Lab run to open in Runs, and a name for it."""
    record_requested = Signal(str, str)
    """The kind and the directory of other work, to open on the page that made it."""

    def __init__(self, folder: str | Path = "runs", parent: QWidget | None = None,
                 others: Callable[[], Sequence[Path]] = tuple):
        """``others`` names more folders to show. They do not count once the person chooses a folder."""
        super().__init__(parent)
        self.setObjectName("researchPage")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(with_installed_fonts(QSS))
        self.folder = Path(folder).resolve()
        self._others = others
        self._selected: Path | None = None
        self._snapshot: Snapshot | None = None
        self._runs = Runs()
        self._jobs = 0
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._reply = _Reply()
        self._reply.ready.connect(self._arrived)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._refresh)

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self._build_list())
        self.card = NewRunCard()
        self.card.start_requested.connect(self._start)
        self.solve_card = SolveCard()
        self.solve_card.solve_requested.connect(self._solve)
        self.detail, self.answer = RunDetail(), AnswerDetail()
        for detail in (self.detail, self.answer):
            detail.stop_requested.connect(self._stop)
            detail.resume_requested.connect(self._resume)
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
        self.record = RecordDetail()
        self.record.open_requested.connect(self._open_record)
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
        for page in (self.waiting, self._card_page, self._detail_page, self._solve_page, self._answer_page,
                     self._record_page, self._orbit_card_page, self._orbit_page):
            self.stack.addWidget(page)
        right = QVBoxLayout()
        right.setSpacing(0)
        right.addWidget(self.notice)
        right.addWidget(self.stack, 1)
        row.addLayout(right, 1)

    def _build_list(self) -> QWidget:
        side = QWidget()
        side.setObjectName("runColumn")
        side.setFixedWidth(290)
        column = QVBoxLayout(side)
        column.setContentsMargins(0, 16, 0, 0)
        column.setSpacing(10)
        top = QVBoxLayout()
        top.setContentsMargins(14, 0, 14, 0)
        top.setSpacing(10)
        self.solve_button = QPushButton("Solve a tour")
        self.solve_button.setObjectName("primaryAction")
        self.solve_button.clicked.connect(lambda: self.open_question())
        self.orbit_button = QPushButton("Launch to orbit")
        self.orbit_button.clicked.connect(lambda: self.open_orbit())
        self.new_button = QPushButton("New run")
        self.new_button.clicked.connect(lambda: self.open_card())
        for button, note in ((self.solve_button, "Answers one question. Takes minutes and is free."),
                             (self.orbit_button, "Flies a rocket into orbit. Takes minutes and is free."),
                             (self.new_button, "Improves the method itself. Takes hours and may use a model.")):
            pair = QVBoxLayout()
            pair.setSpacing(4)
            pair.addWidget(button)
            pair.addWidget(text_label(note))
            top.addLayout(pair)
        folder_row = QHBoxLayout()
        self.folder_label = ElidedLabel(mode=Qt.ElideLeft)
        self.folder_label.setObjectName("note")
        choose = QPushButton("Folder…")
        choose.setToolTip("Show the answers and runs of another folder")
        choose.clicked.connect(self._choose_folder)
        folder_row.addWidget(self.folder_label, 1)
        folder_row.addWidget(choose)
        top.addLayout(folder_row)
        self.shown = QComboBox()
        self.shown.addItem("Everything", False)
        self.shown.addItem("Tours, launches and method runs", True)
        self.shown.currentIndexChanged.connect(lambda: self._snapshot and self._show_list(self._snapshot.runs))
        top.addWidget(self.shown)
        self.partly = text_label(f"Only the nearest {MOST_FOLDERS:,} folders in this large one were searched.")
        self.partly.hide()
        top.addWidget(self.partly)
        self.empty = text_label("Nothing in this folder yet.")
        self.empty.hide()
        top.addWidget(self.empty)
        column.addLayout(top)
        self.list = QListWidget()
        self.list.setObjectName("runList")
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.currentItemChanged.connect(self._picked)
        self.list.itemClicked.connect(self._picked)
        column.addWidget(self.list, 1)
        self._show_folder()
        return side

    # ------------------------------------------------------------------------------------------------- the view
    def open_card(self, config: RunConfig | None = None) -> None:
        """Offer a new run. ``config`` fills the form; nothing starts before the person presses the button."""
        self.notice.hide()
        self.card.open(self.folder, config)
        self._select(None)
        self.stack.setCurrentWidget(self._card_page)

    def open_question(self, question: TourQuestion | None = None) -> None:
        """Offer a tour question. ``question`` fills the form; nothing starts before the person presses the button."""
        self.notice.hide()
        self.solve_card.open(self.folder, question)
        self._select(None)
        self.stack.setCurrentWidget(self._solve_page)

    def open_orbit(self, request: OrbitRequest | None = None) -> None:
        """Offer a launch into orbit. ``request`` fills the form; nothing flies before the person presses the button."""
        self.notice.hide()
        self.orbit_card.open(self.folder, request)
        self._select(None)
        self.stack.setCurrentWidget(self._orbit_card_page)

    def open_launch(self, directory: str | Path, request: LaunchRequest | None = None) -> None:
        """Show the Launch step of the answer in ``directory``. ``request`` fills the form; nothing is planned before
        the person presses the button."""
        directory = Path(directory).resolve()

        def show(snapshot: Snapshot) -> None:
            if isinstance(snapshot.selected, Answer) and snapshot.selected.route:
                self.answer.open_step(LAUNCH)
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

        self.notice.hide()
        self._selected = Path(directory).resolve()
        self._submit(then=show)

    def set_folder(self, folder: str | Path) -> None:
        self.folder, self._others = Path(folder).resolve(), tuple
        self._selected = self._snapshot = None
        self._show_folder()
        self.notice.hide()
        self.stack.setCurrentWidget(self.waiting)
        self._refresh()

    def _show_folder(self) -> None:
        self.folder_label.setText(str(self.folder))
        self.folder_label.setToolTip(str(self.folder))

    def _choose_folder(self) -> None:
        if folder := QFileDialog.getExistingDirectory(self, "Folder with answers and runs", str(self.folder)):
            self.set_folder(folder)

    def _picked(self, item: QListWidgetItem | None, _previous=None) -> None:
        if item is not None and item.data(Qt.UserRole) != self._selected:
            self.notice.hide()
            self._selected = item.data(Qt.UserRole)
            self._submit()

    def _select(self, directory: Path | None) -> None:
        self._selected = directory
        self.list.blockSignals(True)
        self.list.setCurrentRow(next((row for row in range(self.list.count())
                                      if self.list.item(row).data(Qt.UserRole) == directory), -1))
        self.list.blockSignals(False)

    def _show_list(self, runs: Sequence[Entry]) -> None:
        if self.shown.currentData():
            runs = [run for run in runs if not isinstance(run, Record)]
        directories = [run.directory for run in runs]
        shown = [self.list.item(row).data(Qt.UserRole) for row in range(self.list.count())]
        if directories != shown:
            self.list.blockSignals(True)
            self.list.clear()
            for run in runs:
                item, row = QListWidgetItem(self.list), _RunRow()
                item.setData(Qt.UserRole, run.directory)
                item.setToolTip(str(run.directory))
                row.show_run(run)
                item.setSizeHint(row.sizeHint())
                self.list.setItemWidget(item, row)
            self.list.blockSignals(False)
            self._select(self._selected)
        else:
            for row, run in enumerate(runs):
                self.list.itemWidget(self.list.item(row)).show_run(run)
        self.empty.setVisible(not runs)

    # ------------------------------------------------------------------------------------------------ the jobs
    def _refresh(self) -> None:
        if not self._jobs:
            self._submit()

    def _submit(self, action: Callable[[Runs], Path | None] | None = None,
                then: Callable[[Snapshot], None] | None = None) -> None:
        """Queue ``action``, then a snapshot. An action that starts a run returns its directory, to show it. ``then``
        runs in the window when the snapshot is on the page."""
        self._jobs += 1
        self._timer.stop()
        runs, reply, folder, selected = self._runs, self._reply, self.folder, self._selected
        others = tuple(self._others())

        def work() -> None:
            started, error = None, ""
            if action:
                try:
                    started = action(runs)
                except (ValueError, OSError, RuntimeError) as problem:  # RunError and AnswerError are ValueErrors
                    error = str(problem)
            reply.ready.emit(runs.snapshot(folder, started or selected, others), error, started, then)

        self._pool.start(work)

    def _arrived(self, snapshot: Snapshot, error: str, started: Path | None,
                 then: Callable[[Snapshot], None] | None) -> None:
        self._jobs -= 1
        if error:
            self.notice.setText(error)
            self.notice.show()
            self.card.refresh()
            self.solve_card.refresh()
            self.orbit_card.refresh()
        if snapshot.folder == self.folder:
            first, self._snapshot = self._snapshot is None, snapshot
            self._selected = started or self._selected
            self._show_list(snapshot.runs)
            self.partly.setVisible(not snapshot.complete)
            if self._selected is not None and snapshot.selected and snapshot.selected.directory == self._selected:
                self._select(self._selected)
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
            elif first and snapshot.runs and self.stack.currentWidget() is self.waiting:
                self._select(snapshot.runs[0].directory)
                self._submit()
            elif self._selected not in [run.directory for run in snapshot.runs] and (
                    self._selected or self.stack.currentWidget() is self.waiting):
                self.open_question()
            if then:
                then(snapshot)
        if self.isVisible() and not self._jobs:
            running = any(isinstance(run, Answer) and run.flying or not isinstance(run, Record)
                          and run.state is State.RUNNING for run in snapshot.runs)
            self._timer.start(REFRESH_MS if running else IDLE_REFRESH_MS)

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
        self._submit(lambda runs: runs.start(folder, config))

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
        if (isinstance(run, Run) and run.model
                and not confirm_model_use(self, "Resume this run?", run.model, _left(run))):
            return
        self.notice.hide()
        self._show_busy("resuming")
        self._submit(lambda runs: runs.resume(run.directory))

    # ------------------------------------------------------------------------------------------------ lifecycle
    def showEvent(self, event) -> None:  # noqa: N802 (Qt)
        super().showEvent(event)
        self._refresh()

    def hideEvent(self, event) -> None:  # noqa: N802 (Qt)
        self._timer.stop()
        super().hideEvent(event)

    def shutdown(self) -> None:
        """Stop reading. The runs go on."""
        self._timer.stop()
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
