"""The Optimize workbench (M3 and M4 of docs/design/ui-modular-workspace.md): a project tree, one editor, one Run.

::

    +-- tree --------+-- OPTIMIZE > PROJECT > NODE ............ [ VERIFIED 3/4 ] (Primary) --+
    | RESOURCES      |  Compile done > Confirm needed > Solve > Verify     OFFLINE · Mock  [gear] |
    |   Statement    +---------------------------------------------------------------------------+
    |   Problem      |  the editor of the selected node                                          |
    | SEQUENCE       |                                                                           |
    | RUNS           +---------------------------------------------------------------------------+
    | LIBRARY        |  Log | Convergence | Verification                                         |
    +----------------+---------------------------------------------------------------------------+

The page is a view over two models it does not own. :class:`StudioSession` holds the
statement, the problem and the run (the editors of :mod:`.editors` render it), and
:class:`~orbitopt.viz.workbench.sequence.SequenceRunner` derives every stage's state
from digests (``derive_states``), so the tree marks, the stage strip, the one primary
action and the title-bar chip all read the same facts in one :meth:`WorkbenchPage.refresh`.

The primary action runs the sequence up to the next human gate: **Compile** (or
**Answer and compile** while the compiler asks), **Confirm and solve**, **Run** after a
failed or cancelled solve, and **Replay** once every stage is done. Each stage's job runs
on a QThread; its result is applied on the UI thread. A finished solve is recorded in the
project folder (``project.json``), whose run records pin the manifest digest a replay
checks against.

An uncertainty changes the sequence: the pair of a deterministic and a robust solve takes
the place of the agent solve, and a statistical audit follows the guard. Its outputs are
the panels of :class:`~orbitopt.viz.robust.run_view.RobustRunView`.

The Script node shows the resources as one text (:mod:`.script`). While that text says
something the project does not, the primary action is **Apply script** and the other editors
are locked, so there is one place to change a project at a time. The chat beside it asks the
connected model for a changed script. Its answer lands in that text and waits there like any
other change, so a model never changes a project or starts a run.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import datetime
from importlib import resources
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QThread
from PySide6.QtGui import QBrush, QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from orbitopt.viz.optimize import backend
from orbitopt.viz.optimize.session import TRANSITIONS, Action, IllegalTransition, Job, Phase, StudioSession
from orbitopt.viz.optimize.settings import OptimizationSettings
from orbitopt.viz.preferences import PreferencesDialog
from orbitopt.viz.robust.run_view import OUTPUTS as ROBUST_OUTPUTS
from orbitopt.viz.robust.run_view import RobustRunView
from orbitopt.viz.robust.uncertainty_editor import UncertaintyEditor
from orbitopt.viz.theme import (BG_VOID, DANGER, HAIRLINE, INFO, INK_MUTED, INK_PRIMARY, INK_SECONDARY, PANEL,
                                SUCCESS, WARNING)
from orbitopt.viz.ui_kit import ElidedLabel, StatusBadge, mark_next_step
from orbitopt.viz.workbench import project as projects
from orbitopt.viz.workbench.chat_view import ChatPanel
from orbitopt.viz.workbench.editors import (EDITOR_QSS, ConvergenceChart, JobWorker, ProblemEditor, RunEditor,
                                            StatementEditor, button, esc, header, muted)
from orbitopt.viz.workbench.script import SIZES, Script, ScriptError, edits_between, parse, render
from orbitopt.viz.workbench.script_view import ScriptView
from orbitopt.viz.workbench.sequence import (CLAIMS, DEFAULT_SEQUENCE, PROBLEM, REPORT, RUN, STAGES, STATISTICAL, Gate,
                                             GlobalStatus, GuardView, RobustSetup, RunHandle, SequenceRunner,
                                             StageUnavailable, State, robust_variant)

__all__ = ["WorkbenchPage"]

CONNECTION = "Connection"
"""The Preferences section that holds the model connection and solver planner."""
LEGACY_PINS = "optimize/manifest_digests"
"""The app-settings key where the Optimize tabs kept run manifest digests; project.json run records replace it."""
VERB = {"compile": "Compile", "confirm": "Confirm and solve", "solve.agent": "Run", "solve.robust-pair": "Run",
        "verify.guard": "Verify", "verify.statistical": "Audit"}
"""The primary action's label when that stage is the next one a Run starts."""
RUNNING = {"compile": "Compiling…", "confirm": "Confirming…", "solve.agent": "Solving…",
           "solve.robust-pair": "Solving…", "verify.guard": "Verifying…", "verify.statistical": "Auditing…"}
STATE_WORD = {State.IDLE: "not run", State.READY: "ready", State.RUNNING: "running", State.DONE: "done",
              State.FAILED: "failed", State.STALE: "stale"}
STATE_COLOR = {State.IDLE: INK_MUTED, State.READY: INK_PRIMARY, State.RUNNING: INFO, State.DONE: SUCCESS,
               State.FAILED: DANGER, State.STALE: WARNING}
CHIP_STATE = {"VERIFIED": "verified", "UNVERIFIED": "warning", "FAILED": "failed", "TAMPERED": "failed",
              "NOT RUN": "idle"}
STAGE_NODE = {"compile": "statement", "confirm": "problem", "solve.agent": "run",
              "solve.robust-pair": "robust", "verify.guard": "run", "verify.statistical": "robust"}
"""The editor a stage's node opens: the resource the stage reads or the run it writes."""
RUN_OUTPUTS = (("convergence", "Convergence"), ("iterations", "Iterations"), ("verification", "Verification"),
               ("replay", "Replay"))
ROBUST_EXAMPLE = "two-supplier-sourcing.json"
"""The robust example of the start page, in ``orbitopt/data/robust``: a wrapped uncertain IR 1.0 document."""
_STAMP = re.compile(r"(\d{8})-(\d{6})$")
_QSS = EDITOR_QSS + f"""
#workbenchPage, #workbenchCentre, #workbenchStart, #workbenchNote {{ background: {BG_VOID}; }}
#workbenchTreePanel {{ background: {PANEL}; border-right: 1px solid {HAIRLINE}; }}
QTreeWidget#workbenchTree {{ background: {PANEL}; border: none; color: {INK_SECONDARY}; outline: 0; }}
QTreeWidget#workbenchTree::item {{ padding: 3px 2px; }}
QTreeWidget#workbenchTree::item:selected {{ background: #1c1c1c; color: {INK_PRIMARY}; }}
QLabel#projectName {{ color: {INK_PRIMARY}; font-weight: 600; padding: 2px 0; }}
QLabel#breadcrumb {{ color: {INK_SECONDARY}; letter-spacing: 1px; }}
QPushButton#stageChip {{ border: none; background: transparent; padding: 2px 4px; text-align: left; }}
QPushButton#stageChip[next="true"] {{ border-bottom: 1px solid {INK_SECONDARY}; }}
QPushButton#verificationChip {{ border: 1px solid {HAIRLINE}; background: {PANEL}; padding: 3px 8px; }}
QTabWidget#outputDock::pane {{ border: none; border-top: 1px solid {HAIRLINE}; background: {BG_VOID}; }}
QPlainTextEdit#outputLog {{ background: {BG_VOID}; color: {INK_SECONDARY}; border: none; }}
"""


def _short_digest(digest: str | None) -> str:
    return (digest or "").split(":")[-1][:4]


def _run_label(run_dir: str) -> str:
    """``10:15 UTC`` for ``runs/nl-…-20261202-101500``; the folder name when it carries no stamp."""
    name = Path(run_dir).name
    match = _STAMP.search(name)
    return f"{match.group(2)[:2]}:{match.group(2)[2:4]} UTC" if match else name


class WorkbenchPage(QWidget):
    """The Optimize workbench over one project folder (default: a fresh untitled one, created on the first run)."""

    def __init__(self, session: StudioSession | None = None, *, folder: Path | None = None, settings=None,
                 preferences: PreferencesDialog | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("workbenchPage")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(_QSS)
        self.missing = backend.missing_extras()
        self.session: StudioSession | None = None
        self.science_page = None
        self.report_panel = None
        self._thread: QThread | None = None
        self._worker: JobWorker | None = None
        self._job = None
        self._items: dict[str, QTreeWidgetItem] = {}
        self._shown_runs: tuple = ()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        if self.missing:
            self.hint_label = muted(f"<b>Optimization needs the agent extras</b><br><br>"
                                    f"Missing: {', '.join(self.missing)}.<br><br>"
                                    + esc(backend.INSTALL_HINT).replace("\n", "<br>"), color=INK_SECONDARY)
            self.hint_label.setAlignment(Qt.AlignCenter)
            outer.addWidget(self.hint_label, 1)
            return
        self.folder = Path(folder) if folder is not None else projects.untitled_location()
        self.session = session or StudioSession(root=self.folder / projects.RUNS_DIR)
        self.session.root = self.folder / projects.RUNS_DIR
        self.project = projects.Project(name=self.folder.name)
        self._renamed = False     # a name the user typed beats the draft's title and the folder name
        self.runner = SequenceRunner(self.session, root=self.session.root)
        self.statement = StatementEditor(self.session, self._show_error)
        self.problem = ProblemEditor(self.session, self._show_error)
        self.run = RunEditor(self.session, self._show_error)
        self.uncertainty = UncertaintyEditor()
        self._uncertainty_error = ""      # why the robust pair cannot run as the form stands
        self.robust = RobustRunView()
        self.script = ScriptView()
        self.chat = ChatPanel()
        self._legacy_pins = _legacy_pins(settings)
        self.statement.blank_button.clicked.connect(self.write_by_hand)
        self.run.replay_button.clicked.connect(self.replay)
        self.uncertainty.toggled.connect(self.set_uncertainty)
        self.uncertainty.changed.connect(self.refresh)
        self.robust.replay_button.clicked.connect(self.replay)
        self.robust.export_button.clicked.connect(self._export_run)
        self.script.changed.connect(self.refresh)
        self.chat.sent.connect(self.send_chat)
        self.chat.settings_button.clicked.connect(self.open_settings)
        self.script.open_button.clicked.connect(self._load_problem_dialog)
        self.script.save_button.clicked.connect(self._save_script_dialog)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setObjectName("workbenchSplitter")
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_tree_panel())
        splitter.addWidget(self._build_centre())
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([280, 1320])
        outer.addWidget(splitter, 1)
        self.settings_page = OptimizationSettings(self.session, settings)   # restores the saved connection now
        self.settings_page.setStyleSheet(_QSS)   # its look travels with it into the Preferences dialog
        self.preferences = preferences or PreferencesDialog(self)
        self.preferences.add_section(CONNECTION, self.settings_page)
        for keys, slot in ((("Ctrl+Return", "F5"), self.primary_action), (("Ctrl+.",), self.cancel),
                           (("Ctrl+J",), self.toggle_dock)):
            for key in keys:
                QShortcut(QKeySequence(key), self, activated=slot, context=Qt.WidgetWithChildrenShortcut)
        self.session.subscribe(self.refresh)
        self._log(self._connection_line())
        self.refresh()
        self.show_node("start")

    # ---------------------------------------------------------------------------------------------- layout
    def _build_tree_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("workbenchTreePanel")
        panel.setAttribute(Qt.WA_StyledBackground, True)
        panel.setMinimumWidth(190)
        col = QVBoxLayout(panel)
        col.setContentsMargins(10, 8, 6, 8)
        col.setSpacing(6)
        self.project_label = ElidedLabel("")
        self.project_label.setObjectName("projectName")
        col.addWidget(self.project_label)
        self.project_edit = QLineEdit()
        self.project_edit.setObjectName("projectNameEdit")
        self.project_edit.setToolTip("Enter to rename, Esc to cancel")
        self.project_edit.editingFinished.connect(self._commit_rename)
        self.project_edit.hide()
        col.addWidget(self.project_edit)
        self.installEventFilter(self.project_label)
        self.installEventFilter(self.project_edit)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.reset_button = button("New", "Start over: clear the problem and the run (the project's runs stay)")
        self.reset_button.clicked.connect(self.new)
        self.open_button = button("Open run…", "Replay a saved experiment or run directory, with no model call")
        self.open_button.clicked.connect(self._open_run_dialog)
        row.addWidget(self.reset_button)
        row.addWidget(self.open_button)
        row.addStretch(1)
        col.addLayout(row)
        self.tree = QTreeWidget()
        self.tree.setObjectName("workbenchTree")
        self.tree.setColumnCount(2)
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(12)
        self.tree.setRootIsDecorated(False)
        self.tree.header().setStretchLastSection(False)
        # Labels keep their full width; a long status is the part that elides.
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tree.header().setSectionResizeMode(1, QHeaderView.Stretch)
        self.tree.currentItemChanged.connect(self._on_tree_item)
        resources = self._section("RESOURCES")
        for key, label in (("statement", "Statement"), ("problem", "Problem"), ("uncertainty", "+ Add uncertainty"),
                           ("solver", "Solver setup"), ("connection", "Connection"), ("script", "Script")):
            self._node(resources, key, label)
        self._sequence_section = self._section("SEQUENCE")
        self._runs_section = self._section("RUNS")
        library = self._section("LIBRARY")
        self._node(library, "report", "Report")
        self._node(library, "science", "Science studies")
        col.addWidget(self.tree, 1)
        return panel

    def _section(self, title: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem(self.tree, [title, ""])
        item.setFlags(Qt.ItemIsEnabled)
        font = QFont(item.font(0))
        font.setBold(True)
        font.setPointSizeF(max(font.pointSizeF() - 1, 7))
        item.setFont(0, font)
        item.setForeground(0, _brush(INK_MUTED))
        item.setExpanded(True)
        return item

    def _node(self, parent: QTreeWidgetItem, key: str, label: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem(parent, [label, ""])
        item.setData(0, Qt.UserRole, key)
        item.setTextAlignment(1, Qt.AlignRight | Qt.AlignVCenter)
        self._items[key] = item
        return item

    def _build_centre(self) -> QWidget:
        centre = QWidget()
        centre.setObjectName("workbenchCentre")
        col = QVBoxLayout(centre)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        title = QHBoxLayout()
        title.setContentsMargins(12, 6, 10, 6)
        title.setSpacing(10)
        self.breadcrumb = ElidedLabel("")
        self.breadcrumb.setObjectName("breadcrumb")
        title.addWidget(self.breadcrumb, 3)
        self.message_label = ElidedLabel("")
        self.message_label.setStyleSheet(f"color: {DANGER};")
        title.addWidget(self.message_label, 2)
        self.chip_button = QPushButton()
        self.chip_button.setObjectName("verificationChip")
        self.chip_button.setToolTip("The latest run's verification, re-graded from its stored bytes. Click for the "
                                    "report.")
        self.chip = StatusBadge("idle", "NOT RUN")
        chip_row = QHBoxLayout(self.chip_button)
        chip_row.setContentsMargins(8, 0, 8, 0)
        chip_row.addWidget(self.chip)
        self.chip_button.clicked.connect(lambda: self.show_node(self._current_run_key("verification")))
        title.addWidget(self.chip_button)
        self.primary_button = button("Compile", "The next step of the sequence (Ctrl+Return)", primary=True)
        self.primary_button.setMinimumWidth(150)
        self.primary_button.clicked.connect(self.primary_action)
        title.addWidget(self.primary_button)
        col.addLayout(title)
        col.addWidget(self._build_strip())
        vertical = QSplitter(Qt.Vertical)
        vertical.setObjectName("workbenchVertical")
        vertical.setChildrenCollapsible(False)
        self.editors = QStackedWidget()
        script = QSplitter(Qt.Horizontal)
        script.setChildrenCollapsible(False)
        script.addWidget(self.script)
        script.addWidget(self.chat)
        script.setStretchFactor(0, 3)
        script.setStretchFactor(1, 2)
        self._pages: dict[str, QWidget] = {}
        for key, widget in (("start", self._build_start()), ("statement", self._scroll(self.statement)),
                            ("problem", self._scroll(self.problem)), ("run", self._scroll(self.run)),
                            ("solver", self._note_page("solver")), ("connection", self._note_page("connection")),
                            ("uncertainty", self._scroll(self.uncertainty)), ("robust", self.robust),
                            ("script", script),
                            ("other-run", self._note_page("run"))):
            self._pages[key] = widget
            self.editors.addWidget(widget)
        vertical.addWidget(self.editors)
        vertical.addWidget(self._build_dock())
        vertical.setStretchFactor(0, 3)
        vertical.setStretchFactor(1, 1)
        vertical.setSizes([640, 220])
        col.addWidget(vertical, 1)
        return centre

    def _build_strip(self) -> QWidget:
        """The sequence as chips, and the connection the next job uses (with the way to change it)."""
        from orbitopt.viz import icons

        strip = QWidget()
        strip.setObjectName("optimizeBannerRow")
        strip.setAttribute(Qt.WA_StyledBackground, True)
        row = QHBoxLayout(strip)
        row.setContentsMargins(10, 2, 8, 2)
        row.setSpacing(2)
        self.stage_chips: dict[str, QPushButton] = {}
        self._chip_row = QHBoxLayout()
        self._chip_row.setSpacing(2)
        row.addLayout(self._chip_row)
        row.addStretch(1)
        self.banner = ElidedLabel("")
        self.banner.setObjectName("optimizeBanner")
        self.banner.setMinimumWidth(60)
        row.addWidget(self.banner, 1)
        self.settings_button = button("", "Connections: model provider, model ID, timeout and solver planner")
        self.settings_button.setIcon(icons.gear_icon())
        self.settings_button.clicked.connect(self.open_settings)
        row.addWidget(self.settings_button)
        return strip

    def _show_sequence(self) -> None:
        """One tree node and one chip per stage; built again when an uncertainty changes the sequence."""
        kinds = [step.kind for step in self.runner.sequence]
        if kinds == list(self.stage_chips):
            return
        self.tree.blockSignals(True)
        try:
            for kind in self.stage_chips:
                del self._items[f"stage:{kind}"]
            self._sequence_section.takeChildren()
            for kind in kinds:
                self._node(self._sequence_section, f"stage:{kind}", STAGES[kind].title)
        finally:
            self.tree.blockSignals(False)
        while self._chip_row.count():
            old = self._chip_row.takeAt(0).widget()
            old.hide()                      # deleted by a later event, and painted until then
            old.deleteLater()
        self.stage_chips.clear()
        for kind in kinds:
            if self.stage_chips:
                arrow = QLabel("›")
                arrow.setStyleSheet(f"color: {INK_MUTED}; padding: 0 4px;")
                self._chip_row.addWidget(arrow)
            chip = QPushButton(STAGES[kind].title)
            chip.setObjectName("stageChip")
            chip.setCursor(Qt.PointingHandCursor)
            chip.clicked.connect(lambda _c=False, k=kind: self.show_node(f"stage:{k}"))
            self.stage_chips[kind] = chip
            self._chip_row.addWidget(chip)

    def _build_start(self) -> QWidget:
        """Wireframe A: an empty project offers the bundled examples, which the offline mock compiles."""
        page = QWidget()
        page.setObjectName("workbenchStart")
        col = QVBoxLayout(page)
        col.setContentsMargins(28, 22, 28, 22)
        col.setSpacing(10)
        col.addWidget(header("Start a project"))
        self.example_buttons: dict[str, QPushButton] = {}
        for ex in backend.EXAMPLES:
            row = QHBoxLayout()
            b = button(f"Example: {ex.title}", f"Load the statement and the offline mock's scripted replies: "
                                               f"{ex.prompt}")
            b.setMinimumWidth(320)
            b.setStyleSheet("text-align: left; padding-left: 10px;")
            b.clicked.connect(lambda _c=False, k=ex.key: self.load_example(k))
            self.example_buttons[ex.key] = b
            row.addWidget(b)
            row.addWidget(muted("runs offline", wrap=False, color=INK_MUTED))
            row.addStretch(1)
            col.addLayout(row)
        row = QHBoxLayout()
        self.robust_example_button = button("Example: Two suppliers, uncertain prices",
                                            "A problem with two uncertain prices: solve it at the quotes and "
                                            "against the whole range, and compare the two plans")
        self.robust_example_button.setMinimumWidth(320)
        self.robust_example_button.setStyleSheet("text-align: left; padding-left: 10px;")
        self.robust_example_button.clicked.connect(self.load_robust_example)
        row.addWidget(self.robust_example_button)
        row.addWidget(muted("runs offline, with uncertainty", wrap=False, color=INK_MUTED))
        row.addStretch(1)
        col.addLayout(row)
        others = QHBoxLayout()
        others.addWidget(muted("or", wrap=False, color=INK_MUTED))
        describe = button("Describe your problem", "Write the statement in your own words, then Compile")
        describe.clicked.connect(self._describe)
        by_chat = button("Set up by chat", "Tell the connected model what you want; it writes the script")
        by_chat.clicked.connect(self._start_chat)
        by_hand = button("Write by hand", "Skip the compiler: start from a blank problem")
        by_hand.clicked.connect(self.write_by_hand)
        open_run = button("Open run…", "Replay a saved experiment or run directory, with no model call")
        open_run.clicked.connect(self._open_run_dialog)
        self.load_button = button("Load problem…", "Open a problem document (.json) or a script (.yaml)")
        self.load_button.clicked.connect(self._load_problem_dialog)
        for b in (describe, by_chat, by_hand, self.load_button, open_run):
            others.addWidget(b)
        others.addStretch(1)
        col.addLayout(others)
        col.addStretch(1)
        return page

    def _note_page(self, kind: str) -> QWidget:
        """The small editors without a form of their own: solver setup, connection, an older run."""
        page = QWidget()
        page.setObjectName("workbenchNote")
        col = QVBoxLayout(page)
        col.setContentsMargins(20, 14, 20, 14)
        col.setSpacing(10)
        title = {"solver": "Solver setup", "connection": "Connection", "run": "Run"}[kind]
        col.addWidget(header(title))
        text = muted("")
        col.addWidget(text, alignment=Qt.AlignTop)
        setattr(self, f"_{kind}_note", text)
        if kind in ("solver", "connection"):
            open_prefs = button("Connections…", "Model provider, model ID, timeout and solver planner")
            open_prefs.clicked.connect(self.open_settings)
            col.addWidget(open_prefs, alignment=Qt.AlignLeft)
        else:
            self.other_run_button = button("Replay this run", "Re-execute the run from its record, checked against "
                                                              "the manifest digest the project pins")
            self.other_run_button.clicked.connect(lambda: self.open_run(self._other_run))
            col.addWidget(self.other_run_button, alignment=Qt.AlignLeft)
        col.addStretch(1)
        return page

    def _build_dock(self) -> QWidget:
        self.dock = QTabWidget()
        self.dock.setObjectName("outputDock")
        self.dock.setDocumentMode(True)
        self.dock.tabBar().setDrawBase(False)   # the native base paints a light line under the tabs
        self.log = QPlainTextEdit()
        self.log.setObjectName("outputLog")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.dock.addTab(self.log, "Log")
        self.chart = ConvergenceChart()
        self.chart.setMinimumHeight(150)
        self.dock.addTab(self.chart, "Convergence")
        self.verification_label = muted("")
        self.verification_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.verification_label.setContentsMargins(10, 8, 10, 8)
        self.dock.addTab(self._scroll(self.verification_label), "Verification")
        self.dock.setMinimumHeight(120)
        return self.dock

    @staticmethod
    def _scroll(widget: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        area.setWidget(widget)
        area.viewport().setObjectName("optimizeViewport")
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        return area

    # ------------------------------------------------------------------------------------------- navigation
    def show_node(self, key: str) -> None:
        """Select ``key`` in the tree (or show the start page) and open its editor."""
        item = self._items.get(key)
        if item is not None and self.tree.currentItem() is not item:
            self.tree.setCurrentItem(item)     # opens it through _on_tree_item
            return
        if item is None:
            self.tree.setCurrentItem(None)
        self._open(key)

    def _on_tree_item(self, item: QTreeWidgetItem | None, _previous=None) -> None:
        key = item.data(0, Qt.UserRole) if item is not None else None
        if key:
            self._open(key)

    def _open(self, key: str) -> None:
        self._node_key = key
        if key.startswith("stage:"):
            kind = key.removeprefix("stage:")
            page = STAGE_NODE[kind]
            if self._robust_run() is not None and kind == "verify.guard":
                page = "robust"
            if page == "robust":
                self.robust.show_output({"verify.guard": "verification", "verify.statistical": "statistical"}
                                        .get(kind, "distributions"))
        elif key.startswith("run:"):
            run_dir, _, output = key.removeprefix("run:").partition("#")
            current = self._current_run_dir()
            robust = self._robust_run() is not None
            page = "other-run" if run_dir != current else "robust" if robust else "run"
            if page == "robust" and output:
                self.robust.show_output(output)
            if page == "other-run":
                self._show_other_run(run_dir)
            if output in ("convergence", "verification"):
                self.dock.show()
                self.dock.setCurrentIndex(1 if output == "convergence" else 2)
        elif key == "report":
            page = "report"
            self._ensure_report()
        elif key == "science":
            page = "science"
            self._ensure_science()
        else:
            page = key
        self.editors.setCurrentWidget(self._pages[page])
        if page == "script":
            self._show_script()
        self._render_breadcrumb()

    def _ensure_report(self) -> None:
        """Library > Report: the scientific report over the current session and runner."""
        if "report" in self._pages:
            return
        from orbitopt.viz.workbench.report_panel import ReportPanel

        self.report_panel = ReportPanel()
        self.report_panel.replay_requested.connect(self.replay)
        self.report_panel.refresh(self.session, self.runner, self.project, self.folder)
        widget = self._scroll(self.report_panel)
        self._pages["report"] = widget
        self.editors.addWidget(widget)

    def _ensure_science(self) -> None:
        """Library > Science studies: the E15-09 record and its replay."""
        if "science" in self._pages:
            return
        from orbitopt.viz.optimize.science import ScienceRecordError
        from orbitopt.viz.optimize.science_view import SciencePanel

        try:
            self.science_page = SciencePanel()
            widget = self._scroll(self.science_page)
        except (ScienceRecordError, OSError) as exc:
            widget = muted(f"<b>Science record not readable</b><br><br>{esc(str(exc))}", color=INK_SECONDARY)
        self._pages["science"] = widget
        self.editors.addWidget(widget)

    def _show_other_run(self, run_dir: str) -> None:
        self._other_run = self.folder / run_dir
        robust = any(r.dir == run_dir and r.format == projects.ROBUST_FORMAT for r in self.project.runs)
        self._run_note.setText("A robust pair of this project. Opening it also brings back its problem and its "
                               "uncertainty." if robust else "")
        self.other_run_button.setText("Open this run" if robust else "Replay this run")

    def _robust_run(self) -> RunHandle | None:
        """The robust pair on screen: the last run, while the sequence is the robust one."""
        run = self.runner.outputs.get(RUN)
        return run if run is not None and run.kind == "robust" and "solve.robust-pair" in self.stage_chips else None

    def _current_run_dir(self) -> str | None:
        robust, result = self._robust_run(), self.session.result
        if robust is None and result is None:
            return None
        path = Path(robust.path if robust is not None else result.experiment_dir)
        try:
            return path.resolve().relative_to(self.folder.resolve()).as_posix()
        except ValueError:
            return None

    def _current_run_key(self, output: str) -> str:
        run_dir = self._current_run_dir()
        if run_dir:
            return f"run:{run_dir}#{output}"
        return "robust" if self._robust_run() is not None else "run"

    def toggle_dock(self) -> None:
        self.dock.setVisible(not self.dock.isVisible())

    def open_settings(self) -> None:
        """Show Preferences on the model and planner connection."""
        self.preferences.open_section(CONNECTION)

    # --------------------------------------------------------------------------------------------- actions
    def _show_error(self, message: str) -> None:
        self.message_label.setText(message)
        self.message_label.setToolTip(message)
        if message:
            self._log(f"refused: {message}")

    def _safely(self, fn, *args) -> bool:
        try:
            fn(*args)
        except (IllegalTransition, ValueError) as exc:
            self._show_error(str(exc))
            return False
        return True

    def _log(self, line: str) -> None:
        self.log.appendPlainText(f"{datetime.now():%H:%M:%S}  {line}")

    def _fresh_runner(self) -> None:
        """A new lineage (New, Write by hand, Open run): no stage has run on it yet, and nothing is uncertain."""
        self.runner = SequenceRunner(self.session, root=self.session.root)
        self.uncertainty.clear()
        self.robust.show_view(None)

    # ---------------------------------------------------------------------------------------------- script
    def _script_text(self) -> str:
        """The project as a script; ``ValueError`` when the Uncertainty form holds something no script can."""
        s, form = self.session, self.uncertainty
        spec, solver = None, {"planner": s.planner, "seed": s.seed}
        if form.on:
            spec, solver = form.spec(), {key: getattr(form, key).value() for key in SIZES}
        return render(Script(None if s.draft is None else s.draft.doc, s.prompt, spec, solver),
                      stages=[STAGES[step.kind].title for step in self.runner.sequence], compiled_from=s.prompt)

    def _show_script(self) -> None:
        try:
            self.script.show_script(self._script_text())
        except ValueError as exc:
            self.script.show_script(None, f"The Uncertainty form has to be finished first. {exc}")

    def apply_script(self) -> bool:
        """Make the project say what the text on screen says. Only what differs changes, so a run stays current when
        its inputs do."""
        script, text = self.script.script, self.script.edit.toPlainText()
        if script is None or self.busy:
            return False
        draft = self.session.draft
        if script.problem is None or draft is None:
            return self.open_script(text)
        edits = edits_between(draft.doc, script.problem)
        if edits and not self._safely(self.session.apply_all, edits):
            return False
        self._set_solver(script)
        self.script.adopt(text)             # last: every step above renders the project half changed
        self._show_error("")
        self._log("script: applied" + (f", {len(edits)} change(s) to the problem" if edits else ""))
        self.refresh()
        return True

    def open_script(self, text: str) -> bool:
        """Start over from a script: its problem, or the statement to compile, replaces what is on screen."""
        try:
            script = parse(text)
        except ScriptError as exc:
            self._show_error(f"The script does not read. {exc}")
            return False
        s = self.session
        if not (self._safely(s.reset) and self._safely(s.select_example, None)
                and self._safely(s.set_prompt, script.statement)):
            return False
        if script.problem is not None and not self._safely(s.start_from, script.problem):
            return False
        self._fresh_runner()
        self.refresh()                      # the form's table takes the problem's parameters
        self._set_solver(script)
        self.script.adopt(text)
        self._show_error("")
        self._log("script: opened")
        self.refresh()
        self.show_node("script")
        return True

    def _start_chat(self) -> None:
        self.show_node("script")
        self.chat.edit.setFocus()

    def send_chat(self, text: str) -> None:
        """Ask the connected model about the script on screen, also when it holds changes that are not applied."""
        if self.busy or not self.session.provider.real:
            return
        self._show_script()
        if self.script.edit.isReadOnly():
            self._show_error(self.script.note.text())
            return
        choice, earlier = self.session.provider, self.chat.transcript()
        script, results = self.script.edit.toPlainText(), self._results_text()

        def work(_report, _cancelled):
            from orbitopt.viz.workbench.chat import ask

            return ask(backend.build_chat_provider(choice), text, script=script, earlier=earlier, results=results)

        self.chat.add("you", text)
        self._log(f"chat: asked {choice.model}")
        self._launch(Job("chat", work, 0))

    def _chat_answered(self, answer) -> None:
        proposed = answer.script is not None and self.script.propose(answer.script)
        note = ""
        if answer.errors:
            note = "Its script had errors and was not taken over: " + "; ".join(answer.errors[:3])
        elif proposed:
            note = "The changed script is on the left. Check the marked lines, then click Apply script."
            if answer.own_numbers:
                note += f" Numbers the model chose or worked out itself: {', '.join(answer.own_numbers)}."
        elif answer.script is not None:
            note = "Its script says what the project already says."
        self.chat.add("model", answer.reply, note)
        self._log(f"chat: answered, {answer.tokens} tokens"
                  + (", a changed script waits for Apply" if proposed else ""))
        self.refresh()

    def _results_text(self) -> str:
        """What the last run found, for the chat; empty before the first run."""
        status = self.runner.global_status()
        if status.label == "NOT RUN":
            return ""
        lines = [status.text + (" (the project changed since this run)" if status.stale else "")]
        view = self.session.run_view()
        if self._robust_run() is not None:
            lines.append(self.robust.plans.text())
            audit = self.runner.outputs.get(STATISTICAL)
            if audit is not None:
                lines.append(f"Statistical audit: {audit['status']}")
        elif view is not None:
            lines.append(f"Run status: {view.status}")
            if view.best:
                best = {key: view.best.get(key) for key in ("x", "objective_values", "constraint_residuals")}
                lines.append(f"Best point: {json.dumps(best, default=str)}")
        return "\n".join(lines)

    def _set_solver(self, script: Script) -> None:
        """Take over the script's uncertainty and solver setup, each only where it differs."""
        form = self.uncertainty
        if script.spec is None:
            form.on = False
            if script.solver["seed"] != self.session.seed:
                self.session.set_seed(script.solver["seed"])
            planner = script.solver["planner"]
            if planner != self.session.planner:
                self.session.set_planner(planner)
                self.settings_page.planner_combo.setCurrentIndex(self.settings_page.planner_combo.findData(planner))
                self._log(f"script: the solver planner is now {planner}")
            return
        try:
            now = parse(self._script_text())
        except ValueError:                  # ScriptError is one: the form is off or not finished
            now = None
        if now is None or (now.spec, now.solver) != (script.spec, script.solver):
            form.load(script.spec, **script.solver)

    def _blocked_by_script(self) -> bool:
        """Refuse to replace a project while its script holds changes that are not applied."""
        if self.script.pending:
            self._show_error("The script has changes that are not applied. Apply or discard them first.")
        return self.script.pending

    def _save_script_dialog(self) -> None:
        name = re.sub(r"[^\w-]+", "-", self._project_name()).strip("-").lower() or "script"
        path, _filter = QFileDialog.getSaveFileName(self, "Save the script", str(self.folder.parent / f"{name}.yaml"),
                                                    "Script (*.yaml)")
        if path:
            try:
                Path(path).write_text(self.script.edit.toPlainText(), encoding="utf-8")
                self._log(f"script: saved as {path}")
            except OSError as exc:
                self._show_error(f"Not saved: {exc}")

    def load_example(self, key: str) -> None:
        if self._blocked_by_script():
            return
        if self._safely(self.session.select_example, key):
            self.show_node("statement")

    def set_uncertainty(self, on: bool) -> None:
        """Add the uncertainty to the problem on screen, or remove it; the sequence follows."""
        if on == self.uncertainty.on or self.busy:
            return
        self.uncertainty.on = on
        self._log("uncertainty: " + ("added, a Run now solves the robust pair" if on else "removed"))
        self.refresh()

    def _sync_uncertainty(self) -> None:
        """The form follows the problem, the runner's setup and sequence follow the form."""
        draft, form, runner = self.session.draft, self.uncertainty, self.runner
        form.sync(None if draft is None else draft.doc)
        self._uncertainty_error = ""
        setup = None
        if form.on:
            try:
                if draft is None or not draft.valid:
                    raise ValueError("The problem is not valid yet.")
                setup = form.setup(draft.doc)
            except ValueError as exc:
                self._uncertainty_error, setup = str(exc), RobustSetup({})
        form.show_error(self._uncertainty_error)
        runner.uncertainty = setup
        runner.set_sequence(robust_variant(DEFAULT_SEQUENCE) if form.on else DEFAULT_SEQUENCE)
        self._show_sequence()

    def load_problem(self, document, *, spec=None, **sizes) -> bool:
        """Open a problem document, plain or wrapped with its uncertainty (``spec`` and ``sizes``: the run a stored
        pair recorded). It replaces the problem on screen."""
        from orbitopt.viz.robust.config import spec_of

        if self._blocked_by_script():
            return False
        wrapped = isinstance(document, dict) and "problem" in document
        problem = document["problem"] if wrapped else document
        if not isinstance(problem, dict) or "variables" not in problem:
            self._show_error("This file holds no problem: it names no variables.")
            return False
        if not self._safely(self.session.start_from, problem):
            return False
        self._show_error("")
        self.chat.clear()
        self._fresh_runner()
        self.refresh()                      # the form's table takes the problem's parameters
        if wrapped:
            self.uncertainty.load(spec or spec_of(document), **sizes)
            self.refresh()
            self._check_form(document)
        self.show_node("uncertainty" if wrapped else "problem")
        return True

    def _check_form(self, document) -> None:
        """Say so when the form cannot hold every operator or set of the document it was filled from."""
        from orbitopt.viz.robust.config import validate_wrapped, wrapped_document

        if self._uncertainty_error:
            return
        given, _errors = validate_wrapped(document)
        shown, _errors = validate_wrapped(wrapped_document(document["problem"], self.runner.uncertainty.spec))
        if given is None or shown is None or given.digest() != shown.digest():
            self._log("uncertainty: the file scores its items in a way this form cannot show. A new run uses the "
                      "form, not the file.")

    def load_robust_example(self) -> None:
        text = resources.files("orbitopt").joinpath("data", "robust", ROBUST_EXAMPLE).read_text(encoding="utf-8")
        self.load_problem(json.loads(text))

    def _load_problem_dialog(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(self, "Open a problem document or a script",
                                                    str(self.folder.parent),
                                                    "Problem or script (*.json *.yaml *.yml);;All files (*)")
        if path:
            try:
                text = Path(path).read_text(encoding="utf-8")
                if Path(path).suffix.lower() in (".yaml", ".yml"):
                    if not self._blocked_by_script() and self.open_script(text):
                        self.chat.clear()
                    return
                document = json.loads(text)
            except (OSError, ValueError) as exc:
                self._show_error(f"Cannot read {Path(path).name}: {exc}")
                return
            self.load_problem(document)

    def _describe(self) -> None:
        self.show_node("statement")
        self.statement.prompt_edit.setFocus()

    def write_by_hand(self) -> None:
        if not self._blocked_by_script() and self._safely(self.session.start_blank):
            self._fresh_runner()
            self.refresh()
            self.show_node("problem")

    def new(self) -> None:
        if self._safely(self.session.reset):
            self.chat.clear()
            self.script.discard()
            self._fresh_runner()
            self.refresh()
            self.show_node("start")

    def cancel(self) -> None:
        if self.session.can(Action.CANCEL):
            self._safely(self.session.cancel)

    def primary_action(self) -> None:
        """Run the sequence to its next human gate, or replay a finished one (the single primary button)."""
        _label, enabled = self._primary()
        if not enabled or self.busy:
            return
        if self.script.pending:
            self.apply_script()
            return
        step = self.runner.next()
        if step.kind is None:
            self.replay()
            return
        if step.kind == "compile" and self.session.phase is Phase.CLARIFYING:
            prompt = backend.with_answers(self.session.prompt, self.session.compile_view.questions,
                                          self.statement.answers())
            if not self._safely(self.session.set_prompt, prompt):
                return
        self._advance(approve=step.action == "gate")

    def _advance(self, approve: bool = False) -> None:
        """Start the next stage when a Run may (``approve`` passes one human gate); otherwise stop and render."""
        step = self.runner.next()
        if not (step.action == "run" or (step.action == "gate" and approve)):
            self.refresh()
            return
        try:
            job = self.runner.start(step.kind, approve=True)
        except StageUnavailable as exc:
            self._show_error(str(exc))
            self.refresh()
            return
        self._show_error("")
        self._log(f"{step.kind}: started")
        self._launch(job)

    def replay(self) -> None:
        """Replay the run just made, with no model call: the fifth click of the first run."""
        if self.busy or self._blocked_by_script():
            return
        if self._robust_run() is not None:
            self._log("replay: solving both sides again")
            self._launch(self.runner.replay_job())
            return
        try:
            job = self.session.replay()
        except IllegalTransition as exc:
            self._show_error(str(exc))
            return
        self._log("replay: started (no model is called)")
        self._launch(job)

    def _open_run_dialog(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Open an experiment or run directory", str(self.session.root))
        if path:
            self.open_run(Path(path))

    def open_run(self, path: Path) -> None:
        """Replay ``path``, checked against the manifest digest the project's run record pins (or, for a run the
        old Optimize tabs made, the digest they kept in the app settings). With neither it reads UNVERIFIED."""
        if self.busy or self._blocked_by_script():
            return
        path = Path(path)
        if (path / "robust.json").is_file():
            self._open_robust(path)
            return
        if (path / "result.json").is_file() and (path / "manifest.json").is_file():
            self._open_sealed(path)
            return
        digest = next((r.manifest_digest for r in self.project.runs
                       if (self.folder / r.dir).resolve() == path.resolve()), None) \
            or self._legacy_pins.get(str(path.resolve()))
        try:
            job = self.session.replay(path, expected_manifest_digest=digest)
        except IllegalTransition as exc:
            self._show_error(str(exc))
            return
        self._fresh_runner()
        self._log(f"replay: {path.name} " + ("against the digest the project pins" if digest else
                                             "against its own manifest (no pinned digest)"))
        self._launch(job)

    def _open_robust(self, path: Path) -> None:
        """Show the stored pair in ``path``, graded from its bytes, with its problem and uncertainty in the editors.
        A pair the project recorded is also checked against the digest its record pins."""
        from orbitopt.viz.robust import studio

        try:
            view = studio.load_experiment(path)
            record = json.loads((path / "robust.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError) as exc:
            self._show_error(f"Cannot open {path.name}: {exc}")
            return
        if view["document"] is None:
            if self._safely(self.session.reset):
                self._fresh_runner()
                self.robust.show_view(view)
                self._log(f"open: {path.name}, a sealed run graded {view['deterministic']['verdict']}")
                self.refresh()
                self.show_node("robust")
            return
        sizes = {k: record[k] for k in ("samples", "budget", "seed") if record.get(k) is not None}
        if not self.load_problem(view["document"], spec=record.get("spec"), **sizes):
            return
        self.session.confirm()              # a stored pair parsed, so its problem is valid
        run = RunHandle("robust", path, view["robust"]["manifest_digest"], self.session.confirmed.digest())
        try:
            self.runner.adopt(run)
        except ValueError as exc:
            self._log(f"open: the statistical audit of {path.name} does not read: {exc}")
        self.robust.show_view(view)
        self.robust.show_audit(self.runner.outputs.get(STATISTICAL))
        self._log(f"open: {path.name}, graded from its stored bytes: {self.runner.global_status().text}")
        pinned = next((r for r in self.project.runs if (self.folder / r.dir).resolve() == path.resolve()), None)
        self.refresh()
        self.show_node(self._current_run_key("distributions"))
        if pinned is not None and projects.check_run(self.folder, pinned) == projects.DIVERGED:
            self._show_error(f"{path.name} changed since the project recorded it.")

    def _open_sealed(self, path: Path) -> None:
        """Grade a bare sealed run and keep a copy in the project's folder, to look at only."""
        from orbitopt.viz.robust import studio

        try:
            imported = studio.import_sealed_run(path, self.session.root)
        except (OSError, ValueError) as exc:
            self._show_error(f"Cannot open {path.name}: {exc}")
            return
        self._open_robust(Path(imported["directory"]))

    def _export_run(self) -> None:
        """Copy the pair on screen, whole, to a new folder inside the chosen one."""
        from orbitopt.viz.robust import studio

        source = Path(self.robust.view["directory"])
        chosen = QFileDialog.getExistingDirectory(self, "Export the run into this folder")
        if chosen:
            try:
                self._log(f"export: {studio.export_experiment(source, Path(chosen) / source.name)}")
            except (OSError, ValueError) as exc:
                self._show_error(f"Not exported: {exc}")

    # ------------------------------------------------------------------------------------------ the thread
    def _launch(self, job) -> None:
        self._job = job
        self._thread = QThread(self)
        self._worker = JobWorker(job)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress, Qt.QueuedConnection)
        self._worker.finished.connect(self._on_finished, Qt.QueuedConnection)
        self._worker.failed.connect(self._on_failed, Qt.QueuedConnection)
        self._thread.start()
        self.refresh()

    def _end_thread(self):
        job, self._job = self._job, None
        thread, self._thread, self._worker = self._thread, None, None
        if thread is not None:
            thread.quit()
            thread.wait(5000)
        return job

    @property
    def busy(self) -> bool:
        return self._thread is not None

    def _on_progress(self, update) -> None:
        if self.session.job is not None:      # a compile or a solve: the session renders its progress
            self.session.job_progress(self.session.job, update)
        elif isinstance(update, str):
            self._log(f"{self._job.kind}: {update}" if self._job is not None else update)

    def _on_finished(self, result) -> None:
        job = self._end_thread()
        if job is None:
            return
        if job is self.runner.job:
            outcome = self.runner.finished(job, result)
            self._stage_finished(job.kind, outcome.ok, outcome.note)
        elif job.kind == "chat":
            self._chat_answered(result)
        elif self.session.job is None:
            self._robust_replayed(self.runner.replayed(job, result).value)
        else:
            self.session.job_finished(job, result)
            self._replay_finished()

    def _on_failed(self, message: str) -> None:
        job = self._end_thread()
        if job is None:
            return
        if job is self.runner.job:
            self.runner.failed(job, message)
            self._stage_finished(job.kind, False, message)
        elif job.kind == "chat":
            self.chat.add("model", "", f"No answer. {message}")
            self._log(f"chat: {message}")
            self.refresh()
        elif self.session.job is None:
            self._robust_replayed(None, message)
        else:
            self.session.job_failed(job, message)
            self._replay_finished()

    def _stage_finished(self, kind: str, ok: bool, note: str) -> None:
        self._log(f"{kind}: {self._describe_stage(kind, ok, note)}")
        if kind == "solve.agent" and self.session.result is not None:
            self._record_run(self.session.result.experiment_dir)
        if not ok:
            if self.session.job is None and kind in ("solve.robust-pair", "verify.statistical"):
                self._show_error(note)
            self.refresh()
            self.show_node("uncertainty" if kind == "solve.robust-pair" else f"stage:{kind}")
            return
        if kind == "solve.robust-pair":
            self._show_new_pair()
        elif kind == "verify.statistical":
            self.robust.show_audit(self.runner.outputs[STATISTICAL])
        if kind == "compile":
            self.show_node("problem")
        elif kind == "verify.guard" and self._robust_run() is None:
            self.refresh()
            self.show_node(self._current_run_key("verification"))
        self._advance()

    def _show_new_pair(self) -> None:
        from orbitopt.viz.robust import studio

        run = self._robust_run()
        self._record_run(run.path)
        self.robust.show_view(studio.load_experiment(run.path))
        self.refresh()
        self.show_node(self._current_run_key("distributions"))

    def _robust_replayed(self, report, error: str = "") -> None:
        self.robust.show_replay(report, error)
        self._log("replay: " + (error or ("EQUAL" if report["consistent"] else "DIVERGED")))
        self.refresh()
        self.show_node(self._current_run_key("replay"))
        self.robust.show_output("replay")   # a run outside the project has no node to do it

    def _replay_finished(self) -> None:
        result = self.session.replay_result
        if result is not None:
            self._log(f"replay: {result.status} ({'digest checked' if result.digest_checked else 'no pinned digest'})")
        self.refresh()
        self.show_node(self._current_run_key("replay"))

    def _describe_stage(self, kind: str, ok: bool, note: str) -> str:
        s = self.session
        if kind == "compile" and s.compile_view is not None:
            cv = s.compile_view
            word = {"compile": "accepted"}.get(cv.outcome, cv.outcome.replace("_", " "))
            return (f"{word.upper()} after {cv.attempts} round(s), {cv.tokens} tokens "
                    f"({s.provider.label})")
        if kind == "confirm" and ok:
            return f"problem frozen, digest {_short_digest(s.digest)}…"
        if kind == "solve.agent" and s.result is not None:
            outcome = s.result.trace["outcome"]
            return (f"{outcome['status'].replace('_', ' ')} after {len(s.result.trace['iterations'])} iteration(s), "
                    f"saved as {s.result.experiment_dir.name}")
        if kind == "solve.robust-pair" and ok:
            return f"both sides solved, saved as {self.runner.outputs[RUN].path.name}"
        if kind == "verify.statistical" and ok:
            return self.runner.outputs[STATISTICAL]["status"].replace("_", " ")
        if kind == "verify.guard" and ok:
            return f"re-graded from the stored bytes: {self.runner.global_status().text}"
        return "done" if ok else f"failed: {note}"

    def _record_run(self, run_dir: Path) -> None:
        """Keep the run in the project folder: problem.json, prompt.txt and the run record in project.json."""
        s = self.session
        if s.confirmed is None:
            return
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            doc = s.confirmed.to_dict()
            (self.folder / projects.ProblemRef.path).write_text(
                json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
            statement = None
            if s.prompt.strip():
                (self.folder / projects.Statement.path).write_text(s.prompt, encoding="utf-8")
                statement = projects.Statement()
            uncertainty, solver = None, projects.Solver("agent", s.planner, None, s.seed)
            if self._robust_run() is not None:
                section = json.loads((run_dir / "robust.json").read_text(encoding="utf-8"))["document"]["uncertainty"]
                (self.folder / projects.Uncertainty.path).write_text(
                    json.dumps(section, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
                uncertainty = projects.Uncertainty()
                solver = projects.Solver("robust-pair", None, None, self.runner.uncertainty.seed)
            updated = replace(self.project,
                              name=self.project.name if self._renamed else str(doc.get("title") or self.project.name),
                              statement=statement,
                              problem=projects.ProblemRef(digest=s.confirmed.digest()),
                              connection=projects.Connection(s.provider.kind, s.provider.model),
                              uncertainty=uncertainty, solver=solver,
                              sequence=tuple(projects.Stage(t.kind, t.enabled) for t in self.runner.sequence))
            updated = projects.add_run(updated, self.folder, run_dir)
            projects.save(updated, self.folder)
            self.project = updated
        except (OSError, ValueError) as exc:       # ProjectError is a ValueError
            self._log(f"project: the run was not recorded in {self.folder}: {exc}")

    def shutdown(self) -> None:
        """Cancel a running job and wait for its thread (window close)."""
        if self._job is not None:
            self._job.cancel.set()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(10000)
        if self.science_page is not None:
            self.science_page.shutdown()

    # ------------------------------------------------------------------------------------------- rendering
    def _primary(self) -> tuple[str, bool]:
        """The primary action's label and whether it can run now, from the next stage of the sequence."""
        s = self.session
        if s.phase is Phase.REPLAYING:
            return "Replaying…", False
        if self.script.pending:
            return "Apply script", self.script.script is not None and not self.busy
        step = self.runner.next()
        if step.action == "running":
            return RUNNING.get(step.kind, f"{STAGES[step.kind].title}…"), False
        if step.kind is None:
            if self._robust_run() is not None:
                return "Replay", not self.busy
            return "Replay", s.result is not None and Action.REPLAY in TRANSITIONS[s.phase] and not self.busy
        if step.kind == "compile" and s.phase is Phase.CLARIFYING:
            return "Answer and compile", not self.busy
        if step.kind == "compile" and step.action == "blocked" and s.draft is not None:
            return VERB["confirm"], False         # written by hand: no compile, the problem is not valid yet
        if self._uncertainty_error and step.kind in ("confirm", "solve.robust-pair"):
            return VERB[step.kind], False
        return VERB.get(step.kind, STAGES[step.kind].title), step.action in ("run", "gate") and not self.busy

    def refresh(self) -> None:
        """Render everything from the session and the runner's derived states."""
        if self.session is None:
            return
        self._sync_uncertainty()
        states = self.runner.states()
        step = self.runner.next()
        status = self.runner.global_status()
        guard: GuardView | None = self.runner.outputs.get(REPORT)
        for editor in (self.statement, self.problem, self.run):
            editor.refresh()
        self._render_connection()
        self._render_primary(step, states)
        self._render_chip(status)
        self._render_strip(states, step)
        self._render_tree(states)
        self.chart.set_view(self.session.run_view())
        self.verification_label.setText(self._verification_html(status, guard))
        if getattr(self, "report_panel", None) is not None:
            self.report_panel.refresh(self.session, self.runner, self.project, self.folder)
        self.message_label.setText(self.session.error or self.message_label.text())
        idle = not self.busy and self.session.phase not in (Phase.COMPILING, Phase.RUNNING, Phase.REPLAYING)
        self.script.setEnabled(idle)
        self.chat.show_state(self.session.provider.model if self.session.provider.real else None, idle,
                             thinking=self._job is not None and self._job.kind == "chat")
        self.reset_button.setEnabled(idle)
        idle = idle and not self.script.pending     # one place to change the project at a time
        for widget in (self.settings_page, self.settings_button, self.open_button, self.script.open_button,
                       self.robust_example_button, self.load_button, *self.example_buttons.values()):
            widget.setEnabled(idle)
        self.uncertainty.setEnabled(idle)
        self.robust.set_idle(idle)
        solving_pair = self.runner.job is not None and self.runner.job.kind == "solve.robust-pair"
        for editor in (self.statement, self.problem):       # the session is not in a running phase for a pair
            editor.setEnabled(not solving_pair and not self.script.pending)
        if self.editors.currentWidget() is self._pages["script"]:
            self._show_script()
        self._render_breadcrumb()

    def _render_connection(self) -> None:
        s = self.session
        provider = s.provider
        connection = f"{provider.model} ({provider.kind.replace('_', ' ')})" if provider.real else "OFFLINE · Mock"
        planner = "Rule-based planner" if s.planner == "rule" else "LLM planner"
        self.banner.setText(f"{connection}   /   {planner}")
        self.banner.setToolTip(s.banner)
        self.banner.setProperty("offline", "false" if s.real_provider else "true")
        self.banner.style().unpolish(self.banner)
        self.banner.style().polish(self.banner)
        self._connection_note.setText(f"{esc(s.banner)}<br><br>The live connection is an app preference; the "
                                      "project records the kind and model each run used, never a key.")
        if self.uncertainty.on:
            self._solver_note.setText("Mode <b>robust pair</b>. The registry picks one solver for the problem at its "
                                      "stated values and one for the risk criterion. Budget and seed are set with "
                                      "the uncertainty.")
            return
        self._solver_note.setText(f"Mode <b>agent</b> · planner <b>{esc(s.planner)}</b> · seed {s.seed}.<br><br>"
                                  "The planner is set under Connections. The solver allow-list and the limits get "
                                  "their own form later (M5); the runtime's defaults apply now.")

    def _render_primary(self, step, states) -> None:
        label, enabled = self._primary()
        self.primary_button.setText(label)
        self.primary_button.setEnabled(enabled)
        tip = {"blocked": "Waiting for an input: ", "unavailable": "Not runnable yet: "}.get(step.action, "")
        missing = states[step.kind].missing if step.kind else ()
        if self.script.pending:
            self.primary_button.setToolTip("Make the project say what the script says (Ctrl+Return)" if enabled else
                                           "The script has errors; they are listed under its text")
        elif self._uncertainty_error and step.kind in ("confirm", "solve.robust-pair"):
            self.primary_button.setToolTip(self._uncertainty_error)
        else:
            self.primary_button.setToolTip(f"{tip}{', '.join(missing)}" if tip and missing else
                                           "The next step of the sequence (Ctrl+Return)")
        empty = not self.session.prompt.strip() and self.session.draft is None
        current = self.example_buttons["halfplane"] if empty and not enabled else self.primary_button
        mark_next_step([self.primary_button, *self.example_buttons.values()], current)

    def _render_chip(self, status: GlobalStatus) -> None:
        text = status.label if status.label == "NOT RUN" else f"{status.label} {status.passed}/{status.total}"
        self.chip.set_state("warning" if status.stale else CHIP_STATE.get(status.label, "idle"),
                            text + (" · stale" if status.stale else ""))
        self.chip_button.setToolTip(status.text + (" — the problem or its uncertainty changed since this run"
                                                   if status.stale else ""))
        self.chip_button.setMinimumWidth(self.chip.sizeHint().width() + 18)

    def _state_mark(self, kind: str, view) -> tuple[str, str]:
        """The word and colour a stage's state reads as in the strip and the tree."""
        if view.state is State.FAILED and kind == "compile" and self.session.phase is Phase.CLARIFYING:
            return "questions", WARNING            # the compiler asked: the user answers, nothing broke
        if view.state is State.READY and STAGES[kind].gate is Gate.HUMAN:
            return "needed", INK_PRIMARY
        if view.state is State.DONE and kind == "verify.statistical":      # the audit ran; what it found is the news
            status = self.runner.outputs[STATISTICAL]["status"]
            return status.replace("_", " "), {"qualified": SUCCESS, "falsified": DANGER}.get(status, WARNING)
        return STATE_WORD[view.state], STATE_COLOR[view.state]

    def _render_strip(self, states, step) -> None:
        for kind, chip in self.stage_chips.items():
            view = states[kind]
            word, color = self._state_mark(kind, view)
            chip.setText(f"{STAGES[kind].title} · {word}")
            chip.setStyleSheet(f"color: {color};")
            chip.setProperty("next", "true" if kind == step.kind else "false")
            chip.style().unpolish(chip)
            chip.style().polish(chip)
            note = self.runner.records.get(kind)
            chip.setToolTip(f"{STAGES[kind].title}: {view.state.value}"
                            + (f", missing {', '.join(view.missing)}" if view.missing else "")
                            + (f"\n{note.note}" if note is not None and note.note else ""))

    def _render_tree(self, states) -> None:
        s = self.session
        self.project_label.setText((self._project_name()).upper())
        self.project_label.setToolTip(f"{self.folder}\nDouble-click to rename")
        clarifying = s.phase is Phase.CLARIFYING
        statement = ("needs answers", WARNING) if clarifying else \
            ((f"{len(s.rounds)} round(s)", SUCCESS) if s.rounds else
             (("written", INK_SECONDARY) if s.prompt.strip() else ("empty", INK_MUTED)))
        if s.draft is None:
            problem = ("empty", INK_MUTED)
        elif s.confirmed is not None:
            problem = (f"frozen {_short_digest(s.confirmed.digest())}", SUCCESS)
        elif s.draft.valid:
            problem = (f"valid {_short_digest(s.draft.digest)}", INK_PRIMARY)
        else:
            problem = ("invalid", DANGER)
        provider = s.provider.model if s.provider.real else "mock"
        form = self.uncertainty
        uncertainty = ("optional", INK_MUTED) if not form.on else \
            ("invalid", DANGER) if self._uncertainty_error else (form.summary, INK_PRIMARY)
        self._items["uncertainty"].setText(0, "Uncertainty" if form.on else "+ Add uncertainty")
        mode = "robust pair" if form.on else f"agent · {s.planner}"
        marks = {"statement": statement, "problem": problem, "uncertainty": uncertainty,
                  "solver": (mode, INK_SECONDARY), "connection": (provider or "", INK_SECONDARY),
                  "script": ("in sync", INK_MUTED) if not self.script.pending else
                  ("has errors", DANGER) if self.script.script is None else ("not applied", WARNING),
                  "report": ("scientific report", INK_MUTED),
                  "science": ("read-only", INK_MUTED)}
        for kind, view in states.items():
            marks[f"stage:{kind}"] = self._state_mark(kind, view)
        for key, (text, color) in marks.items():
            item = self._items.get(key)
            if item is not None:
                item.setText(1, text)
                item.setForeground(1, _brush(color))
        self._render_runs()

    def _render_runs(self) -> None:
        """One node per run the project records, newest first; the run on screen opens to its outputs."""
        current = self._current_run_dir()
        now = projects.mark_stale(self.project, self.runner.resources().get(PROBLEM))   # the problem on screen
        current_stale = self.runner.global_status().stale       # also when only the uncertainty changed
        shown = (current, current_stale, tuple((r.dir, r.verdict, now.run_state(r)) for r in self.project.runs))
        if shown == self._shown_runs:
            return
        self._shown_runs = shown
        selected = getattr(self, "_node_key", None)
        self.tree.blockSignals(True)
        try:
            for key in [k for k in self._items if k.startswith("run:")]:
                del self._items[key]
            self._runs_section.takeChildren()
            if not self.project.runs:
                placeholder = QTreeWidgetItem(self._runs_section, ["(none)", ""])
                placeholder.setFlags(Qt.ItemIsEnabled)
                placeholder.setForeground(0, _brush(INK_MUTED))
            for record in reversed(self.project.runs):
                state = now.run_state(record)
                verdict = (record.verdict or "no verdict").replace("_", " ")
                robust = record.format == projects.ROBUST_FORMAT
                stale = state == projects.STALE or (record.dir == current and current_stale)
                item = self._node(self._runs_section, f"run:{record.dir}",
                                  f"{_run_label(record.dir)}  {'robust' if robust else 'agent'}")
                item.setText(1, verdict + (" · stale" if stale else ""))
                item.setForeground(1, _brush(SUCCESS if record.verdict in ("verified", "passed") and not stale and
                                                  state == projects.CURRENT else WARNING))
                item.setToolTip(0, record.dir)
                if record.dir == current:
                    for output, label in ROBUST_OUTPUTS if robust else RUN_OUTPUTS:
                        self._node(item, f"run:{record.dir}#{output}", label)
                    item.setExpanded(True)
            if selected in self._items:
                self.tree.setCurrentItem(self._items[selected])
        finally:
            self.tree.blockSignals(False)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 -- Qt override signature
        if obj is getattr(self, "project_label", None) and event.type() == QEvent.MouseButtonDblClick \
                and event.button() == Qt.LeftButton:
            self._begin_rename()
            return True
        if obj is getattr(self, "project_edit", None) and event.type() == QEvent.KeyPress \
                and event.key() == Qt.Key_Escape:
            self._end_rename(commit=False)
            return True
        return super().eventFilter(obj, event)

    def _begin_rename(self) -> None:
        """Swap the project name label for an inline editor (double-click on the name)."""
        if self.project_edit.isVisible():
            return
        current = self._project_name()
        # The placeholder is not a name to keep: start empty so a blank commit is a no-op.
        self.project_edit.setText("" if current == "Untitled project" else current)
        self.project_label.hide()
        self.project_edit.show()
        self.project_edit.setFocus()
        self.project_edit.selectAll()

    def _commit_rename(self) -> None:
        self._end_rename(commit=True)

    def _end_rename(self, *, commit: bool) -> None:
        if not self.project_edit.isVisible():
            return
        name = self.project_edit.text().strip()
        self.project_edit.hide()
        self.project_label.show()
        if not commit:
            self.refresh()
            return
        if not name or len(name) > 200:   # project.json's name bound (workbench-project-1.0.json)
            self._show_error("Project name must be 1–200 characters; kept the previous name.")
            self.refresh()
            return
        if name == self._project_name():
            self.refresh()
            return
        self.project = replace(self.project, name=name)
        self._renamed = True
        if (self.folder / projects.PROJECT_FILE).is_file():
            try:
                projects.save(self.project, self.folder)
            except (OSError, ValueError) as exc:   # ProjectError is a ValueError
                self._log(f"project: name kept in memory, not written to {self.folder}: {exc}")
        self._log(f"project: renamed to {name!r}")
        self.refresh()

    def _project_name(self) -> str:
        if self._renamed:
            return self.project.name
        draft = self.session.draft
        title = (draft.doc.get("title") if draft is not None else None) or (
            self.project.name if self.project.runs else None)
        return title or "Untitled project"

    def _render_breadcrumb(self) -> None:
        key = getattr(self, "_node_key", "start")
        trail = ["OPTIMIZE", self._project_name()]
        if key.startswith("run:"):
            run_dir, _, output = key.removeprefix("run:").partition("#")
            trail.append(f"RUN {_run_label(run_dir)}")
            if output:
                trail.append(dict((*RUN_OUTPUTS, *ROBUST_OUTPUTS))[output])
        elif key.startswith("stage:"):
            trail += ["SEQUENCE", STAGES[key.removeprefix("stage:")].title]
        elif key == "report":
            trail += ["LIBRARY", "REPORT"]
        elif key == "science":
            trail += ["LIBRARY", "SCIENCE STUDIES"]
        elif key == "robust":
            trail.append("ROBUST PAIR")
        elif key != "start":
            item = self._items.get(key)
            trail.append(item.text(0).lstrip("+ ") if item is not None else key)
        self.breadcrumb.setText("  ›  ".join(t.upper() for t in trail))

    def _verification_html(self, status: GlobalStatus, guard: GuardView | None) -> str:
        """The guard's re-grade of the latest run, as ``sequence.global_status`` reads it (never rounded up)."""
        if guard is None:
            return (f"<b>NOT RUN</b><br><br><span style='color:{INK_MUTED}'>The Verify stage re-grades a finished "
                    "run from its stored bytes. No run has been graded in this project yet.</span>")
        color = {"VERIFIED": SUCCESS, "UNVERIFIED": WARNING}.get(status.label, DANGER)
        rows = []
        for claim in CLAIMS:
            outcome = guard.statuses.get(claim, "not_assessed")
            mark = {"passed": SUCCESS, "failed": DANGER}.get(outcome, INK_MUTED)
            rows.append(f"<tr><td style='color:{INK_PRIMARY}; padding-right:14px'>{esc(claim)}</td>"
                        f"<td style='color:{mark}; padding-right:14px'><b>{esc(outcome.replace('_', ' '))}</b></td>"
                        f"<td style='color:{INK_SECONDARY}'>{esc(guard.reasons.get(claim, ''))}</td></tr>")
        notes = "".join(f"<br><span style='color:{WARNING}'>{esc(n)}</span>" for n in guard.notes if n)
        return (f"<b style='color:{WARNING if status.stale else color}'>{esc(status.text)}</b>"
                + (f" &nbsp;<span style='color:{WARNING}'>stale: the problem or its uncertainty "
                   "changed since this run</span>"
                   if status.stale else "")
                + f"<br><span style='color:{INK_MUTED}'>guard verdict {esc(guard.verdict)}"
                + (f" · claim {esc(status.claim)}" if status.claim else "") + "</span>"
                + f"<table style='margin-top:8px' cellspacing='0' cellpadding='2'>{''.join(rows)}</table>{notes}")

    def _connection_line(self) -> str:
        s = self.session
        connection = f"{s.provider.label}" if s.provider.real else "Offline mock"
        planner = "rule-based" if s.planner == "rule" else "LLM"
        model = "" if s.provider.real else " No model is called."
        return f"Connection: {connection}. Planner: {planner}.{model}"


def _brush(color: str) -> QBrush:
    return QBrush(QColor(color))


def _legacy_pins(settings) -> dict[str, str]:
    """The manifest digests the Optimize tabs (before the workbench) kept in the app settings, by resolved run
    path: read once, never written, so their runs still replay against a pin."""
    try:
        pins = json.loads(settings.value(LEGACY_PINS, "{}") or "{}") if settings is not None else {}
    except (TypeError, ValueError):
        return {}
    return pins if isinstance(pins, dict) else {}
