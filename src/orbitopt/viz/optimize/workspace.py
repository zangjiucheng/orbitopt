"""The Optimize workspace page: renders a :class:`StudioSession` and runs its jobs off the UI thread.

Three columns from :mod:`orbitopt.viz.workbench.editors`: left the problem in
words, centre the compiled problem and its IR editor, right the run and its
verification report. This page wires their action buttons to the session
directly; the project workbench (``viz.workbench.page``) wires the same editors
to its stage sequence instead.

Jobs run on a QThread with the same worker pattern as ``viz.compute``
(``moveToThread`` and signals connected to bound methods, so results are
queued back to the UI thread). Cancel sets the runtime's cooperative cancel
flag; the run stops at its next iteration boundary and is saved.
"""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from orbitopt.viz.optimize import backend
from orbitopt.viz.optimize.session import Action, IllegalTransition, Phase, StudioSession
from orbitopt.viz.optimize.settings import OptimizationSettings
from orbitopt.viz.preferences import PreferencesDialog
from orbitopt.viz.theme import BG_VOID, DANGER, HAIRLINE, INK_SECONDARY
from orbitopt.viz.ui_kit import StatusBadge, mark_next_step
from orbitopt.viz.workbench.editors import (EDITOR_QSS, ConvergenceChart, JobWorker, ProblemEditor, RunEditor,
                                            StatementEditor, button, esc, muted)

__all__ = ["ConvergenceChart", "OptimizationWorkspace"]

PHASE_BADGE = {Phase.IDLE: "idle", Phase.COMPILING: "loading", Phase.CLARIFYING: "warning", Phase.DRAFT: "warning",
               Phase.EDITING: "idle", Phase.CONFIRMED: "ready", Phase.RUNNING: "loading", Phase.FINISHED: "ready",
               Phase.CANCELLED: "warning", Phase.FAILED: "failed", Phase.REPLAYING: "loading", Phase.REPLAY: "ready"}
CONNECTION = "Connection"
"""The Preferences section that holds the model connection and solver planner."""
_QSS = EDITOR_QSS + f"""
#optimizeWorkspace {{ background: {BG_VOID}; }}
#optimizePages::pane {{ border: none; border-top: 1px solid {HAIRLINE}; background: {BG_VOID}; }}
"""


class OptimizationWorkspace(QWidget):
    """The workspace and its model settings. Manifest digests are kept out of band."""

    def __init__(self, session: StudioSession | None = None, *, settings=None,
                 preferences: PreferencesDialog | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("optimizeWorkspace")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(_QSS)
        self.missing = backend.missing_extras()
        self.session: StudioSession | None = None
        self._editors = ()
        self._thread: QThread | None = None
        self._worker: JobWorker | None = None
        self._job = None
        self._settings = settings
        self.science_page = None    # set below, once the tabs exist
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
        self.session = session or StudioSession()
        outer.addWidget(self._build_banner())
        self.pages = QTabWidget()
        self.pages.setObjectName("optimizePages")
        outer.addWidget(self.pages, 1)
        workspace = QWidget()
        work = QVBoxLayout(workspace)
        work.setContentsMargins(0, 0, 0, 0)
        work.setSpacing(0)
        work.addWidget(self._build_header())
        self.statement = StatementEditor(self.session, self._show_error)
        self.problem = ProblemEditor(self.session, self._show_error)
        self.run = RunEditor(self.session, self._show_error)
        self._editors = (self.statement, self.problem, self.run)
        self._wire_actions()
        splitter = QSplitter(Qt.Horizontal)
        splitter.setObjectName("mainSplitter")
        splitter.setChildrenCollapsible(False)
        for editor in self._editors:
            splitter.addWidget(self._scroll(editor))
        splitter.setSizes([330, 560, 640])
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 1)
        work.addWidget(splitter, 1)
        self.settings_page = OptimizationSettings(self.session, settings)   # restores the saved connection now
        self.settings_page.setStyleSheet(_QSS)   # its look travels with it into the Preferences dialog
        self.preferences = preferences or PreferencesDialog(self)
        self.preferences.add_section(CONNECTION, self.settings_page)
        self.pages.addTab(workspace, "Experiment")
        self.pages.addTab(self._science_tab(), "Science")
        self.session.subscribe(self.refresh)
        self.refresh()

    def __getattr__(self, name: str):
        """The editors' widgets read as the page's own (``ws.prompt_edit``), as they did before the move."""
        for editor in self.__dict__.get("_editors", ()):
            if name in editor.__dict__:
                return editor.__dict__[name]
        raise AttributeError(name)

    def _wire_actions(self) -> None:
        s = self.session
        self.statement.compile_button.clicked.connect(lambda: self._start(s.compile))
        self.statement.answer_button.clicked.connect(lambda: self._start(lambda: s.answer(self.statement.answers())))
        self.statement.blank_button.clicked.connect(lambda: self._safely(s.start_blank))
        self.problem.confirm_button.clicked.connect(lambda: self._safely(s.confirm))
        self.run.run_button.clicked.connect(lambda: self._start(s.run))
        self.run.replay_button.clicked.connect(lambda: self._start(s.replay))

    @staticmethod
    def _scroll(widget: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        area.setWidget(widget)
        area.viewport().setObjectName("optimizeViewport")
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setMinimumWidth(260)
        return area

    # ---------------------------------------------------------------------------------------------- layout
    def _build_banner(self) -> QWidget:
        """The connection strip: which model and planner the next job uses, and the way to change them."""
        from orbitopt.viz import icons

        strip = QWidget()
        strip.setObjectName("optimizeBannerRow")
        strip.setAttribute(Qt.WA_StyledBackground, True)
        row = QHBoxLayout(strip)
        row.setContentsMargins(0, 0, 8, 0)
        row.setSpacing(8)
        self.banner = QLabel()
        self.banner.setObjectName("optimizeBanner")
        self.banner.setTextFormat(Qt.PlainText)
        self.banner.setWordWrap(True)
        row.addWidget(self.banner, 1)
        self.settings_button = button("Settings…", "Model provider, model ID, timeout and solver planner")
        self.settings_button.setIcon(icons.gear_icon())
        self.settings_button.clicked.connect(self.open_settings)
        row.addWidget(self.settings_button)
        return strip

    def open_settings(self) -> None:
        """Show Preferences on the model and planner connection (the gear on the connection strip)."""
        self.preferences.open_section(CONNECTION)

    def _build_header(self) -> QWidget:
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(12, 6, 12, 6)
        row.setSpacing(10)
        self.phase_badge = StatusBadge("idle", "IDLE")
        self.phase_badge.setMinimumWidth(138)
        self.phase_badge.setToolTip("Where the workspace is: idle, compiling, editing, confirmed, running, ...")
        row.addWidget(self.phase_badge)
        self.message_label = muted("", wrap=False, color=DANGER)
        row.addWidget(self.message_label, 1)
        self.open_button = button("Open run…", "Replay a saved experiment or run directory, with no model call")
        self.open_button.clicked.connect(self._open_run)
        row.addWidget(self.open_button)
        self.reset_button = button("New", "Start over: clear the problem and the run")
        self.reset_button.clicked.connect(lambda: self._safely(self.session.reset))
        row.addWidget(self.reset_button)
        return bar

    # -------------------------------------------------------------------------------------------- actions
    def _show_error(self, message: str) -> None:
        self.message_label.setText(esc(message))

    def _safely(self, fn, *args) -> None:
        """Run a session action; an illegal one becomes the header message, never an exception in a slot."""
        try:
            fn(*args)
        except (IllegalTransition, ValueError) as exc:
            self._show_error(str(exc))

    def _start(self, make_job) -> None:
        if self._thread is not None:
            return
        try:
            job = make_job()
        except (IllegalTransition, ValueError) as exc:
            self._show_error(str(exc))
            return
        self._job = job
        self._thread = QThread(self)
        self._worker = JobWorker(job)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress, Qt.QueuedConnection)
        self._worker.finished.connect(self._on_finished, Qt.QueuedConnection)
        self._worker.failed.connect(self._on_failed, Qt.QueuedConnection)
        self._thread.start()

    def _end_thread(self) -> None:
        thread, self._thread, self._worker = self._thread, None, None
        if thread is not None:
            thread.quit()
            thread.wait(5000)

    def _on_progress(self, update) -> None:
        if self._job is not None:
            self.session.job_progress(self._job, update)

    def _on_finished(self, result) -> None:
        job, self._job = self._job, None
        self._end_thread()
        if job is not None:
            if job.kind == "run":
                self._remember_digest(result.experiment_dir, result.manifest_digest)
            self.session.job_finished(job, result)

    def _on_failed(self, message: str) -> None:
        job, self._job = self._job, None
        self._end_thread()
        if job is not None:
            self.session.job_failed(job, message)

    @property
    def busy(self) -> bool:
        return self._thread is not None

    def _science_tab(self) -> QWidget:
        """The four E15-01 cases as the record wrote them, replayable against it (E15-09)."""
        from orbitopt.viz.optimize.science import ScienceRecordError
        from orbitopt.viz.optimize.science_view import SciencePanel

        try:
            self.science_page = SciencePanel()
        except (ScienceRecordError, OSError) as exc:
            self.science_page = None
            return muted(f"<b>Science record not readable</b><br><br>{esc(str(exc))}", color=INK_SECONDARY)
        return self._scroll(self.science_page)

    def shutdown(self) -> None:
        """Cancel a running job and wait for its thread (window close)."""
        if self._job is not None:
            self._job.cancel.set()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(10000)
        if self.science_page is not None:
            self.science_page.shutdown()

    def _open_run(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Open an experiment or run directory", str(self.session.root))
        if path:
            self.open_run(Path(path))

    def open_run(self, path: Path) -> None:
        """Replay ``path`` with the manifest digest this machine kept for it, when there is one."""
        digest = self._digests().get(str(Path(path).resolve()))
        self._start(lambda: self.session.replay(path, expected_manifest_digest=digest))

    def _digests(self) -> dict:
        if self._settings is None:
            return {}
        try:
            return json.loads(self._settings.value("optimize/manifest_digests", "{}") or "{}")
        except ValueError:
            return {}

    def _remember_digest(self, experiment_dir: Path, digest: str) -> None:
        """Keep the run's manifest digest outside the run directory (whoever can edit the run can edit its
        manifest)."""
        if self._settings is None:
            return
        digests = self._digests()
        digests[str(Path(experiment_dir).resolve())] = digest
        self._settings.setValue("optimize/manifest_digests", json.dumps(digests, sort_keys=True))

    def export_report(self, json_path: Path, html_path: Path) -> dict | None:
        """Write the shown run's verification report as JSON and HTML; ``None`` when no run is shown."""
        return self.run.export_report(json_path, html_path)

    # ------------------------------------------------------------------------------------------- rendering
    def refresh(self) -> None:
        """Render the whole session (cheap: the problem and the trace are small)."""
        if self.session is None:
            return
        self._render_header()
        for editor in self._editors:
            editor.refresh()
        self._render_next_step()

    def _render_next_step(self) -> None:
        """One primary button: the step that moves this problem forward (answer, run, confirm, compile)."""
        s = self.session
        steps = ((self.answer_button, s.phase is Phase.CLARIFYING), (self.run_button, s.can(Action.RUN)),
                 (self.confirm_button, s.can(Action.CONFIRM)), (self.compile_button, s.can(Action.COMPILE)))
        mark_next_step([b for b, _ in steps], next((b for b, ready in steps if ready), None))

    def _render_header(self) -> None:
        s = self.session
        provider = s.provider
        connection = f"{provider.model} ({provider.kind.replace('_', ' ')})" if provider.real else "OFFLINE · Mock"
        planner = "Rule-based planner" if s.planner == "rule" else "LLM planner"
        self.banner.setText(f"{connection}   /   {planner}")
        self.banner.setToolTip(s.banner)
        self.banner.setProperty("offline", "false" if s.real_provider else "true")
        self.banner.style().unpolish(self.banner)
        self.banner.style().polish(self.banner)
        text = s.phase.value.replace("_", " ")
        if s.phase is Phase.RUNNING and s.cancel_requested:
            text = "cancelling"
        self.phase_badge.set_state(PHASE_BADGE[s.phase], text)
        self.message_label.setText(esc(s.error) if s.error else "")
        idle = s.phase not in (Phase.COMPILING, Phase.RUNNING, Phase.REPLAYING)
        for widget in (self.settings_page, self.settings_button, self.open_button, self.reset_button):
            widget.setEnabled(idle)
