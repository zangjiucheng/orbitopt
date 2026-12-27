"""One run on the Research page: the verdict first, then how the search went, what it spent and the best program."""
from __future__ import annotations

import time

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from orbitopt.viz.theme import DANGER, INFO, SUCCESS, WARNING
from orbitopt.viz.ui_kit import ElidedLabel, StatusBadge, data_table, fill_table

from .card import text_label
from .chart import ScoreChart
from .runs import Detail, Run, State

BADGES = {State.RUNNING: "loading", State.FINISHED: "ready", State.INTERRUPTED: "warning",
          State.NOT_STARTED: "failed", State.DAMAGED: "failed"}
SPEND = (("programs", "Programs"), ("scorer_calls", "Evaluations"), ("wall_s", "Time, s"),
         ("llm_calls", "Model calls"), ("llm_tokens", "Model tokens"))
NO_SCORE = "No program has been scored yet. The baseline comes first."
HELD_OUT_DECIDES = ("A higher training score is not proof, because the programs were chosen for it. "
                    "The held-out result decides.")


def score(value: float | None, absent: str = "—") -> str:
    return absent if value is None else f"{value:.4f}"


def gain(before: float | None, after: float | None) -> str:
    if before is None or after is None:
        return "—"
    change = round(after - before, 4)
    return f"{change:+.4f}" if change else "0.0000"


def age(seconds: float) -> str:
    for size, unit in ((86_400, "d"), (3600, "h"), (60, "min")):
        if seconds >= size:
            return f"{int(seconds // size)} {unit}"
    return "under 1 min"


def verdict(run: Run) -> tuple[str, str]:
    """A colour and the sentence on what the run has shown so far."""
    baseline, best = run.baseline, run.best
    if not best:
        return INFO, NO_SCORE
    if run.state is not State.FINISHED:
        return INFO, ("No held-out result yet. It is measured once, when the search ends. " + HELD_OUT_DECIDES)
    if best.get("program") == baseline.get("program"):
        return WARNING, "No program beat the baseline in training, so this run found no improvement."
    before, after = baseline.get("holdout"), best.get("holdout")
    if before is None or after is None:
        return WARNING, "This run has no held-out result for its best program, so its training gain proves nothing."
    if after > before:
        return SUCCESS, ("The best program also beats the baseline on the held-out problems, which the search never "
                         "saw. It is one grading on a few problems, so a small gain can still be chance.")
    return WARNING, ("The best program does not beat the baseline on the held-out problems. "
                     "Its training gain did not carry over.")


def made_by(proposal: dict) -> str:
    if changes := proposal.get("changes"):
        return ", ".join(f"line {line}: {old} → {new}" for line, old, new in reversed(changes))
    if proposal.get("by") == "llm":
        start = "from scratch, " if proposal.get("task") == "fresh" else ""
        return f"{proposal.get('model') or 'model'}, {start}{proposal.get('tokens', 0):,} tokens"
    return str(proposal.get("by", "unknown"))


def counts(values: dict) -> str:
    return ", ".join(f"{count} {name.replace('_', ' ')}" for name, count in values.items())


class _DiffColours(QSyntaxHighlighter):
    def highlightBlock(self, text: str) -> None:  # noqa: N802 (Qt)
        colour = {"+": SUCCESS, "-": DANGER, "@": INFO}.get(text[:1])
        if colour:
            style = QTextCharFormat()
            style.setForeground(QColor(colour))
            self.setFormat(0, len(text), style)


class _Code(QPlainTextEdit):
    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setObjectName("code")

    def set_text(self, text: str) -> None:
        if text != self.toPlainText():  # a refresh must not move the reader's place
            self.setPlainText(text)


def plain_table(*columns: str, wide: int = 0) -> QTableWidget:
    """Column ``wide`` takes the free width."""
    table = data_table(columns)
    table.setSelectionMode(QTableWidget.NoSelection)
    table.setFocusPolicy(Qt.NoFocus)
    table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    table.horizontalHeader().setMinimumSectionSize(72)
    table.horizontalHeader().setSectionResizeMode(wide, QHeaderView.Stretch)
    return table


def fill_whole(table: QTableWidget, rows: list[list[str]]) -> None:
    """Every row is on the page, which scrolls, so a table needs no scroll bar of its own."""
    fill_table(table, rows)
    height = table.horizontalHeader().sizeHint().height() + sum(map(table.rowHeight, range(len(rows))))
    table.setFixedHeight(height + 2 * table.frameWidth())


def titled_card(title: str) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("card")
    column = QVBoxLayout(frame)
    column.setContentsMargins(16, 12, 16, 14)
    column.setSpacing(8)
    column.addWidget(text_label(title, "cardTitle"))
    return frame, column


class RunDetail(QWidget):
    stop_requested = Signal()
    resume_requested = Signal()
    change_requested = Signal()
    """Offer a new run that starts from the settings of this one."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        page = QVBoxLayout(self)
        page.setContentsMargins(24, 18, 24, 24)
        page.setSpacing(14)
        page.addLayout(self._build_header())
        self.error = text_label(name="cardWarning")
        page.addWidget(self.error)
        self.no_score = text_label(NO_SCORE)
        page.addWidget(self.no_score)

        self.body = QWidget()
        page.addWidget(self.body)
        page.addStretch(1)
        grid = QGridLayout(self.body)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(14)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.addWidget(self._build_result(), 0, 0)
        grid.addWidget(self._build_spend(), 0, 1)
        frame, column = titled_card("Training score by program")
        self.chart = ScoreChart()
        column.addWidget(self.chart)
        grid.addWidget(frame, 1, 0, 1, 2)
        frame, column = titled_card("Score by problem")
        self.problems = plain_table("Problem", "Baseline", "Best", "Gain")
        column.addWidget(self.problems)
        self.problems_note = text_label()
        column.addWidget(self.problems_note)
        column.addStretch(1)
        grid.addWidget(frame, 2, 0)
        grid.addWidget(self._build_origin(), 2, 1)
        grid.addWidget(self._build_program(), 3, 0, 1, 2)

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
        self.resume_button = QPushButton("Resume")
        self.resume_button.setObjectName("primaryAction")
        self.resume_button.clicked.connect(self.resume_requested)
        self.change_button = QPushButton("Run it again")
        self.change_button.setToolTip("Open the form with the settings of this run, for a new one")
        self.change_button.clicked.connect(self.change_requested)
        row.addWidget(self.change_button)
        row.addWidget(self.stop_button)
        row.addWidget(self.resume_button)
        return row

    def _build_result(self) -> QFrame:
        frame, column = titled_card("Does the best program beat the baseline?")
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        self.scores: dict[tuple[str, str], QLabel] = {}
        self.best_heading = text_label("Best", "fieldLabel")
        for column_number, heading in enumerate((text_label("Baseline", "fieldLabel"), self.best_heading,
                                                 text_label("Gain", "fieldLabel")), start=1):
            grid.addWidget(heading, 0, column_number)
        for row_number, (key, text) in enumerate((("training", "Training"), ("holdout", "Held-out")), start=1):
            grid.addWidget(text_label(text, "fieldLabel"), row_number, 0)
            for column_number, which in enumerate(("baseline", "best", "gain"), start=1):
                self.scores[key, which] = text_label("—", "bigNumber")
                grid.addWidget(self.scores[key, which], row_number, column_number)
        column.addLayout(grid)
        self.verdict = text_label(name="verdict")
        column.addWidget(self.verdict)
        column.addStretch(1)
        return frame

    def _build_spend(self) -> QFrame:
        frame, column = titled_card("Spent, of the cap")
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(9)
        grid.setColumnStretch(1, 1)
        self.meters: dict[str, tuple[QProgressBar, QLabel]] = {}
        for row_number, (key, text) in enumerate(SPEND):
            bar, value = QProgressBar(), text_label(name="spendValue")
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            bar.setFixedHeight(5)
            value.setWordWrap(False)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(text_label(text, "fieldLabel"), row_number, 0)
            grid.addWidget(bar, row_number, 1)
            grid.addWidget(value, row_number, 2)
            self.meters[key] = bar, value
        column.addLayout(grid)
        self.spend_note = text_label()
        column.addWidget(self.spend_note)
        column.addStretch(1)
        return frame

    def _build_origin(self) -> QFrame:
        frame, column = titled_card("How the best program came about")
        self.lineage = plain_table("Program", "Training", "Made by", wide=2)
        column.addWidget(self.lineage)
        column.addSpacing(6)
        column.addWidget(text_label("Programs that failed", "cardTitle"))
        self.failures = plain_table("Reason", "Programs")
        column.addWidget(self.failures)
        self.outcomes = text_label()
        column.addWidget(self.outcomes)
        column.addStretch(1)
        return frame

    def _build_program(self) -> QFrame:
        frame, column = titled_card("Best program")
        self.code = QTabWidget()
        self.diff, self.source = _Code(), _Code()
        self._colours = _DiffColours(self.diff.document())
        self.code.addTab(self.diff, "Changes from its parent")
        self.code.addTab(self.source, "Whole program")
        self.code.setFixedHeight(380)
        column.addWidget(self.code)
        return frame

    # -------------------------------------------------------------------------------------------------- showing
    def show_run(self, run: Run, detail: Detail) -> None:
        self.title.setText(run.name)
        self.title.setToolTip(str(run.directory))
        self.badge.set_state(BADGES[run.state], run.state.value)
        self.facts.setText(self._facts(run))
        self.stop_button.setText("Stop")
        self.stop_button.setVisible(run.state is State.RUNNING)
        self.stop_button.setEnabled(run.can_stop)
        self.stop_button.setToolTip(
            "Drops the program in progress and keeps the rest. A model call in flight counts in full."
            if run.can_stop else "This app did not start the run. Stop it where it was started.")
        self.resume_button.setVisible(run.state is State.INTERRUPTED)
        self.resume_button.setEnabled(True)
        self.error.setText(self._problem(run))
        self.error.setVisible(bool(self.error.text()))
        self.no_score.setVisible(run.state in (State.RUNNING, State.INTERRUPTED) and not run.best)
        self.body.setVisible(bool(run.best))
        if run.best:
            self._show_report(run, detail)

    def show_busy(self, text: str) -> None:
        """A stop or resume is on its way; the next ``show_run`` says how it went."""
        for button in (self.stop_button, self.resume_button):
            button.setEnabled(False)
        self.badge.set_state("loading", text)

    @staticmethod
    def _facts(run: Run) -> str:
        now = time.time()
        facts = [f"suite {run.report['suite']}"] if run.report.get("suite") else []
        if run.report:
            facts.append(f"programs from {run.model}" if run.model else "random changes, no model")
        if run.report.get("replay_of"):
            facts.append(f"replay of {run.report['replay_of']}")
        facts.append(f"started {age(now - run.started)} ago")
        if run.state is State.FINISHED:
            stopped_by = str(run.report.get("stopped_by") or "unknown").replace("_", " ")
            facts.append(f"ended by the cap on {stopped_by.replace('llm', 'model')}")
        elif run.best:
            facts.append(f"last program {age(now - run.active)} ago")
        if run.state is State.RUNNING and not run.can_stop:
            facts.append("started outside this app")
        return "  ·  ".join(facts)

    @staticmethod
    def _problem(run: Run) -> str:
        if run.state is State.DAMAGED:
            return f"This run directory cannot be read, so nothing is shown from it.\n{run.error}"
        if run.state is State.NOT_STARTED:
            return f"The run ended before its first program. {run.error or 'See launch.log in its directory.'}"
        return f"The last attempt ended with an error: {run.error}" if run.error else ""

    def _show_report(self, run: Run, detail: Detail) -> None:
        report, baseline, best = run.report, run.baseline, run.best
        self.best_heading.setText(f"Best, #{best.get('program')}")
        for key in ("training", "holdout"):
            before, after = baseline.get(key), best.get(key)
            absent = "not yet" if key == "holdout" and run.state is not State.FINISHED else "—"
            for which, text in (("baseline", score(before, absent)), ("best", score(after, absent)),
                                ("gain", gain(before, after))):
                self.scores[key, which].setText(text)
        colour, text = verdict(run)
        self.verdict.setText(text)
        self.verdict.setStyleSheet(f"color: {colour};")

        spend = report.get("spend") or {}
        for key, (bar, value) in self.meters.items():
            used, cap = spend.get(key) or (0, 0)
            bar.setValue(round(1000 * min(used / cap, 1.0)) if cap else 0)
            value.setText(f"{used:,.0f} of {cap:,.0f}" if cap else "none")
        lost = spend.get("llm_calls_without_a_reply")
        self.spend_note.setText("Model calls sent before a stop or crash and never answered, counted in full: "
                                f"{lost}." if lost else "")
        self.spend_note.setVisible(bool(lost))

        self.chart.set_attempts(detail.attempts)
        rows = [[problem, score(before), score(after), gain(before, after)]
                for key in ("training_by_problem", "holdout_by_problem")
                for problem, before in (baseline.get(key) or {}).items()
                for after in [(best.get(key) or {}).get(problem)]]
        fill_whole(self.problems, rows)
        self.problems_note.setText("" if best.get("holdout_by_problem") else
                                   "The held-out problems are added when the search ends.")
        self.problems_note.setVisible(bool(self.problems_note.text()))

        fill_whole(self.lineage, [[f"#{step.get('program')}", score(step.get("training")),
                              made_by(step.get("proposal") or {})] for step in report.get("lineage") or []])
        failures = report.get("failures") or {}
        fill_whole(self.failures, [[name.replace("_", " "), str(count)] for name, count in failures.items()])
        self.failures.setVisible(bool(failures))
        outcomes = f"Of all programs: {counts(report.get('outcomes') or {}) or 'none yet'}."
        if single := report.get("rejected_runs_of_graded_programs"):
            outcomes += f" Single runs that failed in graded programs: {counts(single)}."
        self.outcomes.setText(outcomes if failures else f"None. {outcomes}")

        self.source.set_text(report.get("best_source") or "")
        self.diff.set_text(detail.diff or (
            "The best program is still the baseline, so there is no change to show."
            if best.get("program") == baseline.get("program") else
            "The best program was written from scratch, so it has no parent to compare with."))
