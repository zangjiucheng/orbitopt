"""The new-run card: a form over one ``RunConfig``, and the question asked before a model is used."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from orbitopt.evolve.suites import SUITES

from .config import (
    LIMITS,
    ConfigError,
    ModelCaps,
    Provider,
    RunConfig,
    configured_provider,
    new_name,
)

RETRY_NOTE = "A request that the provider turns away is sent again and counts as one call."
NO_PRICE = "No cost is shown, because this app has no reliable source for the price."


def mark_invalid(field: QWidget, invalid: bool) -> None:
    """Refresh the field border only when its validation state changes."""
    if bool(field.property("invalid")) != invalid:
        field.setProperty("invalid", invalid)
        field.style().unpolish(field)
        field.style().polish(field)
        field.update()


def text_label(text: str = "", name: str = "note") -> QLabel:
    """A wrapping label that never reads its text as HTML, which run directories could contain."""
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    label.setObjectName(name)
    return label


def _number(field: str, step: int, suffix: str = "") -> QSpinBox:
    box = QSpinBox()
    box.setRange(*LIMITS[field])
    box.setSingleStep(step)
    box.setGroupSeparatorShown(True)
    box.setButtonSymbols(QAbstractSpinBox.NoButtons)
    box.setSuffix(suffix)
    box.setFixedWidth(150)
    return box


class NewRunCard(QFrame):
    """``set_config`` fills the form and ``config`` reads it, so anything that can make a ``RunConfig`` can offer one
    here for the person to check. ``start_requested`` carries the confirmed configuration."""

    start_requested = Signal(object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setMaximumWidth(760)
        self._folder = Path()
        self.provider: Provider | None = None
        self.overrides: dict[str, str] | None = None
        column = QVBoxLayout(self)
        column.setContentsMargins(22, 18, 22, 20)
        column.setSpacing(12)
        column.addWidget(text_label("Improve the method", "runTitle"))
        column.addWidget(text_label("Test changes to a baseline program on training problems. "
                                    "The best versions are then evaluated on held-out problems."))

        self.name = QLineEdit()
        self.suite = QComboBox()
        self.suite.addItems(list(SUITES))
        self.suite_note = text_label()
        self.proposer = QComboBox()
        self.proposer_note = text_label()
        self.programs, self.runs = _number("programs", 10), _number("runs", 1)
        self.seed = _number("seed", 1)
        self.max_evaluations = _number("max_evaluations", 1_000_000)
        self.minutes = _number("max_seconds", 10, " min")
        self.minutes.setRange(1, LIMITS["max_seconds"][1] // 60)
        self.max_calls, self.max_tokens = _number("max_calls", 10), _number("max_tokens", 100_000)

        self.form = QFormLayout()
        self.form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.form.setHorizontalSpacing(20)
        self.form.setVerticalSpacing(8)
        for text, widget in (("Name", self.name), ("Suite", self.suite), ("", self.suite_note),
                             ("Programs from", self.proposer), ("", self.proposer_note),
                             ("Programs to try", self.programs), ("Seeds per problem", self.runs),
                             ("Random seed", self.seed), ("Cap on evaluations", self.max_evaluations),
                             ("Cap on time", self.minutes), ("Cap on model calls", self.max_calls),
                             ("Cap on model tokens", self.max_tokens)):
            label = text_label(text, "fieldLabel")
            label.setWordWrap(False)
            label.setMinimumHeight(0 if widget in (self.suite_note, self.proposer_note) else 28)
            if text:
                widget.setAccessibleName(text)
            self.form.addRow(label, widget)
        column.addLayout(self.form)

        self.worst_case = text_label(name="worstCase")
        column.addWidget(self.worst_case)
        self.warning = text_label(name="cardWarning")
        column.addWidget(self.warning)
        row = QHBoxLayout()
        self.start_button = QPushButton("Start run")
        self.start_button.setObjectName("primaryAction")
        self.start_button.clicked.connect(self._start)
        row.addWidget(self.start_button)
        self.chat_button = QPushButton("Change by chat")
        self.chat_button.setToolTip("Show this form as a script, with a chat that can change it")
        row.addWidget(self.chat_button)
        self.settings_button = QPushButton("Connections…")
        row.addWidget(self.settings_button)
        row.addStretch(1)
        column.addLayout(row)

        self.name.textChanged.connect(self.refresh)
        self.suite.currentTextChanged.connect(self._suite_changed)
        self.proposer.currentIndexChanged.connect(self.refresh)
        for box in (self.programs, self.runs, self.seed, self.max_evaluations, self.minutes, self.max_calls,
                    self.max_tokens):
            box.valueChanged.connect(self.refresh)

    def open(self, folder: Path, config: RunConfig | None = None) -> None:
        """Show ``config``, or the defaults, for a run in ``folder``."""
        self._folder = folder
        self.set_connection(self.overrides, opening=True)
        suite = RunConfig.__dataclass_fields__["suite"].default
        self.set_config(config or RunConfig(new_name(suite, folder), suite))

    def set_connection(self, overrides: dict[str, str] | None, *, opening: bool = False) -> None:
        self.overrides = overrides
        self.provider = configured_provider({**os.environ, **(overrides or {})})
        selected = self._uses_model
        self.proposer.blockSignals(True)
        self.proposer.clear()
        self.proposer.addItem("Random changes, no model")
        if self.provider:
            self.proposer.addItem(self.provider.label)
        if selected and not self.provider:
            self.proposer.addItem("Model unavailable")
        self.proposer.setCurrentIndex(int(selected))
        self.proposer.blockSignals(False)
        if not opening and self.name.text():
            self.refresh()

    def set_config(self, config: RunConfig) -> None:
        self.suite.setCurrentText(config.suite)
        self.name.setText(config.name)
        self.proposer.setCurrentIndex(1 if config.model and self.provider else 0)
        self.programs.setValue(config.programs)
        self.runs.setValue(config.runs)
        self.seed.setValue(config.seed)
        self.max_evaluations.setValue(config.max_evaluations)
        self.minutes.setValue(max(1, config.max_seconds // 60))
        caps = config.model or ModelCaps()
        self.max_calls.setValue(caps.max_calls)
        self.max_tokens.setValue(caps.max_tokens)
        self.refresh()

    def config(self) -> RunConfig:
        """The form as a configuration; ``ConfigError`` when a field is wrong."""
        model = ModelCaps(self.max_calls.value(), self.max_tokens.value()) if self._uses_model else None
        return RunConfig(self.name.text().strip(), self.suite.currentText(), model, self.programs.value(),
                         self.runs.value(), self.seed.value(), self.max_evaluations.value(),
                         self.minutes.value() * 60)

    @property
    def _uses_model(self) -> bool:
        return self.proposer.currentIndex() == 1

    def _suite_changed(self, suite: str) -> None:
        if any(self.name.text().startswith(f"{other}-") for other in SUITES):  # still a name this card made
            self.name.setText(new_name(suite, self._folder))
        self.refresh()

    def refresh(self) -> None:
        self.suite_note.setText(" ".join((SUITES[self.suite.currentText()].__doc__ or "").split()))
        if not self.provider:
            self.proposer_note.setText("No model provider is configured. Choose a model in Connections.")
        elif self._uses_model:
            self.proposer_note.setText(self.provider.key_status)
        else:
            self.proposer_note.setText("Scales one or two numbers of an earlier program. Costs nothing.")
        for box in (self.max_calls, self.max_tokens):
            self.form.setRowVisible(box, self._uses_model)
        try:
            config = self.config()
        except ConfigError as error:
            mark_invalid(self.name, "name" in error.problems)
            return self._show(problem="\n".join(f"{name.capitalize()}: {text}."
                                                for name, text in error.problems.items()))
        taken = (self._folder / config.name).exists()
        mark_invalid(self.name, taken)
        if taken:
            return self._show(problem=f"{self._folder.name} already has {config.name}. Choose another name.")
        if self._uses_model and not self.provider:
            return self._show(problem="Choose a connection or switch to random changes.")
        if self._uses_model and not self.provider.ready:
            return self._show(worst_case(config),
                              "The provider needs an API key. Set LLM_API_KEY before you open the app.")
        if problem := config.caps_problem():
            return self._show(worst_case(config), problem)
        self._show(worst_case(config), config.programs_problem(), ready=True)

    def _show(self, summary: str = "", problem: str = "", ready: bool = False) -> None:
        self.worst_case.setText(summary)
        self.worst_case.setVisible(bool(summary))
        self.warning.setText(problem)
        self.warning.setVisible(bool(problem))
        self.start_button.setEnabled(ready)

    def _start(self) -> None:
        config = self.config()
        if config.model and not confirm_model_use(self, "Start this run?", self.provider.label, worst_case(config)):
            return
        self.start_requested.emit(config)


def worst_case(config: RunConfig) -> str:
    text = (f"At most {config.programs:,} programs, {config.max_evaluations:,} evaluations and "
            f"{config.max_seconds // 60:,} min.")
    if config.model is None:
        return f"{text} No model calls."
    return (f"{text}\nAt most {config.model.max_calls:,} model calls and {config.model.max_tokens:,} model tokens, "
            f"over the whole run and every resume. {RETRY_NOTE}\n{NO_PRICE}")


def confirm_model_use(parent: QWidget, question: str, model: str, limits: str) -> bool:
    """Ask before anything that can spend model tokens. Cancel is the default answer."""
    box = QMessageBox(QMessageBox.NoIcon, "Use a model", question, parent=parent)
    box.setTextFormat(Qt.PlainText)
    box.setStyleSheet("QLabel { min-width: 440px; }")
    box.setInformativeText(f"It sends programs and their training scores to {model}.\n\n{limits}")
    go = box.addButton("Use the model", QMessageBox.AcceptRole)
    box.setDefaultButton(box.addButton(QMessageBox.Cancel))
    box.exec()
    return box.clickedButton() is go
