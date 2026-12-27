"""A new task as a script, with a chat beside it that can change the script. Neither can start the task."""
from __future__ import annotations

import os
import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from orbitopt import llm_env
from orbitopt.viz.workbench.chat import Answer, ask
from orbitopt.viz.workbench.chat_view import ChatPanel
from orbitopt.viz.workbench.script_view import ScriptView

from .card import text_label
from .config import configured_provider
from .script import Task, default_task, parse, render, system

HINT = ("Say what you want to research, for example: improve the search method with 100 programs and at most 3 hours, "
        "or: find a route to Jupiter with a launch in 2031.")
NO_MODEL = "Choose a model in Connections or set LLM_MODEL for the environment. You can still edit the script."
NO_KEY = "The model needs an API key. Set LLM_API_KEY before you open the app."
REVIEW = "Review and start"


class _Reply(QObject):
    """Carries an answer to the window's thread. It outlives the page if the request does."""

    ready = Signal(int, object, str)
    """The number of the question, the ``Answer`` or None, and the error."""


class ScriptPage(QWidget):
    review_requested = Signal(object)
    """The ``Task`` to put into its form."""

    def __init__(self, results: Callable[[Task | None], str], parent: QWidget | None = None):
        """``results`` says what the model may know about earlier work and the task on screen."""
        super().__init__(parent)
        self._results = results
        self._asked = 0
        self._thinking = False
        self.overrides: dict[str, str] | None = None
        self._reply = _Reply()
        self._reply.ready.connect(self._answered)
        self.script = ScriptView(
            read=parse, settled=f"{REVIEW} puts this into the form, where you start it.",
            waiting=f"{REVIEW} puts this into the form, where you start it.")
        self.script.discard_button.setToolTip("Go back to the last text that was in the form")
        self.script.open_button.setToolTip("Read a script from a file")
        self.script.open_button.clicked.connect(self._open_file)
        self.script.save_button.clicked.connect(self._save_file)
        self.script.changed.connect(self.refresh)
        self.chat = ChatPanel(hint=HINT, offline=NO_MODEL, sends="the script, a summary of your latest work and this "
                                                                "chat")
        self.chat.sent.connect(self.send)
        self.review_button = QPushButton(REVIEW)
        self.review_button.setObjectName("primaryAction")
        self.review_button.clicked.connect(self._review)
        self.problem = text_label(name="cardWarning")
        self.problem.hide()

        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 14)
        column.setSpacing(4)
        column.addWidget(self.script, 1)
        row = QHBoxLayout()
        row.setContentsMargins(20, 0, 20, 0)
        row.addWidget(self.review_button)
        row.addWidget(self.problem, 1)
        row.addStretch(0)
        column.addLayout(row)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(left)
        splitter.addWidget(self.chat)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        whole = QVBoxLayout(self)
        whole.setContentsMargins(0, 0, 0, 0)
        whole.addWidget(splitter)
        self.script.show_script(render(default_task()))
        self._clean_text = self.script.edit.toPlainText()
        self.refresh()

    def _mark_clean(self) -> None:
        self._clean_text = self.script.edit.toPlainText()
        self._update_save_label()

    def _update_save_label(self) -> None:
        dirty = self.script.edit.toPlainText() != self._clean_text
        self.script.save_button.setText("Save changes…" if dirty else "Save as…")

    def confirm_replace(self) -> bool:
        if self.script.edit.toPlainText() == self._clean_text:
            return True
        choice = QMessageBox.question(self, "Unsaved Research script", "Save your script before continuing?",
                                      QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Cancel)
        return choice == QMessageBox.Discard or (choice == QMessageBox.Save and self._save_file())

    def open(self, value=None) -> bool:
        """Show ``value``, the content of a form, or go on with what is here. A text that says the same stays."""
        if value is not None:
            task = Task.of(value)
            if self.script.script != task:
                if not self.confirm_replace():
                    return False
                self._forget_question()
                self.script.discard()
                self.script.show_script(render(task))
                self._mark_clean()
        self.refresh()
        self.chat.edit.setFocus()
        return True

    def set_connection(self, overrides: dict[str, str] | None) -> None:
        if overrides != self.overrides:
            self._forget_question()
            self.overrides = overrides
        self.refresh()

    def refresh(self) -> None:
        self._update_save_label()
        provider = configured_provider({**os.environ, **(self.overrides or {})})
        ready = provider is not None and provider.ready
        self.chat.show_state(provider.label if ready else None, not self._thinking, thinking=self._thinking)
        self.chat.settings_button.show()
        if provider is not None and not ready:
            self.chat.note.setText(NO_KEY)
        self.script.edit.setReadOnly(self._thinking)
        self.script.open_button.setEnabled(not self._thinking)
        task = self.script.script
        self._say(task.value.caps_problem() or task.value.programs_problem() if task and task.kind == "method" else "")
        self.review_button.setEnabled(self.script.script is not None and not self._thinking)

    def _review(self) -> None:
        task, text = self.script.script, self.script.edit.toPlainText()
        self.script.adopt(text)
        self.script.show_script(render(task))
        self._update_save_label()
        self.review_requested.emit(task)

    # ------------------------------------------------------------------------------------------------- the chat
    def send(self, text: str) -> None:
        """Ask the model on a thread of its own, because an answer can take a minute."""
        earlier, script, reply = self.chat.transcript(), self.script.edit.toPlainText(), self._reply
        results = self._results(self.script.script)
        self._asked += 1
        number, self._thinking = self._asked, True
        known = render(default_task())
        overrides = self.overrides

        def work() -> None:
            answer, error = None, ""
            try:
                provider = (llm_env.provider_from_env() if overrides is None
                            else llm_env.provider_from_env({**os.environ, **overrides}))
                if provider is None:
                    raise RuntimeError("no model is configured")
                answer = ask(provider, text, script=script, earlier=earlier, results=results, system=system(),
                             check=parse, known=known)
            except Exception as problem:  # noqa: BLE001 -- a provider can fail in any way; the chat says how
                error = f"{type(problem).__name__}: {problem}"
            reply.ready.emit(number, answer, error)

        self.chat.add("you", text)
        self.refresh()
        threading.Thread(target=work, name="research-chat", daemon=True).start()

    def _answered(self, number: int, answer: Answer | None, error: str) -> None:
        if number != self._asked or not self._thinking:
            return
        self._thinking = False
        if answer is None:
            self.chat.add("model", "", f"No answer. {error}")
        else:
            self.script.edit.setReadOnly(False)
            proposed = answer.script is not None and self.script.propose(answer.script)
            self.chat.add_answer(answer, proposed, REVIEW)
        self.refresh()

    def _forget_question(self) -> None:
        """An answer to a question about another script no longer fits."""
        self._asked += 1
        self._thinking = False
        self.chat.clear()
        self.chat.edit.clear()

    def shutdown(self) -> None:
        self._thinking = False
        self._reply.ready.disconnect(self._answered)

    # ------------------------------------------------------------------------------------------------- files
    def _open_file(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(self, "Open a script", "", "Script (*.yaml *.yml);;All files (*)")
        if path:
            try:
                text = Path(path).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as error:
                self._say(f"Not opened: {error}")
                return
            if self.confirm_replace():
                self._forget_question()
                self.script.discard()
                self.script.show_script(text)
                self._mark_clean()
                self.refresh()

    def _save_file(self) -> bool:
        path, _filter = QFileDialog.getSaveFileName(self, "Save the script", "research.yaml", "Script (*.yaml)")
        if path:
            try:
                Path(path).write_text(self.script.edit.toPlainText(), encoding="utf-8")
                self._mark_clean()
                return True
            except OSError as error:
                self._say(f"Not saved: {error}")
                if not self.isVisible():
                    QMessageBox.warning(self.window(), "Script not saved", str(error))
        return False

    def _say(self, problem: str) -> None:
        self.problem.setText(problem)
        self.problem.setVisible(bool(problem))
