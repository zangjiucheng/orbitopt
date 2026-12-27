"""A new task as a script, with a chat beside it that can change the script. Neither can start the task."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QPushButton, QSplitter, QVBoxLayout, QWidget

from orbitopt import llm_env
from orbitopt.viz.workbench.chat import Answer, ask
from orbitopt.viz.workbench.chat_view import ChatPanel
from orbitopt.viz.workbench.script_view import ScriptView

from .card import text_label
from .config import configured_provider
from .script import Task, default_task, parse, render, system

HINT = ("Say what you want to research, for example: improve the search method with 100 programs and at most 3 hours, "
        "or: find a route to Jupiter with a launch in 2031.")
NO_MODEL = ("Chat needs a model. Set LLM_MODEL, LLM_BASE_URL and LLM_API_KEY before you open the app. You can still "
            "change the script by hand.")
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
        self.refresh()

    def open(self, value=None) -> None:
        """Show ``value``, the content of a form, or go on with what is here. A text that says the same stays."""
        if value is not None:
            task = Task.of(value)
            if self.script.script != task:
                self._forget_question()
                self.script.discard()
                self.script.show_script(render(task))
        self.refresh()
        self.chat.edit.setFocus()

    def refresh(self) -> None:
        provider = configured_provider()
        ready = provider is not None and provider.ready
        self.chat.show_state(provider.label if ready else None, not self._thinking, thinking=self._thinking)
        self.chat.settings_button.hide()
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
        self.review_requested.emit(task)

    # ------------------------------------------------------------------------------------------------- the chat
    def send(self, text: str) -> None:
        """Ask the model on a thread of its own, because an answer can take a minute."""
        earlier, script, reply = self.chat.transcript(), self.script.edit.toPlainText(), self._reply
        results = self._results(self.script.script)
        self._asked += 1
        number, self._thinking = self._asked, True
        known = render(default_task())

        def work() -> None:
            answer, error = None, ""
            try:
                provider = llm_env.provider_from_env()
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
        if self._thinking:
            self._thinking = False
            self.chat.add("model", "", "Not waited for, because another task was opened.")

    def shutdown(self) -> None:
        self._thinking = False
        self._reply.ready.disconnect(self._answered)

    # ------------------------------------------------------------------------------------------------- files
    def _open_file(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(self, "Open a script", "", "Script (*.yaml *.yml);;All files (*)")
        if path:
            try:
                self.script.propose(Path(path).read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError) as error:
                self._say(f"Not opened: {error}")

    def _save_file(self) -> None:
        path, _filter = QFileDialog.getSaveFileName(self, "Save the script", "research.yaml", "Script (*.yaml)")
        if path:
            try:
                Path(path).write_text(self.script.edit.toPlainText(), encoding="utf-8")
            except OSError as error:
                self._say(f"Not saved: {error}")

    def _say(self, problem: str) -> None:
        self.problem.setText(problem)
        self.problem.setVisible(bool(problem))
