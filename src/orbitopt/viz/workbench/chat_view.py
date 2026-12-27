"""The chat beside the Script editor: what was said, a box to type in, and which model answers."""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QPlainTextEdit, QTextBrowser, QVBoxLayout, QWidget

from orbitopt.viz.theme import HAIRLINE, INK_MUTED, INK_PRIMARY, INK_SECONDARY, PANEL
from orbitopt.viz.workbench.editors import button, esc, header, muted

_HINT = ("Say what you want to optimize or change, for example: buy at least 12 tonnes, and protect against the worst "
         "10% of the prices.")
_OFFLINE = "Chat needs a model, and the connection is the offline mock. Choose a provider under Connections."


class ChatPanel(QWidget):
    """Emits ``sent`` with the user's text. The page asks the model and puts the answer in with :meth:`add`."""

    sent = Signal(str)

    def __init__(self, parent: QWidget | None = None, *, hint: str = _HINT, offline: str = _OFFLINE,
                 sends: str = "the script, the last result and this chat"):
        """``hint`` stands in an empty chat, ``offline`` says how to get a model, ``sends`` what a message carries."""
        super().__init__(parent)
        self._hint, self._offline, self._sends = hint, offline, sends
        self.setObjectName("optimizeColumn")
        self.setMinimumWidth(260)
        self._messages: list[tuple[str, str, str]] = []       # who, text, the page's note under it
        col = QVBoxLayout(self)
        col.setContentsMargins(4, 14, 20, 10)
        col.setSpacing(8)
        row = QHBoxLayout()
        row.addWidget(header("Chat"))
        row.addStretch(1)
        self.settings_button = button("Connections…", "Model provider and model ID")
        row.addWidget(self.settings_button)
        col.addLayout(row)
        self.view = QTextBrowser()
        self.view.setOpenLinks(False)
        self.view.setStyleSheet(f"QTextBrowser {{ background: {PANEL}; border: 1px solid {HAIRLINE}; }}")
        col.addWidget(self.view, 1)
        self.edit = QPlainTextEdit()
        self.edit.setPlaceholderText("Enter sends, Shift+Enter starts a new line")
        self.edit.setFixedHeight(72)
        self.edit.setTabChangesFocus(True)
        self.edit.installEventFilter(self)
        col.addWidget(self.edit)
        row = QHBoxLayout()
        self.note = muted("")
        row.addWidget(self.note, 1)
        self.send_button = button("Send", "Ask the model")
        self.send_button.clicked.connect(self._send)
        row.addWidget(self.send_button, alignment=Qt.AlignTop)
        col.addLayout(row)
        self._render()

    def transcript(self) -> list[tuple[str, str]]:
        return [(who, text) for who, text, _note in self._messages if text]

    def add(self, who: str, text: str, note: str = "") -> None:
        self._messages.append((who, text, note))
        self._render()

    def add_answer(self, answer, proposed: bool, then: str) -> None:
        """Show an ``Answer``. ``proposed`` tells whether its script waits in the editor; ``then`` what to do next."""
        note = ""
        if answer.errors:
            note = "Its script had errors and was not taken over: " + "; ".join(answer.errors[:3])
        elif proposed:
            note = f"The changed script is on the left. Check the marked lines, then click {then}."
            if answer.own_numbers:
                note += f" Numbers the model chose or worked out itself: {', '.join(answer.own_numbers)}."
        elif answer.script is not None:
            note = "Its script says what was there already."
        self.add("model", answer.reply, note)

    def clear(self) -> None:
        self._messages.clear()
        self._render()

    def show_state(self, model: str | None, idle: bool, *, thinking: bool) -> None:
        """``model`` is the connected model's name, ``None`` for the offline mock."""
        self.settings_button.setVisible(model is None)
        self.edit.setEnabled(model is not None and idle)
        self.send_button.setEnabled(model is not None and idle)
        self.note.setText(self._offline if model is None else f"{model} is answering…" if thinking else
                          f"Each message sends {self._sends} to {model}.")

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 -- Qt override signature
        if obj is self.edit and event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Return, Qt.Key_Enter) \
                and event.modifiers() in (Qt.NoModifier, Qt.KeypadModifier):
            self._send()
            return True
        return super().eventFilter(obj, event)

    def _send(self) -> None:
        text = self.edit.toPlainText().strip()
        if text and self.send_button.isEnabled():
            self.edit.clear()
            self.sent.emit(text)

    def _render(self) -> None:
        parts = []
        for who, text, note in self._messages:
            colour = INK_PRIMARY if who == "you" else INK_SECONDARY
            parts.append(f"<p style='color:{INK_MUTED}; margin-bottom:0'>{'You' if who == 'you' else 'Model'}</p>")
            if text:
                body = esc(text).replace("\n", "<br>")
                parts.append(f"<p style='color:{colour}; margin-top:2px'>{body}</p>")
            if note:
                parts.append(f"<p style='color:{INK_MUTED}; margin-top:2px'><i>{esc(note)}</i></p>")
        self.view.setHtml("".join(parts) or f"<p style='color:{INK_MUTED}'>{esc(self._hint)}</p>")
        self.view.verticalScrollBar().setValue(self.view.verticalScrollBar().maximum())
