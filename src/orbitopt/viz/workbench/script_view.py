"""The Script editor of the Optimize workbench: the text of :mod:`.script`, its errors and its file."""
from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFontDatabase, QTextCursor, QTextFormat
from PySide6.QtWidgets import QHBoxLayout, QPlainTextEdit, QTextEdit, QVBoxLayout, QWidget

from orbitopt.viz.theme import DANGER, HAIRLINE, INFO, INK_PRIMARY, INK_SECONDARY, PANEL
from orbitopt.viz.workbench.editors import button, header, muted
from orbitopt.viz.workbench.script import ScriptError, parse

_SHOWN_ERRORS = 5


class ScriptView(QWidget):
    """Follows the project through :meth:`show_script`. Text that says something else is ``pending`` until the page
    applies it. Comments and layout the user writes stay as long as the text says what the project holds."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None, *, read: Callable[[str], Any] = parse,
                 settled: str = "This is the project as it is. Your comments stay until another editor changes the "
                                "project.",
                 waiting: str = "The other editors are locked until you apply or discard it."):
        """``read`` gives what a text says or raises ``ScriptError``. ``settled`` is the note under a text that says
        what the project holds, ``waiting`` the end of the note under one that does not."""
        super().__init__(parent)
        self._parse, self._settled, self._waiting = read, settled, waiting
        self.setObjectName("optimizeColumn")
        self._rendered = ""                       # the text the project last rendered as
        self._base = ""                           # the last text that said what the project holds
        self._current: Any = None       # what that text says; None while the project has no script
        self.script: Any = None         # what the text on screen says; None when it is not valid
        self.errors: tuple[tuple[int | None, str], ...] = ()
        col = QVBoxLayout(self)
        col.setContentsMargins(20, 14, 20, 10)
        col.setSpacing(8)
        row = QHBoxLayout()
        row.addWidget(header("Script"))
        row.addStretch(1)
        self.discard_button = button("Discard changes", "Go back to the project as it is")
        self.discard_button.clicked.connect(self.discard)
        self.open_button = button("Open…", "Start from a script or a problem document")
        self.save_button = button("Save as…", "Write this text to a file")
        for b in (self.discard_button, self.open_button, self.save_button):
            row.addWidget(b)
        col.addLayout(row)
        self.edit = QPlainTextEdit()
        self.edit.setObjectName("scriptText")
        font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        font.setPointSize(12)
        self.edit.setFont(font)
        self.edit.setStyleSheet(f"QPlainTextEdit {{ background: {PANEL}; color: {INK_PRIMARY}; "
                                f"border: 1px solid {HAIRLINE}; font-family: '{font.family()}'; font-size: 12pt; }}")
        self.edit.setTabChangesFocus(True)        # YAML takes no tabs
        self.edit.textChanged.connect(self._edited)
        col.addWidget(self.edit, 1)
        self.note = muted("")
        self.note.setTextFormat(Qt.PlainText)
        col.addWidget(self.note)
        self._render()

    @property
    def pending(self) -> bool:
        return self.edit.toPlainText() != self._rendered and (self.script is None or self.script != self._current)

    def show_script(self, text: str | None, why: str = "") -> None:
        """The project now renders as ``text``, or has no script for the reason ``why``."""
        if self.pending:
            return
        self._current = None if text is None else self._parsed(text)[0]
        keep = self.edit.toPlainText() != self._rendered and self.script is not None and self.script == self._current
        self._rendered = text or ""
        if not keep:
            self._set_text(self._rendered)
        self.edit.setReadOnly(text is None)
        self._read(why)

    def adopt(self, text: str) -> None:
        """Keep ``text`` on screen for the project it was just applied to; :meth:`show_script` then compares them."""
        if text != self.edit.toPlainText():
            self._set_text(text)
        self._read()
        self._current = self.script

    def propose(self, text: str) -> bool:
        """Put ``text`` in as if the user had typed it, so it can be undone; whether it waits to be applied."""
        cursor = self.edit.textCursor()
        cursor.select(QTextCursor.Document)
        cursor.insertText(text)
        changed, _removed = _changes(self._base, text)
        if self.pending and changed:
            self.edit.setTextCursor(QTextCursor(self.edit.document().findBlockByNumber(changed[0] - 1)))
            self.edit.centerCursor()
        return self.pending

    def discard(self) -> None:
        self._set_text(self._rendered)
        self._read()
        self.changed.emit()

    def _set_text(self, text: str) -> None:
        bar = self.edit.verticalScrollBar()
        at, blocked = bar.value(), self.edit.blockSignals(True)
        self.edit.setPlainText(text)
        self.edit.blockSignals(blocked)
        bar.setValue(at)

    def _edited(self) -> None:
        self._read()
        self.changed.emit()

    def _parsed(self, text: str) -> tuple[Any, tuple]:
        try:
            return self._parse(text), ()
        except ScriptError as exc:
            return None, exc.errors

    def _read(self, why: str = "") -> None:
        self.script, self.errors = (None, ()) if why else self._parsed(self.edit.toPlainText())
        self._render(why)

    def _render(self, why: str = "") -> None:
        pending = self.pending
        self.discard_button.setEnabled(pending)
        text = self.edit.toPlainText()
        if not pending:
            self._base = text
        changed, removed = _changes(self._base, text)
        count = f"{len(changed)} line(s) changed or new, {removed} removed. " if pending else ""
        lines = [f"Line {line}: {text}" if line else text for line, text in self.errors[:_SHOWN_ERRORS]]
        if len(self.errors) > _SHOWN_ERRORS:
            lines.append(f"and {len(self.errors) - _SHOWN_ERRORS} more")
        self.note.setText(why or "\n".join(lines) or (
            f"Not applied yet: {count}{self._waiting}" if pending else self._settled))
        self.note.setStyleSheet(f"color: {DANGER if lines or why else INK_SECONDARY};")
        wrong = [line for line, _text in self.errors[:_SHOWN_ERRORS] if line]
        self.edit.setExtraSelections([*(self._mark(line, INFO, 45) for line in changed if line not in wrong),
                                      *(self._mark(line, DANGER, 60) for line in wrong)])

    def _mark(self, line: int, colour: str, strength: int) -> QTextEdit.ExtraSelection:
        mark, shade = QTextEdit.ExtraSelection(), QColor(colour)
        shade.setAlpha(strength)
        mark.format.setBackground(shade)
        mark.format.setProperty(QTextFormat.FullWidthSelection, True)
        mark.cursor = QTextCursor(self.edit.document().findBlockByNumber(line - 1))
        return mark


def _changes(old: str, new: str) -> tuple[list[int], int]:
    """The lines of ``new`` that ``old`` has not, and how many lines of ``old`` are gone without a replacement."""
    changed, removed = [], 0
    for op, a, b, c, d in SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False).get_opcodes():
        if op != "equal":
            changed += range(c + 1, d + 1)
            removed += max(0, (b - a) - (d - c))
    return changed, removed
