"""The bottom of the Research page: the newest message in one line, and all of them when it is open."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QHBoxLayout, QHeaderView, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from orbitopt.viz.theme import DANGER, INK_MUTED, INK_PRIMARY, INK_SECONDARY, SUCCESS
from orbitopt.viz.ui_kit import ElidedLabel

from .messages import Level, Message
from .runs import Entry, is_running
from .tasks import progress

COLOURS = {Level.INFO: INK_PRIMARY, Level.DONE: SUCCESS, Level.PROBLEM: DANGER}


class MessagePane(QWidget):
    picked = Signal(object)
    """The ``Message`` to go to."""

    def __init__(self):
        super().__init__()
        self.setObjectName("messagePane")
        self.setAttribute(Qt.WA_StyledBackground, True)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(10, 4, 14, 4)
        bar.setSpacing(12)
        self.button = QToolButton()
        self.button.setAccessibleName("Messages")
        self.button.setCheckable(True)
        self.button.setToolTip("Show or hide all messages")
        self.button.toggled.connect(self._fold)
        self.newest, self.running = ElidedLabel(), ElidedLabel()
        self.running.setObjectName("note")
        self.running.setAccessibleName("Work under way")
        bar.addWidget(self.button)
        bar.addWidget(self.newest, 3)
        bar.addWidget(self.running, 2)
        column.addLayout(bar)
        self.list = QTreeWidget()
        self.list.setObjectName("messageList")
        self.list.setAccessibleName("Messages, the newest first")
        self.list.setColumnCount(3)
        self.list.setHeaderHidden(True)
        self.list.setRootIsDecorated(False)
        self.list.setUniformRowHeights(True)
        self.list.setFixedHeight(170)
        header = self.list.header()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setMaximumSectionSize(16_000)
        self.list.itemClicked.connect(self._go)
        self.list.itemActivated.connect(self._go)
        column.addWidget(self.list)
        self._messages: tuple[Message, ...] | None = None
        self._fold(False)
        self.show_messages((), ())

    def show_messages(self, messages: Sequence[Message], entries: Sequence[Entry]) -> None:
        self._show_running([entry for entry in entries if is_running(entry)])
        if tuple(messages) == self._messages:
            return
        self._messages = tuple(messages)
        newest = messages[0] if messages else None
        self.newest.setText("  ".join(_cells(newest)) if newest else "Nothing happened in the last day.")
        self.newest.setToolTip(newest.text if newest else "")
        self.newest.setStyleSheet(f"color: {COLOURS[newest.level] if newest else INK_MUTED};")
        place = self.list.verticalScrollBar().value()
        self.list.clear()
        for message in messages:
            item = QTreeWidgetItem(self.list, _cells(message))
            item.setData(0, Qt.UserRole, message)
            item.setForeground(0, QBrush(QColor(INK_SECONDARY)))
            item.setForeground(2, QBrush(QColor(COLOURS[message.level])))
            item.setToolTip(2, message.text)
        self.list.verticalScrollBar().setValue(place)

    def _show_running(self, entries: Sequence[Entry]) -> None:
        said = [" ".join(filter(None, [entry.name, progress(entry)])) for entry in entries]
        self.running.setText("Running: " + ", ".join(said) if said else "")
        self.running.setToolTip("\n".join(said))

    def _fold(self, open_: bool) -> None:
        self.list.setVisible(open_)
        self.newest.setVisible(not open_)
        self.button.setText("▾ Messages" if open_ else "▸ Messages")

    def _go(self, item: QTreeWidgetItem) -> None:
        message = item.data(0, Qt.UserRole)
        if message.directory is not None:
            self.picked.emit(message)


def _cells(message: Message) -> list[str]:
    when = datetime.fromtimestamp(message.time)
    today = when.date() == datetime.now().date()
    return [when.strftime("%H:%M" if today else "%b %d %H:%M"), message.work, " ".join(message.text.split())]
