"""Work that another part of OrbitOpt made: what it found, where it is, and the way to its own page."""
from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from orbitopt.records import ENVIRONMENT, FLIGHT, LABELS, MULTIBODY, OPTIMIZATION, ROBUST, Record
from orbitopt.viz.ui_kit import ElidedLabel, StatusBadge

from .card import text_label
from .detail import titled_card

OPEN = {FLIGHT: "Open in 3D", OPTIMIZATION: "Replay in Optimize", ROBUST: "Open in Optimize",
        MULTIBODY: "Open in Multi-body", ENVIRONMENT: "Open in Environment"}


def outcome_badge(record: Record) -> tuple[str, str]:
    """The state of a ``StatusBadge`` and its text."""
    if record.error:
        return "failed", "damaged"
    return {True: "ready", False: "warning", None: "idle"}[record.passed], record.outcome or "saved"


class RecordDetail(QWidget):
    open_requested = Signal()
    compare_requested = Signal(str)
    """The directory of a flight to set beside another one."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._shown: Record | None = None
        page = QVBoxLayout(self)
        page.setContentsMargins(24, 18, 24, 24)
        page.setSpacing(14)
        head, names = QHBoxLayout(), QVBoxLayout()
        self.title = ElidedLabel()
        self.title.setObjectName("runTitle")
        self.about = text_label()
        names.addWidget(self.title)
        names.addWidget(self.about)
        self.badge = StatusBadge()
        self.open_button = QPushButton()
        self.open_button.setObjectName("primaryAction")
        self.open_button.clicked.connect(self.open_requested)
        self.compare_button = QPushButton("Compare…")
        self.compare_button.setToolTip("This flight and another one side by side")
        self.compare_button.clicked.connect(lambda: self.compare_requested.emit(str(self._shown.directory)))
        head.addLayout(names, 1)
        head.addWidget(self.badge)
        head.addWidget(self.compare_button)
        head.addWidget(self.open_button)
        page.addLayout(head)
        frame, column = titled_card("What it says")
        self.error = text_label(name="cardWarning")
        column.addWidget(self.error)
        self.facts = QGridLayout()
        self.facts.setHorizontalSpacing(24)
        self.facts.setVerticalSpacing(6)
        self.facts.setColumnStretch(1, 1)
        column.addLayout(self.facts)
        page.addWidget(frame)
        page.addStretch(1)

    def show_record(self, record: Record) -> None:
        if record == self._shown:
            return
        self._shown = record
        self.title.setText(record.name)
        self.about.setText(f"{LABELS[record.kind]}  ·  {datetime.fromtimestamp(record.started):%Y-%m-%d %H:%M}")
        self.badge.set_state(*outcome_badge(record))
        self.open_button.setText(OPEN[record.kind])
        self.open_button.setVisible(not record.error)
        self.compare_button.setVisible(record.kind == FLIGHT and not record.error)
        self.error.setText(f"It cannot be read. {record.error}" if record.error else "")
        self.error.setVisible(bool(record.error))
        while self.facts.count():
            self.facts.takeAt(0).widget().deleteLater()
        for row, (name, value) in enumerate((*record.facts, ("Folder", str(record.directory)))):
            label, text = text_label(name, "fieldLabel"), text_label(value, "spendValue")
            text.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.facts.addWidget(label, row, 0, Qt.AlignTop)
            self.facts.addWidget(text, row, 1)
