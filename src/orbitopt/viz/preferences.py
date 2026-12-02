"""Mission Control's Preferences: one app-wide dialog with a page per section.

The Optimize workspace adds its model connection as the **Connection** section; later sections (Defaults)
add their own page the same way. Ctrl+, (Cmd+, on macOS), the command palette and the gear on the Optimize
connection strip all open this one dialog.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QListWidget,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from orbitopt.viz.theme import BG_VOID, HAIRLINE, INK_PRIMARY, PANEL, stylesheet

__all__ = ["PreferencesDialog", "preferences_shortcuts"]

_QSS = f"""
#preferencesDialog {{ background: {BG_VOID}; }}
QListWidget#preferencesSections {{ background: {PANEL}; border: none; border-right: 1px solid {HAIRLINE};
                                   padding-top: 8px; }}
QListWidget#preferencesSections::item {{ padding: 6px 14px; color: {INK_PRIMARY}; }}
"""


def preferences_shortcuts() -> list[QKeySequence]:
    """The platform's Preferences keys (Cmd+, on macOS), or Ctrl+, where the platform names none."""
    return QKeySequence.keyBindings(QKeySequence.StandardKey.Preferences) or [QKeySequence("Ctrl+,")]


class PreferencesDialog(QDialog):
    """The app's preferences, built once and shared; :meth:`add_section` gives it a page."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("preferencesDialog")
        self.setWindowTitle("Preferences")
        self.setModal(True)
        self.setStyleSheet(stylesheet() + _QSS)   # a top-level window does not inherit the app's stylesheet
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 20, 16)
        body = QHBoxLayout()
        body.setSpacing(0)
        outer.addLayout(body, 1)
        self.sections = QListWidget()
        self.sections.setObjectName("preferencesSections")
        self.sections.setFixedWidth(150)
        body.addWidget(self.sections)
        self.pages = QStackedWidget()
        body.addWidget(self.pages, 1)
        self.sections.currentRowChanged.connect(self.pages.setCurrentIndex)
        close = QPushButton("Close")
        close.setToolTip("Close the preferences; applied settings stay applied")
        close.clicked.connect(self.close)
        outer.addWidget(close, alignment=Qt.AlignRight)
        self.resize(810, 390)

    def add_section(self, name: str, page: QWidget) -> None:
        self.sections.addItem(name)
        self.pages.addWidget(page)
        if self.sections.currentRow() < 0:
            self.sections.setCurrentRow(0)

    def open_section(self, name: str | None = None) -> None:
        """Show the dialog, on section ``name`` when given (else where it was last left)."""
        if name is not None:
            match = self.sections.findItems(name, Qt.MatchExactly)
            if match:
                self.sections.setCurrentItem(match[0])
        self.show()
        self.raise_()
        self.activateWindow()
