"""Shared widgets of the app."""
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLineEdit

from orbitopt.viz.ui_kit import repolish


def test_repolish_shows_the_new_state_without_wrapping_the_style():
    app = QApplication.instance() or QApplication([])
    before = app.styleSheet()

    class Field(QLineEdit):
        def style(self):
            raise AssertionError("PySide may return the wrapper of a deleted object here")

    try:
        app.setStyleSheet('Field { border: 3px solid #00ff00 } Field[invalid="true"] { border: 3px solid #ff0000 }')
        field = Field()
        field.resize(120, 30)

        def border():
            return field.grab().toImage().pixelColor(1, 15).name()

        assert border() == "#00ff00"
        for invalid, colour in ((True, "#ff0000"), (False, "#00ff00")):
            field.setProperty("invalid", invalid)
            repolish(field)
            assert border() == colour
    finally:
        app.setStyleSheet(before)
