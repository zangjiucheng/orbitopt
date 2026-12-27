"""Research navigation should not trigger work or lose the current form."""
import pytest

pytest.importorskip("PySide6")

import test_research_page as research
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from orbitopt.viz.research.runs import Run, State

no_provider = research.no_provider
qapp = research.qapp
open_research = research.open_page


def test_filter_reveals_nested_matches_without_navigating(open_research, tmp_path):
    page = open_research(tmp_path)
    tree, field = page.tree, page.filter_box
    picked = []
    tree.picked.connect(picked.append)
    sites = tree._items[("Launch sites",)]
    assert not sites.isExpanded()
    field.setFocus()
    field.setText("CAPE launch")
    assert sites.isExpanded() and not sites.isHidden()
    assert sites.text(1).startswith("1/")
    assert tree._items[("Rockets",)].isHidden()
    assert any(not sites.child(i).isHidden() for i in range(sites.childCount()))
    field.setText("unmatched-resource-name")
    assert page.no_matches.isVisible()
    page.activateWindow()   # the shortcut fires only in the active window; on X11 activation lands asynchronously
    page.pump(lambda: QApplication.activeWindow() is page)
    field.setFocus()
    QTest.keyClick(field, Qt.Key_Escape)
    assert not field.text() and not page.no_matches.isVisible()
    assert not sites.isExpanded() and not tree._items[("Rockets",)].isHidden()
    assert sites.text(1) == str(sites.childCount())
    assert not picked and page.stack.currentWidget() is page._solve_page


def test_filter_survives_refresh_and_resets_on_folder_change(open_research, tmp_path):
    page = open_research(tmp_path)
    page.filter_box.setText("Jupiter")
    assert page.no_matches.isVisible()
    run = Run(tmp_path / "Jupiter", State.RUNNING, 0, 0)
    tree = page.tree
    tree.show_work([run])
    assert not page.no_matches.isVisible()
    assert not tree._items[("entry", run.directory)].isHidden()
    assert tree._items[("RESOURCES",)].isHidden()
    page.set_folder(tmp_path / "other")
    page.pump(lambda: page._jobs == 0)
    assert not page.filter_box.text() and not tree._items[("RESOURCES",)].isHidden()


@research.pytestmark
def test_checks_stack_and_dates_stay_readable(open_research, tmp_path):
    research.answered(tmp_path)
    page = open_research(tmp_path)
    detail = page.answer
    page.filter_box.setText("mars finished")
    assert not page.tree._items[page.tree.key].isHidden()
    page.filter_box.clear()
    for width, narrow in ((960, True), (1380, False), (960, True)):
        page.resize(width, 720)
        page.pump(lambda narrow=narrow: (detail.positions.mapTo(detail, detail.positions.rect().topLeft()).y()
                           > detail.measures.mapTo(detail, detail.measures.rect().bottomLeft()).y()) == narrow)
        page.pump(lambda narrow=narrow: (detail.numbers["Launch"].y() > detail.numbers["Flight time"].y()) == narrow)
        assert detail.numbers["Launch"].width() >= detail.numbers["Launch"].minimumSizeHint().width()


def test_error_borders_clear_without_starting_work(open_research, tmp_path):
    page = open_research(tmp_path)
    page.open_orbit()
    orbit = page.orbit_card
    valid = orbit.inclination.value()
    orbit.inclination.setValue(5)
    assert orbit.inclination.property("invalid") and not orbit.launch_button.isEnabled()
    orbit.inclination.setValue(valid)
    assert not orbit.inclination.property("invalid") and orbit.launch_button.isEnabled()
    orbit.low.setValue(500)
    assert orbit.low.property("invalid") and orbit.high.property("invalid")
    orbit.high.setValue(600)
    assert not orbit.low.property("invalid") and not orbit.high.property("invalid")
    page.open_card()
    page.card.name.setText("bad/name")
    assert page.card.name.property("invalid") and not page.card.start_button.isEnabled()
    page.card.name.setText("experiment")
    assert not page.card.name.property("invalid") and page.card.start_button.isEnabled()
    assert not list(tmp_path.iterdir())
