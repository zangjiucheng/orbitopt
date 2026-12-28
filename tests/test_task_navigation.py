"""Task status, navigation and refresh behaviour in Mission Control."""

import pytest

pytest.importorskip("PySide6")

import test_research_page as research

from orbitopt.records import FLIGHT, Record
from orbitopt.viz.research.runs import Answer, Detail, OrbitLaunch, Run, Snapshot, State
from orbitopt.viz.research.tasks import destinations
from orbitopt.viz.workspace_nav import CommandPalette, PaletteItem, filter_items

qapp = research.qapp
open_research = research.open_page
no_provider = research.no_provider


def test_active_first_and_results_reachable_by_directory(tmp_path):
    tour = Answer(tmp_path / "tour", State.FINISHED, 1, 2,
                  launches={"launches": [{"ascent": {"state": "flying"}}]})
    method = Run(tmp_path / "search", State.RUNNING, 1, 2, report={"spend": {"programs": [4, 10]}})
    saved = Record(tmp_path / "results-42", FLIGHT, "Flight A", 1)
    stopped = OrbitLaunch(tmp_path / "stopped", State.INTERRUPTED, 1, 2)
    seen = []
    count, items = destinations([saved, stopped, tour, method], seen.append)
    assert count == 2
    assert [i.kind for i in items] == ["Running", "Running", "Interrupted", "Saved"]
    assert "Ascent" in items[0].detail and "4/10" in items[1].detail
    filter_items(items, "results-42 flight")[0].action()
    assert seen == [saved.directory]


def test_refresh_keeps_highlight_and_new_action(qapp):
    palette = CommandPalette()
    first = PaletteItem("Running", "A", path="/a")
    second = PaletteItem("Running", "B", path="/b")
    palette.open_with([first, second])
    palette.results.setCurrentRow(1)
    seen = []
    palette.update_items([PaletteItem("Finished", "B", "", lambda: seen.append("B"), "/b"), first])
    assert palette.results.currentRow() == 0
    palette._activate()
    assert seen == ["B"]
    palette.open_with([])
    assert palette.hint.text()
    palette.close()


def test_hidden_page_tracks_active_work_until_finished(open_research, tmp_path, monkeypatch):
    page = open_research(tmp_path)
    folder = page.folder
    task = folder / "live"
    page.open_script()
    page.hide()
    states = iter((State.RUNNING, State.FINISHED))

    def snapshot(*args):
        return Snapshot(folder, (Run(task, next(states), 1, 1),), None, Detail())

    monkeypatch.setattr(page._runs, "snapshot", snapshot)
    page.refresh_tasks()
    page.pump(lambda: not page._jobs)
    assert page._timer.isActive()
    page.refresh_tasks()
    page.pump(lambda: not page._jobs)
    assert not page._timer.isActive()
    assert page.stack.currentWidget() is page.script_page


def test_tutorial_checks_real_fields_and_never_submits(open_research, tmp_path):
    from PySide6.QtCore import QDate

    from orbitopt.viz.research.tutorial import MARS

    page = open_research(tmp_path)
    guide, card = page.tutorial, page.solve_card
    assert page.tutorial_button.isVisible() and guide.isHidden()
    before = card.question()
    page.tutorial_button.click()
    assert guide.isVisible() and card.question() == before
    guide.next_button.click()
    assert guide.feedback.isVisible() and guide.step == 0
    card.direct_button.click()
    card.target.setCurrentIndex(card.target.findData("mars"))
    guide.next_button.click()
    assert guide.step == 1
    card.launch_to.setDate(QDate(2029, 3, 1))
    card.launch_from.setDate(QDate(2028, 10, 1))
    guide.next_button.click()
    assert guide.feedback.isVisible() and guide.step == 1
    card.effort.setCurrentIndex(card.effort.findData("quick"))
    assert card.question() == MARS
    guide.next_button.click()
    assert guide.step == 2
    guide.back.click()
    assert guide.step == 1 and card.question() == MARS
    guide.next_button.click()
    guide.next_button.click()
    assert guide.step == 3
    guide.next_button.click()
    assert guide.isHidden() and not page._jobs and not list(tmp_path.iterdir())
    page.tutorial_button.click()
    guide.dismiss.click()
    assert guide.isHidden() and card.question() == MARS
