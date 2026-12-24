"""The mission card on the Research page: its steps, the Launch step, and the way to the 3D view and back."""
import json
import sys
import time

import pytest

pytest.importorskip("PySide6")

from orbitopt.solve.commands import read, solve_tour  # noqa: E402
from orbitopt.solve.launch import LaunchRequest  # noqa: E402
from orbitopt.solve.launch_commands import launch_tour, read_launches  # noqa: E402
from orbitopt.solve.tour import TourQuestion  # noqa: E402
from orbitopt.viz.research.mission import mission_scene, mission_steps  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no sandbox on this platform")
MARS = {"planets": ["earth", "mars"], "launch_from": "2028-10-01", "launch_to": "2029-03-01", "effort": "quick"}
AWAY = {"planets": ["venus", "mars"], "launch_from": "2030-01-01", "launch_to": "2030-12-31", "effort": "quick"}
MIDDLE = "def solve(problem):\n    return [(a + b) / 2 for a, b in zip(problem.lower, problem.upper)]\n"
WORKING = LaunchRequest("wenchang", "long-march-5", 3000)
TOO_HEAVY = LaunchRequest("wenchang", "long-march-5", 9000)


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def folder(tmp_path):
    solve_tour(TourQuestion.from_dict(MARS), tmp_path / "runs" / "mars",
               solver="def solve(problem):\n    return [10555.726793458245, 301.93559919809223]\n")
    return (tmp_path / "runs").resolve()


def pump(qapp, condition, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        qapp.processEvents()
        time.sleep(0.01)


@pytest.fixture
def open_page(qapp):
    from orbitopt.viz.research.page import ResearchPage

    pages = []

    def open_(folder):
        page = ResearchPage(folder)
        pages.append(page)
        page.resize(1000, 700)
        page.show()
        pump(qapp, lambda: page.stack.currentWidget() is not page.waiting and not page._jobs)
        return page

    yield open_
    for page in pages:
        page.shutdown()
        page.close()


def states(record, launches):
    return {step.name: step.state for step in mission_steps(record, launches)}


def test_the_steps_say_what_is_done(folder):
    record = read(folder / "mars")
    off = {"Reliability": "not connected yet", "Arrival": "not connected yet"}
    assert states(record, []) == {"Route": "4,046 m/s", "Launch": "not planned yet", "Ascent": "needs a launch",
                                  "3D view": "route only", **off}
    works = launch_tour(folder / "mars", WORKING)
    assert states(record, [works])["Launch"] == "Long March 5, Wenchang"
    assert states(record, [works])["3D view"] == "liftoff to arrival"
    assert states(record, [works])["Ascent"] == "no model of Long March 5"
    assert mission_scene(record, [works]) == works["scene"]
    fails = launch_tour(folder / "mars", TOO_HEAVY)
    assert states(record, [fails, works])["Launch"] == "does not work"
    assert mission_scene(record, [fails, works]) == record["scene"]
    away = {**record, "question": {**record["question"], "planets": ["venus", "mars"]}}
    assert states(away, [])["Launch"] == "only from Earth"


def test_from_the_route_to_a_launch_and_its_scene(open_page, folder, qapp):
    from PySide6.QtWidgets import QPushButton

    page = open_page(folder)
    card, launch, opened = page.answer, page.answer.launch, []
    page.scene_requested.connect(lambda path, label: opened.append((path, label)))
    titles = {button.text() for button in card.steps.findChildren(QPushButton)}
    assert titles == {"Route", "Launch", "Ascent", "3D view"}  # the steps that do nothing yet are not buttons
    assert card.body.isVisibleTo(card) and not launch.isVisibleTo(card)

    card.step_buttons["Launch"].click()
    pump(qapp, lambda: launch._options is not None)  # the comparison starts by itself
    assert not card.body.isVisibleTo(card) and launch.table.rowCount() == 7 and launch.table.columnCount() == 8
    launch._choose(5, 5)
    launch.payload.setValue(3000)
    assert launch.request() == WORKING
    launch.launch_button.click()
    assert not launch.launch_button.isEnabled()
    pump(qapp, lambda: launch.result.isVisibleTo(card))
    assert launch.launch_button.isEnabled() and "agree" in launch.verdict.text()
    facts = {name.text(): value.text() for name, value in launch.fact_labels}
    assert facts["Route total, before and now"].startswith("4,045.6 and ")
    assert "public estimate" in facts["Most the rocket lifts to this C3"]
    assert facts["Speed left after escaping"] != facts["Escape burn, by the rocket"]
    assert "not a flown one" in launch.notes.text() and card.step_states["3D view"].text() == "liftoff to arrival"

    launch.scene_button.click()
    card.step_buttons["3D view"].click()
    scene = read_launches(folder / "mars")["launches"][0]["scene"]
    assert opened == [(scene, "Earth to Mars 2028, direct, from Wenchang")] * 2
    assert card.step == "Launch"  # and the way back leads to where the person was

    launch.set_request(TOO_HEAVY)
    launch.launch_button.click()
    pump(qapp, lambda: "does not work" in launch.verdict.text())
    assert "too heavy" in launch.verdict.text() and not launch.scene_button.isVisibleTo(card)
    assert card.step_states["Launch"].text() == "does not work"


def test_an_answer_from_another_planet_explains_itself(open_page, tmp_path):
    solve_tour(TourQuestion.from_dict(AWAY), tmp_path / "away", solver=MIDDLE)
    page = open_page(tmp_path)
    page.answer.step_buttons["Launch"].click()
    launch = page.answer.launch
    assert "starts at Venus" in launch.elsewhere.text() and launch.elsewhere.isVisibleTo(page.answer)
    assert not launch.form.isVisibleTo(page.answer) and not launch.table_card.isVisibleTo(page.answer)
    assert not page._jobs and not (tmp_path / "away" / "launches").exists()


def test_another_caller_can_fill_the_form_but_not_start_it(open_page, folder, qapp):
    page = open_page(folder)
    page.open_launch(folder / "mars", LaunchRequest("kourou", "falcon-heavy", 2500, 300))
    pump(qapp, lambda: page.answer.step == "Launch" and not page._jobs)
    assert page.answer.launch.request() == LaunchRequest("kourou", "falcon-heavy", 2500, 300)
    assert read_launches(folder / "mars")["launches"] == []


def test_a_damaged_launch_leaves_the_answer_readable(open_page, folder):
    launched = launch_tour(folder / "mars", WORKING)
    (folder / "mars" / "launches" / f"{launched['name']}.json").write_text("{")
    detail = open_page(folder).answer
    assert "launches cannot be read" in detail.error.text() and detail.body.isVisibleTo(detail)
    assert detail.numbers["Total delta-v"].text() == "4,046 m/s"


def test_the_app_opens_the_launch_around_earth_and_leads_back(qapp, folder, tmp_path, monkeypatch):
    pytest.importorskip("pyvistaqt")
    import PySide6.QtCore
    from PySide6.QtCore import QSettings

    from orbitopt.viz.app import MissionControlWindow

    class Settings(QSettings):
        def __init__(self, *_args, **_kwargs):
            super().__init__(str(tmp_path / "settings.ini"), QSettings.IniFormat)

    monkeypatch.setattr(PySide6.QtCore, "QSettings", Settings)
    monkeypatch.setenv("ORBITOPT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    launched = launch_tour(folder / "mars", WORKING)
    window = MissionControlWindow()
    window.show()
    try:
        page = window.research_page
        page.set_folder(folder)
        pump(qapp, lambda: page.answer._answer is not None and not page._jobs)
        page.answer.open_step("Launch")
        page.answer.launch.scene_button.click()
        pump(qapp, lambda: not window._loading and window.state.frame_body_id == "earth", 60)
        assert window.back_button.isVisibleTo(window) and window.state.selected_body_id == "spacecraft"
        window.back_button.click()
        assert window._is_home() and page.answer.step == "Launch"

        with open(launched["scene"], encoding="utf-8") as file:
            scene = json.load(file)
        scene["title"] = "Written again"
        with open(launched["scene"], "w", encoding="utf-8") as file:
            json.dump(scene, file)
        page.answer.launch.scene_button.click()
        pump(qapp, lambda: not window._loading and window.scene_title_label.text() == "Written again", 60)
        window.sidebar.select_row(0)
        pump(qapp, lambda: not window._loading, 60)
        assert not window.back_button.isVisibleTo(window) and window.breadcrumb_label.isVisibleTo(window)
    finally:
        if window.viewport_ready:
            window.plotter.close()
        window.close()
