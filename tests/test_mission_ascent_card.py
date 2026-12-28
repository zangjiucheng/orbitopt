"""The Ascent step of the mission card: start, watch, stop, the result, and the way to Runs and back."""
import json
import subprocess

import pytest

pytest.importorskip("PySide6")

from test_mission_card import open_page, pick_step, pump, qapp  # noqa: E402,F401
from test_solve_ascent import CAPE, answer, copy, flown, launch_of, planned, pytestmark, solver  # noqa: E402,F401

from orbitopt.solve.ascent_commands import ascent_folder, read_flown_launches  # noqa: E402
from orbitopt.solve.commands import read  # noqa: E402
from orbitopt.solve.launch import LaunchRequest  # noqa: E402
from orbitopt.solve.launch_commands import launch_tour  # noqa: E402
from orbitopt.viz.research.mission import ascent_progress, mission_scene, mission_steps  # noqa: E402


def step(directory):
    found = read_flown_launches(directory)["launches"]
    return next(step for step in mission_steps(read(directory), found) if step.name == "Ascent"), found


def test_the_step_says_how_far_the_ascent_is(copy, flown):
    now, found = step(copy)
    assert now.state == "flown, 185 × 185 km"
    assert mission_scene(read(copy), found) == found[0]["ascent"]["record"]["scene"] == str(
        ascent_folder(copy, flown["name"]) / "scene.json")
    (ascent_folder(copy, flown["name"]) / "scene.json").write_text("{}")
    now, found = step(copy)
    assert now.state == "not flown yet" and mission_scene(read(copy), found) == found[0]["scene"]


def test_the_time_left_comes_from_the_search_itself():
    assert ascent_progress(None, 0.0)[:2] == (0, 0)
    done, total, said = ascent_progress({"step": "searching", "done": 1000, "total": 3000, "started": 0.0}, 120.0)
    assert (done, total) == (1000, 3000) and "About 5 min left" in said  # four minutes of search, one of refinement


def test_the_result_is_shown_and_opens_in_runs(open_page, copy, flown, qapp):
    page, scenes, flights = open_page(copy.parent), [], []
    page.scene_requested.connect(lambda path, label: scenes.append(path))
    page.flight_requested.connect(lambda path, label: flights.append((path, label)))
    card = page.answer
    pick_step(page, "Ascent")
    panel = card.ascent
    assert panel.isVisibleTo(card) and not card.body.isVisibleTo(card) and not panel.offer.isVisibleTo(card)
    assert "passed every check" in panel.verdict.text() and panel.changes_table.rowCount() == 12
    assert panel.gates_table.rowCount() == 8 and "by the table" in panel.book_labels[3][1].text()
    assert "not SpaceX data" in panel.match.text() and "burn is instant" in panel.not_modelled.text()
    panel.scene_button.click()
    panel.flight_button.click()
    folder = ascent_folder(copy, flown["name"]).resolve()
    assert scenes == [str(folder / "scene.json")]
    assert flights == [(str(folder / "ascent"), "Falcon 9 expendable class from Cape Canaveral, "
                        "Earth to Mars 2034, 1 flyby")]


def test_an_ascent_is_started_watched_and_stopped(open_page, planned, solver, qapp, monkeypatch, tmp_path):
    slow = tmp_path / "slow"
    slow.write_text(f"#!/bin/sh\ncase \"$*\" in *run*) sleep 0.5;; esac\nexec '{solver('flown_out')}' \"$@\"\n")
    slow.chmod(0o755)
    monkeypatch.setenv("ORBITOPT_OPENTSIOLKOVSKY", str(slow))
    page = open_page(planned.parent)
    panel = page.answer.ascent
    pick_step(page, "Ascent")
    assert "not SpaceX data" in panel.about.text() and "minutes" in panel.time_note.text()
    panel.fly_button.click()
    assert not panel.fly_button.isEnabled()
    pump(qapp, lambda: panel.stop_button.isVisibleTo(page.answer) and "of 2,928" in panel.progress.text(), 90)
    assert page.tree.state("step", page._selected, "Ascent") == "flying now" and panel.bar.maximum() == 2928
    launched = ascent_folder(planned, launch_of(planned)["name"]) / "launch.json"
    group = str(json.loads(launched.read_text())["pid"])
    panel.stop_button.click()
    pump(qapp, lambda: panel.fly_button.isVisibleTo(page.answer), 60)
    listed = subprocess.run(["ps", "-A", "-o", "pgid=,stat="], capture_output=True, text=True, check=True).stdout
    assert [row for row in listed.splitlines() if row.split()[0] == group and "Z" not in row] == []
    assert page.tree.state("step", page._selected, "Ascent") == "not flown yet"
    assert not panel.result.isVisibleTo(page.answer)


def test_what_cannot_be_flown_is_said(open_page, planned, qapp, monkeypatch, tmp_path):
    launch_tour(planned, LaunchRequest("cape-canaveral", "falcon-heavy", 1500))
    page = open_page(planned.parent)
    page.open_ascent(planned)
    pump(qapp, lambda: page.answer.step == "Ascent")
    panel = page.answer.ascent
    assert "no ascent model of Falcon Heavy" in panel.about.text() and not panel.fly_button.isVisibleTo(page.answer)
    launch_tour(planned, CAPE)
    monkeypatch.setenv("ORBITOPT_OPENTSIOLKOVSKY", str(tmp_path / "nowhere"))
    page.open_ascent(planned)
    pump(qapp, lambda: panel.fly_button.isVisibleTo(page.answer))
    panel.fly_button.click()
    pump(qapp, lambda: page.notice.isVisibleTo(page))
    assert "OpenTsiolkovsky is missing" in page.notice.text() and panel.fly_button.isEnabled()


def test_the_app_opens_the_flight_in_runs_and_leads_back(qapp, copy, flown, tmp_path, monkeypatch):
    pytest.importorskip("pyvistaqt")
    import PySide6.QtCore
    from PySide6.QtCore import QSettings

    from orbitopt.viz.app import MissionControlWindow
    from orbitopt.viz.workspace_nav import RUNS

    class Settings(QSettings):
        def __init__(self, *_args, **_kwargs):
            super().__init__(str(tmp_path / "settings.ini"), QSettings.IniFormat)

    monkeypatch.setattr(PySide6.QtCore, "QSettings", Settings)
    monkeypatch.setenv("ORBITOPT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    window = MissionControlWindow()
    window.show()
    try:
        page = window.research_page
        page.set_folder(copy.parent)
        pump(qapp, lambda: page.answer._answer is not None and not page._jobs)
        page.answer.open_step("Ascent")
        page.answer.ascent.flight_button.click()
        pump(qapp, lambda: not window._loading and window.right_tabs.indexOf(window.flight_panel) >= 0, 90)
        assert window._current_workspace() == RUNS and window.back_button.isVisibleTo(window)
        window.back_button.click()
        assert window._is_home() and page.answer.step == "Ascent"
        page.answer.ascent.scene_button.click()
        pump(qapp, lambda: not window._loading and window.state.frame_body_id == "earth", 90)
        assert window.back_button.isVisibleTo(window)
    finally:
        if window.viewport_ready:
            window.plotter.close()
        window.close()
