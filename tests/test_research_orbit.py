"""The launch to orbit on the Research page: the form, the search while it runs, the result and the ways out of it."""
import json

import pytest

pytest.importorskip("PySide6")
for package in ("pygmo", "astropy", "tudatpy"):
    pytest.importorskip(package)

from test_mission_card import open_page, pump, qapp  # noqa: E402,F401
from test_solve_orbit import REACHED, pytestmark, solver  # noqa: E402,F401

from orbitopt.solve.orbit import OrbitRequest, launch_to_orbit, prepare  # noqa: E402
from orbitopt.viz.research.runs import State  # noqa: E402

ASKED = OrbitRequest(*REACHED, 1500.0)


def test_the_form_gives_back_the_request_and_says_what_is_wrong(open_page, tmp_path):
    page = open_page(tmp_path)
    page.orbit_action.trigger()
    card = page.orbit_card
    assert page.stack.currentWidget() is page._orbit_card_page and card.launch_button.isEnabled()
    page.open_orbit(ASKED)
    assert card.request() == ASKED and "28.6° to 59.8°" in card.reach.text()
    card.inclination.setValue(5)
    assert "cannot reach this inclination" in card.warning.text() and not card.launch_button.isEnabled()
    card.inclination.setValue(31.9)
    card.payload.setValue(0)
    assert card.request().payload_kg is None
    card.vehicle.setCurrentIndex(card.vehicle.findData("starship"))
    assert "first Starship" in card.about.text() and card.launch_button.isEnabled()
    card.low.setValue(500)
    assert "above the highest" in card.warning.text()


def test_a_flown_launch_shows_its_checks_and_opens(open_page, solver, tmp_path):
    folder = tmp_path / ASKED.folder_name
    found = launch_to_orbit(*REACHED, folder, payload_kg=1500.0, generations=1)
    page, scenes, flights, records = open_page(tmp_path), [], [], []
    page.scene_requested.connect(lambda path, label: scenes.append(path))
    page.flight_requested.connect(lambda path, label: flights.append(path))
    page.record_requested.connect(lambda *record: records.append(record))
    assert page.stack.currentWidget() is page._orbit_page and len(page.tree.keys("entry")) == 1  # not its ascent
    detail = page.orbit
    assert "passed every check" in detail.verdict.text() and detail.table.rowCount() == len(found["gates"])
    detail.scene_button.click()
    detail.flight_button.click()
    assert (scenes, flights) == ([found["scene"]], [found["run"]]) and not records
    detail.change_button.click()
    assert page.orbit_card.request() == ASKED and page.orbit_card.launch_button.text() == "Show the result"


def test_a_launch_that_misses_says_why(open_page, solver, tmp_path):
    solver("synthetic_out")
    launch_to_orbit(*REACHED, tmp_path / "o", payload_kg=1500.0, generations=1)
    detail = open_page(tmp_path).orbit
    assert "Highest altitude is" in detail.verdict.text() and not detail.scene_button.isVisibleTo(detail)
    assert detail.flight_button.isVisibleTo(detail)


def test_it_is_started_watched_stopped_and_flown_again(open_page, solver, qapp, monkeypatch, tmp_path):
    slow = tmp_path / "slow"
    slow.write_text(f"#!/bin/sh\ncase \"$*\" in *run*) sleep 0.5;; esac\nexec '{solver('flown_out')}' \"$@\"\n")
    slow.chmod(0o755)
    monkeypatch.setenv("ORBITOPT_OPENTSIOLKOVSKY", str(slow))
    page = open_page(tmp_path / "runs")
    page.open_orbit(ASKED)
    page.orbit_card.launch_button.click()
    detail = page.orbit
    pump(qapp, lambda: "of 2,928" in detail.said.text() and detail.stop_button.isEnabled(), 90)
    folder = (tmp_path / "runs" / ASKED.folder_name).resolve()
    first = json.loads((folder / "launch.json").read_text())["pid"]
    detail.stop_button.click()
    pump(qapp, lambda: detail.resume_button.isVisibleTo(detail), 60)
    assert page._snapshot.selected.state is State.INTERRUPTED and not (folder / "result.json").exists()
    detail.resume_button.click()
    pump(qapp, lambda: detail.stop_button.isVisibleTo(detail) and detail.stop_button.isEnabled(), 90)
    assert json.loads((folder / "launch.json").read_text())["pid"] != first
    detail.stop_button.click()
    pump(qapp, lambda: detail.resume_button.isVisibleTo(detail), 60)


def test_a_damaged_launch_does_not_stop_the_page(open_page, tmp_path):
    prepare(ASKED, tmp_path / "good")
    prepare(ASKED, tmp_path / "bad")
    prepare(ASKED, tmp_path / "half")
    (tmp_path / "bad" / "orbit.json").write_text("{")
    (tmp_path / "half" / "result.json").write_text('{"works": true}')
    page = open_page(tmp_path)
    assert {entry.directory.name: entry.state for entry in page._snapshot.runs} == {
        "good": State.INTERRUPTED, "bad": State.DAMAGED, "half": State.DAMAGED}
