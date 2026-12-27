"""Editing the proposed route must never start a search."""
import pytest

pytest.importorskip("PySide6")

import test_research_page as research
from PySide6.QtCore import QDate

no_provider = research.no_provider
open_research = research.open_page
qapp = research.qapp


def test_direct_and_restore_preserve_sparse_slots_and_limits(open_research, tmp_path):
    card = open_research(tmp_path).solve_card
    requests = []
    card.solve_requested.connect(requests.append)
    card.flybys[1].setCurrentIndex(0)
    card.flybys[4].setCurrentIndex(card.flybys[4].findData("earth"))
    card._legs[0][1].setValue(71)
    card._legs[1][3].setValue(575)
    before = card.question()
    slots = [box.currentIndex() for box in card.flybys]
    stops = card.preview.stops
    assert [s.text().lower() for s in stops if s.isVisible()] == list(before.planets)
    assert stops[3].accessibleName() == "Change flyby 2: Earth"
    card.direct_button.click()
    assert card.question().planets == ("earth", "jupiter")
    assert [s.text() for s in stops if s.isVisible()] == ["Earth", "Jupiter"]
    card.effort.setCurrentIndex(card.effort.findData("thorough"))
    card.direct_button.click()
    assert card.question().effort == "thorough"
    assert card.question().leg_days == before.leg_days
    assert card.question().flyby_altitude_km == before.flyby_altitude_km
    assert [box.currentIndex() for box in card.flybys] == slots
    assert not requests


def test_changing_target_discards_previous_route_and_errors_clear(open_research, tmp_path):
    card = open_research(tmp_path).solve_card
    card.direct_button.click()
    card.target.setCurrentIndex(card.target.findData("mars"))
    assert card.preview.stops[-1].text() == "Mars"
    assert not card.direct_button.isVisible()
    card.launch_to.setDate(QDate(1990, 1, 1))
    assert card.launch_to.property("invalid") and not card.solve_button.isEnabled()
    card.launch_to.setDate(card.launch_from.date().addDays(60))
    assert not card.launch_to.property("invalid") and card.solve_button.isEnabled()


def test_click_repeated_encounter_edits_only_its_slot(open_research, tmp_path, monkeypatch):
    card = open_research(tmp_path).solve_card
    opened = []
    for index, box in enumerate(card.flybys):
        monkeypatch.setattr(box, "showPopup", lambda i=index: opened.append(i))
    card.preview.stops[3].click()
    assert opened == [2]


def test_append_after_gap_and_restore_at_capacity(open_research, tmp_path):
    card = open_research(tmp_path).solve_card
    card.flybys[0].setCurrentIndex(0)
    assert not card.flybys[0].isVisible()
    mars = next(a for a in card.add_flyby.menu().actions() if a.data() == "mars")
    mars.trigger()
    assert card.question().planets == ("earth", "earth", "earth", "mars", "jupiter")
    for _ in range(3):
        mars.trigger()
    assert not card.add_flyby.isVisible()
    full = card.question()
    card.direct_button.click()
    assert card.direct_note.isVisible() and card.add_flyby.isVisible()
    assert not any(box.isVisible() for box in card.flybys)
    card.direct_button.click()
    assert card.question() == full and not card.direct_note.isVisible()


def test_leg_errors_and_zero_altitude_survive_edits(open_research, tmp_path):
    card = open_research(tmp_path).solve_card
    first = card._legs[0][3]
    first.setValue(0)
    card.target.setCurrentIndex(card.target.findData("mars"))
    assert card.question().flyby_altitude_km[0] == 0
    _, low, high, altitude = card._legs[1]
    original = low.value()
    low.setValue(high.value() + 1)
    altitude.setValue(altitude.maximum())
    assert low.property("invalid") and high.property("invalid") and altitude.property("invalid")
    assert not first.property("invalid") and not card.solve_button.isEnabled()
    low.setValue(original)
    altitude.setValue(500)
    assert not any(box.property("invalid") for box in (low, high, altitude))
    assert card.solve_button.isEnabled()
