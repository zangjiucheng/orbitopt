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
