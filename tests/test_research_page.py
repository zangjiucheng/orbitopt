"""The Research page as a person sees it, offscreen, on runs that are already on disk."""
import json
import shutil
import sys
import time

import pytest

pytest.importorskip("PySide6")

from orbitopt.evolve import commands  # noqa: E402
from orbitopt.evolve.loop import Caps, Settings  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no sandbox on this platform")


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def no_provider(monkeypatch):
    for name in ("LLM_KIND", "LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY", "LLM_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    directory = tmp_path_factory.mktemp("made") / "finished"
    # With this seed the best program is not the baseline.
    commands.run(directory, "demo", Settings(Caps(6, 100_000, 900.0), seed=4, runs=1))
    return directory


@pytest.fixture
def open_page(qapp):
    from orbitopt.viz.research.page import ResearchPage

    pages = []

    def pump(condition, timeout=20.0):
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline
            qapp.processEvents()
            time.sleep(0.01)

    def open_(folder):
        page = ResearchPage(folder)
        page.pump = pump
        pages.append(page)
        page.resize(1280, 700)
        page.show()
        pump(lambda: page.stack.currentWidget() is not page.waiting)
        return page

    yield open_
    for page in pages:
        page.shutdown()
        page.close()


def shown_text(widget):
    from PySide6.QtWidgets import QLabel

    return "\n".join(label.text() for label in widget.findChildren(QLabel) if label.isVisibleTo(widget))


def with_holdout(finished, folder, best_scores_higher):
    """A copy of the run in which the best program's held-out runs all score 1 or all score 0."""
    directory = folder / "run"
    shutil.copytree(finished, directory)
    best = commands.report(finished)["best"]["program"]
    path = directory / "holdout.json"
    holdout = json.loads(path.read_text())
    for entry in holdout["programs"]:
        for run in entry["runs"]:
            run["quality"] = 0.5 if entry["index"] == 0 else float(best_scores_higher and entry["index"] == best)
    path.write_text(json.dumps(holdout))
    return directory


@pytest.mark.parametrize("carries_over", [True, False])
def test_a_finished_run_is_judged_by_its_held_out_result(open_page, tmp_path, finished, carries_over):
    with_holdout(finished, tmp_path, carries_over)
    detail = open_page(tmp_path).detail
    assert detail.scores["holdout", "baseline"].text() == "0.5000"
    assert detail.scores["holdout", "best"].text() == ("1.0000" if carries_over else "0.0000")
    assert detail.scores["training", "gain"].text().startswith("+")
    assert ("also beats the baseline on the held-out" in detail.verdict.text()) is carries_over
    assert ("does not beat the baseline on the held-out" in detail.verdict.text()) is not carries_over


def test_without_a_held_out_result_the_page_says_so(open_page, tmp_path, finished):
    shutil.copytree(finished, tmp_path / "cut")
    (tmp_path / "cut" / "holdout.json").unlink()
    detail = open_page(tmp_path).detail
    assert detail.scores["holdout", "best"].text() == "not yet"
    assert "No held-out result yet" in detail.verdict.text() and "not proof" in detail.verdict.text()
    assert detail.resume_button.isVisibleTo(detail) and not detail.stop_button.isVisibleTo(detail)


def test_a_damaged_run_shows_its_error_and_no_numbers(open_page, tmp_path, finished):
    shutil.copytree(finished, tmp_path / "broken")
    (tmp_path / "broken" / "programs.jsonl").write_text("{}\n")
    detail = open_page(tmp_path).detail
    assert "cannot be read" in detail.error.text() and not detail.body.isVisibleTo(detail)


def test_a_report_without_the_newer_or_older_keys_still_shows(open_page, tmp_path, finished, monkeypatch):
    from orbitopt.viz.research import runs

    whole = commands.report(finished)
    few = {key: whole[key] for key in ("finished", "baseline", "best")} | {"something_new": {"a": 1}}
    monkeypatch.setattr(runs, "read_report", lambda _directory: few)
    shutil.copytree(finished, tmp_path / "run")
    detail = open_page(tmp_path).detail
    assert detail.scores["training", "best"].text() == f"{whole['best']['training']:.4f}"


def test_the_new_run_card_works_without_a_model(open_page, tmp_path):
    page = open_page(tmp_path / "none")
    page.method_action.trigger()
    card = page.card
    assert page.stack.currentWidget().isAncestorOf(card)
    assert card.proposer.count() == 1 and "No model provider is configured" in card.proposer_note.text()
    assert "No model calls" in card.worst_case.text() and card.start_button.isEnabled()
    card.max_evaluations.setValue(10)
    assert "too low to begin" in card.warning.text() and not card.start_button.isEnabled()
    assert not (tmp_path / "none").exists()


def test_a_model_run_starts_only_after_a_confirmation_with_its_caps(open_page, tmp_path, monkeypatch):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    for name, value in (("LLM_KIND", "deepseek"), ("LLM_MODEL", "fake-model"), ("LLM_API_KEY", "sk-secret")):
        monkeypatch.setenv(name, value)
    page = open_page(tmp_path)
    page.open_card()
    card, started, asked = page.card, [], []
    card.start_requested.disconnect()
    card.start_requested.connect(started.append)
    card.proposer.setCurrentIndex(1)
    card.max_calls.setValue(17)
    card.max_tokens.setValue(12_345)
    assert "17 model calls and 12,345 model tokens" in card.worst_case.text()
    assert "API key: configured" in card.proposer_note.text() and "sk-secret" not in shown_text(page)

    def answer(role):
        def press():
            box = QApplication.activeModalWidget()
            asked.append(box.informativeText())
            next(b for b in box.buttons() if box.buttonRole(b) == role).click()
        QTimer.singleShot(0, press)
        card.start_button.click()

    answer(QMessageBox.RejectRole)
    assert started == [] and "17 model calls and 12,345 model tokens" in asked[0]
    answer(QMessageBox.AcceptRole)
    assert [config.model.max_calls for config in started] == [17]

    monkeypatch.delenv("LLM_API_KEY")
    page.open_card()
    card.proposer.setCurrentIndex(1)
    assert not card.start_button.isEnabled() and "needs an API key" in card.warning.text()


def test_start_stop_and_resume_from_the_page(open_page, tmp_path):
    from orbitopt.viz.research.config import RunConfig
    from orbitopt.viz.research.runs import State

    page = open_page(tmp_path)

    def state():
        return page._snapshot.selected and page._snapshot.selected.state

    page.open_card(RunConfig("mine", "demo", programs=100_000, runs=1))   # what a chat would hand over
    assert not (tmp_path / "mine").exists()
    page.card.start_button.click()
    try:
        page.pump(lambda: state() is State.RUNNING and page.detail.body.isVisibleTo(page.detail))
        page.detail.stop_button.click()
        page.pump(lambda: state() is State.INTERRUPTED)
        page.detail.resume_button.click()
        page.pump(lambda: state() is State.RUNNING)
    finally:
        page.pump(lambda: page._jobs == 0)
        if page._runs.read(tmp_path.resolve() / "mine").can_stop:
            page._runs.stop(tmp_path.resolve() / "mine")


# --- answers ----------------------------------------------------------------------------------------------------

MIDDLE = "def solve(problem):\n    return [(a + b) / 2 for a, b in zip(problem.lower, problem.upper)]\n"


def answered(folder, solver=MIDDLE, **change):
    from orbitopt.solve.commands import solve_tour
    from orbitopt.solve.tour import TourQuestion

    question = TourQuestion.from_dict({"planets": ["earth", "mars"], "launch_from": "2028-10-01",
                                       "launch_to": "2029-03-01", "effort": "quick", **change})
    return question, solve_tour(question, folder / "answer", solver=solver)


def test_an_empty_folder_offers_a_question_and_the_way_to_the_other_card(open_page, tmp_path):
    from orbitopt.viz.research.solve_card import example

    page = open_page(tmp_path / "none")
    assert page.stack.currentWidget().isAncestorOf(page.solve_card)
    assert page.solve_card.question() == example() and page.solve_card.solve_button.isEnabled()
    assert [action.text() for action in page.new_button.menu().actions()] == [
        "Solve a tour\tminutes, free", "Launch to orbit\tminutes, free",
        "Improve the method\thours, may use a model", "", "Set up by chat\tasks your model"]
    assert not (tmp_path / "none").exists()


def test_a_question_goes_through_the_card_unchanged(open_page, tmp_path):
    from orbitopt.solve.tour import TourQuestion

    question = TourQuestion(("earth", "venus", "venus", "earth", "jupiter", "saturn"), "1997-04-07", "1999-12-31",
                            leg_days=((30, 400), (100, 470), (30, 400), (400, 2000), (1000, 6000)),
                            max_total_days=7000, flyby_altitude_km=(300, 310, 420, 600_000),
                            arrival_orbit_km=(48_000, 10_000_000), effort="thorough")
    page = open_page(tmp_path)
    page.open_question(question)
    assert page.solve_card.question() == question


def test_changing_a_planet_keeps_the_limits_of_the_legs_that_stay(open_page, tmp_path):
    from orbitopt.solve.tour import TourQuestion, default_leg_days

    page = open_page(tmp_path)
    card = page.solve_card
    page.open_question(TourQuestion(("earth", "venus", "earth", "jupiter"), "2030-01-01", "2031-01-01",
                                    leg_days=((50, 200), (60, 300), (500, 900)), flyby_altitude_km=(350, 450)))
    card.target.setCurrentIndex(card.target.findData("mars"))
    asked = card.question()
    assert asked.leg_days[:2] == ((50, 200), (60, 300)) and asked.flyby_altitude_km == (350, 450)
    assert asked.leg_days[2] == tuple(map(round, default_leg_days("earth", "mars")))
    assert asked.arrival_orbit_km == TourQuestion(("earth", "mars"), "2030-01-01", "2031-01-01").arrival_orbit_km


def test_a_question_that_cannot_be_asked_says_why_and_cannot_be_started(open_page, tmp_path):
    from PySide6.QtCore import QDate

    card = open_page(tmp_path).solve_card
    card.launch_to.setDate(QDate(1990, 1, 1))
    assert "Last launch day" in card.warning.text() and not card.solve_button.isEnabled()
    card.launch_to.setDate(card.launch_from.date().addDays(30))
    assert not card.warning.isVisibleTo(card) and card.solve_button.isEnabled()
    card._legs[0][1].setValue(5000)
    assert "Leg times: leg 1 (earth to venus)" in card.warning.text() and card.limits.isVisibleTo(card)


def test_answers_and_runs_share_the_list_and_a_finished_answer_opens_in_3d(open_page, tmp_path, finished):
    _, record = answered(tmp_path)
    shutil.copytree(finished, tmp_path / "run")
    page = open_page(tmp_path)
    assert {key[1].name for key in page.tree.keys("entry")} == {"answer", "run"}
    page.tree.pick("entry", tmp_path.resolve() / "answer")
    page.pump(lambda: page.stack.currentWidget().isAncestorOf(page.answer))
    detail, route = page.answer, record["answer"]["route"]
    assert detail.numbers["Total delta-v"].text() == f"{route['total_dv_m_s']:,.0f} m/s"
    assert detail.events.rowCount() == 2 and "Passed" in detail.flight_verdict.text()
    assert "Every burn is instant" in detail.not_modelled.text()
    assert not detail.stop_button.isVisibleTo(detail) and not detail.resume_button.isVisibleTo(detail)
    opened = []
    page.scene_requested.connect(lambda path, label: opened.append((path, label)))
    detail.scene_button.click()
    assert opened == [(record["scene"], "Earth to Mars 2028, direct")]
    detail.change_button.click()
    assert page.stack.currentWidget().isAncestorOf(page.solve_card)
    assert page.solve_card.question().to_dict() == record["question"]


def test_without_a_route_there_is_no_3d_button_and_a_hint(open_page, tmp_path):
    answered(tmp_path, planets=["earth", "venus", "mars"], launch_from="2030-01-01", launch_to="2030-01-01")
    detail = open_page(tmp_path).answer
    assert "None of the 8 searches" in detail.nothing.text() and "longer launch window" in detail.nothing.text()
    assert not detail.body.isVisibleTo(detail) and not detail.scene_button.isVisibleTo(detail)


def test_solve_stop_and_go_on_from_the_page(open_page, tmp_path):
    from orbitopt.viz.research.runs import State

    page = open_page(tmp_path)
    card = page.solve_card
    card.effort.setCurrentIndex(card.effort.findData("thorough"))
    card.solve_button.click()

    def selected():
        return page._snapshot.selected

    try:
        page.pump(lambda: selected() and selected().state is State.RUNNING and selected().record["seeds"], 60)
        assert "of 192 searches done" in page.answer.progress_text.text()
        page.answer.stop_button.click()
        page.pump(lambda: selected().state is State.INTERRUPTED)
        kept = len(selected().record["seeds"])
        page.answer.resume_button.click()
        page.pump(lambda: selected().state is State.RUNNING and len(selected().record["seeds"]) > kept, 60)
    finally:
        page.pump(lambda: page._jobs == 0)
        directory = selected().directory
        if page._runs.read(directory).can_stop:
            page._runs.stop(directory)


# --- the tree -----------------------------------------------------------------------------------------------------

def test_a_resource_shows_what_it_is_and_fills_the_launch_form(open_page, tmp_path):
    page, opened, beside = open_page(tmp_path), [], []
    page.mission_requested.connect(opened.append)
    page.vehicle_requested.connect(beside.append)
    page.tree.pick("rocket", "starship_class_public_estimate")
    resource = page.resource
    assert page.stack.currentWidget() is resource and resource.vehicle.view.name == "starship-class-public-estimate"
    resource.flown_button.click()
    assert beside == ["starship_class_public_estimate"]
    resource.main_button.click()
    assert page.stack.currentWidget() is page._orbit_card_page and page.tree.key is None
    assert page.orbit_card.request().vehicle == "starship"

    page.tree.pick("site", "vandenberg")
    assert resource.site.isVisibleTo(resource) and not resource.vehicle.isVisibleTo(resource)
    resource.main_button.click()
    asked = page.orbit_card.request()
    assert (asked.vehicle, asked.site) == ("starship", "vandenberg")  # the rest of the form stays

    page.tree.pick("rocket", "synthetic_two_stage_rtls")
    assert not resource.main_button.isVisibleTo(resource)  # the form does not offer it
    title = page.tree.keys("scene")[0][1]
    page.tree.pick("scene", title)
    resource.main_button.click()
    assert opened == [title]


def test_a_refresh_keeps_the_node_and_the_folds(open_page, tmp_path):
    answered(tmp_path)
    page, entry = open_page(tmp_path), ("entry", tmp_path.resolve() / "answer")
    tree = page.tree
    assert tree.key == entry and tree._items[entry].isExpanded()
    tree.pick("step", entry[1], "Arrival")
    assert page.answer.step == "Arrival" and page.answer.arrival.isVisibleTo(page.answer)
    tree._items[("Rockets",)].setExpanded(True)
    answered(tmp_path / "more")
    page._submit()
    page.pump(lambda: len(tree.keys("entry")) == 2)
    assert tree.key == ("step", entry[1], "Arrival") and page.answer.step == "Arrival"
    assert tree._items[("Rockets",)].isExpanded()
    tree.pick(*entry)
    assert page.answer.step == "Route" and tree.key == entry


def test_a_click_picks_a_node_once_and_again_after_a_form(open_page, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    answered(tmp_path)
    page, entry, picked = open_page(tmp_path), ("entry", tmp_path.resolve() / "answer"), []
    tree = page.tree
    tree.picked.connect(picked.append)

    def click(key):
        tree.scrollToItem(tree._items[key])
        QTest.mouseClick(tree.viewport(), Qt.LeftButton, pos=tree.visualItemRect(tree._items[key]).center())

    step = ("step", entry[1], "Launch")
    click(step)
    assert picked == [step]
    click(step)
    assert picked == [step] * 2
    page.solve_action.trigger()
    click(step)
    page.pump(lambda: page.stack.currentWidget() is page._answer_page)
    assert picked == [step] * 3 and page.answer.step == "Launch"
