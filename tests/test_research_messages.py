"""The messages of the Research page: what happened to the work, also while the window was closed."""
import json
import os
import shutil
import sys
import time

import pytest

pytest.importorskip("PySide6")

from test_mission_card import MARS, TOO_HEAVY, WORKING, folder, open_page, pump, qapp  # noqa: E402, F401

from orbitopt.solve.commands import QUESTION, SOLVER, solve_tour  # noqa: E402
from orbitopt.solve.launch_commands import launch_tour  # noqa: E402
from orbitopt.solve.reliability import ReliabilityRequest  # noqa: E402
from orbitopt.solve.tour import TourQuestion  # noqa: E402
from orbitopt.viz.research.messages import HISTORY_S, Level, Log  # noqa: E402
from orbitopt.viz.research.runs import Runs  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no sandbox on this platform")


def look(log, folder):  # noqa: F811
    return log.update(Runs().snapshot(folder, None).runs)


def make_old(folder, seconds):  # noqa: F811
    for path in folder.rglob("*"):
        os.utime(path, (time.time() - seconds,) * 2)


def test_each_result_is_reported_once_and_the_newest_comes_first(folder):  # noqa: F811
    log = Log()
    assert [message.text for message in look(log, folder)] == ["Route found, 4,046 m/s."]
    launch_tour(folder / "mars", WORKING)
    first = look(log, folder)
    assert [(message.level, message.step, message.text) for message in first] == [
        (Level.DONE, "Launch", "Launch: Long March 5, Wenchang."), (Level.DONE, None, "Route found, 4,046 m/s.")]
    assert look(log, folder) == first
    launch_tour(folder / "mars", TOO_HEAVY)
    newest = look(log, folder)[0]
    assert newest.level is Level.PROBLEM and newest.text.startswith("Launch: does not work. ")
    assert len(newest.text) > len("Launch: does not work. ")  # and why


def test_work_of_the_last_day_shows_at_its_own_time_and_older_work_does_not(folder):  # noqa: F811
    make_old(folder, HISTORY_S / 2)
    (message,) = look(Log(), folder)
    assert time.time() - message.time == pytest.approx(HISTORY_S / 2, abs=60)
    make_old(folder, HISTORY_S * 2)
    log = Log()
    assert look(log, folder) == ()
    launch_tour(folder / "mars", WORKING)  # something new about old work
    assert [message.step for message in look(log, folder)] == ["Launch"]


def test_a_stop_an_error_and_damage_say_what_they_are(folder):  # noqa: F811
    cut, failed, broken = folder / "cut", folder / "failed", folder / "broken"
    for directory in (cut, failed, broken):
        directory.mkdir()
        for name in (QUESTION, SOLVER):
            shutil.copy(folder / "mars" / name, directory)
    (failed / "launch.log").write_text("error: no space left\n")
    (broken / "answer.json").write_text("{")
    said = {message.directory.name: (message.level, message.text) for message in look(Log(), folder)}
    assert said["cut"] == (Level.INFO, "Stopped before it was finished.")
    assert said["failed"] == (Level.PROBLEM, "Stopped by an error. no space left")
    assert said["broken"][0] is Level.PROBLEM and said["broken"][1].startswith("Its files cannot be read.")


def test_a_result_without_all_its_parts_is_a_message_and_not_a_crash(folder):  # noqa: F811
    launch_tour(folder / "mars", WORKING)
    Runs().assess(folder / "mars", ReliabilityRequest(100, 200, 1))
    path = folder / "mars" / "reliability.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "result": None}))
    (message,) = look(Log(), folder)
    assert message.level is Level.PROBLEM and message.text.startswith("Its files cannot be read.")


def test_work_of_another_folder_is_left_out(folder, tmp_path):  # noqa: F811
    log, other = Log(), tmp_path / "other"
    look(log, folder)
    solve_tour(TourQuestion.from_dict(MARS), other / "again",
               solver="def solve(problem):\n    return [10555.726793458245, 301.93559919809223]\n")
    assert {message.directory.name for message in look(log, other.resolve())} == {"again"}
    assert {message.directory.name for message in look(log, folder)} == {"mars"}


def test_the_pane_shows_the_newest_message_opens_and_leads_to_the_step(open_page, folder, qapp):  # noqa: F811
    launch_tour(folder / "mars", WORKING)
    page = open_page(folder)
    pane = page.messages
    assert "Launch: Long March 5, Wenchang." in pane.newest.text() and not pane.list.isVisibleTo(pane)
    pane.button.click()
    assert pane.list.isVisibleTo(pane) and pane.list.topLevelItemCount() == 2
    pane.list.itemClicked.emit(pane.list.topLevelItem(0), 2)
    pump(qapp, lambda: not page._jobs)
    assert page.answer.step == "Launch" and page.tree.key == ("step", folder / "mars", "Launch")
    pane.list.itemClicked.emit(pane.list.topLevelItem(1), 2)
    pump(qapp, lambda: not page._jobs)
    assert page.answer.step == "Route"


def test_an_action_that_fails_stays_in_the_messages(open_page, folder, qapp):  # noqa: F811
    page = open_page(folder)
    page._stop()  # nothing works on it
    pump(qapp, lambda: not page._jobs)
    assert "has no process that this app started" in page.messages.newest.text()
    page.open_question()  # hides the notice above the form
    page.refresh_tasks()
    pump(qapp, lambda: not page._jobs)
    assert not page.notice.isVisibleTo(page) and "has no process" in page.messages.newest.text()
