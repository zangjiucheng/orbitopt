"""A Research task as a script and by chat: the script fills the form of its task, and only the form starts work."""
import json
import threading
from dataclasses import replace

import pytest

pytest.importorskip("PySide6")

from orbitopt import llm_env  # noqa: E402
from orbitopt.agent.providers import MockProvider  # noqa: E402
from orbitopt.solve.orbit import OrbitRequest  # noqa: E402
from orbitopt.solve.tour import TourQuestion  # noqa: E402
from orbitopt.viz.research.config import ModelCaps, RunConfig  # noqa: E402
from orbitopt.viz.research.script import Task, default_task, parse, render, system  # noqa: E402
from orbitopt.viz.workbench.chat import own_numbers  # noqa: E402
from orbitopt.viz.workbench.script import ScriptError  # noqa: E402
from test_research_page import finished, no_provider, open_page, qapp  # noqa: E402, F401

RUN = RunConfig("mine", "demo", ModelCaps(7, 9000), 12, 2, 5, 90_000, 1800)
TOUR = TourQuestion(("earth", "venus", "mars"), "2031-01-01", "2031-12-31", max_total_days=900)
ORBIT = OrbitRequest("cape-canaveral", "falcon-9", "200x300@51.6", "2031-05-20", None)


@pytest.mark.parametrize("value", [RUN, replace(RUN, model=None), TOUR, ORBIT, replace(ORBIT, payload_kg=5000.0)])
def test_a_task_reads_back_as_it_was_written(value):
    assert parse(render(Task(value))) == Task(value)


def test_a_made_up_name_is_left_out_and_made_again(tmp_path):
    task = Task.of(replace(RUN, name="demo-20310520-1200"))
    assert "name" not in render(task) and "max_minutes: 30" in render(task)
    (tmp_path / parse(render(task)).for_folder(tmp_path).name).mkdir()
    assert not (tmp_path / parse(render(task)).for_folder(tmp_path).name).exists()


@pytest.mark.parametrize("old, new, says", [
    ("programs: 12", "programs: 0", "programs: must be a whole number"),
    ("max_minutes: 30", "max_minutes: 1.5", "max_minutes: must be a whole number"),
    ("max_calls: 7", "max_calls: many", "model/max_calls: must be"),
    ("suite: demo", "suite: [demo]", "a list or fields"),
    ("programs: 12", "budget_usd: 3", "budget_usd: is not a setting"),
])
def test_an_error_names_its_line(old, new, says):
    text = render(Task(RUN)).replace(old, new)
    line = next(i for i, there in enumerate(text.splitlines(), 1) if there.strip() == new)
    with pytest.raises(ScriptError) as error:
        parse(text)
    # A value of the wrong type is only known to be somewhere in the task.
    assert error.value.errors[0][0] == (4 if "[" in new else line) and says in error.value.errors[0][1]


@pytest.mark.parametrize("text, says", [
    ("", "starts with the line"),
    ("script: orbitopt.research/1\n", "holds one of"),
    (render(Task(TOUR)) + render(Task(ORBIT)).split("\n\n")[1], "holds one of"),
    (render(Task(ORBIT)).replace("@51.6", "@5"), "inclination"),
    (render(Task(TOUR)).replace("venus", "pluto"), "pluto"),
])
def test_what_is_no_task_is_refused(text, says):
    with pytest.raises(ScriptError, match=says):
        parse(text)


def _filled(line):
    """``line`` of the prompt with a value for each placeholder."""
    for blank, value in (("[<planet>, <planet>]", "[earth, mars]"), ("<first launch day, YYYY-MM-DD>", "2031-01-01"),
                         ("<last launch day, YYYY-MM-DD>", "2031-12-31"), ("<launch site>", "cape-canaveral"),
                         ("<vehicle>", "falcon-9"), ("<lowest>x<highest>@<inclination>", "200x300@51.6"),
                         ("<YYYY-MM-DD>", "2031-05-20"), ("<kg>", "5000")):
        line = line.replace(blank, value)
    return line


def test_the_model_gets_no_example_values_to_copy():
    tasks = system().split("\n2. tour:")[1]
    fields = [line for line in tasks.splitlines() if line.startswith(("  launch_", "  orbit:", "  date:", "  payload"))]
    assert len(fields) == 5 and not any(char.isdigit() for char in "".join(fields))


def test_the_model_is_told_formats_that_work():
    text = system()
    for kind in ("method", "tour", "orbit"):
        lines = text.split(f"\n{kind}:\n")[1].splitlines()
        body = [_filled(line).split("   (")[0].split("  (")[0] for line in lines[:next(
            i for i, line in enumerate(lines) if not line.startswith("  "))]]
        assert parse("\n".join(["script: orbitopt.research/1", f"{kind}:", *body])).kind == kind


def test_dates_and_orbits_count_as_the_models_own_numbers():
    script = "launch_from: '2031-01-01'\nlaunch_to: '2032-03-04'\norbit: 200x300@51.6"
    assert own_numbers(script, "in 2031, 200 km and 51.6 degrees") == ["2032-03-04", "300"]
    assert own_numbers(script, "2031 年，到2032年3月4日，200x300，倾角 51.6 度") == []


# ------------------------------------------------------------------------------------------------- the page
@pytest.fixture
def model(monkeypatch):
    """A model that answers from ``model.answers``; ``model.seen`` are its requests."""
    class Model:
        answers, seen = [], []

    fake = Model()
    fake.answers, fake.seen = [], []

    def answer(request):
        fake.seen.append(request)
        item = fake.answers.pop(0)
        return item() if callable(item) else item

    monkeypatch.setenv("LLM_KIND", "local")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr(llm_env, "provider_from_env", lambda: MockProvider(answer))
    return fake


def reply(text, script=None):
    return json.dumps({"reply": text, "script": script})


def say(page, text):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    page.script_page.chat.edit.setPlainText(text)
    QTest.keyClick(page.script_page.chat.edit, Qt.Key_Return)


def test_chat_fills_the_form_and_starts_nothing(open_page, tmp_path, finished, model):  # noqa: F811
    import shutil

    shutil.copytree(finished, tmp_path / "earlier")
    page, started = open_page(tmp_path), []
    page.card.start_requested.disconnect()
    page.card.start_requested.connect(started.append)
    page.chat_action.trigger()
    script = page.script_page
    assert page.stack.currentWidget() is script and script.script.script == default_task()
    changed = render(replace(default_task(), value=replace(RUN, name="demo")))
    model.answers = [reply("Twelve programs.", changed)]
    say(page, "demo, 12 programs, 30 min, 7 calls")
    page.pump(lambda: len(script.chat.transcript()) == 2)
    asked = model.seen[0].messages[1].content
    assert "earlier (finished): method run, suite demo" in asked and "to begin" in asked
    assert "itself: 2, 5, 90000, 9000." in script.chat.view.toPlainText()
    assert not list(tmp_path.glob("demo-*")) and script.script.pending

    script.review_button.click()
    assert page.stack.currentWidget().isAncestorOf(page.card) and not page.notice.isVisibleTo(page)
    shown = page.card.config()
    assert replace(shown, name="mine") == RUN and shown.name.startswith("demo-") and not started
    page.card.chat_button.click()
    assert script.script.edit.toPlainText() == changed and len(script.chat.transcript()) == 2


def test_the_form_says_what_it_cannot_hold(open_page, tmp_path):  # noqa: F811
    page = open_page(tmp_path)
    page.open_script(RUN)  # no provider is configured, so the form has no model to choose
    page.script_page.review_button.click()
    assert "model" in page.notice.text() and page.notice.isVisibleTo(page)


@pytest.mark.parametrize("value, card", [(TOUR, "solve_card"), (ORBIT, "orbit_card")])
def test_each_task_has_its_form(open_page, tmp_path, value, card):  # noqa: F811
    page = open_page(tmp_path)
    page.open_script(value)
    page.script_page.review_button.click()
    assert page.stack.currentWidget().isAncestorOf(getattr(page, card)) and not page.notice.isVisibleTo(page)


def test_a_wrong_script_cannot_be_reviewed(open_page, tmp_path):  # noqa: F811
    page = open_page(tmp_path)
    page.open_script(RUN)
    page.script_page.script.edit.setPlainText("script: orbitopt.research/1\n")
    assert not page.script_page.review_button.isEnabled()


def test_caps_that_are_too_low_show_before_the_form(open_page, tmp_path):  # noqa: F811
    page = open_page(tmp_path)
    page.open_script(replace(default_task().value, runs=10, max_seconds=60))
    assert "too low to begin" in page.script_page.problem.text()
    page.open_script(TOUR)
    assert not page.script_page.problem.isVisibleTo(page)


def test_a_number_from_an_earlier_result_is_listed(open_page, tmp_path, model):  # noqa: F811
    page = open_page(tmp_path)
    page.script_page._results = lambda task: "earlier: 200x200 km, 51.6 degrees"
    page.chat_action.trigger()
    model.answers = [reply("An orbit.", render(Task(ORBIT)))]
    say(page, "falcon 9 to 200x300 km on 2031-05-20")
    page.pump(lambda: len(page.script_page.chat.transcript()) == 2)
    assert "chose or worked out itself: 51.6." in page.script_page.chat.view.toPlainText()


def test_a_cap_that_may_not_reach_the_last_program_shows_and_does_not_block(open_page, tmp_path):  # noqa: F811
    page = open_page(tmp_path)
    config = replace(default_task().value, programs=100, max_seconds=21_600)
    page.open_script(config)
    problem = page.script_page.problem
    assert "about 55 of the 100 programs" in problem.text() and problem.isVisibleTo(page)
    page.script_page.review_button.click()
    assert page.card.warning.text() == problem.text() and page.card.start_button.isEnabled()
    page.open_script(replace(config, max_evaluations=90_000_000))
    assert not problem.isVisibleTo(page)


def test_without_a_model_the_script_still_works(open_page, tmp_path):  # noqa: F811
    page = open_page(tmp_path)
    page.chat_action.trigger()
    chat = page.script_page.chat
    assert not chat.edit.isEnabled() and "LLM_MODEL" in chat.note.text()
    assert page.script_page.review_button.isEnabled()


def test_a_failure_is_shown_and_a_late_answer_is_dropped(open_page, tmp_path, model):  # noqa: F811
    page = open_page(tmp_path)
    page.chat_action.trigger()
    script, go = page.script_page, threading.Event()

    def late():
        go.wait(10)
        return reply("Late.", render(Task(RUN)))

    model.answers = [late, "not JSON"]
    say(page, "one")
    assert not script.review_button.isEnabled() and script.script.edit.isReadOnly()
    page.open_script(TOUR)
    go.set()
    say(page, "two")
    page.pump(lambda: "No answer." in script.chat.view.toPlainText())
    assert "Late." not in script.chat.view.toPlainText() and script.script.script == Task(TOUR)


def test_a_finished_run_can_be_run_again(open_page, tmp_path, finished):  # noqa: F811
    import shutil

    shutil.copytree(finished, tmp_path / "earlier")
    page = open_page(tmp_path)
    page.detail.change_button.click()
    config = page.card.config()
    assert (config.suite, config.programs, config.runs, config.seed) == ("demo", 6, 1, 4)
    assert config.name.startswith("demo-") and page.card.start_button.isEnabled()
