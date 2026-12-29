"""The Research page without its widgets: the run configuration, reading run directories, and the run's process."""
import json
import os
import shutil
import subprocess
import sys
import time

import pytest

from orbitopt.evolve import commands
from orbitopt.evolve.database import RunError
from orbitopt.evolve.loop import Caps, Settings
from orbitopt.viz.research.config import ConfigError, ModelCaps, RunConfig, configured_provider, new_name
from orbitopt.viz.research.runs import Runs, State

pytestmark = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no sandbox on this platform")


# --- the configuration ------------------------------------------------------------------------------------------

def test_plain_json_makes_a_configuration_with_model_caps():
    config = RunConfig.from_dict(json.loads('{"name": "a", "suite": "demo", "programs": 7,'
                                            ' "model": {"max_calls": 5, "max_tokens": 900}}'))
    assert config == RunConfig("a", "demo", ModelCaps(5, 900), programs=7)


def test_a_bad_configuration_names_every_bad_field():
    with pytest.raises(ConfigError) as caught:
        RunConfig("../elsewhere", "no-such-suite", programs=0, runs=2.5, max_seconds=True)
    assert set(caught.value.problems) == {"name", "suite", "programs", "runs", "max_seconds"}
    with pytest.raises(ConfigError) as caught:
        RunConfig.from_dict({"suite": "demo", "api_key": "sk-1"})
    assert set(caught.value.problems) == {"api_key", "name"} and "sk-1" not in str(caught.value)
    with pytest.raises(ConfigError):
        RunConfig.from_dict({"name": "a", "model": {"max_calls": -1}})


def test_the_command_asks_a_model_only_with_its_caps(tmp_path):
    from orbitopt.cli import build_parser

    without = build_parser().parse_args(RunConfig("a", "demo", programs=7, seed=3).arguments(tmp_path))
    assert (without.provider, without.programs, without.seed, without.output) == (None, 7, 3, str(tmp_path))
    with_model = build_parser().parse_args(RunConfig("a", "demo", ModelCaps(5, 900)).arguments(tmp_path))
    assert (with_model.provider, with_model.max_calls, with_model.max_tokens) == ("env", 5, 900)


@pytest.mark.parametrize("suite", ["demo", "gravity-assist"])
def test_the_room_a_run_needs_is_what_the_loop_asks_for(tmp_path, suite):
    evaluations, seconds = RunConfig("a", suite, runs=4).room_needed()
    with pytest.raises(ValueError, match=f"can take {evaluations} scorer calls and {seconds} s"):
        commands.run(tmp_path / "run", suite, Settings(Caps(5, 1, 1.0), runs=4))


def test_a_run_with_the_defaults_has_room_for_all_its_programs():
    from orbitopt.cli import build_parser

    config = RunConfig("a")
    assert not config.programs_problem()
    assert config.room_needed()[1] < config.max_seconds / 2
    command = build_parser().parse_args(["evolve", "run", "-o", "a"])
    assert (command.programs, command.runs, command.max_evaluations, command.max_seconds) == (
        config.programs, config.runs, config.max_evaluations, config.max_seconds)


def test_the_provider_is_described_without_its_key():
    environ = {"LLM_KIND": "deepseek", "LLM_MODEL": "m", "LLM_API_KEY": "sk-secret"}
    ready = configured_provider(environ)
    assert ready.ready and ready.key_status == "API key: configured." and "sk-secret" not in repr(ready)
    missing = configured_provider({**environ, "LLM_API_KEY": ""})
    assert not missing.ready and missing.key_status == "API key: not configured."
    assert configured_provider({}) is None and configured_provider({"LLM_KIND": "nonsense"}) is None


def test_a_new_name_is_free(tmp_path):
    first = new_name("demo", tmp_path)
    (tmp_path / first).mkdir()
    assert new_name("demo", tmp_path) != first


# --- the runs of a folder ---------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    directory = tmp_path_factory.mktemp("made") / "finished"
    # With this seed the best program is not the baseline.
    commands.run(directory, "demo", Settings(Caps(6, 100_000, 900.0), seed=4, runs=1))
    return directory


def test_a_folder_lists_its_evolution_runs_and_nothing_else(tmp_path, finished):
    shutil.copytree(finished, tmp_path / "whole")
    interrupted = tmp_path / "cut"
    shutil.copytree(finished, interrupted)
    (interrupted / "holdout.json").unlink()
    damaged = tmp_path / "broken"
    shutil.copytree(finished, damaged)
    (damaged / "programs.jsonl").write_text("{}\n")
    (tmp_path / "flight-run").mkdir()
    (tmp_path / "flight-run" / "config.json").write_text('{"format": "something else"}')
    (tmp_path / "a-file").write_text("")

    snapshot = Runs().snapshot(tmp_path, interrupted)
    assert {run.name: run.state for run in snapshot.runs} == {
        "whole": State.FINISHED, "cut": State.INTERRUPTED, "broken": State.DAMAGED}
    assert snapshot.selected.name == "cut" and snapshot.selected.best["holdout"] is None
    assert len(snapshot.detail.attempts) == 7
    assert next(run for run in snapshot.runs if run.name == "broken").error


def test_the_detail_compares_the_best_program_with_its_parent(finished):
    run = Runs().read(finished)
    detail = Runs().snapshot(finished.parent, finished).detail
    parent, best = (step["program"] for step in run.report["lineage"][-2:])
    assert detail.diff.startswith(f"--- program {parent}\n+++ program {best}\n")
    assert detail.attempts[best].training == run.best["training"]


def test_a_folder_that_is_not_there_has_no_runs(tmp_path):
    assert Runs().snapshot(tmp_path / "none", None).runs == ()


# --- the process ------------------------------------------------------------------------------------------------

def wait_for(condition, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.1)


def test_a_run_outlives_its_window_and_can_be_stopped_and_resumed(tmp_path):
    first = Runs()
    directory = first.start(tmp_path, RunConfig("long", "demo", programs=100_000, runs=1))
    later = Runs()   # the app, opened again: it did not start this process
    try:
        wait_for(lambda: later.read(directory).best)
        assert later.read(directory).state is State.RUNNING and later.read(directory).can_stop
        with pytest.raises(RunError):
            first.start(tmp_path, RunConfig("long", "demo"))
        with pytest.raises(RunError):
            later.resume(directory)

        first.stop(directory)
        stopped = first.read(directory)
        assert stopped.state is State.INTERRUPTED and not stopped.can_stop
        kept = (directory / "programs.jsonl").read_bytes()

        later.resume(directory)
        wait_for(lambda: len((directory / "programs.jsonl").read_bytes()) > len(kept))
        assert (directory / "programs.jsonl").read_bytes().startswith(kept)
    finally:
        for runs in (first, later):
            if runs.read(directory).can_stop:
                runs.stop(directory)
    assert later.read(directory).state is State.INTERRUPTED


def test_stopping_waits_until_the_process_is_over(tmp_path, monkeypatch):
    """Linux clears the command line of a process that is still exiting, so ``ps`` no longer names its run."""
    directory = tmp_path / "slow"
    directory.mkdir()
    code = ("import signal, sys, time\nsignal.signal(signal.SIGINT, lambda *_: (time.sleep(1), sys.exit()))\n"
            "print('up', flush=True)\ntime.sleep(60)")
    child = subprocess.Popen([sys.executable, "-c", code, " evolve ", str(directory)], stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline()
        (directory / "launch.json").write_text(json.dumps({"pid": child.pid}), encoding="utf-8")
        real_kill = os.kill

        def kill(pid, number):
            real_kill(pid, number)
            monkeypatch.setattr(Runs, "_pid", lambda self, directory: None)

        monkeypatch.setattr(os, "kill", kill)
        Runs().stop(directory)
        assert child.poll() is not None
    finally:
        child.kill()
        child.communicate()


def test_a_run_that_cannot_begin_says_why(tmp_path):
    runs = Runs()
    directory = runs.start(tmp_path, RunConfig("tight", "demo", max_evaluations=1))
    wait_for(lambda: runs.read(directory).state is not State.RUNNING)
    assert "no room for the baseline" in runs.read(directory).error


def test_a_run_from_before_its_suite_changed_opens_and_says_why_it_cannot_go_on(tmp_path, finished):
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    for directory in (whole, cut):
        shutil.copytree(finished, directory)
        config = json.loads((directory / "config.json").read_text())
        config["train"].pop()
        (directory / "config.json").write_text(json.dumps(config))
    (cut / "holdout.json").unlink()
    runs = Runs()
    snapshot = runs.snapshot(tmp_path, whole)
    assert snapshot.selected.state is State.FINISHED and snapshot.selected.best and snapshot.detail.attempts
    runs.resume(cut)
    wait_for(lambda: runs.read(cut).state is not State.RUNNING)
    assert runs.read(cut).state is State.INTERRUPTED and "problems have changed since" in runs.read(cut).error


def test_a_process_of_someone_else_is_never_stopped(tmp_path, finished):
    import os

    directory = tmp_path / "cut"
    shutil.copytree(finished, directory)
    (directory / "holdout.json").unlink()
    (directory / "launch.json").write_text(json.dumps({"pid": os.getpid()}))   # a process id that was used again
    assert not Runs().read(directory).can_stop
    with pytest.raises(RunError):
        Runs().stop(directory)


# --- answers ----------------------------------------------------------------------------------------------------

def test_a_question_is_solved_by_its_own_process_and_asked_twice_it_is_only_read(tmp_path):
    from orbitopt.solve.tour import TourQuestion

    runs = Runs()
    question = TourQuestion(("earth", "mars"), "2028-10-01", "2029-03-01", effort="quick")
    directory = runs.solve(tmp_path, question)
    assert runs.read(directory).name == "Earth to Mars 2028, direct"
    wait_for(lambda: runs.read(directory).state is State.FINISHED, 90)
    answer = runs.read(directory)
    assert answer.route["total_dv_m_s"] == answer.lowest and answer.record["scene"]
    launched = (directory / "launch.json").read_bytes()
    assert runs.solve(tmp_path, question) == directory and (directory / "launch.json").read_bytes() == launched
    with pytest.raises(RunError):
        runs.resume(directory)
    assert runs.snapshot(tmp_path, None).runs == (answer,)

    (directory / "answer.json").write_text("{")
    assert runs.read(directory).state is State.DAMAGED and runs.read(directory).name == directory.name
