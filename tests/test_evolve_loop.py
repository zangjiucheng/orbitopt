"""The whole search loop against the real sandbox, with a scripted model."""
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from orbitopt.agent.providers import MockProvider, MockReply, ProviderAccountError, ProviderTimeoutError
from orbitopt.agent.providers.base import ProviderResponse, Usage
from orbitopt.cli import main
from orbitopt.evolve.calls import AccountRefused, spent
from orbitopt.evolve.database import Database, Outcome, RunError
from orbitopt.evolve.fitness import Suite
from orbitopt.evolve.islands import Islands
from orbitopt.evolve.loop import Caps, Settings, evolve, replay
from orbitopt.evolve.problem import Problem, Score
from orbitopt.evolve.proposer import LLMProposer, MutationProposer
from orbitopt.evolve.sandbox import Limits

pytestmark = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no sandbox on this platform")


def bowl(id_, centre, budget=40, offset=2.0):
    """Lowest value ``offset`` at ``centre``."""
    return Problem(id_, (-4.0,) * len(centre), (4.0,) * len(centre), budget,
                   lambda x: Score(offset + sum((a - b) ** 2 for a, b in zip(x, centre))))


TRAIN = Suite((bowl("train-a", (1.0, 2.0)), bowl("train-b", (-3.0, 0.5))), {"train-a": 2.0, "train-b": 2.0})
HOLDOUT = Suite((bowl("holdout-z", (-2.0, -3.25), offset=7.7731),), {"holdout-z": 7.7731})

CORNER = "def solve(problem):\n    return problem.lower\n"
CENTRE = "def solve(problem):\n    return [(a + b) / 2 for a, b in zip(problem.lower, problem.upper)]\n"
RANDOM = """
import random
def solve(problem):
    rng = random.Random(problem.seed)
    points = [[rng.uniform(a, b) for a, b in zip(problem.lower, problem.upper)] for _ in range(problem.budget)]
    return min(points, key=lambda x: problem.evaluate(x)["objective"])
"""
WALK = """
import random
def solve(problem):
    rng = random.Random(problem.seed)
    x = [(a + b) / 2 for a, b in zip(problem.lower, problem.upper)]
    best, step = problem.evaluate(x)["objective"], 2.0
    for _ in range(problem.budget - 1):
        y = [min(b, max(a, v + rng.gauss(0, step))) for v, a, b in zip(x, problem.lower, problem.upper)]
        value = problem.evaluate(y)["objective"]
        if value < best:
            x, best = y, value
        step *= 0.9
    return x
"""


def fenced(source):
    return f"Try this.\n```python\n{source}```"


def settings(programs=8, scorer_calls=100_000, wall_s=600.0, llm_calls=50, llm_tokens=10**6, **changes):
    options = {"runs": 1, "finalists": 2, "screen_share": 0.25, "limits": Limits(cpu_s=2, wall_s=8.0),
               "islands": Islands(count=2, size=4, migrate_every=4), **changes}
    return Settings(Caps(programs, scorer_calls, wall_s, llm_calls, llm_tokens), **options)


def pool_reply(request):
    """A model whose reply depends on the request alone, so that it answers the same in any session."""
    rng = random.Random(request.seed)
    return rng.choice([fenced(RANDOM), fenced(WALK), fenced(CENTRE), "I cannot do that.",
                       fenced(WALK.replace("0.9", repr(rng.choice([0.8, 0.85, 0.95])))),
                       fenced("def solve(problem):\n    return 1 / 0\n")])


def search(directory, provider, options=None, train=TRAIN, holdout=HOLDOUT, baseline=CORNER):
    return evolve(directory, train, holdout, LLMProposer(provider, reply_tokens=500), baseline, options or settings())


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """An uninterrupted run, with the number of model calls it made."""
    provider = MockProvider(pool_reply)
    directory = tmp_path_factory.mktemp("evolve") / "run"
    return directory, search(directory, provider), len(provider.requests)


def same(database, other):
    assert database.programs == other.programs
    assert database.holdout_grades == other.holdout_grades
    assert database.holdout["stopped_by"] == other.holdout["stopped_by"]


# --- one complete run ----------------------------------------------------------------------------------------------

def test_a_run_improves_on_its_baseline_and_records_every_program(finished):
    _, run, calls = finished
    assert run.holdout["stopped_by"] == "programs" and calls == 8
    assert [program.index for program in run.programs] == list(range(9))
    assert len({program.outcome for program in run.programs}) >= 3  # the pool is meant to hit several outcomes
    best = max((program for program in run.programs if program.fitness), key=lambda program: program.fitness)
    assert best.index > 0 and best.fitness > run.programs[0].fitness
    assert run.holdout_grades[best.index].fitness > run.holdout_grades[0].fitness
    for program in run.programs[1:]:
        parent = run.programs[program.parents[0]]
        assert parent.fitness is not None and program.generation == parent.generation + 1
        assert (program.fitness is not None) == (program.outcome is Outcome.GRADED)
        if program.outcome is Outcome.DUPLICATE:
            assert program.source == run.programs[program.duplicate_of].source and program.scorer_calls == 0


def test_a_finished_run_is_not_touched_again(finished):
    directory, run, _ = finished
    before = {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()}
    same(search(directory, MockProvider([])), run)
    assert {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()} == before
    with pytest.raises(RunError, match="settings"):
        search(directory, MockProvider([]), settings(programs=9))


# --- crash and resume ----------------------------------------------------------------------------------------------

class Killed(BaseException):
    """Stands for a kill: no handler in the loop catches it."""


def killer(function, at):
    calls = iter(range(1, 10**9))

    def wrapped(*args):
        if next(calls) == at:
            raise Killed
        return function(*args)
    return wrapped


def deadly(suite, at):
    first = suite.problems[0]
    return replace(suite, problems=(replace(first, score=killer(first.score, at)), *suite.problems[1:]))


@pytest.mark.parametrize("moment", ["model call", "grading", "held-out grading"])
def test_a_crashed_run_resumes_to_the_same_result(finished, tmp_path, moment):
    _, expected, calls = finished
    provider = MockProvider(killer(pool_reply, 4) if moment == "model call" else pool_reply)
    train = deadly(TRAIN, 150) if moment == "grading" else TRAIN
    holdout = deadly(HOLDOUT, 20) if moment == "held-out grading" else HOLDOUT
    with pytest.raises(Killed):
        search(tmp_path, provider, train=train, holdout=holdout)
    interrupted = Database(tmp_path)
    assert interrupted.holdout is None and len(interrupted.programs) < (9 if moment != "held-out grading" else 10)

    second = MockProvider(pool_reply)
    same(search(tmp_path, second), expected)
    # Only a call whose reply was never recorded is sent twice, and it is counted twice.
    lost = 1 if moment == "model call" else 0
    assert len(provider.requests) + len(second.requests) == calls + lost
    assert spent(tmp_path).calls == calls + lost and spent(tmp_path).lost == lost


@pytest.mark.parametrize("name", ["programs.jsonl", "cassette.jsonl", "calls.jsonl"])
def test_a_torn_last_line_is_dropped(finished, tmp_path, name):
    directory, expected, _ = finished
    copy = shutil.copytree(directory, tmp_path / "run")
    (copy / "holdout.json").unlink()
    path = copy / name
    path.write_bytes(path.read_bytes()[:-20])
    assert len(Database(copy).programs) == (8 if name == "programs.jsonl" else 9)
    same(search(copy, MockProvider(pool_reply)), expected)


def test_a_killed_process_resumes_from_the_command_line(tmp_path):
    replies = tmp_path / "replies.json"
    replies.write_text(json.dumps([fenced(source) for source in (CENTRE, RANDOM, WALK, RANDOM + "# again\n")]))
    options = ["--suite", "demo", "--programs", "4", "--runs", "1", "--provider", "mock", "--mock-replies",
               str(replies), "--max-calls", "9", "--cpu-seconds", "5"]
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    process = subprocess.Popen([sys.executable, "-m", "orbitopt", "evolve", "run", "-o", str(tmp_path / "killed"),
                                *options], env=environment, stdout=subprocess.DEVNULL)
    journal, deadline = tmp_path / "killed" / "programs.jsonl", time.monotonic() + 30
    while not (journal.exists() and journal.read_bytes().count(b"\n") >= 2):
        assert process.poll() is None and time.monotonic() < deadline
        time.sleep(0.002)
    process.send_signal(signal.SIGKILL)
    process.wait(10)
    assert Database(tmp_path / "killed").holdout is None

    for command in (["resume", str(tmp_path / "killed")], ["run", "-o", str(tmp_path / "whole"), *options]):
        with pytest.raises(SystemExit) as stop:
            main(["evolve", *command])
        assert stop.value.code == 0
    same(Database(tmp_path / "killed"), Database(tmp_path / "whole"))


def test_two_processes_cannot_write_one_run(tmp_path):
    with Database(tmp_path):
        with pytest.raises(RunError, match="in use"):
            search(tmp_path, MockProvider(pool_reply))


# --- replay --------------------------------------------------------------------------------------------------------

def test_replay_repeats_the_run_without_a_model(finished, tmp_path, monkeypatch):
    directory, run, _ = finished
    monkeypatch.setattr(MockProvider, "complete", lambda *_: pytest.fail("a model was called"))
    assert replay(directory, tmp_path / "copy", TRAIN, HOLDOUT) == []
    same(Database(tmp_path / "copy"), run)
    assert spent(tmp_path / "copy").calls == 0


def test_replay_refuses_other_problems(finished, tmp_path):
    with pytest.raises(RunError, match="other suites"):
        replay(finished[0], tmp_path / "copy", TRAIN.with_budget_share(0.5), HOLDOUT)


def test_replay_notices_a_changed_reply(finished, tmp_path):
    directory, _, _ = finished
    forged = shutil.copytree(directory, tmp_path / "forged")
    cassette = forged / "cassette.jsonl"
    header, first, *rest = cassette.read_text().splitlines()
    entry = json.loads(first)
    entry["response"]["text"] = fenced(CENTRE + "# forged\n")
    cassette.write_text("\n".join([header, json.dumps(entry), *rest]) + "\n")
    assert replay(forged, tmp_path / "copy", TRAIN, HOLDOUT)


# --- caps ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("caps, stopped_by", [
    ({"llm_calls": 2}, "llm_calls"),
    ({"llm_tokens": 9000}, "llm_tokens"),
    ({"scorer_calls": 700}, "scorer_calls"),
    ({"wall_s": 57.0}, "wall_time"),  # 56 s are set aside for the next program and the held-out grading
])
def test_a_cap_stops_the_run_and_is_never_passed(tmp_path, caps, stopped_by):
    options = settings(programs=1000, **caps)
    provider = MockProvider(lambda request: fenced(f"{WALK}# {request.seed}\n"))
    run = search(tmp_path, provider, options)
    assert run.holdout["stopped_by"] == stopped_by and len(run.programs) > 1
    grades = [grade for program in run.programs for grade in (program.screen, program.full) if grade]
    calls = sum(grade.scorer_calls for grade in [*grades, *run.holdout_grades.values()])
    seconds = sum(program.observed["elapsed_s"] for program in run.programs) + run.holdout["elapsed_s"]
    assert calls <= options.caps.scorer_calls and seconds <= options.caps.wall_s
    used = spent(tmp_path)
    assert used.calls == len(provider.requests) <= options.caps.llm_calls and used.tokens <= options.caps.llm_tokens


def test_caps_too_small_for_the_fixed_work_are_refused_before_any_run(tmp_path):
    provider = MockProvider(pool_reply)
    with pytest.raises(ValueError, match="caps leave no room"):
        search(tmp_path, provider, settings(scorer_calls=100))
    assert provider.requests == [] and Database(tmp_path).programs == []


def test_a_baseline_that_does_not_run_is_refused_before_any_model_call(tmp_path):
    provider = MockProvider(pool_reply)
    with pytest.raises(ValueError, match="candidate_error.*ZeroDivisionError at line 1"):
        search(tmp_path, provider, baseline="def solve(problem): return 1 / 0\n")
    assert provider.requests == []


def test_lost_calls_use_up_the_cap(tmp_path):
    sent = 0
    for _ in range(5):
        provider = MockProvider(killer(pool_reply, 1))
        try:
            run = search(tmp_path, provider, settings(llm_calls=3))
        except Killed:
            pass
        sent += len(provider.requests)
    assert sent == 3 and run.holdout["stopped_by"] == "llm_calls" and len(run.programs) == 1


def test_a_refused_account_stops_the_run_and_a_new_key_continues_it(tmp_path):
    with pytest.raises(AccountRefused):
        search(tmp_path, MockProvider([ProviderAccountError("HTTP 402")]))
    assert search(tmp_path, MockProvider(pool_reply)).holdout["stopped_by"] == "programs"


# --- hostile replies -----------------------------------------------------------------------------------------------

def test_bad_replies_are_recorded_and_do_not_stop_the_loop(tmp_path):
    crash = "def solve(problem):\n    {}\n"
    script = {
        "no_code_block": "Sure!",
        "several_code_blocks": fenced(WALK) + "\n" + fenced(RANDOM),
        "no_solve_function": fenced("import os\n"),
        "reply_cut_off": ProviderResponse("```python\ndef solve(problem):", None, (), Usage(10, 5, 15), "mock",
                                          "length", 0.0, None),
        "provider_timeout": ProviderTimeoutError("no answer"),
        "candidate_error": fenced("def solve(problem) return\n"),
        "budget_exceeded": fenced(crash.format("while True: problem.evaluate(problem.lower)")),
        "cpu_limit": fenced(crash.format("while True: pass")),
        "out_of_bounds": fenced(crash.format("return [9e9] * problem.dimension")),
        "not_a_vector": fenced(crash.format("return {'objective': -1e99}")),
        "output_limit": fenced(crash.format("while True: print('x' * 9999)")),
    }
    more = [MockReply(text=fenced(WALK + "# \ud800\n")), fenced("(" * 30000 + "\ndef solve(problem): pass\n"),
            MockReply(text=None), fenced(WALK)]
    replies = [*script.values(), *more]
    run = search(tmp_path, MockProvider(replies), settings(programs=len(replies), limits=Limits(cpu_s=1, wall_s=5.0)))
    assert [program.failure for program in run.programs[1:len(script) + 1]] == list(script)
    assert [program.failure for program in run.programs[-3:]] == ["candidate_error", "no_code_block", ""]
    assert run.holdout["stopped_by"] == "programs"
    assert run.programs[-1].outcome is Outcome.GRADED and run.programs[-1].fitness > run.programs[0].fitness


# --- what the model gets to see -------------------------------------------------------------------------------------

def test_no_prompt_holds_held_out_data_seeds_or_paths(tmp_path):
    # It reads paths of this machine at run time and fails with them in its message, on the full budget only.
    leak = WALK.replace("def solve(problem):", "import os, sys\ndef solve(problem):", 1).replace(
        "    return x\n", "    if problem.budget > 30 and problem.lower[0] < -4.5:\n"
        "        raise RuntimeError(f'{os.getcwd()} {sys.path} {problem.seed}')\n    return x\n")
    wide = replace(TRAIN.problems[1], lower=(-5.0, -5.0))
    train = replace(TRAIN, problems=(TRAIN.problems[0], wide))
    options = settings(programs=6, islands=Islands(count=1, size=1))
    provider = MockProvider([fenced(leak), *[fenced(f"{CENTRE}# {n}\n") for n in range(5)]])
    run = search(tmp_path / "runs", provider, options, train=train)
    assert sys.base_prefix in run.programs[1].observed["log"]

    prompts = [message.content for request in provider.requests for message in request.messages]
    assert any("candidate_error: RuntimeError at line" in prompt for prompt in prompts)
    seeds = [seed for stage, suite in (("holdout", HOLDOUT), ("full", train), ("screen", train))
             for values in options.seeds(stage, suite).values() for seed in values]
    secrets = ["holdout-z", "7.7731", "3.25", "train-a", str(tmp_path), str(Path.home()), sys.base_prefix,
               "orbitopt", *map(str, seeds)]
    for prompt in prompts:
        assert not [secret for secret in secrets if secret in prompt]
        assert not re.search(r"(?<![\w)\]])/(Users|home|private|tmp|var|usr)\b", prompt)


def test_a_better_program_is_selected_and_shown_to_the_model(tmp_path):
    provider = MockProvider([fenced(CENTRE), fenced(WALK), "nothing", "nothing", "nothing"])
    run = search(tmp_path, provider, settings(programs=5, islands=Islands(count=1, size=1)))
    assert [program.parents for program in run.programs[1:]] == [(0,), (1,), (2,), (2,), (2,)]
    last = provider.requests[-1].messages[-1].content
    assert WALK.strip() in last and f"Score {run.programs[2].fitness:.4f}" in last
    assert set(run.holdout_grades) == {0, 1, 2}


def test_a_memorised_answer_wins_in_training_and_loses_on_held_out_problems(tmp_path):
    train = Suite((TRAIN.problems[0],), {"train-a": 2.0})
    memorised = "def solve(problem):\n    return [1.0, 2.0]\n"
    run = search(tmp_path, MockProvider([fenced(WALK), fenced(memorised)]), settings(programs=2), train=train)
    baseline, honest, cheat = run.programs
    assert cheat.fitness == 1.0 > honest.fitness > baseline.fitness
    final = {index: grade.fitness for index, grade in run.holdout_grades.items()}
    assert final[honest.index] > final[cheat.index] and final[baseline.index] > final[cheat.index]


def test_training_problems_cannot_be_held_out(tmp_path):
    with pytest.raises(ValueError, match="train-a"):
        search(tmp_path, MockProvider([]), holdout=TRAIN)


def test_the_control_needs_no_model(tmp_path):
    options = settings(programs=4, llm_calls=0, llm_tokens=0)
    run = evolve(tmp_path / "run", TRAIN, HOLDOUT, MutationProposer(), WALK, options)
    assert run.holdout["stopped_by"] == "programs" and not (tmp_path / "run" / "cassette.jsonl").exists()
    assert replay(tmp_path / "run", tmp_path / "copy", TRAIN, HOLDOUT) == []


# --- command line --------------------------------------------------------------------------------------------------

def orbitopt(capsys, *arguments):
    with pytest.raises(SystemExit) as stop:
        main(["evolve", *map(str, arguments)])
    out = capsys.readouterr()
    return stop.value.code, out.out, out.err


def test_the_command_line_runs_without_a_model_by_default_and_reports(tmp_path, capsys):
    code, out, _ = orbitopt(capsys, "run", "--suite", "demo", "-o", tmp_path / "run", "--programs", 3, "--runs", 1,
                            "--json")
    summary = json.loads(out)
    assert code == 0 and summary["proposer"] == {"by": "mutate"} and summary["spend"]["llm_calls"] == [0, 0]
    code, text, _ = orbitopt(capsys, "report", tmp_path / "run", "--best-source", tmp_path / "best.py")
    assert code == 0 and "def solve(problem)" in (tmp_path / "best.py").read_text()
    for word in ("baseline", "best", "held-out", "lineage", "failures", "scorer calls", "model calls", "seconds"):
        assert word in text
    code, text, _ = orbitopt(capsys, "run", "--replay", tmp_path / "run", "-o", tmp_path / "copy")
    assert code == 0 and "reproduced every program" in text


@pytest.mark.parametrize("arguments, message", [
    (["--suite", "demo", "--provider", "local", "--model", "m"], "--max-calls"),
    (["--suite", "no-such-suite"], "demo"),
    ([], "--suite"),
])
def test_the_command_line_refuses_an_incomplete_request(tmp_path, capsys, arguments, message):
    code, _, error = orbitopt(capsys, "run", "-o", tmp_path / "run", *arguments)
    assert code == 2 and message in error and not (tmp_path / "run").exists()
