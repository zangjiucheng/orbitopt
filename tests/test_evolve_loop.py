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

from orbitopt.agent.experiments.store import ArtifactStore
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
    options = {"runs": 1, "finalists": 2, "retests": 1, "limits": Limits(cpu_s=2, wall_s=8.0),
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
    assert {program.proposal["task"] for program in run.programs[1:]} == {"edit", "fresh"}
    for program in run.programs[1:]:
        if program.proposal["task"] == "fresh":
            assert (program.parents, program.generation) == ((), 0)
        else:
            parent = run.programs[program.parents[0]]
            assert parent.fitness is not None and program.generation == parent.generation + 1
        assert (program.fitness is not None) == (program.outcome is Outcome.GRADED)
        if program.outcome is Outcome.DUPLICATE:
            original = run.programs[program.duplicate_of]
            assert program.source == original.source and program.scorer_calls == 0 or program.full == original.full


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


@pytest.mark.parametrize("name", ["programs.jsonl", "retests.jsonl", "cassette.jsonl", "calls.jsonl"])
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


def test_a_report_says_whether_the_run_is_going_on(finished, tmp_path, capsys):
    copy = shutil.copytree(finished[0], tmp_path / "run")
    (copy / "holdout.json").unlink()
    config = json.loads((copy / "config.json").read_text())
    (copy / "config.json").write_text(json.dumps({**config, "launched_with": None}))

    def state():
        assert orbitopt(capsys, "report", copy)[1].splitlines()[0].endswith(expected)
        return json.loads(orbitopt(capsys, "report", copy, "--json")[1])["running"]

    expected = "interrupted"
    assert state() is False
    with Database(copy):
        expected = "running"
        assert state() is True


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


def test_a_run_of_the_first_format_is_reported_and_not_continued(finished, tmp_path, capsys):
    """The files as the first version wrote them: fewer keys, and a screen with runs of its own."""
    old = tmp_path / "old"
    store = ArtifactStore(old / "store")

    def put_grade(quality, seed, calls):
        run = {"problem": "bowl-4", "seed": seed, "reason": "scored", "detail": "", "valid": True, "objective": 2.0,
               "gap": 1.0, "quality": quality, "scorer_calls": calls, "x": [0.0]}
        return store.put(json.dumps({"runs": [run]}).encode())

    lines = [{"index": index, "island": index - 1 if index else None, "parents": [0] if index else [],
              "generation": index, "outcome": "graded", "failure": "", "detail": "", "duplicate_of": None,
              "proposal": {"by": "mutate"}, "source": store.put(json.dumps({"source": CORNER}).encode()),
              "screen": put_grade(0.2, 1, 5), "full": put_grade(quality, 2, 41),
              "observed": {"elapsed_s": 1.0, "log": ""}} for index, quality in enumerate((0.4, 0.6))]
    (old / "programs.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    settings_ = {"caps": {"programs": 1, "scorer_calls": 10**6, "wall_s": 600.0, "llm_calls": 0, "llm_tokens": 0},
                 "seed": 0, "runs": 1, "screen_share": 0.1, "finalists": 3,
                 "islands": {"count": 3, "size": 6, "migrate_every": 12}, "limits": {"cpu_s": 2}}
    (old / "config.json").write_text(json.dumps({
        "format": "orbitopt.evolve-run/1", "train": [], "holdout": [], "settings": settings_, "baseline": CORNER,
        "proposer": {"by": "mutate"}, "launched_with": {"suite": "demo", "provider": None}, "replay_of": None}))

    code, out, _ = orbitopt(capsys, "report", old, "--json")
    summary = json.loads(out)
    assert code == 0 and (summary["best"]["program"], summary["best"]["training"]) == (1, 0.6)
    assert summary["spend"]["scorer_calls"][0] == 92 and summary["running"] is False
    (old / "holdout.json").write_text(json.dumps({"stopped_by": "programs", "elapsed_s": 1.0, "programs": []}))
    before = {path: path.read_bytes() for path in old.rglob("*") if path.is_file()}
    for command in (["resume", old], ["run", "--replay", old, "-o", tmp_path / "copy"]):
        code, _, error = orbitopt(capsys, *command)
        assert code == 2 and "older version" in error
    assert {path: path.read_bytes() for path in old.rglob("*") if path.is_file()} == before


# --- caps ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("caps, stopped_by", [
    ({"llm_calls": 2}, "llm_calls"),
    ({"llm_tokens": 9000}, "llm_tokens"),
    ({"scorer_calls": 700}, "scorer_calls"),
    ({"wall_s": 73.0}, "wall_time"),  # 72 s are set aside for the next program and the held-out grading
])
def test_a_cap_stops_the_run_and_is_never_passed(tmp_path, caps, stopped_by):
    options = settings(programs=1000, **caps)
    provider = MockProvider(lambda request: fenced(WALK.replace("0.9", f"0.{request.seed}")))
    counter = CallCounter()
    run = search(tmp_path, provider, options, counter.watch(TRAIN), counter.watch(HOLDOUT))
    assert run.holdout["stopped_by"] == stopped_by and len(run.programs) > 1
    calls = counter.calls
    seconds = sum(record["elapsed_s"] for record in [*(program.observed for program in run.programs), run.holdout,
                                                     *(line["observed"] for line in run.retests)])
    assert calls <= options.caps.scorer_calls and seconds <= options.caps.wall_s
    used = spent(tmp_path)
    assert used.calls == len(provider.requests) <= options.caps.llm_calls and used.tokens <= options.caps.llm_tokens


class CallCounter:
    """Counts the scorer calls that really happen."""

    def __init__(self):
        self.calls = 0

    def watch(self, suite):
        def counted(score):
            def wrapped(x):
                self.calls += 1
                return score(x)
            return wrapped
        return replace(suite, problems=tuple(replace(p, score=counted(p.score)) for p in suite.problems))


def test_the_scorer_calls_of_a_run_are_all_counted(tmp_path):
    counter = CallCounter()
    run = search(tmp_path, MockProvider(pool_reply), None, counter.watch(TRAIN), counter.watch(HOLDOUT))
    recorded = sum(program.scorer_calls for program in run.programs)
    assert recorded + sum(grade.scorer_calls for grade in run.holdout_grades.values()) == counter.calls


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
            MockReply(text=None), fenced(WALK.replace("0.9", "0.8"))]
    replies = [*script.values(), *more]
    run = search(tmp_path, MockProvider(replies), settings(programs=len(replies), limits=Limits(cpu_s=1, wall_s=5.0)))
    assert [program.failure for program in run.programs[1:len(script) + 1]] == list(script)
    assert [program.failure for program in run.programs[-3:]] == ["candidate_error", "no_code_block", ""]
    assert run.holdout["stopped_by"] == "programs"
    assert run.programs[-1].outcome is Outcome.GRADED and run.programs[-1].fitness > run.programs[0].fitness


# --- what the model gets to see -------------------------------------------------------------------------------------

def test_no_prompt_holds_held_out_data_seeds_or_paths(tmp_path):
    # It reads paths of this machine at run time and fails with them in its message, on the second problem only.
    leak = WALK.replace("def solve(problem):", "import os, sys\ndef solve(problem):", 1).replace(
        "    return x\n", "    if problem.lower[0] < -4.5:\n"
        "        raise RuntimeError(f'{os.getcwd()} {sys.path} {problem.seed}')\n    return x\n")
    wide = replace(TRAIN.problems[1], lower=(-5.0, -5.0))
    train = replace(TRAIN, problems=(TRAIN.problems[0], wide))
    options = settings(programs=6, islands=Islands(count=1, size=1))
    provider = MockProvider([fenced(leak), *[fenced(f"{CENTRE}# {n}\n") for n in range(5)]])
    run = search(tmp_path / "runs", provider, options, train=train)
    assert sys.base_prefix in run.programs[1].observed["log"]

    prompts = [message.content for request in provider.requests for message in request.messages]
    assert any("candidate_error: RuntimeError at line" in prompt for prompt in prompts)
    assert any("from scratch" in prompt for prompt in prompts)
    assert any("already tried" in prompt for prompt in prompts)
    seeds = [seed for stage, suite in (("holdout", HOLDOUT), ("full", train), ("retest", train))
             for values in options.seeds(stage, suite).values() for seed in values]
    secrets = ["holdout-z", "7.7731", "3.25", "train-a", str(tmp_path), str(Path.home()), sys.base_prefix,
               "orbitopt", *map(str, seeds)]
    for prompt in prompts:
        assert not [secret for secret in secrets if secret in prompt]
        assert not re.search(r"(?<![\w)\]])/(Users|home|private|tmp|var|usr)\b", prompt)


def test_a_better_program_is_selected_and_shown_to_the_model(tmp_path):
    provider = MockProvider([fenced(CENTRE), fenced(WALK), "nothing", "nothing", "nothing"])
    run = search(tmp_path, provider, settings(programs=5, fresh_share=0.0, islands=Islands(count=1, size=1)))
    assert [program.parents for program in run.programs[1:]] == [(0,), (1,), (2,), (2,), (2,)]
    last = provider.requests[-1].messages[-1].content
    assert WALK.strip() in last and f"Score {run.programs[2].fitness:.4f}" in last
    assert set(run.holdout_grades) == {0, 1, 2}


def test_the_model_is_told_what_to_act_on(tmp_path):
    lazy = WALK.replace("    return x\n", "    if best < 0:\n        x = polish(x)\n    return x\n") + (
        "\ndef polish(x):\n    step = 1\n    while step:\n        step -= 1\n    return x\n")
    provider = MockProvider([fenced(lazy), fenced(RANDOM), fenced(lazy.replace("0.9", "0.5")), fenced(lazy), "nothing"])
    run = search(tmp_path, provider, settings(programs=5, runs=3, fresh_share=0.0, screen_quantile=0.0,
                                              islands=Islands(count=1, size=1)))
    assert [program.parents for program in run.programs[1:]] == [(0,), (1,), (1,), (1,), (1,)]
    prompt = provider.requests[-1].messages[-1].content
    results = prompt.partition("best known objective")[2]
    assert "Never ran in any run: function polish (lines" in results
    line = r"^Problem 1 \(2 variables, budget 40\): 0\.9\d+, \d runs .* places \d at .* progress 0\.\d"
    assert re.search(line, results, re.M)
    edits = results.partition("already tried")[2]
    assert re.search(r"^- 0\.\d+ \(-0\.\d+\): .*changed solve$", edits, re.M)  # the edit of the step size
    assert "without any effect on the results, or returned unchanged: 1" in edits


def test_a_request_for_a_new_approach_shows_no_program(tmp_path):
    provider = MockProvider([fenced(WALK), fenced(RANDOM), "nothing"])
    run = search(tmp_path, provider, settings(programs=3, fresh_share=1.0, screen_quantile=0.0))
    assert [program.proposal["task"] for program in run.programs[1:]] == ["edit", "fresh", "fresh"]
    prompt = provider.requests[-1].messages[-1].content
    assert "from scratch" in prompt and "```" not in prompt and "def solve" not in prompt
    assert f"score {run.programs[1].fitness:.3f}" in prompt


# --- which programs get more runs -----------------------------------------------------------------------------------

def test_a_program_behind_the_median_gets_no_more_than_the_screen(tmp_path):
    options = settings(programs=2, runs=3, screen_runs=1, fresh_share=0.0)
    upper = "def solve(problem):\n    return problem.upper\n"
    run = search(tmp_path, MockProvider([fenced(WALK), fenced(upper)]), options, baseline=CENTRE)
    better, worse = run.programs[1:]
    assert (better.outcome, len(better.full.runs)) == (Outcome.GRADED, 6)
    assert (worse.outcome, worse.fitness, len(worse.screen.runs)) == (Outcome.SCREENED_OUT, None, 2)
    assert {run.seed for run in worse.screen.runs} < {run.seed for run in better.full.runs}


def test_the_best_program_is_rejected_when_it_hangs_on_a_problem_it_must_finish(tmp_path):
    counter = CallCounter()
    watched = counter.watch(Suite((bowl("small-q", (0.5,), budget=30),), {"small-q": 2.0})).problems
    train = replace(counter.watch(TRAIN), must_finish=watched)
    hangs = WALK.replace("    return x\n", "    while problem.dimension == 1:\n        pass\n    return x\n")
    provider = MockProvider([fenced(hangs), fenced(RANDOM), "nothing"])
    options = settings(programs=3, fresh_share=0.0, limits=Limits(cpu_s=1, wall_s=8.0))
    run = search(tmp_path / "run", provider, options, train, counter.watch(HOLDOUT))
    baseline, stuck, honest = run.programs[:3]
    assert stuck.screen.fitness > honest.screen.fitness > baseline.screen.fitness
    assert (stuck.outcome, stuck.failure, stuck.fitness) == (Outcome.REJECTED, "cpu_limit", None)
    assert honest.outcome is Outcome.GRADED and set(run.holdout_grades) == {0, 2}
    assert {result.problem for result in honest.full.runs} == {"train-a", "train-b"}  # the check is not in the score

    last = provider.requests[-1].messages[-1].content
    assert "on a small problem (1 variables, budget 30)" in last and "must also end in time" in last
    assert "small-q" not in last
    recorded = sum(program.scorer_calls for program in run.programs)
    repeated = sum(program.observed.get("repeated_scorer_calls", 0) for program in run.programs)
    assert recorded + repeated + sum(grade.scorer_calls for grade in run.holdout_grades.values()) == counter.calls
    assert replay(tmp_path / "run", tmp_path / "copy", train, HOLDOUT) == []


def test_an_edit_without_effect_is_a_duplicate(tmp_path):
    renamed = WALK.replace("step", "width")
    run = search(tmp_path, MockProvider([fenced(WALK), fenced(renamed)]), settings(programs=2, fresh_share=0.0))
    copy = run.programs[2]
    assert (copy.outcome, copy.duplicate_of, copy.fitness, copy.retest) == (Outcome.DUPLICATE, 1, None, None)
    assert set(run.holdout_grades) == {0, 1}


def test_a_lead_that_was_seed_luck_does_not_last(tmp_path):
    options = settings(programs=2, runs=1, retests=2, fresh_share=0.0)
    lucky_seeds = sorted(seed for seeds in options.seeds("full", TRAIN).values() for seed in seeds)
    lucky = (f"def solve(problem):\n    if problem.seed in {lucky_seeds}:\n        return [1.0, 2.0] "
             "if problem.seed == LUCK else [-3.0, 0.5]\n    return problem.lower\n").replace(
                 "LUCK", str(options.seeds("full", TRAIN)["train-a"][0]))
    run = search(tmp_path, MockProvider([fenced(WALK), fenced(lucky)]), options)
    baseline, honest, luck = run.programs
    assert luck.full.fitness == 1.0 > honest.full.fitness
    assert honest.fitness > luck.fitness and len(luck.retest.runs) >= 2
    fresh = {run.seed for run in honest.retest.runs}
    assert len(fresh) == 4 and not fresh & set(lucky_seeds)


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


def test_a_run_from_before_its_suite_changed_is_reported_and_not_continued(tmp_path, capsys):
    old, copy = tmp_path / "old", tmp_path / "copy"
    orbitopt(capsys, "run", "--suite", "demo", "-o", old, "--programs", 1, "--runs", 1)
    config = json.loads((old / "config.json").read_text())
    config["train"].pop()  # the suite of that name has one problem more by now
    (old / "config.json").write_text(json.dumps(config))
    before = {path: path.read_bytes() for path in old.rglob("*") if path.is_file()}
    code, out, _ = orbitopt(capsys, "report", old, "--json")
    assert code == 0 and json.loads(out)["finished"] and json.loads(out)["suite"] == "demo"
    for command in (["resume", old], ["run", "--replay", old, "-o", copy]):
        code, _, error = orbitopt(capsys, *command)
        assert code == 2 and "problems have changed since. It can be reported" in error
    assert not copy.exists() and {path: path.read_bytes() for path in old.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("arguments, message", [
    (["--suite", "demo", "--provider", "local", "--model", "m"], "--max-calls"),
    (["--suite", "no-such-suite"], "demo"),
    ([], "--suite"),
    (["--suite", "demo", "--workers", "0"], "workers must be positive"),
])
def test_the_command_line_refuses_an_incomplete_request(tmp_path, capsys, arguments, message):
    code, _, error = orbitopt(capsys, "run", "-o", tmp_path / "run", *arguments)
    assert code == 2 and message in error and not (tmp_path / "run").exists()
