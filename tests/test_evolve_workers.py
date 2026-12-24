"""Grading in parallel processes gives what one process gives."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from orbitopt.evolve.fitness import Suite, derive_seed, grade, trace
from orbitopt.evolve.islands import Islands
from orbitopt.evolve.loop import BASELINE, Caps, Settings, evolve, replay
from orbitopt.evolve.problem import Problem, Score
from orbitopt.evolve.proposer import MutationProposer
from orbitopt.evolve.sandbox import Limits
from orbitopt.evolve.suites import demo
from orbitopt.evolve.workers import Workers

pytestmark = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no sandbox on this platform")

LIMITS = Limits(cpu_s=5, wall_s=20.0)
SOMETIMES_BROKEN = BASELINE.read_text() + """
search = solve
def solve(problem):
    if problem.seed % 3 == 0:
        print("seed", problem.seed)
        raise ValueError
    return search(problem)
"""


def test_the_number_of_workers_changes_no_run_and_no_order():
    suite, _ = demo()
    seeds = {problem.id: [derive_seed(problem.id, k) for k in range(5)] for problem in suite.problems}
    with Workers(3) as three:
        parallel = grade(SOMETIMES_BROKEN, suite, seeds, LIMITS, three.run_all)
        traced = trace(SOMETIMES_BROKEN, suite, seeds, LIMITS, three.run_all)
    assert parallel == grade(SOMETIMES_BROKEN, suite, seeds, LIMITS)
    assert traced == trace(SOMETIMES_BROKEN, suite, seeds, LIMITS)
    assert 0 < sum(run.rejected for run in parallel[0].runs) < 10


def test_a_whole_run_does_not_depend_on_the_workers(tmp_path):
    train, holdout = demo()
    settings = Settings(Caps(4, 10**6, 600.0), runs=2, retests=1, finalists=1, limits=LIMITS,
                        islands=Islands(count=1))
    run = evolve(tmp_path / "three", train, holdout, MutationProposer(), BASELINE.read_text(), settings, workers=3)
    assert len(run.programs) == 5 and run.retests
    assert replay(tmp_path / "three", tmp_path / "one", train, holdout, workers=1) == []


def slow_when_crowded(x):
    """Takes longer than the wall limit in a worker, and no time in the process of the test."""
    if os.getpid() != int(os.environ["ORBITOPT_TEST_MAIN_PID"]):
        time.sleep(1.5)
    return Score(1.0)


def test_a_time_limit_met_beside_other_runs_is_checked_alone_until_one_is_confirmed(monkeypatch):
    monkeypatch.setenv("ORBITOPT_TEST_MAIN_PID", str(os.getpid()))
    suite = Suite((Problem("slow", (0.0,), (1.0,), 1, slow_when_crowded),), {"slow": 1.0})
    source = "def solve(problem):\n    problem.evaluate([0.5])\n    return [0.5]\n"
    limits = Limits(cpu_s=5, wall_s=1.0)
    with Workers(2) as workers:
        result, _ = grade(source, suite, {"slow": [1, 2]}, limits, workers.run_all)
        assert [run.reason for run in result.runs] == ["scored", "scored"]
        assert workers.repeated_scorer_calls > 0
        endless = "import time\ndef solve(problem):\n    time.sleep(60)\n"
        started = time.monotonic()
        result, _ = grade(endless, suite, {"slow": range(8)}, limits, workers.run_all)
        assert {run.reason for run in result.runs} == {"wall_limit"}
        assert time.monotonic() - started < 8  # four rounds of two and one run alone, not eight runs alone


def test_workers_do_not_outlive_a_killed_parent(tmp_path):
    script = tmp_path / "main.py"
    script.write_text("""
import multiprocessing, time
from orbitopt.evolve.fitness import Job
from orbitopt.evolve.sandbox import Limits
from orbitopt.evolve.suites import demo
from orbitopt.evolve.workers import Workers
if __name__ == "__main__":
    job = Job("def solve(problem): return problem.lower", demo()[0].problems[0], 1.0, 0, Limits())
    with Workers(2) as workers:
        workers.run_all([job] * 4)
        print(*(child.pid for child in multiprocessing.active_children()), flush=True)
        time.sleep(60)
""")
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    process = subprocess.Popen([sys.executable, str(script)], env=environment, stdout=subprocess.PIPE, text=True)
    workers = [int(pid) for pid in process.stdout.readline().split()]
    process.send_signal(signal.SIGKILL)
    process.wait(10)
    process.stdout.close()
    assert len(workers) == 2
    deadline = time.monotonic() + 10
    while alive := [pid for pid in workers if _alive(pid)]:
        assert time.monotonic() < deadline, alive
        time.sleep(0.05)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
