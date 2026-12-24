#!/usr/bin/env python3
"""The gravity-assist suite without an LLM: best-known values, and standard optimizers on equal budgets.

``references`` runs long searches, polishes the best valid trajectory of each problem and stops unless the
independent check passes it. ``baselines`` gives each method the budget a candidate program gets. ``summary`` prints
the tables from its output. Copy new references into ``suite.py`` by hand.

The second set of problems comes from ``evolve_suite_draw.py``, which draws candidates and says which ones to take.
``difficulty`` measures what its second test needs. ``merge`` puts several reference files together: every candidate had
16 runs per method of 1000000 calls, and those whose methods did not agree had 16 more of 4000000 (seeds from 100).

Settings are the library defaults except where METHODS says otherwise. An optimizer that converges early restarts
with a new population, so every run spends its whole budget. What counts is the best valid point a run evaluated.

Needs SciPy and pygmo. Without the two thread limits every worker takes two cores.

    export PYTHONPATH=$PWD/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    OUT=results/evolve-suite
    cd benchmarks
    python bench_evolve_suite.py references --seeds 24 --budget 1000000 --workers 32 --out $OUT/references.json
    python bench_evolve_suite.py baselines --seeds 30 --budget 20000 --workers 32 --out $OUT/baselines.json
    python bench_evolve_suite.py summary $OUT/baselines.json

    M="de-tight de-boxes de1220 hopping"
    python bench_evolve_suite.py references --seeds 16 --budget 1000000 --workers 32 --methods $M \\
        --problems ID --out a.json
    python bench_evolve_suite.py references --seeds 16 --budget 4000000 --first-seed 100 --workers 32 --methods $M \\
        --problems ID --out b.json
    python bench_evolve_suite.py merge a.json b.json --out $OUT/references-2.json
    python bench_evolve_suite.py difficulty --references $OUT/references-2.json --workers 32 --out $OUT/difficulty.json
    python bench_evolve_suite.py baselines --seeds 30 --budget 20000 --workers 32 --problems ID \\
        --out $OUT/baselines-2.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import platform
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np

import evolve_suite_draw
from evolve_suite_draw import REACHED
from orbitopt.evolve.fitness import Suite, derive_seed, grade
from orbitopt.evolve.problems import suite
from orbitopt.evolve.problems.cassini1 import CASSINI1
from orbitopt.evolve.problems.gravity_assist import GravityAssist
from orbitopt.evolve.sandbox import Limits
from orbitopt.evolve.suites import BASELINES, GRAVITY_ASSIST_BUDGET
from orbitopt.evolve.workers import Workers

ESA_CASSINI1_M_S = 4930.7
"""ESA's published value. The searches never see it; ``references`` shows whether they find it."""
FIRST = (CASSINI1, *suite.FIRST_TRAINING, *suite.FIRST_HELD_OUT)
PROBLEMS = {member.id: member for member in (*FIRST, *itertools.chain(*evolve_suite_draw.draw().values()))}
BEST_KNOWN = {CASSINI1.id: ESA_CASSINI1_M_S, **suite.BEST_KNOWN_M_S}


class BudgetSpent(Exception):
    pass


class Counter:
    """Scores points of the unit cube, remembers the best valid one, and stops the optimizer at the budget."""

    def __init__(self, definition: GravityAssist, budget: int, checkpoints: tuple[int, ...] = ()):
        self.definition, self.budget, self.checkpoints = definition, budget, checkpoints
        self.lower, self.upper = (np.array(side) for side in definition.bounds)
        self.dimension = len(self.lower)
        self.calls = 0
        self.best = float("inf")
        self.best_unit: np.ndarray | None = None
        self.best_at: list[float] = []

    def vector(self, unit: np.ndarray) -> list[float]:
        x = self.lower + np.clip(unit, 0.0, 1.0) * (self.upper - self.lower)
        return np.clip(x, self.lower, self.upper).tolist()

    def __call__(self, unit: np.ndarray) -> float:
        if self.calls == self.budget:
            raise BudgetSpent
        result = self.definition.evaluate(self.vector(unit))
        value = result.gtop_objective_m_s
        self.calls += 1
        if value < self.best and result.feasible:
            self.best, self.best_unit = value, np.array(unit)
        if self.calls in self.checkpoints:
            self.best_at.append(self.best)
        return value


class PygmoProblem:
    """The counter in the form pygmo asks for."""

    def __init__(self, score: Counter):
        self.score = score

    def fitness(self, unit):
        return [self.score(unit)]

    def get_bounds(self):
        return [0.0] * self.score.dimension, [1.0] * self.score.dimension

    def __deepcopy__(self, memo):
        return self  # pygmo copies a problem into each population; all copies must share one counter


def random_search(score: Counter, rng: np.random.Generator) -> None:
    while True:
        score(rng.random(score.dimension))


def scipy_de(score: Counter, rng: np.random.Generator, **settings) -> None:
    from scipy.optimize import differential_evolution
    while True:
        differential_evolution(score, [(0.0, 1.0)] * score.dimension, seed=int(rng.integers(2**31)), maxiter=10**9,
                               **settings)


def boxed_de(score: Counter, rng: np.random.Generator) -> None:
    """Differential evolution in one random box after another, each followed by a local search without the box.

    On Cassini1 a population over the whole space nearly always settles in the same wrong valley at 5303 m/s.
    """
    from scipy.optimize import differential_evolution, minimize
    while True:
        width = rng.choice([1.0, 0.5, 0.25], score.dimension)
        low = rng.random(score.dimension) * (1.0 - width)
        found = differential_evolution(score, list(zip(low, low + width)), seed=int(rng.integers(2**31)),
                                       maxiter=10**9, tol=1e-6, polish=False)
        minimize(score, found.x, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-6, "maxfev": 2000})


def dual_annealing(score: Counter, rng: np.random.Generator) -> None:
    from scipy.optimize import dual_annealing as minimize
    while True:
        minimize(score, [(0.0, 1.0)] * score.dimension, seed=int(rng.integers(2**31)), maxiter=10**6, maxfun=10**9)


def basin_hopping(score: Counter, rng: np.random.Generator) -> None:
    """Nelder-Mead from a jump away from the best local minimum, and a new start after 40 jumps without progress.

    It has no population, so it does not fail where the differential evolutions fail together.
    """
    from scipy.optimize import minimize

    def descend(start: np.ndarray, calls: int):
        found = minimize(score, start, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-6, "maxfev": calls})
        return found.fun, np.clip(found.x, 0.0, 1.0)

    while True:
        value, here = descend(min(rng.random((200, score.dimension)), key=score), 1000)
        failures = 0
        while failures < 40:
            jump = 10.0 ** rng.uniform(-3.0, -0.3) * rng.standard_cauchy(score.dimension)
            jump *= rng.random(score.dimension) < rng.choice([0.3, 1.0])
            trial_value, trial = descend((here + jump) % 1.0, 400)
            failures += 1
            if trial_value < value - 1e-3:
                value, here, failures = trial_value, trial, 0


def pygmo_search(score: Counter, rng: np.random.Generator, algorithm: str, population: int, **settings) -> None:
    import pygmo
    problem = pygmo.problem(PygmoProblem(score))
    while True:
        seed = int(rng.integers(2**31))
        solver = getattr(pygmo, algorithm)(gen=10**6, seed=seed, **settings)
        pygmo.algorithm(solver).evolve(pygmo.population(problem, population, seed=seed))


METHODS: dict[str, Callable[[Counter, np.random.Generator], None]] = {
    "random": random_search,
    "de": scipy_de,
    "de-tight": lambda score, rng: scipy_de(score, rng, tol=1e-8),
    "annealing": dual_annealing,
    "cmaes": lambda score, rng: pygmo_search(score, rng, "cmaes", 20),
    "de1220": lambda score, rng: pygmo_search(score, rng, "de1220", 40),
}
REFERENCE_METHODS: dict[str, Callable[[Counter, np.random.Generator], None]] = {
    "de-tight": METHODS["de-tight"],
    "de-boxes": boxed_de,
    "de1220": METHODS["de1220"],
    "annealing": dual_annealing,
    "hopping": basin_hopping,
}


def run(job: tuple[str, str, int, int, tuple[int, ...]]) -> Counter:
    problem, method, seed, budget, checkpoints = job
    score = Counter(PROBLEMS[problem], budget, checkpoints)
    try:
        {**METHODS, **REFERENCE_METHODS}[method](score, np.random.default_rng(seed))
    except BudgetSpent:
        pass
    assert score.calls == budget
    return score


def polish(definition: GravityAssist, unit: np.ndarray) -> list[float]:
    """Local search from ``unit``. The limits are 1 cm higher here, so an optimum on a limit is valid on every platform.

    The objective has a kink at each limit, where Nelder-Mead stalls. Restarts with fresh simplexes get it moving.
    """
    from scipy.optimize import minimize
    limits = tuple(limit + 1e-5 for limit in definition.flyby_min_radius_km)
    score = Counter(replace(definition, flyby_min_radius_km=limits), 10**9)
    rng = np.random.default_rng(0)
    value = score(unit)
    for size in np.tile(np.geomspace(1e-2, 1e-7, 11), 10):
        simplex = np.vstack([unit, unit + size * rng.normal(size=(len(unit), len(unit)))])
        found = minimize(score, unit, method="Nelder-Mead", options={
            "initial_simplex": simplex, "xatol": 1e-13, "fatol": 1e-9, "maxfev": 3000})
        if found.fun < value:
            unit, value = found.x, found.fun
    return score.vector(unit)


def references(args: argparse.Namespace) -> dict:
    from orbitopt.evolve.problems.gravity_assist_check import check
    problems = args.problems or [member.id for member in FIRST]
    jobs = [(p, m, seed, args.budget, ()) for seed in range(args.first_seed, args.first_seed + args.seeds)
            for p in problems for m in args.methods]
    runs: dict[str, list[tuple[str, Counter]]] = defaultdict(list)
    with ProcessPoolExecutor(args.workers) as pool:
        for job, score in zip(jobs, pool.map(run, jobs)):
            runs[job[0]].append((job[1], score))
    table = {}
    for problem, found in runs.items():
        definition = PROBLEMS[problem]
        best = min((score for _, score in found), key=lambda score: score.best)
        x = polish(definition, best.best_unit)
        result = definition.evaluate(x)
        report = check(definition, x, result)
        assert result.feasible and report.passed, (problem, report.failures)
        value = result.total_dv_m_s
        table[problem] = {
            "best_known_m_s": value, "x": x,
            "launch_m_s": result.launch_dv_m_s, "flybys_m_s": result.flyby_dv_m_s,
            "insertion_m_s": result.insertion_dv_m_s, "flyby_radius_km": result.flyby_radius_km,
            "largest_leg_miss_km": max(report.leg_miss_km),
            "searches": [{"calls_per_run": args.budget, "first_seed": args.first_seed}]}
        by_run = {method: [reached(score.best) for name, score in found if name == method] for method in args.methods}
        table[problem]["searches"][0] |= {"best_m_s_by_run": by_run, "status_by_run": statuses(by_run)}
        count_agreement(table[problem])
        print(problem, f"{value:.3f}", table[problem]["runs_that_reach_it"], flush=True)
    return {"runs_per_method": args.seeds, "calls_per_run": args.budget, "problems": table}


def count_agreement(entry: dict) -> None:
    limit = entry["best_known_m_s"] * (1.0 + REACHED)
    counts: dict[str, int] = defaultdict(int)
    for search in entry["searches"]:
        for method, values in search["best_m_s_by_run"].items():
            counts[method] += sum(value is not None and value < limit for value in values)
    entry["runs_that_reach_it"] = dict(counts)


def merge(files: list[dict]) -> dict:
    """All searches of each problem together, with the lowest value that any of them found."""
    problems: dict[str, dict] = {}
    for identifier, entry in itertools.chain(*(data["problems"].items() for data in files)):
        known = problems.get(identifier, entry)
        better = min(known, entry, key=lambda one: one["best_known_m_s"])
        searches = [*known["searches"], *entry["searches"]] if identifier in problems else entry["searches"]
        problems[identifier] = {**better, "searches": searches}
        count_agreement(problems[identifier])
    return {**{key: files[0][key] for key in ("python", "platform", "scipy", "pygmo")}, "problems": problems}


def difficulty(args: argparse.Namespace) -> dict:
    """The score of every baseline run at the suite's budget, graded in the sandbox as a search grades it."""
    known = json.loads(args.references.read_text(encoding="utf-8"))["problems"]
    problems = args.problems or list(known)
    judged = Suite(tuple(PROBLEMS[p].problem(GRAVITY_ASSIST_BUDGET) for p in problems),
                   {p: known[p]["best_known_m_s"] for p in problems})
    seeds = {p: [derive_seed("suite-2-difficulty", p, k) for k in range(evolve_suite_draw.BASELINE_SEEDS)]
             for p in problems}
    with Workers(args.workers) as workers:
        result, _ = grade(BASELINES["gravity-assist"].read_text(encoding="utf-8"), judged, seeds, Limits(),
                          workers.run_all)
    if result.rejection:
        raise SystemExit(f"the baseline failed: {result.rejection}")
    return {p: [round(one.quality, 5) for one in result.runs if one.problem == p] for p in problems}


def baselines(args: argparse.Namespace) -> dict:
    checkpoints = tuple(args.budget // share for share in (4, 2, 1))
    problems = args.problems or [member.id for member in FIRST]
    jobs = [(p, m, seed, args.budget, checkpoints) for seed in range(args.seeds) for p in problems for m in METHODS]
    best: dict = {p: {m: [] for m in METHODS} for p in problems}
    with ProcessPoolExecutor(args.workers) as pool:
        for job, score in zip(jobs, pool.map(run, jobs)):
            best[job[0]][job[1]].append([reached(value) for value in score.best_at])
    return {"seeds": args.seeds, "calls": checkpoints, "best_valid_m_s_by_seed_then_calls": best,
            "status_by_seed_then_calls": statuses(best)}


def reached(best: float) -> float | None:
    """The best valid value for a result file, or None when the run had met no valid point by then."""
    return round(best, 2) if math.isfinite(best) else None


def statuses(values):
    """``values`` with each number replaced by ``ok`` and each None by ``undefined``, as in ``science.artifact``."""
    if isinstance(values, dict):
        return {key: statuses(value) for key, value in values.items()}
    if isinstance(values, list):
        return [statuses(value) for value in values]
    return "undefined" if values is None else "ok"


def summarize(data: dict) -> str:
    """Per number of calls: how far each method's median run is above the best-known value, and its rank by group."""
    best = data["best_valid_m_s_by_seed_then_calls"]
    groups = {"calibration": (CASSINI1,), "training": (*suite.FIRST_TRAINING, *suite.SECOND_TRAINING),
              "held-out": (*suite.FIRST_HELD_OUT, *suite.HELD_OUT)}
    groups = {group: [m.id for m in members if m.id in best] for group, members in groups.items()}
    lines = []
    for k, calls in enumerate(data["calls"]):
        lines += ["", f"{calls} calls, {data['seeds']} seeds: percent above the best-known value, median (quartiles), "
                  "and runs that reach it", "", "| problem | " + " | ".join(METHODS) + " |",
                  "|---" * (len(METHODS) + 1) + "|"]
        ranks: dict[str, dict[str, list[int]]] = {}
        for group, members in groups.items():
            ranks[group] = {method: [] for method in METHODS}
            for problem in members:
                gaps = {method: [100.0 * ((math.inf if values[k] is None else values[k]) / BEST_KNOWN[problem] - 1.0)
                                 for values in best[problem][method]]
                        for method in METHODS}
                median = {method: statistics.median(gaps[method]) for method in METHODS}
                cells = []
                for method in METHODS:
                    low, _, high = statistics.quantiles(gaps[method], n=4, method="inclusive")
                    reached = sum(gap < 100.0 * REACHED for gap in gaps[method])
                    cells.append(f"{median[method]:.1f} ({low:.1f} to {high:.1f}) {reached}")
                    ranks[group][method].append(1 + sum(other < median[method] for other in median.values()))
                lines.append(f"| {problem} | " + " | ".join(cells) + " |")
        for group in ("training", "held-out"):
            lines.append(f"| mean rank, {group} | " + " | ".join(
                f"{statistics.mean(ranks[group][method]):.2f}" for method in METHODS) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("references", "baselines", "difficulty"):
        command = commands.add_parser(name)
        if name == "difficulty":
            command.add_argument("--references", type=Path, required=True)
        else:
            command.add_argument("--seeds", type=int, required=True)
            command.add_argument("--budget", type=int, required=True, help="scorer calls per run")
        command.add_argument("--workers", type=int, default=1)
        command.add_argument("--problems", nargs="*", choices=list(PROBLEMS))
        command.add_argument("--out", type=Path, required=True)
        if name == "references":
            command.add_argument("--methods", nargs="*", choices=list(REFERENCE_METHODS),
                                 default=list(REFERENCE_METHODS))
            command.add_argument("--first-seed", type=int, default=0)
    command = commands.add_parser("merge")
    command.add_argument("results", type=Path, nargs="+")
    command.add_argument("--out", type=Path, required=True)
    commands.add_parser("summary").add_argument("results", type=Path)
    args = parser.parse_args()
    if args.command == "summary":
        print(summarize(json.loads(args.results.read_text(encoding="utf-8"))))
        return
    if args.command in ("merge", "difficulty"):
        data = difficulty(args) if args.command == "difficulty" else merge(
            [json.loads(path.read_text(encoding="utf-8")) for path in args.results])
        args.out.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
        return
    import pygmo
    import scipy
    data = {"python": platform.python_version(), "platform": platform.platform(), "scipy": scipy.__version__,
            "pygmo": pygmo.__version__, **(references if args.command == "references" else baselines)(args)}
    args.out.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
