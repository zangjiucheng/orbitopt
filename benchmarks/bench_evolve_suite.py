#!/usr/bin/env python3
"""The gravity-assist suite without an LLM: best-known values, and standard optimizers on equal budgets.

``references`` runs long searches, polishes the best valid trajectory of each problem and stops unless the
independent check passes it. ``baselines`` gives each method the budget a candidate program gets. ``summary`` prints
the tables from its output. Copy new references into ``suite.py`` by hand.

Settings are the library defaults except where METHODS says otherwise. An optimizer that converges early restarts
with a new population, so every run spends its whole budget. What counts is the best valid point a run evaluated.

Needs SciPy and pygmo. Without the two thread limits every worker takes two cores.

    export PYTHONPATH=$PWD/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    OUT=results/evolve-suite
    cd benchmarks
    python bench_evolve_suite.py references --seeds 24 --budget 1000000 --workers 32 --out $OUT/references.json
    python bench_evolve_suite.py baselines --seeds 30 --budget 20000 --workers 32 --out $OUT/baselines.json
    python bench_evolve_suite.py summary $OUT/baselines.json
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np

from orbitopt.evolve.problems import suite
from orbitopt.evolve.problems.cassini1 import CASSINI1
from orbitopt.evolve.problems.gravity_assist import GravityAssist

ESA_CASSINI1_M_S = 4930.7
"""ESA's published value. The searches never see it; ``references`` shows whether they find it."""
PROBLEMS = {member.id: member for member in (CASSINI1, *suite.TRAINING, *suite.HELD_OUT)}
BEST_KNOWN = {CASSINI1.id: ESA_CASSINI1_M_S, **suite.TRAINING_BEST_KNOWN_M_S, **suite.HELD_OUT_BEST_KNOWN_M_S}
REACHED = 1e-4
"""A run reaches a value when it ends within this fraction of it."""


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
    problems = args.problems or list(PROBLEMS)
    jobs = [(p, m, seed, args.budget, ()) for seed in range(args.seeds) for p in problems for m in REFERENCE_METHODS]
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
            "runs_that_reach_it": {
                method: sum(score.best < value * (1.0 + REACHED) for name, score in found if name == method)
                for method in REFERENCE_METHODS}}
        print(problem, f"{value:.3f}", table[problem]["runs_that_reach_it"], flush=True)
    return {"runs_per_method": args.seeds, "calls_per_run": args.budget, "problems": table}


def baselines(args: argparse.Namespace) -> dict:
    checkpoints = tuple(args.budget // share for share in (4, 2, 1))
    problems = args.problems or list(PROBLEMS)
    jobs = [(p, m, seed, args.budget, checkpoints) for seed in range(args.seeds) for p in problems for m in METHODS]
    best: dict = {p: {m: [] for m in METHODS} for p in problems}
    with ProcessPoolExecutor(args.workers) as pool:
        for job, score in zip(jobs, pool.map(run, jobs)):
            best[job[0]][job[1]].append([round(value, 2) for value in score.best_at])
    return {"seeds": args.seeds, "calls": checkpoints, "best_valid_m_s_by_seed_then_calls": best}


def summarize(data: dict) -> str:
    """Per number of calls: how far each method's median run is above the best-known value, and its rank by group."""
    groups = {"calibration": [CASSINI1.id], "training": [m.id for m in suite.TRAINING],
              "held-out": [m.id for m in suite.HELD_OUT]}
    best = data["best_valid_m_s_by_seed_then_calls"]
    lines = []
    for k, calls in enumerate(data["calls"]):
        lines += ["", f"{calls} calls, {data['seeds']} seeds: percent above the best-known value, median (quartiles), "
                  "and runs that reach it", "", "| problem | " + " | ".join(METHODS) + " |",
                  "|---" * (len(METHODS) + 1) + "|"]
        ranks: dict[str, dict[str, list[int]]] = {}
        for group, members in groups.items():
            ranks[group] = {method: [] for method in METHODS}
            for problem in members:
                gaps = {method: [100.0 * (values[k] / BEST_KNOWN[problem] - 1.0) for values in best[problem][method]]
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
    for name in ("references", "baselines"):
        command = commands.add_parser(name)
        command.add_argument("--seeds", type=int, required=True)
        command.add_argument("--budget", type=int, required=True, help="scorer calls per run")
        command.add_argument("--workers", type=int, default=1)
        command.add_argument("--problems", nargs="*", choices=list(PROBLEMS))
        command.add_argument("--out", type=Path, required=True)
    commands.add_parser("summary").add_argument("results", type=Path)
    args = parser.parse_args()
    if args.command == "summary":
        print(summarize(json.loads(args.results.read_text(encoding="utf-8"))))
        return
    import pygmo
    import scipy
    data = {"python": platform.python_version(), "platform": platform.platform(), "scipy": scipy.__version__,
            "pygmo": pygmo.__version__, **(references if args.command == "references" else baselines)(args)}
    args.out.write_text(json.dumps(data) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
