#!/usr/bin/env python3
"""Cassini1 without an LLM: random search and two standard optimizers on equal evaluation budgets.

Every run minimizes ``gtop_objective_m_s`` and spends exactly the same number of scorer calls. SciPy's
differential evolution restarts with a new population when it converges early; dual annealing restarts by itself.
Settings are SciPy's defaults apart from the iteration limit, so the table shows what an untuned optimizer reaches,
not the best an optimizer can do. ``de-tight`` only lowers ``tol`` to 1e-8, so a population restarts later.

    PYTHONPATH=src python benchmarks/bench_evolve_cassini1_baseline.py --seeds 30 --budget 500000 --workers 24 \
        --out benchmarks/results/evolve-cassini1-baseline/runs.json
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from orbitopt.evolve.problems import cassini1

LOWER, UPPER = (np.array(side) for side in cassini1.BOUNDS)
ESA_BEST_M_S = 4930.75
"""Anything below this is printed as 4.9307 km/s or better."""
WITHIN_ONE_PERCENT_M_S = 4980.0


class BudgetSpent(Exception):
    pass


class Counter:
    """Scores points of the unit cube, remembers the best, and stops the optimizer when the budget is spent."""

    def __init__(self, budget: int, checkpoints: tuple[int, ...]):
        self.budget, self.checkpoints = budget, checkpoints
        self.calls = 0
        self.best = float("inf")
        self.best_x: list[float] = []
        self.best_at: dict[int, float] = {}

    def __call__(self, unit: np.ndarray) -> float:
        if self.calls == self.budget:
            raise BudgetSpent
        x = np.clip(LOWER + np.clip(unit, 0.0, 1.0) * (UPPER - LOWER), LOWER, UPPER).tolist()
        value = cassini1.evaluate(x).gtop_objective_m_s
        self.calls += 1
        if value < self.best:
            self.best, self.best_x = value, x
        if self.calls in self.checkpoints:
            self.best_at[self.calls] = self.best
        return value


def random_search(score: Counter, rng: np.random.Generator) -> None:
    while True:
        score(rng.random(6))


def differential_evolution(score: Counter, rng: np.random.Generator, **settings: float) -> None:
    from scipy.optimize import differential_evolution as minimize
    while True:
        minimize(score, [(0.0, 1.0)] * 6, seed=int(rng.integers(2**31)), maxiter=10**9, **settings)


def patient_differential_evolution(score: Counter, rng: np.random.Generator) -> None:
    differential_evolution(score, rng, tol=1e-8)


def dual_annealing(score: Counter, rng: np.random.Generator) -> None:
    from scipy.optimize import dual_annealing as minimize
    while True:
        minimize(score, [(0.0, 1.0)] * 6, seed=int(rng.integers(2**31)), maxiter=10**6, maxfun=10**9)


METHODS = {"random": random_search, "de": differential_evolution, "de-tight": patient_differential_evolution,
           "annealing": dual_annealing}


def run(job: tuple[str, int, int, tuple[int, ...]]) -> dict:
    method, seed, budget, checkpoints = job
    score = Counter(budget, checkpoints)
    started = time.perf_counter()
    try:
        METHODS[method](score, np.random.default_rng(seed))
    except BudgetSpent:
        pass
    result = cassini1.evaluate(score.best_x)
    return {"method": method, "seed": seed, "calls": score.calls, "seconds": time.perf_counter() - started,
            "best_at": {str(calls): value for calls, value in score.best_at.items()}, "x": score.best_x,
            "total_dv_m_s": result.total_dv_m_s, "feasible": result.feasible,
            "violation_km": result.flyby_radius_violation_km}


def summarize(runs: list[dict], checkpoints: tuple[int, ...]) -> str:
    lines = ["| method | calls | seeds | reaches 4.9307 | within 1% | best | median | quartiles | worst |",
             "|---|---|---|---|---|---|---|---|---|"]
    for method in METHODS:
        for calls in checkpoints:
            values = sorted(r["best_at"][str(calls)] for r in runs if r["method"] == method)
            low, _, high = statistics.quantiles(values, n=4, method="inclusive")
            lines.append(
                f"| {method} | {calls} | {len(values)} | {sum(v < ESA_BEST_M_S for v in values)} "
                f"| {sum(v < WITHIN_ONE_PERCENT_M_S for v in values)} | {values[0]:.2f} "
                f"| {statistics.median(values):.2f} | {low:.2f} to {high:.2f} | {values[-1]:.2f} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--budget", type=int, default=200_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checkpoints = tuple(args.budget // share for share in (20, 4, 1))
    jobs = [(method, seed, args.budget, checkpoints) for seed in range(args.seeds) for method in METHODS]
    with ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(run, jobs))
    assert all(r["calls"] == args.budget for r in runs)
    args.out.write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform(),
                                    "budget": args.budget, "runs": runs}, indent=1) + "\n", encoding="utf-8")
    print(summarize(runs, checkpoints))


if __name__ == "__main__":
    main()
