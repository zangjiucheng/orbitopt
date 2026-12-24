"""Run one search program on a question from several seeds, each in a process of its own."""
from __future__ import annotations

import multiprocessing
import os
import signal
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from multiprocessing.connection import wait
from typing import Iterable, Iterator, Sequence

from orbitopt.evolve.sandbox import Limits, run_candidate
from orbitopt.evolve.suites import BASELINES

from .tour import TourQuestion

BUILT_IN_SOLVER = BASELINES["gravity-assist"].read_text(encoding="utf-8")
"""Differential evolution. Any program with its ``solve(problem)`` interface can take its place."""
CLOSE = 0.01
"""Two seeds agree when their costs differ by less than this share."""


class SolveError(RuntimeError):
    """The search could not run."""


@dataclass(frozen=True)
class SeedResult:
    """Where one seed ended. ``x`` is None when the program gave no answer, and ``reason`` then says why. An answer
    that breaks a limit has an ``x``, and ``valid`` is False."""

    seed: int
    valid: bool
    objective_m_s: float | None
    x: tuple[float, ...] | None
    evaluations: int
    reason: str = ""

    def to_dict(self) -> dict:
        return {**asdict(self), "x": None if self.x is None else list(self.x)}

    @classmethod
    def from_dict(cls, data: dict) -> SeedResult:
        return cls(**{**data, "x": None if data["x"] is None else tuple(data["x"])})


def search(question: TourQuestion, solver: str, seeds: Iterable[int],
           workers: int | None = None) -> Iterator[SeedResult]:
    """Results in the order they finish. Closing the iterator ends the processes that are still running."""
    context = multiprocessing.get_context("spawn")  # no fork, because the caller may have threads
    waiting, running = list(seeds), {}
    workers = workers or _processors()
    try:
        while waiting or running:
            while waiting and len(running) < workers:
                seed = waiting.pop(0)
                here, there = context.Pipe(duplex=False)
                process = context.Process(target=_work, args=(there, question, solver, seed), daemon=True)
                with _no_interrupt():
                    process.start()
                    running[here] = process, seed
                there.close()
            for connection in wait(list(running)):
                process, seed = running.pop(connection)
                try:
                    message = connection.recv()
                except EOFError:
                    message = "its process ended without a result"
                connection.close()
                process.join()
                if isinstance(message, str):
                    raise SolveError(f"seed {seed}: {message}")
                yield message
    finally:
        for process, _ in running.values():
            process.terminate()
        for process, _ in running.values():
            process.join()


@contextmanager
def _no_interrupt() -> Iterator[None]:
    """Hold Ctrl-C back until a process is started and noted. The process inherits this and never sees Ctrl-C."""
    if not hasattr(signal, "pthread_sigmask"):
        yield
        return
    before = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)


def _work(connection, question: TourQuestion, solver: str, seed: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, _leave)
    try:
        connection.send(run_seed(question, solver, seed))
    except Exception as error:  # noqa: BLE001 -- the parent reports it
        connection.send(f"{type(error).__name__}: {error}")


def _leave(*_) -> None:
    raise SystemExit(1)  # unwinds run_candidate, which kills its sandboxed child


def run_seed(question: TourQuestion, solver: str, seed: int) -> SeedResult:
    # The limits only stop a program that hangs. The number of evaluations is what ends a normal run.
    seconds = 60 + question.evaluations // 250
    run = run_candidate(solver, question.problem(), Limits(cpu_s=seconds, wall_s=2.0 * seconds), seed)
    if run.score is None:
        return SeedResult(seed, False, None, None, run.evaluations, f"{run.reason.value}: {run.detail}")
    return SeedResult(seed, run.score.valid, run.score.objective, run.x, run.evaluations, run.score.reason)


def best(results: Sequence[SeedResult]) -> SeedResult | None:
    """The cheapest valid result; the lowest seed when two are equal."""
    return min((result for result in results if result.valid), key=lambda r: (r.objective_m_s, r.seed), default=None)


def agreement(results: Sequence[SeedResult]) -> dict:
    """How far independent searches of the same question ended up in the same place.

    Agreement is weak evidence. On ESA's Cassini1 a third of the seeds meet at 5303 m/s, 8% above the best known route.
    """
    costs = sorted(result.objective_m_s for result in results if result.valid)
    if not costs:
        return {"seeds": len(results), "valid": 0, "close": 0, "text":
                f"None of the {len(results)} searches found a route that keeps the limits."}
    close = sum(cost <= costs[0] * (1.0 + CLOSE) for cost in costs)
    found = f"{close} of {len(results)} searches ended within {CLOSE:.0%} of the lowest cost found"
    if close == 1:
        text = f"Only {found}. A cheaper route may well exist. More effort may find it."
    elif 2 * close < len(results):
        text = f"{found}, and the rest stopped higher. A cheaper route may exist. More effort may find it."
    else:
        text = f"{found}. That is a good sign and not a proof, because searches can agree on the same dead end."
    return {"seeds": len(results), "valid": len(costs), "close": close, "best_m_s": costs[0],
            "median_m_s": costs[(len(costs) - 1) // 2], "worst_m_s": costs[-1], "text": text}


def _processors() -> int:
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)) - 1)
    return max(1, (os.cpu_count() or 2) - 1)
