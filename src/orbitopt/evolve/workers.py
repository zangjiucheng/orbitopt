"""Grade runs in parallel processes, with the result that one process would give.

Each worker is a trusted process that scores one sandboxed program at a time. Results come back in the order of the
jobs. On a busy machine a run can be slow enough to meet its wall limit, or its CPU limit when two runs share a core. A
run that ends on a limit beside others is therefore repeated alone, and only the second verdict counts.

Once a run alone confirms the limit, the program is taken to hang, and its other runs in the same call that ended on
that limit are not repeated: each would take the whole limit again. So the number of workers can matter for a program
that hangs on one seed and is just within the limit on another. Honest runs are far from that: of 36,000 runs of the
first model-written programs, 99% used less than 0.6 s of their 10 s.
"""
from __future__ import annotations

import multiprocessing
import os
import signal
import threading
from concurrent.futures import ProcessPoolExecutor
from typing import Sequence

from .fitness import Finished, Job, one_by_one, run_job
from .problem import Reason

TIME_LIMITS = (Reason.CPU_LIMIT.value, Reason.WALL_LIMIT.value)


def default_count() -> int:
    """Half of the cores this process may use: a run keeps its program and its scorer busy in turn."""
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, cores // 2)


class Workers:
    """``count`` processes, started when the first jobs arrive. With a count of 1 everything runs in this process.

    ``repeated_scorer_calls`` counts the scorer calls of runs whose first verdict was thrown away.
    """

    def __init__(self, count: int = 1):
        if count < 1:
            raise ValueError("the number of workers must be positive")
        self.count = count
        self.repeated_scorer_calls = 0
        self._pool: ProcessPoolExecutor | None = None

    def __enter__(self) -> Workers:
        return self

    def __exit__(self, *exc) -> None:
        if self._pool:
            self._pool.shutdown(cancel_futures=True)

    def run_all(self, jobs: Sequence[Job]) -> list[Finished]:
        if self.count == 1 or len(jobs) < 2:
            return one_by_one(jobs)
        if self._pool is None:
            # Spawned on every platform: a fork would copy this process's threads and locks in an unknown state.
            self._pool = ProcessPoolExecutor(self.count, multiprocessing.get_context("spawn"), _start_worker)
        results, hangs = list(self._pool.map(run_job, jobs)), set()
        for number, result in enumerate(results):
            reason = result.run.reason
            if reason in TIME_LIMITS and reason not in hangs:
                self.repeated_scorer_calls += result.run.scorer_calls
                results[number] = run_job(jobs[number])
                if results[number].run.reason == reason:
                    hangs.add(reason)
        return results


def _start_worker() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent handles Ctrl-C and stops the pool
    threading.Thread(target=_die_with_the_parent, daemon=True).start()


def _die_with_the_parent() -> None:
    """A pool's workers would otherwise wait for jobs forever after the parent is killed."""
    multiprocessing.parent_process().join()
    os._exit(1)
