"""How good a search program is, as one number that compares across problems.

Every run ends with a quality:

* A rejected run (crash, limit, bad vector, no answer) counts 0.
* An invalid answer counts between 0 and 0.1. It gets more the closer its broken constraints are to being met, and
  its objective is ignored, so a low objective cannot buy back a broken constraint.
* A valid answer counts ``0.1 + 0.9 / (1 + gap)``, where ``gap = (objective - reference) / |reference|``. Matching the
  reference gives 1. Beating it goes on with the same slope, up to 1.9.

So any valid answer beats any invalid one, and any invalid one with a measured violation beats a rejection. Dividing
by the reference is what makes problems of different size comparable. It needs an objective whose zero means
something, such as a delta-v.

A problem's quality is the median over its seeds, the lower one of two middle values. With three or more seeds one
lucky run cannot raise it. Fitness is the mean over the problems, so doing well on one problem of five is worth a
fifth.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, replace
from statistics import mean, median_low
from typing import Callable, Iterable, Mapping, Sequence

from .coverage import Block, Trace, never_ran
from .problem import Problem, Reason, Score
from .sandbox import Limits, run_candidate

INVALID_CREDIT = 0.1
SCORER_ERROR = "scorer_error"
"""The trusted scorer raised on the program's vector. The run counts 0, and the scorer needs a fix."""
LOG_KEPT = 2000
CURVE_SHARES = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0)
"""The shares of the evaluation budget at which ``Run.curve`` is read."""
SETTLED = 0.005
"""A run has settled once the quality of its best evaluation will not rise by more than this."""


@dataclass(frozen=True)
class Suite:
    """Problems to grade on, with a reference objective for each problem id: the best known value, or any fixed value
    of a good solution. All of a suite is trusted.

    ``must_finish`` are problems that only have to end with an answer in time. They have no score. Put problems there
    that people will use a program on and that are too easy to rank programs.
    """

    problems: tuple[Problem, ...]
    references: Mapping[str, float]
    must_finish: tuple[Problem, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "problems", tuple(self.problems))
        object.__setattr__(self, "must_finish", tuple(self.must_finish))
        ids = [problem.id for problem in self.problems]
        every_id = ids + [problem.id for problem in self.must_finish]
        if not ids or len(set(every_id)) != len(every_id):
            raise ValueError("a suite needs problems with different ids")
        if set(self.references) != set(ids):
            raise ValueError(f"references must name exactly the problems {sorted(ids)}")
        object.__setattr__(self, "references", {id_: float(self.references[id_]) for id_ in ids})
        if not all(math.isfinite(value) and value != 0 for value in self.references.values()):
            raise ValueError("a reference objective must be finite and not zero, because gaps are relative to it")

    def with_budget_share(self, share: float) -> Suite:
        """The same problems with a smaller evaluation budget."""
        def smaller(problems):
            return tuple(replace(problem, budget=max(1, int(problem.budget * share))) for problem in problems)

        return replace(self, problems=smaller(self.problems), must_finish=smaller(self.must_finish))

    @property
    def finish_check(self) -> Suite | None:
        """``must_finish`` as a suite of its own. Its scores mean nothing, so any reference will do."""
        return Suite(self.must_finish, {problem.id: 1.0 for problem in self.must_finish}) if self.must_finish else None

    def scorer_calls(self, runs: int) -> int:
        """The most scorer calls ``runs`` runs per problem can make: the budgets plus one final score per run."""
        return runs * sum(problem.budget + 1 for problem in self.problems)

    def finish_calls(self, runs: int) -> int:
        """The same for ``must_finish``."""
        return runs * sum(problem.budget + 1 for problem in self.must_finish)

    def describe(self) -> list[dict]:
        return [{"id": problem.id, "lower": list(problem.lower), "upper": list(problem.upper),
                 "budget": problem.budget, "reference": self.references.get(problem.id)}
                for problem in (*self.problems, *self.must_finish)]


@dataclass(frozen=True)
class Run:
    """One graded run. ``detail`` never holds text the program wrote, so it may be shown to a model.

    ``curve`` is the quality of the best evaluation so far at each of ``CURVE_SHARES`` of the budget, and ``settled_at``
    the evaluation after which it gained nothing that matters. The scorer's side records both. They are empty for a
    rejected run and in a run directory of the first format.
    """

    problem: str
    seed: int
    reason: str
    detail: str
    valid: bool
    objective: float | None
    gap: float | None
    quality: float
    scorer_calls: int
    x: tuple[float, ...] | None
    curve: tuple[float, ...] = ()
    settled_at: int | None = None

    @property
    def rejected(self) -> bool:
        return self.reason != Reason.SCORED.value

    def to_dict(self) -> dict:
        return {**asdict(self), "x": None if self.x is None else list(self.x)}

    @classmethod
    def from_dict(cls, data: dict) -> Run:
        return cls(**{**data, "x": None if data["x"] is None else tuple(data["x"]),
                      "curve": tuple(data.get("curve", ()))})


@dataclass(frozen=True)
class Grade:
    runs: tuple[Run, ...]

    def __add__(self, other: Grade) -> Grade:
        """Both grades pooled: every run counts the same."""
        return Grade(self.runs + other.runs)

    @property
    def by_problem(self) -> dict[str, float]:
        qualities: dict[str, list[float]] = {}
        for run in self.runs:
            qualities.setdefault(run.problem, []).append(run.quality)
        return {problem: median_low(values) for problem, values in qualities.items()}

    @property
    def fitness(self) -> float:
        return mean(self.by_problem.values())

    @property
    def rejection(self) -> Run | None:
        """The first rejected run."""
        return next((run for run in self.runs if run.rejected), None)

    @property
    def scorer_calls(self) -> int:
        return sum(run.scorer_calls for run in self.runs)


def relative_gap(objective: float, reference: float) -> float:
    return (objective - reference) / abs(reference)


def quality(score: Score, reference: float) -> float:
    if not score.valid:
        broken = [amount for amount in score.violations.values() if amount > 0]
        return INVALID_CREDIT / (1.0 + sum(map(math.log1p, broken))) if broken else 0.0
    gap = relative_gap(score.objective, reference)
    return INVALID_CREDIT + (1.0 - INVALID_CREDIT) * (1.0 / (1.0 + gap) if gap >= 0 else 1.0 + min(-gap, 1.0))


def derive_seed(*parts: object) -> int:
    """A 48-bit seed that depends on every part, the same on every machine and Python version."""
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:6], "big")


@dataclass(frozen=True)
class Job:
    """One run to be graded. It must be picklable to be graded in another process."""

    source: str
    problem: Problem
    reference: float
    seed: int
    limits: Limits
    trace: bool = False


@dataclass(frozen=True)
class Finished:
    """``log`` is the program's output and ``idle`` its claim about blocks that did not run. Both are untrusted."""

    run: Run
    log: str = ""
    idle: frozenset[Block] | None = None


RunAll = Callable[[Sequence[Job]], "list[Finished]"]


def one_by_one(jobs: Sequence[Job]) -> list[Finished]:
    return [run_job(job) for job in jobs]


def _jobs(source: str, suite: Suite, seeds: Mapping[str, Iterable[int]], limits: Limits, trace: bool) -> list[Job]:
    return [Job(source, problem, suite.references[problem.id], seed, limits, trace)
            for problem in suite.problems for seed in seeds[problem.id]]


def grade(source: str, suite: Suite, seeds: Mapping[str, Iterable[int]], limits: Limits,
          run_all: RunAll = one_by_one) -> tuple[Grade, str]:
    """Run ``source`` on every problem with that problem's ``seeds``. Also returns the end of the first rejected run's
    output, which is untrusted text for a person to read. ``run_all`` may be ``Workers.run_all``."""
    results = run_all(_jobs(source, suite, seeds, limits, trace=False))
    log = next((result.log for result in results if result.run.rejected and result.log), "")
    return Grade(tuple(result.run for result in results)), log[-LOG_KEPT:]


def trace(source: str, suite: Suite, seeds: Mapping[str, Iterable[int]], limits: Limits,
          run_all: RunAll = one_by_one) -> Trace:
    """Run ``source`` again to learn which of its blocks never run. The scores of these runs are not used."""
    results = run_all(_jobs(source, suite, seeds, limits, trace=True))
    reports = [result.idle for result in results if result.idle is not None]
    return Trace(len(reports), never_ran(reports), sum(result.run.scorer_calls for result in results))


class _ScorerFailed(Exception):
    pass


def run_job(job: Job) -> Finished:
    """Grade one run in this process."""
    problem, evaluated, best = job.problem, 0, -math.inf
    improvements: list[tuple[int, float]] = []

    def score(x):
        nonlocal evaluated, best
        try:
            result = problem.score(x)
            value = quality(result, job.reference)
        except Exception as error:
            raise _ScorerFailed(f"{type(error).__name__}: {error}") from error
        evaluated += 1
        if value > best and evaluated <= problem.budget:
            best = value
            improvements.append((evaluated, value))
        return result

    def rejected(reason: str, detail: str, calls: int) -> Run:
        return Run(problem.id, job.seed, reason, detail, False, None, None, 0.0, calls, None)

    try:
        result = run_candidate(job.source, replace(problem, score=score), job.limits, job.seed, job.trace)
    except _ScorerFailed as error:  # how many calls came before is not known, so the whole budget is charged
        return Finished(rejected(SCORER_ERROR, "the scorer failed on a vector of this program", problem.budget + 1),
                        str(error))
    if result.score is None:
        detail = where_it_failed(result.log) if result.reason is Reason.CANDIDATE_ERROR else result.detail
        return Finished(rejected(result.reason.value, detail, result.evaluations), result.log)
    objective = result.score.objective
    progress = [(at, value) for at, value in improvements if at <= result.evaluations]
    curve = tuple(max((value for at, value in progress if at <= share * problem.budget), default=0.0)
                  for share in CURVE_SHARES)
    settled_at = next((at for at, value in progress if value >= progress[-1][1] - SETTLED), None)
    run = Run(problem.id, job.seed, result.reason.value, result.score.reason, result.score.valid, objective,
              None if objective is None else relative_gap(objective, job.reference),
              quality(result.score, job.reference), result.evaluations + 1, result.x, curve, settled_at)
    return Finished(run, result.log, result.idle)


def where_it_failed(log: str) -> str:
    """The exception type and line number at the end of a traceback, and nothing else of it.

    A program controls its whole log and can put paths of this machine there. Only the name of a built-in exception
    and a line number get through.
    """
    import builtins
    import re

    name = log.strip().rpartition("\n")[2].partition(":")[0].strip()
    kind = getattr(builtins, name, None) if name.isidentifier() else None
    known = isinstance(kind, type) and issubclass(kind, BaseException)
    lines = re.findall(r'^  File "candidate\.py", line (\d{1,6})\b', log, re.MULTILINE)
    return (name if known else "it ended with an error") + (f" at line {int(lines[-1])}" if lines else "")
