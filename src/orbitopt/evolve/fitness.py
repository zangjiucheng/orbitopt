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
from typing import Iterable, Mapping

from .problem import Problem, Reason, Score
from .sandbox import Limits, run_candidate

INVALID_CREDIT = 0.1
SCORER_ERROR = "scorer_error"
"""The trusted scorer raised on the program's vector. The run counts 0, and the scorer needs a fix."""
LOG_KEPT = 2000


@dataclass(frozen=True)
class Suite:
    """Problems to grade on, with a reference objective for each problem id: the best known value, or any fixed value
    of a good solution. All of a suite is trusted."""

    problems: tuple[Problem, ...]
    references: Mapping[str, float]

    def __post_init__(self):
        object.__setattr__(self, "problems", tuple(self.problems))
        ids = [problem.id for problem in self.problems]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("a suite needs problems with different ids")
        if set(self.references) != set(ids):
            raise ValueError(f"references must name exactly the problems {sorted(ids)}")
        object.__setattr__(self, "references", {id_: float(self.references[id_]) for id_ in ids})
        if not all(math.isfinite(value) and value != 0 for value in self.references.values()):
            raise ValueError("a reference objective must be finite and not zero, because gaps are relative to it")

    def with_budget_share(self, share: float) -> Suite:
        """The same problems with a smaller evaluation budget."""
        return replace(self, problems=tuple(replace(problem, budget=max(1, int(problem.budget * share)))
                                            for problem in self.problems))

    def scorer_calls(self, runs: int) -> int:
        """The most scorer calls ``runs`` runs per problem can make: the budgets plus one final score per run."""
        return runs * sum(problem.budget + 1 for problem in self.problems)

    def describe(self) -> list[dict]:
        return [{"id": problem.id, "lower": list(problem.lower), "upper": list(problem.upper),
                 "budget": problem.budget, "reference": self.references[problem.id]} for problem in self.problems]


@dataclass(frozen=True)
class Run:
    """One graded run. ``detail`` never holds text the program wrote, so it may be shown to a model."""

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

    @property
    def rejected(self) -> bool:
        return self.reason != Reason.SCORED.value

    def to_dict(self) -> dict:
        return {**asdict(self), "x": None if self.x is None else list(self.x)}

    @classmethod
    def from_dict(cls, data: dict) -> Run:
        return cls(**{**data, "x": None if data["x"] is None else tuple(data["x"])})


@dataclass(frozen=True)
class Grade:
    runs: tuple[Run, ...]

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


def grade(source: str, suite: Suite, seeds: Mapping[str, Iterable[int]], limits: Limits,
          stop_at_rejection: bool = False) -> tuple[Grade, str]:
    """Run ``source`` on every problem with that problem's ``seeds``. Also returns the end of the first rejected run's
    output, which is untrusted text for a person to read."""
    runs, log = [], ""
    for problem in suite.problems:
        for seed in seeds[problem.id]:
            run, output = _run(source, problem, suite.references[problem.id], seed, limits)
            if run.rejected and not log:
                log = output[-LOG_KEPT:]
            runs.append(run)
            if run.rejected and stop_at_rejection:
                return Grade(tuple(runs)), log
    return Grade(tuple(runs)), log


class _ScorerFailed(Exception):
    pass


def _run(source: str, problem: Problem, reference: float, seed: int, limits: Limits) -> tuple[Run, str]:
    def score(x):
        try:
            return problem.score(x)
        except Exception as error:
            raise _ScorerFailed(f"{type(error).__name__}: {error}") from error

    def rejected(reason: str, detail: str, calls: int) -> Run:
        return Run(problem.id, seed, reason, detail, False, None, None, 0.0, calls, None)

    try:
        result = run_candidate(source, replace(problem, score=score), limits, seed)
    except _ScorerFailed as error:  # how many calls came before is not known, so the whole budget is charged
        return rejected(SCORER_ERROR, "the scorer failed on a vector of this program", problem.budget + 1), str(error)
    if result.score is None:
        detail = where_it_failed(result.log) if result.reason is Reason.CANDIDATE_ERROR else result.detail
        return rejected(result.reason.value, detail, result.evaluations), result.log
    objective = result.score.objective
    return Run(problem.id, seed, result.reason.value, result.score.reason, result.score.valid, objective,
               None if objective is None else relative_gap(objective, reference), quality(result.score, reference),
               result.evaluations + 1, result.x), result.log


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
