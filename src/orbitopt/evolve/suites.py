"""Named pairs of a training suite and a held-out suite for the command line.

To add one, write a function without arguments that returns ``(train, holdout)`` and put it in ``SUITES``. A resumed
or replayed run builds its suites again by name. It refuses to go on when a problem's bounds, budget or reference
changed, but it cannot see that a scorer changed.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .fitness import Suite
from .problem import Problem, Score
from .problems import cassini1

DEMO_BUDGET = 120
CASSINI1_BUDGET = 5000
LATE_REFERENCE_M_S = 11290.95
"""The best of 32 differential evolution runs of 500,000 scorer calls each. 25 of them found it. Not a proven
optimum and not a published value."""


def _bowls(id_: str, centre: tuple[float, ...], stretch: float, ripple: float) -> Problem:
    """A stretched bowl with cosine ripples. The minimum is 1, at ``centre``."""

    def score(x):
        value = 1.0
        for i, (xi, ci) in enumerate(zip(x, centre)):
            d = xi - ci
            value += stretch ** i * d * d + ripple * (1.0 - math.cos(3.0 * d))
        return Score(value)

    return Problem(id_, (-5.0,) * len(centre), (5.0,) * len(centre), DEMO_BUDGET, score)


def demo() -> tuple[Suite, Suite]:
    """Small analytic problems that take milliseconds. They show that the loop works and nothing about orbits."""
    train = (_bowls("bowl-4", (1.3, -2.1, 3.2, -0.6), 3.0, 0.0), _bowls("ripple-3", (-0.7, 2.9, 0.4), 2.0, 3.0))
    holdout = (_bowls("ripple-4", (3.1, -1.7, 0.2, -3.6), 3.0, 2.0),
               _bowls("bowl-5", (-2.2, 0.9, 4.1, -0.3, 1.8), 2.0, 0.5))
    return (Suite(train, {problem.id: 1.0 for problem in train}),
            Suite(holdout, {problem.id: 1.0 for problem in holdout}))


def cassini1_windows() -> tuple[Suite, Suite]:
    """Cassini1 with its launch window cut in two: launch before MJD2000 -500 for training, after it held out.

    ESA's best solution, 4930.7 m/s, launches in the first half, so an answer copied from it is out of bounds in the
    second. One held-out problem of the same kind is a weak test.
    """
    whole = cassini1.problem(CASSINI1_BUDGET)
    split = -500.0
    early = replace(whole, id="cassini1-early", upper=(split, *whole.upper[1:]))
    late = replace(whole, id="cassini1-late", lower=(split, *whole.lower[1:]))
    return Suite((early,), {early.id: 4930.7}), Suite((late,), {late.id: LATE_REFERENCE_M_S})


SUITES = {"demo": demo, "cassini1": cassini1_windows}
