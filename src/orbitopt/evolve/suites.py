"""Named pairs of a training suite and a held-out suite for the command line.

To add one, write a function without arguments that returns ``(train, holdout)`` and put it in ``SUITES``. Its problems
must be picklable, because they are graded in other processes. A resumed or replayed run builds its suites again by
name. It refuses to go on when a problem's bounds, budget or reference changed, but it cannot see that a scorer
changed. The report of a run needs no suite, so a suite may get other problems under its old name.
"""
from __future__ import annotations

import math
from functools import partial
from pathlib import Path

from .fitness import Suite
from .problem import Problem, Score
from .problems import suite as tours

DEMO_BUDGET = 120
GRAVITY_ASSIST_BUDGET = 10_000
SMALL_TOUR_BUDGET = 20_000
"""What `orbitopt solve tour` gives a search at its normal effort."""


def _bowls(id_: str, centre: tuple[float, ...], stretch: float, ripple: float) -> Problem:
    return Problem(id_, (-5.0,) * len(centre), (5.0,) * len(centre), DEMO_BUDGET,
                   partial(_bowl, centre, stretch, ripple))


def _bowl(centre: tuple[float, ...], stretch: float, ripple: float, x: tuple[float, ...]) -> Score:
    """A stretched bowl with cosine ripples. The minimum is 1, at ``centre``."""
    value = 1.0
    for i, (xi, ci) in enumerate(zip(x, centre)):
        d = xi - ci
        value += stretch ** i * d * d + ripple * (1.0 - math.cos(3.0 * d))
    return Score(value)


def demo() -> tuple[Suite, Suite]:
    """Small analytic problems that take milliseconds. They show that the loop works and nothing about orbits."""
    train = (_bowls("bowl-4", (1.3, -2.1, 3.2, -0.6), 3.0, 0.0), _bowls("ripple-3", (-0.7, 2.9, 0.4), 2.0, 3.0))
    holdout = (_bowls("ripple-4", (3.1, -1.7, 0.2, -3.6), 3.0, 2.0),
               _bowls("bowl-5", (-2.2, 0.9, 4.1, -0.3, 1.8), 2.0, 0.5))
    return (Suite(train, {problem.id: 1.0 for problem in train}),
            Suite(holdout, {problem.id: 1.0 for problem in holdout}))


def gravity_assist() -> tuple[Suite, Suite]:
    """Interplanetary tours, 14 to train on and 8 held out. The two suites share no sequence and no launch date with
    each other or with a published tour. A program must also finish on two short tours."""
    return (Suite(tours.training(GRAVITY_ASSIST_BUDGET), tours.TRAINING_BEST_KNOWN_M_S, tours.small(SMALL_TOUR_BUDGET)),
            Suite(tours.held_out(GRAVITY_ASSIST_BUDGET), tours.HELD_OUT_BEST_KNOWN_M_S))


SUITES = {"demo": demo, "gravity-assist": gravity_assist}
BASELINES = {"gravity-assist": Path(__file__).with_name("_baseline_de.py")}
"""The first program of a run, where the plain random walk would be too easy to beat."""
