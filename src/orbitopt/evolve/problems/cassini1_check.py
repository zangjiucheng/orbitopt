"""The independent check of ``gravity_assist_check.py`` for Cassini1."""
from __future__ import annotations

from typing import Sequence

from orbitopt.evolve.problems import gravity_assist_check
from orbitopt.evolve.problems.cassini1 import CASSINI1, Cassini1Result
from orbitopt.evolve.problems.gravity_assist_check import TrajectoryCheck as Cassini1Check


def check(x: Sequence[float], result: Cassini1Result) -> Cassini1Check:
    """Compare ``result`` with an independent reconstruction of the trajectory for ``x``."""
    return gravity_assist_check.check(CASSINI1, x, result)
