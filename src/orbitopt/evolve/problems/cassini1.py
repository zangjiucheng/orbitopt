"""Cassini1 of ESA's Global Trajectory Optimisation Problems (GTOP) database.

Earth, Venus, Venus, Earth, Jupiter, Saturn with impulses only at the planets. The decision vector is
``[t0, T1, T2, T3, T4, T5]``: launch in MJD2000 days, then the five leg durations in days.

Written from the published definition (https://act.esa.int/projects/gtop/cassini1/) and the constants in ESA's
reference files. Those files are for research use only, so no code was copied from them. ``gravity_assist.py`` lists
the choices that make pykep's Cassini1 score the same vectors differently.

ESA publishes the best solution, so a language model may know it. Use this problem to calibrate, and ``suite.py`` to
compare search algorithms.
"""
from __future__ import annotations

from orbitopt.evolve.problems.gravity_assist import (
    AU_KM,
    DAY_S,
    MU_PLANET,
    MU_SUN,
    GravityAssist,
    Leg,
    Trajectory as Cassini1Result,
    planet_state,
)

__all__ = [
    "AU_KM", "BOUNDS", "CASSINI1", "DAY_S", "FLYBY_MIN_RADIUS_KM", "FLYBY_PENALTY_KM_S_PER_KM",
    "INSERTION_ECCENTRICITY", "INSERTION_PERICENTRE_KM", "MU_PLANET", "MU_SUN", "SEQUENCE", "Cassini1Result", "Leg",
    "evaluate", "planet_state", "problem", "score",
]

SEQUENCE = ("earth", "venus", "venus", "earth", "jupiter", "saturn")

FLYBY_MIN_RADIUS_KM = (6351.8, 6351.8, 6778.1, 671492.0)
"""ESA's problem page and MATLAB problem file. The C++ toolbox has 600000 km for Jupiter."""
FLYBY_PENALTY_KM_S_PER_KM = (0.01, 0.01, 0.01, 0.001)

INSERTION_PERICENTRE_KM = 108950.0
INSERTION_ECCENTRICITY = 0.98

CASSINI1 = GravityAssist(
    id="gtop-cassini1",
    sequence=SEQUENCE,
    launch_window=(-1000.0, 0.0),
    leg_days=((30.0, 400.0), (100.0, 470.0), (30.0, 400.0), (400.0, 2000.0), (1000.0, 6000.0)),
    flyby_min_radius_km=FLYBY_MIN_RADIUS_KM,
    flyby_penalty_km_s_per_km=FLYBY_PENALTY_KM_S_PER_KM,
    arrival_pericentre_km=INSERTION_PERICENTRE_KM,
    arrival_eccentricity=INSERTION_ECCENTRICITY,
)
BOUNDS = CASSINI1.bounds

evaluate = CASSINI1.evaluate
score = CASSINI1.score
problem = CASSINI1.problem
