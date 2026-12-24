"""Gravity-assist problems that show whether a search algorithm is better in general.

``training`` problems are for developing an algorithm. ``held_out`` problems are for judging the finished one, and
nothing about them may reach whatever writes the algorithm. The groups share no planet sequence and no launch date,
and neither shares one with Cassini1, whose best solution is published.

Give each run 10000 evaluations. The median run of every standard optimizer then ends above the best-known value on
every problem, by up to 46% for the best of them, and some run comes within 4%.

The launch windows and arrival orbits were drawn at random and are nobody's mission. A best-known value is the lowest
that long searches found, not a proven minimum. ``benchmarks/bench_evolve_suite.py`` made them, and
``benchmarks/results/evolve-suite/references.json`` holds the solutions.
"""
from __future__ import annotations

from typing import Mapping

from orbitopt.evolve.problem import Problem
from orbitopt.evolve.problems.gravity_assist import GravityAssist

# Lowest flyby pericentre (km) and its penalty (km/s per km). Venus, Earth and Jupiter are Cassini1's. Mercury and
# Mars are 200 km above the equatorial radius in https://ssd.jpl.nasa.gov/planets/phys_par.html.
_FLYBY = {"mercury": (2640.5, 0.01), "venus": (6351.8, 0.01), "earth": (6778.1, 0.01), "mars": (3596.2, 0.01),
          "jupiter": (671492.0, 0.001)}


def tour(id: str, sequence: str, launch_window: tuple[float, float], leg_days: tuple[tuple[float, float], ...],
          arrival_pericentre_km: float, arrival_eccentricity: float) -> GravityAssist:
    planets = tuple(sequence.split())
    limits, penalties = zip(*(_FLYBY[planet] for planet in planets[1:-1]))
    return GravityAssist(id, planets, launch_window, leg_days, limits, penalties, arrival_pericentre_km,
                         arrival_eccentricity)


FIRST_TRAINING = (
    tour("training-evej", "earth venus earth jupiter", (2790.0, 3590.0),
          ((50.0, 400.0), (50.0, 450.0), (400.0, 2000.0)), 1100000.0, 0.98),
    tour("training-evmj", "earth venus mars jupiter", (1010.0, 2210.0),
          ((50.0, 400.0), (80.0, 600.0), (500.0, 2200.0)), 1100000.0, 0.98),
    tour("training-evvy", "earth venus venus mercury", (5770.0, 7270.0),
          ((50.0, 400.0), (100.0, 500.0), (50.0, 300.0)), 3000.0, 0.75),
    tour("training-evemj", "earth venus earth mars jupiter", (450.0, 1950.0),
          ((50.0, 400.0), (50.0, 450.0), (100.0, 700.0), (500.0, 2200.0)), 1100000.0, 0.98),
    tour("training-emeej", "earth mars earth earth jupiter", (2100.0, 3600.0),
          ((100.0, 700.0), (100.0, 700.0), (200.0, 800.0), (400.0, 2000.0)), 800000.0, 0.95),
    tour("training-evemej", "earth venus earth mars earth jupiter", (3700.0, 5200.0),
          ((50.0, 400.0), (50.0, 450.0), (100.0, 700.0), (100.0, 700.0), (400.0, 2000.0)), 450000.0, 0.97),
)
"""Launches from 2001 to 2019. In the ids, y is Mercury."""

FIRST_HELD_OUT = (
    tour("held-out-emmj", "earth mars mars jupiter", (10990.0, 11790.0),
          ((100.0, 700.0), (300.0, 900.0), (500.0, 2200.0)), 1100000.0, 0.98),
    tour("held-out-emvy", "earth mars venus mercury", (9610.0, 10610.0),
          ((100.0, 700.0), (80.0, 600.0), (50.0, 300.0)), 3000.0, 0.75),
    tour("held-out-emvej", "earth mars venus earth jupiter", (14720.0, 15520.0),
          ((100.0, 700.0), (80.0, 600.0), (50.0, 450.0), (400.0, 2000.0)), 800000.0, 0.95),
    tour("held-out-evems", "earth venus earth mars saturn", (12590.0, 13590.0),
          ((50.0, 400.0), (50.0, 450.0), (100.0, 700.0), (1000.0, 5000.0)), 250000.0, 0.97),
    tour("held-out-evmvy", "earth venus mars venus mercury", (15200.0, 16200.0),
          ((50.0, 400.0), (80.0, 600.0), (80.0, 600.0), (50.0, 300.0)), 3000.0, 0.75),
    tour("held-out-emevej", "earth mars earth venus earth jupiter", (16410.0, 17610.0),
          ((100.0, 700.0), (100.0, 700.0), (50.0, 400.0), (50.0, 450.0), (400.0, 2000.0)), 800000.0, 0.95),
)
"""Launches from 2026 to 2048."""

SECOND_TRAINING = ()
TRAINING = (*FIRST_TRAINING, *SECOND_TRAINING)
HELD_OUT = FIRST_HELD_OUT

TRAINING_BEST_KNOWN_M_S: Mapping[str, float] = {
    "training-evej": 8852.452397,
    "training-evmj": 15521.678145,
    "training-evvy": 10878.663085,
    "training-evemj": 12185.866022,
    "training-emeej": 7375.912904,
    "training-evemej": 5027.477758,
}
FIRST_HELD_OUT_BEST_KNOWN_M_S: Mapping[str, float] = {
    "held-out-emmj": 9276.918801,
    "held-out-emvy": 14495.291648,
    "held-out-emvej": 13351.661152,
    "held-out-evems": 17179.799358,
    "held-out-evmvy": 16429.796080,
    "held-out-emevej": 11216.648823,
}
HELD_OUT_BEST_KNOWN_M_S = FIRST_HELD_OUT_BEST_KNOWN_M_S


def training(budget: int) -> tuple[Problem, ...]:
    """The training problems, with ``budget`` objective evaluations per run."""
    return tuple(member.problem(budget) for member in TRAINING)


def held_out(budget: int) -> tuple[Problem, ...]:
    """The held-out problems, with ``budget`` objective evaluations per run."""
    return tuple(member.problem(budget) for member in HELD_OUT)
