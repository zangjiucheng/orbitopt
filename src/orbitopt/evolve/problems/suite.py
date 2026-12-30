"""Gravity-assist problems that show whether a search algorithm is better in general.

``training`` problems are for developing an algorithm. ``held_out`` problems are for judging the finished one, and
nothing about them may reach whatever writes the algorithm. The groups share no planet sequence and no launch date,
and neither shares one with Cassini1, whose best solution is published.

Give each run 10000 evaluations. The median run of the best of six standard methods then ends between 0.2% and 92%
above the best-known value, depending on the problem.

``FIRST_TRAINING`` and ``FIRST_HELD_OUT`` are the problems of the first run with a model. The results on that held-out
set have been looked at, so it can no longer judge a program. It stays here for comparison and is in no suite. The other
problems were drawn and accepted by the rule in ``benchmarks/evolve_suite_draw.py``, which was fixed before any of
them was solved. Look at results on ``HELD_OUT`` only for the final verdict on a search. After that it is used up too.

The launch windows and arrival orbits were drawn at random and are nobody's mission. A best-known value is the lowest
that long searches found, not a proven minimum. ``benchmarks/bench_evolve_suite.py`` made them, and the
``references*.json`` in ``benchmarks/results/evolve-suite`` hold the solutions.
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
    limits, penalties = zip(*(_FLYBY[planet] for planet in planets[1:-1])) if planets[1:-1] else ((), ())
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

SECOND_TRAINING = (
    tour("training-evey", "earth venus earth mercury", (7710.0, 9210.0),
         ((50.0, 400.0), (50.0, 450.0), (50.0, 300.0)), 7200.0, 0.14),
    tour("training-evjs", "earth venus jupiter saturn", (860.0, 1260.0),
         ((50.0, 400.0), (400.0, 2000.0), (1000.0, 6000.0)), 210000.0, 0.9),
    tour("training-emes", "earth mars earth saturn", (1090.0, 2590.0),
         ((100.0, 700.0), (100.0, 700.0), (1000.0, 5000.0)), 180000.0, 0.95),
    tour("training-emevy", "earth mars earth venus mercury", (550.0, 3550.0),
         ((100.0, 700.0), (100.0, 700.0), (50.0, 400.0), (50.0, 300.0)), 6100.0, 0.29),
    tour("training-emems", "earth mars earth mars saturn", (1840.0, 4840.0),
         ((100.0, 700.0), (100.0, 700.0), (100.0, 700.0), (1000.0, 5000.0)), 150000.0, 0.94),
    tour("training-emees", "earth mars earth earth saturn", (20.0, 820.0),
         ((100.0, 700.0), (100.0, 700.0), (200.0, 800.0), (1000.0, 5000.0)), 200000.0, 0.99),
    tour("training-ememvm", "earth mars earth mars venus mars", (6220.0, 7720.0),
         ((100.0, 700.0), (100.0, 700.0), (100.0, 700.0), (80.0, 600.0), (80.0, 600.0)), 6200.0, 0.08),
    tour("training-emvems", "earth mars venus earth mars saturn", (5080.0, 8080.0),
         ((100.0, 700.0), (80.0, 600.0), (50.0, 450.0), (100.0, 700.0), (1000.0, 5000.0)), 270000.0, 0.95),
    tour("training-eevemey", "earth earth venus earth mars earth mercury", (410.0, 1910.0),
         ((200.0, 800.0), (50.0, 400.0), (50.0, 450.0), (100.0, 700.0), (100.0, 700.0), (50.0, 300.0)), 3100.0, 0.4),
    tour("training-evmevej", "earth venus mars earth venus earth jupiter", (4060.0, 7060.0),
         ((50.0, 400.0), (80.0, 600.0), (100.0, 700.0), (50.0, 400.0), (50.0, 450.0),
          (400.0, 2000.0)), 860000.0, 0.98),
)
TRAINING = (*(member for member in FIRST_TRAINING if member.id not in ("training-evej", "training-emeej")),
            *SECOND_TRAINING)
"""The two that are left out are too easy: the median run of plain differential evolution scores 0.98 and 0.99."""

HELD_OUT = (
    tour("held-out-2-evmy", "earth venus mars mercury", (18670.0, 21670.0),
         ((50.0, 400.0), (80.0, 600.0), (50.0, 300.0)), 6800.0, 0.73),
    tour("held-out-2-emvj", "earth mars venus jupiter", (19080.0, 20580.0),
         ((100.0, 700.0), (80.0, 600.0), (400.0, 2000.0)), 840000.0, 0.92),
    tour("held-out-2-emvmy", "earth mars venus mars mercury", (22390.0, 23190.0),
         ((100.0, 700.0), (80.0, 600.0), (80.0, 600.0), (50.0, 300.0)), 5900.0, 0.46),
    tour("held-out-2-eemms", "earth earth mars mars saturn", (18340.0, 19140.0),
         ((200.0, 800.0), (100.0, 700.0), (300.0, 900.0), (1000.0, 5000.0)), 210000.0, 0.96),
    tour("held-out-2-emvmvv", "earth mars venus mars venus venus", (22090.0, 22890.0),
         ((100.0, 700.0), (80.0, 600.0), (80.0, 600.0), (80.0, 600.0), (100.0, 500.0)), 6700.0, 0.57),
    tour("held-out-2-eevemj", "earth earth venus earth mars jupiter", (18710.0, 19110.0),
         ((200.0, 800.0), (50.0, 400.0), (50.0, 450.0), (100.0, 700.0), (500.0, 2200.0)), 700000.0, 0.95),
    tour("held-out-2-eveveey", "earth venus earth venus earth earth mercury", (18670.0, 19470.0),
         ((50.0, 400.0), (50.0, 450.0), (50.0, 400.0), (50.0, 450.0), (200.0, 800.0), (50.0, 300.0)), 7600.0, 0.15),
    tour("held-out-2-evvemej", "earth venus venus earth mars earth jupiter", (24410.0, 24810.0),
         ((50.0, 400.0), (100.0, 500.0), (50.0, 450.0), (100.0, 700.0), (100.0, 700.0),
          (400.0, 2000.0)), 1200000.0, 0.97),
)
"""Launches from 2050 to 2067."""

SMALL = (
    tour("small-em", "earth mars", (1100.0, 1830.0), ((60.0, 500.0),), 3796.2, 0.0),
    tour("small-evm", "earth venus mars", (1100.0, 1830.0), ((60.0, 400.0), (60.0, 500.0)), 3796.2, 0.0),
)
"""Tours as short as people ask for. They are too easy to rank programs, but a program can hang on them: its points all
meet in one place long before the budget is used. No other problem here has fewer than 4 variables."""

BEST_KNOWN_M_S: Mapping[str, float] = {
    "training-evej": 8852.452397,
    "training-evmj": 15521.678145,
    "training-evvy": 10878.663085,
    "training-evemj": 12185.866022,
    "training-emeej": 7375.912904,
    "training-evemej": 5027.477758,
    "held-out-emmj": 9276.918801,
    "held-out-emvy": 14495.291648,
    "held-out-emvej": 13351.661152,
    "held-out-evems": 17179.799358,
    "held-out-evmvy": 16429.796080,
    "held-out-emevej": 11216.648823,
    "training-evey": 13785.482780,
    "training-evjs": 10947.611235,
    "training-emes": 11072.106619,
    "training-emevy": 13304.579920,
    "training-emems": 10056.334843,
    "training-emees": 8279.917883,
    "training-ememvm": 13188.343732,
    "training-emvems": 17039.979756,
    "training-eevemey": 12711.350186,
    "training-evmevej": 13450.001125,
    "held-out-2-evmy": 19823.500132,
    "held-out-2-emvj": 12867.284286,
    "held-out-2-emvmy": 26297.596872,
    "held-out-2-eemms": 6902.457319,
    "held-out-2-emvmvv": 9489.122135,
    "held-out-2-eevemj": 10247.581489,
    "held-out-2-eveveey": 20454.469085,
    "held-out-2-evvemej": 7599.051586,
}
TRAINING_BEST_KNOWN_M_S = {member.id: BEST_KNOWN_M_S[member.id] for member in TRAINING}
HELD_OUT_BEST_KNOWN_M_S = {member.id: BEST_KNOWN_M_S[member.id] for member in HELD_OUT}


def training(budget: int) -> tuple[Problem, ...]:
    """The training problems, with ``budget`` objective evaluations per run."""
    return tuple(member.problem(budget) for member in TRAINING)


def small(budget: int) -> tuple[Problem, ...]:
    """The small problems, with ``budget`` objective evaluations per run."""
    return tuple(member.problem(budget) for member in SMALL)


def held_out(budget: int) -> tuple[Problem, ...]:
    """The held-out problems, with ``budget`` objective evaluations per run."""
    return tuple(member.problem(budget) for member in HELD_OUT)
