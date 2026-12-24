"""How the second set of gravity-assist problems was chosen. Written and committed before any of them was solved.

One sentence came later and is marked with a star.

The family. A tour starts at Earth, makes two to five flybys and enters an orbit at Mercury, Venus or Mars (inner), or
at Jupiter or Saturn (outer). Its planets are drawn uniformly from all sequences whose legs are in ``LEG_DAYS`` and that
do not visit one planet three times in a row. ``LEG_DAYS`` fixes the bounds of a leg by its two planets, with the values
that the first suite and Cassini1 use where they have that leg. The width of the launch window is one of ``WINDOWS``,
and its start is uniform in the group's ``ERA``. The arrival orbit is uniform in ``ARRIVAL``.

The strata. Each group has one problem for each number of legs, 3 to 6, and each kind of target: eight per group. The six
problems of the first training set stay in training besides the eight new ones.

The draw. Every stratum of every group has its own seeded stream of ``CANDIDATES_PER_STRATUM`` candidates. A sequence that
the first suite, Cassini1 or an earlier candidate has is drawn again, so no two problems share one. Training is drawn first.

The choice. A stratum takes its first candidate that passes both tests:

1. The reference can be trusted. The best solution passes the independent check, and at least two methods have at least
   two long runs each that end within ``REACHED`` of it. A candidate that fails is searched once more with four times
   the calls per run. If it fails again it is dropped.
2. It can teach something. At the suite's budget the baseline program gets ``BASELINE_SEEDS`` seeds. The candidate is
   too easy when the median run scores ``TOO_EASY`` or more, because a grade is a median and would have no room to rise.
   It is hopeless when the best run scores less than ``HOPELESS``.

The first training problems are held to test 2 as well. * One that fails leaves the training set, and the stratum with its
number of legs and kind of target takes one candidate more. This was added when two of them had failed, before any
candidate had been considered as a replacement. Nothing else is looked at, and no evolved program takes part.
"""
from __future__ import annotations

import itertools
import random
from statistics import median_low
from typing import Mapping, Sequence

from orbitopt.evolve.problems import suite
from orbitopt.evolve.problems.cassini1 import CASSINI1
from orbitopt.evolve.problems.gravity_assist import GravityAssist

SEEDS = {"training": 20261224, "held-out-2": 42216202}
ERA = {"training": (0.0, 9500.0), "held-out-2": (18000.0, 27500.0)}
"""MJD2000 days, 2000 to 2026 and 2049 to 2075. The first held-out windows lie between them, Cassini1's before both."""
WINDOWS = (400.0, 800.0, 1500.0, 3000.0)
LEGS = (3, 4, 5, 6)
TARGETS = {"inner": ("mercury", "venus", "mars"), "outer": ("jupiter", "saturn")}
FLYBYS = ("mercury", "venus", "earth", "mars", "jupiter")
CANDIDATES_PER_STRATUM = 6

LEG_DAYS: dict[tuple[str, str], tuple[float, float]] = {
    ("earth", "venus"): (50.0, 400.0), ("venus", "earth"): (50.0, 450.0),
    ("earth", "mars"): (100.0, 700.0), ("mars", "earth"): (100.0, 700.0),
    ("venus", "mars"): (80.0, 600.0), ("mars", "venus"): (80.0, 600.0),
    ("venus", "venus"): (100.0, 500.0), ("earth", "earth"): (200.0, 800.0), ("mars", "mars"): (300.0, 900.0),
    ("earth", "mercury"): (50.0, 300.0), ("venus", "mercury"): (50.0, 300.0), ("mars", "mercury"): (50.0, 300.0),
    ("mercury", "mercury"): (50.0, 300.0),
    ("venus", "jupiter"): (400.0, 2000.0), ("earth", "jupiter"): (400.0, 2000.0), ("mars", "jupiter"): (500.0, 2200.0),
    ("venus", "saturn"): (1000.0, 5000.0), ("earth", "saturn"): (1000.0, 5000.0), ("mars", "saturn"): (1000.0, 5000.0),
    ("jupiter", "saturn"): (1000.0, 6000.0),
}
ARRIVAL: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "mercury": ((2700.0, 8000.0), (0.0, 0.9)), "venus": ((6500.0, 19000.0), (0.0, 0.9)),
    "mars": ((3700.0, 11000.0), (0.0, 0.9)), "jupiter": ((450000.0, 1200000.0), (0.9, 0.99)),
    "saturn": ((100000.0, 300000.0), (0.9, 0.99)),
}
"""Pericentre (km) and eccentricity."""

REACHED = 1e-4
BASELINE_SEEDS = 30
TOO_EASY = 0.97
HOPELESS = 0.5
LETTERS = {"mercury": "y", "venus": "v", "earth": "e", "mars": "m", "jupiter": "j", "saturn": "s"}

Stratum = tuple[str, int, str]
"""Group, number of legs, kind of target."""


def _sequence(rng: random.Random, legs: int, kind: str) -> tuple[str, ...]:
    while True:
        planets = ("earth", *(rng.choice(FLYBYS) for _ in range(legs - 1)), rng.choice(TARGETS[kind]))
        if all(pair in LEG_DAYS for pair in zip(planets, planets[1:])) and not any(
                a == b == c for a, b, c in zip(planets, planets[1:], planets[2:])):
            return planets


def _candidate(rng: random.Random, group: str, planets: tuple[str, ...]) -> GravityAssist:
    width, (first, last) = rng.choice(WINDOWS), ERA[group]
    opens = 10.0 * round(rng.uniform(first, last - width) / 10.0)
    (low, high), eccentricities = ARRIVAL[planets[-1]]
    return suite.tour(f"{group}-{''.join(LETTERS[planet] for planet in planets)}", " ".join(planets),
                      (opens, opens + width), tuple(LEG_DAYS[pair] for pair in zip(planets, planets[1:])),
                      float(f"{rng.uniform(low, high):.2g}"), round(rng.uniform(*eccentricities), 2))


def draw() -> dict[Stratum, list[GravityAssist]]:
    """Every candidate, in the order in which its stratum considers them."""
    used = {member.sequence for member in (*suite.FIRST_TRAINING, *suite.FIRST_HELD_OUT, CASSINI1)}
    candidates: dict[Stratum, list[GravityAssist]] = {}
    for group, legs, kind in itertools.product(SEEDS, LEGS, TARGETS):
        rng = random.Random(f"{SEEDS[group]}/{legs}/{kind}")
        members = candidates[group, legs, kind] = []
        while len(members) < CANDIDATES_PER_STRATUM:
            planets = _sequence(rng, legs, kind)
            if planets not in used:
                used.add(planets)
                members.append(_candidate(rng, group, planets))
    return candidates


def agreeing(reference: Mapping) -> list[str]:
    """The methods with two or more long runs at the best-known value."""
    return [method for method, count in reference["runs_that_reach_it"].items() if count >= 2]


def verdict(reference: Mapping | None, qualities: Sequence[float] | None) -> str:
    """Why a candidate is dropped, ``accepted``, or ``unknown`` when it still has to be measured."""
    if reference is None:
        return "unknown"
    if len(agreeing(reference)) < 2:
        return "no two methods agree"
    if qualities is None:
        return "unknown"
    if len(qualities) != BASELINE_SEEDS:
        raise ValueError(f"the rule needs {BASELINE_SEEDS} baseline runs, not {len(qualities)}")
    if median_low(qualities) >= TOO_EASY:
        return "too easy"
    return "hopeless" if max(qualities) < HOPELESS else "accepted"


def choose(references: Mapping[str, Mapping], qualities: Mapping[str, Sequence[float]]
           ) -> tuple[dict[str, list[GravityAssist]], dict[str, str]]:
    """The accepted problems of each group, and the verdict on every problem that was considered."""
    verdicts = {member.id: verdict(references.get(member.id), qualities.get(member.id))
                for member in suite.FIRST_TRAINING}
    kept = [member for member in suite.FIRST_TRAINING if verdicts[member.id] == "accepted"]
    wanted = {stratum: 1 for stratum in draw()}
    for member in suite.FIRST_TRAINING:
        kind = next(kind for kind, targets in TARGETS.items() if member.sequence[-1] in targets)
        wanted["training", len(member.sequence) - 1, kind] += member not in kept
    chosen: dict[str, list[GravityAssist]] = {"training": kept, "held-out-2": []}
    for stratum, candidates in draw().items():
        for candidate in candidates:
            if not wanted[stratum]:
                break
            says = verdicts[candidate.id] = verdict(references.get(candidate.id), qualities.get(candidate.id))
            if says == "unknown":
                break
            if says == "accepted":
                chosen[stratum[0]].append(candidate)
                wanted[stratum] -= 1
    return chosen, verdicts


if __name__ == "__main__":
    for (group, legs, kind), candidates in draw().items():
        print(f"{group}, {legs} legs, {kind}:", ", ".join(
            f"{member.id.rpartition('-')[2]} {member.launch_window[0]:.0f}+"
            f"{member.launch_window[1] - member.launch_window[0]:.0f}" for member in candidates))
