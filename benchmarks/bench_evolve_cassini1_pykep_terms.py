#!/usr/bin/env python3
"""Why pykep's Cassini1 disagrees with ESA's published value: swap pykep's choices for ESA's one at a time.

Scores ESA's best published vector with pykep's Lambert solver throughout. The table walks from pykep's gym problem to
the GTOP definition, then takes each GTOP choice back alone. Neither end uses the scorer's Lambert or flyby code.

    PYTHONPATH=src python benchmarks/bench_evolve_cassini1_pykep_terms.py
"""
from __future__ import annotations

import math

import numpy as np
import pykep as pk
from pykep.planet import jpl_lp, keplerian
from pykep.trajopt.gym import cassini1 as pykep_problem
from scipy.optimize import brentq

from orbitopt.evolve.problems import cassini1

X = (-789.8117, 158.302027105278, 449.385873819743, 54.7489684339665, 1024.36205846918, 4552.30796805542)
SEQUENCE = cassini1.SEQUENCE
JPL = {name: jpl_lp(name) for name in set(SEQUENCE)}
TERMS = ("launch", "ephemeris", "flyby", "radius limits", "planet mu", "sun mu")


def state(name: str, mjd2000: float, gtop: bool) -> tuple[np.ndarray, np.ndarray]:
    if not gtop:
        return tuple(np.array(part) for part in JPL[name].eph(mjd2000))
    return tuple(1e3 * np.array(part) for part in cassini1.planet_state(name, mjd2000))


def pericentre_burn(v_in: np.ndarray, v_out: np.ndarray, mu: float) -> float:
    a, b = np.linalg.norm(v_in), np.linalg.norm(v_out)
    turn = math.acos(v_in @ v_out / (a * b))
    radius = math.exp(brentq(lambda s: sum(math.asin(1.0 / (1.0 + math.exp(s) * v * v / mu)) for v in (a, b)) - turn,
                             0.0, 40.0, xtol=1e-14))
    return abs(math.sqrt(b * b + 2.0 * mu / radius) - math.sqrt(a * a + 2.0 * mu / radius))


def far_burn(v_in: np.ndarray, v_out: np.ndarray, mu: float, safe_radius: float) -> float:
    # Only mu and the safe radius of this planet matter to fb_vel; the orbit is a placeholder.
    planet = keplerian(pk.epoch(0), (pk.AU, 0.1, 0.1, 0.1, 0.1, 0.1), pk.MU_SUN, mu, 0.5 * safe_radius, safe_radius)
    return pk.fb_vel(v_in.tolist(), v_out.tolist(), planet)


def burns(gtop: frozenset[str], day_shift: float = 0.0) -> list[float]:
    """Launch, four flybys and insertion in m/s, with GTOP's choice for the named terms and pykep's for the rest."""
    mu_sun = cassini1.MU_SUN * 1e9 if "sun mu" in gtop else pk.MU_SUN
    mu = {name: cassini1.MU_PLANET[name] * 1e9 if "planet mu" in gtop else JPL[name].mu_self for name in SEQUENCE}
    states = [state(name, epoch + day_shift, "ephemeris" in gtop) for name, epoch in zip(SEQUENCE, np.cumsum(X))]
    legs = [pk.lambert_problem(start[0].tolist(), end[0].tolist(), days * pk.DAY2SEC, mu_sun, False, 0)
            for start, end, days in zip(states, states[1:], X[1:])]
    departures = [np.array(leg.get_v1()[0]) for leg in legs]
    arrivals = [np.array(leg.get_v2()[0]) for leg in legs]

    launch = np.linalg.norm(departures[0] - states[0][1])
    costs = [launch if "launch" in gtop else max(0.0, launch - 3000.0)]
    for i, name in enumerate(SEQUENCE[1:5]):
        v_in, v_out = arrivals[i] - states[i + 1][1], departures[i + 1] - states[i + 1][1]
        limit = 1e3 * cassini1.FLYBY_MIN_RADIUS_KM[i] if "radius limits" in gtop else JPL[name].safe_radius
        costs.append(pericentre_burn(v_in, v_out, mu[name]) if "flyby" in gtop
                     else far_burn(v_in, v_out, mu[name], limit))
    escape = 2.0 * mu["saturn"] / (1e3 * cassini1.INSERTION_PERICENTRE_KM)
    speed = np.linalg.norm(arrivals[-1] - states[-1][1])
    costs.append(abs(math.sqrt(speed**2 + escape) - math.sqrt(0.5 * escape * (1 + cassini1.INSERTION_ECCENTRICITY))))
    return [float(cost) for cost in costs]


def show(label: str, costs: list[float]) -> None:
    print(f"| {label} | {sum(costs):.1f} | " + " | ".join(f"{cost:.1f}" for cost in costs) + " |")


def main() -> None:
    everything = frozenset(TERMS)
    print(f"pykep gym: {pykep_problem.fitness(X)[0]:.3f} m/s, rebuilt here: {sum(burns(frozenset())):.3f} m/s")
    print(f"scorer: {cassini1.evaluate(X).total_dv_m_s:.6f} m/s, rebuilt here: {sum(burns(everything)):.6f} m/s\n")
    print("| choices | total | launch | Venus | Venus | Earth | Jupiter | Saturn |\n|---|---|---|---|---|---|---|---|")
    show("pykep", burns(frozenset()))
    for count, term in enumerate(TERMS, 1):
        show(f"+ GTOP {term}", burns(frozenset(TERMS[:count])))
    for term in TERMS:
        show(f"GTOP, but pykep {term}", burns(everything - {term}))
    show("GTOP, planets half a day earlier", burns(everything, day_shift=-0.5))


if __name__ == "__main__":
    main()
