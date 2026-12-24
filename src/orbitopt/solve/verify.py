"""Two checks of a route, and what neither of them covers.

``refly`` integrates every leg numerically and rebuilds every burn and flyby without the solver's own formulas. It
uses the solver's planet positions, so it cannot notice wrong ones. ``compare_planets`` therefore holds the positions
at the encounters against another ephemeris.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from orbitopt.evolve.problems import gravity_assist_check as reference
from orbitopt.evolve.problems.gravity_assist import DAY_S, GravityAssist, Trajectory, planet_state

from .tour import moment, sphere_of_influence_km

NOT_MODELLED = (
    "Patched conics: between planets only the Sun pulls, and a flyby happens at one point in no time.",
    "Every burn is instant. A real engine takes time and needs somewhat more delta-v.",
    "Launch is counted as the speed left after escaping the planet. The rocket, the climb out of its gravity, the "
    "launch site and the launch direction are not checked.",
    "There are no manoeuvres between planets and no legs of more than one revolution, so a cheaper route that needs "
    "them is not found.",
    "No margins, navigation errors, solar radiation pressure, radiation belts, planetary rings or moons.",
    "Planets move on mean orbits without the pull they have on each other, so the real dates and burns will differ.",
)
PLANETS_FROM = "INPOP19a, read through TudatPy"


def refly(definition: GravityAssist, x: Sequence[float], result: Trajectory) -> dict:
    """The numerical re-flight. It passes when nothing exceeds a limit in ``gravity_assist_check``."""
    check = reference.check(definition, x, result)
    rows = [("Distance from the planet at the end of a leg", check.leg_miss_km, reference.MISS_LIMIT_KM, "km"),
            ("Arrival velocity", check.arrival_velocity_error_m_s, reference.ARRIVAL_VELOCITY_LIMIT_M_S, "m/s"),
            ("Turn at a flyby", check.turn_error_rad, reference.TURN_LIMIT_RAD, "rad"),
            ("Size of a burn", check.burn_error_m_s, reference.BURN_LIMIT_M_S, "m/s")]
    return {"result": "passed" if check.passed else "failed", "failures": list(check.failures),
            "measures": [{"name": name, "worst": max(values), "limit": limit, "unit": unit, "values": list(values)}
                         for name, values, limit, unit in rows if values]}


def compare_planets(definition: GravityAssist, x: Sequence[float]) -> dict:
    """How far each planet is from its position in an independent ephemeris at its encounter.

    The limit is the planet's sphere of influence. A patched-conic route treats that whole sphere as one point, so an
    error inside it is within what the model already leaves out. The scorer's elements refer to the ecliptic and
    equinox of the moment, but it uses them as if that frame stood still. The reference is turned once, into the frame
    of the launch day, so the frame's drift during the flight counts as an error.
    """
    try:
        position = _reference_positions()
    except Exception as error:  # noqa: BLE001 -- any way in which it is missing or broken here
        return {"result": "not_checked", "source": None, "encounters": [], "reason":
                f"There is no second planet ephemeris on this machine ({type(error).__name__}: {error})"}
    times = np.cumsum(np.asarray(x, dtype=float))
    to_launch_frame = _ecliptic_of(times[0])
    encounters = []
    for planet, time in zip(definition.sequence, times):
        try:
            there = to_launch_frame @ position(planet, float(time))
        except Exception as error:  # noqa: BLE001 -- the kernels end before this date
            return {"result": "not_checked", "source": PLANETS_FROM, "encounters": [], "reason":
                    f"{PLANETS_FROM}, has no position of {planet} on {moment(time):%Y-%m-%d} ({type(error).__name__})"}
        encounters.append({"planet": planet, "date": moment(time).isoformat(timespec="seconds"),
                           "difference_km": float(np.linalg.norm(there - planet_state(planet, float(time))[0])),
                           "limit_km": sphere_of_influence_km(planet)})
    agrees = all(entry["difference_km"] <= entry["limit_km"] for entry in encounters)
    return {"result": "passed" if agrees else "failed", "source": PLANETS_FROM, "encounters": encounters, "reason": ""}


def _reference_positions():
    """A function from planet and time (days since J2000) to kilometres from the Sun, ecliptic and equinox J2000."""
    from tudatpy.interface import spice

    from orbitopt.spice_kernels import load_once

    load_once(spice)  # files that TudatPy installed; it downloads nothing

    def position(planet: str, time: float) -> np.ndarray:
        # Planet centres are in short kernels only. A barycentre is within 300 km of its planet.
        name = planet.capitalize() if planet == "earth" else f"{planet.capitalize()} Barycenter"
        return 0.001 * np.asarray(spice.get_body_cartesian_position_at_epoch(name, "Sun", "ECLIPJ2000", "NONE",
                                                                             time * DAY_S))

    return position


def _ecliptic_of(time: float) -> np.ndarray:
    """Turns J2000 ecliptic coordinates into those of the mean ecliptic and equinox at ``time``, with the angles of
    Lieske et al. (1977), "Expressions for the precession quantities based upon the IAU (1976) system of astronomical
    constants", Astronomy and Astrophysics 58."""
    t = time / 36525.0
    tilt = math.radians((47.0029 * t - 0.03302 * t**2 + 0.00006 * t**3) / 3600.0)
    node = math.radians(174.876384 + (-869.8089 * t + 0.03536 * t**2) / 3600.0)
    along = math.radians((5029.0966 * t + 1.11113 * t**2 - 0.000006 * t**3) / 3600.0)
    return _about_z(-(node + along)) @ _about_x(tilt) @ _about_z(node)


def _about_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def _about_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
