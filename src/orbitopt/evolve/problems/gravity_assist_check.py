"""Second opinion on a gravity-assist score, reached without the scorer's Lambert, flyby or insertion code.

Each leg is flown numerically from its departure velocity and has to reach the next planet on time. Each flyby is
rebuilt from its claimed pericentre as two hyperbola halves, whose asymptotes have to turn by the angle between the
two v-infinity vectors. Burns are recomputed from those states, and radii are compared with the definition's limits again.

Shared with the scorer: the problem's constants and ``planet_state``. A wrong ephemeris is therefore not caught here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.integrate import solve_ivp

from orbitopt.evolve.problems.gravity_assist import (
    AU_KM,
    DAY_S,
    MU_PLANET,
    MU_SUN,
    GravityAssist,
    Trajectory,
    planet_state,
)

MISS_LIMIT_KM = 10.0
ARRIVAL_VELOCITY_LIMIT_M_S = 0.01
BURN_LIMIT_M_S = 0.001
TURN_LIMIT_RAD = 1e-8
RADIUS_LIMIT_KM = 1e-6


@dataclass(frozen=True)
class TrajectoryCheck:
    leg_miss_km: tuple[float, ...]
    """Distance from the next planet when each leg's time is up."""
    arrival_velocity_error_m_s: tuple[float, ...]
    turn_error_rad: tuple[float, ...]
    burn_error_m_s: tuple[float, ...]
    """Launch, each flyby, insertion."""
    failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.failures


def _integrate(position: np.ndarray, velocity: np.ndarray, seconds: float, samples: int | None = None) -> np.ndarray:
    """Two-body motion about the Sun. Rows are position (km), velocity (km/s) and the angle swept (rad); columns are
    the integrator's own steps, or ``samples`` equally spaced times."""
    time_unit = math.sqrt(AU_KM**3 / MU_SUN)
    velocity_unit = AU_KM / time_unit

    def rates(_, state):
        r, v = state[:3], state[3:6]
        distance = math.sqrt(r @ r)
        momentum = np.cross(r, v)
        return np.concatenate((v, -r / distance**3, [math.sqrt(momentum @ momentum) / distance**2]))

    start = np.concatenate((position / AU_KM, velocity / velocity_unit, [0.0]))
    duration = seconds / time_unit
    times = None if samples is None else np.linspace(0.0, duration, samples)
    end = solve_ivp(rates, (0.0, duration), start, method="DOP853", rtol=1e-13, atol=1e-14, t_eval=times)
    if not end.success:
        raise RuntimeError(f"leg integration stopped: {end.message}")
    return end.y * np.array([AU_KM] * 3 + [velocity_unit] * 3 + [1.0])[:, None]


def _fly(position: np.ndarray, velocity: np.ndarray, seconds: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Position, velocity and the angle swept (rad) after ``seconds``."""
    final = _integrate(position, velocity, seconds)[:, -1]
    return final[:3], final[3:6], float(final[6])


def flown_legs(definition: GravityAssist, x: Sequence[float], result: Trajectory,
               samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each leg as this module flies it: ``samples`` positions (km) and velocities (km/s), equally spaced in time from
    one planet to the next."""
    epochs = np.cumsum(np.asarray(x, dtype=float))
    paths = [_integrate(np.array(planet_state(planet, float(epoch))[0]), np.array(leg.departure_velocity),
                        float(days) * DAY_S, samples)
             for planet, epoch, days, leg in zip(definition.sequence, epochs, x[1:], result.legs)]
    return [(path[:3].T, path[3:6].T) for path in paths]


def _asymptote(radius: float, speed: float, mu: float, outgoing: bool) -> np.ndarray:
    """Unit velocity far from a planet for a hyperbola with pericentre on +x, passed at ``speed`` towards +y."""
    r, v = np.array([radius, 0.0, 0.0]), np.array([0.0, speed, 0.0])
    momentum = np.cross(r, v)
    eccentricity_vector = np.cross(v, momentum) / mu - r / radius
    e = math.sqrt(eccentricity_vector @ eccentricity_vector)
    to_pericentre = eccentricity_vector / e
    along = np.cross(momentum / math.sqrt(momentum @ momentum), to_pericentre)
    return (math.sqrt(e * e - 1.0) * along + (-1.0 if outgoing else 1.0) * to_pericentre) / e


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return math.atan2(float(np.linalg.norm(np.cross(a, b))), float(a @ b))


def check(definition: GravityAssist, x: Sequence[float], result: Trajectory) -> TrajectoryCheck:
    """Compare ``result`` with an independent reconstruction of the trajectory for ``x``."""
    failures = []
    sequence = definition.sequence
    epochs = np.cumsum(np.asarray(x, dtype=float))
    planets = [tuple(map(np.array, planet_state(name, float(epoch)))) for name, epoch in zip(sequence, epochs)]

    misses, arrival_errors = [], []
    for i, leg in enumerate(result.legs):
        name = f"leg {i + 1} ({sequence[i]} to {sequence[i + 1]})"
        departure = np.array(leg.departure_velocity)
        position, velocity, swept = _fly(planets[i][0], departure, float(x[i + 1]) * DAY_S)
        misses.append(float(np.linalg.norm(position - planets[i + 1][0])))
        arrival_errors.append(1000.0 * float(np.linalg.norm(velocity - leg.arrival_velocity)))
        if not misses[-1] <= MISS_LIMIT_KM:
            failures.append(f"{name} misses the planet by {misses[-1]:.6g} km")
        if not arrival_errors[-1] <= ARRIVAL_VELOCITY_LIMIT_M_S:
            failures.append(f"{name} arrives {arrival_errors[-1]:.6g} m/s away from its stated velocity")
        if swept >= 2.0 * math.pi or np.cross(planets[i][0], departure)[2] < 0.0:
            failures.append(f"{name} is not a counter-clockwise arc of under one revolution")

    turn_errors = []
    burns = [1000.0 * float(np.linalg.norm(planets[0][1] - result.legs[0].departure_velocity))]
    for i, radius in enumerate(result.flyby_radius_km):
        name, mu = f"flyby {i + 1} ({sequence[i + 1]})", MU_PLANET[sequence[i + 1]]
        v_in = np.array(result.legs[i].arrival_velocity) - planets[i + 1][1]
        v_out = np.array(result.legs[i + 1].departure_velocity) - planets[i + 1][1]
        speeds = [math.sqrt(float(v @ v) + 2.0 * mu / radius) for v in (v_in, v_out)]
        burns.append(1000.0 * abs(speeds[1] - speeds[0]))
        flown = 0.0 if math.isinf(radius) else _angle(_asymptote(radius, speeds[0], mu, outgoing=False),
                                                      _asymptote(radius, speeds[1], mu, outgoing=True))
        turn_errors.append(abs(flown - _angle(v_in, v_out)))
        if not turn_errors[-1] <= TURN_LIMIT_RAD:
            failures.append(f"{name} turns by an angle that is off by {turn_errors[-1]:.6g} rad")
        violation = max(0.0, definition.flyby_min_radius_km[i] - radius)
        if not abs(violation - result.flyby_radius_violation_km[i]) <= RADIUS_LIMIT_KM:
            failures.append(f"{name} is {violation:.6g} km too low, not {result.flyby_radius_violation_km[i]:.6g} km")

    arrival = np.array(result.legs[-1].arrival_velocity) - planets[-1][1]
    mu, pericentre, eccentricity = (
        MU_PLANET[sequence[-1]], definition.arrival_pericentre_km, definition.arrival_eccentricity)
    apocentre = pericentre * (1.0 + eccentricity) / (1.0 - eccentricity)
    captured = math.sqrt(mu * (2.0 / pericentre - 2.0 / (pericentre + apocentre)))
    burns.append(1000.0 * abs(math.sqrt(float(arrival @ arrival) + 2.0 * mu / pericentre) - captured))

    stated = (result.launch_dv_m_s, *result.flyby_dv_m_s, result.insertion_dv_m_s)
    burn_errors = tuple(abs(a - b) for a, b in zip(burns, stated))
    for name, error in zip(("launch", *(f"flyby {i}" for i in range(1, len(sequence) - 1)), "insertion"), burn_errors):
        if not error <= BURN_LIMIT_M_S:
            failures.append(f"{name} burn is off by {error:.6g} m/s")
    if not abs(sum(burns) - result.total_dv_m_s) <= BURN_LIMIT_M_S:
        failures.append(f"total is off by {abs(sum(burns) - result.total_dv_m_s):.6g} m/s")
    return TrajectoryCheck(tuple(misses), tuple(arrival_errors), tuple(turn_errors), burn_errors, tuple(failures))
