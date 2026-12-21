"""Two-body plus J2 propagation of a perigee departure, on a fidelity ladder (E28-01 case).

The expensive orbital case this epic screens: one departure from perigee
(``a``, ``e``, ``i``; node and argument of perigee fixed at zero) propagated
``t_prop`` under Earth's point-mass gravity plus the zonal ``J2`` term, and
reported as the final inertial position ``(final_x, final_y, final_z)``.

The ladder is model form first, mesh second:

* ``kepler-2body`` -- Keplerian propagation, no ``J2`` at all. Cheap closed
  form, wrong by tens to hundreds of kilometres over one orbit: the ``J2``
  omission, not discretisation.
* ``rk4-j2-coarse`` / ``rk4-j2-mid`` / ``rk4-j2-fine`` -- the same
  two-body + ``J2`` equations integrated with fixed-step RK4 at 32, 128 and
  512 steps per orbital period, so cost scales with rung and error falls
  at O(h^4). Steps are per period, not absolute: a fixed step count over a
  longer propagation is a coarser model, and the ladder must not change its
  meaning with ``t_prop``.

The reference is independent in integrator: DOP853 at ``rtol = atol = 1e-12``
on the same equations, recomputed at the canonical inputs. Its tolerance
(40 km per component) is sized to the coarsest rung, as in the heat cases:
the Keplerian rung passes it by its J2 omission alone (31.8 km at the
canonical inputs, recorded in the agreement rows), and the RK4 rungs pass
it by discretisation margins of orders of magnitude.
"""

from __future__ import annotations

import math
from typing import Mapping

from scipy.integrate import solve_ivp

from ..contract import IOField, ReferenceSolution, SimulationModel, Tolerance
from ..cost import ComputeMeasure, CostEstimate
from ..errors import ContractError
from ..registry import Evaluation, ExperimentCase, register

MU_EARTH_KM3_S2 = 398600.4418
"""Earth's gravitational parameter, km^3/s^2."""

EARTH_RADIUS_KM = 6378.137
"""Earth's equatorial radius, km."""

J2 = 1.08262668e-3
"""Earth's zonal harmonic coefficient."""

STEPS_PER_ORBIT = {"rk4-j2-coarse": 32, "rk4-j2-mid": 128, "rk4-j2-fine": 512}
"""Fixed-step RK4 steps per orbital period, per rung."""

FIDELITIES = ("kepler-2body",) + tuple(STEPS_PER_ORBIT)
"""The ladder, low to high: model-form omission, then mesh refinement."""

KEPLER_FLOPS = 40.0
"""Flop estimate for one Kepler solve (a Newton iteration plus trigonometry)."""

FLOPS_PER_STEP = 40.0
"""Flop estimate per RK4 step: four acceleration evaluations plus the update."""

OVERHEAD_FLOPS = 16.0
"""Fixed per-evaluation overhead in the RK4 flop estimate."""

CANONICAL = {"a_m": 7_000_000.0, "e": 0.05, "i": 0.9, "t_prop": 5400.0}
"""The reference's canonical inputs, in SI (m, 1, rad, s)."""


def period_s(a_km: float) -> float:
    """Keplerian period of a circular orbit of radius ``a_km`` (the step scale)."""
    return 2.0 * math.pi * math.sqrt(a_km ** 3 / MU_EARTH_KM3_S2)


def initial_state(a_km: float, e: float, i: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Position and velocity at perigee, rotated from the perifocal plane by inclination ``i``.

    Perigee position ``(a(1-e), 0, 0)`` and transverse velocity
    ``sqrt(mu (2/r - 1/a))`` at the same radius; rotation about the x-axis by
    ``i`` carries the velocity into the inclined orbital plane.
    """
    r = a_km * (1.0 - e)
    v = math.sqrt(MU_EARTH_KM3_S2 * (2.0 / r - 1.0 / a_km))
    return (r, 0.0, 0.0), (0.0, v * math.cos(i), v * math.sin(i))


def _accel(r: tuple[float, float, float]) -> tuple[float, float, float]:
    """Two-body + J2 acceleration at inertial position ``r`` (km, km/s^2)."""
    x, y, z = r
    rn = math.sqrt(x * x + y * y + z * z)
    f = -MU_EARTH_KM3_S2 / rn ** 3
    q = 1.5 * J2 * (EARTH_RADIUS_KM / rn) ** 2
    s2 = (z / rn) ** 2
    return (f * x * (1.0 - q * (5.0 * s2 - 3.0)),
            f * y * (1.0 - q * (5.0 * s2 - 3.0)),
            f * z * (1.0 - q * (5.0 * s2 - 1.0)))


def _rotate_inclined(x: float, y: float, z: float, i: float) -> tuple[float, float, float]:
    """Rotate a perifocal-plane point into the inertial frame (node at zero)."""
    return (x, y * math.cos(i), y * math.sin(i)) if z == 0.0 else (x, y * math.cos(i) - z * math.sin(i),
                                                                     y * math.sin(i) + z * math.cos(i))


def _kepler_position(a_km: float, e: float, i: float, t_s: float) -> tuple[float, float, float]:
    """Keplerian position at ``t_s`` after perigee: Newton on Kepler's equation, no J2."""
    mean_anomaly = (math.sqrt(MU_EARTH_KM3_S2 / a_km ** 3) * t_s) % (2.0 * math.pi)
    eccentric = mean_anomaly
    for _ in range(50):
        step = (eccentric - e * math.sin(eccentric) - mean_anomaly) / (1.0 - e * math.cos(eccentric))
        eccentric -= step
        if abs(step) < 1e-13:
            break
    true = 2.0 * math.atan2(math.sqrt(1.0 + e) * math.sin(eccentric / 2.0),
                            math.sqrt(1.0 - e) * math.cos(eccentric / 2.0))
    radius = a_km * (1.0 - e * math.cos(eccentric))
    return _rotate_inclined(radius * math.cos(true), radius * math.sin(true), 0.0, i)


def steps_for(fidelity: str, a_km: float, t_s: float) -> int:
    """RK4 steps for ``fidelity`` at semi-major axis ``a_km`` over ``t_s`` seconds.

    Steps scale with the number of orbital periods propagated, so the rung
    means the same discretisation at every ``t_prop``.
    """
    if fidelity not in STEPS_PER_ORBIT:
        raise ContractError(f"{fidelity!r} is not an RK4 rung (steps are per orbital period)")
    return max(8, math.ceil(STEPS_PER_ORBIT[fidelity] * t_s / period_s(a_km)))


def compute_ceiling(fidelity: str, a_m_min: float, t_s_max: float) -> float:
    """Worst-case flop estimate for ``fidelity`` over a window bounded by ``a_m_min`` and ``t_s_max``.

    The shortest period (smallest ``a``) and the longest propagation maximise
    the step count, so this is a true ceiling for any input inside those
    bounds -- what a pinned promotion budget reserves against.
    """
    if fidelity == "kepler-2body":
        return KEPLER_FLOPS
    return FLOPS_PER_STEP * steps_for(fidelity, a_m_min / 1000.0, t_s_max) + OVERHEAD_FLOPS


def _rk4_position(a_km: float, e: float, i: float, t_s: float, steps: int) -> tuple[float, float, float]:
    """Fixed-step RK4 on the two-body + J2 equations; the final position only."""
    position, velocity = initial_state(a_km, e, i)
    h = t_s / steps

    def deriv(pos: tuple[float, float, float], vel: tuple[float, float, float]):
        return vel, _accel(pos)

    for _ in range(steps):
        k1p, k1v = deriv(position, velocity)
        k2p, k2v = deriv(tuple(position[j] + 0.5 * h * k1p[j] for j in range(3)),
                         tuple(velocity[j] + 0.5 * h * k1v[j] for j in range(3)))
        k3p, k3v = deriv(tuple(position[j] + 0.5 * h * k2p[j] for j in range(3)),
                         tuple(velocity[j] + 0.5 * h * k2v[j] for j in range(3)))
        k4p, k4v = deriv(tuple(position[j] + h * k3p[j] for j in range(3)),
                         tuple(velocity[j] + h * k3v[j] for j in range(3)))
        position = tuple(position[j] + h / 6.0 * (k1p[j] + 2.0 * k2p[j] + 2.0 * k3p[j] + k4p[j]) for j in range(3))
        velocity = tuple(velocity[j] + h / 6.0 * (k1v[j] + 2.0 * k2v[j] + 2.0 * k3v[j] + k4v[j]) for j in range(3))
    return position


def _si(inputs: Mapping[str, float]) -> tuple[float, float, float, float]:
    """``(a_km, e, i, t_s)`` from SI inputs (``a_m`` in metres, ``t_prop`` in seconds)."""
    return float(inputs["a_m"]) / 1000.0, float(inputs["e"]), float(inputs["i"]), float(inputs["t_prop"])


def evaluate(inputs: dict, fidelity: str) -> Evaluation:
    """Propagate from perigee to ``t_prop`` at ``fidelity``; SI inputs, outputs in m."""
    if fidelity not in FIDELITIES:
        raise ContractError(f"orbit-j2 evaluates on the ladder {list(FIDELITIES)}, not {fidelity!r}")
    a_km, e, i, t_s = _si(inputs)
    if fidelity == "kepler-2body":
        x, y, z = _kepler_position(a_km, e, i, t_s)
        return Evaluation({"final_x": x * 1000.0, "final_y": y * 1000.0, "final_z": z * 1000.0},
                          ComputeMeasure("flop_estimate", KEPLER_FLOPS))
    steps = steps_for(fidelity, a_km, t_s)
    x, y, z = _rk4_position(a_km, e, i, t_s, steps)
    return Evaluation({"final_x": x * 1000.0, "final_y": y * 1000.0, "final_z": z * 1000.0},
                      ComputeMeasure("flop_estimate", FLOPS_PER_STEP * steps + OVERHEAD_FLOPS))


def truth_position(inputs_si: Mapping[str, float]) -> dict[str, float]:
    """The independent reference: DOP853 at rtol = atol = 1e-12 on the same J2 equations."""
    a_km, e, i, t_s = _si(inputs_si)
    position, velocity = initial_state(a_km, e, i)
    sol = solve_ivp(lambda t, y: (*y[3:], *_accel(tuple(y[:3]))), [0.0, t_s],
                    (*position, *velocity), method="DOP853", rtol=1e-12, atol=1e-12)
    if not sol.success:
        raise ContractError(f"DOP853 reference propagation failed: {sol.message}")
    x, y, z = (float(v) * 1000.0 for v in sol.y[:3, -1])
    return {"final_x": x, "final_y": y, "final_z": z}


def compute_reference() -> ReferenceSolution:
    """The DOP853 final position at the canonical inputs, recomputed on demand."""
    si = dict(CANONICAL)
    values = truth_position(si)
    return ReferenceSolution(
        method="dop853-j2",
        inputs={name: {"value": value, "unit": unit} for name, unit, value in (
            ("a_m", "m", CANONICAL["a_m"]), ("e", "1", CANONICAL["e"]),
            ("i", "rad", CANONICAL["i"]), ("t_prop", "s", CANONICAL["t_prop"]))},
        values=values,
        tolerance=Tolerance(absolute=40_000.0, relative=1e-9),
        reproduce="integrate the two-body + J2 equations from perigee (node and argument of perigee "
                  "zero) with DOP853 at rtol = atol = 1e-12; tolerance 40 km carries the coarsest rung "
                  "at the canonical inputs (kepler-2body, 31.8 km, its J2 omission), so every rung "
                  "passes and the agreement rows record the real per-rung errors.")


CONTRACT = SimulationModel(
    model_id="e28.orbit-j2", title="Two-body + J2 propagation from perigee, Kepler/RK4 ladder",
    fidelities=FIDELITIES, reference_fidelity="dop853-j2", checkable=FIDELITIES,
    inputs=(IOField("a_m", "m", "continuous", 6.6e6, 8.0e6, "semi-major axis"),
            IOField("e", "1", "continuous", 0.0, 0.10, "eccentricity"),
            IOField("i", "rad", "continuous", 0.0, math.pi / 2.0, "inclination"),
            IOField("t_prop", "s", "continuous", 1800.0, 10800.0, "propagation time from perigee")),
    outputs=(IOField("final_x", "m", "continuous", None, None, "inertial x of the final position"),
             IOField("final_y", "m", "continuous", None, None, "inertial y of the final position"),
             IOField("final_z", "m", "continuous", None, None, "inertial z of the final position")),
    cost=CostEstimate(0.01, ComputeMeasure("flop_estimate", compute_ceiling("rk4-j2-coarse", 6.6e6, 10800.0))),
    reference=compute_reference(),
    description="Perigee departure propagated under point-mass gravity plus zonal J2; Keplerian "
                "(no J2) screening rung, then fixed-step RK4 at 32/128/512 steps per period. "
                "Reference is an independent DOP853 integration of the same equations.")

CASE = register(ExperimentCase(CONTRACT, evaluate, compute_reference))
