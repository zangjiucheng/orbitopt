"""Independent qualification of attitude propagation (E21-02).

The production propagator (:mod:`.propagation`) integrates ``(q, omega)``
with fixed-step RK4 and renormalises the quaternion each step. This module
qualifies it *without reusing that integrator*: it imports only the public
entry points (``propagate_torque_free``, ``propagate_constant_torque``,
``dcm_from_quaternion``, ``pointing_error_rad``, ``shortest_arc_quaternion``,
``run_stage``) and derives its references independently:

* **Closed-form fixtures.** Principal-axis spin, axisymmetric torque-free
  precession, and constant torque about a principal axis each have an
  analytic ``(q, omega)(t)``; the isotropic constant-torque case has an
  analytic ``omega(t)`` and an analytic energy integral.
* **Invariants.** Torque-free motion conserves inertial angular momentum
  and kinetic energy; the inertial momentum here is built from an
  independently constructed DCM (quaternion sandwich), not the production
  DCM formula.
* **A second integrator on a different state.** A Lie-group midpoint
  scheme on the rotation matrix ``R`` (``dR/dt = -[omega]_x R``, exact
  Rodrigues update) with Euler's equations written in component form --
  no quaternion state, no RK4, no shared derivative.
* **Frame/sign checks.** The DCM is checked against the quaternion
  sandwich definition, body-axis directions against the right-hand rule,
  and the shortest-arc / pointing-error helpers against independent
  expectations.

``qualify_propagation()`` runs the battery and returns a JSON-safe
:class:`QualificationReport`. Stdlib only, like the rest of the package.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .contracts import (AttitudeContractError, AttitudeState, InertiaTensor,
                        PointingStage, PointingTarget)
from .propagation import (OrbitHistory, OrbitSample, dcm_from_quaternion,
                          pointing_error_rad, propagate_constant_torque,
                          propagate_torque_free, run_stage,
                          shortest_arc_quaternion)

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]
Mat3 = tuple[tuple[float, float, float], ...]


# ---------------------------------------------------------------- independent math
def _quat_mul(a: Quat, b: Quat) -> Quat:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def _quat_conj(q: Quat) -> Quat:
    n = math.sqrt(sum(c * c for c in q))
    if n <= 0.0:
        raise AttitudeContractError("zero quaternion has no conjugate")
    return (q[0] / n, -q[1] / n, -q[2] / n, -q[3] / n)


def _unit(v: Sequence[float], where: str = "vector") -> Vec3:
    n = math.sqrt(sum(float(c) * float(c) for c in v))
    if n <= 0.0:
        raise AttitudeContractError(f"zero {where} cannot be a direction")
    return tuple(float(c) / n for c in v)  # type: ignore[return-value]


def axis_angle_quaternion(axis: Sequence[float], angle_rad: float) -> Quat:
    """Active rotation by ``angle_rad`` about unit ``axis`` (right-hand rule)."""
    a = _unit(axis, "axis_angle axis")
    half = 0.5 * float(angle_rad)
    return (math.cos(half), *(math.sin(half) * c for c in a))


def body_vector_in_inertial(q: Quat, v: Sequence[float]) -> Vec3:
    """``R(q) v`` by the quaternion-sandwich definition: ``vec(q (x) (0,v) (x) q*)``."""
    return _quat_mul(_quat_mul(q, (0.0, *tuple(float(c) for c in v))), _quat_conj(q))[1:]


def independent_dcm(q: Quat) -> Mat3:
    """``R(q)`` built column-by-column from the sandwich definition.

    Independent of the production DCM formula: column ``j`` is the
    inertial image of body basis vector ``e_j``.
    """
    columns = [body_vector_in_inertial(q, e)
               for e in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))]
    return tuple(tuple(columns[j][i] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def kinetic_energy(state: AttitudeState, inertia: Sequence[float]) -> float:
    return 0.5 * sum(float(inertia[i]) * state.omega_rad_s[i] ** 2 for i in range(3))


def inertial_angular_momentum(state: AttitudeState, inertia: Sequence[float]) -> Vec3:
    """``H_inertial = R(q) (I * omega)``, via the independent DCM."""
    h_body = tuple(float(inertia[i]) * state.omega_rad_s[i] for i in range(3))
    r = independent_dcm(state.quaternion)
    return tuple(sum(r[i][j] * h_body[j] for j in range(3)) for i in range(3))


# ---------------------------------------------------------------- analytic fixtures
def _parallel_axis(v: Sequence[float], where: str) -> int:
    """Index of the principal axis ``v`` lies on, or raise if it does not."""
    for i in range(3):
        if all(abs(float(v[j])) <= 1e-12 for j in range(3) if j != i):
            return i
    raise AttitudeContractError(f"{where} {tuple(v)} is not parallel to a principal axis")


def principal_axis_state(initial: AttitudeState, inertia: Sequence[float], t_s: float) -> AttitudeState:
    """Analytic torque-free spin about a principal axis: ``omega`` constant,
    ``q(t) = q0 (x) exp(omega * dt)``."""
    dt = float(t_s) - initial.t_s
    axis = _parallel_axis(initial.omega_rad_s, "principal_axis_state omega")
    omega = tuple(float(c) for c in initial.omega_rad_s)
    q = _quat_mul(initial.quaternion, axis_angle_quaternion(
        tuple(1.0 if j == axis else 0.0 for j in range(3)),
        omega[axis] * dt))
    return AttitudeState(t_s=float(t_s), quaternion=q, omega_rad_s=omega)


def axisymmetric_omega(omega0: Sequence[float], inertia: Sequence[float], t_s: float) -> Vec3:
    """Analytic torque-free ``omega(t)`` for ``I = (I1, I1, I3)``.

    ``r`` is constant; ``(p, q)`` rotate at ``Omega = (I1 - I3) r / I1``:
    ``p + i q = (p0 + i q0) exp(-i Omega t)``.
    """
    if abs(float(inertia[0]) - float(inertia[1])) > 1e-12 * max(1.0, abs(float(inertia[0]))):
        raise AttitudeContractError(f"axisymmetric_omega needs Ixx == Iyy, got {tuple(inertia)}")
    dt = float(t_s)
    omega_rate = (float(inertia[0]) - float(inertia[2])) / float(inertia[0]) * float(omega0[2])
    c, s = math.cos(omega_rate * dt), math.sin(omega_rate * dt)
    return (float(omega0[0]) * c + float(omega0[1]) * s,
            float(omega0[1]) * c - float(omega0[0]) * s,
            float(omega0[2]))


def constant_torque_principal_axis_state(initial: AttitudeState, inertia: Sequence[float],
                                         torque: Sequence[float], t_s: float) -> AttitudeState:
    """Analytic constant torque about a principal axis, with ``omega0``
    parallel to it: the gyroscopic term vanishes, ``omega`` is linear and
    the rotation angle is ``w0*dt + tau*dt^2 / (2 I_axis)``."""
    dt = float(t_s) - initial.t_s
    axis = _parallel_axis(torque, "constant_torque_principal_axis_state torque")
    if _parallel_axis(initial.omega_rad_s, "constant_torque_principal_axis_state omega") != axis:
        raise AttitudeContractError("omega0 must be parallel to the torque axis")
    omega = tuple(float(initial.omega_rad_s[i])
                  + float(torque[i]) / float(inertia[i]) * dt for i in range(3))
    angle = float(initial.omega_rad_s[axis]) * dt \
        + float(torque[axis]) / (2.0 * float(inertia[axis])) * dt * dt
    q = _quat_mul(initial.quaternion, axis_angle_quaternion(
        tuple(1.0 if j == axis else 0.0 for j in range(3)), angle))
    return AttitudeState(t_s=float(t_s), quaternion=q, omega_rad_s=omega)


def constant_torque_isotropic_omega(initial: AttitudeState, inertia: Sequence[float],
                                    torque: Sequence[float], t_s: float) -> Vec3:
    """``omega(t) = omega0 + tau * dt / I`` for an isotropic inertia."""
    if not (abs(float(inertia[0]) - float(inertia[1])) <= 1e-12
            and abs(float(inertia[0]) - float(inertia[2])) <= 1e-12):
        raise AttitudeContractError(f"constant_torque_isotropic_omega needs isotropic inertia, got {tuple(inertia)}")
    dt = float(t_s) - initial.t_s
    return tuple(float(initial.omega_rad_s[i]) + float(torque[i]) / float(inertia[0]) * dt
                 for i in range(3))


# ---------------------------------------------------------------- independent integrator
def _omega_dot(omega: Vec3, inertia: Sequence[float], torque: Vec3) -> Vec3:
    """Euler's equations in component form (no cross product)."""
    i1, i2, i3 = (float(c) for c in inertia)
    p, q, r = omega
    return ((torque[0] + (i2 - i3) * q * r) / i1,
            (torque[1] + (i3 - i1) * r * p) / i2,
            (torque[2] + (i1 - i2) * p * q) / i3)


def _rodrigues(a: Vec3) -> Mat3:
    """``exp([a]_x)``: the active rotation by ``|a|`` about ``a / |a|``."""
    theta = math.sqrt(sum(c * c for c in a))
    if theta < 1e-8:
        # Series to O(theta^2); the step rotation is small.
        k = [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]]
        return tuple(tuple((1.0 if i == j else 0.0) + k[i][j] + 0.5 * sum(k[i][m] * k[m][j] for m in range(3))
                           for j in range(3)) for i in range(3))  # type: ignore[return-value]
    k = [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]]
    k2 = [[sum(k[i][m] * k[m][j] for m in range(3)) for j in range(3)] for i in range(3)]
    s = math.sin(theta) / theta
    c = (1.0 - math.cos(theta)) / (theta * theta)
    return tuple(tuple((1.0 if i == j else 0.0) + s * k[i][j] + c * k2[i][j]
                       for j in range(3)) for i in range(3))  # type: ignore[return-value]


def reference_propagate(initial: AttitudeState, inertia: Sequence[float], torque: Vec3,
                        end_s: float, *, dt_s: float = 0.001) -> list[tuple[float, Mat3, Vec3]]:
    """Lie-group midpoint reference on ``(R, omega)``.

    ``R`` starts as the independent DCM of the initial quaternion and
    advances by the exact Rodrigues update ``R <- R exp(h [omega_mid]_x)``
    (``dR/dt = R [omega]_x`` for a body->inertial ``R``); ``omega`` uses
    the component-form Euler derivative. Returns ``(t, R, omega)`` samples.
    """
    if dt_s <= 0.0 or end_s <= initial.t_s:
        raise AttitudeContractError("reference_propagate needs dt_s > 0 and end_s > initial t_s")
    r = independent_dcm(initial.quaternion)
    omega = tuple(float(c) for c in initial.omega_rad_s)
    samples = [(float(initial.t_s), r, omega)]
    t = float(initial.t_s)
    while t < end_s - 1e-12:
        h = min(dt_s, end_s - t)
        omega_mid = tuple(omega[i] + 0.5 * h * _omega_dot(omega, inertia, torque)[i] for i in range(3))
        rot = _rodrigues(tuple(h * c for c in omega_mid))
        r = tuple(tuple(sum(r[i][m] * rot[m][j] for m in range(3)) for j in range(3))
                  for i in range(3))  # type: ignore[return-value]
        omega = tuple(omega_mid[i] + 0.5 * h * _omega_dot(omega_mid, inertia, torque)[i]
                      for i in range(3))
        t += h
        samples.append((t, r, omega))
    return samples


# ---------------------------------------------------------------- report
@dataclass(frozen=True)
class QualificationCheck:
    name: str
    reference: str
    passed: bool
    max_error: float
    tolerance: float

    def to_dict(self) -> dict:
        return {"name": self.name, "reference": self.reference, "passed": self.passed,
                "max_error": self.max_error, "tolerance": self.tolerance}


@dataclass(frozen=True)
class QualificationReport:
    checks: tuple[QualificationCheck, ...]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    def to_dict(self) -> dict:
        return {"format": "orbitopt-e21-02-attitude-qualification-1.0",
                "passed": self.passed,
                "checks": [c.to_dict() for c in self.checks]}


def _check(name: str, reference: str, max_error: float, tolerance: float) -> QualificationCheck:
    return QualificationCheck(name=name, reference=reference,
                              passed=bool(max_error <= tolerance),
                              max_error=float(max_error), tolerance=float(tolerance))


def _quat_error(a: Quat, b: Quat) -> float:
    """Quaternion distance up to the double-cover sign."""
    sign = -1.0 if sum(x * y for x, y in zip(a, b)) < 0.0 else 1.0
    return max(abs(x - sign * y) for x, y in zip(a, b))


def _vec_error(a: Sequence[float], b: Sequence[float]) -> float:
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def _mat_error(a: Mat3, b: Mat3) -> float:
    return max(abs(a[i][j] - b[i][j]) for i in range(3) for j in range(3))


def _reference_comparison(initial: AttitudeState, inertia, torque, end_s: float,
                          dt_s: float) -> float:
    production = propagate_constant_torque(initial, inertia, torque, end_s, dt_s=dt_s)
    reference = reference_propagate(initial, inertia, tuple(float(c) for c in torque), end_s, dt_s=dt_s)
    assert len(production) == len(reference)
    return max(max(_mat_error(independent_dcm(s.quaternion), r), _vec_error(s.omega_rad_s, om))
               for s, (_, r, om) in zip(production, reference))


def qualify_propagation() -> QualificationReport:
    """Run the E21-02 battery against the production propagators."""
    checks: list[QualificationCheck] = []

    # 1. Torque-free spin about a principal axis, non-identity q0.
    q0 = axis_angle_quaternion(_unit((1.0, 2.0, 3.0)), 0.7)
    initial = AttitudeState(t_s=0.0, quaternion=q0, omega_rad_s=(0.0, 0.0, -0.35))
    final = propagate_torque_free(initial, (4.0, 9.0, 16.0), 2.3, dt_s=0.002)[-1]
    analytic = principal_axis_state(initial, (4.0, 9.0, 16.0), 2.3)
    checks.append(_check("torque_free_principal_axis", "analytic",
                         max(_quat_error(final.quaternion, analytic.quaternion),
                             _vec_error(final.omega_rad_s, analytic.omega_rad_s)), 1e-6))

    # 2. Axisymmetric torque-free precession + inertial invariants.
    initial = AttitudeState(t_s=0.0, quaternion=(1.0, 0.0, 0.0, 0.0), omega_rad_s=(0.3, -0.2, 0.4))
    states = propagate_torque_free(initial, (2.0, 2.0, 5.0), 1.7, dt_s=0.001)
    omega_err = max(_vec_error(s.omega_rad_s, axisymmetric_omega(initial.omega_rad_s, (2.0, 2.0, 5.0), s.t_s))
                    for s in states)
    checks.append(_check("torque_free_axisymmetric_omega", "analytic", omega_err, 1e-6))
    h0 = inertial_angular_momentum(initial, (2.0, 2.0, 5.0))
    e0 = kinetic_energy(initial, (2.0, 2.0, 5.0))
    checks.append(_check("torque_free_inertial_invariants", "invariant",
                         max(_vec_error(inertial_angular_momentum(s, (2.0, 2.0, 5.0)), h0) for s in states),
                         1e-6))
    checks.append(_check("torque_free_energy_invariant", "invariant",
                         max(abs(kinetic_energy(s, (2.0, 2.0, 5.0)) - e0) for s in states), 1e-8))

    # 3. Triaxial torque-free against the independent rotation-matrix integrator.
    q0 = axis_angle_quaternion(_unit((0.5, -1.0, 0.25)), -0.4)
    initial = AttitudeState(t_s=0.0, quaternion=q0, omega_rad_s=(0.3, 0.2, -0.15))
    checks.append(_check("torque_free_triaxial_reference", "independent-integrator",
                         _reference_comparison(initial, (10.0, 20.0, 30.0), (0.0, 0.0, 0.0), 2.0, 0.001),
                         1e-4))

    # 4. Constant torque about a principal axis (analytic q and omega).
    initial = AttitudeState(t_s=0.0, quaternion=(1.0, 0.0, 0.0, 0.0), omega_rad_s=(0.0, 0.0, 0.2))
    final = propagate_constant_torque(initial, (10.0, 20.0, 30.0), (0.0, 0.0, 3.0), 2.0, dt_s=0.001)[-1]
    analytic = constant_torque_principal_axis_state(initial, (10.0, 20.0, 30.0), (0.0, 0.0, 3.0), 2.0)
    checks.append(_check("constant_torque_principal_axis", "analytic",
                         max(_quat_error(final.quaternion, analytic.quaternion),
                             _vec_error(final.omega_rad_s, analytic.omega_rad_s)), 1e-6))

    # 5. Isotropic constant torque: omega linear, energy integral exact.
    initial = AttitudeState(t_s=0.0, quaternion=(1.0, 0.0, 0.0, 0.0), omega_rad_s=(0.1, 0.2, 0.3))
    states = propagate_constant_torque(initial, (10.0, 10.0, 10.0), (1.0, 2.0, -1.0), 1.5, dt_s=0.001)
    checks.append(_check("constant_torque_isotropic_omega", "analytic",
                         max(_vec_error(s.omega_rad_s,
                                        constant_torque_isotropic_omega(initial, (10.0, 10.0, 10.0),
                                                                         (1.0, 2.0, -1.0), s.t_s))
                             for s in states), 1e-8))
    tau = (1.0, 2.0, -1.0)
    energy_err = 0.0
    for s in states:
        expected = kinetic_energy(initial, (10.0, 10.0, 10.0)) \
            + sum(initial.omega_rad_s[i] * tau[i] for i in range(3)) * s.t_s \
            + sum(c * c for c in tau) * s.t_s ** 2 / (2.0 * 10.0)
        energy_err = max(energy_err, abs(kinetic_energy(s, (10.0, 10.0, 10.0)) - expected))
    checks.append(_check("constant_torque_isotropic_energy", "analytic", energy_err, 1e-6))

    # 6. General constant torque against the independent integrator.
    initial = AttitudeState(t_s=0.0, quaternion=(1.0, 0.0, 0.0, 0.0), omega_rad_s=(0.2, 0.1, 0.0))
    checks.append(_check("constant_torque_general_reference", "independent-integrator",
                         _reference_comparison(initial, (10.0, 20.0, 30.0), (0.5, -1.0, 0.25), 2.0, 0.001),
                         1e-4))

    # 7. Production DCM against the sandwich definition.
    quats = [(1.0, 0.0, 0.0, 0.0),
             (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)),
             (math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0),
             axis_angle_quaternion(_unit((1.0, 2.0, 3.0)), 0.9),
             axis_angle_quaternion(_unit((-2.0, 0.5, 1.0)), -1.3)]
    checks.append(_check("dcm_sandwich_agreement", "independent-dcm",
                         max(_mat_error(dcm_from_quaternion(q), independent_dcm(q)) for q in quats),
                         1e-12))

    # 8. Spin sign: a body rate about +z (resp. +y) rotates body +x by
    #    +angle (resp. into -z) in inertial coordinates, right-hand rule.
    final = propagate_torque_free(
        AttitudeState(t_s=0.0, quaternion=(1.0, 0.0, 0.0, 0.0), omega_rad_s=(0.0, 0.0, 0.5)),
        (10.0, 10.0, 10.0), 2.0, dt_s=0.01)[-1]
    checks.append(_check("spin_sign_about_z", "analytic",
                         _vec_error(body_vector_in_inertial(final.quaternion, (1.0, 0.0, 0.0)),
                                    (math.cos(1.0), math.sin(1.0), 0.0)), 1e-8))
    final = propagate_torque_free(
        AttitudeState(t_s=0.0, quaternion=(1.0, 0.0, 0.0, 0.0), omega_rad_s=(0.0, 0.5, 0.0)),
        (10.0, 10.0, 10.0), 2.0, dt_s=0.01)[-1]
    checks.append(_check("spin_sign_about_y", "analytic",
                         _vec_error(body_vector_in_inertial(final.quaternion, (1.0, 0.0, 0.0)),
                                    (math.cos(1.0), 0.0, -math.sin(1.0))), 1e-8))

    # 9. Shortest arc and pointing error against independent expectations.
    pairs = [((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)),
             ((1.0, 2.0, 3.0), (-0.5, 1.0, 0.25)), ((0.0, 0.0, 1.0), (0.3, -0.7, 0.2)),
             # antipodal, off the coordinate axes: the half-turn axis must be perpendicular
             ((1.0, 1.0, 0.0), (-1.0, -1.0, 0.0)), ((0.2, -0.3, 0.9), (-0.2, 0.3, -0.9))]
    arc_err = max(_vec_error(body_vector_in_inertial(shortest_arc_quaternion(a, b), _unit(a)), _unit(b))
                  for a, b in pairs)
    err_cases = []
    for q, target in (((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                      ((math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)), (0.0, -1.0, 0.0)),
                      (axis_angle_quaternion(_unit((1.0, 2.0, 3.0)), 0.9), (1.0, 2.0, 3.0))):
        expected = math.acos(max(-1.0, min(1.0, sum(
            body_vector_in_inertial(q, (1.0, 0.0, 0.0))[i] * _unit(target)[i] for i in range(3)))))
        err_cases.append(abs(pointing_error_rad(q, (1.0, 0.0, 0.0), target) - expected))
    checks.append(_check("shortest_arc_and_pointing_error", "independent-dcm",
                         max([arc_err, *err_cases]), 1e-12))

    # 10. Gyroscopic sign: I=(1,2,3), omega=(0.4,0.3,0) gives
    #     r_dot = (I1 - I2) p q / I3 < 0, so r goes negative.
    final = propagate_torque_free(
        AttitudeState(t_s=0.0, quaternion=(1.0, 0.0, 0.0, 0.0), omega_rad_s=(0.4, 0.3, 0.0)),
        (1.0, 2.0, 3.0), 0.1, dt_s=0.001)[-1]
    checks.append(_check("gyroscopic_sign", "analytic", abs(final.omega_rad_s[2] + 0.004), 1e-4))

    # 11. A nadir stage must point the body axis at nadir in inertial
    #     coordinates (not at its reflection), and report that error.
    history = OrbitHistory(frame="GCRS", samples=(
        OrbitSample(0.0, (7.0e6, 0.0, 0.0), (0.0, 7.5e3, 0.0)),
        OrbitSample(60.0, (6.9e6, 7.0e5, 0.0), (-7.5e2, 7.4e3, 0.0)),
        OrbitSample(120.0, (6.6e6, 1.4e6, 0.0), (-1.5e3, 7.3e3, 0.0))))
    stage = PointingStage(stage_id="nadir-qual", kind="pointing", start_s=0.0, end_s=120.0,
                          inertia=InertiaTensor((10.0, 10.0, 10.0)), kp=50.0, kd=10.0,
                          target=PointingTarget(mode="nadir"))
    run = run_stage(stage, AttitudeState.identity(), orbit_history=history, dt_s=0.05)
    final_state = run.final_state
    nadir = _unit((-history.samples[-1].position_m[0], -history.samples[-1].position_m[1],
                   -history.samples[-1].position_m[2]))
    true_angle = math.acos(max(-1.0, min(1.0, sum(
        body_vector_in_inertial(final_state.quaternion, (1.0, 0.0, 0.0))[i] * nadir[i]
        for i in range(3)))))
    checks.append(_check("pointing_stage_true_pointing", "analytic", true_angle, 0.05))
    checks.append(_check("pointing_stage_reported_error", "independent-dcm",
                         abs(run.samples[-1].pointing_error_rad - true_angle), 1e-9))

    # 12. Frame discipline: a GCRS stage refuses an ECEF history.
    try:
        run_stage(stage, AttitudeState.identity(),
                  orbit_history=OrbitHistory(frame="ECEF", samples=history.samples), dt_s=0.05)
    except AttitudeContractError:
        checks.append(_check("stage_refuses_frame_mismatch", "contract", 0.0, 0.0))
    else:  # pragma: no cover - only on regression
        checks.append(_check("stage_refuses_frame_mismatch", "contract", 1.0, 0.0))

    return QualificationReport(checks=tuple(checks))
