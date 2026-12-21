"""Rigid-body attitude propagation for E21-01 stages.

Euler's equations for a torque-free / externally-torqued rigid body, with
quaternion attitude, integrated by fixed-step RK4 (quaternion renormalised
after every step, as in ``orbitopt.flightlab.sixdof.rigidbody``):

``I * omega_dot = tau - omega x (I * omega)``, ``dq/dt = 1/2 q (x) (0, omega)``

A stage run drives that plant with a PD controller on the attitude error
``q_err = q_desired^-1 (x) q`` (sign verified against the rotation matrix
in ``contracts``: ``R(q)`` is the active body -> inertial map,
``v_inertial = R(q) v_body``). The commanded torque
passes through the stage's declared :class:`ActuatorSpec` fidelity:
``ideal`` applies it directly, ``saturated`` clamps it to
``max_torque_n_m``, ``saturated_lagged`` adds a first-order lag state.
Saturation is applied inside the RK4 derivative; the lag is solved exactly
per step (zero-order-held command) and the RK4 stages see its step mean,
so the fidelity is a property of the integration, not a post-hoc clamp.

Pointing stages take their desired attitude from an :class:`OrbitHistory`:
``nadir`` is ``-r_hat``, ``velocity`` is ``v_hat``, ``sun`` is the
history's Sun direction, ``fixed_inertial`` is the declared direction.
The history is linearly interpolated and refuses queries outside its span
-- a stage never silently extrapolates an orbit it was not given.

``propagate_torque_free`` / ``propagate_constant_torque`` are the
uncontrolled fixtures E21-02 qualifies against analytic solutions; they
share the same derivative, so a controller bug cannot hide in a second
integrator.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from typing import Sequence

from .contracts import (AttitudeContractError, AttitudeHistory, AttitudeSample,
                        AttitudeStage, AttitudeState, PointingStage, PointingTarget,
                        SlewStage, _finite, _unit, _vec3)

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]


# ---------------------------------------------------------------- quaternion math
def quat_mul(a: Quat, b: Quat) -> Quat:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def quat_inverse(q: Quat) -> Quat:
    n = sum(c * c for c in q)
    if n <= 0.0:
        raise AttitudeContractError("zero quaternion has no inverse")
    return (q[0] / n, -q[1] / n, -q[2] / n, -q[3] / n)


def quat_normalize(q: Quat) -> Quat:
    n = math.sqrt(sum(c * c for c in q))
    if n <= 0.0:
        raise AttitudeContractError("zero quaternion is not a rotation")
    return tuple(c / n for c in q)  # type: ignore[return-value]


def dcm_from_quaternion(q: Quat) -> tuple[tuple[float, ...], ...]:
    """``R(q)`` with ``v_inertial = R(q) v_body``: the active
    body -> inertial map (scalar-first, same formula as
    ``orbitopt.flightlab.sixdof.rigidbody.dcm_from_quaternion``)."""
    w, x, y, z = quat_normalize(q)
    return ((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
            (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
            (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)))


def apply_dcm(r: Sequence[Sequence[float]], v: Sequence[float]) -> Vec3:
    return tuple(sum(r[i][j] * v[j] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def shortest_arc_quaternion(from_dir: Sequence[float], to_dir: Sequence[float]) -> Quat:
    """Quaternion whose ``R(q)`` maps unit vector ``from_dir`` to ``to_dir``."""
    d = _unit(_vec3(from_dir, "shortest_arc from_dir"), "shortest_arc from_dir")
    b = _unit(_vec3(to_dir, "shortest_arc to_dir"), "shortest_arc to_dir")
    dot = max(-1.0, min(1.0, sum(d[i] * b[i] for i in range(3))))
    if dot > 1.0 - 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    if dot < -1.0 + 1e-12:
        # Half-turn about any axis perpendicular to ``d``.
        e = (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 else (0.0, 1.0, 0.0)
        perp = (d[1] * e[2] - d[2] * e[1], d[2] * e[0] - d[0] * e[2], d[0] * e[1] - d[1] * e[0])
        return (0.0, *_unit(perp, "shortest_arc antipodal axis"))
    axis = (d[1] * b[2] - d[2] * b[1], d[2] * b[0] - d[0] * b[2], d[0] * b[1] - d[1] * b[0])
    n = math.sqrt(sum(c * c for c in axis))
    half = 0.5 * math.acos(dot)
    return (math.cos(half), *(math.sin(half) * c / n for c in axis))


def pointing_error_rad(q: Quat, body_axis: Sequence[float], target_dir: Sequence[float]) -> float:
    """Angle between ``body_axis`` as seen inertially and ``target_dir``."""
    b = _unit(_vec3(body_axis, "pointing_error body_axis"), "pointing_error body_axis")
    d = _unit(_vec3(target_dir, "pointing_error target_dir"), "pointing_error target_dir")
    body_inertial = apply_dcm(dcm_from_quaternion(q), b)
    dot = max(-1.0, min(1.0, sum(body_inertial[i] * d[i] for i in range(3))))
    return math.acos(dot)


def _error_vector(q_desired: Quat, q: Quat) -> Vec3:
    """Axis-angle error ``q_desired^-1 (x) q`` as a vector in radians, with
    the shortest representation (``w`` made non-negative)."""
    q_err = quat_normalize(quat_mul(quat_inverse(q_desired), q))
    if q_err[0] < 0.0:
        q_err = tuple(-c for c in q_err)  # type: ignore[assignment]
    return tuple(2.0 * c for c in q_err[1:])  # type: ignore[return-value]


# ---------------------------------------------------------------- orbit history
@dataclass(frozen=True)
class OrbitSample:
    """One orbit-history sample: position / velocity in the stage frame,
    optional inertial Sun direction (unit, checked)."""

    t_s: float
    position_m: Vec3
    velocity_m_s: Vec3
    sun_direction: Vec3 | None = None

    def __post_init__(self):
        object.__setattr__(self, "t_s", _finite(self.t_s, "OrbitSample.t_s"))
        object.__setattr__(self, "position_m", _vec3(self.position_m, "OrbitSample.position_m"))
        object.__setattr__(self, "velocity_m_s", _vec3(self.velocity_m_s, "OrbitSample.velocity_m_s"))
        if self.sun_direction is not None:
            object.__setattr__(self, "sun_direction",
                               _unit(_vec3(self.sun_direction, "OrbitSample.sun_direction"),
                                     "OrbitSample.sun_direction"))


@dataclass(frozen=True)
class OrbitHistory:
    """A strictly increasing orbit history a pointing stage interpolates."""

    frame: str
    samples: tuple[OrbitSample, ...]

    def __post_init__(self):
        from .contracts import MISSION_FRAMES

        if self.frame not in MISSION_FRAMES:
            raise AttitudeContractError(f"orbit history frame {self.frame!r} not in {MISSION_FRAMES}")
        samples = tuple(self.samples)
        if len(samples) < 2:
            raise AttitudeContractError("OrbitHistory needs at least two samples to interpolate")
        if any(b.t_s <= a.t_s for a, b in zip(samples, samples[1:])):
            raise AttitudeContractError("OrbitHistory sample times must strictly increase")
        if any(not isinstance(s, OrbitSample) for s in samples):
            raise AttitudeContractError("OrbitHistory samples must be OrbitSample")
        object.__setattr__(self, "samples", samples)

    @property
    def start_s(self) -> float:
        return self.samples[0].t_s

    @property
    def end_s(self) -> float:
        return self.samples[-1].t_s

    def _bracket(self, t_s: float) -> tuple[OrbitSample, OrbitSample, float]:
        t = _finite(t_s, "OrbitHistory query time")
        if t < self.start_s or t > self.end_s:
            raise AttitudeContractError(
                f"OrbitHistory query t={t} outside [{self.start_s}, {self.end_s}] -- "
                "refusing to extrapolate")
        i = bisect_left(self.samples, t, key=lambda sample: sample.t_s)
        if self.samples[i].t_s == t:
            return self.samples[i], self.samples[i], 0.0
        a, b = self.samples[i - 1], self.samples[i]
        return a, b, (t - a.t_s) / (b.t_s - a.t_s)

    def state_at(self, t_s: float) -> tuple[Vec3, Vec3, Vec3 | None]:
        """Linearly interpolated ``(position, velocity, sun_direction)``."""
        a, b, f = self._bracket(t_s)
        interp = lambda u, v: tuple(u[i] + f * (v[i] - u[i]) for i in range(3))  # noqa: E731
        sun = None
        if a.sun_direction is not None and b.sun_direction is not None:
            sun = _unit(interp(a.sun_direction, b.sun_direction), "interpolated sun_direction")
        elif a.sun_direction is not None or b.sun_direction is not None:
            raise AttitudeContractError("OrbitHistory: sun_direction present on one bracketing sample only")
        return interp(a.position_m, b.position_m), interp(a.velocity_m_s, b.velocity_m_s), sun

    def target_direction(self, target: PointingTarget, t_s: float) -> Vec3:
        """The inertial direction ``target`` names at ``t_s``."""
        if target.mode == "fixed_inertial":
            assert target.fixed_direction is not None
            return target.fixed_direction
        r, v, sun = self.state_at(t_s)
        if target.mode == "nadir":
            return _unit(tuple(-c for c in r), "nadir direction")
        if target.mode == "velocity":
            return _unit(v, "velocity direction")
        if target.mode == "sun":
            if sun is None:
                raise AttitudeContractError(
                    "pointing target 'sun' needs an OrbitHistory carrying sun_direction")
            return sun
        raise AttitudeContractError(f"unknown pointing mode {target.mode!r}")


# ---------------------------------------------------------------- dynamics
def _deriv(y: Sequence[float], inertia: Vec3, torque: Vec3) -> tuple[float, ...]:
    q = quat_normalize(tuple(y[0:4]))  # type: ignore[arg-type]
    omega = tuple(y[4:7])  # type: ignore[type-arg]
    w, x, yy, z = q
    p, qq, r = omega
    dq = (0.5 * (-(x * p + yy * qq + z * r)),
          0.5 * (w * p + yy * r - z * qq),
          0.5 * (w * qq + z * p - x * r),
          0.5 * (w * r + x * qq - yy * p))
    iw = tuple(inertia[i] * omega[i] for i in range(3))
    cross = (omega[1] * iw[2] - omega[2] * iw[1],
             omega[2] * iw[0] - omega[0] * iw[2],
             omega[0] * iw[1] - omega[1] * iw[0])
    omega_dot = tuple((torque[i] - cross[i]) / inertia[i] for i in range(3))
    return (*dq, *omega_dot)


def _rk4_step(y: Sequence[float], dt: float, inertia: Vec3, torque_fn) -> tuple[float, ...]:
    """Pass dimensionless stage fractions to torque_fn. Callers convert them to seconds."""
    k1 = _deriv(y, inertia, torque_fn(0.0, y))
    y2 = tuple(y[i] + 0.5 * dt * k1[i] for i in range(7))
    k2 = _deriv(y2, inertia, torque_fn(0.5, y2))
    y3 = tuple(y[i] + 0.5 * dt * k2[i] for i in range(7))
    k3 = _deriv(y3, inertia, torque_fn(0.5, y3))
    y4 = tuple(y[i] + dt * k3[i] for i in range(7))
    k4 = _deriv(y4, inertia, torque_fn(1.0, y4))
    out = tuple(y[i] + dt / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(7))
    return (*quat_normalize(out[0:4]), *out[4:])  # type: ignore[return-value]


def _integrate(initial: AttitudeState, end_s: float, inertia: Vec3, torque_fn,
               *, dt_s: float, sample_every: int) -> tuple[AttitudeState, ...]:
    if dt_s <= 0.0:
        raise AttitudeContractError(f"dt_s must be positive, got {dt_s}")
    if sample_every < 1:
        raise AttitudeContractError(f"sample_every must be >= 1, got {sample_every}")
    if end_s <= initial.t_s:
        raise AttitudeContractError(f"end_s {end_s} must exceed initial t_s {initial.t_s}")
    y = (*quat_normalize(initial.quaternion), *initial.omega_rad_s)
    states = [initial]
    t, step = float(initial.t_s), 0
    while t < end_s - 1e-12:
        h = min(dt_s, end_s - t)
        y = _rk4_step(y, h, inertia, lambda frac, yy, _t=t, _h=h: torque_fn(_t + frac * _h, yy))
        t += h
        step += 1
        if step % sample_every == 0 or t >= end_s - 1e-12:
            states.append(AttitudeState(t_s=t, quaternion=y[0:4], omega_rad_s=y[4:]))  # type: ignore[arg-type]
    return tuple(states)


def propagate_torque_free(initial: AttitudeState, inertia: Sequence[float],
                          end_s: float, *, dt_s: float = 0.01, sample_every: int = 1) -> tuple[AttitudeState, ...]:
    """Torque-free Euler propagation (conserves angular momentum and energy
    up to integrator error) -- the E21-02 analytic-fixture entry point."""
    return _integrate(initial, end_s, _vec3(inertia, "inertia"), lambda _t, _y: (0.0, 0.0, 0.0),
                      dt_s=dt_s, sample_every=sample_every)


def propagate_constant_torque(initial: AttitudeState, inertia: Sequence[float],
                              torque_n_m: Sequence[float], end_s: float,
                              *, dt_s: float = 0.01, sample_every: int = 1) -> tuple[AttitudeState, ...]:
    """Constant-torque propagation in body axes."""
    tau = _vec3(torque_n_m, "torque_n_m")
    return _integrate(initial, end_s, _vec3(inertia, "inertia"), lambda _t, _y: tau,
                      dt_s=dt_s, sample_every=sample_every)


# ---------------------------------------------------------------- stage execution
def _desired_quaternion(stage: AttitudeStage, history: OrbitHistory | None, t_s: float) -> Quat:
    if isinstance(stage, SlewStage):
        return quat_normalize(stage.desired_quaternion)
    if isinstance(stage, PointingStage):
        if history is None:
            raise AttitudeContractError(
                f"pointing stage {stage.stage_id} needs an OrbitHistory")
        if history.frame != stage.frame:
            raise AttitudeContractError(
                f"orbit history frame {history.frame!r} != stage frame {stage.frame!r}")
        direction = history.target_direction(stage.target, t_s)
        # Active map: R(q_desired) must send the body axis to the target.
        return shortest_arc_quaternion(stage.target.body_axis, direction)
    # hold: desired is the initial attitude, set by run_stage via closure.
    raise AttitudeContractError(f"stage kind {stage.kind!r} has no desired-attitude law here")


def integration_steps(start_s: float, end_s: float, dt_s: float, event_times: Sequence[float]):
    """Yield integration intervals ending exactly on events and the stage boundary."""
    t = start_s
    for stop in sorted({end_s, *(x for x in event_times if start_s < x < end_s)}):
        while t < stop:
            following = min(t + dt_s, stop)
            if following <= t:
                raise AttitudeContractError("integration step cannot advance time")
            if stop - following < 1e-12:
                following = stop
            yield t, following, following == stop
            t = following


def run_stage(stage: AttitudeStage, initial: AttitudeState, *,
              orbit_history: OrbitHistory | None = None, dt_s: float = 0.01,
              event_times: Sequence[float] = (),
              sample_every: int = 1, external_torque_n_m: Sequence[float] = (0.0, 0.0, 0.0)
              ) -> AttitudeHistory:
    """Run one stage and return its :class:`AttitudeHistory`.

    PD control on the attitude error, torque passed through the declared
    actuator fidelity. ``external_torque_n_m`` is a constant body-frame
    disturbance added *after* the actuator (it is not actuator output).
    For a ``hold`` stage the desired attitude is ``initial``'s quaternion.
    Samples record the torque the actuator actually applied at each sample
    instant (lag state evaluated there), and the pointing error for
    pointing stages. Event times force a sample without resetting controller state.
    """
    if not isinstance(stage, AttitudeStage):
        raise AttitudeContractError(f"run_stage expects an AttitudeStage, got {stage!r}")
    if initial.t_s != stage.start_s:
        raise AttitudeContractError(
            f"initial state t_s {initial.t_s} != stage start_s {stage.start_s}")
    if isinstance(stage, PointingStage) and orbit_history is None:
        raise AttitudeContractError(f"pointing stage {stage.stage_id} needs an OrbitHistory")
    if orbit_history is not None and not (orbit_history.start_s <= stage.start_s
                                          and orbit_history.end_s >= stage.end_s):
        raise AttitudeContractError(
            f"orbit history [{orbit_history.start_s}, {orbit_history.end_s}] does not cover "
            f"stage [{stage.start_s}, {stage.end_s}]")
    dt_s = _finite(dt_s, "dt_s")
    if dt_s <= 0.0:
        raise AttitudeContractError(f"dt_s must be positive, got {dt_s}")
    if not isinstance(sample_every, int) or isinstance(sample_every, bool) or sample_every < 1:
        raise AttitudeContractError(f"sample_every must be an integer >= 1, got {sample_every!r}")
    external = _vec3(external_torque_n_m, "external_torque_n_m")
    inertia = stage.inertia.kg_m2
    actuator = stage.actuator
    level = actuator.fidelity.level
    q_hold = quat_normalize(initial.quaternion)
    # saturated_lagged: actuator output at the current step boundary.
    lag_out: Vec3 = (0.0, 0.0, 0.0)

    def command(t_s: float, y: Sequence[float]) -> Vec3:
        q_desired = q_hold if stage.kind == "hold" else _desired_quaternion(stage, orbit_history, t_s)
        err = _error_vector(q_desired, tuple(y[0:4]))  # type: ignore[arg-type]
        omega = tuple(y[4:7])  # type: ignore[type-arg]
        return tuple(-stage.kp * err[i] - stage.kd * omega[i] for i in range(3))

    def saturate(cmd: Vec3) -> Vec3:
        sat = actuator.max_torque_n_m
        assert sat is not None  # guaranteed by ActuatorSpec validation
        return tuple(max(-sat, min(sat, c)) for c in cmd)

    def actuator_output(t_s: float, y: Sequence[float]) -> Vec3:
        """What the actuator applies at ``(t_s, y)`` for ideal / saturated."""
        cmd = command(t_s, y)
        return cmd if level == "ideal" else saturate(cmd)

    y = (*q_hold, *initial.omega_rad_s)
    states: list[AttitudeState] = [initial]
    applied_at: list[Vec3] = [lag_out if level == "saturated_lagged" else actuator_output(stage.start_s, y)]
    steps = integration_steps(stage.start_s, stage.end_s, dt_s, event_times)
    for step, (t, following, landing) in enumerate(steps, 1):
        h = following - t
        if level == "saturated_lagged":
            # Zero-order hold on the saturated command over the step, as in
            # the 6-DOF plant. The first-order lag is solved exactly across
            # the step; the RK4 stages see the lag output's exact mean over
            # the step (same angular impulse), and the boundary output
            # advances once per step -- causal, no one-step lead.
            target = saturate(command(t, y))
            tau_lag = actuator.lag_time_constant_s
            assert tau_lag is not None
            decay = math.exp(-h / tau_lag)
            mean_frac = tau_lag / h * (1.0 - decay)
            held = tuple(target[i] + (lag_out[i] - target[i]) * mean_frac for i in range(3))
            applied = tuple(held[i] + external[i] for i in range(3))
            y = _rk4_step(y, h, inertia, lambda _frac, _yy, _a=applied: _a)
            lag_out = tuple(target[i] + (lag_out[i] - target[i]) * decay for i in range(3))
        else:
            y = _rk4_step(y, h, inertia,
                          lambda frac, yy, _t=t, _h=h: tuple(
                              c + e for c, e in zip(actuator_output(_t + frac * _h, yy), external)))
        t = following
        if step % sample_every == 0 or landing:
            states.append(AttitudeState(t_s=t, quaternion=y[0:4], omega_rad_s=y[4:]))  # type: ignore[arg-type]
            applied_at.append(lag_out if level == "saturated_lagged" else actuator_output(t, y))

    samples = []
    for state, applied in zip(states, applied_at):
        err = None
        if isinstance(stage, PointingStage) and orbit_history is not None:
            direction = history_target(orbit_history, stage.target, state.t_s)
            err = pointing_error_rad(state.quaternion, stage.target.body_axis, direction)
        samples.append(AttitudeSample(t_s=state.t_s, quaternion=state.quaternion,
                                      omega_rad_s=state.omega_rad_s, torque_applied_n_m=applied,
                                      pointing_error_rad=err))
    return AttitudeHistory(stage_id=stage.stage_id, kind=stage.kind,
                           frame=stage.frame, samples=tuple(samples))


def history_target(history: OrbitHistory, target: PointingTarget, t_s: float) -> Vec3:
    return history.target_direction(target, t_s)
