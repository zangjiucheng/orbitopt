# Attitude dynamics (E21)

Typed rigid-body pointing and slew stages driven by orbit histories,
in `orbitopt.attitude`. Independent qualification of the propagation
is E21-02; this page covers the E21-01 contracts.

## Conventions

Quaternions are scalar-first `(w, x, y, z)` and `R(q)` maps inertial
vectors to body vectors, `v_body = R(q) v_inertial` — the same
convention as `orbitopt.flightlab.sixdof.rigidbody`. Rates are body
`(p, q, r)` in rad/s. Frames use the package's one vocabulary
(`GCRS`, `ECEF`, `LAUNCH_ECI`); times are elapsed seconds from the
stage start, with the epoch timescale declared on the artifact
(`UTC` / `TT` / `TDB`).

## Stages and actuator fidelity

`PointingStage` tracks a direction derived from an `OrbitHistory`
(`nadir`, `velocity`, `sun`, or a `fixed_inertial` direction) and
`SlewStage` tracks a fixed desired quaternion. Every stage declares
an `ActuatorSpec` with a fidelity:

| Fidelity | Applied torque |
|---|---|
| `ideal` | Commanded torque directly |
| `saturated` | Commanded torque clamped to `max_torque_n_m` |
| `saturated_lagged` | Saturated, then a first-order lag (`lag_time_constant_s`) |

A fidelity may not claim physics its spec does not carry: `saturated`
without a torque limit, or `saturated_lagged` without a lag constant,
fails at construction. The fidelity is applied inside the RK4
integration (the lag state advances once per step), not clamped
after the fact.

## Histories, planner, Workbench

`run_stage` returns an `AttitudeHistory` (quaternion, rate, applied
torque and, for pointing stages, pointing error per sample). Stages,
histories and artifacts round-trip through the packaged
`orbitopt/schemas/attitude-stage-1.0.json` schema. Every artifact
discloses its actuator fidelity and the effects it does not model
(gravity-gradient, aerodynamic, SRP and magnetic torques, inertia
variation, flexibility/slosh).

`AttitudePlanner.plan` turns a stage into an artifact;
`capability_report()` is the JSON-safe capability metadata a planner
reads before writing a stage. The Qt-free Workbench panel model in
`orbitopt.viz.workbench.attitude` (`AttitudeWorkbench`) builds stages
from control values, plans them through the same planner, and
summarises histories for display.

## Example

```python
from orbitopt.attitude import (AttitudePlanner, AttitudeState, InertiaTensor,
                               PointingStage, PointingTarget)
from orbitopt.attitude.propagation import OrbitHistory, OrbitSample

history = OrbitHistory(frame="GCRS", samples=(
    OrbitSample(0.0, (7.0e6, 0.0, 0.0), (0.0, 7.5e3, 0.0)),
    OrbitSample(60.0, (6.9e6, 7.0e5, 0.0), (-7.5e2, 7.4e3, 0.0)),
))
stage = PointingStage(stage_id="nadir-1", kind="pointing", start_s=0.0, end_s=60.0,
                      inertia=InertiaTensor((10.0, 10.0, 10.0)),
                      target=PointingTarget(mode="nadir"))
artifact = AttitudePlanner().plan(stage, AttitudeState.identity(),
                                  orbit_history=history, dt_s=0.05)
print(artifact.history.max_pointing_error_rad())
```
