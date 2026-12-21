# Attitude dynamics (E21)

Typed rigid-body pointing and slew stages driven by orbit histories,
in `orbitopt.attitude`. The E21-02 qualification of the propagation is
`qualify_propagation()` in `orbitopt.attitude.qualification`; this page
covers the contracts.

## Conventions

Quaternions are scalar-first `(w, x, y, z)` and `R(q)` is the active
body -> inertial map, `v_inertial = R(q) v_body` — the same formula as
`orbitopt.flightlab.sixdof.rigidbody`. Rates are body
`(p, q, r)` in rad/s. Frames use the package's one vocabulary
(`GCRS`, `ECEF`, `LAUNCH_ECI`); times are elapsed seconds from the
stage start, with the epoch timescale declared on the artifact
(`UTC` / `TT` / `TDB`).

## Stages and actuator fidelity

`PointingStage` tracks a direction derived from an `OrbitHistory`
(`nadir`, `velocity`, `sun`, or a `fixed_inertial` direction) and
`SlewStage` tracks a fixed desired quaternion; a plain `AttitudeStage`
of kind `hold` keeps the initial attitude (only `hold` may be a bare
base stage). Every stage declares
an `ActuatorSpec` with a fidelity:

| Fidelity | Applied torque |
|---|---|
| `ideal` | Commanded torque directly |
| `saturated` | Commanded torque clamped to `max_torque_n_m` |
| `saturated_lagged` | Saturated, then a first-order lag (`lag_time_constant_s`) |

A fidelity may not claim physics its spec does not carry: `saturated`
without a torque limit, or `saturated_lagged` without a lag constant,
fails at construction. The fidelity is applied inside the RK4
integration, not clamped after the fact: the saturated command is
zero-order held over each step, the lag is solved exactly across the
step (the RK4 stages see its mean, so the angular impulse is exact),
and the lag output starts at rest. `run_stage` refuses a non-positive
or non-finite `dt_s` and a `sample_every` below 1.

## Qualification (E21-02)

`orbitopt.attitude.qualification.qualify_propagation()` checks the
production propagators against references that do not reuse the RK4
quaternion integrator: closed-form torque-free (principal-axis and
axisymmetric) and constant-torque (principal-axis and isotropic)
fixtures, inertial angular-momentum and energy invariants, a
rotation-matrix Lie-group reference integrator, and sandwich-DCM
frame/sign checks (including that a pointing stage really puts the body
axis on its target). It returns a JSON-safe report; the battery runs in
`tests/test_e21_02_attitude_qualification.py`. Qualification pinned the
active body -> inertial convention above: pointing desired attitudes
and pointing errors are computed with `R(q)`, not its inverse.

## Histories, planner, Workbench

`run_stage` returns an `AttitudeHistory` (quaternion, rate, applied
torque and, for pointing stages, pointing error per sample; the first
sample carries the torque applied at the stage start). Stages,
histories and artifacts round-trip through the packaged
`orbitopt/schemas/attitude-stage-1.0.json` schema. Every artifact
discloses its actuator fidelity and the effects it does not model
(gravity-gradient, aerodynamic, SRP and magnetic torques, inertia
variation, flexibility/slosh); an artifact that drops any of these from
`not_modelled` is refused.

`AttitudePlanner.plan` turns a stage into an artifact;
`capability_report()` is the JSON-safe capability metadata a planner
reads before writing a stage. The Qt-free Workbench panel model in
`orbitopt.viz.workbench.attitude` (`AttitudeWorkbench`) builds stages
from control values, plans them through the same planner, and
summarises histories for display. It builds every stage kind the
capability report offers (`pointing`, `slew`, `hold`).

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
