"""E21-01: typed attitude and pointing stages (task #563).

Covers the contract (fidelity fail-closed, JSON/schema round-trips), the
rigid-body propagation (torque-free conservation, constant-torque spin-up,
slew and nadir pointing convergence, saturation and lag fidelity), orbit
history interpolation, planner capability metadata, and the Workbench
panel model.
"""
from __future__ import annotations

import json
import math

import pytest

from orbitopt.attitude import (
    ActuatorFidelity, ActuatorSpec, AttitudeArtifact, AttitudeContractError,
    AttitudePlanner, AttitudeState, InertiaTensor, PointingStage,
    PointingTarget, SlewStage, capability_report,
    propagate_constant_torque, propagate_torque_free, run_stage,
    shortest_arc_quaternion,
)
from orbitopt.attitude.propagation import OrbitHistory, OrbitSample
from orbitopt.viz.workbench.attitude import AttitudeWorkbench, stage_from_controls

I = (10.0, 10.0, 10.0)


def orbit() -> OrbitHistory:
    return OrbitHistory(frame="GCRS", samples=(
        OrbitSample(0.0, (7.0e6, 0.0, 0.0), (0.0, 7.5e3, 0.0), (0.0, 0.0, 1.0)),
        OrbitSample(60.0, (6.9e6, 7.0e5, 0.0), (-7.5e2, 7.4e3, 0.0), (0.0, 0.0, 1.0)),
        OrbitSample(120.0, (6.6e6, 1.4e6, 0.0), (-1.5e3, 7.3e3, 0.0), (0.0, 0.0, 1.0)),
    ))


def slew_stage(**kw) -> SlewStage:
    # 90 degrees about body y: R(q) maps body +x to inertial -z, i.e. a pitch.
    params = dict(stage_id="slew-1", kind="slew", start_s=0.0, end_s=10.0,
                  inertia=InertiaTensor(I), desired_quaternion=(math.cos(math.pi / 4),
                                                                0.0, math.sin(math.pi / 4), 0.0))
    params.update(kw)
    return SlewStage(**params)


# ------------------------------------------------------------------ contract
def test_actuator_fidelity_is_fail_closed():
    with pytest.raises(AttitudeContractError):
        ActuatorSpec(kind="reaction_wheel", fidelity=ActuatorFidelity("saturated"))
    with pytest.raises(AttitudeContractError):
        ActuatorSpec(kind="reaction_wheel", fidelity=ActuatorFidelity("saturated_lagged"),
                     max_torque_n_m=1.0)
    with pytest.raises(AttitudeContractError):
        ActuatorSpec(kind="warp_drive")
    ok = ActuatorSpec(kind="reaction_wheel", fidelity=ActuatorFidelity("saturated_lagged"),
                      max_torque_n_m=1.0, lag_time_constant_s=0.5)
    assert ok.to_dict()["fidelity"] == "saturated_lagged"


def test_stage_validation_rejects_bad_windows_and_modes():
    with pytest.raises(AttitudeContractError):
        SlewStage(stage_id="x", kind="slew", start_s=5.0, end_s=5.0)
    with pytest.raises(AttitudeContractError):
        PointingTarget(mode="fixed_inertial")  # needs fixed_direction
    with pytest.raises(AttitudeContractError):
        PointingTarget(mode="nadir", fixed_direction=(1.0, 0.0, 0.0))


def test_stage_and_history_json_round_trip_through_schema():
    stage = PointingStage(stage_id="nadir-1", kind="pointing", start_s=0.0, end_s=120.0,
                          inertia=InertiaTensor(I), target=PointingTarget(mode="nadir"))
    restored = type(stage).from_dict(json.loads(json.dumps(stage.to_dict())))
    # from_dict is on the base class; dispatch by kind.
    from orbitopt.attitude.contracts import AttitudeStage

    restored = AttitudeStage.from_dict(json.loads(json.dumps(stage.to_dict())))
    assert isinstance(restored, PointingStage)
    assert restored.to_dict() == stage.to_dict()


def test_shortest_arc_quaternion_maps_direction():
    from orbitopt.attitude import apply_dcm, dcm_from_quaternion

    q = shortest_arc_quaternion((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    assert apply_dcm(dcm_from_quaternion(q), (1.0, 0.0, 0.0)) == pytest.approx((0.0, 1.0, 0.0), abs=1e-12)
    q = shortest_arc_quaternion((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0))
    assert apply_dcm(dcm_from_quaternion(q), (1.0, 0.0, 0.0)) == pytest.approx((-1.0, 0.0, 0.0), abs=1e-12)


# ---------------------------------------------------------------- propagation
def test_torque_free_conserves_angular_momentum_and_energy():
    initial = AttitudeState(t_s=0.0, quaternion=(1.0, 0.0, 0.0, 0.0), omega_rad_s=(0.1, -0.05, 0.2))
    states = propagate_torque_free(initial, I, 5.0, dt_s=0.01)
    assert states[-1].t_s == pytest.approx(5.0)
    for s in states:
        assert math.sqrt(sum(c * c for c in s.quaternion)) == pytest.approx(1.0, abs=1e-12)

    def momentum(s):
        return tuple(I[i] * s.omega_rad_s[i] for i in range(3))

    def energy(s):
        return 0.5 * sum(I[i] * s.omega_rad_s[i] ** 2 for i in range(3))

    # For an isotropic inertia tensor omega is constant exactly.
    assert states[-1].omega_rad_s == pytest.approx(initial.omega_rad_s, abs=1e-9)
    assert momentum(states[-1]) == pytest.approx(momentum(initial), abs=1e-9)
    assert energy(states[-1]) == pytest.approx(energy(initial), rel=1e-9)


def test_constant_torque_spins_up_symmetric_body():
    initial = AttitudeState(t_s=0.0, quaternion=(1.0, 0.0, 0.0, 0.0), omega_rad_s=(0.0, 0.0, 0.0))
    states = propagate_constant_torque(initial, I, (0.0, 0.0, 1.0), 2.0, dt_s=0.01)
    assert states[-1].omega_rad_s[2] == pytest.approx(2.0 * 1.0 / 10.0, abs=1e-9)
    assert states[-1].omega_rad_s[:2] == pytest.approx((0.0, 0.0), abs=1e-12)


def test_slew_stage_converges_to_desired_quaternion():
    # default kp/kd are underdamped for I=10, so give the slew time to settle
    history = run_stage(slew_stage(end_s=30.0), AttitudeState.identity(), dt_s=0.01)
    final = history.final_state
    assert final.omega_rad_s == pytest.approx((0.0, 0.0, 0.0), abs=1e-2)
    # quaternion up to sign
    target = slew_stage().desired_quaternion
    dot = abs(sum(a * b for a, b in zip(final.quaternion, target)))
    assert dot == pytest.approx(1.0, abs=1e-3)


def test_saturation_fidelity_caps_applied_torque():
    capped = slew_stage(actuator=ActuatorSpec(
        kind="reaction_wheel", fidelity=ActuatorFidelity("saturated"), max_torque_n_m=0.5))
    history = run_stage(capped, AttitudeState.identity(), dt_s=0.01)
    assert all(abs(c) <= 0.5 + 1e-12 for s in history.samples
               for c in s.torque_applied_n_m)
    # and it is genuinely slower than the ideal run at the same instant
    ideal = run_stage(slew_stage(), AttitudeState.identity(), dt_s=0.01)
    assert history.samples[10].quaternion != ideal.samples[10].quaternion


def test_lagged_fidelity_smooths_actuator_response():
    lagged = slew_stage(actuator=ActuatorSpec(
        kind="reaction_wheel", fidelity=ActuatorFidelity("saturated_lagged"),
        max_torque_n_m=5.0, lag_time_constant_s=2.0))
    history = run_stage(lagged, AttitudeState.identity(), dt_s=0.01)
    assert history.samples[1].torque_applied_n_m != (0.0, 0.0, 0.0)
    assert all(abs(c) <= 5.0 + 1e-12 for s in history.samples
               for c in s.torque_applied_n_m)


def test_pointing_stage_tracks_nadir_from_orbit_history():
    stage = PointingStage(stage_id="nadir-1", kind="pointing", start_s=0.0, end_s=120.0,
                          inertia=InertiaTensor(I), kp=50.0, kd=10.0,
                          target=PointingTarget(mode="nadir"))
    history = run_stage(stage, AttitudeState.identity(), orbit_history=orbit(), dt_s=0.05)
    assert history.max_pointing_error_rad() is not None
    assert history.samples[-1].pointing_error_rad < 0.05
    # identity attitude has body +x along +r; nadir is -r, so the initial error is pi
    assert history.samples[0].pointing_error_rad == pytest.approx(math.pi, abs=1e-9)


def test_orbit_history_interpolates_and_refuses_extrapolation():
    hist = orbit()
    r, v, sun = hist.state_at(30.0)
    assert r[0] == pytest.approx(6.95e6) and r[1] == pytest.approx(3.5e5)
    assert sun == pytest.approx((0.0, 0.0, 1.0))
    with pytest.raises(AttitudeContractError):
        hist.state_at(121.0)
    with pytest.raises(AttitudeContractError):
        run_stage(PointingStage(stage_id="p", kind="pointing", start_s=0.0, end_s=200.0,
                                inertia=InertiaTensor(I), target=PointingTarget(mode="nadir")),
                  AttitudeState.identity(), orbit_history=hist, dt_s=0.1)


# ---------------------------------------------------------------- planner / artifact
def test_planner_report_and_artifact_round_trip():
    planner = AttitudePlanner()
    report = capability_report()
    assert report["stage_kinds"] == ["pointing", "slew", "hold"]
    assert report["actuator_fidelities"] == ["ideal", "saturated", "saturated_lagged"]
    assert "gravity_gradient_torque" in report["not_modelled"]
    json.dumps(report)  # planner wire format must be JSON-safe
    artifact = planner.plan(slew_stage(), AttitudeState.identity(), dt_s=0.05,
                            provenance="test")
    assert artifact.actuator_fidelity == "ideal"
    restored = AttitudeArtifact.from_dict(json.loads(json.dumps(artifact.to_dict())))
    assert restored.to_dict() == artifact.to_dict()
    with pytest.raises(AttitudeContractError):
        AttitudeArtifact(stage=slew_stage(), history=artifact.history,
                         actuator_fidelity="saturated")  # disagrees with stage


def test_planner_refuses_stage_outside_capability():
    from orbitopt.attitude import AttitudeCapability, check_stage_supported

    cap = AttitudeCapability(stage_kinds=("pointing",))
    with pytest.raises(AttitudeContractError):
        check_stage_supported(slew_stage(), cap)


# ---------------------------------------------------------------- workbench
def test_workbench_controls_and_run_expose_history():
    bench = AttitudeWorkbench()
    controls = bench.controls()
    assert "saturated_lagged" in controls["actuator_fidelities"]
    assert controls["defaults"]["mode"] == "nadir"
    doc = bench.run({"kind": "pointing", "mode": "nadir", "end_s": 120.0,
                     "actuator_fidelity": "ideal"})
    assert doc["kind"] == "attitude-artifact"
    summary = bench.history_summary(doc)
    assert summary["stage_kind"] == "pointing"
    assert summary["sample_count"] > 100
    assert summary["max_pointing_error_rad"] is not None
    assert summary["duration_s"] == pytest.approx(120.0)
    # saturated fidelity through the panel, not just the core
    doc2 = bench.run({"kind": "slew", "end_s": 5.0, "actuator_fidelity": "saturated",
                      "max_torque_n_m": 0.5})
    assert doc2["actuator_fidelity"] == "saturated"
    assert doc2["history"]["stage_kind"] == "slew"
    with pytest.raises(Exception):
        stage_from_controls({"kind": "pointing", "actuator_fidelity": "saturated"})


# ---------------------------------------------------------------- acceptance regressions
def test_shortest_arc_antipodal_off_axis():
    from orbitopt.attitude import apply_dcm, dcm_from_quaternion

    for d in ((1.0, 1.0, 0.0), (0.2, -0.3, 0.9), (0.95, 0.1, 0.0)):
        n = math.sqrt(sum(c * c for c in d))
        u = tuple(c / n for c in d)
        q = shortest_arc_quaternion(u, tuple(-c for c in u))
        assert apply_dcm(dcm_from_quaternion(q), u) == pytest.approx(tuple(-c for c in u), abs=1e-12)


def test_hold_stage_plans_serialises_and_round_trips():
    from orbitopt.attitude.contracts import AttitudeStage

    stage = AttitudeStage(stage_id="hold-1", kind="hold", start_s=0.0, end_s=5.0, inertia=InertiaTensor(I))
    initial = AttitudeState(t_s=0.0, quaternion=(math.cos(0.3), 0.0, math.sin(0.3), 0.0),
                            omega_rad_s=(0.05, 0.0, 0.0))
    artifact = AttitudePlanner().plan(stage, initial, dt_s=0.05)
    doc = json.loads(json.dumps(artifact.to_dict()))
    assert AttitudeArtifact.from_dict(doc).to_dict() == doc
    # the hold controller damps the rate back toward the initial attitude
    assert abs(artifact.history.final_state.omega_rad_s[0]) < 0.05
    bench_doc = AttitudeWorkbench().run({"kind": "hold", "end_s": 5.0})
    assert bench_doc["history"]["stage_kind"] == "hold"


def test_base_stage_cannot_claim_pointing_or_slew():
    from orbitopt.attitude.contracts import AttitudeStage

    for kind in ("pointing", "slew"):
        with pytest.raises(AttitudeContractError):
            AttitudeStage(stage_id="x", kind=kind, start_s=0.0, end_s=1.0)


def test_run_stage_rejects_bad_step_controls():
    for kw in ({"dt_s": 0.0}, {"dt_s": -0.1}, {"dt_s": float("nan")},
               {"sample_every": 0}, {"sample_every": 1.5}):
        with pytest.raises(AttitudeContractError):
            run_stage(slew_stage(), AttitudeState.identity(), **kw)


def test_first_sample_reports_applied_torque():
    ideal = run_stage(slew_stage(), AttitudeState.identity(), dt_s=0.01)
    assert ideal.samples[0].torque_applied_n_m != (0.0, 0.0, 0.0)
    assert ideal.samples[0].torque_applied_n_m == pytest.approx(ideal.samples[1].torque_applied_n_m, rel=0.05)
    lagged = run_stage(slew_stage(actuator=ActuatorSpec(
        kind="reaction_wheel", fidelity=ActuatorFidelity("saturated_lagged"),
        max_torque_n_m=5.0, lag_time_constant_s=2.0)), AttitudeState.identity(), dt_s=0.01)
    assert lagged.samples[0].torque_applied_n_m == (0.0, 0.0, 0.0)  # lag starts at rest


def test_lagged_actuator_matches_first_order_response():
    # From rest the lagged output under a saturated (constant) command is
    # tau_max (1 - exp(-t / T)) on the saturated axis.
    stage = slew_stage(actuator=ActuatorSpec(
        kind="reaction_wheel", fidelity=ActuatorFidelity("saturated_lagged"),
        max_torque_n_m=0.2, lag_time_constant_s=1.0))
    history = run_stage(stage, AttitudeState.identity(), dt_s=0.1)
    s = history.samples[5]  # t = 0.5 s, command still saturated on +y
    assert s.t_s == pytest.approx(0.5)
    assert s.torque_applied_n_m[1] == pytest.approx(0.2 * (1.0 - math.exp(-0.5)), rel=1e-9)
    # angular impulse delivered over the first step equals the lag's exact integral
    omega_y = history.samples[1].omega_rad_s[1]
    impulse = 0.2 * (0.1 - 1.0 * (1.0 - math.exp(-0.1)))
    assert omega_y == pytest.approx(impulse / I[1], rel=1e-6)


def test_artifact_cannot_drop_not_modelled_disclosure():
    artifact = AttitudePlanner().plan(slew_stage(), AttitudeState.identity(), dt_s=0.05)
    with pytest.raises(AttitudeContractError):
        AttitudeArtifact(stage=artifact.stage, history=artifact.history, not_modelled=())
    doc = artifact.to_dict()
    doc["not_modelled"] = ["inertia_variation"]
    with pytest.raises(AttitudeContractError):
        AttitudeArtifact.from_dict(doc)
