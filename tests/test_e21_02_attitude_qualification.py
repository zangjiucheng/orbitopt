"""E21-02: independently qualify attitude propagation (task #564).

The qualification battery lives in ``orbitopt.attitude.qualification`` and
derives its references independently of the production RK4 quaternion
integrator: closed-form fixtures, inertial invariants, a rotation-matrix
Lie-group reference integrator, and sandwich-DCM frame/sign checks. These
tests pin the battery's verdict and the guards on its analytic helpers.
"""
from __future__ import annotations

import inspect
import json
import math

import pytest

from orbitopt.attitude import (
    AttitudeContractError, AttitudeState, InertiaTensor, PointingStage,
    PointingTarget, axisymmetric_omega, body_vector_in_inertial,
    constant_torque_principal_axis_state, qualify_propagation,
    reference_propagate,
)
from orbitopt.attitude import qualification as qualification_module
from orbitopt.attitude.propagation import OrbitHistory, OrbitSample, run_stage


def test_qualification_battery_passes():
    report = qualify_propagation()
    assert report.passed
    assert all(c.passed for c in report.checks)
    assert len(report.checks) >= 15
    doc = json.loads(json.dumps(report.to_dict()))  # JSON-safe wire format
    assert doc["passed"] is True
    references = {c["reference"] for c in doc["checks"]}
    assert {"analytic", "independent-integrator", "invariant", "independent-dcm"} <= references


def test_qualification_does_not_reuse_production_integrator():
    source = inspect.getsource(qualification_module)
    assert "_deriv" not in source and "_rk4_step" not in source


def test_analytic_helpers_fail_closed_off_their_fixture():
    initial = AttitudeState(t_s=0.0, quaternion=(1.0, 0.0, 0.0, 0.0), omega_rad_s=(0.1, 0.2, 0.0))
    with pytest.raises(AttitudeContractError):
        constant_torque_principal_axis_state(initial, (10.0, 20.0, 30.0), (0.0, 0.0, 1.0), 1.0)
    with pytest.raises(AttitudeContractError):
        axisymmetric_omega((0.1, 0.0, 0.2), (1.0, 2.0, 3.0), 1.0)


def test_reference_integrator_rejects_bad_window():
    with pytest.raises(AttitudeContractError):
        reference_propagate(AttitudeState.identity(), (10.0, 10.0, 10.0), (0.0, 0.0, 0.0), 0.0)


def test_pointing_stage_points_body_axis_at_nadir_independently():
    # Regression for the E21-01 convention mix-up: the stage must put the
    # body axis on the target in inertial coordinates, checked here with
    # the qualification sandwich, not the stage's own reported error.
    history = OrbitHistory(frame="GCRS", samples=(
        OrbitSample(0.0, (7.0e6, 0.0, 0.0), (0.0, 7.5e3, 0.0)),
        OrbitSample(60.0, (6.9e6, 7.0e5, 0.0), (-7.5e2, 7.4e3, 0.0)),
        OrbitSample(120.0, (6.6e6, 1.4e6, 0.0), (-1.5e3, 7.3e3, 0.0))))
    stage = PointingStage(stage_id="nadir-1", kind="pointing", start_s=0.0, end_s=120.0,
                          inertia=InertiaTensor((10.0, 10.0, 10.0)), kp=50.0, kd=10.0,
                          target=PointingTarget(mode="nadir"))
    final = run_stage(stage, AttitudeState.identity(), orbit_history=history, dt_s=0.05).final_state
    nadir = (-6.6e6, -1.4e6, 0.0)
    n = math.sqrt(sum(c * c for c in nadir))
    dot = sum(body_vector_in_inertial(final.quaternion, (1.0, 0.0, 0.0))[i] * nadir[i] / n
              for i in range(3))
    assert math.acos(max(-1.0, min(1.0, dot))) < 0.05
