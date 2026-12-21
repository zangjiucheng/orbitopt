"""E24-01: registered observations, bias models, frames/units, estimation
stages, covariance and residuals (task #569)."""
from __future__ import annotations

import json
import math

import pytest

from orbitopt.od import (BIAS_KINDS, ESTIMATION_KINDS, INERTIAL_FRAMES, MEASUREMENT_KINDS,
                         MEASUREMENT_TYPES, MISSION_FRAMES, BiasModel, EstimationArtifact,
                         EstimationStage, ODContractError, Observation, Residual,
                         capability_report, check_stage_supported, covariance_sigmas,
                         compute_residuals, estimate_batch, jacobian, predict,
                         reference_case, validate_covariance)


def _identity_covariance(scale: float = 1.0) -> tuple:
    return tuple(scale if i == j else 0.0 for i in range(6) for j in range(6))


def _stage(**kw) -> EstimationStage:
    params = dict(stage_id="s1", kind="batch_least_squares", measurement_kinds=("range_m",))
    params.update(kw)
    return EstimationStage(**params)


def test_registry_declares_measurements_biases_frames_and_units():
    assert set(MEASUREMENT_KINDS) == {
        "range_m", "range_rate_m_s", "azimuth_rad", "elevation_rad",
        "position_x_m", "position_y_m", "position_z_m", "pseudorange_m"}
    assert all(m.unit for m in MEASUREMENT_TYPES.values())
    assert MEASUREMENT_TYPES["range_m"].unit == "m"
    assert MEASUREMENT_TYPES["azimuth_rad"].unit == "rad"
    assert MEASUREMENT_TYPES["range_rate_m_s"].unit == "m/s"
    assert INERTIAL_FRAMES == ("GCRS", "LAUNCH_ECI")
    assert set(MISSION_FRAMES) == {"GCRS", "ECEF", "LAUNCH_ECI"}
    assert set(BIAS_KINDS) == {"constant", "random_walk", "scale_factor", "clock_offset"}
    assert set(ESTIMATION_KINDS) == {"batch_least_squares", "ekf", "ukf", "rts_smoother"}
    assert ESTIMATION_KINDS["ekf"].requires_process_noise
    assert not ESTIMATION_KINDS["batch_least_squares"].requires_process_noise


def test_bias_models_fail_closed():
    with pytest.raises(ODContractError):  # random walk without process noise
        BiasModel("rw", "random_walk", "range_m", prior_sigma=1.0)
    with pytest.raises(ODContractError):  # estimable without a prior
        BiasModel("c", "constant", "range_m")
    with pytest.raises(ODContractError):  # scale factor is range-only
        BiasModel("s", "scale_factor", "azimuth_rad", prior_sigma=1e-6)
    with pytest.raises(ODContractError):  # clock offset is pseudorange-only
        BiasModel("clk", "clock_offset", "range_m", prior_sigma=1.0)
    ok = BiasModel("rw", "random_walk", "range_m", prior_sigma=1.0, process_noise=1e-6)
    assert ok.unit == "m"
    assert BiasModel("sf", "scale_factor", "range_m", prior_sigma=1e-6).unit == "1"


def test_stage_process_noise_and_frame_rules():
    with pytest.raises(ODContractError):  # filter without process noise
        _stage(kind="ekf")
    with pytest.raises(ODContractError):  # batch must not declare process noise
        _stage(process_noise_accel_m_s2=1.0)
    with pytest.raises(ODContractError):  # rotating state frame
        _stage(frame="ECEF")
    with pytest.raises(ODContractError):  # unknown measurement kind
        _stage(measurement_kinds=("doppler_hz",))
    with pytest.raises(ODContractError):  # bias for a kind the stage does not measure
        _stage(biases=(BiasModel("c", "constant", "azimuth_rad", prior_sigma=1e-5),))
    assert _stage(kind="ekf", process_noise_accel_m_s2=1e-6).kind == "ekf"


def test_covariance_validation_is_symmetric_positive_definite():
    assert covariance_sigmas(_identity_covariance(4.0)) == (2.0,) * 6
    with pytest.raises(ODContractError):  # wrong length
        validate_covariance((1.0, 0.0), 6, "bad")
    with pytest.raises(ODContractError):  # asymmetric
        validate_covariance(tuple(1.0 if i == j else (1.0 if (i, j) == (0, 1) else 0.0)
                                  for i in range(6) for j in range(6)), 6, "bad")
    with pytest.raises(ODContractError):  # indefinite (negative diagonal)
        validate_covariance(tuple(-1.0 if i == j else 0.0 for i in range(6) for j in range(6)),
                            6, "bad")


def test_observation_sigma_and_inertial_rule():
    with pytest.raises(ODContractError):
        Observation("o1", "range_m", 0.0, 1.0, sigma=0.0)
    with pytest.raises(ODContractError):  # azimuth needs an inertial frame
        Observation("o2", "azimuth_rad", 0.0, 0.0, sigma=1e-5, frame="ECEF")
    assert Observation("o3", "range_m", 0.0, 7e6, sigma=10.0).unit == "m"


def test_predict_and_jacobian_match_finite_differences():
    state = (7.0e6, 1.0e5, -2.0e5, 100.0, 7500.0, -30.0)
    station, station_vel = (1000.0, 0.0, 0.0), (10.0, 0.0, 0.0)
    for kind in MEASUREMENT_KINDS:
        jac = jacobian(kind, state, station, station_vel)
        for i in range(6):
            step = 1.0 if i < 3 else 1e-4  # large enough against 7e6 m cancellation
            up = list(state); up[i] += step
            down = list(state); down[i] -= step
            fd = (predict(kind, up, station, station_vel)
                  - predict(kind, down, station, station_vel)) / (2 * step)
            assert jac[i] == pytest.approx(fd, rel=1e-6, abs=1e-7), kind


def test_residuals_are_derived_and_outlier_flagged():
    obs = Observation("o1", "range_m", 0.0, 100.0, sigma=2.0)
    (residual,) = compute_residuals((obs,), (99.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert residual.residual == pytest.approx(1.0)
    assert residual.normalized_residual == pytest.approx(0.5)
    assert not residual.outlier
    assert Residual("o2", "range_m", 10.0, 0.0, sigma=1.0, threshold=3.0).outlier


def test_batch_fit_recovers_reference_truth_with_covariance_and_residuals():
    stage, observations, truth = reference_case()
    art = estimate_batch(stage, observations, provenance="test")
    assert art.converged and art.n_iterations >= 1
    for got, want, sigma in zip(art.state, truth, art.sigmas):
        assert got == pytest.approx(want, abs=max(10 * sigma, 1e-6))
    assert all(sigma > 0.0 for sigma in art.sigmas)
    assert len(art.residuals) == len(observations)
    assert art.chi_square == pytest.approx(
        sum(r.normalized_residual ** 2 for r in art.residuals))
    assert max(abs(r.normalized_residual) for r in art.residuals) < 1e-6
    assert "dynamics_model" in art.not_modelled


def test_batch_fit_refuses_unimplemented_kinds_and_underdetermined_batches():
    stage, observations, _ = reference_case()
    with pytest.raises(ODContractError):
        estimate_batch(_stage(kind="ekf", process_noise_accel_m_s2=1e-6), observations)
    with pytest.raises(ODContractError):  # one range observation cannot fix six components
        estimate_batch(stage, observations[:1])


def test_schema_round_trips_stage_observation_and_artifact():
    stage, observations, _ = reference_case()
    assert EstimationStage.from_dict(json.loads(json.dumps(stage.to_dict()))) == stage
    assert Observation.from_dict(json.loads(json.dumps(observations[0].to_dict()))) == observations[0]
    art = estimate_batch(stage, observations)
    assert EstimationArtifact.from_dict(json.loads(json.dumps(art.to_dict()))) == art
    with pytest.raises(ODContractError):  # chi_square must match its residuals
        tampered = art.to_dict(); tampered["chi_square"] = 123.0
        EstimationArtifact.from_dict(tampered)


def test_planner_capability_derives_from_registries():
    report = capability_report()
    assert report["measurement_kinds"] == list(MEASUREMENT_KINDS)
    assert report["estimation_kinds"] == list(ESTIMATION_KINDS)
    assert report["inertial_frames"] == list(INERTIAL_FRAMES)
    check_stage_supported(reference_case()[0])  # does not raise
    with pytest.raises(ODContractError):
        check_stage_supported(_stage(kind="batch_least_squares"),
                              __import__("orbitopt.od.planner", fromlist=["OdCapability"])
                              .OdCapability(estimation_kinds=("ekf",)))


def test_fixed_bias_is_applied_by_the_fit():
    # A range observation biased by +5 m with a fixed constant bias: the fit
    # must predict range + 5, not range, or the residual would show it.
    stage = EstimationStage(
        stage_id="biased", kind="batch_least_squares", start_s=0.0, end_s=2.0,
        measurement_kinds=("position_x_m", "position_y_m", "position_z_m",
                           "range_rate_m_s", "range_m"),
        biases=(BiasModel("range-bias", "constant", "range_m", initial_value=5.0,
                          estimable=False),),
        initial_state=(100.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    truth = (100.0, 0.0, 0.0, 1.0, 2.0, 3.0)
    # Range rates from three station offsets are what make the full
    # velocity observable; position/range observations are station-free.
    observations = []
    for s, station in enumerate(((0.0, 0.0, 0.0), (0.0, 1000.0, 0.0), (0.0, 0.0, 1000.0))):
        for k in stage.measurement_kinds:
            observations.append(Observation(
                f"o-{s}-{k}", k, float(s), predict(k, truth, station_position_m=station)
                + (5.0 if k == "range_m" else 0.0), sigma=1e-6,
                station_position_m=station))
    observations = tuple(observations)
    art = estimate_batch(stage, observations)
    assert art.converged
    assert art.state == pytest.approx(truth, abs=1e-4)
    assert math.isfinite(art.chi_square)


def test_scale_propagates_to_earlier_bias_and_bias_step_controls_convergence():
    from dataclasses import replace
    from orbitopt.od.estimation import _predict_with_biases

    stage, observations, truth = reference_case()
    offset = BiasModel("offset", "constant", "range_m", prior_sigma=10.0)
    scale = BiasModel("scale", "scale_factor", "range_m", initial_value=0.5, estimable=False)
    _, _, derivatives = _predict_with_biases(observations[0], truth, (offset, scale), {})
    assert derivatives[0] == pytest.approx(1.5)
    stage = replace(stage, initial_state=truth, biases=(offset,), max_iterations=1,
                    convergence_tolerance=1e-4,
                    measurement_kinds=stage.measurement_kinds + ("position_x_m",))
    shifted = tuple(replace(o, value=o.value + 5) if o.measurement_kind == "range_m" else o
                    for o in observations)
    shifted += (Observation("x", "position_x_m", 0.0, truth[0], sigma=1.0),)
    assert not estimate_batch(stage, shifted).converged
