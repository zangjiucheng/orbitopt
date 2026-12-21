"""E24-02: qualify estimates on held-out observations (task #570).

Truth error, held-out residuals and covariance coverage on the
preregistered cases in :mod:`orbitopt.od.qualification`.
"""
from __future__ import annotations

import json
import random

import pytest

from orbitopt.od import (BiasModel, EstimationStage, ODContractError,
                         QualificationCase, QualificationGates,
                         estimate_batch, evaluate_estimate, generate_split,
                         mahalanobis_sq, preregistered_cases, qualify_all,
                         qualify_case, qualification_report, reference_case)


def _case(**kw) -> QualificationCase:
    params = dict(case_id="mini", truth=(7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0),
                  sigmas=(("range_m", 10.0), ("range_rate_m_s", 0.01),
                          ("azimuth_rad", 1e-5), ("elevation_rad", 1e-5)),
                  stations=((0.0, 0.0, 0.0), (-2000000.0, 0.0, 0.0),
                            (0.0, 2000000.0, 0.0), (0.0, 0.0, 2000000.0)),
                  initial_offset=(50.0, -30.0, 20.0, 2.0, -1.0, 0.5), seed=7, n_trials=4)
    params.update(kw)
    return QualificationCase(**params)


def test_preregistered_cases_are_fixed_and_distinct():
    cases = preregistered_cases()
    assert [c.case_id for c in cases] == [
        "range-angle", "position-range-rate", "pseudorange-angle-fixed-clock"]
    assert len({c.seed for c in cases}) == len(cases)
    assert all(c.n_trials >= 20 and 0 <= c.held_out_station_index < len(c.stations)
               for c in cases)
    # The clock case's fixed bias must be applied, not estimated.
    assert cases[2].biases[0].estimable is False


def test_generate_split_is_disjoint_and_station_pure():
    case = _case()
    fit, held = generate_split(case, random.Random(case.seed))
    assert len(fit) == 3 * len(case.sigmas) and len(held) == len(case.sigmas)
    assert {o.observation_id for o in fit}.isdisjoint(o.observation_id for o in held)
    assert {o.station_position_m for o in held} == {case.stations[case.held_out_station_index]}
    # Same seed reproduces the trial exactly.
    assert generate_split(case, random.Random(case.seed)) == (fit, held)


def test_case_validation_is_fail_closed():
    with pytest.raises(ODContractError):  # held-out station does not exist
        _case(held_out_station_index=4)
    with pytest.raises(ODContractError):  # estimable bias has no fitted value in an artifact
        _case(biases=(BiasModel("c", "constant", "range_m", prior_sigma=10.0),))
    with pytest.raises(ODContractError):  # no trials
        _case(n_trials=0)
    with pytest.raises(ODContractError):  # non-positive sigma
        _case(sigmas=(("range_m", 0.0),))


def test_mahalanobis_sq_is_zero_at_truth_and_grows_with_error():
    stage, observations, truth = reference_case()
    art = estimate_batch(stage, observations)
    assert mahalanobis_sq(art.state, art.state, art.covariance) == pytest.approx(0.0)
    shifted = tuple(s + 10 * sigma for s, sigma in zip(art.state, art.sigmas))
    assert mahalanobis_sq(shifted, art.state, art.covariance) > 100.0


def test_evaluate_estimate_scores_noise_free_reference_fit():
    stage, observations, truth = reference_case()
    art = estimate_batch(stage, observations)
    with pytest.raises(ODContractError, match="overlap"):
        evaluate_estimate(art, truth, observations[-4:])
    art = estimate_batch(stage, observations[4:])
    with pytest.raises(ODContractError, match="duplicate"):
        evaluate_estimate(art, truth, observations[:1] * 2)
    trial = evaluate_estimate(art, truth, observations[:4])
    assert trial.position_error_m == pytest.approx(0.0, abs=1e-6)
    assert trial.mahalanobis_sq == pytest.approx(0.0, abs=1e-6)
    assert all(trial.within_k_sigma) and trial.in_joint_ellipsoid
    assert trial.held_out_rms == pytest.approx(0.0, abs=1e-6)
    assert trial.held_out_outlier_rate == 0.0


def test_evaluate_estimate_flags_a_bad_state():
    stage, observations, truth = reference_case()
    bad = estimate_batch(stage, observations[4:])
    # Score the good artifact against a truth shifted far outside its covariance.
    trial = evaluate_estimate(bad, tuple(t + 20 * s for t, s in zip(truth, bad.sigmas)),
                              observations[:4])
    assert not all(trial.within_k_sigma)
    assert not trial.in_joint_ellipsoid
    assert trial.mahalanobis_sq > 100.0


def test_evaluate_estimate_refuses_empty_held_out_and_estimable_biases():
    stage, observations, truth = reference_case()
    art = estimate_batch(stage, observations)
    with pytest.raises(ODContractError):
        evaluate_estimate(art, truth, ())
    biased = EstimationStage(
        stage_id="est-bias", kind="batch_least_squares", start_s=0.0, end_s=180.0,
        measurement_kinds=stage.measurement_kinds,
        biases=(BiasModel("c", "constant", "range_m", prior_sigma=10.0),),
        initial_state=stage.initial_state)
    with pytest.raises(ODContractError):
        evaluate_estimate(estimate_batch(biased, observations), truth, observations[-4:])


def test_qualify_case_is_deterministic_and_reports_all_three_scores():
    case = _case(n_trials=8)
    first = qualify_case(case)
    second = qualify_case(case)
    assert first.to_dict() == second.to_dict()
    assert first.qualified
    assert first.n_trials == 8 and len(first.trials) == 8
    assert len(first.per_component_coverage) == 6
    assert 0.0 <= first.joint_coverage <= 1.0
    assert {name for name, *_ in first.held_out_by_kind} == set(case.measurement_kinds)
    assert all(c.passed for c in first.checks)
    json.dumps(first.to_dict(), allow_nan=False)


def test_impossible_gate_fails_the_case_instead_of_raising():
    result = qualify_case(_case(n_trials=4),
                          gates=QualificationGates(held_out_rms_max=1e-9))
    assert not result.qualified
    check = next(c for c in result.checks if c.name == "held_out_rms")
    assert not check.passed and check.value > check.threshold
    # Statistics are still reported, so a failing gate is diagnosable.
    assert result.held_out_rms > 0.0 and result.trials


def test_preregistered_suite_qualifies():
    results = qualify_all()
    assert [r.case_id for r in results] == [c.case_id for c in preregistered_cases()]
    for result in results:
        assert result.qualified, [(c.name, c.value, c.threshold) for c in result.checks]
        assert min(result.per_component_coverage) >= 0.90
        assert result.joint_coverage >= 0.90
        assert result.mean_mahalanobis_sq <= 10.0
        assert result.position_error_rms_m > 0.0 and result.velocity_error_rms_m_s > 0.0
    report = qualification_report(results)
    assert report["qualified"] is True
    assert json.loads(json.dumps(report))["cases"][0]["case_id"] == "range-angle"
    assert qualification_report(())["qualified"] is False
