"""E28-02 qualification: preregistered thresholds, OOD rejection, holdout verdicts.

Acceptance points: thresholds are pinned and cover every rung; the OOD gate
rejects outside the window (and outside the contract) before any evaluation;
rung accuracy on the holdout stays inside each cap; promotion qualification
keeps losing seeds as negative results and grades medians, not best seeds.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import orbitopt.science as sci
from orbitopt.science.cases import orbital_j2
from orbitopt.science.errors import QualificationError
from orbitopt.science.promotion import PromotionPlan, StageSpec, position_miss
from orbitopt.science.qualification import (DEFAULT_HOLDOUT_SEED, DEFAULT_QUALIFICATION_SEEDS,
                                            build_report, classify_inputs, measure_rung_accuracy,
                                            preregistered_thresholds, probe_out_of_domain, qualify_promotion,
                                            require_in_domain)
from orbitopt.science.surrogates.design import design_window

ORBIT = "e28.orbit-j2"
SI = dict(orbital_j2.CANONICAL)


def _window():
    return design_window(sci.case(ORBIT), 0.25)


def _target() -> tuple[float, float, float]:
    truth = orbital_j2.truth_position({"a_m": 7_200_000.0, "e": 0.04, "i": 0.7, "t_prop": 5760.0})
    return (truth["final_x"], truth["final_y"], truth["final_z"])


def _small_plans():
    return (PromotionPlan((
                StageSpec("kepler-2body", 4, 4 * 40.0, "flop_estimate", 40.0, promote_to_next=1),
                StageSpec("rk4-j2-fine", 1, 100_000.0, "flop_estimate", 36_536.0))),
            PromotionPlan((StageSpec("rk4-j2-fine", 1, 100_000.0, "flop_estimate", 36_536.0),)))


# ------------------------------------------------------------------ preregistration

def test_preregistered_thresholds_cover_every_rung_and_holdouts_are_disjoint():
    thresholds = preregistered_thresholds()
    assert set(thresholds.max_error_m) == set(orbital_j2.FIDELITIES)
    assert all(cap > 0 for cap in thresholds.max_error_m.values())
    assert thresholds.max_spend_ratio == 1.5 and thresholds.require_median_winner_le
    assert not set(DEFAULT_QUALIFICATION_SEEDS) & {0, 1}  # E28-01 seeds
    assert DEFAULT_HOLDOUT_SEED not in DEFAULT_QUALIFICATION_SEEDS
    with pytest.raises(QualificationError, match="error cap"):
        type(thresholds)({}, 1.5)
    with pytest.raises(QualificationError, match="max_spend_ratio"):
        type(thresholds)({"rk4-j2-fine": 1.0}, 0.0)


# ------------------------------------------------------------------ out-of-domain rejection

def test_classify_accepts_the_window_and_rejects_outside_it():
    experiment, window = sci.case(ORBIT), _window()
    assert classify_inputs(experiment, window, SI).accepted
    assert classify_inputs(experiment, window, {**SI, "t_prop": 1800.0}).status == "out_of_window"
    assert classify_inputs(experiment, window, {**SI, "e": 0.0}).status == "out_of_window"
    assert classify_inputs(experiment, window, {**SI, "a_m": 5_000_000.0}).status == "out_of_contract"
    assert classify_inputs(experiment, window, {**SI, "a_m": float("nan")}).status == "out_of_contract"
    with pytest.raises(QualificationError, match="out_of_window"):
        require_in_domain(experiment, window, {**SI, "t_prop": 1800.0})


def test_ood_probes_evaluate_nothing():
    experiment, window = sci.case(ORBIT), _window()
    probes = probe_out_of_domain(experiment, window, [SI, {**SI, "t_prop": 1800.0}, {**SI, "a_m": 5e6}])
    assert [p["status"] for p in probes] == ["in_domain", "out_of_window", "out_of_contract"]
    assert all(p["evaluated"] is False for p in probes)


# ------------------------------------------------------------------ holdout qualification

def test_rung_accuracy_on_the_holdout_stays_inside_the_caps():
    experiment, window = sci.case(ORBIT), _window()
    rows = measure_rung_accuracy(experiment, orbital_j2.truth_position, window, preregistered_thresholds(),
                                 n=4, seed=DEFAULT_HOLDOUT_SEED)
    assert [row.fidelity for row in rows] == list(orbital_j2.FIDELITIES)
    assert all(row.n == 4 and row.max_error_m <= row.threshold_m and row.passed for row in rows)
    assert rows[0].max_error_m > rows[1].max_error_m > rows[2].max_error_m > rows[3].max_error_m
    with pytest.raises(QualificationError, match="error cap"):
        measure_rung_accuracy(experiment, orbital_j2.truth_position, window,
                              type(preregistered_thresholds())({"rk4-j2-fine": 1.0}), n=4)


def test_promotion_qualification_grades_medians_and_keeps_negative_results():
    experiment, window = sci.case(ORBIT), _window()
    promo, fine_only = _small_plans()
    result = qualify_promotion(experiment, promo, fine_only, position_miss(_target()),
                               preregistered_thresholds(), window=window, seeds=(0,))
    assert len(result.comparisons) == 1 and result.comparisons[0].within_budget
    assert result.promotion_median_miss_m == result.comparisons[0].promotion_miss_m
    assert result.fine_only_median_miss_m == result.comparisons[0].fine_only_miss_m
    assert result.spend_ratio == pytest.approx(result.promotion_median_spent / result.fine_only_median_spent)
    assert result.cost_passed == result.within_budget and result.spend_ratio <= 1.5
    if not result.comparisons[0].promotion_won:
        assert result.negative_results and "seed 0" in result.negative_results[0]
    else:
        assert result.negative_results == ()
    json.dumps(result.to_dict())


def test_build_report_computes_its_verdict_from_its_parts():
    experiment, window = sci.case(ORBIT), _window()
    thresholds = preregistered_thresholds()
    accuracy = measure_rung_accuracy(experiment, orbital_j2.truth_position, window, thresholds, n=4,
                                     seed=DEFAULT_HOLDOUT_SEED)
    promo, fine_only = _small_plans()
    promotion = qualify_promotion(experiment, promo, fine_only, position_miss(_target()), thresholds,
                                  window=window, seeds=(0,))
    report = build_report(experiment, window, thresholds, accuracy, promotion,
                          probe_out_of_domain(experiment, window, [SI, {**SI, "t_prop": 1800.0}]))
    assert report.holdout_n == 4
    for incomplete in ((), accuracy[:-1], accuracy[:-1] + accuracy[:1]):
        assert not build_report(experiment, window, thresholds, incomplete, promotion, ()).accuracy_passed
    assert not build_report(experiment, window, thresholds, accuracy, promotion, (), holdout_n=5).overall_passed
    assert report.accuracy_passed == all(row.passed for row in report.rung_accuracy)
    assert report.overall_passed == report.accuracy_passed and promotion.overall_passed
    assert report.digest().startswith("sha256:")
    json.dumps(report.to_dict())
    assert "Limits:" in report.markdown() and "rk4-j2-fine" in report.markdown()


def test_qualification_refuses_invalid_controls_and_nonfinite_truth():
    experiment, window = sci.case(ORBIT), _window()
    thresholds = preregistered_thresholds()
    promo, fine = _small_plans()
    with pytest.raises(QualificationError, match="fine-only"):
        qualify_promotion(experiment, promo, promo, position_miss(_target()), thresholds, window=window)
    with pytest.raises(QualificationError, match="distinct"):
        qualify_promotion(experiment, promo, fine, position_miss(_target()), thresholds,
                          window=window, seeds=(3, 3))
    with pytest.raises(QualificationError, match="finite"):
        measure_rung_accuracy(experiment, lambda _: {"final_x": 0, "final_y": float("nan")},
                              window, thresholds, n=2)
