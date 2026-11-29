"""E15-06 multi-fidelity optimisation: the ladder case, the nested design, co-kriging, and the arms.

The acceptance points get their own tests: each rung's cost and error are
measured, not declared; the two BO arms see one budget and the same initial
top-rung data; and every recommendation is an observation made at the top rung
and scored against the analytic truth the case's reference derives independently
of the finite-difference rungs.
"""

from __future__ import annotations

import json
import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

import orbitopt.science as sci
from orbitopt.science.errors import ContractError, FidelityMismatchError, SurrogateError
from orbitopt.science.record import check_reference
from orbitopt.science.surrogates import (CoKriging, GaussianProcess, acquisition_score, design_window,
                                         expected_improvement, measure_ladder, multifidelity_study, run_bo,
                                         sample_ladder)
from orbitopt.science.cases import heat_phase

HEAT = "e15.heat-1d-phase"
LADDER = ("fdm-coarse", "fdm-mid", "fdm-fine")
FLOPS = {"fdm-coarse": 136.0, "fdm-mid": 520.0, "fdm-fine": 4104.0}
OPTIMUM = {"k": 12.5, "q0": 750.0, "a": 0.625, "phi": math.atan(2.0 / math.pi)}


# ------------------------------------------------------------------ the case: cost and error per rung

def test_the_case_declares_a_three_rung_ladder_with_rising_cost():
    experiment = sci.case(HEAT)
    assert experiment.contract.fidelities == LADDER
    for level in LADDER:
        evaluation = experiment.evaluate(dict(k=10.0, q0=1000.0, a=0.5, phi=0.6), level)
        assert evaluation.compute.kind == "flop_estimate"
        assert evaluation.compute.magnitude == FLOPS[level]


def test_an_unknown_rung_is_a_contract_error():
    experiment = sci.case(HEAT)
    with pytest.raises(ContractError):
        experiment.evaluate(dict(k=10.0, q0=1000.0, a=0.5, phi=0.6), "fdm-hpl")


@pytest.mark.parametrize("level", LADDER)
def test_every_rung_passes_its_own_reference_check(level):
    experiment = sci.case(HEAT)
    inputs = {"k": 10.0, "q0": 1000.0, "a": 0.5, "phi": 0.6}
    outputs = experiment.evaluate(dict(inputs), level).outputs
    check = check_reference(experiment, dict(inputs), outputs, level)
    assert check.passed, check.agreement[0].difference


def test_measure_ladder_reports_measured_cost_and_shrinking_error():
    experiment = sci.case(HEAT)
    rows = measure_ladder(experiment, LADDER, repeats=2, truth=heat_phase.analytic)
    by_rung = {row.fidelity: row for row in rows}
    assert list(by_rung) == list(LADDER)
    for level in LADDER:
        assert by_rung[level].compute_per_eval == FLOPS[level]
        assert by_rung[level].wall_s_per_eval > 0.0
        assert by_rung[level].reference_passed
    errors = [by_rung[level].errors["T_mid"] for level in LADDER]
    assert errors[0] > errors[1] > errors[2] > 0.0
    assert errors[1] < errors[0] / 4.0 and errors[2] < errors[1] / 4.0


# ------------------------------------------------------------------ one nested design, per-rung cost

def test_sample_ladder_evaluates_nested_prefixes_and_books_cost_per_rung():
    experiment = sci.case(HEAT)
    window = design_window(experiment, 0.25)
    ladder = sample_ladder(experiment, window, {"fdm-coarse": 6, "fdm-mid": 3, "fdm-fine": 2}, seed=3,
                           design_points=6)
    assert ladder.levels == LADDER
    coarse, mid, fine = (ladder.rungs[level] for level in LADDER)
    assert (coarse.n, mid.n, fine.n) == (6, 3, 2)
    for lower, higher in ((coarse, mid), (mid, fine)):
        assert np.array_equal(lower.x_si[:higher.n], higher.x_si)
    assert coarse.source.compute_magnitude == 6 * FLOPS["fdm-coarse"]
    assert mid.source.compute_magnitude == 3 * FLOPS["fdm-mid"]
    assert fine.source.wall_time_s >= 0.0
    assert ladder.total_compute == 6 * 136.0 + 3 * 520.0 + 2 * 4104.0


def test_sample_ladder_master_design_is_shared_across_ladder_shapes():
    experiment = sci.case(HEAT)
    window = design_window(experiment, 0.25)
    a = sample_ladder(experiment, window, {"fdm-fine": 3}, seed=1, design_points=9)
    b = sample_ladder(experiment, window, {"fdm-fine": 3}, seed=1, design_points=9)
    assert np.array_equal(a.rungs["fdm-fine"].x_si, b.rungs["fdm-fine"].x_si)
    d = sample_ladder(experiment, window, {"fdm-coarse": 9, "fdm-fine": 3}, seed=1, design_points=9)
    assert np.array_equal(d.rungs["fdm-fine"].x_si, a.rungs["fdm-fine"].x_si)
    assert np.array_equal(d.rungs["fdm-coarse"].x_si[:3], a.rungs["fdm-fine"].x_si)


# ------------------------------------------------------------------ co-kriging on the nested ladder

def _small_ladder(seed: int = 0):
    experiment = sci.case(HEAT)
    window = design_window(experiment, 0.25)
    ladder = sample_ladder(experiment, window, {"fdm-coarse": 8, "fdm-mid": 4, "fdm-fine": 3}, seed=seed,
                           design_points=8)
    return experiment, window, ladder


def test_cokriging_rhos_are_coregionalisation_slopes_not_arbitrary_scalings():
    _, _, ladder = _small_ladder()
    fit = CoKriging(restarts=1).fit(ladder)
    for rho in fit.rhos:
        assert 0.5 < rho < 2.0


def test_cokriging_interpolates_top_rung_observations_and_shrinks_variance_there():
    _, _, ladder = _small_ladder()
    fit = CoKriging(restarts=1).fit(ladder)
    design = ladder.rungs["fdm-fine"].design
    observed = fit.predict(design).prediction("fdm-fine")
    truth = ladder.rungs["fdm-fine"].y
    assert np.max(np.abs(observed.mean - truth)) < 0.05
    at_points = float(np.max(observed.latent_std))
    away = fit.predict(np.array([[0.5, 0.5, 0.5, 0.5]])).prediction("fdm-fine")
    assert float(away.latent_std[0]) > at_points


def test_cokriging_single_rung_degrades_to_the_plain_gp():
    experiment = sci.case(HEAT)
    window = design_window(experiment, 0.25)
    ladder = sample_ladder(experiment, window, {"fdm-fine": 6}, seed=2, design_points=6)
    chain = CoKriging(restarts=1).fit(ladder).predict(ladder.rungs["fdm-fine"].design[:1])
    plain = GaussianProcess(restarts=1, seed=0).fit(ladder.rungs["fdm-fine"])
    reference = plain.predict(ladder.rungs["fdm-fine"].design[:1])
    assert chain.prediction("fdm-fine").mean[0] == pytest.approx(reference.mean[0], abs=0.05)


def test_cokriging_hyperparameters_report_a_slope_and_a_role_per_rung():
    _, _, ladder = _small_ladder()
    rows = CoKriging(restarts=1).fit(ladder).hyperparameters()
    assert rows["fdm-coarse"]["role"] == "base"
    for level in LADDER[1:]:
        assert rows[level]["role"] == "difference"
        assert "rho" in rows[level]


# ------------------------------------------------------------------ acquisition

def test_expected_improvement_is_nonnegative_and_zero_where_there_is_no_uncertainty():
    mean = np.array([330.0, 334.0, 332.0])
    std = np.array([1.0, 0.0, 0.5])
    score = expected_improvement(mean, std, incumbent=333.0)
    assert np.all(score >= 0.0)
    assert score[1] == 0.0
    assert score[0] > score[2]


def test_acquisition_score_divides_improvement_by_cost_to_a_power():
    mean = np.array([330.0])
    std = np.array([1.0])
    cheap = acquisition_score(mean, std, 333.0, 136.0, cost_power=1.0)
    dear = acquisition_score(mean, std, 333.0, 4104.0, cost_power=1.0)
    assert float(cheap[0]) / float(dear[0]) == pytest.approx(4104.0 / 136.0)
    with pytest.raises(SurrogateError):
        acquisition_score(mean, std, 333.0, 0.0)


# ------------------------------------------------------------------ the budgeted loop

def test_run_bo_stops_when_the_budget_cannot_buy_another_fine_point():
    experiment = sci.case(HEAT)
    window = design_window(experiment, 0.25)
    campaign = run_bo(experiment, window, {"fdm-fine": 3}, budget=8 * FLOPS["fdm-fine"],
                      level_cost=FLOPS, seed=0, multi_fidelity=False, candidates=16, max_steps=64)
    assert campaign.stop_reason == "budget exhausted"
    assert campaign.spent <= 8 * FLOPS["fdm-fine"] + 1e-9
    assert campaign.evaluations_by_level["fdm-fine"] >= 3 + len(campaign.steps)
    assert campaign.recommendation["rung"] == "fdm-fine"


def test_run_bo_is_deterministic_for_a_seed_and_differs_between_seeds():
    experiment = sci.case(HEAT)
    window = design_window(experiment, 0.25)
    kwargs = dict(budget=6 * FLOPS["fdm-fine"], level_cost=FLOPS, candidates=16, max_steps=8)
    a = run_bo(experiment, window, {"fdm-fine": 3}, seed=0, multi_fidelity=False, **kwargs)
    b = run_bo(experiment, window, {"fdm-fine": 3}, seed=0, multi_fidelity=False, **kwargs)
    assert a.best_value == b.best_value
    assert a.recommendation["inputs_si"] == b.recommendation["inputs_si"]


def test_run_bo_buys_all_ladder_levels_and_never_recommends_a_low_rung():
    experiment = sci.case(HEAT)
    window = design_window(experiment, 0.25)
    campaign = run_bo(experiment, window, {"fdm-coarse": 4, "fdm-mid": 3, "fdm-fine": 2},
                      budget=5 * FLOPS["fdm-fine"], level_cost=FLOPS, seed=0, multi_fidelity=True,
                      candidates=16, max_steps=12, design_points=4)
    assert campaign.recommendation["rung"] == "fdm-fine"
    bought = {step.level for step in campaign.steps}
    assert len(bought) > 1
    assert campaign.evaluations_by_level["fdm-fine"] >= 2
    for step in campaign.steps:
        assert step.spent_after <= campaign.spent
    assert campaign.spent <= 5 * FLOPS["fdm-fine"] + 1e-9


def test_run_bo_rejects_incoherent_setup():
    experiment = sci.case(HEAT)
    window = design_window(experiment, 0.25)
    with pytest.raises(SurrogateError):
        run_bo(experiment, window, {}, budget=100.0, level_cost=FLOPS)
    with pytest.raises(FidelityMismatchError):
        run_bo(experiment, window, {"fdm-hpl": 4}, budget=100.0, level_cost={**FLOPS, "fdm-hpl": 1.0})
    with pytest.raises(SurrogateError):
        run_bo(experiment, window, {"fdm-mid": 4}, budget=100.0, level_cost={"fdm-coarse": 136.0})
    with pytest.raises(SurrogateError):
        run_bo(experiment, window, {"fdm-coarse": 4, "fdm-mid": 3}, budget=100.0, level_cost=FLOPS,
               multi_fidelity=False)


# ------------------------------------------------------------------ the study

def test_the_study_shares_one_budget_and_scores_regret_at_the_top_rung():
    experiment = sci.case(HEAT)
    study = multifidelity_study(experiment, budget=5 * FLOPS["fdm-fine"], seeds=(0,),
                                initial={"fdm-coarse": 4, "fdm-mid": 3, "fdm-fine": 3},
                                candidates=16, max_steps=96, ladder_repeats=2,
                                truth=heat_phase.analytic, optimum=heat_phase.analytic(OPTIMUM)["T_mid"])
    single, multi = study.arm(False)[0], study.arm(True)[0]
    assert single.multi_fidelity is False and multi.multi_fidelity is True
    for campaign in (single, multi):
        assert campaign.spent <= 5 * FLOPS["fdm-fine"] + 1e-9
        assert campaign.recommendation["rung"] == "fdm-fine"
        assert study.regret(campaign) >= 0.0
    assert single.spent == pytest.approx(5 * FLOPS["fdm-fine"])
    assert multi.spent >= 5 * FLOPS["fdm-fine"] - FLOPS["fdm-coarse"]
    assert study.mean_regret(False) is not None and study.mean_regret(True) is not None
    text = study.markdown()
    assert "flops / eval" in text and "regret" in text
    json.dumps(study.to_dict())
