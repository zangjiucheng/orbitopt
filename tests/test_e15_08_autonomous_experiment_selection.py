"""E15-08 autonomous experiment selection: the information term, the stop policy, the records, the study.

The acceptance points get their own tests: the stopping criteria are explicit
and each one fires on its own numbers; the arms are compared at the same number
of real evaluations; and every auto-selected experiment carries a decision
record with its reason and its expected information gain.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

import orbitopt.science as sci
from orbitopt.science.errors import FidelityMismatchError, SurrogateError
from orbitopt.science.surrogates import (StopPolicy, design_window, expected_information_gain, run_autonomous,
                                         sample_ladder, selection_study)
from orbitopt.science.surrogates.active import STOP_REASONS
from orbitopt.science.cases import heat_phase

HEAT = "e15.heat-1d-phase"
LADDER = ("fdm-coarse", "fdm-mid", "fdm-fine")
FLOPS = {"fdm-coarse": 136.0, "fdm-mid": 520.0, "fdm-fine": 4104.0}
OPTIMUM = 331.20504163783636


def _probe(dimension: int, rows: int = 16) -> np.ndarray:
    """A deterministic unit-cube probe grid: the diagonal, sampled at ``rows`` levels."""
    return np.tile(np.linspace(0.1, 0.9, rows).reshape(-1, 1), (1, dimension))


@pytest.fixture(scope="module")
def experiment():
    return sci.case(HEAT)


@pytest.fixture(scope="module")
def window(experiment):
    return design_window(experiment, 0.25)


# ------------------------------------------------------------------ the information term

def test_information_gain_is_non_negative_and_reports_in_objective_units(experiment, window):
    ladder = sample_ladder(experiment, window, {"fdm-fine": 6}, seed=0)
    fit = sci.GaussianProcess(restarts=1, seed=0).fit(ladder.rungs["fdm-fine"])
    probe = _probe(window.dimension)
    query = np.clip(fit.points[:2] + 0.01, 0.0, 1.0)
    gain = expected_information_gain(fit, probe, query)
    assert gain.shape == (query.shape[0],)
    assert np.all(gain >= 0.0)
    assert json.dumps({"gain": [float(v) for v in gain]})


def test_an_unsampled_corner_carries_more_information_than_a_sampled_one(experiment, window):
    ladder = sample_ladder(experiment, window, {"fdm-fine": 6}, seed=0)
    fit = sci.GaussianProcess(restarts=1, seed=0).fit(ladder.rungs["fdm-fine"])
    probe = _probe(window.dimension)
    on_top = fit.points[:1]
    corner = np.full((1, window.dimension), 0.999)
    gain_on_top = float(expected_information_gain(fit, probe, on_top)[0])
    gain_corner = float(expected_information_gain(fit, probe, corner)[0])
    assert gain_on_top < 1e-3 * max(gain_corner, 1e-12)


# ------------------------------------------------------------------ the stop policy

def test_budget_exhaustion_is_the_first_criterion_to_fire():
    policy = StopPolicy()
    stop = policy.decide(spent=99.0, budget=100.0, cheapest_cost=2.0, step=1, stalled=0,
                         posterior_std_max=0.0, scale=1.0)
    assert stop is not None and stop.reason == "budget exhausted"


def test_uncertainty_is_checked_before_convergence():
    policy = StopPolicy(patience=2, uncertainty_threshold=0.1)
    stop = policy.decide(spent=10.0, budget=100.0, cheapest_cost=1.0, step=3, stalled=5,
                         posterior_std_max=0.05, scale=1.0)
    assert stop is not None and stop.reason == "uncertainty below threshold"
    assert stop.measurements["posterior_std_max"] == pytest.approx(0.05)


def test_convergence_fires_after_patience_purchases_without_improvement():
    policy = StopPolicy(patience=2, uncertainty_threshold=0.05)
    assert policy.decide(spent=10.0, budget=100.0, cheapest_cost=1.0, step=3, stalled=1,
                         posterior_std_max=0.9, scale=1.0) is None
    stop = policy.decide(spent=10.0, budget=100.0, cheapest_cost=1.0, step=4, stalled=2,
                         posterior_std_max=0.9, scale=1.0)
    assert stop is not None and stop.reason == "converged"
    assert stop.measurements["patience"] == 2


def test_a_policy_refuses_nonsense_numbers():
    for kwargs in ({"tolerance": 0.0}, {"tolerance": 1.5}, {"uncertainty_threshold": 0.0},
                   {"patience": 0}, {"max_steps": 0}):
        with pytest.raises(SurrogateError):
            StopPolicy(**kwargs)


# ------------------------------------------------------------------ the campaign

def test_a_campaign_with_no_affordable_rung_stops_at_once_with_a_record(window, experiment):
    campaign = run_autonomous(experiment, window, {"fdm-fine": 2}, 2 * FLOPS["fdm-fine"], FLOPS, seed=0,
                              stop=StopPolicy(max_steps=4), candidates=8, probe_points=16)
    assert campaign.decisions == ()
    assert campaign.stop.reason == "budget exhausted"
    assert campaign.spent == pytest.approx(2 * FLOPS["fdm-fine"], rel=1e-6)
    assert campaign.best_value == campaign.recommendation["value"]


def test_every_decision_record_names_the_point_the_rung_and_its_expected_information_gain(window, experiment):
    campaign = run_autonomous(experiment, window, {"fdm-fine": 3}, 6 * FLOPS["fdm-fine"], FLOPS, seed=1,
                              stop=StopPolicy(max_steps=3), candidates=12, probe_points=24)
    assert len(campaign.decisions) == 3
    for record in campaign.decisions:
        assert record.fidelity == "fdm-fine"
        assert len(record.inputs_si) == window.dimension
        assert record.information_gain >= 0.0
        assert record.improvement >= 0.0
        assert record.score == pytest.approx((record.improvement + record.information_std) / record.rung_cost ** 0.5,
                                             rel=1e-9)
        assert "EIG" in record.rationale and "divided by cost" in record.rationale
        assert record.spent_after <= campaign.budget + 1e-9
    assert campaign.stop.reason in STOP_REASONS
    assert campaign.stop.step == 4  # the fourth decision was refused by the step cap


def test_the_objective_score_is_a_switch_and_the_record_names_it(window, experiment):
    """The same loop, scored by three different objectives: each says so on its own records."""
    for name in ("ei", "ucb", "kg"):
        campaign = run_autonomous(experiment, window, {"fdm-fine": 3}, 5 * FLOPS["fdm-fine"], FLOPS, seed=2,
                                  objective=name, candidates=12, probe_points=24, stop=StopPolicy(max_steps=2))
        assert campaign.policy["objective"] == name
        assert name.upper() in campaign.decisions[0].rationale
    with pytest.raises(SurrogateError):
        run_autonomous(experiment, window, {"fdm-fine": 3}, 5 * FLOPS["fdm-fine"], FLOPS, objective="ivis")


def test_a_scheduled_knob_is_read_at_every_step_and_reaches_the_score(window, experiment):
    """A weight written as a schedule is asked once per step, and each record divides by that step's value."""
    seen: list[int] = []

    def weight(step: int) -> float:
        seen.append(step)
        return 1.0 / step

    campaign = run_autonomous(experiment, window, {"fdm-fine": 3}, 6 * FLOPS["fdm-fine"], FLOPS, seed=3,
                              objective="ucb", beta=lambda step: 4.0 / step, info_weight=weight,
                              candidates=12, probe_points=24, stop=StopPolicy(max_steps=3))
    assert seen == [1, 2, 3]
    assert campaign.policy["info_weight"] == "scheduled" and campaign.policy["beta"] == "scheduled"
    for step, record in enumerate(campaign.decisions, start=1):
        assert f"{1.0 / step:g} * sqrt(EIG" in record.rationale
        assert record.score == pytest.approx((record.improvement + record.information_std / step)
                                             / record.rung_cost ** 0.5, rel=1e-9)


def test_the_campaign_never_spends_past_its_budget(window, experiment):
    campaign = run_autonomous(experiment, window, {"fdm-coarse": 2, "fdm-mid": 2, "fdm-fine": 2},
                              8 * FLOPS["fdm-fine"], FLOPS, seed=2, stop=StopPolicy(max_steps=40),
                              candidates=12, probe_points=24)
    assert campaign.spent <= campaign.budget + 1e-6
    counts = campaign.evaluations_by_level
    assert counts["fdm-fine"] >= 2 and counts["fdm-coarse"] >= 2
    assert campaign.top_evaluations == counts["fdm-fine"]


def test_a_cheap_rung_record_credits_information_but_never_improvement(window, experiment):
    campaign = run_autonomous(experiment, window, {"fdm-coarse": 3, "fdm-mid": 3, "fdm-fine": 3},
                              6 * FLOPS["fdm-fine"], FLOPS, seed=3, stop=StopPolicy(max_steps=10),
                              candidates=16, probe_points=24)
    cheap = [record for record in campaign.decisions if record.fidelity != "fdm-fine"]
    assert cheap, f"a ladder campaign should buy at least one cheap rung, got {[d.fidelity for d in campaign.decisions]}"
    for record in cheap:
        assert record.improvement == 0.0
        assert record.information_gain > 0.0
        assert "no EI credit" in record.rationale


def _decisions(campaign) -> list[dict]:
    """The decision trail without the measured wall clock, which cannot repeat between runs."""
    return [{key: value for key, value in record.to_dict().items() if key != "wall_s"} for record in campaign.decisions]


def test_convergence_and_determinism_of_the_loop(window, experiment):
    first = run_autonomous(experiment, window, {"fdm-fine": 3}, 40 * FLOPS["fdm-fine"], FLOPS, seed=4,
                           stop=StopPolicy(patience=1, tolerance=1.0, max_steps=9), candidates=8, probe_points=16)
    assert first.stop.reason == "converged"
    assert len(first.decisions) >= 1
    again = run_autonomous(experiment, window, {"fdm-fine": 3}, 40 * FLOPS["fdm-fine"], FLOPS, seed=4,
                           stop=StopPolicy(patience=1, tolerance=1.0, max_steps=9), candidates=8, probe_points=16)
    assert _decisions(again) == _decisions(first)
    other = run_autonomous(experiment, window, {"fdm-fine": 3}, 40 * FLOPS["fdm-fine"], FLOPS, seed=5,
                           stop=StopPolicy(patience=1, tolerance=1.0, max_steps=9), candidates=8, probe_points=16)
    assert _decisions(other) != _decisions(first)


def test_an_unknown_rung_or_a_missing_price_is_refused(window, experiment):
    with pytest.raises(FidelityMismatchError):
        run_autonomous(experiment, window, {"fdm-ultrafine": 2}, 1000.0, FLOPS)
    with pytest.raises(SurrogateError):
        run_autonomous(experiment, window, {"fdm-mid": 2}, 1000.0, {"fdm-fine": 4104.0})


# ------------------------------------------------------------------ the arms at equal real evaluations

def test_the_study_runs_three_arms_on_one_master_and_one_budget(experiment):
    study = selection_study(experiment, evaluations=8, seeds=(0,), initial_top=3, candidates=12, restarts=1,
                            stop=StopPolicy(max_steps=8), truth=heat_phase.analytic, optimum=OPTIMUM,
                            ladder_repeats=2)
    rows = {(row.arm, row.seed) for row in study.rows}
    assert rows == {("fixed-doe", 0), ("pure-bo", 0), ("autonomous", 0)}
    for row in study.rows:
        assert row.top_evaluations <= 8, f"the {row.arm} arm spent past the shared real-evaluation budget"
        assert row.flops_spent <= 8 * FLOPS["fdm-fine"] + 1e-6
        assert row.regret is not None and row.regret >= -1e-9
        assert row.truth_value == pytest.approx(
            heat_phase.analytic({name: value for name, value in zip(study.window.names, row.best_inputs_si)})["T_mid"])
    assert study.mean_top_evaluations("fixed-doe") == pytest.approx(8.0)
    json.dumps(study.to_dict())
    assert "Mean regret" in study.markdown()


def test_the_markdown_report_lists_every_decision_with_its_terms(window, experiment):
    campaign = run_autonomous(experiment, window, {"fdm-fine": 3}, 5 * FLOPS["fdm-fine"], FLOPS, seed=6,
                              stop=StopPolicy(max_steps=2), candidates=8, probe_points=16)
    report = campaign.markdown()
    assert "sqrt(EIG)" in report and "Stopped:" in report and "Recommendation" in report
    json.dumps(campaign.to_dict())
