"""E28-01 multi-fidelity orbital experiment: the J2 ladder case and pinned promotion.

Acceptance points: the ladder's costs rise and its errors shrink against the
independent DOP853 reference; the Keplerian rung passes only by a tolerance sized to it;
promotion forwards exactly the screening stage's best candidates, spends no
more than either pinned budget at any stage, and reports only a high-fidelity
winner. The promotion engine itself is also exercised on the cheap
heat-1d-phase case, so the orbital case is not load-bearing for the logic.
"""

from __future__ import annotations

import json
import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import orbitopt.science as sci
from orbitopt.science.cases import orbital_j2
from orbitopt.science.errors import ContractError, FidelityMismatchError, PromotionError
from orbitopt.science.promotion import (PromotionPlan, StageSpec, output_value, position_miss, run_promotion)
from orbitopt.science.record import check_reference
from orbitopt.science.surrogates.design import design_window

ORBIT = "e28.orbit-j2"
LADDER = ("kepler-2body", "rk4-j2-coarse", "rk4-j2-mid", "rk4-j2-fine")
SI = dict(orbital_j2.CANONICAL)


def _orbital_plan() -> PromotionPlan:
    """Kepler screen (16) -> coarse (4) -> fine (2), ceilings true over the 0.25 window."""
    window = design_window(sci.case(ORBIT), 0.25)
    bounds = {row["name"]: (row["lower_si"], row["upper_si"]) for row in window.to_dict()["inputs"]}
    ceiling = lambda f: orbital_j2.compute_ceiling(f, bounds["a_m"][0], bounds["t_prop"][1])
    return PromotionPlan((
        StageSpec("kepler-2body", 16, 16 * 40.0, "flop_estimate", 40.0, promote_to_next=4),
        StageSpec("rk4-j2-coarse", 4, 4 * ceiling("rk4-j2-coarse"), "flop_estimate",
                  ceiling("rk4-j2-coarse"), promote_to_next=2),
        StageSpec("rk4-j2-fine", 2, 2 * ceiling("rk4-j2-fine"), "flop_estimate", ceiling("rk4-j2-fine")),
    ))


def _target() -> tuple[float, float, float]:
    truth = orbital_j2.truth_position({"a_m": 7_200_000.0, "e": 0.04, "i": 0.7, "t_prop": 5760.0})
    return (truth["final_x"], truth["final_y"], truth["final_z"])


# ------------------------------------------------------------------ the case

def test_the_case_declares_a_four_rung_ladder_with_rising_cost():
    experiment = sci.case(ORBIT)
    assert experiment.contract.fidelities == LADDER
    assert experiment.contract.checkable == LADDER
    costs = [experiment.evaluate(dict(SI), level).compute.magnitude for level in LADDER]
    assert costs == sorted(costs) and len(set(costs)) == len(costs)
    assert costs[0] == 40.0


def test_an_unknown_rung_is_a_contract_error():
    with pytest.raises(ContractError):
        sci.case(ORBIT).evaluate(dict(SI), "rk4-j2-ultra")


@pytest.mark.parametrize("level", LADDER)
def test_every_rung_passes_its_own_reference_check(level):
    experiment = sci.case(ORBIT)
    outputs = experiment.evaluate(dict(SI), level).outputs
    assert check_reference(experiment, dict(SI), outputs, level).passed


@pytest.mark.parametrize("position", [(7000.0, 0.0, 0.0), (3000.0, 4000.0, 5000.0), (0.0, 100.0, -7000.0)])
def test_the_acceleration_is_the_gradient_of_the_j2_potential(position):
    def potential(r):
        rn = math.dist(r, (0.0, 0.0, 0.0))
        zonal = orbital_j2.J2 * (orbital_j2.EARTH_RADIUS_KM / rn) ** 2 * (1.5 * (r[2] / rn) ** 2 - 0.5)
        return orbital_j2.MU_EARTH_KM3_S2 / rn * (1.0 - zonal)

    def slope(axis):
        ahead, behind = list(position), list(position)
        ahead[axis] += 1.0
        behind[axis] -= 1.0
        return (potential(ahead) - potential(behind)) / 2.0

    assert orbital_j2._accel(position) == pytest.approx([slope(axis) for axis in range(3)], abs=1e-9)


def test_kepler_passes_only_by_the_loose_coarsest_rung_tolerance():
    experiment = sci.case(ORBIT)
    truth = orbital_j2.truth_position(SI)
    kepler = experiment.evaluate(dict(SI), "kepler-2body").outputs
    error = max(abs(kepler[name] - truth[name]) for name in truth)
    # Tens of kilometres: the J2 omission. The tolerance is sized to this rung,
    # so the check passes but the recorded difference shows the real gap.
    assert error > 10_000.0
    check = check_reference(experiment, dict(SI), kepler, "kepler-2body")
    assert check.passed and max(a.difference for a in check.agreement) == pytest.approx(error)


def test_errors_shrink_with_the_rung_against_the_dop853_truth():
    experiment = sci.case(ORBIT)
    truth = orbital_j2.truth_position(SI)
    errors = [max(abs(experiment.evaluate(dict(SI), level).outputs[name] - truth[name]) for name in truth)
              for level in LADDER]
    assert errors[0] > errors[1] > errors[2] > errors[3] > 0.0
    assert errors[1] < errors[0] / 10.0 and errors[2] < errors[1] / 10.0 and errors[3] < errors[2] / 10.0


def test_steps_scale_per_period_not_per_absolute_time():
    # The same rung over twice the propagation buys twice the steps (within one step of rounding).
    short = orbital_j2.steps_for("rk4-j2-mid", 7000.0, 2700.0)
    long = orbital_j2.steps_for("rk4-j2-mid", 7000.0, 5400.0)
    assert abs(long - 2 * short) <= 1
    # And the ceiling over a window covers every input in it.
    assert orbital_j2.compute_ceiling("rk4-j2-mid", 5_250_000.0, 6_750.0) >= \
        40.0 * orbital_j2.steps_for("rk4-j2-mid", 8_750.0, 6_750.0) + 16.0


# ------------------------------------------------------------------ promotion on the orbital case

def test_promotion_forwards_exactly_the_best_and_reports_only_the_fine_winner():
    experiment = run_promotion(sci.case(ORBIT), _orbital_plan(), position_miss(_target()), seed=0)
    assert [stage.fidelity for stage in experiment.stages] == list(LADDER[:1]) + ["rk4-j2-coarse", "rk4-j2-fine"]
    assert [stage.evaluations for stage in experiment.stages] == [16, 4, 2]
    for stage in experiment.stages:
        assert stage.spent <= stage.spec.compute_budget + 1e-9
        assert stage.evaluations <= stage.spec.max_evaluations
        scores = [c.objective for c in stage.candidates]
        assert scores == sorted(scores)
    screen, coarse, fine = experiment.stages
    assert [c.promoted for c in screen.candidates] == [True] * 4 + [False] * 12
    assert [c.promoted for c in coarse.candidates] == [True] * 2 + [False] * 2
    assert [c.promoted for c in fine.candidates] == [False] * 2
    assert {c.inputs_si for c in coarse.candidates} == {c.inputs_si for c in screen.candidates[:4]}
    assert {c.inputs_si for c in fine.candidates} == {c.inputs_si for c in coarse.candidates[:2]}
    assert experiment.winner is fine.best
    assert experiment.winner.inputs_si == fine.candidates[0].inputs_si
    json.dumps(experiment.to_dict())
    assert "rk4-j2-fine" in experiment.markdown()
    assert experiment.digest().startswith("sha256:")


def test_promotion_is_deterministic_for_a_seed():
    plan = _orbital_plan()
    a = run_promotion(sci.case(ORBIT), plan, position_miss(_target()), seed=7)
    b = run_promotion(sci.case(ORBIT), plan, position_miss(_target()), seed=7)
    assert a.digest() == b.digest()
    assert a.winner.inputs_si == b.winner.inputs_si


def test_promotion_stops_a_stage_when_its_compute_ceiling_reserve_runs_out():
    # One kepler evaluation (40) fits a 50 budget; reserving for a second (40) would exceed it.
    plan = PromotionPlan((
        StageSpec("kepler-2body", 4, 50.0, "flop_estimate", 40.0, promote_to_next=1),
        StageSpec("rk4-j2-fine", 1, 100_000.0, "flop_estimate", 36_536.0),
    ))
    experiment = run_promotion(sci.case(ORBIT), plan, position_miss(_target()), seed=0)
    assert experiment.stages[0].evaluations == 1
    assert experiment.stages[0].stop_reason == "compute budget"
    assert experiment.stages[0].spent <= 50.0
    assert experiment.stages[1].evaluations == 1


def test_a_ceiling_that_does_not_cover_the_window_is_a_hard_error():
    # A 40-flop ceiling for the fine rung cannot cover a real fine evaluation.
    plan = PromotionPlan((
        StageSpec("kepler-2body", 2, 80.0, "flop_estimate", 40.0, promote_to_next=1),
        StageSpec("rk4-j2-fine", 1, 80.0, "flop_estimate", 40.0),
    ))
    with pytest.raises(PromotionError, match="exceeds its pinned ceiling"):
        run_promotion(sci.case(ORBIT), plan, position_miss(_target()), seed=0)


# ------------------------------------------------------------------ plan validation

def test_plan_rejects_descending_or_unknown_stages():
    descending = PromotionPlan((StageSpec("rk4-j2-fine", 2, 100.0, "flop_estimate", 40.0, promote_to_next=1),
                                StageSpec("rk4-j2-mid", 1, 100.0, "flop_estimate", 40.0)))
    with pytest.raises(PromotionError, match="ascend"):
        run_promotion(sci.case(ORBIT), descending, position_miss(_target()), seed=0)
    unknown = PromotionPlan((StageSpec("kepler-2body", 2, 80.0, "flop_estimate", 40.0, promote_to_next=1),
                             StageSpec("rk4-j2-ultra", 1, 100.0, "flop_estimate", 40.0)))
    with pytest.raises(FidelityMismatchError):
        run_promotion(sci.case(ORBIT), unknown, position_miss(_target()), seed=0)


def test_plan_rejects_incoherent_budget_shapes():
    with pytest.raises(PromotionError, match="at least one"):
        PromotionPlan(())
    # A one-stage plan is a direct evaluation (the fine-only control), not an error.
    direct = PromotionPlan((StageSpec("rk4-j2-fine", 1, 100_000.0, "flop_estimate", 36_536.0),))
    experiment = run_promotion(sci.case(ORBIT), direct, position_miss(_target()), seed=0)
    assert len(experiment.stages) == 1 and experiment.stages[0].evaluations == 1
    with pytest.raises(PromotionError, match="exceeds its whole compute budget"):
        StageSpec("kepler-2body", 2, 30.0, "flop_estimate", 40.0)
    with pytest.raises(PromotionError, match="forwards"):
        PromotionPlan((StageSpec("kepler-2body", 2, 80.0, "flop_estimate", 40.0, promote_to_next=3),
                       StageSpec("rk4-j2-fine", 1, 100.0, "flop_estimate", 40.0)))
    with pytest.raises(PromotionError, match="forwards nothing"):
        PromotionPlan((StageSpec("kepler-2body", 2, 80.0, "flop_estimate", 40.0),
                       StageSpec("rk4-j2-fine", 1, 100.0, "flop_estimate", 40.0)))


# ------------------------------------------------------------------ the engine on a cheap case

def test_promotion_on_heat_phase_spends_only_its_pinned_budgets():
    plan = PromotionPlan((
        StageSpec("fdm-coarse", 12, 12 * 136.0, "flop_estimate", 136.0, promote_to_next=3),
        StageSpec("fdm-fine", 3, 3 * 4104.0, "flop_estimate", 4104.0),
    ))
    experiment = run_promotion(sci.case("e15.heat-1d-phase"), plan, output_value("T_mid"), seed=0)
    assert [stage.evaluations for stage in experiment.stages] == [12, 3]
    assert experiment.total_spent == 12 * 136.0 + 3 * 4104.0
    assert {c.inputs_si for c in experiment.stages[1].candidates} == \
        {c.inputs_si for c in experiment.stages[0].candidates[:3]}
    # The winner is a fine-rung observation, and the fine rung re-ranks the promoted set.
    fine = experiment.stages[1]
    assert fine.best.objective == min(c.objective for c in fine.candidates)
    assert math.isfinite(experiment.winner.objective)


def test_promotion_refuses_a_wrong_compute_kind():
    plan = PromotionPlan((
        StageSpec("fdm-coarse", 4, 4 * 136.0, "iterations", 136.0, promote_to_next=1),
        StageSpec("fdm-fine", 1, 4104.0, "flop_estimate", 4104.0),
    ))
    with pytest.raises(PromotionError, match="compute kind"):
        run_promotion(sci.case("e15.heat-1d-phase"), plan, output_value("T_mid"), seed=0)
