"""E30-01: bounded scientific investigation composition.

Acceptance, behaviourally: only a digest-bound approval runs; the approved
budget is never overshot (estimates reserved, actuals booked, overshoot
refused); preregistered rules are frozen and each stop reason fires on its
own numbers; every selection, including failures, is recorded with its
stop reason.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from orbitopt.science import (CallableStage, EvaluationBudget, ExperimentOutcome, InvestigationError,
                              InvestigationPlan, PreregisteredStoppingRules, approve_investigation,
                              preregister_stopping_rules, run_investigation, verify_approval)
from orbitopt.science.cost import ComputeMeasure
from orbitopt.science.investigation import CandidateExperiment, StoppingRule
from orbitopt.science.investigation import InvestigationRecord


def cm(magnitude: float, kind: str = "function_evaluations") -> ComputeMeasure:
    return ComputeMeasure(kind=kind, magnitude=float(magnitude))


def approved_plan(*, limit: float = 100.0, max_evaluations: int = 10, max_wall_s=None,
                  rules=None, stage_names=("screen", "fine")):
    plan = InvestigationPlan(
        name="bounded-demo", objective="value",
        budget=EvaluationBudget(compute_kind="function_evaluations", limit=limit,
                                max_evaluations=max_evaluations, max_wall_s=max_wall_s),
        rules=rules if rules is not None else preregister_stopping_rules(
            StoppingRule(kind="max_steps", threshold=3.0)),
        stage_names=stage_names)
    return approve_investigation(plan, "user", "2026-12-21T00:00:00Z")


def stage(name, values, *, cost=10.0, scores=None, uncertainties=None, fail_on=()):
    """A stage proposing one candidate per call, in ``values`` order, then none."""
    state = {"calls": 0}

    def propose(_state):
        index = state["calls"]
        state["calls"] += 1
        if index >= len(values):
            return ()
        return (CandidateExperiment(
            candidate_id=f"{name}-{index}", stage=name, inputs=(float(index),), fidelity=name,
            score=float(scores[index]) if scores else 1.0 - index * 0.1, estimated_cost=cm(cost),
            estimated_wall_s=1.0),)

    def evaluate(candidate):
        index = int(candidate.inputs[0])
        if index in fail_on:
            raise RuntimeError(f"{name} blew up at {index}")
        return ExperimentOutcome(value=float(values[index]), cost=cm(cost), wall_s=1.0,
                                 uncertainty=None if uncertainties is None else float(uncertainties[index]))

    return CallableStage(name=name, qualified=True, proposer=propose, evaluator=evaluate)


def run(values, **plan_kwargs):
    approved = approved_plan(**plan_kwargs)
    return run_investigation(approved, [stage("screen", values), stage("fine", values)])


# ------------------------------------------------------------------ approval and freezing

def test_unapproved_or_edited_plan_is_refused_before_any_evaluation():
    evaluated = []

    def evaluate(candidate):
        evaluated.append(candidate)
        return ExperimentOutcome(value=1.0, cost=cm(10.0), wall_s=0.1)

    stage_ = CallableStage(name="screen", qualified=True,
                           proposer=lambda _s: (CandidateExperiment(
                               "c0", "screen", (0.0,), "screen", 1.0, cm(10.0)),),
                           evaluator=evaluate)
    approved = approved_plan(stage_names=("screen",))
    edited = dataclasses.replace(approved, plan=dataclasses.replace(
        approved.plan, budget=EvaluationBudget("function_evaluations", 200.0, 10)))
    with pytest.raises(InvestigationError, match="does not bind"):
        run_investigation(edited, [stage_])
    assert evaluated == []


def test_expired_approval_is_refused_when_now_is_given():
    approved = approve_investigation(
        approved_plan().plan, "user", "2026-12-21T00:00:00Z", expires_at="2026-12-22T00:00:00Z")
    with pytest.raises(InvestigationError, match="expired"):
        verify_approval(approved, now="2026-12-22T00:00:00Z")
    verify_approval(approved, now="2026-12-21T12:00:00Z")


def test_rules_are_frozen_and_duplicate_kinds_are_rejected():
    rules = preregister_stopping_rules(StoppingRule(kind="max_steps", threshold=3.0))
    with pytest.raises(dataclasses.FrozenInstanceError):
        rules.rules = ()  # type: ignore[misc]
    with pytest.raises(InvestigationError, match="duplicate"):
        preregister_stopping_rules(StoppingRule(kind="max_steps", threshold=3.0),
                                   StoppingRule(kind="max_steps", threshold=5.0))
    with pytest.raises(InvestigationError, match="at least one"):
        PreregisteredStoppingRules(rules=())


def test_budget_validation_rejects_bad_kinds_and_limits():
    with pytest.raises(InvestigationError, match="compute kind"):
        EvaluationBudget("banana", 10.0, 3)
    with pytest.raises(InvestigationError, match="positive"):
        EvaluationBudget("function_evaluations", 0.0, 3)


def test_unqualified_stage_is_refused_before_any_evaluation():
    approved = approved_plan()
    unqualified = dataclasses.replace(stage("screen", [1.0]), qualified=False)
    with pytest.raises(InvestigationError, match="not qualified"):
        run_investigation(approved, [unqualified, stage("fine", [1.0])])


def test_stage_set_must_match_the_plan():
    with pytest.raises(InvestigationError, match="do not match"):
        run_investigation(approved_plan(), [stage("screen", [1.0])])


# ------------------------------------------------------------------ selection and budget

def test_highest_scoring_affordable_candidate_wins_and_spend_is_booked():
    record = run([5.0, 4.0, 3.0], limit=25.0)
    # 10 per evaluation: two fit in 25, the third estimate does not.
    assert [s.candidate_id for s in record.selections] == ["screen-0", "screen-1"]
    assert record.stop.reason == "budget_exhausted"
    assert record.spent_compute == 20.0
    assert record.incumbent == 4.0
    assert record.selections[0].status == "evaluated"
    assert "highest score" in record.selections[0].rationale


def test_max_evaluations_stops_before_the_next_purchase():
    record = run([5.0, 4.0, 3.0, 2.0], limit=10_000.0, max_evaluations=2)
    assert record.stop.reason == "evaluation_budget_exhausted"
    assert len(record.selections) == 2


def test_wall_budget_stops_before_the_next_purchase():
    record = run([5.0, 4.0, 3.0], limit=10_000.0, max_wall_s=2.0)
    assert record.stop.reason == "wall_budget_exhausted"
    assert record.spent_wall_s == 2.0


def test_overshooting_actual_cost_is_refused():
    def evaluate(_candidate):
        return ExperimentOutcome(value=1.0, cost=cm(11.0), wall_s=0.1)  # estimate was 10, budget 10

    stage_ = CallableStage(name="screen", qualified=True,
                           proposer=lambda _s: (CandidateExperiment(
                               "c0", "screen", (0.0,), "screen", 1.0, cm(10.0)),),
                           evaluator=evaluate)
    with pytest.raises(InvestigationError, match="overshoots"):
        run_investigation(approved_plan(limit=10.0, stage_names=("screen",)), [stage_])


def test_no_candidates_is_a_recorded_stop_not_a_crash():
    record = run_investigation(approved_plan(), [stage("screen", []), stage("fine", [])])
    assert record.stop.reason == "no_candidates"
    assert record.selections == ()


# ------------------------------------------------------------------ preregistered stops

def test_target_reached_fires_on_the_incumbent():
    record = run([5.0, 3.0, 1.0], rules=preregister_stopping_rules(
        StoppingRule(kind="target_reached", target=3.5)))
    assert record.stop.reason == "target_reached"
    assert record.stop.measurements["incumbent"] == 3.0
    assert len(record.selections) == 2


def test_uncertainty_below_threshold_fires_on_the_outcome():
    approved = approved_plan(rules=preregister_stopping_rules(
        StoppingRule(kind="uncertainty_below_threshold", threshold=0.1)))
    record = run_investigation(approved, [stage("screen", [5.0, 4.0], uncertainties=[0.5, 0.05]),
                                          stage("fine", [5.0, 4.0], uncertainties=[0.5, 0.05])])
    assert record.stop.reason == "uncertainty_below_threshold"
    assert len(record.selections) == 2


def test_convergence_fires_after_patience_without_improvement():
    # Both stages propose every step, so proposals consume twice as fast as evaluations.
    record = run([5.0, 4.5, 4.0, 3.5, 3.0, 2.5], rules=preregister_stopping_rules(
        StoppingRule(kind="convergence", tolerance=0.1, patience=2, scale=10.0)))
    # improvements 0.5 each, tolerance*scale = 1.0, never a real improvement -> stalled twice.
    assert record.stop.reason == "converged"
    assert len(record.selections) == 3


def test_max_steps_rule_fires():
    assert run([9.0, 8.0, 7.0, 6.0]).stop.reason == "max_steps_reached"


def test_failures_are_recorded_and_max_consecutive_failures_stops():
    approved = approved_plan(rules=preregister_stopping_rules(
        StoppingRule(kind="max_consecutive_failures", threshold=2.0)))
    record = run_investigation(approved, [stage("screen", [1.0, 1.0], fail_on=(0, 1)),
                                          stage("fine", [1.0, 1.0], fail_on=(0, 1))])
    assert record.stop.reason == "max_consecutive_failures"
    assert [s.status for s in record.selections] == ["failed", "failed"]
    assert all(s.error for s in record.selections)
    assert record.evaluations == 0 and record.failures == 2


def test_a_failure_does_not_end_the_run_when_more_budget_remains():
    approved = approved_plan()
    record = run_investigation(approved, [stage("screen", [5.0, 3.0], fail_on=(0,)),
                                          stage("fine", [5.0, 3.0], fail_on=(0,))])
    assert record.selections[0].status == "failed"
    assert record.selections[1].status == "evaluated"
    assert record.incumbent == 3.0


# ------------------------------------------------------------------ record round-trip

def test_record_round_trips_through_json_and_carries_digests():
    record = run([5.0, 4.0, 3.0], limit=25.0)
    restored = InvestigationRecord.from_dict(json.loads(json.dumps(record.to_dict())))
    assert restored == record
    assert restored.digest() == record.digest()
    assert restored.stop.rules_digest == record.rules.digest()
    assert restored.stop.plan_digest == record.plan_digest
    assert restored.stop.budget_digest == record.budget.digest()
    assert "budget_exhausted" in restored.markdown()
    with pytest.raises(InvestigationError, match="not an"):
        InvestigationRecord.from_dict({"format": "nope"})


def test_step_cap_applies_after_failed_evaluations():
    """max_steps counts failed steps too and outranks the failure cap on the same step."""
    from orbitopt.science.investigation import STOP_MAX_STEPS

    plan = InvestigationPlan(
        name="failing", objective="value",
        budget=EvaluationBudget(compute_kind="function_evaluations", limit=100.0, max_evaluations=10),
        rules=preregister_stopping_rules(StoppingRule(kind="max_steps", threshold=2.0),
                                         StoppingRule(kind="max_consecutive_failures", threshold=2.0)),
        stage_names=("a",))

    def propose(state):
        return [CandidateExperiment(f"c{state.step}", "a", (0.0,), "lo", 1.0,
                                    ComputeMeasure(kind="function_evaluations", magnitude=1.0))]

    def explode(candidate):
        raise RuntimeError("boom")

    record = run_investigation(approve_investigation(plan, "user", "2026-12-21T00:00:00Z"),
                               [CallableStage("a", True, propose, explode)])
    assert record.stop.reason == STOP_MAX_STEPS
    assert len(record.selections) == 2 and record.failures == 2


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), True, 1.5, 0.0])
def test_count_thresholds_reject_non_counts(threshold):
    with pytest.raises(InvestigationError):
        StoppingRule(kind="max_steps", threshold=threshold)
