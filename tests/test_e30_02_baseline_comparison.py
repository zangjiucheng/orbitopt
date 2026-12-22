"""E30-02: deterministic investigation baselines compared on the E30-01 runner.

Acceptance, behaviourally: every policy runs under the same approved plan,
budget and rules over the same pool and evaluator; the policies genuinely
order the pool differently; yield (incumbent, improvement over first,
yield per compute) and cost (spend, evaluations, failures) are reported
within budget; failed and inconclusive runs are preserved in the report
instead of dropped; two comparisons with a deterministic evaluator agree.
"""

from __future__ import annotations

import json

import pytest

from orbitopt.science import (BaselineComparison, BaselineEntry, EvaluationBudget, ExperimentOutcome,
                              InvestigationError, InvestigationPlan, POLICY_CHEAPEST_FIRST, POLICY_EXPENSIVE_FIRST,
                              POLICY_POOL_ORDER, POLICY_ROUND_ROBIN, approve_investigation, baseline_stages,
                              compare_with_baselines, preregister_stopping_rules)
from orbitopt.science.cost import ComputeMeasure
from orbitopt.science.investigation import StoppingRule


def cm(magnitude: float) -> ComputeMeasure:
    return ComputeMeasure(kind="function_evaluations", magnitude=float(magnitude))


def approved_plan(*, limit: float = 100.0, max_evaluations: int = 10):
    plan = InvestigationPlan(
        name="baseline-demo", objective="value",
        budget=EvaluationBudget(compute_kind="function_evaluations", limit=limit,
                                max_evaluations=max_evaluations),
        rules=preregister_stopping_rules(StoppingRule(kind="max_steps", threshold=10.0)),
        stage_names=("screen", "fine"))
    return approve_investigation(plan, "user", "2026-12-21T00:00:00Z")


def pools() -> dict:
    return {
        "screen": (BaselineEntry("s0", (0.0,), "screen", cm(30.0)),
                   BaselineEntry("s1", (1.0,), "screen", cm(10.0)),
                   BaselineEntry("s2", (2.0,), "screen", cm(10.0))),
        "fine": (BaselineEntry("f0", (10.0,), "fine", cm(20.0)),
                 BaselineEntry("f1", (11.0,), "fine", cm(5.0))),
    }


def evaluate(candidate):
    """Deterministic world: value falls with input, actual cost equals the estimate."""
    return ExperimentOutcome(value=100.0 - 10.0 * candidate.inputs[0],
                             cost=ComputeMeasure(kind=candidate.estimated_cost.kind,
                                                 magnitude=candidate.estimated_cost.magnitude),
                             wall_s=1.0)


def order(result):
    return [selection.candidate_id for selection in result.record.selections]


# ------------------------------------------------------------------ policy orderings

def test_each_policy_orders_the_pool_differently_but_reaches_the_same_incumbent():
    comparison = compare_with_baselines(approved_plan(), pools(), evaluate)
    by_policy = {result.policy: result for result in comparison.results}
    assert order(by_policy[POLICY_POOL_ORDER]) == ["s0", "s1", "s2", "f0", "f1"]
    assert order(by_policy[POLICY_CHEAPEST_FIRST]) == ["f1", "s1", "s2", "f0", "s0"]
    assert order(by_policy[POLICY_EXPENSIVE_FIRST]) == ["s0", "f0", "s1", "s2", "f1"]
    assert order(by_policy[POLICY_ROUND_ROBIN]) == ["s0", "f0", "s1", "f1", "s2"]
    assert all(result.status == "completed" and result.incumbent == -10.0
               for result in comparison.results)
    # All tie on incumbent and total spend, so the policy-name tie-break decides.
    assert comparison.best_policy == POLICY_CHEAPEST_FIRST
    assert comparison.within_budget
    # Every policy ran under the one approved plan and budget.
    assert {result.record.plan_digest for result in comparison.results} == {comparison.plan_digest}


def test_yield_and_cost_within_a_tight_budget():
    comparison = compare_with_baselines(approved_plan(limit=35.0), pools(), evaluate)
    by_policy = {result.policy: result for result in comparison.results}
    pool = by_policy[POLICY_POOL_ORDER]
    # Pool order buys s0 (30), then skips s1/s2/f0 that no longer fit and buys f1 (5)
    # instead of stopping with budget left over.
    assert [s.candidate_id for s in pool.record.selections] == ["s0", "f1"]
    assert pool.incumbent == -10.0 and pool.improvement_over_first == 110.0
    assert pool.evaluations == 2 and pool.spent_compute == 35.0 and pool.stop_reason == "budget_exhausted"
    cheap = by_policy[POLICY_CHEAPEST_FIRST]
    # Cheapest buys f1 first, which happens to be the optimum: best incumbent,
    # but no improvement over its own first evaluation.
    assert cheap.incumbent == -10.0 and cheap.improvement_over_first == 0.0
    assert cheap.evaluations == 3 and cheap.spent_compute == 25.0
    assert cheap.yield_per_compute == pytest.approx(0.0)
    assert cheap.budget_fraction == pytest.approx(25.0 / 35.0)
    assert all(result.within_budget for result in comparison.results)


def test_comparison_is_deterministic():
    first = compare_with_baselines(approved_plan(), pools(), evaluate)
    second = compare_with_baselines(approved_plan(), pools(), evaluate)
    assert first.digest() == second.digest()
    assert first.to_dict() == second.to_dict()


def test_baseline_stages_are_fresh_per_call():
    approved = approved_plan()
    first = baseline_stages(approved, pools(), evaluate, POLICY_POOL_ORDER)
    second = baseline_stages(approved, pools(), evaluate, POLICY_POOL_ORDER)
    assert first[0] is not second[0]
    assert [c.candidate_id for c in first[0].propose(None)] == ["s0"]
    assert [c.candidate_id for c in second[0].propose(None)] == ["s0"]


# ------------------------------------------------------------------ preserved failures

def test_evaluation_failures_are_recorded_and_the_policy_still_completes():
    def flaky(candidate):
        if candidate.candidate_id == "s0":
            raise RuntimeError("screen blew up")
        return evaluate(candidate)

    comparison = compare_with_baselines(approved_plan(), pools(), flaky, policies=(POLICY_POOL_ORDER,))
    result = comparison.results[0]
    assert result.status == "completed"  # later successes rescue the run
    assert result.failures == 1 and result.evaluations == 4
    assert result.record.selections[0].status == "failed"
    assert "screen blew up" in result.record.selections[0].error
    assert result.incumbent == -10.0


def test_a_run_with_no_success_is_inconclusive_not_dropped():
    comparison = compare_with_baselines(approved_plan(), {"screen": (), "fine": ()}, evaluate)
    assert [result.status for result in comparison.results] == ["inconclusive"] * 4
    assert all(result.stop_reason == "no_candidates" and result.incumbent is None
               for result in comparison.results)
    assert comparison.best_policy is None
    assert comparison.within_budget
    assert "inconclusive" in comparison.markdown()


def test_a_raising_run_is_failed_and_other_policies_still_run():
    def overshoot(candidate):
        return ExperimentOutcome(value=1.0, cost=cm(candidate.estimated_cost.magnitude + 1000.0), wall_s=0.1)

    comparison = compare_with_baselines(approved_plan(), pools(), overshoot,
                                        policies=(POLICY_POOL_ORDER, POLICY_CHEAPEST_FIRST))
    assert [result.status for result in comparison.results] == ["failed", "failed"]
    assert all(result.error and "overshoots" in result.error for result in comparison.results)
    assert all(result.record is None for result in comparison.results)
    assert comparison.best_policy is None
    assert "Failed runs" in comparison.markdown() and "pool_order" in comparison.markdown()


def test_all_failing_evaluator_is_inconclusive_with_failures_preserved():
    def always_fail(candidate):
        raise RuntimeError("nope")

    comparison = compare_with_baselines(approved_plan(), pools(), always_fail, policies=(POLICY_ROUND_ROBIN,))
    result = comparison.results[0]
    assert result.status == "inconclusive"
    assert result.failures == 5 and result.evaluations == 0
    assert result.stop_reason == "no_candidates"


# ------------------------------------------------------------------ validation and round-trip

def test_structural_problems_are_refused_before_any_run():
    with pytest.raises(InvestigationError, match="unknown baseline policy"):
        compare_with_baselines(approved_plan(), pools(), evaluate, policies=("random",))
    with pytest.raises(InvestigationError, match="duplicate baseline policies"):
        compare_with_baselines(approved_plan(), pools(), evaluate,
                               policies=(POLICY_POOL_ORDER, POLICY_POOL_ORDER))
    with pytest.raises(InvestigationError, match="do not match the plan"):
        compare_with_baselines(approved_plan(), {"screen": ()}, evaluate)


def test_comparison_round_trips_through_json():
    comparison = compare_with_baselines(approved_plan(limit=35.0), pools(), evaluate)
    restored = BaselineComparison.from_dict(json.loads(json.dumps(comparison.to_dict())))
    assert restored == comparison
    assert restored.digest() == comparison.digest()
    assert restored.results[0].record.digest() == comparison.results[0].record.digest()
    assert "cheapest_first" in restored.markdown()
    with pytest.raises(InvestigationError, match="not a"):
        BaselineComparison.from_dict({"format": "nope"})


@pytest.mark.parametrize("policy", [POLICY_POOL_ORDER, POLICY_CHEAPEST_FIRST, POLICY_EXPENSIVE_FIRST,
                                    POLICY_ROUND_ROBIN])
def test_unaffordable_head_of_order_does_not_end_the_run(policy):
    """A policy whose preferred entry no longer fits buys the next entry that does."""
    pool = {"screen": (BaselineEntry("big", (0.0,), "screen", cm(50.0)),
                       BaselineEntry("mid", (1.0,), "screen", cm(10.0)),
                       BaselineEntry("small", (2.0,), "screen", cm(5.0))),
            "fine": (BaselineEntry("huge", (3.0,), "fine", cm(80.0)),)}
    comparison = compare_with_baselines(approved_plan(limit=25.0), pool, evaluate, policies=(policy,))
    result = comparison.results[0]
    assert result.status == "completed"
    assert sorted(s.candidate_id for s in result.record.selections) == ["mid", "small"]
    assert result.spent_compute == 15.0 and result.stop_reason == "budget_exhausted"
    assert result.within_budget
