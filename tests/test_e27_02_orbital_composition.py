"""E27-02: compose orbital optimization on the frozen E27-01 protocol.

Pins the separation the task asks for: search ranks on RQMC draws only,
verification audits every candidate on fresh, seed-disjoint IID draws
with intervals, the nominal baseline is compared on shared draws, and
falsified and inconclusive outcomes are retained in the report.
"""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from orbitopt.uncertainty import (  # noqa: E402
    EvaluationBudget, OrbitalCandidate, OrbitalEvaluation, OrbitalUncertaintyProtocol, Regime, SamplingPlan,
    SearchResult, Stage, UncertaintyError, compose_and_verify, search_candidates, verify_candidates)


def small_protocol() -> OrbitalUncertaintyProtocol:
    """Small frozen budgets so the suite stays fast; seeds still disjoint."""
    return OrbitalUncertaintyProtocol(budget=EvaluationBudget(search_n=16, verification_n=64,
                                                               rqmc_replicates=2, confidence=0.95,
                                                               search_seed=11, verification_seed=22))


def safe_evaluator(xi, design):
    # Objective pulls the design toward the realised drag scale; constraint
    # only binds at drag_scale > 1.5, outside both regimes' support windows.
    return OrbitalEvaluation(objective=(design["delta"] - xi["drag_scale"] * 0.1) ** 2
                             + xi["initial_state_error[0]"] ** 2,
                             residuals={"drag": xi["drag_scale"] - 1.5})


def strict_evaluator(xi, design):
    # Constraint binds at drag_scale > 1.1: rare under nominal, common shifted.
    return OrbitalEvaluation(objective=(design["delta"] - xi["drag_scale"] * 0.1) ** 2,
                             residuals={"drag": xi["drag_scale"] - 1.1})


def candidates():
    return (OrbitalCandidate("nominal-baseline", {"delta": 0.05}, is_nominal_baseline=True),
            OrbitalCandidate("robust", {"delta": 0.10}))


def test_search_uses_only_rqmc_search_plan():
    result = search_candidates(candidates(), safe_evaluator, small_protocol())
    assert result.plan == small_protocol().plan_for(Stage.SEARCH)
    assert result.plan.provenance == "RANDOMIZED_QMC"
    assert {s.candidate for s in result.scores} == {"nominal-baseline", "robust"}  # all retained
    assert all(len(s.replicate_means) == 2 and s.draws == 32 for s in result.scores)
    assert result.selected in {"nominal-baseline", "robust"}


def test_search_selects_feasible_lowest_mean():
    result = search_candidates(candidates(), safe_evaluator, small_protocol())
    scores = {s.candidate: s for s in result.scores}
    assert result.selected == min(scores, key=lambda k: scores[k].mean_objective)


def test_verification_is_iid_seed_disjoint_and_qualified_when_safe():
    search = search_candidates(candidates(), safe_evaluator, small_protocol())
    reports = verify_candidates(candidates(), safe_evaluator, small_protocol(), search_result=search)
    assert len(reports) == 4  # 2 candidates x 2 regimes, none dropped
    assert all(r.plan.provenance == "IID" and r.draws == 64 for r in reports)
    assert all(set(r.plan.seeds()).isdisjoint(search.plan.seeds()) for r in reports)
    assert all(r.verdict == "qualified" and r.violations == 0 for r in reports)
    assert all(r.objective_interval[0] <= r.mean_objective <= r.objective_interval[1] for r in reports)
    assert all(r.violation_probability_upper <= 0.05 for r in reports)


def test_verification_refuses_seed_collision_with_search():
    # A search result whose plan drew under the verification seed (22).
    search = SearchResult(Regime.NOMINAL, SamplingPlan(Stage.SEARCH, "sobol", True, 16, 22),
                          (), "robust", "sha256:test")
    with pytest.raises(UncertaintyError, match="seed-disjoint"):
        verify_candidates(candidates(), safe_evaluator, small_protocol(), search_result=search)


def test_falsified_outcomes_are_retained_with_traces():
    reports = verify_candidates(candidates(), strict_evaluator, small_protocol(),
                                regimes=(Regime.SHIFTED,))
    assert len(reports) == 2
    assert all(r.verdict == "falsified" and r.traces and r.violations > 0 for r in reports)
    assert all(t.candidate == r.candidate and t.regime is Regime.SHIFTED for r in reports for t in r.traces)


def test_inconclusive_when_interval_straddles_target():
    # verification_n=64 with a moderate violation rate: no trace-free pass is
    # forced. Use a constraint that binds on a small tail of nominal draws.
    def tail_evaluator(xi, design):
        return OrbitalEvaluation(objective=0.0, residuals={"drag": xi["drag_scale"] - 1.12})

    reports = verify_candidates(candidates(), tail_evaluator, small_protocol(),
                                regimes=(Regime.NOMINAL,), target_violation_prob=0.001)
    # Upper bound at n=64 cannot clear 0.001, and any violation falsifies.
    assert all(r.verdict in ("falsified", "inconclusive") for r in reports)
    assert all(r.verdict == "inconclusive" or r.traces for r in reports)


def test_rejected_when_claim_contradicted_by_interval():
    claimed = OrbitalCandidate("overclaimed", {"delta": 0.11}, claimed_expected_objective=99.0,
                               claimed_violation_probability=0.9)
    reports = verify_candidates((claimed,), safe_evaluator, small_protocol(), regimes=(Regime.NOMINAL,))
    assert reports[0].verdict == "rejected"
    assert set(reports[0].rejected_claims) == {"claimed_expected_objective", "claimed_violation_probability"}


def test_compose_and_verify_compares_winner_with_nominal_baseline():
    report = compose_and_verify(candidates(), safe_evaluator, small_protocol())
    assert report.protocol_digest == small_protocol().digest()
    assert len(report.verifications) == 4
    assert report.overall_verdict == "qualified"
    assert len(report.comparisons) == 2  # one per regime
    assert all(c.selected == report.search.selected and c.baseline == "nominal-baseline" for c in report.comparisons)
    assert all(c.draws == 64 and c.difference_interval[0] <= c.mean_objective_difference <= c.difference_interval[1]
               for c in report.comparisons)
    doc = report.to_dict()
    assert doc["schema_version"] == "orbitopt-orbital-composition/1"
    assert len(report.digest()) == 64


def test_compose_retains_falsified_winner_verdict():
    report = compose_and_verify(candidates(), strict_evaluator, small_protocol())
    assert report.overall_verdict == "falsified"
    assert {v.candidate for v in report.verifications} == {"nominal-baseline", "robust"}


def test_evaluator_failure_falsifies_not_crashes():
    def flaky(xi, design):
        if xi["drag_scale"] > 1.05:
            raise RuntimeError("boom")
        return OrbitalEvaluation(objective=0.0, residuals={})

    reports = verify_candidates(candidates(), flaky, small_protocol(), regimes=(Regime.SHIFTED,))
    assert all(r.verdict == "falsified" for r in reports)


def test_validation():
    with pytest.raises(UncertaintyError, match="at least one"):
        search_candidates((), safe_evaluator, small_protocol())
    with pytest.raises(UncertaintyError, match="at most one"):
        search_candidates((OrbitalCandidate("a", {}, is_nominal_baseline=True),
                           OrbitalCandidate("b", {}, is_nominal_baseline=True)),
                          safe_evaluator, small_protocol())
    with pytest.raises(UncertaintyError, match="finite"):
        OrbitalEvaluation(objective=float("nan"))
