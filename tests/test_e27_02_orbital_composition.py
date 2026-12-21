"""E27-02: compose orbital optimization on the frozen E27-01 protocol.

Pins the separation the task asks for: search ranks on RQMC draws only,
verification audits every candidate on fresh, seed-disjoint IID draws
with intervals, the nominal baseline is compared on shared draws, and
falsified and inconclusive outcomes are retained in the report.
"""

from __future__ import annotations

import json
import math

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


def test_search_fallback_prefers_lowest_violation_count_over_lowest_objective():
    # Both candidates violate in search: "reckless" violates almost every draw
    # with objective -100, while "cautious" violates rarely with objective +10.
    def evaluator(xi, design):
        return OrbitalEvaluation(
            objective=design["obj"],
            residuals={"limit": xi["drag_scale"] - design["thresh"]},
        )

    cands = (
        OrbitalCandidate("reckless", {"obj": -100.0, "thresh": 0.50}),
        OrbitalCandidate("cautious", {"obj": 10.0, "thresh": 1.07}),
    )
    result = search_candidates(cands, evaluator, small_protocol(), regime=Regime.NOMINAL)
    by_name = {s.candidate: s for s in result.scores}
    assert by_name["reckless"].violations > by_name["cautious"].violations > 0
    assert result.selected == "cautious"


def test_optimistic_claimed_violation_probability_is_rejected_via_two_sided_ci():
    # Under shifted regime, strict_evaluator violates frequently; claiming 0% or 1%
    # violation probability must be caught in rejected_claims (two-sided Clopper-Pearson).
    overconfident = OrbitalCandidate(
        "overconfident", {"delta": 0.10},
        claimed_violation_probability=0.01,
        claim_regime=Regime.SHIFTED,
    )
    reports = verify_candidates((overconfident,), strict_evaluator, small_protocol(), regimes=(Regime.SHIFTED,))
    assert reports[0].verdict == "falsified"
    assert "claimed_violation_probability" in reports[0].rejected_claims


def test_verification_catches_design_tampering_between_search_and_verification():
    p = small_protocol()
    original = candidates()
    search = search_candidates(original, safe_evaluator, p)
    # Swapping a candidate's design after search must be rejected by digest binding.
    tampered = (
        original[0],
        OrbitalCandidate("robust", {"delta": 99.0}),
    )
    with pytest.raises(UncertaintyError, match="design digest"):
        verify_candidates(tampered, safe_evaluator, p, search_result=search)
    # Keeping the same design while attaching a post-search claim is allowed and audited.
    with_claim = (
        original[0],
        OrbitalCandidate("robust", {"delta": 0.10}, claimed_expected_objective=99.0),
    )
    reports = verify_candidates(with_claim, safe_evaluator, p, search_result=search, regimes=(Regime.NOMINAL,))
    robust_report = next(r for r in reports if r.candidate == "robust")
    assert robust_report.verdict == "rejected"
    assert robust_report.design_digest == original[1].design_digest()


def test_verification_refuses_identical_sample_digest_reuse():
    p = small_protocol()
    base_reports = verify_candidates(candidates(), safe_evaluator, p, regimes=(Regime.NOMINAL,))
    verif_digest = base_reports[0].sample_digest
    assert verif_digest.startswith("sha256:")
    # Forge a search result with disjoint seed but the exact same sample digest.
    forged_search = SearchResult(
        Regime.NOMINAL, SamplingPlan(Stage.SEARCH, "sobol", True, 16, 11),
        (), "robust", verif_digest,
    )
    with pytest.raises(UncertaintyError, match="sample digest"):
        verify_candidates(candidates(), safe_evaluator, p, search_result=forged_search, regimes=(Regime.NOMINAL,))


def test_compose_and_verify_single_verification_pass_and_exact_paired_difference():
    p = small_protocol()
    calls = 0

    def counting_evaluator(xi, design):
        nonlocal calls
        calls += 1
        return safe_evaluator(xi, design)

    report = compose_and_verify(candidates(), counting_evaluator, p)
    # 2 candidates * (16 * 2 search draws + 64 * 2 verification regimes) = 2 * (32 + 128) = 320
    expected_calls = len(candidates()) * (p.budget.total_search_draws() + p.budget.verification_n * 2)
    assert calls == expected_calls

    by_key = {(v.candidate, v.regime): v for v in report.verifications}
    for comp in report.comparisons:
        sel = by_key[(comp.selected, comp.regime)]
        base = by_key[(comp.baseline, comp.regime)]
        assert comp.mean_objective_difference == pytest.approx(sel.mean_objective - base.mean_objective, abs=1e-12)
        assert comp.selected_violations == sel.violations
        assert comp.baseline_violations == base.violations


def test_all_failed_and_single_survivor_evaluations_withhold_bogus_ci_and_emit_strict_json():
    p = small_protocol()

    def always_fail(xi, design):
        raise RuntimeError("crash")

    report = compose_and_verify(candidates(), always_fail, p, regimes=(Regime.NOMINAL,))
    assert report.overall_verdict == "falsified"
    for v in report.verifications:
        assert math.isnan(v.mean_objective)
        assert math.isnan(v.objective_interval[0]) and math.isnan(v.objective_interval[1])
    for c in report.comparisons:
        assert math.isnan(c.mean_objective_difference)
        assert math.isnan(c.difference_interval[0]) and math.isnan(c.difference_interval[1])
    # Must serialize as strict RFC 8259 JSON (no NaN/Infinity tokens) and hash cleanly.
    encoded = json.dumps(report.to_dict(), allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded
    assert len(report.digest()) == 64

    # Only 1 draw survives out of 64: must NOT emit a zero-width [x, x] confidence interval,
    # and must NOT falsely reject claimed_expected_objective on censored survivor data.
    seen = {"count": 0}

    def one_survivor(xi, design):
        seen["count"] += 1
        if seen["count"] == 1:
            return OrbitalEvaluation(objective=5.0, residuals={})
        raise RuntimeError("boom")

    cand = OrbitalCandidate("fragile", {"delta": 0.1}, claimed_expected_objective=100.0)
    reports = verify_candidates((cand,), one_survivor, p, regimes=(Regime.NOMINAL,))
    assert reports[0].verdict == "falsified"
    assert reports[0].mean_objective == pytest.approx(5.0)
    assert math.isnan(reports[0].objective_interval[0]) and math.isnan(reports[0].objective_interval[1])
    assert "claimed_expected_objective" not in reports[0].rejected_claims


def test_frozen_mappings_prevent_post_hoc_tampering():
    cand = OrbitalCandidate("immutable", {"delta": 0.1})
    with pytest.raises(TypeError):
        cand.design["delta"] = 99.0  # type: ignore[index]
    ev = OrbitalEvaluation(objective=1.0, residuals={"drag": -0.5})
    with pytest.raises(TypeError):
        ev.residuals["drag"] = 10.0  # type: ignore[index]
    reports = verify_candidates((cand,), strict_evaluator, small_protocol(), regimes=(Regime.SHIFTED,))
    trace = reports[0].traces[0]
    with pytest.raises(TypeError):
        trace.xi["drag_scale"] = 0.0  # type: ignore[index]
    with pytest.raises(TypeError):
        trace.residuals["drag"] = -1.0  # type: ignore[index]


def test_additional_input_validation_and_deterministic_replay():
    p = small_protocol()
    with pytest.raises(UncertaintyError, match="callable"):
        search_candidates(candidates(), None, p)  # type: ignore[arg-type]
    with pytest.raises(UncertaintyError, match="callable"):
        verify_candidates(candidates(), "not-callable", p)  # type: ignore[arg-type]
    with pytest.raises(UncertaintyError, match="non-negative"):
        search_candidates(candidates(), safe_evaluator, p, tolerance=-1e-3)
    with pytest.raises(UncertaintyError, match="non-negative"):
        verify_candidates(candidates(), safe_evaluator, p, tolerance=-1e-3)
    with pytest.raises(UncertaintyError, match="at least one regime"):
        verify_candidates(candidates(), safe_evaluator, p, regimes=())
    with pytest.raises(UncertaintyError, match="duplicate regime"):
        verify_candidates(candidates(), safe_evaluator, p, regimes=(Regime.NOMINAL, Regime.NOMINAL))
    with pytest.raises(UncertaintyError, match="max_traces"):
        verify_candidates(candidates(), safe_evaluator, p, max_traces=True)  # type: ignore[arg-type]
    with pytest.raises(UncertaintyError, match="is_nominal_baseline"):
        OrbitalCandidate("bad-flag", {"delta": 0.1}, is_nominal_baseline="false")  # type: ignore[arg-type]
    with pytest.raises(UncertaintyError, match="mapping"):
        OrbitalCandidate("bad-design", [("delta", 0.1)])  # type: ignore[arg-type]
    with pytest.raises(UncertaintyError, match="mapping"):
        OrbitalEvaluation(objective=1.0, residuals=[("drag", 0.0)])  # type: ignore[arg-type]

    r1 = compose_and_verify(candidates(), safe_evaluator, p)
    r2 = compose_and_verify(candidates(), safe_evaluator, p)
    assert r1.digest() == r2.digest()
    assert r1.search.sample_digest == r2.search.sample_digest
    assert [v.sample_digest for v in r1.verifications] == [v.sample_digest for v in r2.verifications]
