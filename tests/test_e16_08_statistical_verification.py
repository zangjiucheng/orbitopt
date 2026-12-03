"""E16-08: independent statistical verification of uncertainty-aware solutions.

Every verdict here is made against something the solution's producer did not
compute: the verifier draws its own cube, scores the candidate against the
embedded problem through ``evaluate`` alone, and searches the declared sets for
counterexamples. The tests therefore check that a good design is qualified with
intervals that cover the analytically known truth, that an intentionally broken
design is *falsified* (with a trace, not a mood), that an over-optimistic claim
is *rejected* by an independent bound, and that the artifact is strict JSON:
no ``NaN``/``Infinity`` leaves the writer, and the reader refuses them.
"""

from __future__ import annotations

import json
import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from orbitopt.optimization import (  # noqa: E402
    CandidateSolution,
    Constraint,
    Objective,
    OptimizationProblem,
    Parameter,
    SolutionClaims,
    StatisticalOptions,
    Variable,
    candidate_from_result,
    read_verification_artifact,
    verify_solution,
)
from orbitopt.optimization.uncertainty import (  # noqa: E402
    AmbiguitySet,
    Distribution,
    Operator,
    UncertainParameter,
    UncertainProblem,
    UncertaintyModel,
    UncertaintySet,
    validate_uncertain_problem,
)

NORMAL = Distribution("normal", mean=3.0, sd=2.0)
QUICK = StatisticalOptions(n_samples=512, seed=20261201)


def loss_problem(constraints=()) -> OptimizationProblem:
    """``min_x (x - d)**2``: ``E = (x - 3)^2 + 4`` under ``d ~ N(3, 2)``, so at ``x = 3`` the mean is 4."""
    return OptimizationProblem(
        id="e16-08-loss", title="Quadratic loss under uncertain demand",
        variables=(Variable("x", lower=-20.0, upper=40.0, unit="t"),),
        parameters=(Parameter("d", 1.0, "t", "demand"),),
        objectives=(Objective("cost", "(x - d)**2", unit="t**2"),),
        constraints=tuple(constraints),
    )


def loss_wrapper(constraints=(), objective="expectation", constraint_operators=()) -> UncertainProblem:
    wrapper = UncertainProblem(
        loss_problem(constraints),
        UncertaintyModel(parameters=(UncertainParameter("d", NORMAL),),
                         objective_operators=() if objective is None else (Operator("cost", objective),),
                         constraint_operators=tuple(constraint_operators)))
    assert validate_uncertain_problem(wrapper) == []
    return wrapper


def failure_wrapper() -> UncertainProblem:
    """``min_x log(d x)`` with ``d ~ U(1, 5)``: any non-positive design makes the simulator raise."""
    problem = OptimizationProblem(
        id="e16-08-log", title="log of a product",
        variables=(Variable("x", lower=-20.0, upper=40.0, unit="t"),),
        parameters=(Parameter("d", 3.0, "t", ""),),
        objectives=(Objective("cost", "log(d * x)", unit=""),))
    return UncertainProblem(problem, UncertaintyModel(
        parameters=(UncertainParameter("d", Distribution("uniform", lower=1.0, upper=5.0)),),
        objective_operators=(Operator("cost", "expectation"),)))


def candidate(x: float, **claim_fields) -> CandidateSolution:
    return CandidateSolution(x={"x": x}, solver_id="test", claims=SolutionClaims(**claim_fields))


def check(report, check_id: str) -> dict:
    return next(c for c in report.checks if c["id"] == check_id)


class TestQualification:
    def test_good_design_qualified_with_intervals_covering_truth(self):
        report = verify_solution(loss_wrapper(), candidate(3.0, expected_objective=4.0), options=QUICK)
        assert report.status == "qualified"
        certificate = report.certificates["expected_objective"]
        assert certificate["status"] == "ok" and certificate["n"] == 512
        assert certificate["t_interval"][0] <= 4.0 <= certificate["t_interval"][1]
        assert check(report, "claim:expected_objective")["status"] == "ok"
        assert report.sampling["cube_status"] == "ok" and report.sampling["cube_digest"].startswith("sha256:")

    def test_cvar_certificate_computed_when_asked(self):
        report = verify_solution(loss_wrapper(), candidate(3.0),
                                 options=StatisticalOptions(n_samples=512, cvar_alpha=0.9))
        certificate = report.certificates["cvar"]
        assert certificate["status"] == "ok" and certificate["alpha"] == pytest.approx(0.9)
        assert 12.0 < certificate["estimate"] < 24.0, ("CVaR_0.9 of (3 - N(3,2))**2 = 4 E[z^2 | |z| > 1.645] "
                                                     "= 4 (1 + 1.645 phi(1.645)/0.05) ~ 17.6")

    def test_maximised_objective_scored_in_minimisation_sense(self):
        problem = OptimizationProblem(
            id="e16-08-gain", title="uncertain gain",
            variables=(Variable("x", lower=0.0, upper=10.0, unit="t"),),
            parameters=(Parameter("d", 1.0, "t", ""),),
            objectives=(Objective("gain", "d * x", sense="maximize", unit="t**2"),))
        wrapper = UncertainProblem(problem, UncertaintyModel(
            parameters=(UncertainParameter("d", NORMAL),), objective_operators=(Operator("gain", "expectation"),)))
        report = verify_solution(wrapper, CandidateSolution(x={"x": 2.0}, claims=SolutionClaims(
            expected_objective=-6.0)), options=QUICK)
        assert report.status == "qualified", "E[3 x] at x = 2 is 6.0, in minimisation sense -6.0"
        assert report.certificates["expected_objective"]["estimate"] == pytest.approx(-6.0, abs=0.5)


class TestNumericalFalsification:
    def test_hard_constraint_violation_falsifies_with_trace(self):
        constraints = (Constraint("minload", "x", ">=", 4.0, unit="t"),)
        report = verify_solution(loss_wrapper(constraints), candidate(3.0), options=QUICK)
        assert report.status == "falsified"
        assert check(report, "hard:minload")["status"] == "falsified"
        traces = [t for t in report.traces if t.source == "sampled"]
        assert traces, "a falsified report must carry the scenario that falsifies it"
        assert traces[0].xi and traces[0].residuals["minload"] > 1.0

    def test_domain_violation_in_the_design_falsifies(self):
        report = verify_solution(loss_wrapper(), candidate(-25.0), options=QUICK)
        assert report.status == "falsified"
        assert check(report, "candidate:domain")["status"] == "falsified"
        assert report.traces[0].source == "candidate"

    def test_simulator_failure_falsifies(self):
        report = verify_solution(failure_wrapper(), candidate(-1.0), options=QUICK)
        assert report.status == "falsified"
        assert check(report, "failures:evaluation")["status"] == "falsified"
        assert report.sampling["evaluation_failures"] == 512
        assert report.certificates["expected_objective"]["status"] == "not_run"

    def test_overstated_worst_case_claim_is_falsified_by_adversary(self):
        up = self._box_problem()
        report = verify_solution(up, CandidateSolution(x={"x1": 1.0, "x2": 1.0}, claims=SolutionClaims(
            worst_case={"objective/cost": 2.0})), options=QUICK)
        assert report.status == "falsified"
        adversarial = [t for t in report.traces if t.source == "adversarial"]
        assert adversarial and adversarial[0].xi["a1"] == pytest.approx(1.2, abs=1e-6)
        assert adversarial[0].xi["a2"] == pytest.approx(1.2, abs=1e-6)

    def test_correct_worst_case_claim_qualifies(self):
        up = self._box_problem()
        report = verify_solution(up, CandidateSolution(x={"x1": 1.0, "x2": 1.0}, claims=SolutionClaims(
            worst_case={"objective/cost": 4.0})), options=QUICK)
        assert report.status == "qualified"
        assert check(report, "worst_case:objective/cost")["status"] == "ok"
        assert report.certificates["expected_objective"]["status"] == "not_run"

    @staticmethod
    def _box_problem() -> UncertainProblem:
        problem = OptimizationProblem(
            id="e16-08-box", title="robust linear",
            variables=(Variable("x1", lower=0.0, upper=4.0), Variable("x2", lower=0.0, upper=6.0)),
            parameters=(Parameter("a1", 1.0, "", ""), Parameter("a2", 1.0, "", "")),
            objectives=(Objective("cost", "a1 * x1 + a2 * x2"),))
        box = UncertaintySet("box", "interval", ("a1", "a2"), lower=(0.8, 0.8), upper=(1.2, 1.2))
        wrapper = UncertainProblem(problem, UncertaintyModel(
            parameters=(UncertainParameter("a1"), UncertainParameter("a2")), sets=(box,),
            objective_operators=(Operator("cost", "worst_case", set="box"),)))
        assert validate_uncertain_problem(wrapper) == []
        return wrapper


class TestStatisticalRejection:
    def test_chance_constraint_beyond_epsilon_rejects(self):
        constraints = (Constraint("buffer", "d - x", ">=", 0.0, unit="t"),)
        operators = (Operator("buffer", "chance", epsilon=0.01),)
        report = verify_solution(loss_wrapper(constraints, constraint_operators=operators), candidate(2.9),
                                 options=QUICK)
        entry = check(report, "chance:buffer")
        assert entry["status"] == "rejected" and report.status == "rejected"
        assert entry["violation_interval"][0] > 0.01, "P(d < 2.9) ~ 0.48 is nowhere near 1% at n = 512"

    def test_chance_constraint_within_epsilon_passes(self):
        constraints = (Constraint("buffer", "d - x", ">=", 0.0, unit="t"),)
        operators = (Operator("buffer", "chance", epsilon=0.02),)
        report = verify_solution(loss_wrapper(constraints, constraint_operators=operators), candidate(-20.0),
                                 options=QUICK)
        assert check(report, "chance:buffer")["status"] == "ok"
        assert report.status == "qualified"

    def test_over_optimistic_expected_objective_claim_rejected(self):
        report = verify_solution(loss_wrapper(), candidate(3.0, expected_objective=0.0), options=QUICK)
        assert report.status == "rejected"
        assert check(report, "claim:expected_objective")["status"] == "rejected"

    def test_in_sample_optimism_is_a_finding_not_a_verdict(self):
        report = verify_solution(loss_wrapper(), candidate(3.0, expected_objective=4.0, in_sample_objective=0.5),
                                 options=QUICK)
        assert report.status == "qualified"
        codes = {f["code"] for f in report.findings}
        assert "surrogate_overfit" in codes

    def test_claim_not_testable_without_sample_is_not_run(self):
        up = TestNumericalFalsification._box_problem()
        report = verify_solution(up, CandidateSolution(x={"x1": 1.0, "x2": 1.0}, claims=SolutionClaims(
            expected_objective=1.0)), options=QUICK)
        assert check(report, "claim:expected_objective")["status"] == "not_run"


class TestArtifact:
    def test_strict_json_roundtrip(self, tmp_path):
        report = verify_solution(loss_wrapper(), candidate(3.0, expected_objective=4.0), options=QUICK)
        digest = report.write_artifact(tmp_path / "audit.json")
        assert digest.startswith("sha256:") and len(digest) == 71
        document = read_verification_artifact(tmp_path / "audit.json")
        assert document == report.to_dict()
        assert document["format"] == "orbitopt-statistical-verification-1.1"
        assert document["schemaVersion"] == "1.1"

    def test_writer_never_emits_nan_tokens(self):
        report = verify_solution(failure_wrapper(), candidate(-1.0), options=QUICK)
        assert report.traces and not math.isfinite(report.traces[0].violation)
        text = json.dumps(report.to_dict(), allow_nan=False)
        assert "NaN" not in text and "Infinity" not in text

    def test_reader_refuses_nan_token(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text('{"schemaVersion": "1.0", "status": NaN}', encoding="utf-8")
        with pytest.raises(ValueError, match="NaN"):
            read_verification_artifact(path)

    def test_reader_refuses_schema_violations(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text('{"schemaVersion": "1.0", "format": "orbitopt-statistical-verification-1.0",'
                        ' "status": "definitely-great"}', encoding="utf-8")
        with pytest.raises(ValueError, match="statistical-verification-1.0.json"):
            read_verification_artifact(path)

    def test_candidate_from_result_reads_fields_by_name_only(self):
        class Foreign:
            x = {"x": 3.0}
            solver_id = "someone-elses-grid-search"
            termination = "converged"
            expected_objective = 4.0

            @property
            def evidence(self):
                return [{"kind": "optimality_certificate", "data": {"gap": 0.0}}]

        candidate_ = candidate_from_result(Foreign(), loss_wrapper())
        assert candidate_.solver_id == "someone-elses-grid-search"
        assert candidate_.claims.expected_objective == 4.0
        assert "optimality_certificate" in candidate_.claims.analytical
        report = verify_solution(loss_wrapper(), candidate_, options=QUICK)
        assert report.status == "qualified"
        assert report.certificates["analytical_certificate"]["status"] == "recorded"


def robust_box(sense: str = "minimize") -> UncertainProblem:
    """A worst-case cost and a worst-case capacity over one box, solved exactly by the robust counterpart.

    ``a1 * x1 + a2 * x2`` over ``a in [0.8, 1.2]^2`` with ``x >= 1``: the minimiser is ``x = (1, 1)`` and the
    worst cost there is ``2.4`` at ``a = (1.2, 1.2)``. A maximised gain mirrors it: the worst gain is the
    smallest, at ``a = (0.8, 0.8)``.
    """
    problem = OptimizationProblem(
        id="e16-08-robust-box", title="robust linear allocation",
        variables=(Variable("x1", lower=1.0, upper=4.0), Variable("x2", lower=1.0, upper=6.0)),
        parameters=(Parameter("a1", 1.0, "", ""), Parameter("a2", 1.0, "", "")),
        objectives=(Objective("cost", "a1 * x1 + a2 * x2", sense=sense),),
        constraints=(Constraint("cap", "a1 * x1 - x2", "<=", 0.5),))
    box = UncertaintySet("box", "interval", ("a1", "a2"), lower=(0.8, 0.8), upper=(1.2, 1.2))
    wrapper = UncertainProblem(problem, UncertaintyModel(
        parameters=(UncertainParameter("a1"), UncertainParameter("a2")), sets=(box,),
        objective_operators=(Operator("cost", "worst_case", set="box"),),
        constraint_operators=(Operator("cap", "worst_case", set="box"),)))
    assert validate_uncertain_problem(wrapper) == []
    return wrapper


def robust_result(up: UncertainProblem):
    from orbitopt.optimization.robust import RobustCounterpartSolver

    result = RobustCounterpartSolver().solve(up)
    assert result.termination.value == "converged" and result.x
    return result


def with_scenario(result, key: str, xi: dict):
    """The same result with one recorded worst-case scenario replaced, every other byte kept."""
    import dataclasses

    evidence = []
    for item in result.evidence:
        scenarios = dict(item.data.get("scenarios") or {})
        if key in scenarios:
            scenarios[key] = dict(xi)
            item = dataclasses.replace(item, data={**item.data, "scenarios": scenarios})
        evidence.append(item)
    return dataclasses.replace(result, evidence=tuple(evidence))


class TestSolverResultClaims:
    """A solver's result is audited on what it claims: its worst cases, its scenarios and how it stopped.

    Each case injects one lie into an honest robust-counterpart result and checks that the verdict is never
    ``qualified``; the honest result itself is the control that does qualify.
    """

    def test_honest_converged_result_qualifies(self):
        up = robust_box()
        report = verify_solution(up, robust_result(up), options=QUICK)
        assert report.status == "qualified"
        assert check(report, "worst_case:objective/cost")["status"] == "ok"
        assert report.claims["worst_case"], "the result's recorded worst case must reach the audit as a claim"

    def test_honest_maximised_result_qualifies(self):
        up = robust_box("maximize")
        report = verify_solution(up, robust_result(up), options=QUICK)
        assert report.status == "qualified"

    def test_worst_case_claim_below_the_truth_is_falsified(self):
        import dataclasses

        up = robust_box()
        honest = robust_result(up)
        lie = dataclasses.replace(honest, objective_values={"cost": honest.objective_values["cost"] - 100.0})
        report = verify_solution(up, lie, options=QUICK)
        assert report.status == "falsified"
        assert check(report, "worst_case:objective/cost")["status"] == "falsified"

    def test_maximised_worst_case_claim_above_the_truth_is_falsified(self):
        import dataclasses

        up = robust_box("maximize")
        honest = robust_result(up)
        lie = dataclasses.replace(honest, objective_values={"cost": honest.objective_values["cost"] + 100.0})
        assert verify_solution(up, lie, options=QUICK).status == "falsified"

    def test_constraint_slack_overstated_is_falsified(self):
        import dataclasses

        up = robust_box()
        honest = robust_result(up)
        lie = dataclasses.replace(honest, constraint_residuals={"cap": honest.constraint_residuals["cap"] - 100.0})
        report = verify_solution(up, lie, options=QUICK)
        assert report.status == "falsified"
        assert check(report, "worst_case:constraint/cap")["status"] == "falsified"

    def test_result_without_claims_is_not_assessed(self):
        import dataclasses

        up = robust_box()
        bare = dataclasses.replace(robust_result(up), objective_values={}, constraint_residuals={}, evidence=())
        report = verify_solution(up, bare, options=QUICK)
        assert report.status == "not_assessed"
        assert check(report, "worst_case:objective/cost")["status"] == "not_run"

    def test_nominal_value_without_a_scenario_is_not_a_worst_case_claim(self):
        """A deterministic solver's objective value is a nominal reading: graded as no claim, never as a pass."""
        import dataclasses

        up = robust_box()
        nominal = dataclasses.replace(robust_result(up), objective_values={"cost": 2.0}, evidence=())
        assert verify_solution(up, nominal, options=QUICK).status == "not_assessed"

    @pytest.mark.parametrize("termination", ["max_evaluations", "max_iterations", "timeout", "stalled"])
    def test_non_converged_run_with_true_claims_never_qualifies(self, termination):
        import dataclasses

        up = robust_box()
        stopped = dataclasses.replace(robust_result(up), termination=termination, solver_converged=False)
        report = verify_solution(up, stopped, options=QUICK)
        assert report.status not in ("qualified", "not_assessed")
        assert check(report, "run:termination")["status"] == "rejected"

    def test_result_without_a_termination_never_qualifies(self):
        up = robust_box()
        document = robust_result(up).to_dict()
        document.pop("termination")
        assert verify_solution(up, document, options=QUICK).status != "qualified"

    def test_scenario_outside_its_set_is_falsified(self):
        up = robust_box()
        tampered = with_scenario(robust_result(up), "objective/cost", {"a1": 5.0, "a2": 5.0})
        report = verify_solution(up, tampered, options=QUICK)
        assert report.status == "falsified"
        assert any(t.source == "recorded" for t in report.traces)

    def test_scenario_that_does_not_reproduce_the_claim_is_falsified(self):
        up = robust_box()
        tampered = with_scenario(robust_result(up), "objective/cost", {"a1": 0.8, "a2": 0.8})
        report = verify_solution(up, tampered, options=QUICK)
        assert report.status == "falsified"
        assert any(t.source == "recorded" for t in report.traces)

    def test_sealed_dict_form_reads_the_same_claims(self):
        up = robust_box()
        honest = robust_result(up)
        lie = honest.to_dict()
        lie["objective_values"] = {"cost": honest.objective_values["cost"] - 100.0}
        assert verify_solution(up, honest.to_dict(), options=QUICK).status == "qualified"
        assert verify_solution(up, lie, options=QUICK).status == "falsified"

    def test_report_artifact_stays_schema_valid(self, tmp_path):
        up = robust_box()
        tampered = with_scenario(robust_result(up), "objective/cost", {"a1": 5.0, "a2": 5.0})
        report = verify_solution(up, tampered, options=QUICK)
        report.write_artifact(tmp_path / "audit.json")
        assert read_verification_artifact(tmp_path / "audit.json")["status"] == "falsified"


class TestDeterminism:
    def test_two_runs_identical_apart_from_wall_time(self):
        first = verify_solution(loss_wrapper(), candidate(3.0, expected_objective=4.0), options=QUICK).to_dict()
        second = verify_solution(loss_wrapper(), candidate(3.0, expected_objective=4.0), options=QUICK).to_dict()
        assert first.pop("wall_time_s") is not None and second.pop("wall_time_s") is not None
        assert first == second

    def test_different_seeds_draw_different_cubes(self):
        first = verify_solution(loss_wrapper(), candidate(3.0), options=QUICK)
        second = verify_solution(loss_wrapper(), candidate(3.0),
                                 options=StatisticalOptions(n_samples=512, seed=777))
        assert first.sampling["cube_digest"] != second.sampling["cube_digest"]


MOMENT_SET = AmbiguitySet("m", "moment", ("d",), mean=(3.0,), mean_radius=0.5)
TIGHT_SET = AmbiguitySet("m", "moment", ("d",), mean=(3.0,), mean_radius=1.0)
EMP3 = Distribution("empirical", samples=(2.0, 3.0, 4.0))
BALL_SET = AmbiguitySet("b", "wasserstein", ("d",), reference=(EMP3,), radius=0.3)
TV_SET = AmbiguitySet("b", "total-variation", ("d",), reference=(EMP3,), radius=0.2)


def covered_wrapper(objective=(), constraints=(), constraint_operators=(), ambiguity=()):
    """The quadratic-loss wrapper driven by explicit operator and ambiguity-set declarations."""
    problem = loss_problem(constraints)
    wrapper = UncertainProblem(
        problem, UncertaintyModel(parameters=(UncertainParameter("d", NORMAL),),
                                  ambiguity_sets=tuple(ambiguity),
                                  objective_operators=tuple(objective),
                                  constraint_operators=tuple(constraint_operators)))
    assert validate_uncertain_problem(wrapper) == []
    return wrapper


class TestRiskOperatorCoverage:
    """Every operator the E16 IR allows has an explicit independent routine, and the absence of one fails loud.

    Each declared item earns a ``coverage:`` check naming the routine that
    audits it; deleting a routine from the verifier's table must turn the
    audit red with an ``operator_unverified`` finding, never a quiet nominal
    substitution.
    """

    def test_expectation_and_chance_are_both_named_covered(self):
        report = verify_solution(
            covered_wrapper(objective=(Operator("cost", "expectation"),),
                            constraints=(Constraint("buffer", "d - x", ">=", 0.0, unit="t"),),
                            constraint_operators=(Operator("buffer", "chance", epsilon=0.02),)),
            candidate(-20.0), options=QUICK)
        assert check(report, "coverage:objective/cost")["status"] == "ok"
        assert check(report, "coverage:constraint/buffer")["status"] == "ok"
        assert report.status == "qualified"
        assert not [f for f in report.findings if f["code"] == "operator_unverified"]

    def test_identity_objective_is_covered_by_the_nominal_evaluation(self):
        problem = OptimizationProblem(
            id="e16-08-identity", title="nominal cost, uncertain buffer",
            variables=(Variable("x", lower=-20.0, upper=40.0, unit="t"),),
            parameters=(Parameter("d", 1.0, "t", ""),),
            objectives=(Objective("cost", "x**2", unit="t**2"),),
            constraints=(Constraint("buffer", "d - x", ">=", 0.0, unit="t"),))
        wrapper = UncertainProblem(problem, UncertaintyModel(
            parameters=(UncertainParameter("d", NORMAL),),
            objective_operators=(Operator("cost", "identity"),),
            constraint_operators=(Operator("buffer", "chance", epsilon=0.02),)))
        assert validate_uncertain_problem(wrapper) == []
        report = verify_solution(wrapper, candidate(-20.0), options=QUICK)
        assert check(report, "coverage:objective/cost")["status"] == "ok"
        assert report.status == "qualified"

    def test_worst_case_items_are_named_covered(self):
        up = robust_box()
        report = verify_solution(up, robust_result(up), options=QUICK)
        assert check(report, "coverage:objective/cost")["status"] == "ok"
        assert check(report, "coverage:constraint/cap")["status"] == "ok"

    def test_gate_rejects_a_solution_whose_operator_lost_its_handler(self, monkeypatch):
        from orbitopt.optimization import statistical_verification

        monkeypatch.delitem(statistical_verification._INDEPENDENT_ROUTINES, "cvar")
        report = verify_solution(
            covered_wrapper(objective=(Operator("cost", "cvar", alpha=0.9),)),
            candidate(3.0, cvar=11.0), options=QUICK)
        assert report.status == "rejected"
        assert check(report, "coverage:objective/cost")["status"] == "rejected"
        assert any(f["code"] == "operator_unverified" for f in report.findings)

    def test_gate_recovers_when_the_handler_is_present_again(self):
        report = verify_solution(
            covered_wrapper(objective=(Operator("cost", "cvar", alpha=0.9),)),
            candidate(3.0), options=QUICK)
        assert check(report, "coverage:objective/cost")["status"] == "ok"


class TestMeanVarianceAudit:
    """A mean-variance run is audited on its own statistic, and a claim below the plain mean is a lie."""

    MV = covered_wrapper(objective=(Operator("cost", "mean_variance", risk_aversion=0.1),))

    def test_honest_mean_variance_claim_qualifies_with_a_bootstrap_interval(self):
        report = verify_solution(self.MV, candidate(3.0, expected_objective=4.0, in_sample_objective=7.2),
                                 options=QUICK)
        assert report.status == "qualified"
        assert check(report, "mean_variance:objective")["status"] == "ok"
        lo, hi = report.certificates["mean_variance"]["bootstrap_interval"]
        assert lo < 7.2 < hi, "truth MV = 4 + 0.1 * 32 = 7.2 must sit inside the 95% interval"

    def test_mean_variance_claim_below_the_plain_expectation_is_rejected(self):
        report = verify_solution(self.MV, candidate(3.0, expected_objective=4.0, in_sample_objective=1.0),
                                 options=QUICK)
        assert report.status == "rejected"
        assert check(report, "claim:in_sample_objective")["status"] == "rejected"

    def test_plain_expectation_objective_keeps_optimism_a_finding_not_a_verdict(self):
        report = verify_solution(loss_wrapper(), candidate(3.0, expected_objective=4.0,
                                                           in_sample_objective=0.5), options=QUICK)
        assert report.status == "qualified"
        assert check(report, "claim:in_sample_objective")["status"] == "ok"


class TestCvarAndVarAudit:
    """CVaR on a constraint and VaR as a claim get their own independent numbers."""

    BUFFER = covered_wrapper(objective=(Operator("cost", "expectation"),),
                             constraints=(Constraint("buffer", "d - x", ">=", 0.0, unit="t"),),
                             constraint_operators=(Operator("buffer", "cvar", alpha=0.9),))

    def test_cvar_constraint_holds_when_the_margin_tail_stays_negative(self):
        report = verify_solution(self.BUFFER, candidate(-20.0), options=QUICK)
        assert check(report, "cvar:constraint:buffer")["status"] == "ok"
        assert report.status == "qualified"

    def test_cvar_constraint_rejects_a_margin_tail_above_one_allowance(self):
        report = verify_solution(self.BUFFER, candidate(2.9), options=QUICK)
        assert check(report, "cvar:constraint:buffer")["status"] == "rejected"
        assert report.status == "rejected"

    def test_value_at_risk_claim_is_tested_against_its_bootstrap_interval(self):
        up = covered_wrapper(objective=(Operator("cost", "cvar", alpha=0.9),))
        free = verify_solution(up, candidate(3.0), options=QUICK)
        truth = free.certificates["cvar"]["value_at_risk"]
        honest = verify_solution(up, candidate(3.0, value_at_risk=truth), options=QUICK)
        assert check(honest, "claim:value_at_risk")["status"] == "ok"
        liar = verify_solution(up, candidate(3.0, value_at_risk=50.0), options=QUICK)
        assert check(liar, "claim:value_at_risk")["status"] == "rejected"
        assert liar.status == "rejected"

    def test_value_at_risk_claim_without_a_certificate_is_not_run(self):
        report = verify_solution(loss_wrapper(), candidate(3.0, value_at_risk=5.0), options=QUICK)
        assert check(report, "claim:value_at_risk")["status"] == "not_run"


class TestDistributionallyRobustAudit:
    """The DRO audit attacks the claim with laws it constructs inside the declared set, never the nominal."""

    def test_moment_claim_above_the_constructed_bound_is_measured_not_certified(self):
        up = covered_wrapper(objective=(Operator("cost", "dro_expectation", ambiguity="m"),),
                             ambiguity=(MOMENT_SET,))
        report = verify_solution(up, candidate(3.0, dro={"objective/cost": 5.0}), options=QUICK)
        assert report.status == "inconclusive", "no constructed law bounds a DRO value from above (E16C-02)"
        assert check(report, "dro:objective/cost")["status"] == "ok"
        assert any(g["code"] == "operator_not_gradeable" for g in report.contract["gaps"])
        certificate = report.certificates["dro:objective/cost"]
        assert certificate["laws_constructed"] >= 3
        assert 3.0 < certificate["lower_bound"] < 5.0, "every constructed law must bound the truth 4+0 from below"

    def test_moment_claim_below_a_constructed_member_law_is_falsified(self):
        up = covered_wrapper(objective=(Operator("cost", "dro_expectation", ambiguity="m"),),
                             ambiguity=(MOMENT_SET,))
        report = verify_solution(up, candidate(3.0, dro={"objective/cost": 3.0}), options=QUICK)
        assert report.status == "falsified"
        assert check(report, "dro:objective/cost")["status"] == "falsified"
        assert any(t.source == "adversarial" and "d" in t.xi for t in report.traces)

    def test_moment_constraint_falsified_when_a_set_member_violates_in_expectation(self):
        up = covered_wrapper(objective=(Operator("cost", "expectation"),),
                             constraints=(Constraint("buffer", "d - x", ">=", 0.0, unit="t"),),
                             constraint_operators=(Operator("buffer", "dro_expectation", ambiguity="m"),),
                             ambiguity=(TIGHT_SET,))
        report = verify_solution(up, candidate(4.0), options=QUICK)
        assert check(report, "dro:constraint/buffer")["status"] == "falsified"
        assert report.status == "falsified"
        safe = verify_solution(up, candidate(-20.0), options=QUICK)
        assert check(safe, "dro:constraint/buffer")["status"] == "ok"
        assert safe.status == "inconclusive", "no constructed law bounds the constraint from above (E16C-02)"
        assert any(g["code"] == "operator_not_gradeable" for g in safe.contract["gaps"])

    def test_wasserstein_ball_is_audited_exactly_on_the_reference_grid(self):
        up = covered_wrapper(objective=(Operator("cost", "dro_expectation", ambiguity="b"),),
                             ambiguity=(BALL_SET,))
        honest = verify_solution(up, candidate(3.0, dro={"objective/cost": 5.0}), options=QUICK)
        certificate = honest.certificates["dro:objective/cost"]
        assert honest.status == "inconclusive", "the ball is bounded from below only, so a pass is inadmissible"
        assert any(g["code"] == "operator_not_gradeable" for g in honest.contract["gaps"])
        assert certificate["laws_constructed"] == 3, "reference law plus one transport per direction"
        assert certificate["lower_bound"] == pytest.approx(0.7566666666666, abs=1e-9), \
            "the E of (3 - d)^2 at atoms {1.7, 2.7, 3.7} is (1.69 + 0.09 + 0.49) / 3"
        liar = verify_solution(up, candidate(3.0, dro={"objective/cost": 0.7}), options=QUICK)
        assert liar.status == "falsified"

    def test_total_variation_ball_uses_the_closed_form_worst_move(self):
        up = covered_wrapper(objective=(Operator("cost", "dro_expectation", ambiguity="b"),),
                             ambiguity=(TV_SET,))
        honest = verify_solution(up, candidate(3.0, dro={"objective/cost": 5.0}), options=QUICK)
        certificate = honest.certificates["dro:objective/cost"]
        assert honest.status == "inconclusive", "the ball is bounded from below only, so a pass is inadmissible"
        assert any(g["code"] == "operator_not_gradeable" for g in honest.contract["gaps"])
        assert certificate["worst_law"] == "total-variation move to the best atom"
        assert certificate["lower_bound"] == pytest.approx(2.0 / 3.0 + 0.2 * 1.0, abs=1e-9), \
            "E_ref 2/3 plus the TV budget times the value range 1 - 0"
        liar = verify_solution(up, candidate(3.0, dro={"objective/cost": 0.5}), options=QUICK)
        assert liar.status == "falsified"

    def test_moment_set_too_tight_to_place_a_law_is_reported_not_run(self):
        up = covered_wrapper(objective=(Operator("cost", "dro_expectation", ambiguity="m"),),
                             ambiguity=(AmbiguitySet("m", "moment", ("d",), mean=(3.0,), mean_radius=1e-9),))
        report = verify_solution(up, candidate(3.0, dro={"objective/cost": 5.0}), options=QUICK)
        entry = check(report, "dro:objective/cost")
        assert entry["status"] == "not_run"
        assert report.status == "not_assessed" or entry["status"] == "not_run"

    def test_dro_report_with_claims_stays_schema_valid(self, tmp_path):
        up = covered_wrapper(objective=(Operator("cost", "dro_expectation", ambiguity="m"),),
                             ambiguity=(MOMENT_SET,))
        report = verify_solution(up, candidate(3.0, dro={"objective/cost": 5.0}), options=QUICK)
        report.write_artifact(tmp_path / "audit.json")
        document = read_verification_artifact(tmp_path / "audit.json")
        assert document["status"] == "inconclusive", "a measured DRO value cannot carry a pass (E16C-02)"
        assert document["claims_recorded"]["dro"] == {"objective/cost": 5.0}


class TestDroSolverResultAudit:
    """A real DRO run is audited on its own evidence: item worst values feed ``dro`` claims, never ``worst_case``."""

    DRO_UP = covered_wrapper(objective=(Operator("cost", "dro_expectation", ambiguity="m"),),
                             ambiguity=(AmbiguitySet("m", "moment", ("d",), mean=(3.0,), mean_radius=0.2),))

    def _honest(self):
        from orbitopt.optimization.dro import solve_dro

        result = solve_dro(self.DRO_UP, seed=11, options={"validation_samples": 16384})
        assert result.termination.value == "converged" and result.x
        return result

    def test_solver_evidence_items_arrive_as_dro_claims(self):
        claims = candidate_from_result(self._honest(), self.DRO_UP).claims
        assert set(claims.dro) == {"objective/cost"}
        assert not claims.worst_case, "a bound over an ambiguity set is not a worst-case-over-a-set claim"
        assert 12.0 < claims.dro["objective/cost"] < 16.0, ("a mean-only ball lets the LP lean on the far tail: "
                                                            "sup E (3 - d)^2 is far above 4, and 13.88 is the "
                                                            "solver's certified worst over the normal's atoms")

    def test_honest_solver_result_is_measured_not_certified(self):
        report = verify_solution(self.DRO_UP, self._honest(), options=QUICK)
        assert report.status == "inconclusive", "the solver's own bound certifies, this audit only measures it"
        assert any(g["code"] == "operator_not_gradeable" for g in report.contract["gaps"])
        assert check(report, "dro:objective/cost")["status"] == "ok"

    def test_dropped_dro_claim_falsifies_the_solver_result(self):
        import dataclasses

        candidate = candidate_from_result(self._honest(), self.DRO_UP)
        liar = dataclasses.replace(candidate,
                                   claims=dataclasses.replace(candidate.claims, dro={"objective/cost": 3.0}))
        report = verify_solution(self.DRO_UP, liar, options=QUICK)
        assert report.status == "falsified"


def _chance_report(epsilon: float, options: StatisticalOptions | None = None):
    constraints = (Constraint("buffer", "d - x", ">=", 0.0, unit="t"),)
    operators = (Operator("buffer", "chance", epsilon=epsilon),)
    return verify_solution(loss_wrapper(constraints, constraint_operators=operators), candidate(-20.0),
                           options=options or QUICK)


def _cp_one_sided_lower(k: int, n: int, confidence: float) -> float:
    from orbitopt.optimization.statistical_verification import _cp_one_sided

    return _cp_one_sided(k, n, confidence)[0]


def _cp_one_sided_upper(k: int, n: int, confidence: float) -> float:
    from orbitopt.optimization.statistical_verification import _cp_one_sided

    return _cp_one_sided(k, n, confidence)[1]


def _cp_one_sided_lower_vector(k, n: int, confidence: float):
    import numpy as np
    from scipy.stats import beta

    alpha = 1.0 - confidence
    lower = np.zeros(k.shape, dtype=float)
    interior = (k > 0) & (k < n)
    lower[interior] = beta.ppf(alpha, k[interior], n - k[interior] + 1)
    lower[k == n] = alpha ** (1.0 / n)
    return lower


def _cp_one_sided_upper_vector(k, n: int, confidence: float):
    import numpy as np
    from scipy.stats import beta

    upper = np.ones(k.shape, dtype=float)
    interior = (k > 0) & (k < n)
    upper[interior] = beta.ppf(confidence, k[interior] + 1, n - k[interior])
    upper[k == 0] = 1.0 - (1.0 - confidence) ** (1.0 / n)
    return upper


class TestProbabilityCertificates:
    def test_feasibility_certificate_reports_empirical_and_one_sided_fields(self):
        report = verify_solution(loss_wrapper(), candidate(3.0, expected_objective=4.0), options=QUICK)
        certificate = report.certificates["feasibility_probability"]
        check = next(c for c in report.checks if c["id"] == "feasibility")

        assert certificate["status"] == "ok" and certificate["scope"] == "joint_all_constraints"
        assert certificate["empirical_rate"] == pytest.approx(1.0) and certificate["estimate"] == pytest.approx(1.0)
        assert certificate["certified_lower_bound"] == pytest.approx(0.05 ** (1.0 / 512.0), rel=1e-12)
        assert certificate["violating_draws"] == 0
        assert certificate["violation_upper_bound"] == pytest.approx(1.0 - 0.05 ** (1.0 / 512.0), rel=1e-12)
        assert certificate["confidence_level"] == certificate["confidence"] == 0.95
        assert certificate["sample_size"] == certificate["n"] == 512
        assert check["certified_lower_bound"] == certificate["certified_lower_bound"]
        assert check["confidence_level"] == 0.95 and check["sample_size"] == 512

    def test_zero_count_one_sided_bounds_are_the_exact_binomial_boundary(self):
        lower, upper = _cp_one_sided_upper(0, 512, 0.95), _cp_one_sided_lower(512, 512, 0.95)
        assert _cp_one_sided_lower(0, 512, 0.95) == 0.0
        assert _cp_one_sided_upper(512, 512, 0.95) == 1.0
        assert lower == pytest.approx(1.0 - 0.05 ** (1.0 / 512.0), rel=1e-12)
        assert upper == pytest.approx(0.05 ** (1.0 / 512.0), rel=1e-12)

    def test_chance_certificate_uses_one_sided_upper_bound_for_ok(self):
        epsilon = 0.02
        report = _chance_report(epsilon)
        certificate = report.certificates["chance:buffer"]
        entry = check(report, "chance:buffer")

        assert certificate["status"] == entry["status"] == "ok"
        assert certificate["empirical_rate"] == 0.0 and certificate["violating_draws"] == 0
        assert certificate["certified_violation_upper_bound"] == pytest.approx(
            1.0 - 0.05 ** (1.0 / 512.0), rel=1e-12)
        assert certificate["certified_violation_upper_bound"] <= epsilon
        assert certificate["one_sided_violation_interval"] == [0.0,
            certificate["certified_violation_upper_bound"]]
        assert certificate["certified_satisfaction_lower_bound"] == pytest.approx(
            1.0 - certificate["certified_violation_upper_bound"])
        assert certificate["confidence_level"] == certificate["confidence"] == 0.95
        assert certificate["sample_size"] == certificate["n"] == 512
        assert entry["violation_interval"] == [0.0, certificate["certified_violation_upper_bound"]]
        assert entry["violation_probability_interval"][0] == 0.0
        assert entry["violation_probability_interval"][1] >= certificate["certified_violation_upper_bound"]

    def test_chance_zero_violations_below_exact_upper_bound_is_inconclusive_not_certified(self):
        report = _chance_report(0.001)
        entry = check(report, "chance:buffer")
        certificate = report.certificates["chance:buffer"]

        assert entry["status"] == "inconclusive"
        assert certificate["empirical_rate"] == 0.0
        assert certificate["certified_violation_upper_bound"] > 0.001
        assert certificate["certified_violation_lower_bound"] == 0.0

    def test_joint_certificate_reports_direct_and_bonferroni_bounds(self):
        constraints = (Constraint("lower", "x", ">=", 2.0, unit="t"),
                       Constraint("upper", "x", "<=", 4.0, unit="t"))
        report = verify_solution(loss_wrapper(constraints), candidate(3.0), options=QUICK)
        feasibility = report.certificates["feasibility_probability"]
        bonferroni = feasibility["bonferroni"]

        assert bonferroni["status"] == "ok" and bonferroni["constraints"] == 2
        assert bonferroni["confidence_level"] == bonferroni["confidence"] == 0.95
        assert bonferroni["individual_confidence_level"] == pytest.approx(0.975)
        assert len(bonferroni["individual"]) == 2
        assert all(row["empirical_rate"] == 0.0 and row["sample_size"] == 512 and row["n"] == 512
                   for row in bonferroni["individual"].values())
        assert sum(bonferroni["individual_certified_violation_upper_bounds"].values()) == pytest.approx(
            bonferroni["certified_joint_violation_upper_bound"])
        assert bonferroni["certified_joint_satisfaction_lower_bound"] < feasibility["certified_lower_bound"]

    @pytest.mark.parametrize("epsilon", [0.01, 0.05, 0.1])
    @pytest.mark.parametrize("n", [512, 1024, 4096])
    def test_feasibility_one_sided_coverage_meets_nominal_confidence(self, epsilon: float, n: int):
        import numpy as np

        confidence, trials = 0.95, 4000
        true_feasibility = 1.0 - epsilon
        rng = np.random.default_rng(20261202 + int(epsilon * 1000) * 100 + n)
        successes = rng.binomial(n, true_feasibility, trials)
        lower = _cp_one_sided_lower_vector(successes, n, confidence)
        coverage = float((lower <= true_feasibility + 1e-15).mean())
        assert coverage >= confidence

    @pytest.mark.parametrize("epsilon", [0.01, 0.05, 0.1])
    @pytest.mark.parametrize("n", [512, 2048])
    def test_bonferroni_joint_coverage_meets_nominal_confidence(self, epsilon: float, n: int):
        import numpy as np

        confidence, alpha, trials = 0.95, 0.05, 4000
        individual_confidence = 1.0 - alpha / 2.0
        p = epsilon / 2.0
        true_joint_satisfaction = (1.0 - p) ** 2
        rng = np.random.default_rng(3000 + int(epsilon * 1000) * 10 + n)
        upper = (_cp_one_sided_upper_vector(rng.binomial(n, p, trials), n, individual_confidence)
                 + _cp_one_sided_upper_vector(rng.binomial(n, p, trials), n, individual_confidence))
        lower = 1.0 - np.minimum(1.0, upper)
        coverage = float((lower <= true_joint_satisfaction + 1e-15).mean())
        assert coverage >= confidence
