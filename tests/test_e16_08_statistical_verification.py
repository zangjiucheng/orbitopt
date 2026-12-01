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
        assert document["format"] == "orbitopt-statistical-verification-1.0"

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
            expected_objective = 4.0

            @property
            def evidence(self):
                return [{"kind": "optimality_certificate", "data": {"gap": 0.0}}]

        candidate_ = candidate_from_result(Foreign())
        assert candidate_.solver_id == "someone-elses-grid-search"
        assert candidate_.claims.expected_objective == 4.0
        assert "optimality_certificate" in candidate_.claims.analytical
        report = verify_solution(loss_wrapper(), candidate_, options=QUICK)
        assert report.status == "qualified"
        assert report.certificates["analytical_certificate"]["status"] == "recorded"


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
