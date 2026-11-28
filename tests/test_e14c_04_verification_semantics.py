"""E14C-04 verification claim semantics: five claims, no single VERIFIED word.

The acceptance negatives are here: agreement between non-convex optimizers must
not reach ``Global Optimality Certified``, and the v3 re-annotation must not
touch the recorded campaign data.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from orbitopt.agent.runtime.model import report_summary
from orbitopt.optimization import (
    Constraint,
    Objective,
    OptimizationProblem,
    OptimizationResult,
    Variable,
    VerificationPolicy,
)
from orbitopt.optimization.verification import (
    AlternateSolverCheck,
    Finding,
    FindingCode,
    Outcome,
    StatusOutcome,
    VerificationClaim,
    VerificationReport,
    claim_from_report,
    claim_from_statuses,
    claims_held,
    result_digest,
    verify_result,
)

REPO = Path(__file__).resolve().parents[1]
ALL = ("solver_converged", "constraints_satisfied", "independently_verified", "optimality_certified")

CONVEX = OptimizationProblem(
    id="worked", variables=(Variable("x", lower=0), Variable("y", lower=0)),
    objectives=(Objective("distance_sq", "x**2 + y**2"),),
    constraints=(Constraint("halfplane", "x + y", ">=", 1),))
NONCONVEX = OptimizationProblem(
    id="rosenbrock", variables=(Variable("x", lower=-5, upper=10), Variable("y", lower=-5, upper=10)),
    objectives=(Objective("f", "100*(y - x**2)**2 + (1 - x)**2"),))


def honest(problem, point, solver="solver.a", **claims):
    ev = problem.evaluate(point)
    return OptimizationResult(problem_digest=problem.digest(), solver_id=solver, termination="converged",
                              x=point, objective_values=ev.objectives, constraint_residuals=ev.residuals, **claims)


def statuses(**outcomes):
    return {name: outcomes.get(name, "not_assessed") for name in ALL}


# ------------------------------------------------------------------ the ladder
def test_every_claim_says_what_it_does_and_does_not_say():
    assert [c.value for c in VerificationClaim] == ["uncertified_best", "feasibility_verified",
                                                    "local_optimality_checked", "independent_agreement",
                                                    "global_optimality_certified"]
    assert VerificationClaim.INDEPENDENT_AGREEMENT.label == "Independent Agreement"
    assert "NOT claimed" in VerificationClaim.INDEPENDENT_AGREEMENT.meaning
    assert VerificationClaim.GLOBAL_OPTIMALITY_CERTIFIED.label == "Global Optimality Certified"


def test_the_ladder_strongest_last_and_infeasible_status_blocks_every_claim():
    held = claims_held(statuses(solver_converged="passed", constraints_satisfied="passed",
                                independently_verified="passed"))
    assert held[-1] is VerificationClaim.INDEPENDENT_AGREEMENT
    assert VerificationClaim.FEASIBILITY_VERIFIED in held
    assert claims_held(statuses(solver_converged="passed", independently_verified="passed",
                                optimality_certified="passed")) == ()  # infeasible: nothing is claimable
    assert claims_held({}) == ()


def test_the_strongest_claim_or_uncertified_best_or_nothing():
    assert claim_from_statuses(statuses(optimality_certified="passed", constraints_satisfied="passed")) \
        is VerificationClaim.GLOBAL_OPTIMALITY_CERTIFIED
    assert claim_from_statuses(statuses(constraints_satisfied="passed", solver_converged="failed")) \
        is VerificationClaim.FEASIBILITY_VERIFIED
    assert claim_from_statuses({}, has_point=True) is VerificationClaim.UNCERTIFIED_BEST
    assert claim_from_statuses({}, has_point=False) is None


# ------------------------------------------------------------------ negatives
def test_agreeing_nonconvex_solvers_never_reach_global_optimality_certified():
    """The acceptance negative: two independent non-convex optimizers converge to the same point.

    That point is ``rosenbrock``'s local minimum at (-2, 4), not its optimum. Both the guard's verdict and
    the claim must stop at Independent Agreement; only ``optimality_certified`` passing can certify more.
    """
    result = honest(NONCONVEX, {"x": -2.0, "y": 4.0}, solver="solver.a")
    pins = dict(problem_digest=NONCONVEX.digest(), result_digest=result_digest(result))
    agree = lambda name, solver_id: AlternateSolverCheck(  # noqa: E731
        id=name, solver_id=solver_id, **pins,
        solver=lambda p, s=solver_id: honest(p, {"x": -2.0, "y": 4.0}, solver=s))
    report = verify_result(NONCONVEX, result, evidence=[agree("alt-b", "solver.b"), agree("alt-c", "solver.c")])
    assert report.statuses["independently_verified"].outcome is Outcome.PASSED
    assert report.statuses["optimality_certified"].outcome is Outcome.NOT_ASSESSED
    assert report.verdict is Outcome.PASSED  # the E14 policy passes: it never asked for a certificate
    assert claim_from_report(report) is VerificationClaim.INDEPENDENT_AGREEMENT
    assert VerificationClaim.GLOBAL_OPTIMALITY_CERTIFIED not in claims_held(
        {k: s.outcome.value for k, s in report.statuses.items()})
    assert report.to_dict()["claim"]["label"] == "Independent Agreement"


def test_only_a_passed_certificate_reaches_the_top_claim():
    report = verify_result(CONVEX, honest(CONVEX, {"x": 0.5, "y": 0.5}),
                           policy=VerificationPolicy(required=ALL))
    assert report.statuses["optimality_certified"].outcome is Outcome.PASSED  # KKT on a convex problem
    assert claim_from_report(report) is VerificationClaim.GLOBAL_OPTIMALITY_CERTIFIED


def test_a_fatal_finding_caps_the_claim_whatever_the_statuses_say():
    passed = {name: StatusOutcome(Outcome.PASSED, "x") for name in ALL}
    report = VerificationReport(Outcome.FAILED, passed, (),
                                (Finding(FindingCode.FORGED_VERIFICATION, "evidence", "self-attested"),))
    assert claim_from_report(report) is VerificationClaim.UNCERTIFIED_BEST
    assert claim_from_report(VerificationReport(
        Outcome.NOT_ASSESSED, {n: StatusOutcome(Outcome.NOT_ASSESSED, "nothing to grade") for n in ALL},
        (), ())) is None


def test_report_dicts_carry_the_claim_and_the_sealed_trace_does_not():
    report = verify_result(CONVEX, honest(CONVEX, {"x": 0.5, "y": 0.5}),
                           policy=VerificationPolicy(required=ALL))
    claim = report.to_dict()["claim"]
    assert claim["claim"] == "global_optimality_certified" and claim["label"] and claim["meaning"]
    # the trace summary keeps its sealed shape: the claim is derived from the statuses it does carry
    summary = report_summary(report)
    assert "claim" not in summary
    assert claim_from_statuses({k: v["outcome"] for k, v in summary["statuses"].items()}) \
        is VerificationClaim.GLOBAL_OPTIMALITY_CERTIFIED


# ------------------------------------------------------------------ surfaces
def test_the_ui_no_longer_summarises_a_run_as_verified():
    from orbitopt.viz.optimize import views

    word = views.RUN_STATUS_TEXT["verified"]
    assert "verified" not in word.lower() and "certified" in word.lower()


def test_run_view_and_report_document_use_the_claim_not_the_word():
    from orbitopt.viz.optimize.views import final_claim, report_document, run_view_from_trace

    result = honest(NONCONVEX, {"x": -2.0, "y": 4.0})
    alt = AlternateSolverCheck(id="alt-b", solver_id="solver.b", problem_digest=NONCONVEX.digest(),
                               result_digest=result_digest(result),
                               solver=lambda p: honest(p, {"x": -2.0, "y": 4.0}, solver="solver.b"))
    report = verify_result(NONCONVEX, result, evidence=[alt]).to_dict()
    trace = {"iterations": [{"index": 1, "kind": "proposed", "status": "accepted", "message": "",
                             "feasible": True, "constraint_violation": 0.0, "objective": 9.0,
                             "improvement": 9.0, "evaluations": 10, "elapsed_s": 0.1, "screen": None,
                             "result": None}],
             "limits": {"max_iterations": 4, "max_evaluations": 100, "max_wall_s": 10.0, "max_tokens": 1000},
             "verifications": [{"attempt": 1, "report": report, "alternates": []}],
             "outcome": {"status": "verified", "stop_reason": "planner_stopped", "best": "iteration-0001",
                         "budget": {}},
             "usage": {"iterations": 1, "evaluations": 10, "tokens": 0}, "fingerprint": None}
    view = run_view_from_trace(trace, objective_name="f", sense="minimize")
    assert view.claim is VerificationClaim.INDEPENDENT_AGREEMENT
    assert view.claim_label == "Independent Agreement"
    assert final_claim(trace) is VerificationClaim.INDEPENDENT_AGREEMENT
    assert report_document(view, problem={}, meta={})["verification_claim"]["label"] == "Independent Agreement"


# ------------------------------------------------------------------ v3 re-annotation
def _reannotate():
    path = REPO / "benchmarks/reannotate_e14_verification_semantics.py"
    spec = importlib.util.spec_from_file_location("reannotate_e14", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reannotation_labels_every_old_verified_row_by_its_evidence():
    mod = _reannotate()
    assert mod.claim_of({"run_status": "verified", "optimality_certified": "passed", "feasible": "True"}) \
        == "global_optimality_certified"
    assert mod.claim_of({"run_status": "verified", "optimality_certified": "not_assessed", "feasible": "True"}) \
        == "independent_agreement"
    assert mod.claim_of({"run_status": "unverified_best", "optimality_certified": "not_assessed",
                         "feasible": "True"}) == "feasibility_verified"
    assert mod.claim_of({"run_status": "", "optimality_certified": "", "feasible": "False"}) == "none"


def test_v3_reannotation_is_derived_from_untouched_data_and_splits_the_old_verified():
    cells = REPO / "benchmarks/results/e14-v3/cells.csv"
    out = REPO / "benchmarks/results/e14-v3/verification_semantics.csv"
    before = cells.read_bytes()
    counts = _reannotate().annotate(cells.parent)
    assert cells.read_bytes() == before  # the recorded campaign data stays exactly as shipped
    assert out.exists()
    assert counts == {"global_optimality_certified": 40, "independent_agreement": 348,
                      "feasibility_verified": 1112, "none": 240}
