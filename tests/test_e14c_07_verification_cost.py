"""E14C-07 verification-cost reduction: per-class policy, accounting and equal-validation control."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import e14_common as C  # noqa: E402


def _problem_for_metadata():
    from orbitopt.optimization import Objective, OptimizationProblem, Variable
    meta = {C.E14_VERIFICATION_METADATA_KEY: {
        "verification_share": 0.25,
        "evidence": {"method": "reference", "values": [0.0], "tolerance": 1e-8,
                     "source": "test source", "producer": "test"},
    }}
    return OptimizationProblem(id="test-cqp", variables=(Variable("x", lower=-1.0, upper=1.0),),
                               objectives=(Objective("f", "(x - 0.0)**2"),), metadata=meta)


def test_verification_strategies_are_class_specific():
    import e14_common as C
    assert C.verification_strategy_for(C.P.by_id("lp-wyndor-d2"))["name"] == "kkt_certificate"
    assert C.verification_strategy_for(C.P.by_id("cqp-worked-d2"))["name"] == "kkt_certificate"
    assert C.verification_strategy_for(C.P.by_id("knapsack-p02-n5"))["name"] == "enumeration_certificate"
    assert C.verification_strategy_for(C.P.by_id("rosenbrock-d2"))["name"] == "analytical_solution"
    assert C.verification_strategy_for(C.P.by_id("mo-schaffer-d1"))["name"] == "constraints_satisfied"


def test_verification_ir_metadata_selects_share_and_evidence():
    import e14_common as C
    ir = C.instance_ir_for_verification(C.P.by_id("cqp-worked-d2"))
    meta = ir.metadata[C.E14_VERIFICATION_METADATA_KEY]
    assert meta["name"] == "kkt_certificate"
    assert 0.0 <= float(meta["verification_share"]) <= 1.0
    assert meta["evidence"]["method"] == "none"


def test_runtime_verification_share_and_evidence_are_metadata_driven():
    from orbitopt.agent.runtime import loop as runtime
    from orbitopt.optimization import OptimizationResult

    problem = _problem_for_metadata()
    meta = problem.metadata[C.E14_VERIFICATION_METADATA_KEY]
    assert runtime._verification_share(meta) == 0.25
    result = OptimizationResult(problem_digest=problem.digest(), solver_id="test", termination="converged",
                                x=(0.0,), objective_values=(0.0,), constraint_residuals=())
    evidence = runtime._evidence_from_metadata(problem, result, problem.digest(), "result-digest")
    assert len(evidence) == 1
    assert evidence[0].value == 0.0
    assert evidence[0].source == "test source"


def test_counted_optimization_evaluate_counts_verification_evaluations():
    from orbitopt.optimization import Objective, OptimizationProblem, Variable

    problem = OptimizationProblem(id="counted", variables=(Variable("x", lower=-1.0, upper=1.0),),
                                  objectives=(Objective("f", "x**2"),))
    with C.counted_optimization_evaluate() as counter:
        problem.evaluate({"x": 0.5})
        problem.evaluate({"x": 0.25})
    assert counter[0] == 2


def test_b_verify_row_separates_solver_and_verification_cost():
    import e14_common as C
    solver_selection = importlib.import_module("bench_e14_solver_selection")
    row = solver_selection.run_cell_b_verify(C.P.by_id("cqp-worked-d2"), 0)
    assert row["verification_strategy"] == "kkt_certificate"
    assert row["verification_reserve"] > 0
    assert row["verification_evaluations"] > 0
    assert row["n_evaluations"] >= row["verification_evaluations"]
    assert row["within_budget"]


def test_verification_cost_analysis_includes_equal_validation_and_prior_comparison(monkeypatch):
    import e14_analysis as AN

    def row(arm, evals, verification_evals, wall=1.0):
        return {
            "arm_id": arm, "problem_class": "convex_qp", "instance_id": "x", "family": "convex_quadratic",
            "seed": 0, "status": "success", "success": True, "n_evaluations": evals,
            "verification_strategy": "kkt_certificate", "verification_share": 0.1,
            "verification_reserve": 10, "verification_evaluations": verification_evals,
            "verification_wall_s": 0.01, "wall_clock_s": wall,
        }

    monkeypatch.setattr(AN, "_prior_campaign_verification_stats", lambda name: {
        "E-rule/convex_qp": {"cells": 10, "instances": 1, "success": 10,
                             "median_total_evaluations": 1000, "median_wall_clock_s": 10.0},
    } if name == "e14-v2" else None)
    cost = AN.verification_cost([row("E-rule", 200, 20), row("B-verify", 180, 18)])

    assert cost["by_arm_class"]["E-rule/convex_qp"]["median_verification_evaluations"] == 20
    assert cost["by_arm_class"]["B-verify/convex_qp"]["median_total_evaluations"] == 180
    assert cost["equal_validation"]["overall"]["pairs"] == 1
    prior = cost["prior_comparison"]["campaigns"]
    assert prior["e14-v2"]["E-rule"]["convex_qp"]["prior"]["median_total_evaluations"] == 1000
    assert prior["e14-v2"]["E-rule"]["convex_qp"]["current"]["median_total_evaluations"] == 200
    assert "e14-v3" not in prior
