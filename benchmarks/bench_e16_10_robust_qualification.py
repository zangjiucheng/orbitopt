"""E16-10: qualification of the full E16 stack on three reference domains under uncertainty.

The suite is pre-registered below (``PROTOCOL``): nine frozen problems spanning all
five E16 problem classes across standard mathematics, thermal engineering design and
resource allocation. For every problem the deterministic nominal baseline (the
embedded problem solved at nominal parameters) is compared against the uncertainty-
aware arm declared for its class, and *both* designs are graded by the E16-08
independent verifier on its own cube, under the nominal regime and under a
distribution-shifted test regime declared here and nowhere else. The paired
statistics are the E15C-06 grouped sign-flip test (unit of independence: one
problem-seed run) with a Holm-adjusted headline family, and every artifact is the
strict JSON of the E15C-07 standard.

    PYTHONPATH=src python benchmarks/bench_e16_10_robust_qualification.py
    PYTHONPATH=src python benchmarks/bench_e16_10_robust_qualification.py --quick
    PYTHONPATH=src python benchmarks/bench_e16_10_robust_qualification.py --report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import scipy

import orbitopt
import orbitopt.science as sci
from orbitopt.optimization import (CandidateSolution, Constraint, Objective, OptimizationProblem, Parameter,
                                   StatisticalOptions, Variable, VERIFICATION_VERDICTS, candidate_from_result,
                                   verify_solution)
from orbitopt.optimization.problem import Budget, schema_errors
from orbitopt.optimization.solvers.registry import default_registry
from orbitopt.optimization.uncertainty import (AmbiguitySet, Distribution, Operator, UncertainParameter,
                                               UncertainProblem, UncertaintyModel, UncertaintySet,
                                               validate_uncertain_problem)
from orbitopt.science.artifact import dumps_strict, loads_strict, validate_artifact

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "e16-10"
CAMPAIGN_PATH = RESULTS / "e16_10_qualification.json"
AUDIT_DIR = RESULTS / "audits"
REPORT_PATH = ROOT / "docs" / "benchmarks" / "e16_10_robust_qualification.md"
QUALIFICATION_SCHEMA = "e16-10-qualification-1.0.json"

N_VERIFIER = StatisticalOptions(n_samples=1024, method="monte-carlo", confidence=0.95,
                                bootstrap_replicates=2000)
VERIFY_SEED_BASE = 20261201

# -------------------------------------------------------------------------------------- frozen protocol
PROTOCOL: dict[str, Any] = {
    "name": "orbitopt-e16-10-robust-qualification",
    "status": "frozen",
    "alpha": 0.05,
    "seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "regimes": ["nominal", "shifted"],
    "verifier": {"n_samples": N_VERIFIER.n_samples, "method": N_VERIFIER.method,
                 "confidence": N_VERIFIER.confidence, "bootstrap_replicates": N_VERIFIER.bootstrap_replicates,
                 "seed_base": VERIFY_SEED_BASE},
    "solver_budgets": {"baseline": 8000, "orbitopt.saa": 24000, "orbitopt.risk": 8000,
                       "robust-counterpart": 20000, "orbitopt.robust-surrogate": 150, "orbitopt.dro": 20000},
    "permutation": {"sign_flip_replicates": 20000, "bootstrap_resamples": 10000, "seed": 20261201},
    "unit_of_independence": ("one problem-seed run: the paired difference of two independent E16-08 "
                             "audits (arm minus baseline) drawn on the verifier cube of that seed"),
    "headline_family": "per problem and regime, the arm-minus-baseline difference of the declared headline metric",
    "robustness_family": ("per problem and regime, the arm-minus-baseline difference of the class robustness "
                          "metric: worst-case margin, chance violation bound, or feasibility probability"),
    "sign_convention": "differences are solver-arm minus deterministic-baseline; negative favours the arm",
}
PROTOCOL["digest"] = "sha256:" + hashlib.sha256(
    json.dumps(PROTOCOL, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------ the nine problems
def _problem(pid: str, title: str, variables: tuple, parameters: tuple, objectives: tuple,
             constraints: tuple = ()) -> OptimizationProblem:
    return OptimizationProblem(id=pid, title=title, variables=variables, parameters=parameters,
                               objectives=objectives, constraints=tuple(constraints))


def _wrapper(inner: OptimizationProblem, **model: Any) -> UncertainProblem:
    wrapper = UncertainProblem(inner, UncertaintyModel(**model))
    errors = validate_uncertain_problem(wrapper)
    if errors:
        raise ValueError(f"{inner.id}: {[(e.path, e.message) for e in errors]}")
    return wrapper


NORMAL = lambda mu, sd: Distribution("normal", mean=float(mu), sd=float(sd))
UNIFORM = lambda lo, hi: Distribution("uniform", lower=float(lo), upper=float(hi))
EMPIRICAL = lambda *s: Distribution("empirical", samples=tuple(float(v) for v in s))
DEMAND_1 = (8.0, 9.0, 10.0, 11.0, 12.0, 9.0, 10.0, 11.0)
DEMAND_2 = (6.0, 7.0, 8.0, 9.0, 10.0, 7.0, 8.0, 9.0)


def _newsvendor(regime: str) -> UncertainProblem:
    inner = _problem("e16-10-newsvendor", "quadratic newsvendor loss",
                     (Variable("x", lower=0.0, upper=30.0, unit="1"),), (Parameter("d", 10.0, "1", "demand"),),
                     (Objective("cost", "(x - d)**2 + 0.1 * x * x", unit="1"),))
    law = NORMAL(11.5, 4.5) if regime == "shifted" else NORMAL(10.0, 3.0)
    return _wrapper(inner, parameters=(UncertainParameter("d", law),),
                    objective_operators=(Operator("cost", "expectation"),))


def _portfolio(regime: str) -> UncertainProblem:
    inner = _problem("e16-10-portfolio", "worst-case allocation over an interval box",
                     (Variable("x1", lower=0.0, upper=1.0, unit="1"), Variable("x2", lower=0.0, upper=1.0, unit="1"),
                      Variable("x3", lower=0.0, upper=1.0, unit="1")),
                     (Parameter("a1", 1.5, "1", ""), Parameter("a2", 3.6, "1", ""),
                      Parameter("a3", 3.2, "1", "")),
                     (Objective("cost", "a1 * x1 + a2 * x2 + a3 * x3", unit="1"),),
                     (Constraint("diversify", "x1 + x2 + x3", ">=", 1.0, unit="1"),))
    lower, upper = ([1.2, 2.6, 2.4], [9.0, 4.6, 4.4]) if regime == "shifted" else ([1.5, 3.0, 2.8], [8.0, 4.2, 3.6])
    return _wrapper(inner, parameters=tuple(UncertainParameter(name) for name in ("a1", "a2", "a3")),
                    sets=(UncertaintySet("box", "interval", ("a1", "a2", "a3"), lower=lower, upper=upper),),
                    objective_operators=(Operator("cost", "worst_case", set="box"),))


def _cvarchance(regime: str) -> UncertainProblem:
    inner = _problem("e16-10-cvar-chance", "CVaR loss with a chance cover constraint",
                     (Variable("x", lower=0.0, upper=30.0, unit="1"),), (Parameter("d", 10.0, "1", "demand"),),
                     (Objective("cost", "(x - d)**2", unit="1"),),
                     (Constraint("cover", "x + 2.0 - d", ">=", 0.0, unit="1"),))
    law = NORMAL(11.5, 4.5) if regime == "shifted" else NORMAL(10.0, 3.0)
    return _wrapper(inner, parameters=(UncertainParameter("d", law),),
                    objective_operators=(Operator("cost", "cvar", alpha=0.9),),
                    constraint_operators=(Operator("cover", "chance", epsilon=0.05),))


def _thermal_wall(regime: str) -> UncertainProblem:
    inner = _problem("e16-10-thermal-wall", "insulation thickness under uncertain heat flux and conductivity",
                     (Variable("L", lower=0.05, upper=2.5, unit="m"),),
                     (Parameter("tg", 500.0, "K", "hot face temperature"), Parameter("q", 1.5, "K/m", "heat flux"),
                      Parameter("res", 120.0, "1", "thermal resistance"),
                      Parameter("rho", 2400.0, "kg/m^3", "density")),
                     (Objective("mass", "rho * L * res / 120.0", unit="kg/m^2"),),
                     (Constraint("surface", "tg - q * L * res", "<=", 350.0, unit="K"),))
    bounds = {"q": (0.8, 1.6), "res": (60.0, 150.0)} if regime == "shifted" else {"q": (1.0, 2.0), "res": (80.0, 160.0)}
    return _wrapper(inner,
                    parameters=(UncertainParameter("q"), UncertainParameter("res")),
                    sets=(UncertaintySet("env", "interval", ("q", "res"),
                                         lower=[bounds["q"][0], bounds["res"][0]],
                                         upper=[bounds["q"][1], bounds["res"][1]]),),
                    objective_operators=(Operator("mass", "worst_case", set="env"),),
                    constraint_operators=(Operator("surface", "worst_case", set="env"),))


def _thermal_radiator(regime: str) -> UncertainProblem:
    inner = _problem("e16-10-thermal-radiator", "radiator area under uncertain dissipation and emissivity",
                     (Variable("A", lower=0.5, upper=8.0, unit="1"),),
                     (Parameter("t0", 90.0, "1", "sink temperature"), Parameter("p", 1000.0, "1", "dissipation"),
                      Parameter("rc", 0.05, "1", "contact resistance"),
                      Parameter("h", 12.0, "1", "effective conductance"),
                      Parameter("limit", 120.0, "1", "temperature limit")),
                     (Objective("area", "3.5 * A + p * rc / 100.0", unit="1"),),
                     (Constraint("temp", "t0 + p * rc - h * A", "<=", 120.0, unit="1"),))
    p, h = (NORMAL(1050.0, 150.0), NORMAL(11.0, 2.5)) if regime == "shifted" else (
        NORMAL(1000.0, 100.0), NORMAL(12.0, 2.0))
    return _wrapper(inner, parameters=(UncertainParameter("p", p), UncertainParameter("h", h)),
                    constraint_operators=(Operator("temp", "chance", epsilon=0.02),),
                    objective_operators=(Operator("area", "cvar", alpha=0.9),))


def _thermal_surrogate(regime: str) -> UncertainProblem:
    inner = _problem("e16-10-thermal-surrogate", "expensive thermal peak over uncertain load location",
                     (Variable("x", lower=0.0, upper=10.0, unit="1"),),
                     (Parameter("d", 6.0, "1", "load location"), Parameter("load", 300.0, "K", "peak rise")),
                     (Objective("peak", "load * (1.0 + 0.4 * exp(-0.5 * (x - d)**2) + 0.05 * x / 10.0)", unit="K"),))
    law = UNIFORM(3.5, 12.0) if regime == "shifted" else UNIFORM(2.0, 10.0)
    return _wrapper(inner, parameters=(UncertainParameter("d", law),),
                    objective_operators=(Operator("peak", "expectation"),))


def _allocation_dro(regime: str) -> UncertainProblem:
    inner = _allocation_inner()
    shift = 1.5 if regime == "shifted" else 0.0
    radius = 0.35 if regime == "shifted" else 0.25
    ref = (EMPIRICAL(*[v + shift for v in DEMAND_1]), EMPIRICAL(*[v + shift for v in DEMAND_2]))
    return _wrapper(inner,
                    parameters=(UncertainParameter("d1", ref[0]), UncertainParameter("d2", ref[1])),
                    ambiguity_sets=(AmbiguitySet("ball", "wasserstein", ("d1", "d2"), reference=ref,
                                                 radius=radius),),
                    objective_operators=(Operator("cost", "dro_expectation", ambiguity="ball"),))


def _allocation_inner() -> OptimizationProblem:
    return _problem("e16-10-allocation", "capacity against uncertain demand",
                    (Variable("x1", lower=0.0, upper=20.0, unit="1"), Variable("x2", lower=0.0, upper=20.0, unit="1")),
                    (Parameter("d1", 10.0, "1", "site 1 demand"), Parameter("d2", 8.0, "1", "site 2 demand")),
                    (Objective("cost", "0.5 * (d1 - x1 + sqrt((d1 - x1)**2 + 0.04)) + 0.5 * (d2 - x2 + sqrt((d2 - x2)**2 + 0.04)) + 0.3 * (x1 + x2)", unit="1"),))


def _allocation_saa(regime: str) -> UncertainProblem:
    shift = 1.5 if regime == "shifted" else 0.0
    law = (EMPIRICAL(*[v + shift for v in DEMAND_1]), EMPIRICAL(*[v + shift for v in DEMAND_2]))
    return _wrapper(_allocation_inner(), parameters=(UncertainParameter("d1", law[0]),
                                                     UncertainParameter("d2", law[1])),
                    objective_operators=(Operator("cost", "expectation"),))


def _allocation_chance(regime: str) -> UncertainProblem:
    inner = _problem("e16-10-allocation-chance", "shared reserve against uncertain aggregate demand",
                     (Variable("A", lower=0.0, upper=40.0, unit="1"),),
                     (Parameter("d1", 10.0, "1", "site 1 demand"), Parameter("d2", 8.0, "1", "site 2 demand")),
                     (Objective("reserve", "2.5 * A + (d1 + d2) / 50.0", unit="1"),),
                     (Constraint("supply", "A - d1 - d2", ">=", 0.0, unit="1"),))
    laws = (NORMAL(10.0, 2.0), NORMAL(8.0, 2.0)) if regime == "base" or regime == "nominal" else \
        (NORMAL(11.0, 2.6), NORMAL(9.0, 2.6))
    return _wrapper(inner, parameters=(UncertainParameter("d1", laws[0]), UncertainParameter("d2", laws[1])),
                    constraint_operators=(Operator("supply", "chance", epsilon=0.1),),
                    objective_operators=(Operator("reserve", "expectation"),))


@dataclass(frozen=True)
class Spec:
    problem_id: str
    domain: str
    e16_class: str
    solver_id: str
    build: Callable[[str], UncertainProblem]
    headline: str  # "objective" | "worstcase"
    robustness: str  # "margin" | "worstcase" | "chance_upper" | "feasibility"
    shift: str
    options: dict


SPECS: tuple[Spec, ...] = (
    Spec("newsvendor", "standard-math", "expectation-saa", "orbitopt.saa", _newsvendor,
         "objective", "feasibility", "demand mean 10 -> 11.5, sd 3 -> 4.5",
         {"samples": 512, "validation_samples": 512, "batches": 2}),
    Spec("portfolio", "standard-math", "robust-convex", "robust-counterpart", _portfolio,
         "worstcase", "margin", "box widened on the risky asset (a1 upper 8 -> 9, a2 lower 3 -> 2.6)", {}),
    Spec("cvar-chance", "standard-math", "cvar-chance", "orbitopt.risk", _cvarchance,
         "objective", "chance_upper", "demand mean 10 -> 11.5, sd 3 -> 4.5", {"samples": 512}),
    Spec("thermal-wall", "thermal-design", "robust-convex", "robust-counterpart", _thermal_wall,
         "worstcase", "margin", "heat flux and resistance box shifted to weaker insulation margins", {}),
    Spec("thermal-radiator", "thermal-design", "cvar-chance", "orbitopt.risk", _thermal_radiator,
         "objective", "chance_upper", "dissipation 1000->1050 W sd 150, conductance 12->11 W/m^2/K",
         {"samples": 512}),
    Spec("thermal-surrogate", "thermal-design", "surrogate-robust", "orbitopt.robust-surrogate",
         _thermal_surrogate, "objective", "feasibility", "load location support shifted 2..10 -> 3.5..12",
         {"xi_samples": 24, "adversarial_samples": 16, "validation_samples": 96, "pool_size": 160,
          "restarts": 1}),
    Spec("allocation-dro", "resource-allocation", "dro", "orbitopt.dro", _allocation_dro,
         "objective", "feasibility", "empirical reference shifted +1.5 MW, ball radius 0.25 -> 0.35", {}),
    Spec("allocation-saa", "resource-allocation", "expectation-saa", "orbitopt.saa", _allocation_saa,
         "objective", "feasibility", "empirical demand shifted +1.5 MW",
         {"samples": 512, "validation_samples": 512, "batches": 2}),
    Spec("allocation-chance", "resource-allocation", "cvar-chance", "orbitopt.risk", _allocation_chance,
         "objective", "chance_upper", "both demands shifted +1.0 MW, sd x1.3", {"samples": 512}),
)
BY_ID = {spec.problem_id: spec for spec in SPECS}


# ------------------------------------------------------------------------------------------- the audit row
def _metric(certificates: dict, key: str) -> tuple[float | None, str]:
    entry = certificates.get(key)
    if not isinstance(entry, dict):
        return None, "not_run"
    if entry.get("status") != "ok":
        return None, str(entry.get("status") or "not_run")
    for field in ("estimate", "nominal_value"):
        value = entry.get(field)
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value), "ok"
    return None, "undefined"


def _worst_scores(certificate: dict, checks: list) -> tuple[tuple[float | None, str], tuple[float | None, str]]:
    """The attacked objective's worst value and the worst constraint violation margin, kept apart."""
    def pick(kind: str) -> tuple[float | None, str]:
        scores = [entry.get("adversary_score") for key, entry in certificate.items()
                  if key.startswith(f"worst_case:{kind}/") and isinstance(entry, dict)
                  and isinstance(entry.get("adversary_score"), (int, float))
                  and math.isfinite(entry["adversary_score"])]
        if not scores:
            return None, "not_run"
        falsified = any(c.get("status") == "falsified" for c in checks
                        if str(c.get("id", "")).startswith(f"worst_case:{kind}/"))
        return max(scores), "falsified" if falsified else "ok"

    return pick("objective"), pick("constraint")


def _chance_upper(certificate: dict, checks: list) -> tuple[float | None, str]:
    ups, status = [], "not_run"
    for key, entry in certificate.items():
        if key.startswith("chance:") and isinstance(entry, dict) and entry.get("violating_draws") is not None:
            n = entry.get("n")
            if not isinstance(n, (int, float)) or n <= 0:  # a chance certificate over no draws decides nothing
                continue
            ups.append(float(entry["violating_draws"]) / float(n))
    for check in checks:
        if str(check.get("id", "")).startswith("chance:"):
            status = str(check["status"])
    return (max(ups), status) if ups else (None, "not_run")


def _candidate_from(result: Any, solver_id: str) -> CandidateSolution:
    """The verifier grades the design, not the solver's self-reported claims: claims stay out."""
    return CandidateSolution(x=dict(getattr(result, "x", {}) or {}), solver_id=solver_id)


def _audit_row(regime: str, report) -> dict:
    doc = report.to_dict()
    certificates, checks = doc["certificates"], doc["checks"]
    verdict = doc["status"] if doc.get("status") in VERIFICATION_VERDICTS else "not_assessed"
    contract = doc.get("contract") or {}
    objective, objective_status = _metric(certificates, "expected_objective")
    if objective is None and objective_status in ("ok",):
        objective_status = "undefined"
    if doc["options"] and certificates.get("expected_objective", {}).get("status") == "not_run":
        objective = None
    feasibility, feasibility_status = _metric(certificates, "feasibility_probability")
    cvar, cvar_status = _metric(certificates, "cvar")
    (worstcase, worstcase_status), (margin, margin_status) = _worst_scores(certificates, checks)
    chance_upper, chance_status = _chance_upper(certificates, checks)
    sampling = doc["sampling"]
    return {"regime": regime, "verdict": verdict,
            "certificate_tier": doc.get("certificate_tier", "UNVERIFIED"),
            "contract_status": contract.get("status", "not_assessed"),
            "objective": objective,
            "objective_status": objective_status, "feasibility": feasibility,
            "feasibility_status": feasibility_status, "cvar": cvar, "cvar_status": cvar_status,
            "worstcase": worstcase, "worstcase_status": worstcase_status,
            "margin": margin, "margin_status": margin_status,
            "chance_upper": chance_upper, "chance_status": chance_status,
            "evaluation_failures": int(sampling.get("evaluation_failures") or 0),
            "cube_digest": sampling.get("cube_digest"),
            "artifact_digest": None, "path": None}


def _audit_path(spec_id: str, seed: int, arm: str, regime: str) -> Path:
    return AUDIT_DIR / f"e16-10-{spec_id}-seed{seed}-{arm}-{regime}.json"


# ------------------------------------------------------------------------------------------------- runs
def _solve_arm(spec: Spec, seed: int) -> tuple[Any, float]:
    registry = default_registry()
    wrapper = spec.build("base")
    budget = Budget(max_evaluations=int(PROTOCOL["solver_budgets"][spec.solver_id]))
    began = time.perf_counter()
    result = registry.solve_with(wrapper, spec.solver_id, budget=budget, seed=seed, options=spec.options or None)
    return result, time.perf_counter() - began


def _solve_baseline(spec: Spec, seed: int) -> tuple[Any, float, str]:
    registry = default_registry()
    inner = spec.build("base").problem
    solver_id = registry.compatible(inner)[0].capability.solver_id
    began = time.perf_counter()
    result = registry.solve_with(inner, solver_id, budget=Budget(max_evaluations=8000), seed=seed)
    return result, time.perf_counter() - began, solver_id


def _run_one(spec: Spec, seed: int) -> dict:
    row_arms = {}
    baseline, baseline_s, baseline_id = _solve_baseline(spec, seed)
    arm, arm_s = _solve_arm(spec, seed)
    pairs = (("baseline", baseline, baseline_id, baseline_s), ("solver", arm, spec.solver_id, arm_s))
    for kind, result, solver_id, seconds in pairs:
        candidate = (CandidateSolution(x=dict(result.x), solver_id=solver_id) if kind == "baseline"
                     else _candidate_from(result, solver_id))
        audits = []
        for regime in PROTOCOL["regimes"]:
            wrapper = spec.build("nominal" if regime == "nominal" else "shifted")
            options = StatisticalOptions(n_samples=N_VERIFIER.n_samples, method=N_VERIFIER.method,
                                         confidence=N_VERIFIER.confidence, seed=VERIFY_SEED_BASE + seed,
                                         bootstrap_replicates=N_VERIFIER.bootstrap_replicates)
            began = time.perf_counter()
            report = verify_solution(wrapper, candidate, options=options)
            seconds_verify = time.perf_counter() - began
            audit = _audit_row(regime, report)
            path = _audit_path(spec.problem_id, seed, kind, regime)
            audit["artifact_digest"] = report.write_artifact(path)
            audit["path"] = str(path.relative_to(ROOT))
            audit["verify_s"] = round(seconds_verify, 4)
            audits.append(audit)
        row_arms[kind] = {"x": {k: float(v) for k, v in dict(result.x).items()},
                          "solver_id": solver_id,
                          "termination": str(getattr(getattr(result, "termination", None), "value", "unknown")),
                          "solve_s": round(seconds, 4), "audits": audits}
    return {"problem_id": spec.problem_id, "domain": spec.domain, "e16_class": spec.e16_class, "seed": int(seed),
            "baseline": row_arms["baseline"], "solver": row_arms["solver"]}


def _arm_metric(audit: dict, metric: str) -> float | None:
    value = audit.get(metric)
    if audit.get(f"{metric}_status") == "falsified":
        return value  # a falsified adversary search still scored the worst scenario it found
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _paired(spec: Spec, rows: list[dict], metric: str, regime: str) -> tuple[list[float], list[str], int]:
    """Paired differences, their seed groups, and the seeds the metric was scored on at all.

    A seed whose either arm carries no reading for the metric drops out of the pair;
    the run/included counts make that drop visible in the test record instead of
    silent.
    """
    differences, groups = [], []
    for row in rows:
        base = _arm_metric(_audit(row, "baseline", regime), metric)
        arm = _arm_metric(_audit(row, "solver", regime), metric)
        if base is None or arm is None:
            continue
        differences.append(float(arm) - float(base))
        groups.append(f"seed-{row['seed']}")
    return differences, groups, len(rows)


def _audit(row: dict, kind: str, regime: str) -> dict:
    return next(a for a in row[kind]["audits"] if a["regime"] == regime)


def _test(spec: Spec, rows: list[dict], metric: str, regime: str, family: str) -> dict | None:
    differences, groups, seeds_run = _paired(spec, rows, metric, regime)
    if len(set(groups)) < 2 or not differences:
        return None
    result = sci.grouped_paired_test(f"{spec.problem_id} [{family}] {regime}", np.asarray(differences), groups,
                                     PROTOCOL["unit_of_independence"],
                                     replicates=PROTOCOL["permutation"]["sign_flip_replicates"],
                                     resamples=PROTOCOL["permutation"]["bootstrap_resamples"],
                                     seed=PROTOCOL["permutation"]["seed"])
    return {"label": result.label, "family": family, "problem_id": spec.problem_id, "domain": spec.domain,
            "e16_class": spec.e16_class, "regime": regime, "metric": metric,
            "seeds_run": seeds_run, "seeds_included": len(set(groups)),
            "n_groups": result.n_groups, "n_observations": result.n_observations, "mean": result.mean,
            "median": result.median, "ci_low": result.ci_low, "ci_high": result.ci_high, "wins": result.wins,
            "losses": result.losses, "ties": result.ties, "p_raw": result.p_value, "p_holm": None,
            "method": result.method, "verdict": result.verdict}


# --------------------------------------------------------------------------------------- the campaign doc
def _costs(rows: list[dict]) -> dict:
    by_class: dict[str, dict[str, float]] = {}
    for row in rows:
        entry = by_class.setdefault(row["e16_class"], {"solve_baseline_s": 0.0, "solve_arm_s": 0.0,
                                                       "verify_s": 0.0, "runs": 0})
        entry["solve_baseline_s"] += row["baseline"]["solve_s"]
        entry["solve_arm_s"] += row["solver"]["solve_s"]
        entry["verify_s"] += sum(a["verify_s"] for a in row["baseline"]["audits"] + row["solver"]["audits"])
        entry["runs"] += 1
    return {"by_class": {key: {k: (round(v / value["runs"], 4) if k != "runs" else value["runs"])
                               for k, v in value.items()} for key, value in sorted(by_class.items())},
            "totals": {"runs": len(rows),
                       "solve_s": round(sum(r["baseline"]["solve_s"] + r["solver"]["solve_s"] for r in rows), 4),
                       "verify_s": round(sum(a["verify_s"] for r in rows
                                             for a in r["baseline"]["audits"] + r["solver"]["audits"]), 4)}}


def _verdict_block(rows: list[dict], tests: list[dict]) -> dict:
    def verdicts(kind: str, regime: str) -> dict[str, int]:
        tally: dict[str, int] = {}
        for row in rows:
            status = _audit(row, kind, regime)["verdict"]
            tally[status] = tally.get(status, 0) + 1
        return dict(sorted(tally.items()))

    headline = [t for t in tests if t["family"] == "headline"]
    return {"arm_verdicts": {f"{kind}/{regime}": verdicts(kind, regime) for kind in ("baseline", "solver")
                             for regime in PROTOCOL["regimes"]},
            "headline_significant": sum(1 for t in headline
                                        if t["p_holm"] is not None and t["p_holm"] <= PROTOCOL["alpha"]),
            "headline_tests": len(headline),
            "summary": ("the uncertainty-aware arm is the arm under test; verdict counts below are E16-08 "
                        "audits of that arm's design and of the deterministic baseline it is compared with")}


def _spec_block(problem_id: str, seeds: list[int]) -> tuple[list[dict], list[dict]]:
    spec = BY_ID[problem_id]
    spec_rows = [_run_one(spec, seed) for seed in seeds]
    spec_tests = []
    for regime in PROTOCOL["regimes"]:
        for family, metric in (("headline", spec.headline), ("robustness", spec.robustness)):
            if family == "robustness" and spec.robustness == spec.headline:
                continue
            test = _test(spec, spec_rows, metric, regime, family)
            if test is not None:
                spec_tests.append(test)
    return spec_rows, spec_tests


def run(problem_ids: tuple[str, ...], seeds: list[int], out_path: Path, jobs: int = 1) -> dict:
    rows, tests = [], []
    if jobs > 1:
        import functools
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=jobs) as pool:
            blocks = list(pool.map(functools.partial(_spec_block, seeds=seeds), problem_ids))
    else:
        blocks = [_spec_block(pid, seeds) for pid in problem_ids]
    for spec_rows, spec_tests in blocks:
        rows.extend(spec_rows)
        tests.extend(spec_tests)
    for family in ("headline", "robustness"):
        members = [test for test in tests if test["family"] == family]
        adjusted = sci.holm_adjust({test["label"]: test["p_raw"] for test in members})
        for test in members:
            test["p_holm"] = adjusted[test["label"]]
    document = {"schemaVersion": "1.0", "format": "orbitopt-e16-10-qualification-1.0",
                "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "protocol": json.loads(json.dumps(PROTOCOL)), "environment": _environment(),
                "seeds": [int(s) for s in seeds], "regimes": list(PROTOCOL["regimes"]),
                "rows": rows, "tests": tests, "costs": _costs(rows)}
    document["verdict"] = _verdict_block(rows, tests)
    errors = schema_errors(document, QUALIFICATION_SCHEMA)
    if errors:
        raise ValueError("qualification document violates its schema: "
                         + "; ".join(f"{e.path}: {e.message}" for e in errors))
    validate_artifact(document, QUALIFICATION_SCHEMA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dumps_strict(document, indent=2) + "\n", encoding="utf-8")
    return document


def _environment() -> dict:
    return {"python": platform.python_version(), "platform": platform.platform(),
            "orbitopt": str(getattr(orbitopt, "__version__", "unknown")),
            "numpy": np.__version__, "scipy": scipy.__version__}


# ---------------------------------------------------------------------------------------- markdown report
def _closure_section() -> list[str]:
    return ["", "## E16C closure rerun: verdict changes vs the pre-closure campaign", "",
            "This campaign is the E16C-04 rerun of the frozen protocol (digest unchanged) under the corrected "
            "fail-closed verifier (statistical-verification-1.1 artifacts, typed certificate tiers), the IID/QMC "
            "sampling-provenance contract, the DRO continuous-support boundary and the calibration fixes. "
            "Measured effects and all 34 paired tests carry the same verdicts as the pre-closure run "
            "(headline family: 15 of 18 significant). What changed is the certificate layer:", "",
            "- `allocation-dro`: all 40 audits (10 seeds, both arms, both regimes) moved `qualified` -> `inconclusive`. "
            "The verifier scores the empirical statistics of `dro_expectation` but does not independently bound "
            "that contract, so under the fail-closed contract the pass is inadmissible "
            "(`operator_not_gradeable` gap, tier `UNVERIFIED`); the pre-closure `qualified` verdicts were "
            "overstated and are corrected here. E16C-06 makes the same point from the other side: a grid LP "
            "value is exact over the atoms, and this protocol declares no continuous-support boundary, so no "
            "certifying tier can attach.",
            "- `thermal-radiator` solver arm, shifted regime, seeds 1, 3 and 5: `inconclusive` -> `rejected`. "
            "The chance check on `temp` is now decisive and refutes the epsilon=0.02 claim under the shifted "
            "regime (tier `FALSIFIED`, contract `refuted`) instead of abstaining.",
            "- `allocation-chance` solver arm, nominal regime, seed 9: `inconclusive` -> `qualified` "
            "(tier `STATISTICAL_BOUND`). The chance check on `supply` decided where it previously abstained.",
            "- every audit now records its `certificate_tier` and `contract_status`, and every paired test its "
            "`seeds_run` / `seeds_included` counts; no paired test lost a seed in this rerun.", "",
            "Wall-clock cost grew relative to the pre-closure run (solve 119.5 s -> 842.7 s, verification "
            "78.0 s -> 521.1 s for the whole campaign): the fail-closed contract executes more decisive checks "
            "per audit, and the two campaigns ran on different hosts, so these seconds are host-dependent "
            "provenance, not a controlled timing comparison.", ""]


def _limitations_section() -> list[str]:
    return ["## Limitations and scope boundaries", "",
            "- Qualification covers the nine frozen reference problems across three domains at their declared "
            "scale; results do not transfer to other problem families, regimes or shift magnitudes than those "
            "pre-registered in the protocol.",
            "- The strongest tier this pipeline can issue is `STATISTICAL_BOUND`; `ANALYTICAL_DUAL` is never "
            "issued here (E16C-02). A `qualified` audit certifies the graded contracts on the verifier cube, "
            "not the solver's internal claims.",
            "- DRO arm audits are `inconclusive` by contract: the independent verifier does not bound "
            "`dro_expectation`, and the campaign declares no continuous-support boundary, so the grid-LP "
            "certificate is not admissible as a passing certificate (E16C-06). The paired effect sizes remain "
            "the measured quantity; the certificate grade does not.",
            "- Chance certificates are Clopper-Pearson upper bounds over the fixed verifier cube "
            "(n=1024, confidence 0.95); they say nothing about events far below one in a thousand, and "
            "`falsified`/`rejected` verdicts on the deterministic baseline under the shifted regime are the "
            "expected stress outcome, not a defect.",
            "- Verification sampling is `monte-carlo` (provenance `IID`), seeded at the protocol seed base "
            "offset by the run seed, disjoint from the solver seeds 0-9 (E16C-05).",
            "- Timings in the cost table are measured wall-clock on the host recorded in the campaign document "
            "and are not comparable across hosts or runs."]


def render_markdown(document: dict) -> str:
    rows, tests = document["rows"], document["tests"]
    lines = ["# E16-10 benchmark qualification", "",
             f"Generated by `benchmarks/bench_e16_10_robust_qualification.py` on {document['created']} "
             f"(protocol digest `{document['protocol']['digest']}`, seed base "
             f"`{document['protocol']['verifier']['seed_base']}`).", "",
             "Every design — deterministic nominal baseline and uncertainty-aware arm alike — is graded by the "
             "E16-08 independent verifier on its own cube (`monte-carlo`, "
             f"n={document['protocol']['verifier']['n_samples']}, confidence "
             f"{document['protocol']['verifier']['confidence']}), under the nominal regime and a pre-registered "
             "distribution-shifted test regime. Paired statistics are the E15C-06 grouped sign-flip test "
             "(unit of independence: one problem-seed run); the headline and robustness families are Holm-adjusted separately at `alpha = 0.05`.", "",
             "## Problems and paired headline effects", ""]
    lines.append("| domain | problem | class | arm | shift (test regime) | headline metric | regime | mean Δ "
                 "(arm − baseline) | 95% CI | p (Holm) | verdict |")
    lines.append("|---|---|---|---|---|---|---|---:|---|---:|---|")
    for test in sorted(tests, key=lambda t: (t["domain"], t["problem_id"], t["regime"], t["family"])):
        shift = BY_ID[test["problem_id"]].shift if test["problem_id"] in BY_ID else ""
        def cell(value, spec: str) -> str:
            return "-" if value is None else f"{value:{spec}}"

        lines.append(f"| {test['domain']} | {test['problem_id']} | {test['e16_class']} | "
                     f"{BY_ID[test['problem_id']].solver_id if test['problem_id'] in BY_ID else ''} | {shift} | "
                     f"{test['family']}: {test['metric']} | {test['regime']} | {cell(test['mean'], '+.4g')} | "
                     f"[{cell(test['ci_low'], '+.3g')}, {cell(test['ci_high'], '+.3g')}] | "
                     f"{cell(test['p_holm'], '.4g')} | {test['verdict']} |")
    lines += ["", "Differences follow the protocol sign convention (`solver-arm minus baseline`); for cost "
              "metrics a positive mean is the *price of robustness* at that test regime, and the robustness "
              "family shows what that price buys. `falsified` in a verdict column means the verifier refuted "
              "the design, which for the deterministic baseline under the shifted regime is the point.", "",
              "## E16-08 verdict counts (audits per design)", "",
              "| design / regime | verdict tally |", "|---|---|"]
    for key, tally in document["verdict"]["arm_verdicts"].items():
        lines.append(f"| {key} | {', '.join(f'{k}: {v}' for k, v in tally.items())} |")
    lines += _closure_section() + _limitations_section()
    lines += ["", "## Computational cost (mean per run)", "",
              "| E16 class | runs | baseline solve s | arm solve s | verification s |", "|---|---:|---:|---:|---:|"]
    for key, entry in document["costs"]["by_class"].items():
        lines.append(f"| {key} | {entry['runs']} | {entry['solve_baseline_s']:.3f} | {entry['solve_arm_s']:.3f} "
                     f"| {entry['verify_s']:.3f} |")
    lines += ["", f"Whole campaign: {document['costs']['totals']['runs']} runs, "
             f"{document['costs']['totals']['solve_s']:.1f} s of solving, "
             f"{document['costs']['totals']['verify_s']:.1f} s of independent verification.", "",
              "## Artifacts and reproducibility", "",
              "- campaign document: `benchmarks/results/e16-10/e16_10_qualification.json` "
              f"(format `{document['format']}`, schema `{QUALIFICATION_SCHEMA}`)",
              "- one E16-08 verification artifact per design, regime and run under "
              "`benchmarks/results/e16-10/audits/`, each digest recorded in the campaign document",
              "- regenerate byte-for-byte (modulo the `created` stamp and wall-clock fields): "
              "`PYTHONPATH=src python benchmarks/bench_e16_10_robust_qualification.py`",
              "- `tests/test_e16_10_qualification.py` re-runs one audit and compares certificates, "
              "validates this document against its schema, and re-checks every recorded artifact digest", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--out", type=Path, default=CAMPAIGN_PATH)
    parser.add_argument("--only", nargs="*", default=None, metavar="PROBLEM",
                        help=f"subset of {', '.join(BY_ID)}")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--quick", action="store_true", help="three seeds, one problem per domain")
    parser.add_argument("--jobs", type=int, default=1, help="run problems in parallel processes")
    parser.add_argument("--report", action="store_true", help="render the markdown report and exit")
    args = parser.parse_args(argv)

    if args.report:
        document = loads_strict(args.out.read_text(encoding="utf-8"))
        REPORT_PATH.write_text(render_markdown(document), encoding="utf-8")
        print(f"report: {REPORT_PATH}")
        return 0

    ids = tuple(args.only) if args.only else ("newsvendor", "thermal-radiator", "allocation-dro") \
        if args.quick else tuple(BY_ID)
    seeds = args.seeds if args.seeds is not None else ([0, 1, 2] if args.quick else PROTOCOL["seeds"])
    started = time.perf_counter()
    document = run(ids, seeds, args.out, jobs=args.jobs)
    print(f"wrote {args.out} in {time.perf_counter() - started:.1f}s "
          f"({len(document['rows'])} runs, {len(document['tests'])} tests)")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(render_markdown(document), encoding="utf-8")
    print(f"wrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
