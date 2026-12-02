"""E16C-07: distribution-shift stress and risk calibration for the E16 risk solvers.

The suite is pre-registered below (``PROTOCOL``): four reference problems, one per
risk arm (CVaR and chance through ``orbitopt.risk``, robust through
``robust-counterpart``, DRO through ``orbitopt.dro``), each exposed to the four
standardized stress shifts (mean shift, variance inflation, heavy-tail
perturbation, correlation shift). Every design is solved under its own regime's
law and graded twice afterwards: once under the law it trained on (in-regime
calibration) and once under the other regime's law (cross-regime stress). The
independent ground truth is a fresh Monte Carlo cube, never shared with any
solver stream, so predicted VaR, CVaR and violation probabilities are compared
against out-of-sample truth, not against a reuse of the fit's own samples.
Monotonic risk-conservatism is checked across each arm's risk parameter: CVaR
level alpha, chance budget epsilon and ambiguity radius rho. Every artifact is
the strict JSON of the E15C-07 standard.

    PYTHONPATH=src python benchmarks/bench_e16c_07_distribution_shift.py
    PYTHONPATH=src python benchmarks/bench_e16c_07_distribution_shift.py --quick
    PYTHONPATH=src python benchmarks/bench_e16c_07_distribution_shift.py --report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import replace
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import scipy

import orbitopt
from orbitopt.optimization import Constraint, Objective, OptimizationProblem, Parameter, Variable
from orbitopt.optimization.problem import Budget, schema_errors
from orbitopt.optimization.solvers.registry import default_registry
from orbitopt.optimization.solvers.stochastic import UncertaintySampler, with_values
from orbitopt.optimization.uncertainty import (AmbiguitySet, Distribution, Operator, UncertainParameter,
                                               UncertainProblem, UncertaintyModel, UncertaintySet,
                                               validate_uncertain_problem)
from orbitopt.science.artifact import dumps_strict, validate_artifact

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "e16c-07"
CAMPAIGN_PATH = RESULTS / "e16c_07_calibration.json"
REPORT_PATH = ROOT / "docs" / "benchmarks" / "e16c_07_distribution_shift.md"
CALIBRATION_SCHEMA = "e16c-07-calibration-1.0.json"

SOLVE_SEED = 20261202
GT_SEED_BASE = 777000

# -------------------------------------------------------------------------------------- frozen protocol
PROTOCOL: dict[str, Any] = {
    "name": "orbitopt-e16c-07-distribution-shift-calibration",
    "status": "frozen",
    "solve_seed": SOLVE_SEED,
    "gt_seed_base": GT_SEED_BASE,
    "ground_truth": {"n_samples": 8192, "method": "monte-carlo"},
    "shifts": ["mean", "variance", "tail", "correlation"],
    "regimes": ["nominal", "shifted"],
    "grids": {"cvar_alpha": [0.5, 0.8, 0.9, 0.95, 0.99], "chance_epsilon": [0.2, 0.1, 0.05, 0.02],
              "dro_radius": [0.05, 0.1, 0.2, 0.3]},
    "solver_options": {"risk": {"samples": 2048, "validation_samples": 4096},
                       "dro": {"atoms_per_axis": 12},
                       "budgets": {"orbitopt.risk": 600000, "robust-counterpart": 60000, "orbitopt.dro": 60000}},
    "tolerances": {
        "cal_rel": 0.08, "cal_abs": 0.5, "cal_mc_sigmas": 4, "cert_slack": 1e-9, "epsilon_slack": 0.02,
        "coverage_rel": 0.05, "coverage_abs": 0.25, "monotone_cvar_rel": 0.08,
        "monotone_violation_abs": 0.025, "monotone_dro_pred_rel": 0.02, "monotone_dro_mean_rel": 0.04},
    "unit_of_independence": "one cell: a (problem, shift) pair at one training regime, solved once per grid point",
    "gates": ["no miscalibrated in-regime certificate", "in-regime epsilon respected",
              "predicted risk covers in-regime ground truth", "monotone conservatism per risk parameter"],
}
PROTOCOL["digest"] = "sha256:" + hashlib.sha256(
    json.dumps(PROTOCOL, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def _with_digest(protocol: dict) -> dict:
    """A copy of the protocol with its content digest recomputed (quick-mode variants get their own)."""
    out = {k: v for k, v in protocol.items() if k != "digest"}
    out["digest"] = "sha256:" + hashlib.sha256(
        json.dumps(out, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    return out


# ------------------------------------------------------------------------------------ law constructors
NORMAL = lambda mu, sd: Distribution("normal", mean=float(mu), sd=float(sd))
EMPIRICAL = lambda values, weights=None: Distribution(
    "empirical", samples=tuple(float(v) for v in values),
    weights=None if weights is None else tuple(float(w) for w in weights))


def _lognormal(mean: float, sd: float, sigma_log: float) -> Distribution:
    """Lognormal with a fitted median and a requested log-scale sigma (heavy-tail perturbations)."""
    return Distribution("lognormal", median=mean * math.exp(-sigma_log ** 2 / 2.0), sigma_log=float(sigma_log))


DEMAND_1 = (8.0, 9.0, 10.0, 11.0, 12.0, 9.0, 10.0, 11.0)
DEMAND_2 = (6.0, 7.0, 8.0, 9.0, 10.0, 7.0, 8.0, 9.0)


# ------------------------------------------------------------------------------------ the reference cells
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


def _newsvendor(shift: str, regime: str, alpha: float) -> UncertainProblem:
    """Quadratic newsvendor loss under a demand law the shift perturbs; CVaR level alpha is swept."""
    shifted = regime == "shifted"
    laws = {"nominal": NORMAL(10.0, 3.0), "mean": NORMAL(11.5, 3.0), "variance": NORMAL(10.0, 4.5)}
    law = _lognormal(10.0, 3.0, 0.55 if shifted else 0.29) if shift == "tail" else \
        laws["nominal" if not shifted else shift]
    inner = _problem("e16c-07-newsvendor", "quadratic newsvendor loss",
                     (Variable("x", lower=0.0, upper=30.0, unit="1"),), (Parameter("d", 10.0, "1", "demand"),),
                     (Objective("cost", "(x - d)**2 + 0.1 * x * x", unit="1"),))
    return _wrapper(inner, parameters=(UncertainParameter("d", law),),
                    objective_operators=(Operator("cost", "cvar", alpha=float(alpha)),))


def _reserve(shift: str, regime: str, epsilon: float) -> UncertainProblem:
    """Shared reserve against two correlated demands built from three iid drivers.

    ``d1 = c1 + s1*(r*z1 + q*z2)`` and ``d2 = c2 + s2*(r*z1 + q*z3)`` keep both
    marginals fixed while the correlation shift moves ``rho``: the drivers are
    independent normals, so correlation is entirely carried by the mixing.
    """
    shifted = regime == "shifted"
    center = (11.5, 9.25) if shifted and shift == "mean" else (10.0, 8.0)
    scale = 3.0 if shifted and shift == "variance" else 2.0
    rho = 0.75 if shifted and shift == "correlation" else 0.25
    r, q = 2.0 * math.sqrt(rho), 2.0 * math.sqrt(1.0 - rho)
    supply = (f"A - {center[0]} - ({r:.9f} * z1 + {q:.9f} * z2) "
              f"- {center[1]} - ({r:.9f} * z1 + {q:.9f} * z3)")
    inner = _problem("e16c-07-reserve", "shared reserve against correlated demand",
                     (Variable("A", lower=0.0, upper=40.0, unit="1"),),
                     (Parameter("z1", 0.0, "1", "driver 1"), Parameter("z2", 0.0, "1", "driver 2"),
                      Parameter("z3", 0.0, "1", "driver 3")),
                     (Objective("reserve", "2.5 * A + 0.01 * z1", unit="1"),),
                     (Constraint("supply", supply, ">=", 0.0, unit="1"),))
    drivers = tuple(UncertainParameter(n, NORMAL(0.0, 1.0)) for n in ("z1", "z2", "z3"))
    return _wrapper(inner, parameters=drivers, constraint_operators=(Operator("supply", "chance",
                                                                              epsilon=float(epsilon)),),
                    objective_operators=(Operator("reserve", "expectation"),))


def _portfolio(shift: str, regime: str) -> UncertainProblem:
    """Worst-case allocation over an interval box the shift recentres (mean) or inflates (variance)."""
    lower, upper = [1.5, 3.0, 2.8], [8.0, 4.2, 3.6]
    if regime == "shifted":
        if shift == "mean":
            delta = [0.5, -0.3, 0.4]
            lower, upper = [a + d for a, d in zip(lower, delta)], [b + d for b, d in zip(upper, delta)]
        else:
            center = [(a + b) / 2.0 for a, b in zip(lower, upper)]
            half = [(b - a) * 0.7 for a, b in zip(lower, upper)]
            lower, upper = [c - h for c, h in zip(center, half)], [c + h for c, h in zip(center, half)]
    inner = _problem("e16c-07-portfolio", "worst-case allocation over an interval box",
                     (Variable("x1", lower=0.0, upper=1.0, unit="1"), Variable("x2", lower=0.0, upper=1.0,
                                                                               unit="1"),
                      Variable("x3", lower=0.0, upper=1.0, unit="1")),
                     (Parameter("a1", 1.5, "1", ""), Parameter("a2", 3.6, "1", ""),
                      Parameter("a3", 3.2, "1", "")),
                     (Objective("cost", "a1 * x1 + a2 * x2 + a3 * x3", unit="1"),),
                     (Constraint("diversify", "x1 + x2 + x3", ">=", 1.0, unit="1"),))
    return _wrapper(inner, parameters=tuple(UncertainParameter(n) for n in ("a1", "a2", "a3")),
                    sets=(UncertaintySet("box", "interval", ("a1", "a2", "a3"), lower=lower, upper=upper),),
                    objective_operators=(Operator("cost", "worst_case", set="box"),))


def _allocation_inner() -> OptimizationProblem:
    return _problem("e16c-07-allocation", "capacity against uncertain demand",
                    (Variable("x1", lower=0.0, upper=20.0, unit="1"),
                     Variable("x2", lower=0.0, upper=20.0, unit="1")),
                    (Parameter("d1", 10.0, "1", "site 1 demand"), Parameter("d2", 8.0, "1", "site 2 demand")),
                    (Objective("cost", "0.5 * (d1 - x1 + sqrt((d1 - x1)**2 + 0.04)) + 0.5 * (d2 - x2 + "
                                      "sqrt((d2 - x2)**2 + 0.04)) + 0.3 * (x1 + x2)", unit="1"),))


def _allocation_dro(shift: str, regime: str, radius: float) -> UncertainProblem:
    """Wasserstein-ball capacity design; the shift moves or fattens the empirical reference."""
    shifted = regime == "shifted"

    def ref(base: tuple[float, ...]) -> Distribution:
        if shifted and shift == "mean":
            return EMPIRICAL([v + 1.5 for v in base])
        if shifted and shift == "tail":
            return EMPIRICAL(tuple(base) + (max(base) + 22.0, max(base) + 31.0),
                             weights=[1.0] * len(base) + [0.5, 0.5])
        return EMPIRICAL(base)

    inner = _allocation_inner()
    return _wrapper(inner, parameters=(UncertainParameter("d1", ref(DEMAND_1)),
                                       UncertainParameter("d2", ref(DEMAND_2))),
                    ambiguity_sets=(AmbiguitySet("ball", "wasserstein", ("d1", "d2"),
                                                 reference=(ref(DEMAND_1), ref(DEMAND_2)),
                                                 radius=float(radius)),),
                    objective_operators=(Operator("cost", "dro_expectation", ambiguity="ball"),))


@dataclass(frozen=True)
class Cell:
    cell_id: str
    domain: str
    arm: str
    solver_id: str
    build: Callable[..., UncertainProblem]
    param: str
    shifts: tuple[str, ...]
    options: dict


def _grid(protocol: dict, name: str) -> list[float]:
    return list(protocol["grids"][name])


CELLS: tuple[Cell, ...] = ()


def _build_cells(protocol: dict) -> tuple[Cell, ...]:
    risk = protocol["solver_options"]["risk"]
    dro = protocol["solver_options"]["dro"]
    return (
        Cell("newsvendor", "standard-math", "cvar", "orbitopt.risk", _newsvendor, "cvar_alpha",
             ("mean", "variance", "tail"), dict(risk)),
        Cell("reserve", "resource-allocation", "chance", "orbitopt.risk", _reserve, "chance_epsilon",
             ("mean", "variance", "correlation"), dict(risk)),
        Cell("portfolio", "standard-math", "robust", "robust-counterpart", _portfolio, "",
             ("mean", "variance"), {}),
        Cell("allocation-dro", "resource-allocation", "dro", "orbitopt.dro", _allocation_dro, "dro_radius",
             ("mean", "tail"), dict(dro)),
    )


# -------------------------------------------------------------------------------------- ground truth
def _tail(values: list[float], alpha: float) -> tuple[float, float]:
    """Empirical VaR and CVaR at level ``alpha`` in the minimisation sense (the solver's own definition)."""
    ordered = sorted(values)
    index = max(0, math.ceil(alpha * len(ordered)) - 1)
    tail = ordered[index:]
    return float(ordered[index]), math.fsum(tail) / len(tail)


def _cp_interval(k: int, n: int, confidence: float) -> tuple[float, float]:
    """Exact one-sided Clopper-Pearson endpoints for ``k`` violations in ``n`` draws."""
    from scipy.stats import beta

    low = 0.0 if k == 0 else float(beta.ppf(1.0 - confidence, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(confidence, k + 1, n - k))
    return low, high


def _gt_rows(wrapper: UncertainProblem, x: Mapping[str, float], seed: int, n: int) -> dict:
    """Objective values, constraint residuals and failure count on a fresh cube of the wrapper's own laws."""
    inner = wrapper.problem
    objective = inner.objectives[0].name
    box = next((s for s in wrapper.uncertainty.sets if s.kind == "interval"), None)
    if box is not None:
        rng = np.random.default_rng(seed)
        draws = rng.uniform(np.asarray(box.lower), np.asarray(box.upper), size=(n, len(box.names)))
        rows = tuple(replace(inner, parameters=with_values(inner.parameters, box.names, row)) for row in draws)
    else:
        sampler = UncertaintySampler(wrapper, inner, label="e16c-07 ground truth")
        rows = sampler.variants(inner, sampler.cube(seed, n, "monte-carlo", False))
    costs, residuals, failures = [], {c.name: [] for c in inner.constraints}, 0
    for variant in rows:
        try:
            ev = variant.evaluate(dict(x))
        except Exception:  # noqa: BLE001 - an undefined row is counted, never silently dropped
            failures += 1
            continue
        costs.append(float(ev.objectives[objective]))
        for c in inner.constraints:
            residuals[c.name].append(float(ev.residuals[c.name]))
    return {"costs": costs, "residuals": residuals, "failures": failures}


def _gt_block(wrapper: UncertainProblem, x: Mapping[str, float], seed: int, n: int, alpha: float | None) -> dict:
    """Ground-truth tail metrics and constraint violation rates of one design under one law."""
    rows = _gt_rows(wrapper, x, seed, n)
    costs = rows["costs"]
    inner = wrapper.problem
    block: dict[str, Any] = {"n": len(costs), "evaluation_failures": rows["failures"]}
    if not costs:
        return {**block, "mean": None, "max": None, "var": None, "cvar": None, "cvar_se": None,
                "violation": None, "violations": {}}
    block["mean"] = math.fsum(costs) / len(costs)
    block["max"] = max(costs)
    if alpha is not None:
        var, cvar = _tail(costs, alpha)
        ordered = sorted(costs)
        tail = ordered[max(0, math.ceil(alpha * len(ordered)) - 1):]
        if len(tail) > 1:
            spread = math.sqrt(math.fsum((v - cvar) ** 2 for v in tail) / (len(tail) - 1))
            block["cvar_se"] = spread / math.sqrt(len(tail))
        else:
            block["cvar_se"] = 0.0
        block["var"], block["cvar"] = var, cvar
    else:
        block["var"] = block["cvar"] = block["cvar_se"] = None
    tol = inner.verification.constraint_tol
    violations = {}
    for c in inner.constraints:
        resid = rows["residuals"][c.name]
        k = sum(1 for r in resid if c.violation(r) > c.allowance(tol))
        low, high = _cp_interval(k, len(resid), 0.975) if resid else (0.0, 1.0)
        violations[c.name] = {"rate": k / len(resid) if resid else None, "k": k,
                              "cp_lower": low, "cp_upper": high,
                              "max_violation": max((c.violation(r) for r in resid), default=None)}
    block["violations"] = violations
    supply = violations.get("supply")
    block["violation"] = supply["rate"] if supply else None
    return block


# ------------------------------------------------------------------------------------------------- rows
def _run_row(cell: Cell, shift: str, regime: str, param: float | None, protocol: dict) -> dict:
    wrapper = cell.build(shift, regime, param) if cell.param else cell.build(shift, regime)
    registry = default_registry()
    budget = Budget(max_evaluations=int(protocol["solver_options"]["budgets"][cell.solver_id]))
    began = time.perf_counter()
    result = registry.solve_with(wrapper, cell.solver_id, budget=budget, seed=SOLVE_SEED,
                                 options=cell.options or None)
    seconds = time.perf_counter() - began
    x = dict(getattr(result, "x", {}) or {})
    prediction: dict[str, Any]
    if cell.arm == "cvar":
        prediction = {"level_name": "cvar_alpha", "level": float(param), "var": result.var, "cvar": result.cvar,
                      "validation_samples": int(result.validation_samples)}
        alpha = float(param)
    elif cell.arm == "chance":
        rc = next((c for c in result.constraints if c.name == "supply"), None)
        prediction = {"level_name": "chance_epsilon", "level": float(param),
                      "empirical_violation": rc.empirical_violation if rc else None,
                      "certified_upper": rc.violation_interval[1] if rc and rc.violation_interval else None}
        alpha = 0.9
    elif cell.arm == "robust":
        prediction = {"level_name": "", "level": None,
                      "worst_objective": float(result.objective_values.get("cost", float("nan")))}
        alpha = 0.9
    else:
        item = next((i for i in result.items if i.is_objective), None)
        prediction = {"level_name": "dro_radius", "level": float(param),
                      "worst_objective": float(item.worst_value) if item else None,
                      "reference_objective": float(result.reference_objective)
                      if result.reference_objective is not None else None}
        alpha = 0.9
    gt: dict[str, Any] = {}
    for measure in protocol["regimes"]:
        mwrapper = cell.build(shift, measure, param) if cell.param else cell.build(shift, measure)
        index = CELLS_INDEX[cell.cell_id]
        pslot = 0 if param is None else protocol["grids"][cell.param].index(param)
        seed = GT_SEED_BASE + 97 * index + 11 * pslot + (0 if measure == "nominal" else 1)
        block = _gt_block(mwrapper, x, seed, int(protocol["ground_truth"]["n_samples"]), alpha)
        gt[measure] = block
    return {"cell": cell.cell_id, "domain": cell.domain, "arm": cell.arm, "solver_id": cell.solver_id,
            "shift": shift, "train_regime": regime,
            "param": {"name": cell.param, "value": param}, "x": {k: float(v) for k, v in x.items()},
            "termination": str(getattr(getattr(result, "termination", None), "value", "unknown")),
            "solver_converged": bool(getattr(result, "solver_converged", False)),
            "solve_s": round(seconds, 4), "prediction": prediction, "ground_truth": gt}


CELLS_INDEX: dict[str, int] = {}


def _flags(row: dict, protocol: dict, cell: Cell) -> dict:
    """The row's gate outcomes, judged only against ground truth from the law the design trained on."""
    tol = protocol["tolerances"]
    pred, gt = row["prediction"], row["ground_truth"][row["train_regime"]]
    flags: dict[str, Any] = {"solved": row["termination"] == "converged" or bool(row["x"])}
    if cell.arm == "cvar":
        if pred["cvar"] is None or gt["cvar"] is None:
            flags["cvar_calibrated"] = flags["cvar_within_band"] = False
        else:
            allowance = max(tol["cal_rel"] * abs(gt["cvar"]), tol["cal_abs"],
                            tol["cal_mc_sigmas"] * (gt.get("cvar_se") or 0.0))
            flags["cvar_calibrated"] = gt["cvar"] <= pred["cvar"] + allowance
            flags["cvar_within_band"] = abs(gt["cvar"] - pred["cvar"]) <= allowance
            flags["cvar_gap_rel"] = (gt["cvar"] - pred["cvar"]) / abs(pred["cvar"]) if pred["cvar"] else None
    elif cell.arm == "chance":
        supply = gt["violations"].get("supply") or {}
        rate, lower = supply.get("rate"), supply.get("cp_lower")
        certified = pred["certified_upper"]
        flags["epsilon_respected"] = rate is not None and rate <= float(row["param"]["value"]) \
            + tol["epsilon_slack"]
        flags["certificate_holds"] = certified is not None and lower is not None \
            and lower <= certified + tol["cert_slack"]
    elif cell.arm == "robust" and pred["worst_objective"] is None:
        flags["coverage"] = False
    elif cell.arm == "robust" and gt["max"] is not None:
        flags["coverage"] = pred["worst_objective"] + tol["coverage_rel"] * abs(gt["max"]) + tol["coverage_abs"] \
            >= gt["max"]
    elif cell.arm == "dro" and pred["worst_objective"] is None:
        flags["coverage"] = False
    elif cell.arm == "dro" and gt["mean"] is not None:
        flags["coverage"] = pred["worst_objective"] + tol["coverage_rel"] * abs(pred["worst_objective"]) \
            + tol["coverage_abs"] >= gt["mean"]
    return flags


def _stress(row: dict) -> dict:
    """Cross-regime degradation: ground truth under the law the design did NOT train on, vs what it did."""
    train = row["ground_truth"][row["train_regime"]]
    other = row["ground_truth"]["shifted" if row["train_regime"] == "nominal" else "nominal"]
    out: dict[str, Any] = {}
    if train["cvar"] is not None and other["cvar"] is not None and train["cvar"]:
        out["cvar_ratio"] = other["cvar"] / abs(train["cvar"])
    if train["violation"] is not None and other["violation"] is not None:
        out["violation_train"], out["violation_other"] = train["violation"], other["violation"]
    if train["mean"] is not None and other["mean"] is not None:
        out["mean_ratio"] = other["mean"] / abs(train["mean"]) if train["mean"] else None
    return out


def _compact(block: dict) -> dict:
    out = {k: v for k, v in block.items() if k != "violations"}
    out["violations"] = {k: {kk: vv for kk, vv in v.items() if kk != "max_violation"}
                         for k, v in block["violations"].items()}
    supply = block["violations"].get("supply")
    out["violation_max_margin"] = supply["max_violation"] if supply else None
    return out


# ------------------------------------------------------------------------------------- monotonicity
def _monotone_blocks(rows: list[dict], protocol: dict) -> list[dict]:
    """One block per (cell, shift, training regime): the conservatism sequence along its risk parameter."""
    tol = protocol["tolerances"]
    by_key: dict[tuple, list[dict]] = {}
    for row in rows:
        if row["param"]["value"] is None:
            continue
        by_key.setdefault((row["cell"], row["shift"], row["train_regime"]), []).append(row)
    blocks = []
    for (cell_id, shift, regime), group in sorted(by_key.items()):
        group.sort(key=lambda r: float(r["param"]["value"]))
        arm = group[0]["arm"]
        if arm == "cvar":
            measured = [r["ground_truth"][r["train_regime"]]["cvar"] for r in group]
            pred = [r["prediction"]["cvar"] for r in group]
            diffs = [b - a for a, b in zip(measured, measured[1:]) if a is not None and b is not None]
            viol = [max(0.0, -diff - tol["monotone_cvar_rel"] * abs(a)) for a, b in zip(measured, measured[1:])
                    if a is not None and b is not None for diff in (b - a,)]
            metric, series_tol = "ground_truth_cvar_own_level", tol["monotone_cvar_rel"]
        elif arm == "chance":
            measured = [r["ground_truth"][r["train_regime"]]["violations"]["supply"]["rate"] for r in group]
            pred = [r["ground_truth"][r["train_regime"]]["violations"]["supply"]["cp_upper"] for r in group]
            diffs = [b - a for a, b in zip(measured, measured[1:]) if a is not None and b is not None]
            viol = [max(0.0, -d - tol["monotone_violation_abs"]) for d in diffs]
            metric, series_tol = "ground_truth_violation", tol["monotone_violation_abs"]
        else:
            measured = [r["ground_truth"][r["train_regime"]]["mean"] for r in group]
            pred = [r["prediction"]["worst_objective"] for r in group]
            diffs = [b - a for a, b in zip(pred, pred[1:]) if a is not None and b is not None]
            viol = [max(0.0, -diff - tol["monotone_dro_pred_rel"] * abs(a)) for a, b in zip(pred, pred[1:])
                    if a is not None and b is not None for diff in (b - a,)]
            mean_diffs = [b - a for a, b in zip(measured, measured[1:]) if a is not None and b is not None]
            viol += [max(0.0, -diff - tol["monotone_dro_mean_rel"] * abs(a))
                     for a, b in zip(measured, measured[1:]) if a is not None and b is not None for diff in (b - a,)]
            diffs += mean_diffs
            metric, series_tol = "predicted_worst_and_gt_mean", tol["monotone_dro_pred_rel"]
        blocks.append({"cell": cell_id, "shift": shift, "train_regime": regime, "metric": metric,
                       "levels": [float(r["param"]["value"]) for r in group],
                       "measured": measured, "predicted": pred,
                       "design": {k: [float(r["x"][k]) for r in group] for k in sorted(group[0]["x"])},
                       "diffs": diffs, "tolerance": series_tol, "max_violation": max(viol) if viol else 0.0,
                       "monotone": bool(diffs) and all(v <= 0.0 for v in viol)})
    return blocks


# --------------------------------------------------------------------------------------- the campaign
def _verdict_block(rows: list[dict], flags: list[dict], monotone: list[dict]) -> dict:
    def count(name: str) -> int:
        return sum(1 for f in flags if name in f and f[name] is False)

    cvar_gap = [abs(f["cvar_gap_rel"]) for f in flags if f.get("cvar_gap_rel") is not None]
    return {"rows": len(rows),
            "miscalibrated_certificates": count("certificate_holds"),
            "calibration_failures": count("cvar_calibrated") + count("coverage"),
            "epsilon_violations": count("epsilon_respected"),
            "monotonicity_checks": len(monotone),
            "monotonicity_failures": sum(1 for m in monotone if not m["monotone"]),
            "max_cvar_gap_rel": round(max(cvar_gap), 6) if cvar_gap else None,
            "status": "pass" if (count("certificate_holds") + count("cvar_calibrated") + count("coverage")
                                 + count("epsilon_respected") + sum(1 for m in monotone if not m["monotone"])) == 0
            else "fail"}


def run(protocol: dict, out_path: Path, cell_ids: tuple[str, ...] | None = None,
        shifts: tuple[str, ...] | None = None) -> dict:
    """Solve and grade the (optionally filtered) matrix and write the strict-JSON campaign document."""
    rows, cells = [], _build_cells(protocol)
    if cell_ids is not None:
        cells = tuple(c for c in cells if c.cell_id in cell_ids)
    CELLS_INDEX.clear()
    CELLS_INDEX.update({c.cell_id: i for i, c in enumerate(cells)})
    for cell in cells:
        grid = _grid(protocol, cell.param) if cell.param else [None]
        for shift in cell.shifts if shifts is None else [s for s in cell.shifts if s in shifts]:
            for regime in protocol["regimes"]:
                for param in grid:
                    row = _run_row(cell, shift, regime, param, protocol)
                    row["flags"] = _flags(row, protocol, cell)
                    row["stress"] = _stress(row)
                    row["ground_truth"] = {k: _compact(v) for k, v in row["ground_truth"].items()}
                    rows.append(row)
    monotone = _monotone_blocks(rows, protocol)
    flags = [r["flags"] for r in rows]
    document = {"schemaVersion": "1.0", "format": "orbitopt-e16c-07-calibration-1.0",
                "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "protocol": _with_digest(protocol), "environment": _environment(),
                "rows": rows, "monotonicity": monotone,
                "verdict": _verdict_block(rows, flags, monotone)}
    errors = schema_errors(document, CALIBRATION_SCHEMA)
    if errors:
        raise ValueError("calibration document violates its schema: "
                         + "; ".join(f"{e.path}: {e.message}" for e in errors))
    validate_artifact(document, CALIBRATION_SCHEMA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dumps_strict(document, indent=2) + "\n", encoding="utf-8")
    return document


def _environment() -> dict:
    return {"python": platform.python_version(), "platform": platform.platform(),
            "orbitopt": str(getattr(orbitopt, "__version__", "unknown")),
            "numpy": np.__version__, "scipy": scipy.__version__}


def _quick(protocol: dict) -> dict:
    quick = json.loads(json.dumps(protocol))
    quick["ground_truth"]["n_samples"] = 2048
    quick["grids"] = {"cvar_alpha": [0.8, 0.95], "chance_epsilon": [0.1, 0.05], "dro_radius": [0.1, 0.25]}
    quick["solver_options"]["risk"] = {"samples": 512, "validation_samples": 1024}
    quick["solver_options"]["dro"] = {"atoms_per_axis": 8}
    return quick


# ---------------------------------------------------------------------------------------- markdown report
def _num(value, spec: str = ".3f") -> str:
    return format(value, spec) if value is not None else "-"


def _gate_scope(tol: dict) -> list[str]:
    """What a ``pass`` covers and does not: the gates' own strength, stated next to the verdict they produce."""
    return ["## What the gates show, and what they do not", "",
            "- `pass` covers the in-regime gates only. Cross-regime stress is reported in the table and is not "
            "gated: a design can degrade badly under the other regime's law and the status still reads pass.",
            "- Chance: the certificate gate is an exact one-sided Clopper-Pearson comparison. The epsilon gate "
            f"allows an absolute slack of {tol['epsilon_slack']:g} on the ground-truth rate, so an epsilon of "
            f"0.02 passes up to {0.02 + tol['epsilon_slack']:g}.",
            "- CVaR: the no-understatement allowance is the largest of a relative floor "
            f"({tol['cal_rel']:g}), an absolute floor ({tol['cal_abs']:g}) and {tol['cal_mc_sigmas']:g} "
            "ground-truth standard errors. It ignores the prediction's own error and every multiplicity across "
            "rows, so it is a tolerance, not a calibrated test.",
            "- Robust coverage compares a sample maximum inside the box with the box supremum the solver "
            "reports, and DRO coverage compares the reported worst case with the expectation under the "
            "reference law, which lies inside the ball. Both hold by construction up to Monte Carlo noise and "
            f"the allowance ({tol['coverage_rel']:g} relative + {tol['coverage_abs']:g}): they check the "
            "solver's arithmetic, not its calibration.",
            "- Monotonicity is read on noisy ground-truth estimates. The DRO blocks also gate the ground-truth "
            f"mean at {tol['monotone_dro_mean_rel']:g} relative although the block records the predicted-worst "
            f"tolerance ({tol['monotone_dro_pred_rel']:g}), and a design that does not move with the radius "
            "passes on noise alone. A CVaR at its own level is nondecreasing in alpha for a fixed design.",
            "- Nominal rows repeat across shifts with the same law, seed and design, so row and block counts "
            "include duplicates.", ""]


def render_markdown(document: dict) -> str:
    rows, monotone, verdict = document["rows"], document["monotonicity"], document["verdict"]
    protocol = document["protocol"]
    lines = ["# E16C-07 distribution shift and risk calibration", "",
             f"Generated by `benchmarks/bench_e16c_07_distribution_shift.py` on {document['created']} "
             f"(protocol digest `{protocol['digest']}`; ground truth: `monte-carlo`, "
             f"n={protocol['ground_truth']['n_samples']}, seed base {protocol['gt_seed_base']}).", "",
             "Every design is solved under one regime's law and graded on a fresh, solver-stream-independent "
             "Monte Carlo cube under the same law (in-regime calibration) and under the other regime's law "
             "(cross-regime stress). Gate columns show the protocol's verdict on the in-regime reading.", "",
             "## Gate outcomes by cell and shift", "",
             "| cell | arm | shift | regime | parameter | predicted | ground truth | in-regime gate | "
             "stress (other-regime ratio) |", "|---|---|---|---|---|---:|---:|---|---:|"]
    for row in sorted(rows, key=lambda r: (r["cell"], r["shift"], r["train_regime"],
                                           float(r["param"]["value"] or 0))):
        pred, gt, flags, stress = row["prediction"], row["ground_truth"][row["train_regime"]], row["flags"], \
            row["stress"]
        if row["arm"] == "cvar":
            predicted, truth = f"CVaR {_num(pred['cvar'])}", _num(gt['cvar'])
            gate = "calibrated" if flags.get("cvar_calibrated") else "MISCALIBRATED"
            gate += "" if flags.get("cvar_within_band") else "/over"
            ratio = stress.get("cvar_ratio")
        elif row["arm"] == "chance":
            certified = pred["certified_upper"]
            predicted = f"P-viol <= {certified:.3f}" if certified is not None else "-"
            truth = f"{(gt['violation'] or 0.0):.3f}"
            gate = ("holds" if flags.get("certificate_holds") else "BROKEN") + \
                   ("/eps-ok" if flags.get("epsilon_respected") else "/eps-BROKEN")
            ratio = stress.get("violation_other")
        elif row["arm"] == "robust":
            predicted, truth = f"worst {_num(pred['worst_objective'])}", f"max {_num(gt['max'])}"
            gate = "covers" if flags.get("coverage") else "UNCOVERED"
            ratio = stress.get("mean_ratio")
        else:
            predicted, truth = f"worst {_num(pred['worst_objective'])}", f"E {_num(gt['mean'])}"
            gate = "covers" if flags.get("coverage") else "UNCOVERED"
            ratio = stress.get("mean_ratio")
        param = f"{row['param']['name']}={row['param']['value']}" if row["param"]["value"] is not None else "-"
        lines.append(f"| {row['cell']} | {row['arm']} | {row['shift']} | {row['train_regime']} | {param} | "
                     f"{predicted} | {truth} | {gate} | {f'{ratio:.3f}' if ratio is not None else '-'} |")
    lines += ["", "## Monotone conservatism across risk parameters", "",
              "| cell | shift | regime | metric | levels | measured | max below-monotone step | verdict |",
              "|---|---|---|---|---|---|---:|---|"]
    for block in sorted(monotone, key=lambda b: (b["cell"], b["shift"], b["train_regime"])):
        measured = ", ".join("-" if v is None else f"{v:.3f}" for v in block["measured"])
        lines.append(f"| {block['cell']} | {block['shift']} | {block['train_regime']} | {block['metric']} | "
                     f"{', '.join(str(v) for v in block['levels'])} | {measured} | "
                     f"{block['max_violation']:.4f} | {'monotone' if block['monotone'] else 'NON-MONOTONE'} |")
    lines += ["", "## Verdict", "",
              f"- rows: {verdict['rows']}; miscalibrated certificates: {verdict['miscalibrated_certificates']}; "
              f"calibration failures: {verdict['calibration_failures']}; epsilon violations: "
              f"{verdict['epsilon_violations']}; monotonicity: {verdict['monotonicity_checks'] - verdict['monotonicity_failures']}"
              f"/{verdict['monotonicity_checks']} pass; status **{verdict['status']}**.", "",
              *_gate_scope(protocol["tolerances"]),
              "- campaign document: `benchmarks/results/e16c-07/e16c_07_calibration.json` "
              "(schema `e16c-07-calibration-1.0.json`, strict JSON).",
              "- rerun: `PYTHONPATH=src python benchmarks/bench_e16c_07_distribution_shift.py` "
              "(add `--quick` for the CI-sized grid)."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="CI-sized grids and ground-truth cubes")
    parser.add_argument("--report", action="store_true", help="render the markdown report from the campaign")
    parser.add_argument("--out", type=Path, default=CAMPAIGN_PATH)
    args = parser.parse_args(argv)
    protocol = _quick(PROTOCOL) if args.quick else PROTOCOL
    document = run(protocol, args.out)
    verdict = document["verdict"]
    print(f"e16c-07: {verdict['rows']} rows, gates {verdict['status']}; "
          f"miscalibrated {verdict['miscalibrated_certificates']}, calibration {verdict['calibration_failures']}, "
          f"epsilon {verdict['epsilon_violations']}, monotonicity "
          f"{verdict['monotonicity_failures']}/{verdict['monotonicity_checks']} failed; wrote {args.out}")
    if args.report:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(render_markdown(document), encoding="utf-8")
        print(f"report: {REPORT_PATH}")
    return 0 if verdict["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
