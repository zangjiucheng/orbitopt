"""E15-05 Bayesian optimization against the E14 solvers, one evaluation budget per cell.

The acceptance question is narrow and expensive: on cases where a single objective call *is* a
simulation, does building the search on an E15-03 surrogate model (Bayesian optimization) buy
anything over the black-box solvers E14 already ships, when every solver is handed the very same
evaluation budget? The arms are the black-box-capable members of the E14 default registry ---
Bayesian optimization, differential evolution and CMA-ES --- run through one ``OptimizationProblem``
so the budget, the dedup cache and the constraint convention are identical for all three. Every
case is a real E15 simulation reached through a ``ToolCall`` (a steady 1-D heat conduction solve and
a Hohmann transfer-Δv surrogate) or a deliberately costly multimodal function (Ackley), so the
expensive-evaluation regime the task asks about is the one actually measured.

The statistics follow the E14C-08 (v4) rule that a single statistic answers about a single declared
sample set: for each case we take the paired per-seed objective of Bayesian optimization against one
baseline over that case's own seed set, run one exact Wilcoxon signed-rank test and one paired
bootstrap interval on the median difference, and never splice cases or seeds into a headline number.
Every arm's final candidate is handed to the E14 verification guard for independent re-evaluation on
the real simulation, so what we report is the guard's re-measured objective, not the surrogate's
optimistic prediction --- the E14C-04 discipline that a surrogate optimum is never a real optimum.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import scipy
from scipy import stats

import orbitopt.science as sci
from orbitopt.optimization.expressions import ToolCall
from orbitopt.optimization.problem import Budget, Constraint, Objective, OptimizationProblem, Variable, VerificationPolicy
from orbitopt.optimization.solvers import default_registry
from orbitopt.optimization.verification.guard import verify_result

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "benchmarks" / "results" / "e15"

BUDGET = 50            # one evaluation budget, shared by every arm and every case
SEEDS = tuple(range(10))   # the single declared scoring sample set for every paired statistic
BO_OPTIONS = {"pool_size": 400, "restarts": 2, "n_initial": 8}
BASELINE_ARMS = ("scipy.differential_evolution", "cma.cma_es")
BO_ARM = "scipy.bayesian_optimization"
ALPHA = 0.05


# ------------------------------------------------------------------------------------------------ cases
@dataclass(frozen=True)
class Case:
    """One expensive-evaluation problem: how to build it, how to call it, and what counts as feasible."""
    key: str
    title: str
    constrained: bool
    build: Callable[[], tuple[OptimizationProblem, Mapping[str, Callable[..., Any]], str]]
    reference: Callable[[], float]


def _heat() -> tuple[OptimizationProblem, Mapping[str, Callable[..., Any]], str]:
    case = sci.REGISTRY["e15.heat-1d-steady"]
    window = sci.design_window(case, fraction=0.35)
    canonical_flux = float(case.compute_reference().values["flux_left"])

    def sim(**kwargs):
        return dict(case.evaluate(dict(kwargs), "fdm-2nd").outputs)

    variables = tuple(Variable(name, "continuous", lower=lo, upper=hi, unit=unit)
                      for name, lo, hi, unit in zip(window.names, window.lower_si, window.upper_si, window.unit))
    args = {name: name for name in window.names}
    problem = OptimizationProblem(
        id="e15-heat", variables=variables,
        objectives=(Objective("T_mid", ToolCall("sim.heat", args, {}, output="T_mid"), "minimize", "K"),),
        constraints=(Constraint("flux_cap", ToolCall("sim.heat", args, {}, output="flux_left"), "<=", canonical_flux,
                                "W/m^2"),),
        budget=Budget(max_evaluations=BUDGET),
        verification=VerificationPolicy(constraint_tol=1e-3, objective_rtol=1e-3, required=("constraints_satisfied",)))
    return problem, {"sim.heat": sim}, "T_mid"


def _hohmann() -> tuple[OptimizationProblem, Mapping[str, Callable[..., Any]], str]:
    case = sci.REGISTRY["e15.surrogate-hohmann-dv"]
    window = sci.design_window(case, fraction=0.35)

    def sim(**kwargs):
        return dict(case.evaluate(dict(kwargs), "polyfit-5").outputs)

    variables = tuple(Variable(name, "continuous", lower=lo, upper=hi, unit=unit)
                      for name, lo, hi, unit in zip(window.names, window.lower_si, window.upper_si, window.unit))
    args = {name: name for name in window.names}
    problem = OptimizationProblem(
        id="e15-hohmann", variables=variables,
        objectives=(Objective("dv_total", ToolCall("sim.hohmann", args, {}, output="dv_total"), "minimize", "km/s"),),
        budget=Budget(max_evaluations=BUDGET),
        verification=VerificationPolicy(constraint_tol=1e-3, objective_rtol=1e-3, required=("constraints_satisfied",)))
    return problem, {"sim.hohmann": sim}, "dv_total"


def _quadrature() -> tuple[OptimizationProblem, Mapping[str, Callable[..., Any]], str]:
    case = sci.REGISTRY["e15.quadrature-sine"]
    window = sci.design_window(case, fraction=0.35)

    def sim(**kwargs):
        return dict(case.evaluate(dict(kwargs), "simpson").outputs)

    variables = tuple(Variable(name, "continuous", lower=lo, upper=hi, unit=unit)
                      for name, lo, hi, unit in zip(window.names, window.lower_si, window.upper_si, window.unit))
    args = {name: name for name in window.names}
    problem = OptimizationProblem(
        id="e15-quadrature", variables=variables,
        objectives=(Objective("integral", ToolCall("sim.quadrature", args, {}, output="integral"), "minimize", "1"),),
        budget=Budget(max_evaluations=BUDGET),
        verification=VerificationPolicy(constraint_tol=1e-3, objective_rtol=1e-3, required=("constraints_satisfied",)))
    return problem, {"sim.quadrature": sim}, "integral"


CASES = (
    Case("heat", "Steady 1-D heat conduction (d=5, flux-capped)", True, _heat,
         lambda: float(sci.REGISTRY["e15.heat-1d-steady"].compute_reference().values["T_mid"])),
    Case("quadrature", "Sine-quadrature simulation (d=3)", False, _quadrature,
         lambda: float(sci.REGISTRY["e15.quadrature-sine"].compute_reference().values["integral"])),
    Case("hohmann", "Hohmann transfer Δv surrogate (d=2)", False, _hohmann,
         lambda: float(sci.REGISTRY["e15.surrogate-hohmann-dv"].compute_reference().values["dv_total"])),
)


# ------------------------------------------------------------------------------------------------ a cell
def run_cell(problem: OptimizationProblem, tools: Mapping[str, Callable[..., Any]], objective: str,
             solver_id: str, seed: int) -> dict:
    """One solver, one case, one seed: solve, then hand the candidate to the guard for re-evaluation."""
    solver = default_registry().get(solver_id)
    started = time.perf_counter()
    result = solver.solve(problem, budget=Budget(max_evaluations=BUDGET), seed=seed, tools=tools,
                          options=dict(BO_OPTIONS) if solver_id == BO_ARM else {})
    wall = time.perf_counter() - started
    if not result.x:  # a solver that declined or errored leaves no candidate; record it as not feasible
        return {"arm": solver_id, "seed": seed, "objective": float("inf"), "evaluations": int(result.evaluations),
                "feasible": False, "guard": "error", "wall_s": round(wall, 4),
                "termination": result.termination.value, "converged": False}
    report = verify_result(problem, result, tools=tools)
    recheck = problem.evaluate(result.x, tools)  # the guard's own re-measurement of the candidate
    feasible = bool(result.constraints_satisfied and report.statuses["constraints_satisfied"].outcome.value == "passed")
    return {"arm": solver_id, "seed": seed, "objective": float(recheck.objectives[objective]),
            "evaluations": int(result.evaluations), "feasible": feasible,
            "guard": report.verdict.value, "wall_s": round(wall, 4),
            "termination": result.termination.value, "converged": bool(result.solver_converged)}


def compatible_baseline_arms(problem: OptimizationProblem) -> tuple[str, ...]:
    """The E14 black-box baselines that actually accept this problem (CMA-ES refuses constraints)."""
    usable = {s.capability.solver_id for s in default_registry().compatible(problem)}
    return tuple(b for b in BASELINE_ARMS if b in usable)


# -------------------------------------------------------------------- the statistics (one sample set per test)
def _wilcoxon(diffs: list[float]) -> float:
    """Exact one-sided signed-rank test that the baseline is worse (diff = baseline - BO > 0)."""
    clean = [d for d in diffs if d != 0.0]
    if len(clean) < 6:
        return 1.0
    try:
        return float(stats.wilcoxon(clean, alternative="greater", method="exact", zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def _bootstrap_median_ci(diffs: list[float], resamples: int = 10000, seed: int = 1410) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(diffs, dtype=float)
    draw_idx = rng.integers(0, len(arr), size=(resamples, len(arr)))
    medians = np.median(arr[draw_idx], axis=1)
    return float(np.quantile(medians, 0.025)), float(np.quantile(medians, 0.975))


def _holm(pvals: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvals, key=lambda k: pvals[k])
    m, running, adjusted = len(ordered), 0.0, {}
    for rank, key in enumerate(ordered):
        running = max(running, (m - rank) * pvals[key])
        adjusted[key] = min(1.0, running)
    return adjusted


def compare_case(rows: list[dict], reference: float, baselines: tuple[str, ...]) -> dict:
    """One paired comparison per baseline, over this case's own seeds, with a single verdict each."""
    by_arm: dict[str, dict[int, dict]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[r["seed"]] = r
    bo = by_arm[BO_ARM]
    arms = (BO_ARM, *[b for b in baselines if b in by_arm])
    out: dict[str, Any] = {"arm_summary": {}, "comparisons": {}, "reference_objective": reference,
                           "baselines": [b for b in baselines if b in by_arm]}

    def summary(arm: str) -> dict:
        cells = list(by_arm[arm].values())
        objs = [c["objective"] for c in cells if c["feasible"]]
        return {"median_objective": statistics.median(objs) if objs else float("nan"),
                "median_objective_all": statistics.median([c["objective"] for c in cells]),
                "feasible_rate": sum(c["feasible"] for c in cells) / len(cells),
                "median_evaluations": statistics.median(c["evaluations"] for c in cells),
                "median_wall_s": statistics.median(c["wall_s"] for c in cells),
                "guard_passed_rate": sum(c["guard"] == "passed" for c in cells) / len(cells),
                "never_claims_convergence": not any(c["converged"] for c in cells)}

    for arm in arms:
        out["arm_summary"][arm] = summary(arm)

    raw_p: dict[str, float] = {}
    for baseline in [b for b in baselines if b in by_arm]:
        paired = [(seed, by_arm[baseline][seed], bo[seed]) for seed in SEEDS
                  if by_arm[baseline][seed]["feasible"] and bo[seed]["feasible"]]
        diffs = [b["objective"] - b0["objective"] for _, b, b0 in paired]  # >0 means BO lower (better)
        raw_p[baseline] = _wilcoxon(diffs)
        lo, hi = _bootstrap_median_ci(diffs) if diffs else (float("nan"),) * 2
        out["comparisons"][baseline] = {
            "n_paired_feasible": len(paired), "median_improvement": statistics.median(diffs) if diffs else float("nan"),
            "bootstrap_ci": [lo, hi], "bo_wins": sum(1 for d in diffs if d > 0), "bo_ties": sum(1 for d in diffs if d == 0)}
    adjusted = _holm(raw_p)
    for baseline, p in raw_p.items():
        out["comparisons"][baseline]["p_exact"] = p
        out["comparisons"][baseline]["p_holm"] = adjusted[baseline]
        beats = adjusted[baseline] < ALPHA
        keeps_feasible = out["arm_summary"][BO_ARM]["feasible_rate"] >= out["arm_summary"][baseline]["feasible_rate"] - 1e-9
        better_median = out["arm_summary"][BO_ARM]["median_objective"] <= out["arm_summary"][baseline]["median_objective"]
        out["comparisons"][baseline]["verdict"] = ("bo_better" if beats and better_median and keeps_feasible
                                                   else "tie" if better_median and keeps_feasible else "baseline_better")
    return out


# ------------------------------------------------------------------------------------------------ render
def _fmt(x: float) -> str:
    return "—" if x != x else f"{x:.4g}"


_SHORT = {BASELINE_ARMS[0]: "DE", BASELINE_ARMS[1]: "CMA-ES"}


def render(docs: list[dict], meta: dict) -> str:
    lines = ["# E15-05 Bayesian optimization vs the E14 black-box solvers, at one evaluation budget", "",
             f"Budget **{meta['budget']}** evaluations, **{len(meta['seeds'])}** paired seeds "
             f"({meta['seeds'][0]}…{meta['seeds'][-1]}), arms: Bayesian optimization plus the E14 black-box solvers "
             "that accept each problem (differential evolution always; CMA-ES only where its backend is installed and there are no constraints). "
             "Every objective call is a real simulation reached through a `ToolCall`; every final candidate is "
             "independently re-evaluated by the E14 verification guard before it is reported.", "",
             "Statistics follow E14C-08 (v4): one exact Wilcoxon test per (case, baseline) over that case's own "
             "seed set, Holm-adjusted within the case, and a paired bootstrap on the median difference. A case is "
             "never pooled with another to make a headline number.", "",
             "| case | arms | BO median | BO feas | per-baseline: median · p_holm · verdict |",
             "|---|---|---|---|---|"]
    for d in docs:
        s, c = d["summary"], d["compare"]
        cmp = c["comparisons"]
        cells = " · ".join(f"{_SHORT[b]} {_fmt(s[b]['median_objective'])} p={cmp[b]['p_holm']:.3g} "
                           f"{cmp[b]['verdict'].replace('_',' ')}" for b in c["baselines"])
        lines.append(f"| {d['case']} | {', '.join([_SHORT[b] for b in c['baselines']] or ['—'])} "
                     f"| {_fmt(s[BO_ARM]['median_objective'])} | {s[BO_ARM]['feasible_rate']:.0%} | {cells} |")
    for d in docs:
        s, c = d["summary"], d["compare"]
        cmp = c["comparisons"]
        lines += ["", f"## {d['case']}", "", d["detail"], "",
                  f"Reference (contract canonical point) objective: {_fmt(c['reference_objective'])}.", ""]
        for baseline in c["baselines"]:
            comp = cmp[baseline]
            lines.append(f"- **vs {_SHORT[baseline]}**: median improvement {_fmt(comp['median_improvement'])} "
                         f"[95% CI {_fmt(comp['bootstrap_ci'][0])}, {_fmt(comp['bootstrap_ci'][1])}] over "
                         f"{comp['n_paired_feasible']} paired-feasible seeds; exact p {comp['p_exact']:.3g}, "
                         f"Holm p {comp['p_holm']:.3g}; BO strictly better on {comp['bo_wins']}/{comp['n_paired_feasible']} "
                         f"paired seeds; {_SHORT[baseline]} feasible {s[baseline]['feasible_rate']:.0%}, BO feasible "
                         f"{s[BO_ARM]['feasible_rate']:.0%}. Verdict: **{comp['verdict'].replace('_',' ')}**.")
        lines.append(f"- BO never reported convergence on any seed: "
                     f"{'yes' if s[BO_ARM]['never_claims_convergence'] else 'NO — contract violated'}. "
                     f"Guard verdict passed on {s[BO_ARM]['guard_passed_rate']:.0%} of BO cells; median BO evaluation "
                     f"spend {s[BO_ARM]['median_evaluations']:.0f}/{meta['budget']}.")
    return "\n".join(lines) + "\n"


def main() -> int:
    global BUDGET, SEEDS  # noqa: PLW0603 — the module constants ARE the protocol; overrides are recorded in the doc
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(RESULTS / "e15_05_bayesian_optimization.json"))
    ap.add_argument("--seeds", default=None, help="comma-separated override of the paired seed set")
    ap.add_argument("--budget", type=int, default=BUDGET)
    args = ap.parse_args()
    if args.seeds:
        SEEDS = tuple(int(s) for s in args.seeds.split(","))
    if args.budget:
        BUDGET = args.budget

    t0 = time.perf_counter()
    docs, rows = [], []
    for case in CASES:
        problem, tools, objective = case.build()
        baselines = compatible_baseline_arms(problem)
        arms = (BO_ARM, *baselines)
        case_rows = []
        for seed in SEEDS:
            for arm in arms:
                cell = run_cell(problem, tools, objective, arm, seed)
                case_rows.append({**cell, "case": case.key})
        rows += case_rows
        compare = compare_case(case_rows, case.reference(), baselines)
        summary = compare["arm_summary"]
        docs.append({"case": case.title, "detail": f"{len(case_rows)} cells ({len(SEEDS)} seeds × {len(arms)} arms: "
                     f"{', '.join([_SHORT.get(a, 'BO') for a in arms])}) at budget {BUDGET}; the objective shown is "
                     f"the guard's re-measured value on the real simulation.",
                     "summary": summary, "compare": compare})
        print(f"[{case.key}] BO median {summary[BO_ARM]['median_objective']:.4g} "
              + " ".join(f"vs {_SHORT[b]} {summary[b]['median_objective']:.4g} "
                         f"(p_holm {compare['comparisons'][b]['p_holm']:.3g} {compare['comparisons'][b]['verdict']})"
                         for b in baselines))

    meta = {"budget": BUDGET, "seeds": list(SEEDS), "arms": [BO_ARM, *BASELINE_ARMS],
            "bo_options": BO_OPTIONS, "python": __import__("sys").version.split()[0],
            "numpy": np.__version__, "scipy": scipy.__version__, "wall_s": round(time.perf_counter() - t0, 1),
            "protocol": "e14c-08/v4 — one statistic per declared sample set, exact Wilcoxon + paired bootstrap, "
                        "Holm within case, guard re-evaluation of the final candidate"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"meta": meta, "cells": rows, "cases": [{"title": d["case"], "summary": d["summary"],
                                                     "compare": d["compare"]} for d in docs]}
    out.write_text(json.dumps(_jsonable(doc), indent=2) + "\n")
    (out.with_suffix(".md")).write_text(render(docs, meta))
    print(f"wrote {out} and {out.with_suffix('.md')}")
    return 0


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    raise SystemExit(main())
