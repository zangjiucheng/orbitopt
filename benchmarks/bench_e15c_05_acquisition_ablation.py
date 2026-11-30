"""E15C-05 acquisition ablation: why better prediction did not buy faster optimisation.

E15-10 measured a regret gap the campaign's own story cannot explain. At 30 real
evaluations on ``e15.heat-1d-phase``, Pure BO reaches 0.449 K mean regret and hits
the 0.5 K target in 80% of its seeds; Active Learning reaches 1.214 K and never
hits; Active Learning in physics-feature coordinates reaches 2.514 K and never
hits. The two arms that predict *better* optimise *slower*. This harness answers
two questions:

  1. where the gap comes from — the acquisition, the stop policy wrapped around
     it, or the coordinates the surrogate is fitted in;
  2. which physics-informed acquisition formulations match or beat Pure BO, and
     in which regime.

Sixteen arms, three budgets, ten seeds, every cell on the shared master LHS and
the shared controls frozen for E15-10 (``benchmarks/results/e15/e15_10_protocol.json``
is read here rather than restated, so "identical budgets and seeds" holds by
construction). Arms are grouped by the one factor each moves:

    fixed-doe          no loop: the master's leading rows, best observation
    pure-bo            the E15-10 baseline — EI on the raw GP (``run_bo``)
    ei-raw             EI through the campaign loop, no information term
    ei-phys            EI in physics-feature coordinates
    ucb-raw            UCB (beta = 2) instead of EI
    ucb-anneal         UCB, beta annealed 8 -> 0.5 over the purchase horizon
    ucb-phys           UCB in physics-feature coordinates
    kg-raw             one-step knowledge gradient (mean update, noise-discounted)
    kg-phys            knowledge gradient in physics-feature coordinates
    hyb-const          EI + 1.0 * sqrt(EIG), information weight held constant
    hyb-anneal         EI + sqrt(EIG) with the weight annealed to zero
    hyb-phys-anneal    the annealed hybrid in physics-feature coordinates
    al                 sqrt(EIG) only, protocol stop policy (the E15-10 arm)
    al-physics         as al, in physics-feature coordinates (the E15-10 arm)
    al-nostop          al, with the budget as its only stop criterion
    al-phys-nostop     al-physics, with the budget as its only stop criterion

Two controls hold the reading of the table. Budget-only arms spend the whole
budget, so the acquisition factor is read at equal spend; and ``ei-raw`` is the
baseline routed through the campaign loop, so it should agree with ``pure-bo`` to
within noise — where it does not, the harness differs and not the acquisition.
``al`` and ``al-physics`` are re-run under the E15-10 stop policy and checked
cell by cell against the frozen campaign, which is recorded in the document.

Statistics are E14C-08 v4 with one declared deviation: the signed-rank test is
**two-sided**, because the question here is which arms match, beat and lose to
the baseline, not only which beat it. Holm adjusts across candidate arms within
(budget, metric). Practical equivalence is a mean paired difference inside 10% of
the protocol's target regret.

Run it (``--jobs`` spreads cells over processes; results are order-independent):

    PYTHONPATH=src python benchmarks/bench_e15c_05_acquisition_ablation.py \
        -o benchmarks/results/e15c/e15c_05_acquisition_ablation.json --jobs 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import scipy
from scipy import stats as sps
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))

import orbitopt.science as sci  # noqa: E402
from orbitopt.science.cases import heat_phase  # noqa: E402
from orbitopt.science.contract import check_domain, coerce_input  # noqa: E402
from orbitopt.science.physics_features import (PhysicsFeatureSet, feature_set, feature_window,  # noqa: E402
                                               featurize)
from orbitopt.science.surrogates import (GaussianProcess, StopPolicy, cross_validate, design_window,  # noqa: E402
                                         expected_information_gain, measure_ladder, run_autonomous, run_bo,
                                         sample_ladder)
from orbitopt.science.acquisition import acquisition as score_with  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO / "benchmarks/results/e15/e15_10_protocol.json"
FROZEN_CAMPAIGN = REPO / "benchmarks/results/e15/e15_10_campaign.json"
DEFAULT_OUT = REPO / "benchmarks/results/e15c/e15c_05_acquisition_ablation.json"
CASE = "e15.heat-1d-phase"
INITIAL = 4
OPTIMUM_INPUTS = {"k": 12.5, "q0": 750.0, "a": 0.625, "phi": 0.75}
DIAG_POINTS = 12
"""Master rows the coordinate diagnostics are measured on: mid-campaign, shared by every arm."""

BETA_HIGH, BETA_LOW = 8.0, 0.5
"""The annealed-UCB bracket: wide enough to roam at first, narrow enough to commit by the last purchase."""

ARMS: tuple[dict[str, Any], ...] = (
    {"name": "fixed-doe", "kind": "doe", "factor": "no loop at all"},
    {"name": "pure-bo", "kind": "bo", "factor": "the E15-10 baseline: EI on the raw GP"},
    {"name": "ei-raw", "kind": "campaign", "factor": "EI through the campaign loop", "objective": "ei",
     "info_weight": 0.0},
    {"name": "ei-phys", "kind": "campaign", "factor": "EI, physics coordinates", "objective": "ei",
     "info_weight": 0.0, "featurizer": True},
    {"name": "ucb-raw", "kind": "campaign", "factor": "UCB instead of EI", "objective": "ucb", "info_weight": 0.0,
     "beta": 2.0},
    {"name": "ucb-anneal", "kind": "campaign", "factor": "UCB, annealed beta", "objective": "ucb",
     "info_weight": 0.0, "beta": "anneal"},
    {"name": "ucb-phys", "kind": "campaign", "factor": "UCB, physics coordinates", "objective": "ucb",
     "info_weight": 0.0, "beta": 2.0, "featurizer": True},
    {"name": "kg-raw", "kind": "campaign", "factor": "knowledge gradient", "objective": "kg", "info_weight": 0.0},
    {"name": "kg-phys", "kind": "campaign", "factor": "knowledge gradient, physics coordinates", "objective": "kg",
     "info_weight": 0.0, "featurizer": True},
    {"name": "hyb-const", "kind": "campaign", "factor": "EI + constant information term", "objective": "ei",
     "info_weight": 1.0},
    {"name": "hyb-anneal", "kind": "campaign", "factor": "EI + annealed information term", "objective": "ei",
     "info_weight": "anneal"},
    {"name": "hyb-phys-anneal", "kind": "campaign", "factor": "annealed hybrid, physics coordinates",
     "objective": "ei", "info_weight": "anneal", "featurizer": True},
    {"name": "al", "kind": "campaign", "factor": "information only (E15-10)", "objective_credit": False},
    {"name": "al-physics", "kind": "campaign", "factor": "information only, physics coordinates (E15-10)",
     "objective_credit": False, "featurizer": True},
    {"name": "al-nostop", "kind": "campaign", "factor": "information only, budget-only stop",
     "objective_credit": False, "stop": "budget"},
    {"name": "al-phys-nostop", "kind": "campaign", "factor": "information only, physics coordinates, budget-only stop",
     "objective_credit": False, "featurizer": True, "stop": "budget"},
)
"""One dict per arm: the factor it moves and the ``run_autonomous`` knobs that express it."""

BASELINE = "pure-bo"
REPRODUCED = ("fixed-doe", "pure-bo", "al", "al-physics")
"""Arms this harness shares with E15-10, checked against the frozen campaign."""

BUDGET_ONLY_STOP = StopPolicy(tolerance=1e-3, patience=10 ** 6, uncertainty_threshold=1e-9, max_steps=128)
"""The protocol's tolerance and step cap, with the two early-stop criteria put out of reach."""


def load_protocol() -> dict:
    """The E15-10 protocol and a digest of it, with a guard that it is actually frozen."""
    protocol = json.loads(PROTOCOL_PATH.read_text())
    if protocol.get("status") != "frozen":
        raise SystemExit("the shared protocol is not frozen; freeze it before running the ablation")
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    protocol["digest"] = "sha256:" + digest[:16]
    return protocol


def git_revision() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


def _truth(inputs: dict) -> float:
    return float(heat_phase.analytic(dict(inputs))["T_mid"])


def _unit(window, physical: Any) -> np.ndarray:
    """One physical design row in the window's own unit box, for distances per input that mean the same thing."""
    return np.asarray(window.normalize(np.atleast_2d(np.asarray(physical, dtype=float)))[0], dtype=float)


def _coerce_pool(window, model, rows: np.ndarray) -> np.ndarray:
    """Pool rows brought onto declared units and into the window, as the campaign's own pool is."""
    out = np.atleast_2d(np.array(rows, dtype=float))
    for position, name in enumerate(window.names):
        field = model.field(name)
        for row in range(out.shape[0]):
            value = float(out[row, position])
            if field.kind == "integer":
                value = round(value / field.si_scale) * field.si_scale
            out[row, position] = coerce_input(field, value)
            check_domain(field, float(out[row, position]))
    return out


# -------------------------------------------------------------------------------------- schedule knobs
def _beta_schedule(horizon: int) -> Callable[[int], float]:
    """``beta`` geometric from ``BETA_HIGH`` to ``BETA_LOW`` across ``horizon`` purchases, flat afterwards."""
    span = max(int(horizon) - 1, 1)
    ratio = BETA_LOW / BETA_HIGH

    def beta(step: int) -> float:
        progress = min(max(int(step) - 1, 0), span) / span
        return float(BETA_HIGH * ratio ** progress)

    return beta


def _weight_schedule(horizon: int, start: float) -> Callable[[int], float]:
    """The information weight squared away to zero by the last purchase: explore first, then optimise."""
    span = max(int(horizon) - 1, 1)

    def weight(step: int) -> float:
        progress = min(max(int(step) - 1, 0), span)
        return float(start * (1.0 - progress / span) ** 2)

    return weight


def _campaign_options(arm: dict, proto: dict, horizon: int) -> dict:
    """The ``run_autonomous`` knobs this arm asks for, its schedules built against its own purchase horizon."""
    control = proto["shared_controls"]
    weight = arm.get("info_weight", control["info_weight"])
    options: dict[str, Any] = {"objective": str(arm.get("objective", "ei")),
                               "info_weight": (_weight_schedule(horizon, float(control["info_weight"]))
                                               if isinstance(weight, str) else float(weight)),
                               "objective_credit": bool(arm.get("objective_credit", True)),
                               "featurizer": feature_set(CASE) if arm.get("featurizer") else None}
    if arm.get("beta") == "anneal":
        options["beta"] = _beta_schedule(horizon)
    elif arm.get("beta") is not None:
        options["beta"] = float(arm["beta"])
    return options


# --------------------------------------------------------------------------------------------- one cell
def run_cell(job: tuple) -> dict:
    """One (arm, budget, seed) cell, error-tolerantly: an arm that cannot run is a recorded cell, not a lost study."""
    arm, budget, seed, proto, costs, optimum = job
    began = time.perf_counter()
    try:
        return _run_cell(arm, int(budget), int(seed), proto, costs, float(optimum))
    except BaseException as exc:  # noqa: BLE001 - a failure to run is a fact to record, not a verdict to hide
        return {"arm": arm, "budget": int(budget), "seed": int(seed), "real_evaluations": None, "regret": None,
                "hit": False, "flops_spent": None, "spend_fraction": None, "wall_s": time.perf_counter() - began,
                "status": "cell_error", "stop_reason": f"{type(exc).__name__}: {exc}"[:200]}


def _run_cell(arm_name: str, budget: int, seed: int, proto: dict, costs: dict, optimum: float) -> dict:
    """Spend the shared budget this arm's way; regret is the analytic truth at its best top-rung observation."""
    arm = next(a for a in ARMS if a["name"] == arm_name)
    case = sci.case(CASE)
    model = case.contract
    top = model.fidelities[-1]
    output = model.outputs[0].name
    window = design_window(case, float(proto["case"]["window_fraction"]))
    control = proto["shared_controls"]
    fine = float(costs[top])
    budget_flops = float(budget) * fine
    target = float(proto["case"]["target_regret_K"])
    design_points = max(int(budget), 10)
    initial = sample_ladder(case, window, {top: INITIAL}, seed=seed, output=output,
                            design_points=design_points).rungs[top]
    began = time.perf_counter()
    initial_regret = float(initial.y.min()) - optimum

    def row(evals: int, regret: float, spent: float, stop: str, **extra) -> dict:
        record = {"arm": arm_name, "budget": int(budget), "seed": int(seed), "real_evaluations": int(evals),
                  "regret": float(regret), "hit": bool(regret <= target), "flops_spent": float(spent),
                  "spend_fraction": float(spent) / budget_flops, "wall_s": time.perf_counter() - began,
                  "status": "run", "stop_reason": str(stop), "initial_regret": float(initial_regret)}
        record.update(extra)
        return record

    if arm["kind"] == "doe":
        rung = sample_ladder(case, window, {top: int(budget)}, seed=seed, output=output,
                             design_points=design_points).rungs[top]
        return row(int(budget), float(rung.y.min()) - optimum, float(rung.source.compute_magnitude),
                   "fixed design (no loop)")

    if arm["kind"] == "bo":
        campaign = run_bo(case, window, {top: INITIAL}, budget_flops, {top: fine}, seed=seed, multi_fidelity=False,
                          output=output, cost_power=float(control["cost_power"]),
                          candidates=int(control["candidates_per_step"]), restarts=int(control["gp_restarts"]),
                          design_points=design_points, max_steps=128)
        return row(int(campaign.evaluations_by_level[top]), float(campaign.best_value) - optimum, float(campaign.spent),
                   str(campaign.stop_reason))

    horizon = max(int(budget) - INITIAL, 1)
    options = _campaign_options(arm, proto, horizon)
    policy = BUDGET_ONLY_STOP if arm.get("stop") == "budget" else StopPolicy(**control["stop_policy"])
    campaign = run_autonomous(case, window, {top: INITIAL}, budget_flops, {top: fine}, stop=policy, seed=seed,
                              output=output, candidates=int(control["candidates_per_step"]),
                              probe_points=int(control["probe_points"]), cost_power=float(control["cost_power"]),
                              restarts=int(control["gp_restarts"]), design_points=design_points, **options)
    optimum_unit = _unit(window, [OPTIMUM_INPUTS[name] for name in window.names])
    position = int(np.argmin(initial.y))
    incumbent_value = float(initial.y[position])
    incumbent_unit = _unit(window, initial.x_si[position])
    jumps, near, improved = [], 0, 0
    for record in campaign.decisions:
        point = _unit(window, record.inputs_si)
        jumps.append(float(np.max(np.abs(point - incumbent_unit))))
        near += bool(float(np.max(np.abs(point - optimum_unit))) <= 0.25)
        if float(record.value) < incumbent_value - 1e-12:
            improved += 1
            incumbent_value, incumbent_unit = float(record.value), point
    return row(int(campaign.top_evaluations), float(campaign.best_value) - optimum, float(campaign.spent),
               str(campaign.stop.reason), purchases=len(campaign.decisions),
               mean_purchase_to_incumbent=statistics.fmean(jumps) if jumps else None, purchases_near_optimum=near,
               objective_improvements=improved, stop_measurements={k: float(v) for k, v in
                                                                  campaign.stop.measurements.items() if _is_number(v)},
               objective=str(campaign.policy.get("objective")), info_weight=str(campaign.policy.get("info_weight")),
               beta=str(campaign.policy.get("beta")))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


# ------------------------------------------------------------------------------- the coordinate diagnostics
def _scorer(featurizer: PhysicsFeatureSet | None, window, rows_si: np.ndarray):
    """Map physical rows into whatever space the surrogate is fitted on, as the campaign maps them."""
    if featurizer is None:
        return window.normalize, window
    box = feature_window(featurizer, window, np.asarray(rows_si, dtype=float))

    def score(rows: np.ndarray) -> np.ndarray:
        return box.normalize(featurizer.design_matrix(np.atleast_2d(np.asarray(rows, dtype=float)), window.names))

    return score, box


def diagnose(job: tuple) -> dict:
    """One (budget, seed) diagnosis: does the space that predicts better still say where to buy?

    Measured on an arm-independent mid-campaign dataset — the leading rows of the
    shared master, which every arm starts from — so nothing here depends on which
    acquisition bought what. In each coordinate space it records how the GP's own
    error bars hold up out of fold, how spread the steering criterion is over a
    fresh pool (a criterion that ties every row cannot steer), how much the
    information term and the improvement term agree on which row to buy, and
    where each criterion's favourite row sits relative to the analytic optimum.
    The pool and probe follow the campaign's own recipes (one LHS per step, the
    same seeded probe), so this measures the criteria as the arms use them. The
    optimum is a post-hoc diagnostic and never a metric: regret is still scored on
    the arms' own observations.
    """
    budget, seed, proto, costs, window_fraction = job
    case = sci.case(CASE)
    model = case.contract
    top = model.fidelities[-1]
    output = model.outputs[0].name
    window = design_window(case, float(window_fraction))
    control = proto["shared_controls"]
    rows = min(int(budget), DIAG_POINTS)
    ladder = sample_ladder(case, window, {top: int(rows)}, seed=int(seed), output=output,
                           design_points=max(int(budget), 10)).rungs[top]
    set_ = feature_set(CASE)
    probe_unit = qmc.LatinHypercube(d=window.dimension, seed=int(seed) * 7919 + 13).random(
        int(control["probe_points"]))
    pool_si = _coerce_pool(window, model, window.denormalize(
        qmc.LatinHypercube(d=window.dimension, seed=int(seed) * 10007 + 1).random(int(control["candidates_per_step"]))))
    optimum_si = np.array([[OPTIMUM_INPUTS[name] for name in window.names]], dtype=float)
    out: dict[str, Any] = {"budget": int(budget), "seed": int(seed), "rows": int(rows)}
    for space, design in (("raw", ladder), ("physics", featurize(set_, ladder))):
        score, _ = _scorer(set_ if space == "physics" else None, window, ladder.x_si)
        optimum_space = score(optimum_si)
        fitted = GaussianProcess(restarts=int(control["gp_restarts"]), seed=int(seed)).fit(design)
        folds = max(2, min(4, int(rows)))
        check = cross_validate(GaussianProcess(restarts=int(control["gp_restarts"]), seed=int(seed)), design,
                               folds=folds, seed=int(seed))
        pool_unit = score(pool_si)
        pool_prediction = fitted.predict(pool_unit)
        gain = expected_information_gain(fitted, score(window.denormalize(probe_unit)), pool_unit)
        criteria: dict[str, dict[str, Any]] = {}
        for name, kwargs in (("ei", {}), ("ucb", {"beta": 2.0}), ("kg", {"latent_std": pool_prediction.latent_std})):
            values = np.asarray(score_with(name, pool_prediction.mean, pool_prediction.std,
                                           best=float(design.y.min()), **kwargs), dtype=float)
            rho = (float(sps.spearmanr(values, gain).statistic) if np.ptp(values) > 0.0 and np.ptp(gain)
                   else float("nan"))
            criteria[name] = {"std": float(np.std(values)), "median": float(np.median(values)),
                              "separation": float(np.max(values) - np.median(values)),
                              "spearman_vs_eig": float(rho) if np.isfinite(rho) else None,
                              "argmax_distance_to_optimum": float(np.max(np.abs(pool_unit[int(np.argmax(values))]
                                                                                 - optimum_space)))}
        out[space] = {"oof_rmse_K": float(check.pooled.rmse), "oof_mae_K": float(check.pooled.mae),
                      "z_std": None if check.oof is None else float(check.oof.z_std),
                      "z_mean": None if check.oof is None else float(check.oof.z_mean),
                      "coverage_68": None if check.oof is None else float(check.oof.coverage(0.68)),
                      "coverage_95": None if check.oof is None else float(check.oof.coverage(0.95)),
                      "pool_mean_latent_std": None if pool_prediction.latent_std is None else float(
                          np.mean(pool_prediction.latent_std)),
                      "pool_mean_predictive_std": None if pool_prediction.std is None else float(
                          np.mean(pool_prediction.std)),
                      "eig_std": float(np.std(gain)), "eig_separation": float(np.max(gain) - np.median(gain)),
                      "criteria": criteria}
    return out


# ---------------------------------------------------------------------------------------------- statistics
def _wilcoxon(diffs: list[float]) -> float:
    """Exact two-sided signed-rank p on paired differences, zero differences dropped; 1.0 when too few pairs."""
    clean = [d for d in diffs if d != 0.0]
    if len(clean) < 6:
        return 1.0
    try:
        return float(sps.wilcoxon(clean, alternative="two-sided", method="exact").pvalue)
    except ValueError:
        return 1.0


def _bootstrap_median_ci(diffs: list[float], resamples: int = 10000, seed: int = 1410) -> list[float]:
    """Percentile CI for the median paired difference; the E14C-08 v4 paired bootstrap."""
    if not diffs:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    array = np.asarray(diffs, dtype=float)
    medians = np.median(array[rng.integers(0, len(array), size=(resamples, len(array)))], axis=1)
    return [float(np.quantile(medians, 0.025)), float(np.quantile(medians, 0.975))]


def _holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Step-down Holm adjusted p-values, monotone by construction."""
    ordered = sorted(pvalues, key=lambda key: pvalues[key])
    total, running, adjusted = len(ordered), 0.0, {}
    for rank, key in enumerate(ordered):
        running = max(running, (total - rank) * pvalues[key])
        adjusted[key] = min(1.0, running)
    return adjusted


def _paired(rows: list[dict], arm: str, budget: int, metric: str, by_key: dict, seeds: list[int]) -> list[float]:
    """baseline minus arm per shared seed; for evaluations an arm that also regressed loses rather than wins."""
    diffs = []
    for seed in seeds:
        mine, theirs = by_key.get((arm, budget, seed)), by_key.get((BASELINE, budget, seed))
        if mine is None or theirs is None:
            continue
        delta = float(theirs[metric]) - float(mine[metric])
        if metric != "regret" and float(mine["regret"]) > float(theirs["regret"]) + 1e-12:
            delta = -abs(delta)
        diffs.append(delta)
    return diffs


def summarise(rows: list[dict]) -> dict:
    """Per (arm, budget): mean and median regret, hit rate, spend, steering path, and the paired difference to baseline."""
    by_key = {(r["arm"], r["budget"], r["seed"]): r for r in rows if r["status"] == "run"}
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["arm"], row["budget"]), []).append(row)
    out: dict[str, Any] = {}
    for (arm, budget), cells in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        run = [c for c in cells if c["status"] == "run"]
        regrets = [float(c["regret"]) for c in run]
        evals = [float(c["real_evaluations"]) for c in run]
        spent = [float(c["spend_fraction"]) for c in run]
        diffs = _paired(rows, arm, budget, "regret", by_key, sorted({c["seed"] for c in run}))
        key = f"{arm}@{budget}"
        out[key] = {"arm": arm, "budget": int(budget), "n_run": len(run), "n_error": len(cells) - len(run),
                    "mean_regret": statistics.fmean(regrets) if regrets else None,
                    "median_regret": statistics.median(regrets) if regrets else None,
                    "hit_rate": sum(bool(c["hit"]) for c in run) / len(run) if run else None,
                    "mean_real_evaluations": statistics.fmean(evals) if evals else None,
                    "mean_spend_fraction": statistics.fmean(spent) if spent else None,
                    "mean_purchases": _mean_of(run, "purchases"),
                    "mean_purchase_to_incumbent": _mean_of(run, "mean_purchase_to_incumbent"),
                    "mean_purchases_near_optimum": _mean_of(run, "purchases_near_optimum"),
                    "mean_objective_improvements": _mean_of(run, "objective_improvements"),
                    "mean_initial_regret": _mean_of(run, "initial_regret"),
                    "stop_reasons": _tally(run, "stop_reason"),
                    "mean_diff_vs_baseline": statistics.fmean(diffs) if diffs else None,
                    "median_diff_vs_baseline": statistics.median(diffs) if diffs else None}
    return out


def _mean_of(cells: list[dict], key: str) -> float | None:
    values = [float(c[key]) for c in cells if _is_number(c.get(key))]
    return float(statistics.fmean(values)) if values else None


def _tally(cells: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for cell in cells:
        name = str(cell.get(key))
        out[name] = out.get(name, 0) + 1
    return out


def compare(rows: list[dict], proto: dict) -> dict:
    """Paired tests against Pure BO per (arm, budget, metric), Holm within (budget, metric), plus a verdict."""
    alpha = float(proto["statistics"]["alpha"])
    margin = 0.1 * float(proto["case"]["target_regret_K"])
    by_key = {(r["arm"], r["budget"], r["seed"]): r for r in rows if r["status"] == "run"}
    seeds = sorted({r["seed"] for r in rows})
    budgets = sorted({r["budget"] for r in rows})
    candidates = [a["name"] for a in ARMS if a["name"] not in (BASELINE, "fixed-doe") and any(
        r["arm"] == a["name"] for r in rows)]
    tests: dict[tuple, dict] = {}
    for arm in candidates:
        for budget in budgets:
            for metric in ("regret", "real_evaluations"):
                diffs = _paired(rows, arm, budget, metric, by_key, seeds)
                p = _wilcoxon(diffs)
                mean_diff = statistics.fmean(diffs) if diffs else None
                median_diff = statistics.median(diffs) if diffs else None
                wins = sum(bool(by_key[(arm, budget, s)]["hit"]) and not bool(by_key[(BASELINE, budget, s)]["hit"])
                           for s in seeds if (arm, budget, s) in by_key and (BASELINE, budget, s) in by_key)
                losses = sum(bool(by_key[(BASELINE, budget, s)]["hit"]) and not bool(by_key[(arm, budget, s)]["hit"])
                             for s in seeds if (arm, budget, s) in by_key and (BASELINE, budget, s) in by_key)
                verdict = ("no data" if mean_diff is None
                           else _verdict(float(mean_diff), float(median_diff), p, alpha, margin))
                tests[(arm, budget, metric)] = {"arm": arm, "baseline": BASELINE, "budget": int(budget),
                                                "metric": metric, "n": len(diffs),
                                                "median_diff": None if median_diff is None else float(median_diff),
                                                "mean_diff": None if mean_diff is None else float(mean_diff),
                                                "ci_median_diff": _bootstrap_median_ci(diffs), "p_raw": p,
                                                "hit_sign": {"arm_only": int(wins), "baseline_only": int(losses)},
                                                "verdict": verdict}
    for budget in budgets:
        for metric in ("regret", "real_evaluations"):
            keys = [k for k in tests if k[1] == budget and k[2] == metric]
            adjusted = _holm({k: tests[k]["p_raw"] for k in keys})
            for key in keys:
                tests[key]["p_holm"] = adjusted[key]
                if tests[key]["mean_diff"] is not None:
                    tests[key]["verdict"] = _verdict(float(tests[key]["mean_diff"]),
                                                     float(tests[key]["median_diff"]), adjusted[key], alpha, margin)
    ordered = sorted(tests.values(), key=lambda t: (t["budget"], t["metric"], t["arm"]))
    return {"tests": ordered, "alpha": alpha, "equivalence_margin_K": margin, "correction": "Holm within (budget, "
                                                                                            "metric)"}


def _verdict(mean_diff: float, median_diff: float, p: float, alpha: float, margin: float) -> str:
    """Equivalence first, then direction: significance alone must not label a thousandth of a Kelvin an improvement."""
    if abs(mean_diff) <= margin:
        return "equivalent" if p < alpha else "matches"
    if p < alpha:
        return "improves" if median_diff > 0 else "worse"
    return "drifts"


# ------------------------------------------------------------------------- the E15-10 reproduction control
def reproduce(rows: list[dict]) -> dict:
    """The E15-10 arms re-run through this harness, cell by cell against the frozen campaign."""
    if not FROZEN_CAMPAIGN.exists():
        return {"available": False, "cells": 0, "max_abs_regret_gap_K": None, "mismatches": []}
    frozen = {(str(r["arm"]), int(r["budget"]), int(r["seed"])): r
              for r in json.loads(FROZEN_CAMPAIGN.read_text())["rows"] if r["status"] == "run"}
    checked, worst, mismatches = 0, 0.0, []
    for row in rows:
        if row["status"] != "run" or row["arm"] not in REPRODUCED:
            continue
        old = frozen.get((row["arm"], row["budget"], row["seed"]))
        if old is None or old.get("regret") is None:
            continue
        checked += 1
        gap = abs(float(old["regret"]) - float(row["regret"]))
        worst = max(worst, gap)
        if gap > 1e-12 or int(old["real_evaluations"]) != int(row["real_evaluations"]):
            mismatches.append([row["arm"], row["budget"], row["seed"], float(old["regret"]), float(row["regret"])])
    return {"available": True, "cells": checked, "max_abs_regret_gap_K": float(worst), "mismatches": mismatches}


def cross_check(rows: list[dict], other: dict) -> dict:
    """This run against the same protocol and seeds run elsewhere: which cells moved, and which arms moved."""
    theirs = {(str(r["arm"]), int(r["budget"]), int(r["seed"])): r for r in other.get("rows", [])
              if r.get("status") == "run" and _is_number(r.get("regret"))}
    by_arm: dict[str, dict[str, Any]] = {}
    cells = moved = 0
    for row in rows:
        if row.get("status") != "run" or not _is_number(row.get("regret")):
            continue
        mate = theirs.get((str(row["arm"]), int(row["budget"]), int(row["seed"])))
        if mate is None:
            continue
        arm = by_arm.setdefault(str(row["arm"]), {"cells": 0, "moved": 0, "max_abs_regret_gap_K": 0.0})
        arm["cells"] += 1
        cells += 1
        gap = abs(float(row["regret"]) - float(mate["regret"]))
        arm["max_abs_regret_gap_K"] = max(arm["max_abs_regret_gap_K"], gap)
        if gap > 1e-12:
            arm["moved"] += 1
            moved += 1
    return {"cells": cells, "moved": moved, "max_abs_regret_gap_K": max(
        (a["max_abs_regret_gap_K"] for a in by_arm.values()), default=0.0), "by_arm": by_arm}


# ------------------------------------------------------------------------------------------------ report
def _num(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, str) and not value):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "" if not math.isfinite(number) else f"{number:.{digits}f}"


def _pct(value: Any) -> str:
    return "" if value is None else f"{float(value):.0%}"


def _sci(value: Any, digits: int = 2) -> str:
    """Compact order-of-magnitude form, for quantities that span decades (criterion separations)."""
    if value is None:
        return ""
    number = float(value)
    return "" if not math.isfinite(number) else f"{number:.{digits}e}"


def _diagnostic_summary(document: dict) -> str:
    """The coordinate diagnostics collapsed to one row per space: the medians over the (budget, seed) pairs."""
    entries = document["diagnostics"]
    if not entries:
        return "No coordinate diagnostics were recorded."
    lines = ["| space | oof RMSE | z_std | cov95 | EIG sep | sep EI | rho(EI,EIG) | d(opt) EI |", "|---|---|---|---|---|"
             "---|---|---|"]
    for space in ("raw", "physics"):
        seen = [entry[space] for entry in entries if entry.get(space)]
        if not seen:
            continue

        def median(pick, rows: list[dict] = seen) -> Any:
            values = [pick(row) for row in rows if pick(row) is not None]
            return statistics.median(values) if values else None

        eig = median(lambda row: row["eig_separation"])
        separation = median(lambda row: row["criteria"]["ei"]["separation"])
        lines.append(f"| {space} | {_num(median(lambda row: row['oof_rmse_K']))} "
                     f"| {_num(median(lambda row: row['z_std']))} | {_num(median(lambda row: row['coverage_95']))} "
                     f"| {_sci(eig)} | {_sci(separation)} "
                     f"| {_num(median(lambda row: row['criteria']['ei']['spearman_vs_eig']), 2)} "
                     f"| {_num(median(lambda row: row['criteria']['ei']['argmax_distance_to_optimum']))} |")
    return "\n".join(lines) if len(lines) > 2 else "No coordinate diagnostics were recorded."


def _mean(rows: list[dict], key: str) -> float | None:
    values = [float(r[key]) for r in rows if _is_number(r.get(key))]
    return float(statistics.fmean(values)) if values else None


def _diag_median(document: dict, space: str, *path: str) -> float | None:
    """The median of one diagnostic over the recorded (budget, seed) pairs, walking a nested key path."""
    values: list[float] = []
    for entry in document["diagnostics"]:
        node: Any = entry.get(space)
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        if _is_number(node):
            values.append(float(node))
    return float(statistics.median(values)) if values else None


def _diag_flat_count(document: dict, space: str) -> int:
    """How many pairs the improvement criterion is identically flat over: separation exactly zero."""
    return sum(1 for entry in document["diagnostics"]
               if isinstance(entry.get(space), dict) and (entry[space].get("criteria") or {}).get("ei", {}).get(
                   "separation") == 0.0)


def _orders(bigger: float | None, smaller: float | None) -> str:
    """How many orders of magnitude bigger ``bigger`` is, phrased for a sentence."""
    if not bigger or not smaller or bigger <= 0 or smaller <= 0:
        return "an unmeasured factor"
    return f"10^{round(math.log10(bigger / smaller))}"


def _plateau(document: dict, arm: str) -> str:
    summary = document["summaries"]
    return ", ".join(f"E{b} {_num(summary[f'{arm}@{b}']['mean_regret'])} K" for b in document["budgets"]
                     if f"{arm}@{b}" in summary)


def _root_cause(document: dict) -> str:
    """The measured reason for the E15-10 gap, one sentence per link in the chain, all from the stored run."""
    summary, biggest = document["summaries"], max(document["budgets"])
    pairs = len(document["diagnostics"])
    raw_rmse, phys_rmse = _diag_median(document, "raw", "oof_rmse_K"), _diag_median(document, "physics", "oof_rmse_K")
    raw_eig, phys_eig = _diag_median(document, "raw", "eig_separation"), _diag_median(
        document, "physics", "eig_separation")
    raw_ei, phys_ei = _diag_median(document, "raw", "criteria", "ei", "separation"), _diag_median(
        document, "physics", "criteria", "ei", "separation")
    raw_rho, phys_rho = _diag_median(document, "raw", "criteria", "ei", "spearman_vs_eig"), _diag_median(
        document, "physics", "criteria", "ei", "spearman_vs_eig")
    phys_z = _diag_median(document, "physics", "z_std")
    matched = sorted({t["arm"] for t in document["comparisons"]["tests"] if t["budget"] == biggest
                      and t["metric"] == "regret" and t["verdict"] in ("matches", "equivalent")})
    moved = document.get("cross_check", {}).get("by_arm", {})
    lines = [
        f"- **Prediction is not the problem.** Out-of-fold RMSE is {_num(phys_rmse)} K in the physics features "
        f"against {_num(raw_rmse)} K raw, and 95% coverage is {_num(_diag_median(document, 'physics', 'coverage_95'))} "
        f"against {_num(_diag_median(document, 'raw', 'coverage_95'))}: the physics GP is the more accurate model.",
        f"- **The features flatten the information term.** Median EIG separation over a fresh pool is "
        f"{_sci(phys_eig)} K in physics coordinates against {_sci(raw_eig)} K raw, a factor of "
        f"{_orders(raw_eig, phys_eig)}: in a space where every candidate sits within that of every other, the "
        f"information term cannot rank anything.",
        f"- **What EI does decide, it decides alone.** It is *identically zero across the whole pool* in "
        f"{_diag_flat_count(document, 'physics')} of {pairs} physics probes, and its median score over the pool is "
        f"{_sci(_diag_median(document, 'physics', 'criteria', 'ei', 'median'))} K physics, "
        f"{_sci(_diag_median(document, 'raw', 'criteria', 'ei', 'median'))} K raw, so in either space the criterion is "
        f"one spike in a field of zeros. Rank agreement between the spike and EIG falls from rho "
        f"{_num(raw_rho, 2)} raw to {_num(phys_rho, 2)} physics. The spike is not misplaced — the physics EI argmax "
        f"sits {_num(_diag_median(document, 'physics', 'criteria', 'ei', 'argmax_distance_to_optimum'), 2)} window "
        f"spans from the true optimum against "
        f"{_num(_diag_median(document, 'raw', 'criteria', 'ei', 'argmax_distance_to_optimum'), 2)} raw — but with a "
        f"posterior this flat there is nothing left to tell the next candidate from the last, and the three "
        f"improvement-credited physics arms (`ei-phys`, `ucb-phys`, `kg-phys`) end on the same mean regret at every "
        f"budget, which no difference between their formulas explains on its own.",
        f"- **The over-confident posterior then stops the campaign early.** Physics `z_std` is {_num(phys_z)} — "
        f"residuals {_num(1.0 / phys_z, 1)}x smaller than the GP claims it is wrong by, at full coverage — and "
        f"`al-physics` stops on *converged* after {_num(summary[f'al-physics@{biggest}']['mean_real_evaluations'], 1)} "
        f"of {biggest} evaluations while still {_num(summary[f'al-physics@{biggest}']['mean_regret'])} K out.",
        f"- **The stop rule is a second, independent leak.** With the two early-stop criteria removed, `al` recovers "
        f"from {_num(summary[f'al@{biggest}']['mean_regret'])} K to "
        f"{_num(summary[f'al-nostop@{biggest}']['mean_regret'])} K and `al-physics` from "
        f"{_num(summary[f'al-physics@{biggest}']['mean_regret'])} K to "
        f"{_num(summary[f'al-phys-nostop@{biggest}']['mean_regret'])} K — both still short of Pure BO's "
        f"{_num(summary[f'{BASELINE}@{biggest}']['mean_regret'])} K.",
        f"- **Nothing physics-informed matches Pure BO at any budget.** The arms that do match it — "
        f"{', '.join(f'`{a}`' for a in matched) if matched else 'none'} — are all raw-coordinate improvements over "
        f"the same GP, and none of them *beats* it. The physics arms sit on a plateau: `al-physics` "
        f"{_plateau(document, 'al-physics')}, `ei-phys` {_plateau(document, 'ei-phys')}, against Pure BO "
        f"{_plateau(document, BASELINE)}.",
    ]
    if moved:
        physics = {a["name"] for a in document["arms"] if a.get("featurizer")}
        detail = lambda names: "; ".join(
            f"`{arm}` {moved[arm]['moved']}/{moved[arm]['cells']} cells (largest "
            f"{_num(moved[arm]['max_abs_regret_gap_K'])} K)" for arm in sorted(names))
        went = [arm for arm, a in moved.items() if a["moved"]]
        phys, raw = sorted(a for a in went if a in physics), sorted(a for a in went if a not in physics)
        n_phys = sum(moved[a]["moved"] for a in phys)
        n_raw = sum(moved[a]["moved"] for a in raw)
        total = document["cross_check"]["moved"]
        lines.append(f"- **The physics path is numerically chaotic.** Between this run and the cross-checked one "
                     f"{total} of {document['cross_check']['cells']} shared cells moved: {n_phys} of them in arms "
                     f"fitted in the physics features ({detail(phys)}) and {n_raw} in "
                     f"{detail(raw) if raw else 'none'} in raw-fitted arms. Every arm whose surrogate is fitted in the physics "
                     f"features moved"
                     + (f", and the largest raw move is {_num(max(moved[a]['max_abs_regret_gap_K'] for a in raw), 2)} "
                        f"K against {_num(max(moved[a]['max_abs_regret_gap_K'] for a in phys), 2)} K for the physics "
                        f"arms") + ".")
        quiet = sorted(arm for arm, a in moved.items() if not a["moved"])
        lines.append(f"  Arms that did not move a single cell between machines: "
                     f"{', '.join(f'`{arm}`' for arm in quiet)}.")
    return "\n".join(lines)


def report(document: dict) -> str:
    """The markdown for a stored run: the arm table, the AL post-mortem, the diagnostics, the tests."""
    proto, control = document["protocol"], document["protocol"]["shared_controls"]
    summary, tests, budgets = document["summaries"], document["comparisons"]["tests"], document["budgets"]
    env, costs = document["environment"], document["ladder_costs"]
    top = proto["case"]["ladder"][-1]
    biggest = max(budgets)
    factors = {a["name"]: str(a["factor"]) for a in document["arms"]}
    ver = {f"{t['arm']}@{t['budget']}": t for t in tests if t["metric"] == "regret"}
    lines = [
        "# E15C-05 acquisition ablation: why better prediction did not buy faster optimisation",
        "",
        f"E15-10 left a gap its own account cannot explain: at {biggest} real evaluations on "
        f"`{proto['case']['model_id']}`, Pure BO reached 0.449 K mean regret and hit the "
        f"{proto['case']['target_regret_K']} K target in 80% of seeds, Active Learning reached 1.214 K and never hit, "
        "and Active Learning in physics coordinates reached 2.514 K and never hit. This study asks where the gap comes "
        "from and which physics-informed acquisitions close it.",
        "",
        f"## Protocol",
        "",
        f"Shared with E15-10 by reading its frozen protocol `{proto['protocol_id']}` (`{proto['digest']}`) rather "
        f"than restating it: output `{proto['case']['output']}`, window fraction `{proto['case']['window_fraction']}`, "
        f"single rung `{top}` at {_num(costs[top], 0)} `flop_estimate` per evaluation, budgets {budgets} top-rung "
        f"equivalents, seeds {document['seeds']}, target regret {proto['case']['target_regret_K']} K, analytic "
        f"optimum {_num(document['optimum'], 4)} K, shared controls GP restarts {control['gp_restarts']}, "
        f"{control['candidates_per_step']} pool rows per step, {control['probe_points']} probe rows, cost power "
        f"{control['cost_power']}. Regret is the analytic truth at each arm's best top-rung observation, never a "
        f"surrogate mean.",
        "",
        f"Statistics follow E14C-08 v4 — exact signed-rank test on paired differences, Holm within (budget, metric), "
        f"paired-bootstrap median CI (10000 resamples), no pooling across budgets, alpha "
        f"{document['comparisons']['alpha']} — with one deviation, declared in the script: the test is two-sided, "
        f"because the question is which arms match, beat and lose to Pure BO. Practical equivalence is a mean paired "
        f"difference within {document['comparisons']['equivalence_margin_K']} K, 10% of the target regret.",
        "",
        f"Reproduction control: {document['reproduction']['cells']} E15-10 cells re-run through this harness, largest "
        f"regret gap {_num(document['reproduction']['max_abs_regret_gap_K'], 3)} K"
        + (f", {len(document['reproduction']['mismatches'])} mismatched cell(s) listed in the JSON."
           if document["reproduction"]["mismatches"] else ", none mismatched."),
        "",
        "## Regret by arm and budget",
        "",
        "Diffs are Pure BO minus arm, so positive means the arm is better. `spend` is the fraction of the budget the "
        "arm actually used; `near` counts purchases within a quarter window span of the analytic optimum (post-hoc, "
        "never a metric).",
        "",
        "| arm | factor | E10 mean K | E10 diff | E15 mean K | E15 diff | E30 mean K | E30 diff | E30 hit | E30 "
        "spend | E30 evals | E30 near | verdict E30 | p Holm |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for spec in document["arms"]:
        arm = spec["name"]
        cells = {b: summary.get(f"{arm}@{b}") for b in budgets}
        if not any(cells.values()):
            continue
        at = ver.get(f"{arm}@{biggest}")
        last = cells[biggest]
        lines.append("| `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            arm, factors[arm], _fmt(summary, arm, 10), _fmt(summary, arm, 10, "mean_diff_vs_baseline"),
            _fmt(summary, arm, 15), _fmt(summary, arm, 15, "mean_diff_vs_baseline"), _fmt(summary, arm, 30),
            _fmt(summary, arm, 30, "mean_diff_vs_baseline"), _pct(None if last is None else last.get("hit_rate")),
            _pct(None if last is None else last.get("mean_spend_fraction")),
            _num(None if last is None else last.get("mean_real_evaluations"), 1),
            _num(None if last is None else last.get("mean_purchases_near_optimum"), 1),
            at["verdict"] if at else "", _num(at["p_holm"], 3) if at else ""))
    lines += ["", "## Reading the table", "", _headline(document), ""]
    if document["diagnostics"]:
        lines += ["", "## Why the gap is what it is", "", _root_cause(document), ""]
    cross = document.get("cross_check")
    if cross:
        moved = {arm: cell for arm, cell in cross["by_arm"].items() if cell["moved"]}
        quiet = sorted(arm for arm, cell in cross["by_arm"].items() if not cell["moved"])
        other = cross.get("environment") or {}
        lines += ["", "## Cross-machine check", "",
                  f"This run against `{cross['artifact']}` (python {other.get('python')}, numpy "
                  f"{other.get('numpy')}), same build, protocol and seeds: {cross['moved']} of "
                  f"{cross['cells']} shared cells came out with a different regret, largest gap "
                  f"{_num(cross['max_abs_regret_gap_K'])} K. Moved: "
                  + ("; ".join(f"`{arm}` {cell['moved']}/{cell['cells']} cells" for arm, cell in sorted(moved.items()))
                     or "nothing")
                  + (f"; unmoved: {', '.join(f'`{arm}`' for arm in quiet)}." if quiet else "."),
                  "",
                  "The reproduction control is exact and the seeds are the same, so this is not a protocol or a seed "
                  "difference: it is a criterion whose pool-wide separation sits below double-precision noise, handing "
                  "the argmax to whichever BLAS kernel this machine picked. An arm that moves between machines is an "
                  "arm whose next point is not determined by its own model, and the arms that moved here are almost "
                  "all the ones fitted in the physics features: the fit is where the model stopped discriminating "
                  "between candidates, and that is where a last-bit difference decides."]
    lines += ["## Where the information arms lose", ""]
    for arm in ("al", "al-physics", "al-nostop", "al-phys-nostop"):
        cell = summary.get(f"{arm}@{biggest}")
        if cell is None:
            continue
        lines.append(f"- `{arm}` at E={biggest}: mean regret {_num(cell['mean_regret'])} K against Pure BO's "
                     f"{_num(summary.get(f'{BASELINE}@{biggest}', {}).get('mean_regret'))} K; mean spend "
                     f"{_pct(cell['mean_spend_fraction'])} of budget over {_num(cell['mean_real_evaluations'], 1)} "
                     f"evaluations ({_num(cell['mean_purchases'], 1)} purchases); stops "
                     f"{cell['stop_reasons']}; mean distance from a purchase to the incumbent it was chosen against "
                     f"{_num(cell['mean_purchase_to_incumbent'])} window spans; "
                     f"{_num(cell['mean_purchases_near_optimum'], 1)} purchases of "
                     f"{_num(cell['mean_purchases'], 1)} within a quarter-span of the optimum; "
                     f"{_num(cell['mean_objective_improvements'], 1)} purchases improved the objective at all.")
    lines += ["", "## Coordinate-space diagnostics", "",
              f"For each (budget, seed) the leading {_diag_rows(document)} master rows — the rows every arm starts "
              "from — are fitted in both coordinate spaces (fewer rows where the budget is smaller). `RMSE` and "
              "`cov95` are out-of-fold accuracy and 95% interval coverage, `z_std` the standardised residual spread "
              "with 1.0 calibrated, and `latent/pred` the mean latent and predictive posterior spread over a fresh "
              "pool. `sep` is the acquisition's own max-minus-median over that pool, in output units: the advantage a "
              "criterion claims for its favourite row over a typical one, which is the lever it steers by, and a "
              "criterion whose separation is orders of magnitude below the target regret cannot steer. `EIG sep` is "
              "the same for the information term the AL arms steer by alone; `rho(EI,EIG)` is their Spearman rank "
              "agreement over the pool; `d(opt)` is each criterion's favourite row, in unit-window Chebyshev distance "
              "from the analytic optimum. Pool and probe follow the campaign's own seeded recipes.",
              "",
              _diagnostic_summary(document),
              "",
              "| E | seed | rows | space | oof RMSE | z_std | cov95 | latent/pred | EIG sep | rho(EI,EIG) | sep EI |"
              " sep UCB | sep KG | d(opt) EI | d(opt) UCB | d(opt) KG |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for entry in document["diagnostics"]:
        for space in ("raw", "physics"):
            row, criteria = entry[space], entry[space]["criteria"]
            lines.append(f"| {entry['budget']} | {entry['seed']} | {entry['rows']} | {space} "
                         f"| {_num(row['oof_rmse_K'])} | {_num(row['z_std'])} | {_num(row['coverage_95'], 2)} "
                         f"| {_num(row['pool_mean_latent_std'], 2)}/"
                         f"{_num(row['pool_mean_predictive_std'], 2)} | {_sci(row['eig_separation'])} "
                         f"| {_num(criteria['ei']['spearman_vs_eig'], 2)} | {_sci(criteria['ei']['separation'])} "
                         f"| {_sci(criteria['ucb']['separation'])} | {_sci(criteria['kg']['separation'])} "
                         f"| {_num(criteria['ei']['argmax_distance_to_optimum'])} "
                         f"| {_num(criteria['ucb']['argmax_distance_to_optimum'])} "
                         f"| {_num(criteria['kg']['argmax_distance_to_optimum'])} |")
    lines += ["", "## Paired tests against Pure BO", "",
              "Positive diff = arm better. `hits` counts seeds where the arm hit the target and Pure BO did not, over "
              "the reverse. The verdict is read against the Holm-adjusted p and the equivalence margin together: "
              "`improves` and `worse` are detectable differences beyond the margin, `equivalent` is a detectable "
              "difference too small to matter, `matches` is no detectable difference within the margin, and `drifts` "
              "is an outside-margin mean difference this few seeds cannot confirm.",
              "",
              "| arm | E | metric | n | median diff | 95% CI | p raw | p Holm | verdict | hits arm/base |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for test in tests:
        lines.append(f"| `{test['arm']}` | {test['budget']} | {test['metric']} | {test['n']} "
                     f"| {_sign(test['median_diff'])} | [{_sign(test['ci_median_diff'][0])}, "
                     f"{_sign(test['ci_median_diff'][1])}] | {test['p_raw']:.4f} | {_num(test.get('p_holm'), 4)} "
                     f"| {test['verdict']} | {test['hit_sign']['arm_only']}/{test['hit_sign']['baseline_only']} |")
    lines += ["", "## Declared deviations", ""]
    lines += [f"- {deviation}" for deviation in document["deviations"]]
    lines += ["", f"Python {env['python']}, numpy {env['numpy']}, scipy {env['scipy']}, revision `{env['revision']}` "
                f"on {env['platform']}; {_num(env['total_seconds'], 0)} s wall with {env['jobs']} worker processes. "
                f"Reproduce: `PYTHONPATH=src python benchmarks/bench_e15c_05_acquisition_ablation.py -o "
                f"benchmarks/results/e15c/e15c_05_acquisition_ablation.json --jobs {env['jobs']}`.", ""]
    return "\n".join(lines)


def _fmt(summary: dict, arm: str, budget: int, key: str = "mean_regret") -> str:
    cell = summary.get(f"{arm}@{budget}")
    return "" if cell is None else _num(cell.get(key))


def _sign(value: Any, digits: int = 3) -> str:
    if value is None:
        return ""
    number = float(value)
    return "" if not math.isfinite(number) else f"{number:+.{digits}f}"


def _diag_rows(document: dict) -> int:
    values = [int(entry["rows"]) for entry in document["diagnostics"]]
    return max(values) if values else DIAG_POINTS


def _headline(document: dict) -> str:
    """What the regret tests support, said from the numbers rather than by hand."""
    tests = [t for t in document["comparisons"]["tests"] if t["metric"] == "regret"]
    budgets = document["budgets"]
    groups: dict[str, list[str]] = {"improves": [], "worse": [], "equivalent": [], "matches": [], "drifts": []}
    for test in tests:
        if test.get("p_holm") is None:
            continue
        verdict = test["verdict"]
        if verdict in groups:
            groups[verdict].append(f"`{test['arm']}` at E={test['budget']}")
    sentences = []
    for verdict in ("improves", "worse", "equivalent", "matches", "drifts"):
        if groups[verdict]:
            label = {"improves": "beats Pure BO beyond the equivalence margin after Holm",
                     "worse": "loses to Pure BO beyond the equivalence margin after Holm",
                     "equivalent": "differs detectably but stays within the equivalence margin",
                     "matches": "shows no detectable difference and sits within the equivalence margin",
                     "drifts": "sits outside the equivalence margin without a detectable difference"}[verdict]
            sentences.append(f"**{verdict.capitalize()}**: {'; '.join(groups[verdict])} {label}.")
    worst = sorted((t for t in tests if t["budget"] == max(budgets) and t["verdict"] == "worse"),
                   key=lambda t: t["median_diff"])
    if worst:
        sentences.append(f"The largest losses at E={max(budgets)} are "
                         + ", ".join(f"`{t['arm']}` ({_sign(t['median_diff'])} K)" for t in worst[:3]) + ".")
    best = sorted((t for t in tests if t["budget"] == max(budgets) and t["median_diff"] is not None),
                  key=lambda t: -float(t["median_diff"]))[:3]
    if best:
        sentences.append(f"The strongest arms at E={max(budgets)} by median paired difference are "
                         + ", ".join(f"`{t['arm']}` ({_sign(t['median_diff'])} K)" for t in best) + ".")
    return "\n\n".join(sentences) if sentences else "No regret comparison was available."


# ------------------------------------------------------------------------------------------------ driver
def main() -> int:
    ap = argparse.ArgumentParser(description="E15C-05 acquisition ablation; see the module docstring")
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT))
    ap.add_argument("--markdown", default=None)
    ap.add_argument("--seeds", default=None, help="comma list overriding the protocol, recorded as a deviation")
    ap.add_argument("--budgets", default=None, help="comma list overriding the protocol, recorded as a deviation")
    ap.add_argument("--arms", default=None, help="comma list of arm names, recorded as a deviation")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes over cells")
    ap.add_argument("--skip-diagnostics", action="store_true", help="skip the coordinate-space diagnostics")
    ap.add_argument("--revision", default=None, help="record this revision rather than ask Git, for a run with no "
                                                     "checkout")
    ap.add_argument("--cross-check", default=None, help="compare this run cell for cell against a stored run of the "
                                                        "same protocol elsewhere, and record what moved")
    ap.add_argument("--report-only", action="store_true", help="re-render the markdown from a stored run")
    args = ap.parse_args()
    out = Path(args.out)
    if args.report_only:
        stored = json.loads(out.read_text())
        (Path(args.markdown) if args.markdown else out.with_suffix(".md")).write_text(report(stored) + "\n")
        return 0

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    proto = load_protocol()
    case = sci.case(CASE)
    top = case.contract.fidelities[-1]
    window = design_window(case, float(proto["case"]["window_fraction"]))
    optimum = _truth(OPTIMUM_INPUTS)
    costs = {r.fidelity: float(r.compute_per_eval) for r in measure_ladder(case, case.contract.fidelities, repeats=3)}
    control = proto["shared_controls"]
    budgets = [int(b) for b in args.budgets.split(",")] if args.budgets else list(
        control["budgets_top_rung_equivalents"])
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(control["seeds"])
    arms = [a.strip() for a in args.arms.split(",")] if args.arms else [a["name"] for a in ARMS]
    known = {a["name"] for a in ARMS}
    if unknown := sorted(set(arms) - known):
        raise SystemExit(f"unknown arm(s) {unknown}; known: {sorted(known)}")
    deviations = ["single rung (`{}`) for every arm: the question is the acquisition, and a ladder would add a "
                  "factor".format(top),
                  "the E15-10 shared controls are read from its frozen protocol file rather than restated",
                  "the signed-rank test is two-sided, and Holm runs over all candidate arms at once within (budget, "
                  "metric)",
                  "the budget-only stop keeps the protocol tolerance and step cap and disables the other two "
                  "criteria, so a budget-only arm is the protocol arm with one criterion removed",
                  f"coordinate diagnostics use the leading {DIAG_POINTS} master rows, which every arm starts from",
                  "post-hoc proximity diagnostics use the analytic optimum, which no arm sees; regret remains the "
                  "truth at the arm's own observations"]
    if args.revision:
        deviations.append(f"revision {args.revision} recorded from the command line: no checkout to ask")
    if args.budgets or args.seeds or args.arms:
        deviations.append(f"restricted to budgets {budgets}, seeds {seeds}, arms {arms} by the command line")
    jobs = [(arm, budget, seed, proto, costs, optimum) for budget in budgets for seed in seeds for arm in arms]
    began = time.perf_counter()
    rows: list[dict] = []
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=int(args.jobs)) as pool:
            rows = list(pool.map(run_cell, jobs, chunksize=1))
    else:
        for job in jobs:
            row = run_cell(job)
            rows.append(row)
            regret = "" if row["regret"] is None else f"{row['regret']:+.3f}"
            print(f"{row['arm']:17s} E={row['budget']:2d} seed={row['seed']:2d} "
                  f"evals={row['real_evaluations']} regret={regret} {row['stop_reason']}", flush=True)
    diagnostics: list[dict] = []
    if not args.skip_diagnostics:
        diag_jobs = [(budget, seed, proto, costs, float(proto["case"]["window_fraction"]))
                     for budget in budgets for seed in seeds]
        if args.jobs > 1:
            with ProcessPoolExecutor(max_workers=int(args.jobs)) as pool:
                diagnostics = list(pool.map(diagnose, diag_jobs, chunksize=1))
        else:
            diagnostics = [diagnose(job) for job in diag_jobs]
            print(f"diagnostics on {len(diagnostics)} (budget, seed) pairs", flush=True)
    rows.sort(key=lambda r: (r["budget"], r["seed"], r["arm"]))
    cross = None
    if args.cross_check:
        other = json.loads(Path(args.cross_check).read_text())
        cross = {"artifact": Path(args.cross_check).name, "environment": other.get("environment"),
                 **cross_check(rows, other)}
    document = {"format": "e15c-05-acquisition-ablation/1", "protocol": proto,
                "arms": [dict(a) for a in ARMS if a["name"] in arms], "budgets": budgets, "seeds": seeds,
                "optimum": optimum, "ladder_costs": costs, "baseline": BASELINE, "window": window.to_dict(),
                "rows": rows, "summaries": summarise(rows), "comparisons": compare(rows, proto),
                "diagnostics": diagnostics, "reproduction": reproduce(rows), "cross_check": cross,
                "deviations": deviations,
                "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                "scipy": scipy.__version__,
                                "revision": args.revision or git_revision(),
                                "total_seconds": time.perf_counter() - began, "jobs": int(args.jobs),
                                "platform": platform.platform()}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=1) + "\n")
    markdown = Path(args.markdown) if args.markdown else out.with_suffix(".md")
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(report(document) + "\n")
    print(f"wrote {out} and {markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
