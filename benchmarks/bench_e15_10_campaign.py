"""E15-10 benchmark & ablation campaign: does LLM help save real simulations?

The research question (frozen protocol ``benchmarks/results/e15/e15_10_protocol.json``):
when one science simulation costs far more than an LLM call, does LLM-assisted
optimisation reach a given accuracy with *fewer real top-rung evaluations*? Six
arms answer it at equal real-evaluation budgets on the ``e15.heat-1d-phase``
ladder, over the protocol's seeds, with the ablations split out:

    fixed-doe    the whole shared master LHS at the top rung, best observation
    pure-bo      textbook EI at the top rung only            (E15-06 single-fidelity)
    mf-bo        co-kriging across the ladder                (the multi-fidelity ablation)
    al           the autonomous loop scoring sqrt(EIG)/cost only, no objective credit
    llm-al       al plus the stall-triggered LLM proposer    (the LLM ablation)
    al-physics   al fitted in physics-feature coordinates    (the physics-feature ablation)

The artifact is written under the Experiment Artifact Standard (E15C-07):
strict RFC 8259 JSON validated against ``experiment-artifact-1.0.json`` —
an unmeasured statistic is ``null`` paired with a status, never a ``NaN`` token.

Regret is the analytic truth at each arm's best *top-rung observation* minus the
analytic optimum — never a surrogate mean. Every budget keeps its own verdict;
nothing is spliced across budgets (E14C-08 v4). The LLM arm is gated: until the
user confirms a cost ceiling the campaign runs every non-LLM arm and records
``llm-al`` as ``not_run`` with a worst-case reservation estimate built from the
exact prompt of every call the adaptive hook would have scheduled.

A cell's ``status`` says which of these outcomes it is: ``run`` reached a
recommendation, ``not_run`` was gated before it started, ``fit_failed`` stopped at
a surrogate that refused to fit (E15C-04), ``cell_error`` stopped for a reason this
campaign does not model. Every arm summary reports the **completion rate** over the
cells an arm was attempted on next to the regret *conditional* on completing, plus a
penalized mean and a worst case that charge an incomplete cell the worst regret seen
at that budget — mean regret alone rewards an arm for losing its hardest cells.

    # non-LLM arms + the LLM cost estimate (safe, no provider spend):
    PYTHONPATH=src python benchmarks/bench_e15_10_campaign.py \
        -o benchmarks/results/e15/e15_10_campaign.json

    # with the live LLM arm, after the user confirms the ceiling (env must be set):
    LLM_KIND=deepseek LLM_MODEL=deepseek-flash \
    LLM_CAMPAIGN_MAX_CALLS=130 LLM_CAMPAIGN_MAX_USD=1.5 \
    PYTHONPATH=src python benchmarks/bench_e15_10_campaign.py --llm-live \
        -o benchmarks/results/e15/e15_10_campaign.json

    # a reasoning-model provider (E15C-01's self-hosted substitute) needs a reply budget wide enough to finish
    # its private thinking span before the schema-conforming reply; LLM_LIVE_MAX_TOKENS raises the per-reply
    # budget and LLM_LIVE_CELL_TOKEN_BUDGET the per-cell token budget. Either override is a recorded deviation.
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
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e14_llm as L  # noqa: E402
import e15_10_llm as E  # noqa: E402
import orbitopt.science as sci  # noqa: E402
from orbitopt.science import artifact as A  # noqa: E402
from orbitopt.science.cases import heat_phase  # noqa: E402
from orbitopt.science.errors import SurrogateFitError  # noqa: E402
from orbitopt.science.physics_features import feature_set  # noqa: E402
from orbitopt.science.surrogates import (StopPolicy, design_window, measure_ladder, run_autonomous,  # noqa: E402
                                         run_bo, sample_ladder)

REPO = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO / "benchmarks/results/e15/e15_10_protocol.json"
DEFAULT_OUT = REPO / "benchmarks/results/e15/e15_10_campaign.json"
CASE = "e15.heat-1d-phase"
OPTIMUM_INPUTS = {"k": 12.5, "q0": 750.0, "a": 0.625, "phi": 0.75}


# ----------------------------------------------------------------------------------------------- protocol
def load_protocol() -> dict:
    """The frozen protocol, its canonical digest, and a guard that it is actually frozen."""
    protocol = json.loads(PROTOCOL_PATH.read_text())
    if protocol.get("status") != "frozen":
        raise SystemExit("the protocol is not frozen; freeze it before running the campaign")
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    protocol["digest"] = "sha256:" + digest[:16]
    return protocol


def git_revision() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


# -------------------------------------------------------------------------------------------------- arms
def _truth(inputs: dict) -> float:
    return float(heat_phase.analytic(dict(inputs))["T_mid"])


def _row(arm: str, budget: int, seed: int, real_evals: int, regret: float, target: float, flops: float,
         wall: float, *, llm_calls: int = 0, llm_usd: float | None = None, status: str = "run",
         stop_reason: str = "", events: Sequence = (), extra: dict | None = None) -> dict:
    """One metric row; ``events`` carries what the surrogate recovery layer had to substitute (E15C-04)."""
    row = {"arm": arm, "budget": budget, "seed": seed, "real_evaluations": int(real_evals),
           "regret": float(regret), "hit": bool(regret <= target), "flops_spent": float(flops),
           "wall_s": float(wall), "llm_calls": int(llm_calls), "llm_cost_usd": llm_usd,
           "status": status, "stop_reason": stop_reason, "fit_recoveries": len(events)}
    if events:
        row["surrogate_events"] = [event.to_dict() for event in events]
    if extra:
        row.update(extra)
    return row


def _failed_row(arm: str, budget: int, seed: int, began: float, exc: BaseException, status: str) -> dict:
    """A cell that never reached a recommendation: recorded with its error, and no regret to average."""
    return {"arm": arm, "budget": budget, "seed": seed, "real_evaluations": None, "regret": None,
            "hit": False, "flops_spent": None, "wall_s": time.perf_counter() - began, "llm_calls": 0,
            "llm_cost_usd": None, "fit_recoveries": 0, "status": status,
            "stop_reason": f"{type(exc).__name__}: {exc}"[:200]}


def run_cell(arm: str, budget: int, seed: int, proto: dict, costs: dict[str, float], window, optimum: float,
             provider_factory=None) -> dict:
    """One cell, error-tolerantly: a crashed arm is a recorded cell result, never a dead campaign (E15-05 rule).

    A surrogate that refused to fit and was not recovered (a campaign run with
    ``fit_recovery="raise"``, E15C-04) is recorded as its own ``fit_failed`` status
    rather than lumped in with unexplained crashes, so the report can say how many
    cells were lost to surrogate conditioning and how many to something else.
    """
    began = time.perf_counter()
    try:
        return _run_cell(arm, budget, seed, proto, costs, window, optimum, provider_factory=provider_factory)
    except BaseException as exc:  # noqa: BLE001 - a cell that cannot run is a fact to record, not a verdict to hide
        if isinstance(exc, L.CampaignHardStop):  # the user's cost ceiling stops the campaign, not just the cell
            raise
        return _failed_row(arm, budget, seed, began, exc,
                           "fit_failed" if isinstance(exc, SurrogateFitError) else "cell_error")


def _run_cell(arm: str, budget: int, seed: int, proto: dict, costs: dict[str, float], window, optimum: float,
              provider_factory=None) -> dict:
    """One (arm, budget, seed) cell: spend the shared budget that arm's way, return its metric row."""
    case = sci.case(CASE)
    model = case.contract
    top = model.fidelities[-1]
    output = model.outputs[0].name
    control = proto["shared_controls"]
    fine_cost = costs[top]
    budget_flops = budget * fine_cost
    design_points = max(budget, 10)
    target = proto["case"]["target_regret_K"]
    policy = StopPolicy(**control["stop_policy"])
    began = time.perf_counter()

    if arm == "fixed-doe":
        ladder = sample_ladder(case, window, {top: budget}, seed=seed, output=output, design_points=design_points)
        rung = ladder.rungs[top]
        return _row(arm, budget, seed, budget, float(rung.y.min()) - optimum, target,
                    float(rung.source.compute_magnitude), time.perf_counter() - began,
                    stop_reason="fixed design (no loop)")

    if arm == "pure-bo":
        campaign = run_bo(case, window, {top: 4}, budget_flops, {top: fine_cost}, seed=seed,
                          multi_fidelity=False, output=output, cost_power=control["cost_power"],
                          candidates=control["candidates_per_step"], restarts=control["gp_restarts"],
                          design_points=design_points, max_steps=policy.max_steps)
        return _row(arm, budget, seed, campaign.evaluations_by_level[top], campaign.best_value - optimum, target,
                    campaign.spent, time.perf_counter() - began, stop_reason=campaign.stop_reason,
                    events=campaign.surrogate_events)

    if arm == "mf-bo":
        campaign = run_bo(case, window, dict(zip(model.fidelities, (10, 6, 4))), budget_flops, dict(costs),
                          seed=seed, multi_fidelity=True, output=output, cost_power=control["cost_power"],
                          candidates=control["candidates_per_step"], restarts=control["gp_restarts"],
                          design_points=design_points, max_steps=policy.max_steps, exploit_penalty=1.0)
        return _row(arm, budget, seed, campaign.evaluations_by_level[top], campaign.best_value - optimum, target,
                    campaign.spent, time.perf_counter() - began, stop_reason=campaign.stop_reason,
                    events=campaign.surrogate_events)

    # The three active-learning arms share everything but their one ablated factor.
    featurizer = feature_set(CASE) if arm == "al-physics" else None
    collector: list = []
    proposer = meter = None
    if arm == "llm-al":
        if provider_factory is not None:
            proposer, meter = provider_factory(budget, seed)
        else:
            proposer = E.record_hook(collector)  # the shadow run: same path as al, states collected for pricing
    campaign = run_autonomous(case, window, {top: 4}, budget_flops, {top: fine_cost}, stop=policy, seed=seed,
                              output=output, candidates=control["candidates_per_step"],
                              probe_points=control["probe_points"], info_weight=control["info_weight"],
                              cost_power=control["cost_power"], restarts=control["gp_restarts"],
                              design_points=design_points, objective_credit=False, featurizer=featurizer,
                              proposer=proposer, propose_after=control["llm_adaptive_hook"]["retry_every"],
                              propose_every=control["llm_adaptive_hook"]["retry_every"],
                              propose_cap=control["llm_adaptive_hook"]["max_calls_per_cell"])
    regret = campaign.best_value - optimum
    if arm == "llm-al" and meter is not None:  # live: settled usage from the cell meter
        cost = L.llm_fields(meter)
        return _row(arm, budget, seed, campaign.top_evaluations, regret, target, campaign.spent,
                    time.perf_counter() - began, llm_calls=campaign.llm_calls, llm_usd=cost["cost_usd"],
                     stop_reason=campaign.stop.reason, events=campaign.surrogate_events,
                    extra={"llm_proposals": campaign.llm_proposals, "llm_wins": campaign.llm_wins,
                           "llm_failures": campaign.llm_failures, "llm_wall_s": campaign.llm_wall_s,
                           "llm_tokens_in": cost["tokens_in"], "llm_tokens_out": cost["tokens_out"],
                           "llm_priced": cost["cost_priced"], "llm_cut": cost["llm_cut"]})
    if arm == "llm-al":  # gated: the shadow run prices the calls the live arm would have scheduled
        estimate = E.estimate_states(collector)
        return _row(arm, budget, seed, campaign.top_evaluations, regret, target, campaign.spent,
                    time.perf_counter() - began, llm_calls=campaign.llm_calls, status="not_run",
                    stop_reason="LLM group gated: cost ceiling not confirmed",
                    events=campaign.surrogate_events,
                    extra={"llm_proposals": campaign.llm_proposals, "llm_wins": campaign.llm_wins,
                           "llm_failures": campaign.llm_failures, "estimate_calls": estimate["calls"],
                           "estimate_usd_reserved": estimate["usd_reserved_total"], "_states": collector})
    return _row(arm, budget, seed, campaign.top_evaluations, regret, target, campaign.spent,
                time.perf_counter() - began, stop_reason=campaign.stop.reason,
                events=campaign.surrogate_events)


# -------------------------------------------------------------------------------------------- statistics
def _wilcoxon(diffs: list[float]) -> float:
    """Exact one-sided signed-rank test that the treatment is better (diff = baseline - treatment > 0)."""
    clean = [d for d in diffs if d != 0.0]
    if len(clean) < 6:
        return 1.0
    try:
        return float(sps.wilcoxon(clean, alternative="greater", method="exact", zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def _bootstrap_median_ci(diffs: list, resamples: int = 10000, seed: int = 1410) -> tuple:
    """The paired-bootstrap 95% CI of the median difference; ``(None, None)`` when there are no pairs.

    An interval over zero rows is undefined, and the standard (E15C-07)
    records undefined as ``null`` with a status, not as ``NaN`` — a token
    strict JSON parsers reject.
    """
    if not diffs:
        return (None, None)
    rng = np.random.default_rng(seed)
    arr = np.asarray(diffs, dtype=float)
    medians = np.median(arr[rng.integers(0, len(arr), size=(resamples, len(arr)))], axis=1)
    return float(np.quantile(medians, 0.025)), float(np.quantile(medians, 0.975))


def _holm(pvals: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvals, key=lambda k: pvals[k])
    m, running, adjusted = len(ordered), 0.0, {}
    for rank, key in enumerate(ordered):
        running = max(running, (m - rank) * pvals[key])
        adjusted[key] = min(1.0, running)
    return adjusted


def _clopper_pearson(hits: int, n: int, alpha: float = 0.05) -> tuple:
    """The exact 95% hit-rate interval; ``(None, None)`` when nothing ran (undefined on zero rows)."""
    if n == 0:
        return (None, None)
    lo = 0.0 if hits == 0 else float(sps.beta.ppf(alpha / 2, hits, n - hits + 1))
    hi = 1.0 if hits == n else float(sps.beta.ppf(1 - alpha / 2, hits + 1, n - hits))
    return lo, hi


def summarise(rows: list[dict]) -> dict:
    """Per-arm summaries: medians on the endpoints, hit rate with its interval, LLM accounting.

    Regret is reported two ways, because one number cannot answer both questions
    (E15C-04). ``mean_regret``, ``median_regret``, ``hit_rate`` and ``hit_ci`` are
    **conditional on completion** — they describe the cells that reached a
    recommendation. ``completion_rate`` says how many of the cells an arm was
    *attempted* on did (a gated group is not an attempt, so ``not_run`` cells are
    excluded from the denominator), and ``penalized_mean_regret`` /
    ``worst_case_regret`` charge every attempted-but-incomplete cell the worst
    regret observed at this budget anywhere in ``rows``. Quoting the conditional
    mean without its completion rate is survivorship bias: an arm that loses its
    hardest cells looks better than the one that finished them.
    """
    by_arm: dict[str, list[dict]] = {}
    for row in rows:
        by_arm.setdefault(row["arm"], []).append(row)
    penalty = max((r["regret"] for r in rows if r["status"] == "run"), default=None)
    out: dict[str, Any] = {}
    for arm, cells in sorted(by_arm.items()):
        run_cells = [c for c in cells if c["status"] == "run"]
        attempted = [c for c in cells if c["status"] != "not_run"]
        regrets = [c["regret"] for c in run_cells]
        charged = regrets + [penalty] * (len(attempted) - len(run_cells)) if penalty is not None else []
        evals = [c["real_evaluations"] for c in run_cells]
        flops = [c["flops_spent"] for c in run_cells]
        walls = [c["wall_s"] for c in run_cells]
        hits = sum(c["hit"] for c in run_cells)
        settled = [c["llm_cost_usd"] for c in cells if c.get("llm_cost_usd") is not None]
        reserved = [c["estimate_usd_reserved"] for c in cells if c.get("estimate_usd_reserved") is not None]
        calls = [c.get("estimate_calls") or 0 for c in cells]
        ci = _clopper_pearson(hits, len(run_cells))
        out[arm] = {"status": "ok" if run_cells else "not_run",
                    "n": len(cells), "n_run": len(run_cells), "n_attempted": len(attempted),
                    "completion_rate": len(run_cells) / len(attempted) if attempted else None,
                    "median_real_evaluations": statistics.median(evals) if evals else None,
                    "mean_real_evaluations": statistics.fmean(evals) if evals else None,
                    "median_regret": statistics.median(regrets) if regrets else None,
                    "mean_regret": statistics.fmean(regrets) if regrets else None,
                    "penalized_mean_regret": statistics.fmean(charged) if charged else None,
                    "worst_case_regret": max(charged) if charged else None,
                    "regret_penalty_used": penalty,
                    "hit_rate": hits / len(run_cells) if run_cells else None,
                    "hit_rate_attempted": hits / len(attempted) if attempted else None,
                    "hit_ci": None if ci[0] is None else list(ci),
                    "fit_recoveries": int(sum(c.get("fit_recoveries") or 0 for c in cells)),
                    "median_flops": statistics.median(flops) if flops else None,
                    "median_wall_s": statistics.median(walls) if walls else None,
                    "mean_llm_calls": statistics.fmean([c["llm_calls"] for c in cells]),
                    "total_llm_cost_usd": math.fsum(settled) if settled else 0.0,
                    "llm_cost_usd_reserved_estimate": math.fsum(reserved) if reserved else None,
                    "llm_calls_estimate": int(sum(calls)) if reserved else None,
                    "status_counts": {s: sum(c["status"] == s for c in cells) for s in {c["status"] for c in cells}}}
    return out


def compare(rows: list[dict], proto: dict) -> dict:
    """Pre-registered tests: one Wilcoxon per (comparison, budget, metric), Holm within the endpoint family."""
    alpha = proto["statistics"]["alpha"]
    metrics = ("real_evaluations", "regret")
    by_key = {(r["arm"], r["budget"], r["seed"]): r for r in rows if r["status"] == "run"}
    seeds = sorted({r["seed"] for r in rows})
    budgets = sorted({r["budget"] for r in rows})
    raw: dict[tuple, dict] = {}
    for comparison in proto["comparisons"]:
        arm_t, arm_b = comparison["treatment"], comparison["baseline"]
        for budget in budgets:
            for metric in metrics:
                diffs: list[float] = []
                dropped = 0
                for seed in seeds:
                    t, b = by_key.get((arm_t, budget, seed)), by_key.get((arm_b, budget, seed))
                    if t is None or b is None:
                        dropped += 1  # a pair one arm never completed cannot be paired; disclosed, not hidden
                        continue
                    diff = b[metric] - t[metric]  # positive favours the treatment
                    if metric == "real_evaluations" and t["regret"] > b["regret"] + 1e-12:
                        diff = -abs(diff)  # fewer real evaluations at a WORSE regret counts against it
                    diffs.append(diff)
                raw[(arm_t, arm_b, budget, metric)] = {
                    "comparison": f"{arm_t} vs {arm_b}", "contribution": comparison["contribution"],
                    "primary": comparison["primary"], "budget": budget, "metric": metric, "n": len(diffs),
                    "status": "ok" if diffs else "not_run",
                    "median_diff": statistics.median(diffs) if diffs else None,
                    "mean_diff": statistics.fmean(diffs) if diffs else None,
                    "ci_median_diff": None if not diffs else list(_bootstrap_median_ci(diffs)),
                    "p_raw": _wilcoxon(diffs),
                    "pairs_dropped": dropped}
    for budget in budgets:
        for metric in metrics:
            keys = [k for k in raw if k[2] == budget and k[3] == metric]
            adjusted = _holm({k: raw[k]["p_raw"] for k in keys})
            for k in keys:
                raw[k]["p_holm"] = adjusted[k]
                raw[k]["reject"] = bool(adjusted[k] < alpha and raw[k]["median_diff"] is not None
                                        and raw[k]["median_diff"] > 0)
    tests = sorted(raw.values(), key=lambda t: (t["budget"], t["metric"], not t["primary"], t["comparison"]))
    for test in tests:
        hits = {(r["arm"], r["budget"], r["seed"]): r for r in rows if r["status"] == "run"}
        arm_t, arm_b = test["comparison"].split(" vs ")
        wins = sum(hits[(arm_t, test["budget"], s)]["hit"] and not hits[(arm_b, test["budget"], s)]["hit"]
                   for s in seeds if (arm_t, test["budget"], s) in hits and (arm_b, test["budget"], s) in hits)
        losses = sum(hits[(arm_b, test["budget"], s)]["hit"] and not hits[(arm_t, test["budget"], s)]["hit"]
                     for s in seeds if (arm_t, test["budget"], s) in hits and (arm_b, test["budget"], s) in hits)
        test["hit_sign_count"] = {"treatment_only": wins, "baseline_only": losses}
    return {"tests": tests, "alpha": alpha}


# ------------------------------------------------------------------------------------------------ report
def report(document: dict, meta: dict) -> str:
    proto = document["protocol"]
    top = proto["case"]["ladder"][-1]
    lines = ["# E15-10 benchmark & ablation campaign: does LLM help save real simulations?", "",
             f"Protocol `{proto['protocol_id']}` (`{proto['digest']}`, frozen {proto['frozen_utc']}). Case "
             f"`{proto['case']['model_id']}`, output `{proto['case']['output']}`, ladder "
             f"{', '.join(f'`{r}`' for r in proto['case']['ladder'])}; the top rung costs "
             f"{meta['costs'][top]:.0f} flop_estimate per evaluation, about "
             f"{meta['costs'][top] / meta['costs'][proto['case']['ladder'][0]]:.0f}x the coarsest rung — the "
             f"expensive-evaluation regime of the question. Regret target {proto['case']['target_regret_K']} K; "
             f"analytic optimum {document['optimum']:.4f} K.", "",
             f"Arms: {', '.join(f'`{a}`' for a in document['arms'])}. Budgets are equal real-evaluation "
             f"equivalents {document['budgets']} on one shared master LHS per (budget, seed); seeds "
             f"{document['seeds']}. Statistics are E14C-08 v4: one exact one-sided Wilcoxon per (comparison, "
             "budget, metric) over the declared seeds, Holm within (budget, metric), paired-bootstrap median "
             "difference CI (10000 resamples, seed 1410), Clopper-Pearson hit rates, no pooling across budgets, "
             f"alpha {document['statistics']['alpha']}. Python {meta['python']}, numpy {meta['numpy']}, scipy "
             f"{meta['scipy']}, orbitopt git {meta['revision']}, total {meta['total_seconds']:.0f} s.", "",
             "## LLM cost gate", "", f"**{document['llm_gate']['state']}**", "", document["llm_gate"]["message"], ""]
    if document.get("llm_estimate"):
        est = document["llm_estimate"]
        lines += [f"Pre-approval estimate: the adaptive hook would have scheduled **{est['calls']} calls**; "
                  f"worst-case reservation **{est['usd_reserved_total']:.4f} USD** at the pinned peak prices "
                  f"(single-call max {est['usd_reserved_max_single']:.4f} USD"
                  + (f", mean prompt {est['wire_chars_mean']:.0f} wire chars" if "wire_chars_mean" in est else "")
                  + "). This is the figure the user is asked to approve before the LLM group runs.", ""]
    lines += ["## Arm summaries", "",
              "Regret is stated twice on purpose: *mean/median regret* averages only the cells that reached a "
              "recommendation, so it always travels with the *completion* column it is conditional on; "
              "*penalized mean* charges each attempted-but-incomplete cell the worst regret seen at that budget, "
              "which is the number an arm cannot improve by failing on its hardest seeds. A gated group is not an "
              "attempt. *fit rec.* counts surrogate fits the recovery layer had to substitute (E15C-04).", ""]
    for budget in document["budgets"]:
        lines += [f"### Budget {budget} top-rung evaluations", "",
                  "| arm | completed | median real evals | mean regret (K) | penalized mean (K) | worst case (K) | "
                  "hit rate [95% CP] | median flops | median wall (s) | mean LLM calls | LLM USD | fit rec. |",
                  "| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |"]
        for arm, s in document["summaries"][str(budget)].items():
            hit = "—" if s["hit_rate"] is None else (
                f"{s['hit_rate']:.0%} [{s['hit_ci'][0]:.2f}, {s['hit_ci'][1]:.2f}]")
            usd = (f"{s['total_llm_cost_usd']:.4f}" if s["total_llm_cost_usd"]
                   else (f"~{s['llm_cost_usd_reserved_estimate']:.4f} (est.)"
                         if s["llm_cost_usd_reserved_estimate"] else "—"))
            done = "—" if s.get("completion_rate") is None else f"{s['completion_rate']:.0%}"
            lines += [f"| `{arm}` | {s['n_run']}/{s.get('n_attempted', s['n'])} ({done}) | "
                      + (f"{s['median_real_evaluations'] if s['n_run'] else '—'} | ")
                      + (f"{s['mean_regret']:.3f}" if s["mean_regret"] is not None else "—") + " | "
                      + (f"{s['penalized_mean_regret']:.3f}" if s.get("penalized_mean_regret") is not None else "—")
                      + " | "
                      + (f"{s['worst_case_regret']:.3f}" if s.get("worst_case_regret") is not None else "—") + " | "
                      + f"{hit} | "
                      + (f"{s['median_flops']:.0f}" if s["median_flops"] is not None else "—") + " | "
                      + (f"{s['median_wall_s']:.2f}" if s["median_wall_s"] is not None else "—") + " | "
                      + f"{s['mean_llm_calls']:.1f} | {usd} | {s.get('fit_recoveries', 0)} |"]
        lines += [""]
    lines += ["## Pre-registered comparisons", "",
              "Positive median difference favours the treatment (fewer real evaluations / lower regret, and a "
              "real-evaluation test never credits a treatment at worse regret). `hit ±` is the exact paired sign "
              "count (treatment-only − baseline-only hits). Holm-adjusted p within each (budget, metric) family. "
              "These tests are paired, so a pair whose cell did not complete is dropped and counted below; the arm "
              "summaries' penalized mean regret is the counterpart that keeps every attempted cell.",
              "", "| budget | metric | comparison | contribution | n | median diff | 95% CI | hit ± | p (Holm) | reject |",
              "| --: | --- | --- | --- | --: | --: | --: | --: | --: | :--: |"]
    for test in document["statistics"]["tests"]:
        ci = test["ci_median_diff"]
        md = "—" if test["median_diff"] is None else f"{test['median_diff']:.3f}"
        ci_text = "—" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"
        lines += [f"| {test['budget']} | {test['metric']} | {test['comparison']} | {test['contribution']} | "
                  f"{test['n']} | {md} | {ci_text} | "
                  f"{test['hit_sign_count']['treatment_only']}-{test['hit_sign_count']['baseline_only']} | "
                  f"{test['p_holm']:.4f} | " + ("yes" if test["reject"] else "no") + " |"]
    dropped = [(t["comparison"], t["budget"], t["metric"], t["pairs_dropped"])
               for t in document["statistics"]["tests"] if t.get("pairs_dropped")]
    if dropped:
        lines += ["", "Paired observations dropped because a cell did not complete — the tests above are conditional "
                  "on completion, so read them with the arm summaries' completion rate: "
                  + ", ".join(f"`{c}` at budget {b} on {m}: {n}" for c, b, m, n in dropped) + "."]
    lines += ["", "## Verdict on the research question", "", document["verdict"], "", "## Deviations", "",
              *[f"- {d}" for d in proto["deviations"]], ""]
    acc = document.get("llm_accounting")
    if acc:
        retries = acc["ledger_calls_settled"] - acc["hook_calls"]
        mean_call = acc["llm_wall_s"] / max(acc["ledger_calls_settled"], 1)
        lines += ["## LLM accounting", "",
                  f"The live arm scheduled **{acc['hook_calls']} hook calls** and settled "
                  f"**{acc['ledger_calls_settled']} provider completions** on the ledger "
                  f"(`{acc['ledger_path']}`; {retries} were schema-repair retries, each capped by the cell meter "
                  f"and the campaign ledger alike) against the approved ceiling of {acc['max_calls']} calls / "
                  f"{acc['max_usd']:.2f} USD — {acc['hook_calls'] / acc['max_calls']:.0%} of the call ceiling. "
                  f"Structured-output failures counted at the state: {acc['failures']}; proposals accepted after "
                  f"clamping: {acc['proposals']}; of those adopted as improvements: {acc['wins']}.", "",
                  f"Tokens: {acc['tokens_in']:,} in, {acc['tokens_out']:,} out — the substitute model is a "
                  f"reasoning model and its thinking span is billed as output, under the raised per-reply budget "
                  f"of {acc['reply_tokens']} tokens recorded as a deviation. LLM wall time {acc['llm_wall_s']:.0f} "
                  f"s across the campaign, {mean_call:.1f} s per provider completion on average. Every call is "
                  f"replayable from the cassettes in `{acc['cassette_dir']}`.", "",
                  f"Settled spend **{acc['usd_settled']:.4f} USD** against the {acc['max_usd']:.2f} USD ceiling: "
                  f"the substitute provider's price row is zero, so the ledger settles at the truth at zero — and "
                  f"its reservations were zero too, priced the same way, so the dollar ceiling never had anything "
                  f"to refuse; the call ceiling saw {acc['hook_calls']} hook calls "
                  f"({acc['ledger_calls_settled']} ledger settlements) of {acc['max_calls']}, with the "
                  f"protocol's per-cell hook cap ending each cell first. Had the pinned "
                  f"provider (`{acc['shadow_model']}`) answered the same prompts at the pinned prices, the upper "
                  f"bound — every input token billed as a cache miss — would be "
                  f"**{acc['shadow_usd_pinned_upper']:.4f} USD**, well inside the approved cap; that figure is "
                  f"hypothetical, not spend.", ""]
    return "\n".join(lines)


def verdict(document: dict) -> str:
    """Answer the research question per budget on the primary endpoint, negatives kept in full."""
    tests = {(t["budget"], t["metric"]): t for t in document["statistics"]["tests"]
             if t["comparison"] == "llm-al vs al"}
    not_run = {r["budget"] for r in document["rows"] if r["arm"] == "llm-al" and r["status"] != "run"}
    parts = []
    for budget in document["budgets"]:
        t = tests.get((budget, "real_evaluations"))
        if t is None or budget in not_run:
            parts.append(f"At budget {budget} the LLM arm did not run, so H1 is **not tested** — no estimate is "
                         "a verdict.")
        elif t["reject"]:
            parts.append(f"At budget {budget}: llm-al vs al on real evaluations rejects (Holm p "
                         f"{t['p_holm']:.4f}, median difference {t['median_diff']:+.1f} favouring LLM-assisted "
                         "AL at matched-or-better regret): **H1 supported** at this budget.")
        else:
            parts.append(f"At budget {budget}: llm-al vs al does not reject (Holm p "
                         f"{t['p_holm']:.4f}) — a **tie reported in full**, exactly the negative result the "
                         "protocol promises to keep.")
    return (" ".join(parts) if parts else "No budget was tested.") + (
        " Per the pre-registered decision rule the research question is answered by this llm-al vs al row on "
        "the primary endpoint per budget; the null (H0) stands wherever a test fails to reject. Ablation rows: "
        "al-physics vs al isolates the physics features, mf-bo vs pure-bo isolates multi-fidelity.")


# ------------------------------------------------------------------------------------------------- main
def gate_state(ran_live: bool) -> dict:
    gate = load_protocol()["llm_group_gate"]
    ceiling = gate["proposed_ceiling"]
    if ran_live:
        return {"state": "LIVE — the LLM arm ran under the user-confirmed ceiling.",
                "message": "The llm-al arm made live provider calls under the Ledger hard stop "
                           f"(Ledger: {gate['hard_stop'].split(':')[0]}); the tables carry settled usage, "
                           "not estimates."}
    return {"state": "NOT RUN — awaiting user cost-ceiling confirmation.",
            "message": ("The acceptance names it: the LLM group runs only after the user confirms the ceiling. "
                        f"The proposed ceiling is {ceiling['max_calls']} calls / {ceiling['max_usd']} USD "
                        f"({ceiling['basis']}). Until it is confirmed, llm-al is recorded not_run with a "
                        "worst-case reservation estimate built from every scheduled call's exact prompt, and "
                        "H1 is reported as not tested.")}


def build_estimate(rows: list[dict], states: list[dict]) -> dict:
    """The whole-campaign pre-approval estimate: every scheduled call, priced at the reservation rule."""
    if states:
        estimate = E.estimate_states(states)
        estimate.pop("per_call", None)
        return estimate
    per = [r.get("estimate_calls") or 0 for r in rows if r["arm"] == "llm-al"]
    reserved = [r["estimate_usd_reserved"] for r in rows if r["arm"] == "llm-al"
                and r.get("estimate_usd_reserved") is not None]
    return {"calls": int(sum(per)), "usd_reserved_total": math.fsum(reserved),
            "usd_reserved_max_single": max(reserved, default=0.0)}


def build_accounting(rows: list[dict], ctx, hook: dict, reply_tokens: int) -> dict:
    """What the live LLM group actually bought, cost and paid, against the approved ceiling — read off the
    ledger after the fact. The shadow figure is what the ledger *would* have settled had the pinned provider
    answered the same prompts at the pinned prices, stated as a worst case: every input token billed as a
    cache miss."""
    live = [r for r in rows if r["arm"] == "llm-al" and r["status"] == "run"]
    rec = L.reconcile(ctx.ledger.path)
    pinned = L.PRICES_USD_PER_MTOK[hook["model"]]
    tokens_in = sum(r["llm_tokens_in"] for r in live)
    tokens_out = sum(r["llm_tokens_out"] for r in live)
    return {"provider_model": ctx.spec.get("model"), "provider_kind": ctx.spec.get("kind"),
            "shadow_model": hook["model"], "reply_tokens": int(reply_tokens),
            "ledger_path": str(ctx.ledger.path), "cassette_dir": str(Path(ctx.ledger.path).parent / "cassettes"),
            "hook_calls": sum(r["llm_calls"] for r in live),
            "ledger_calls_settled": rec["calls_settled"],
            "proposals": sum(r["llm_proposals"] for r in live),
            "wins": sum(r["llm_wins"] for r in live), "failures": sum(r["llm_failures"] for r in live),
            "tokens_in": tokens_in, "tokens_out": tokens_out,
            "llm_wall_s": round(sum(r["llm_wall_s"] for r in live), 1),
            "max_calls": ctx.ledger.max_calls, "max_usd": ctx.ledger.max_usd,
            "usd_settled": rec["settled_usd"], "usd_reserved_settled": rec["reserved_usd"],
            "unsettled_reservations": rec["unsettled_reservations"], "unsettled_usd": rec["unsettled_usd"],
            "shadow_usd_pinned_upper": round((tokens_in * pinned["cache_miss"]
                                              + tokens_out * pinned["output"]) / 1e6, 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description="E15-10 campaign; see module docstring")
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT))
    ap.add_argument("--seeds", default=None, help="comma list overriding the protocol (a recorded deviation)")
    ap.add_argument("--budgets", default=None, help="comma list overriding the protocol (a recorded deviation)")
    ap.add_argument("--max-seeds", type=int, default=None, help="cap the protocol seed list (smoke runs)")
    ap.add_argument("--llm-live", action="store_true", help="run the LLM arm live (needs the ceiling in the env)")
    ap.add_argument("--markdown", default=None)
    ap.add_argument("--report-only", action="store_true", help="re-render the markdown from a stored run")
    args = ap.parse_args()

    if args.report_only:
        stored = json.loads(Path(args.out).read_text())
        env = stored["environment"]
        markdown = report(stored, {"python": env["python"], "numpy": env["numpy"], "scipy": env["scipy"],
                                 "revision": env["revision"], "total_seconds": env["total_seconds"],
                                 "costs": stored["ladder_costs"]})
        (Path(args.markdown) if args.markdown else Path(args.out).with_suffix(".md")).write_text(markdown + "\n")
        print(f"re-rendered {args.markdown or Path(args.out).with_suffix('.md')}")
        return 0

    proto = load_protocol()
    case = sci.case(CASE)
    model = case.contract
    window = design_window(case, proto["case"]["window_fraction"])
    optimum = _truth(OPTIMUM_INPUTS)
    costs = {r.fidelity: r.compute_per_eval for r in measure_ladder(case, model.fidelities, repeats=3)}

    seeds = ([int(s) for s in args.seeds.split(",")] if args.seeds else list(proto["shared_controls"]["seeds"]))
    if args.max_seeds:
        seeds = seeds[: args.max_seeds]
    budgets = ([int(b) for b in args.budgets.split(",")] if args.budgets
               else list(proto["shared_controls"]["budgets_top_rung_equivalents"]))
    deviations = list(proto["deviations"])
    if args.seeds or args.budgets or args.max_seeds:
        deviations.append(f"RUN DEVIATION: seeds {seeds}, budgets {budgets} — not the frozen grid; verdicts from "
                          "this run are not the protocol verdicts")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    llm_ctx = None
    if args.llm_live:
        if not (os.environ.get("LLM_CAMPAIGN_MAX_CALLS") and os.environ.get("LLM_CAMPAIGN_MAX_USD")):
            raise SystemExit("--llm-live needs LLM_CAMPAIGN_MAX_CALLS and LLM_CAMPAIGN_MAX_USD set to the "
                             "user-confirmed ceiling")
        llm_ctx = L.context_from_env(out.parent)
        if llm_ctx is None:
            raise SystemExit("--llm-live set but no provider in the environment (LLM_KIND/LLM_MODEL/key)")
        print(f"provider {llm_ctx.spec}; hard stop {llm_ctx.ledger.max_calls} calls, "
              f"${llm_ctx.ledger.max_usd:.2f}; ledger {llm_ctx.ledger.path}", flush=True)

    hook = proto["shared_controls"]["llm_adaptive_hook"]

    # The protocol's hook.max_tokens is the per-reply budget; the cell meter's token budget is a distinct
    # quantity (E14 keeps them distinct too) and must be wide enough to reserve the hook's calls: prompt
    # context at the character floor plus the full reply, per call, with slack. A reasoning model spends
    # reply tokens on a private thinking span before the schema-conforming answer, so LLM_LIVE_MAX_TOKENS
    # raises the per-reply budget for such a provider, and the cell budget scales with it; an override of
    # either is a recorded deviation. The caps that decide what the arm buys (calls per cell, proposals
    # per call) stay protocol values.
    reply_tokens = int(os.environ.get("LLM_LIVE_MAX_TOKENS") or hook["max_tokens"])
    cell_tokens = int(os.environ.get("LLM_LIVE_CELL_TOKEN_BUDGET")
                      or 6 * reply_tokens * hook["max_calls_per_cell"])
    if llm_ctx is not None and llm_ctx.spec.get("model") != hook["model"]:
        deviations.append(f"RUN DEVIATION: the live provider is {llm_ctx.spec.get('model')!r} "
                          f"(kind {llm_ctx.spec.get('kind')}), not the protocol-pinned {hook['model']!r} — the "
                          "execution environment carries no credentials for the pinned provider; the ledger's "
                          f"{llm_ctx.ledger.max_calls}-call and ${llm_ctx.ledger.max_usd:.2f} hard stops bind "
                          "the substitute all the same, and the self-hosted endpoint bills no per-token API "
                          "price, so settled USD is the truth at zero")
    if llm_ctx is not None and reply_tokens != hook["max_tokens"]:
        deviations.append(f"RUN DEVIATION: live per-reply budget {reply_tokens} tokens (protocol "
                          f"{hook['max_tokens']}) and per-cell token budget {cell_tokens} — the live provider "
                          "is a reasoning model whose thinking span alone exceeds the protocol's budget, which "
                          "was pinned for a non-reasoning model; every protocol cap that binds what the arm "
                          "buys (calls per cell, proposals per call) is unchanged")

    def live_factory(budget, seed):
        cassette = out.parent / "cassettes" / f"llm-al-{budget}-{seed}.jsonl"
        provider = llm_ctx.cell(cassette, hook["max_calls_per_cell"], cell_tokens)
        return E.StallProposer(provider, seed=seed, max_tokens=reply_tokens), provider.meter

    prior: dict[tuple, dict] = {}
    if out.exists():
        try:
            saved = json.loads(out.read_text())
        except (json.JSONDecodeError, OSError):
            saved = {}
        if (saved.get("protocol", {}).get("digest") == proto["digest"] and saved.get("budgets") == budgets
                and saved.get("seeds") == seeds and saved.get("arms") == list(proto["arms"])):
            prior = {(r["arm"], r["budget"], r["seed"]): r for r in saved.get("rows", []) if r["status"] == "run"}
            print(f"resuming: {len(prior)} completed cells reused from {out}", flush=True)

    began = time.perf_counter()
    rows, states = [], []
    for budget in budgets:
        for seed in seeds:
            for arm in proto["arms"]:
                row = prior.get((arm, budget, seed))
                if row is None:
                    row = run_cell(arm, budget, seed, proto, costs, window, optimum,
                                   provider_factory=(live_factory if (arm == "llm-al" and llm_ctx) else None))
                    states.extend(row.pop("_states", []))
                rows.append(row)
                print(f"  {arm:11s} budget={budget:2d} seed={seed:>2d}  "
                      + (f"evals={row['real_evaluations']}  regret={row['regret']:+.3f} K"
                         if row["status"] == "run" else row["status"]), flush=True)
    total_seconds = time.perf_counter() - began

    proto["deviations"] = deviations
    document = {"schemaVersion": A.ARTIFACT_SCHEMA_VERSION, "format": A.CAMPAIGN_FORMAT,
                "protocol": {k: proto[k] for k in ("protocol_id", "digest", "status", "frozen_utc",
                                                    "research_question", "case", "arms", "comparisons",
                                                    "statistics", "metrics", "decision_rule", "shared_controls",
                                                    "llm_group_gate", "deviations")},
                "arms": list(proto["arms"]), "budgets": budgets, "seeds": seeds, "optimum": optimum,
                "ladder_costs": costs, "rows": rows,
                "summaries": {str(b): summarise([r for r in rows if r["budget"] == b]) for b in budgets},
                "statistics": compare(rows, proto), "llm_gate": gate_state(llm_ctx is not None)}
    document["llm_estimate"] = None if llm_ctx else build_estimate(rows, states)
    if llm_ctx is not None:
        document["llm_accounting"] = build_accounting(rows, llm_ctx, hook, reply_tokens)
    document["verdict"] = verdict(document)
    document["environment"] = {"python": platform.python_version(), "numpy": np.__version__,
                              "scipy": scipy.__version__, "revision": git_revision(),
                              "total_seconds": round(total_seconds, 1)}
    # The Experiment Artifact Standard (E15C-07): validate, then write strict
    # JSON (allow_nan=False) — a violation raises here, over no previous artifact.
    A.write_artifact(out, document)
    markdown = report(document, {"python": document["environment"]["python"], "numpy": np.__version__,
                                 "scipy": scipy.__version__, "revision": document["environment"]["revision"],
                                 "total_seconds": total_seconds, "costs": costs})
    md_path = Path(args.markdown) if args.markdown else out.with_suffix(".md")
    md_path.write_text(markdown + "\n")
    print(f"\nwrote {out} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
