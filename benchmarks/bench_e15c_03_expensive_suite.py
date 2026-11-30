"""E15C-03 expensive-suite benchmark: method comparison under equal TOTAL compute cost (task 487).

The E15-10 question — does LLM assistance buy simulation savings — could not be
answered on that campaign's own ladder: its top rung cost 0.48-1.30 ms, so GP
fitting and orchestration outweighed the science and "total compute" was
effectively "planner time". This campaign moves the whole comparison onto the
E15C-03 case ``e15c.heat-2d-steady``, whose fine rung is a 128-cell sparse
factorisation measured at ~100 ms per evaluation here, ~70x the coarse rung —
the regime where the science dominates its own campaign.

What is held equal across arms is the BILLED simulation cost: every arm runs
through a costed wrapper that charges the measured wall seconds of each
evaluation (reported as ``function_evaluations``, 1 unit = 1 ms of solver wall
time), so a budget of E top-rung equivalents means "E x the measured fine-rung
seconds" for every arm, and ``campaign.spent`` is billed milliseconds. Budgets:
E in {20, 40, 80} top-rung equivalents; seeds share one master LHS per
(budget, seed) exactly as in E15-10.

What is measured per cell, beyond regret, is the AC-2 breakdown: evaluations per
fidelity, billed simulation seconds, surrogate-fitting seconds (timed by
patching the GP/co-kriging fit entry points), LLM seconds, and planner seconds
as the residue — so the report can answer "did Multi-fidelity BO beat Pure BO
under equal TOTAL compute", not just "under equal top-rung counts".

Arms: fixed-doe, pure-bo, mf-bo, al, llm-al. The LLM arm is the E15-10 shadow
run — the stall hook records every state the live arm would price without ever
calling a provider; the qualification verdict therefore rests on Multi-fidelity
BO vs Pure BO, with the LLM alternative priced as a pre-approval estimate
(parked states -> ``e15_10_llm.estimate_states`` at the pinned deepseek-flash
prices), and running it live is a follow-up behind a user-confirmed ceiling.

Statistics are the declared ones: one exact one-sided Wilcoxon signed-rank per
(comparison, budget, metric) over the paired seeds, Holm-adjusted within
(budget, metric), alpha 0.05, metrics ``regret`` and ``wall_s`` (total
end-to-end cost), paired-bootstrap median-difference CIs, Clopper-Pearson hit
rates; no pooling across budgets.

Run: ``PYTHONPATH=src python benchmarks/bench_e15c_03_expensive_suite.py`` (plus
``--max-seeds 2`` style overrides, recorded as deviations, for smoke runs).
``--report-only`` re-renders the markdown from a stored JSON.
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
from typing import Any

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e14_llm as L  # noqa: E402
import e15_10_llm as E  # noqa: E402
import orbitopt.science as sci  # noqa: E402
import bench_e15_10_campaign as E10  # noqa: E402  (statistics helpers: Wilcoxon, Holm, bootstrap, CP)
from orbitopt.science import registry  # noqa: E402
from orbitopt.science.cases import heat2d  # noqa: E402
from orbitopt.science.surrogates import (StopPolicy, design_window, measure_ladder, run_autonomous,  # noqa: E402
                                         run_bo, sample_ladder)
from orbitopt.science.surrogates.gp import GaussianProcess  # noqa: E402
from orbitopt.science.surrogates.mf import CoKriging  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "benchmarks/results/e15c/e15c_03_expensive_suite.json"
CASE = "e15c.heat-2d-steady"
WINDOW_FRACTION = 0.25
BUDGETS = (20, 40, 80)          # top-rung billed-ms equivalents: equal *total* simulation cost
SEEDS = tuple(range(6))         # six seeds: the smallest paired design whose exact one-sided Wilcoxon p
                                # reaches alpha (p_min = 0.016) with one seed to spare
ARMS = ("fixed-doe", "pure-bo", "mf-bo", "al", "llm-al")
TARGET_REGRET_K = 1.5           # hit threshold on regret vs the analytic optimum, set from the pilot
ALPHA = 0.05
COMPARISONS = (("mf-bo", "pure-bo", "multi-fidelity beats single-fidelity BO"),
               ("llm-al", "al", "LLM assistance beats plain active learning"),
               ("pure-bo", "fixed-doe", "adaptivity beats a static design"))
CONTROL = {"cost_power": 0.5, "candidates_per_step": 256, "gp_restarts": 4, "probe_points": 16,
           "info_weight": 1.0, "initial_ladder": {"fdm-coarse": 10, "fdm-mid": 6, "fdm-fine": 4},
           "stop_policy": {"tolerance": 1e-3, "patience": 8, "uncertainty_threshold": 0.02, "max_steps": 128},
           "llm_adaptive_hook": {"retry_every": 3, "max_calls_per_cell": 4, "max_tokens": 1200}}


def protocol_digest() -> str:
    """Digest of the declared constants — what a stored run was compared against."""
    decl = {"case": CASE, "window_fraction": WINDOW_FRACTION, "budgets": BUDGETS, "seeds": SEEDS,
            "arms": ARMS, "target_regret_K": TARGET_REGRET_K, "alpha": ALPHA, "comparisons": COMPARISONS,
            "control": CONTROL, "benchmark": "orbitopt-e15c-03"}
    body = json.dumps(decl, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(body.encode()).hexdigest()[:16]


# --------------------------------------------------------------------- costed evaluation & timed surrogates
class CostedCase:
    """The case with its solver clock wired in: charges every evaluation's measured wall time.

    The charged ``ComputeMeasure`` is ``function_evaluations`` with 1 unit = 1 ms
    of solver wall time, so a campaign's ``budget`` and ``spent`` ARE billed
    simulation milliseconds — the equal-total-compute currency the AC asks for.
    ``sim_s`` and ``counts`` accumulate per cell (reset by the harness between
    cells) and give the simulation column of the cost breakdown.
    """

    def __init__(self, inner: registry.ExperimentCase) -> None:
        self.inner = inner
        self.contract = inner.contract
        self.sim_s = 0.0
        self.counts: dict[str, int] = {f: 0 for f in inner.contract.fidelities}

    def reset(self) -> None:
        self.sim_s = 0.0
        for level in self.counts:
            self.counts[level] = 0

    def evaluate(self, inputs, fidelity):
        began = time.perf_counter()
        evaluation = self.inner.evaluate(inputs, fidelity)
        seconds = time.perf_counter() - began
        self.sim_s += seconds
        self.counts[fidelity] += 1
        return registry.Evaluation(evaluation.outputs,
                                   sci.ComputeMeasure("function_evaluations", seconds * 1000.0))

    def compute_reference(self):
        return self.inner.compute_reference()


class SurrogateClock:
    """Timed wrappers for the two surrogate fit entry points, with a guard so the co-kriging timer
    owns the GP fits it drives instead of double counting them."""

    def __init__(self) -> None:
        self.seconds = 0.0
        self._inside_cokriging = False
        self._saved = (GaussianProcess.fit, CoKriging.fit)

    def __enter__(self) -> "SurrogateClock":
        clock = self
        gp_fit, ck_fit = self._saved

        def timed_gp_fit(self_gp, dataset):
            if not clock._inside_cokriging:
                began = time.perf_counter()
                out = gp_fit(self_gp, dataset)
                clock.seconds += time.perf_counter() - began
                return out
            return gp_fit(self_gp, dataset)

        def timed_ck_fit(self_ck, *args, **kwargs):
            began = time.perf_counter()
            clock._inside_cokriging = True
            try:
                out = ck_fit(self_ck, *args, **kwargs)
            finally:
                clock._inside_cokriging = False
            clock.seconds += time.perf_counter() - began
            return out

        GaussianProcess.fit = timed_gp_fit
        CoKriging.fit = timed_ck_fit
        return self

    def __exit__(self, *exc) -> bool:
        GaussianProcess.fit, CoKriging.fit = self._saved
        return False


# ------------------------------------------------------------------------------------------ truth & cells
def truth(inputs: dict) -> float:
    """The analytic T_center: the objective, known exactly, so regret is measured not estimated."""
    return float(heat2d.analytic(dict(inputs))["T_center"])


def window_optimum(window) -> tuple[float, dict]:
    """The objective's minimum over the window box: truth is linear in the three informative inputs."""
    best, best_inputs = float("inf"), None
    for corner in np.ndindex(*([2] * len(window.names))):
        inputs = {name: (window.lower_si[i] if bit else window.upper_si[i]) for i, (bit, name)
                  in enumerate(zip(corner, window.names))}
        value = truth(inputs)
        if value < best:
            best, best_inputs = value, inputs
    return best, best_inputs


def run_cell(costed: CostedCase, arm: str, budget: int, seed: int, costs: dict[str, float], window,
             optimum: float) -> dict:
    """One (arm, budget, seed) cell; a crashed arm is a recorded cell_error, never a dead campaign."""
    costed.reset()
    began = time.perf_counter()
    model = costed.contract
    top = model.fidelities[-1]
    output = model.outputs[0].name
    budget_ms = budget * costs[top]
    control = CONTROL
    policy = StopPolicy(**control["stop_policy"])
    states: list = []
    try:
        with SurrogateClock() as clock:
            if arm == "fixed-doe":
                ladder = sample_ladder(costed, window, {top: budget}, seed=seed, output=output,
                                       design_points=max(budget, 12))
                rung = ladder.rungs[top]
                regret = float(rung.y.min()) - optimum
                stop_reason = "fixed design (no loop)"
                campaign_evals = {f: 0 for f in model.fidelities}
                campaign_evals[top] = budget
                llm_s, llm_calls = 0.0, 0
                extra: dict[str, Any] = {}
            elif arm in ("pure-bo", "mf-bo"):
                campaign = run_bo(costed, window, {top: 4} if arm == "pure-bo" else dict(control["initial_ladder"]),
                                  budget_ms, dict(costs), seed=seed, multi_fidelity=(arm == "mf-bo"),
                                  output=output, cost_power=control["cost_power"],
                                  candidates=control["candidates_per_step"], restarts=control["gp_restarts"],
                                  design_points=max(budget, 12), max_steps=policy.max_steps,
                                  exploit_penalty=1.0 if arm == "mf-bo" else 0.0)
                regret = campaign.best_value - optimum
                stop_reason = campaign.stop_reason
                campaign_evals = dict(campaign.evaluations_by_level)
                llm_s, llm_calls = 0.0, 0
                extra = {}
            else:
                collector: list = []
                proposer = E.record_hook(collector) if arm == "llm-al" else None
                campaign = run_autonomous(costed, window, {top: 4}, budget_ms, {top: costs[top]}, stop=policy,
                                          seed=seed, output=output, candidates=control["candidates_per_step"],
                                          probe_points=control["probe_points"],
                                          info_weight=control["info_weight"], cost_power=control["cost_power"],
                                          restarts=control["gp_restarts"], design_points=max(budget, 12),
                                          objective_credit=False, proposer=proposer,
                                          propose_after=control["llm_adaptive_hook"]["retry_every"],
                                          propose_every=control["llm_adaptive_hook"]["retry_every"],
                                          propose_cap=control["llm_adaptive_hook"]["max_calls_per_cell"])
                regret = campaign.best_value - optimum
                stop_reason = campaign.stop.reason
                campaign_evals = dict(campaign.evaluations_by_level)
                llm_s, llm_calls = campaign.llm_wall_s, campaign.llm_calls
                extra = {"llm_proposals": campaign.llm_proposals, "llm_wins": campaign.llm_wins,
                         "llm_failures": campaign.llm_failures}
                if arm == "llm-al":
                    states = collector
                    extra["estimate_calls"] = E.estimate_states(collector)["calls"] if collector else 0
            wall_s = time.perf_counter() - began
    except BaseException as exc:  # noqa: BLE001 - a cell that cannot run is a fact, not a hidden verdict
        return {"arm": arm, "budget": budget, "seed": seed, "status": "cell_error",
                "stop_reason": f"{type(exc).__name__}: {exc}"[:200], "wall_s": time.perf_counter() - began,
                "evaluations_by_level": {}, "top_evaluations": None, "regret": None, "hit": False,
                "sim_s": costed.sim_s, "surrogate_s": 0.0, "llm_s": 0.0, "planner_s": 0.0}
    sim_s = costed.sim_s
    planner_s = max(wall_s - sim_s - clock.seconds - llm_s, 0.0)
    row = {"arm": arm, "budget": budget, "seed": seed, "status": "not_run" if arm == "llm-al" else "run",
           "stop_reason": stop_reason if arm != "llm-al" else "LLM arm shadowed: states recorded, not priced",
           "evaluations_by_level": {k: int(v) for k, v in campaign_evals.items()},
           "evaluations_measured": dict(costed.counts),
           "top_evaluations": int(campaign_evals.get(top, 0)),
           "regret": float(regret), "hit": bool(regret <= TARGET_REGRET_K),
           "sim_s": float(sim_s), "surrogate_s": float(clock.seconds), "llm_s": float(llm_s),
           "planner_s": float(planner_s), "wall_s": float(wall_s), "llm_calls": int(llm_calls), **extra}
    if states:
        row["_states"] = states
    if arm == "llm-al":  # the shadow arm's regret is the al path's; it qualifies for the report, not a live spend
        row["status"] = "run"
    return row


# --------------------------------------------------------------------------------------------- analysis
def collect(paths: list[Path]) -> dict:
    """Merge single-seed shard documents into one campaign document and recompute the analysis.

    Shards run in parallel workers; this refuses mixed digests and duplicate cells and rebuilds
    the summary, statistics and verdict over the full row set, so the verdict never depends on
    the order or the degree of parallelism the cells were produced in.
    """
    docs = [json.loads(p.read_text()) for p in paths]
    digests = {d["protocol_digest"] for d in docs}
    if len(digests) != 1:
        raise SystemExit(f"shards disagree on the protocol: {sorted(digests)}")
    rows = [row for d in docs for row in d["rows"] if row["status"] == "run"]
    keys = [(row["arm"], row["budget"], row["seed"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit("shards overlap: the same (arm, budget, seed) cell appears twice")
    head = docs[0]
    document = {key: head[key] for key in ("format", "protocol_digest", "case", "case_revision", "ladder_nodes",
                                           "ladder_costs", "ladder_wall_s", "ladder_errors", "optimum",
                                           "optimum_inputs", "target_regret_K", "window")}
    document["arms"] = head["arms"]
    document["budgets"] = sorted({row["budget"] for row in rows})
    document["seeds"] = sorted({row["seed"] for row in rows})
    document["ladder_costs_by_shard"] = {p.name: d["ladder_costs"] for p, d in zip(paths, docs)}
    document["deviations"] = [f"COLLECTED from {len(paths)} single-seed shards ({', '.join(p.name for p in paths)}); "
                              "each shard measured its own ladder, and the merged statistics are identical to a "
                              "sequential run of the same grid because every cell is independent"]
    document["summary"] = summarise(rows)
    document["statistics"] = compare(rows)
    document["rows"] = rows
    document["environment"] = dict(head["environment"], shards=[str(p) for p in paths],
                                   total_seconds=max(float(d["environment"]["total_seconds"]) for d in docs),
                                   shard_wall_s=[float(d["environment"]["total_seconds"]) for d in docs])
    estimates = [d["llm_estimate"] for d in docs if d.get("llm_estimate")]
    if len(estimates) == len(docs):
        if len({json.dumps(e["price_usd_per_mtok"], sort_keys=True) + str(e["price_source"])
                for e in estimates}) != 1:
            raise SystemExit("shards disagree on the LLM price source")
        per_call = [call for e in estimates for call in e["per_call"]]
        document["llm_estimate"] = {
            "calls": sum(int(e["calls"]) for e in estimates),
            "usd_reserved_total": sum(float(e["usd_reserved_total"]) for e in estimates),
            "usd_reserved_max_single": max(float(e["usd_reserved_max_single"]) for e in estimates),
            "wire_chars_mean": statistics.fmean([call["wire_chars"] for call in per_call]),
            "per_call": per_call, "price_usd_per_mtok": head["llm_estimate"]["price_usd_per_mtok"],
            "price_source": head["llm_estimate"]["price_source"]}
    document["verdict"] = verdict(document)
    return document


def summarise(rows: list[dict]) -> dict:
    """Per (arm, budget): medians of the endpoints, means of the cost columns, hit rate with its interval."""
    out: dict[str, dict] = {}
    for arm in ARMS:
        by_budget: dict[int, dict] = {}
        cells = [r for r in rows if r["arm"] == arm and r["status"] == "run"]
        for budget in sorted({r["budget"] for r in cells}):
            group = [r for r in cells if r["budget"] == budget]
            regrets = [r["regret"] for r in group]
            hits = sum(r["hit"] for r in group)
            by_budget[budget] = {
                "n": len(group),
                "median_regret": statistics.median(regrets), "mean_regret": statistics.fmean(regrets),
                "hit_rate": hits / len(group), "hit_ci": list(E10._clopper_pearson(hits, len(group))),
                "mean_top_evaluations": statistics.fmean([r["top_evaluations"] for r in group]),
                "mean_evaluations_by_level": {level: statistics.fmean([r["evaluations_by_level"].get(level, 0)
                                                                       for r in group])
                                              for level in sorted({k for r in group for k in r["evaluations_by_level"]})},
                "mean_sim_s": statistics.fmean([r["sim_s"] for r in group]),
                "mean_surrogate_s": statistics.fmean([r["surrogate_s"] for r in group]),
                "mean_planner_s": statistics.fmean([r["planner_s"] for r in group]),
                "mean_llm_s": statistics.fmean([r["llm_s"] for r in group]),
                "median_wall_s": statistics.median([r["wall_s"] for r in group])}
        arm_rows = [r for r in rows if r["arm"] == arm]
        out[arm] = {"by_budget": by_budget,
                    "status_counts": {s: sum(r["status"] == s for r in arm_rows)
                                      for s in {r["status"] for r in arm_rows}}}
    return out


def compare(rows: list[dict]) -> dict:
    """The declared tests: Wilcoxon on regret and on total wall_s per (comparison, budget), Holm within cell."""
    by_key = {(r["arm"], r["budget"], r["seed"]): r for r in rows if r["status"] == "run"}
    seeds = sorted({r["seed"] for r in rows})
    tests: list[dict] = []
    for budget in sorted({r["budget"] for r in rows}):
        raw: dict[tuple, dict] = {}
        for metric in ("regret", "wall_s"):
            for treatment, baseline, contribution in COMPARISONS:
                diffs = []
                for seed in seeds:
                    t, b = by_key.get((treatment, budget, seed)), by_key.get((baseline, budget, seed))
                    if t is None or b is None:
                        continue
                    diffs.append(b[metric] - t[metric])  # positive: treatment cheaper in this currency
                raw[(treatment, metric)] = {"comparison": f"{treatment} vs {baseline}", "contribution": contribution,
                                           "budget": budget, "metric": metric, "n": len(diffs),
                                           "median_diff": statistics.median(diffs) if diffs else float("nan"),
                                           "mean_diff": statistics.fmean(diffs) if diffs else float("nan"),
                                           "ci_median_diff": list(E10._bootstrap_median_ci(diffs)),
                                           "p_raw": E10._wilcoxon(diffs)}
        keys = list(raw)
        adjusted = E10._holm({k: raw[k]["p_raw"] for k in keys})
        for k in keys:
            raw[k]["p_holm"] = adjusted[k]
            raw[k]["reject"] = bool(adjusted[k] < ALPHA and raw[k]["median_diff"] > 0)
            tests.append(raw[k])
    return {"tests": sorted(tests, key=lambda t: (t["budget"], t["metric"], t["comparison"])), "alpha": ALPHA}


def verdict(document: dict) -> str:
    """The AC-3 sentence: does MF-BO (or LLM selection) beat Pure BO under equal total compute?"""
    by = {(t["comparison"], t["budget"], t["metric"]): t for t in document["statistics"]["tests"]}
    budgets = sorted({t["budget"] for t in document["statistics"]["tests"]})
    parts = []
    for budget in budgets:
        regret = by.get(("mf-bo vs pure-bo", budget, "regret"))
        wall = by.get(("mf-bo vs pure-bo", budget, "wall_s"))
        if regret and wall:
            if regret["reject"] and wall["reject"]:
                verdict_text = ("Multi-fidelity BO beats Pure BO: significantly lower regret AND significantly "
                                "lower total wall-clock at equal billed simulation budget")
            elif regret["reject"]:
                verdict_text = ("Multi-fidelity BO reaches significantly lower regret at equal billed budget; "
                                f"total wall-clock difference not significant (p_holm={wall['p_holm']:.3f})")
            elif wall["reject"]:
                verdict_text = ("Multi-fidelity BO reaches the same regret with significantly less total "
                                "wall-clock at equal billed budget")
            else:
                verdict_text = "no significant difference at this budget"
            parts.append(f"**E={budget}** (equal billed {budget * document['ladder_costs']['fdm-fine']:.0f} ms of "
                         f"fine-rung solve): {verdict_text} (p_holm {regret['p_holm']:.3f} on regret, "
                         f"{wall['p_holm']:.3f} on wall_s).")
    llm = [t for t in document["statistics"]["tests"] if t["comparison"] == "llm-al vs al"]
    llm_note = ("The LLM arm ran shadowed (no provider call was made or paid for); its Wilcoxon rows compare the "
                "identical AL path against itself and certify the harness, not the LLM contribution. Live "
                "LLM-assisted selection remains gated behind the E15-10 cost-ceiling rule: the states the stall "
                "hook recorded were priced with the pre-approval estimator instead.")
    return "\n\n".join(parts) + "\n\n" + llm_note


def report(document: dict) -> str:
    """The markdown qualification report."""
    costs = document["ladder_costs"]
    errors = document["ladder_errors"]
    walls = document["ladder_wall_s"]
    top = "fdm-fine"
    lines = ["# E15C-03: expensive scientific benchmark — method comparison under equal total compute", "",
             f"Case `{CASE}` ({document['case_revision']}, digest {document['protocol_digest']}): steady 2-D "
             "conduction with a heterogeneous conductivity, conservative five-point FDM, a fresh sparse LU per "
             "evaluation, closed-form manufactured reference. Budgets are **billed wall-clock milliseconds** "
             "(each arm's evaluator charges the solver's measured seconds), so equal budget means equal total "
             "simulation cost — not merely equal top-rung counts.", "",
             "## Verified cost separation (measured, `measure_ladder`, repeats=3)", "",
             "| rung | grid | billed ms/eval | wall s/eval | max error (K) | reference passed |",
             "|---|---|---|---|---|---|"]
    for rung in ("fdm-coarse", "fdm-mid", "fdm-fine"):
        lines.append(f"| `{rung}` | {document['ladder_nodes'][rung]} cells | {costs[rung]:.1f} | "
                     f"{walls[rung]:.4f} | {errors[rung]['worst']:.3f} | {errors[rung]['reference_passed']} |")
    lines += ["", f"Ratios (billed): mid/coarse **{costs['fdm-mid'] / costs['fdm-coarse']:.1f}x**, "
              f"fine/mid **{costs[top] / costs['fdm-mid']:.1f}x**, fine/coarse "
              f"**{costs[top] / costs['fdm-coarse']:.0f}x** — the cost hierarchy the AC asks for is measured, "
              "not declared. The analytical reference rung costs nothing. Against the E15-10 ladder's top rung "
              "(0.48-1.30 ms) this fine rung is ~100x more expensive per evaluation: the regime where a "
              "campaign's wall clock is its science.", "",
              f"## Campaign", "", f"Arms {', '.join(f'`{a}`' for a in document['arms'])}; budgets "
              f"{document['budgets']} top-rung equivalents (equal billed sim cost, = E x {costs[top]:.0f} ms); "
              f"seeds {document['seeds']}; shared master LHS per (budget, seed); regret against the analytic "
              f"optimum {document['optimum']:.4f} K, hit threshold {document['target_regret_K']} K; stop "
              f"policy and per-step settings as in E15-10. Environment: Python {document['environment']['python']}"
              f", numpy {document['environment']['numpy']}, scipy {document['environment']['scipy']}, orbitopt "
              f"{document['environment']['revision']}; campaign wall "
              f"{document['environment']['total_seconds']:.0f} s"
              + (" (slowest shard; shards ran in parallel)"
                 if "shard_wall_s" in document["environment"] else "") + ".", "",
              "## Per-arm, per-budget summary (means of the cost columns, medians of regret and wall)", "",
              "| budget | arm | n | top evals | evals by rung | regret (med) | hit rate | sim s | surrogate s "
              "| planner s | wall s (med) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for budget in document["budgets"]:
        for arm in document["arms"]:
            cell = document["summary"][arm]["by_budget"].get(budget)
            if not cell:
                continue
            rungs = ", ".join(f"{lv.replace('fdm-', '')}={v:.1f}"
                              for lv, v in cell["mean_evaluations_by_level"].items())
            lines.append(f"| {budget} | `{arm}` | {cell['n']} | {cell['mean_top_evaluations']:.1f} | {rungs} | "
                         f"{cell['median_regret']:.3f} K | {cell['hit_rate']:.2f} "
                         f"[{cell['hit_ci'][0]:.2f}, {cell['hit_ci'][1]:.2f}] | {cell['mean_sim_s']:.1f} | "
                         f"{cell['mean_surrogate_s']:.2f} | {cell['mean_planner_s']:.2f} | "
                         f"{cell['median_wall_s']:.1f} |")
    lines += ["", "## Declared tests (one Wilcoxon per comparison x budget x metric, Holm within cell)", "",
              "| budget | comparison | metric | n | median diff (baseline - treatment) | 95% CI | p_raw | p_holm "
              "| reject |", "|---|---|---|---|---|---|---|---|---|"]
    for test in document["statistics"]["tests"]:
        lines.append(f"| {test['budget']} | {test['comparison']} | {test['metric']} | {test['n']} | "
                     f"{test['median_diff']:+.4f} | [{test['ci_median_diff'][0]:+.4f}, "
                     f"{test['ci_median_diff'][1]:+.4f}] | {test['p_raw']:.4f} | {test['p_holm']:.4f} | "
                     f"{'yes' if test['reject'] else 'no'} |")
    lines += ["", "## Verdict (AC-3)", "", document["verdict"], ""]
    if document.get("llm_estimate"):
        est = document["llm_estimate"]
        lines += [f"Pre-approval estimate for the live LLM arm: **{est['calls']} calls** scheduled by the stall "
                  f"hook across the campaign, worst-case reservation **{est['usd_reserved_total']:.4f} USD** at "
                  f"the pinned prices ({est['price_source']}).", ""]
    if document.get("deviations"):
        lines += ["## Deviations", ""] + [f"- {d}" for d in document["deviations"]] + [""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="E15C-03 expensive-suite campaign; see module docstring")
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT))
    ap.add_argument("--seeds", default=None, help="comma list (recorded as a deviation)")
    ap.add_argument("--budgets", default=None, help="comma list (recorded as a deviation)")
    ap.add_argument("--max-seeds", type=int, default=None, help="cap the seed list (smoke runs, recorded)")
    ap.add_argument("--markdown", default=None)
    ap.add_argument("--report-only", action="store_true", help="re-render the markdown from a stored run")
    ap.add_argument("--collect", nargs="+", default=None, metavar="SHARD.json",
                    help="merge single-seed shard runs into the campaign document instead of running cells")
    args = ap.parse_args()

    if args.collect:
        document = collect([Path(p) for p in args.collect])
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(document, indent=1, sort_keys=False, default=float))
        markdown_path = Path(args.markdown) if args.markdown else out.with_suffix(".md")
        markdown_path.write_text(report(document) + "\n")
        print(f"collected {len(document['rows'])} cells from {len(args.collect)} shards -> {out}\n"
              f"report -> {markdown_path}")
        return 0

    if args.report_only:
        stored = json.loads(Path(args.out).read_text())
        (Path(args.markdown) if args.markdown else Path(args.out).with_suffix(".md")).write_text(
            report(stored) + "\n")
        print(f"re-rendered {args.markdown or Path(args.out).with_suffix('.md')}")
        return 0

    costed = CostedCase(sci.case(CASE))
    model = costed.contract
    window = design_window(sci.case(CASE), WINDOW_FRACTION)
    optimum, optimum_inputs = window_optimum(window)
    reports = measure_ladder(costed, model.fidelities, repeats=3, truth=heat2d.analytic)
    costs = {r.fidelity: r.compute_per_eval for r in reports}
    walls = {r.fidelity: r.wall_s_per_eval for r in reports}
    errors = {r.fidelity: {"worst": max(r.errors.values()), "reference_passed": r.reference_passed}
              for r in reports}
    for low, high in (("fdm-coarse", "fdm-mid"), ("fdm-mid", "fdm-fine")):
        if not (costs[high] >= 4.0 * costs[low] and walls[high] >= 4.0 * walls[low]):
            raise SystemExit(f"cost separation failed: {low} -> {high} billed "
                             f"{costs[high] / costs[low]:.1f}x, wall {walls[high] / walls[low]:.1f}x")
    print(f"cost separation verified: {', '.join(f'{f}={costs[f]:.1f} ms' for f in model.fidelities)}", flush=True)

    seeds = ([int(s) for s in args.seeds.split(",")] if args.seeds else list(SEEDS))
    if args.max_seeds:
        seeds = seeds[: args.max_seeds]
    budgets = ([int(b) for b in args.budgets.split(",")] if args.budgets else list(BUDGETS))
    deviations: list[str] = []
    if args.seeds or args.budgets or args.max_seeds:
        deviations.append(f"RUN DEVIATION: seeds {seeds}, budgets {budgets} — not the declared grid; this run "
                          "is an instrumentation pass, not the qualification verdict")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prior: dict[tuple, dict] = {}
    if out.exists():
        try:
            saved = json.loads(out.read_text())
        except (json.JSONDecodeError, OSError):
            saved = {}
        if (saved.get("protocol_digest") == protocol_digest() and saved.get("budgets") == budgets
                and saved.get("seeds") == seeds and saved.get("arms") == list(ARMS)):
            prior = {(r["arm"], r["budget"], r["seed"]): r for r in saved.get("rows", []) if r["status"] == "run"}
            print(f"resuming: {len(prior)} completed cells reused from {out}", flush=True)

    began = time.perf_counter()
    rows, states_all = [], []
    for budget in budgets:
        for seed in seeds:
            for arm in ARMS:
                row = prior.get((arm, budget, seed))
                if row is None:
                    row = run_cell(costed, arm, budget, seed, costs, window, optimum)
                    states_all.extend(row.pop("_states", []))
                rows.append(row)
                print(f"  {arm:10s} E={budget:2d} seed={seed:>2d}  "
                      + (f"top={row['top_evaluations']}  regret={row['regret']:+.3f} K  sim={row['sim_s']:.1f}s  "
                         f"wall={row['wall_s']:.1f}s" if row["status"] == "run" else row["status"]), flush=True)
    total_seconds = time.perf_counter() - began

    document = {"format": "orbitopt-e15c-03-1.0", "protocol_digest": protocol_digest(),
                "case": CASE, "case_revision": heat2d.__doc__.splitlines()[0],
                "ladder_nodes": dict(heat2d.LADDER_NODES), "ladder_costs": costs, "ladder_wall_s": walls,
                "ladder_errors": errors, "arms": list(ARMS), "budgets": budgets, "seeds": seeds,
                "optimum": optimum, "optimum_inputs": optimum_inputs, "target_regret_K": TARGET_REGRET_K,
                "window": {"names": list(window.names), "lower_si": list(window.lower_si),
                           "upper_si": list(window.upper_si)},
                "summary": summarise(rows), "statistics": compare(rows), "deviations": deviations,
                "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
                "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                "scipy": scipy.__version__, "host": os.uname().nodename,
                                "revision": git_revision(), "total_seconds": total_seconds}}
    document["verdict"] = verdict(document)
    if states_all:
        document["llm_estimate"] = E.estimate_states(states_all)
    out.write_text(json.dumps(document, indent=1, sort_keys=False, default=float))
    markdown_path = Path(args.markdown) if args.markdown else out.with_suffix(".md")
    markdown_path.write_text(report(document) + "\n")
    print(f"campaign: {len(rows)} cells in {total_seconds:.0f} s -> {out}\nreport -> {markdown_path}")
    return 0


def git_revision() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


if __name__ == "__main__":
    sys.exit(main())
