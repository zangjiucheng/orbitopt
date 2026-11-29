"""E14C-08: benchmark statistical protocol v4 — pre-registered, frozen, and implemented here before any use.

v3 carried one flaw that changed a headline: the paired Wilcoxon for the cost endpoints ran over ALL scoring
instances (``inf`` where an arm never solved), while the ERT ratio CI ran only over instances where BOTH arms
solved. The effect size and its significance therefore came from different samples, and E-LLM vs E could print
"superior" on evaluations with the significance pointing the other way. v3 kept its frozen protocol and annotated
the anomaly, which was correct; v4 replaces the protocol for future campaigns.

The rule v4 enforces, structurally: **an effect size, its CI, and its test must come from one declared sample
set, and no verdict may splice statistics from different sample sets.** Each reporting family below owns one
sample set and answers its own question; the report shows them side by side and never merges them into one word.

Families (all seeded, all deterministic):
  pos              probability of solving — every cell; paired cluster sign-flip + cluster bootstrap CI.
  conditional_cost cost given the instance was solved by BOTH arms — joint-success instances only; paired
                   Wilcoxon on per-instance log-ratio of conditional ERT + cluster bootstrap CI, same instances.
  censored_ttt     time-to-target with right censoring — every cell, failures censored at their budget;
                   Kaplan-Meier curves + a cluster sign-flip test on per-instance Mantel-Cox contributions.
                   Descriptive-supporting: it never issues a superior/inferior word by itself.
  profiles         performance and data profiles — every cell, per arm, descriptive only.

The E14C-06 three-way structure partition is frozen here as a table with its derivation rule, so this protocol
stands alone; E14C-06 may revise it in a later protocol version.

Not part of the campaign code digest (like ``e14_analysis.py``): nothing here changes a cell's result.
CLI: ``python benchmarks/e14_stats_v4.py freeze|verify|analyze [cells.csv]|retrospective``.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO / "benchmarks"), str(REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e14_common as C

P, A, M = C.P, C.A, C.M
VERSION = "orbitopt.e14-statistics/4"
V4_RESULTS = REPO / "benchmarks" / "results" / "e14-v4"
FREEZE_PATH = V4_RESULTS / "statistics-v4.freeze.json"
V3_CELLS = REPO / "benchmarks" / "results" / "e14-v3" / "cells.csv"

ALPHA, CONFIDENCE = M.ALPHA, M.CONFIDENCE
RESAMPLES, SEED = M.BOOTSTRAP_RESAMPLES, M.BOOTSTRAP_SEED
#: comparisons claimed on, same five pairs as the frozen primary family (spec arm E is campaign arm E-LLM);
#: E-LLM vs E-rule is exploratory, its own Holm family, as in v3
PRIMARY = tuple(tuple("E-LLM" if a == "E" else a for a in pair) for pair in A.PRIMARY_COMPARISONS)
EXPLORATORY = (("E-LLM", "E-rule"),)

#: grids fixed now, before any analysis; a profile is read nowhere else than on this grid
TAU_GRID = (1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0)
BUDGET_FRACTIONS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)

#: the E14C-06 partition, frozen for v4. Rule: well_known -> symbolically_disclosed; else blackbox or brute_force
#: reference -> novel_composed; else structure_hidden. The table is the authority; a test checks it against the rule.
PARTITION_SYMBOLIC = "symbolically_disclosed"
PARTITION_HIDDEN = "structure_hidden"
PARTITION_NOVEL = "novel_composed"
PARTITION: dict[str, str] = {}
for _i in P.INSTANCES:
    if _i.split != "scoring":
        continue
    if _i.well_known:
        PARTITION[_i.id] = PARTITION_SYMBOLIC
    elif _i.blackboxes or _i.reference.method == "brute_force":
        PARTITION[_i.id] = PARTITION_NOVEL
    else:
        PARTITION[_i.id] = PARTITION_HIDDEN

SAMPLE_SETS = {
    "all_cells": "every scored cell in scope, failures included",
    "joint_success": "instances in scope where treatment and control each solved at least one seed; "
                     "the same instances feed the effect, the CI and the test",
}

PROTOCOL_V4: dict = {
    "version": VERSION,
    "status": "pre-registered and frozen by E14C-08; supersedes the v3 statistics section for future campaigns; "
              "v1/v2/v3 freezes stay as run and are never rewritten",
    "why": "v3 Wilcoxon used all 29 instances while the ERT ratio CI used only jointly-successful ones; an effect "
           "size and a test from different samples produced a contradictory 'superior' label (E-LLM vs E, "
           "evaluations, v3 report). v4 gives every family one sample set and forbids splicing.",
    "principle": "one statistic = one declared sample set (reported with n_cells/n_instances/censored); "
                 "a verdict word may cite only its own family's p and CI; families are reported side by side; "
                 "a descriptive family never yields superior/inferior",
    "alpha": ALPHA,
    "confidence": CONFIDENCE,
    "bootstrap": {"resamples": RESAMPLES, "seed": SEED, "unit": "instance within family stratum (as v3)"},
    "signflip": {"unit": "instance", "method": "exact for binary discordance (metrics.cluster_sign_flip_p); "
                 "Monte-Carlo on per-instance Mantel-Cox contributions for censored time",
                 "resamples": RESAMPLES, "seed": SEED},
    "families": {
        "pos": {"question": "how often does the arm solve the instance, and does the treatment solve more often",
                "sample_set": "all_cells",
                "statistics": ["solve rate + cluster bootstrap CI per arm",
                               "paired cluster sign-flip p, cluster bootstrap CI of the per-instance rate difference",
                               "exact McNemar on seed 0 as consistency check"],
                "verdict": "allowed: M.verdict on (Holm p, CI oriented treatment-better, informative instances)"},
        "conditional_cost": {"question": "on instances BOTH arms solved, how do the conditional ERTs compare",
                             "sample_set": "joint_success",
                             "statistics": ["per-instance ln(ERT_treatment / ERT_control)",
                                            "exact paired Wilcoxon over those instances",
                                            "cluster bootstrap CI of the mean negative log-ratio (positive = cheaper)",
                                            "coverage: joint_success instances / scope instances, always printed"],
                                "verdict": "allowed within the joint-success claim, worded 'conditional'; "
                                           "not testable below metrics.MIN_CLUSTERS_FOR_CLAIM instances"},
        "censored_ttt": {"question": "with failures read as right-censored at their budget, how fast do the arms "
                                     "reach target over ALL cells",
                         "sample_set": "all_cells",
                         "statistics": ["Kaplan-Meier solve curve at BUDGET_FRACTIONS of the budget",
                                        "KM median time-to-target or 'not reached'",
                                        "cluster sign-flip p on summed per-instance Mantel-Cox contributions"],
                         "verdict": "descriptive: the test p is reported, but the family issues no "
                                    "superior/inferior word (cell-level ties/clustering make it supporting evidence)"},
        "profiles": {"question": "what share of cells does each arm solve within a multiple of the best cost / "
                                 "of the budget",
                     "sample_set": "all_cells",
                     "statistics": ["performance profile on TAU_GRID (evaluations)",
                                    "data profile on BUDGET_FRACTIONS (evaluations)"],
                     "verdict": "descriptive only"},
    },
    "scopes": ["overall"] + sorted(M.ANALYSIS_GROUPS) + [PARTITION_SYMBOLIC, PARTITION_HIDDEN, PARTITION_NOVEL],
    "holm": "over the primary comparisons x {pos, conditional_cost.evaluations, conditional_cost.wall_clock} "
            "within each scope, as in v3; censored_ttt and profiles are descriptive and unadjusted",
    "partition_rule": "well_known -> symbolically_disclosed; else blackboxes or brute_force reference -> "
                      "novel_composed; else structure_hidden",
    "partition": dict(sorted(PARTITION.items())),
    "grids": {"tau": list(TAU_GRID), "budget_fractions": list(BUDGET_FRACTIONS)},
    "cost_endpoints": ["evaluations", "wall_clock"],
    "alarm_rule": "v3's scorer alarm rule applies before any family (a gap below -tolerance - slack is no success)",
}


def protocol_v4_digest() -> str:
    return C.digest(PROTOCOL_V4)


# ------------------------------------------------------------------------------------------------------ freeze
def freeze_doc() -> dict:
    return C.sealed({"schema": "orbitopt.e14-statistics.freeze/1", "protocol_digest": protocol_v4_digest(),
                     "module_sha256": C.file_sha256(Path(__file__)),
                     "protocol": PROTOCOL_V4})


def write_freeze() -> dict:
    V4_RESULTS.mkdir(parents=True, exist_ok=True)
    doc = freeze_doc()
    C.write_json_atomic(FREEZE_PATH, doc)
    return doc


def check_freeze() -> str:
    """The frozen protocol digest, refusing a missing/tampered freeze or a module that drifted from it."""
    if not FREEZE_PATH.exists():
        raise FileNotFoundError(f"{FREEZE_PATH}: no frozen v4 statistics; run `e14_stats_v4.py freeze`")
    doc = json.loads(FREEZE_PATH.read_text())
    if not C.seal_ok(doc):
        raise RuntimeError(f"{FREEZE_PATH}: content digest does not match")
    if doc["protocol_digest"] != protocol_v4_digest():
        raise RuntimeError("e14_stats_v4.py no longer matches the frozen protocol; v4 is frozen — "
                           "a change needs a new protocol version, not an edit")
    return doc["protocol_digest"]


# -------------------------------------------------------------------------------------------- statistical core
def km_curve(observations: list[tuple[float, bool]]) -> list[tuple[float, float]]:
    """Kaplan-Meier step curve [(t, S(t))] after each event; S = P(not yet solved), S(0)=1.

    ``observations`` are (time, event) with event=True meaning target reached at that time and False a right
    censoring; at a tied time events are processed before censorings (the standard convention).
    """
    obs = sorted(observations, key=lambda te: (te[0], not te[1]))
    n, surv, curve = len(obs), 1.0, []
    i = 0
    while i < len(obs) and surv > 0.0:
        t = obs[i][0]
        events = sum(1 for tt, ev in obs[i:] if tt == t and ev)
        if events:
            at_risk = sum(1 for o in obs if o[0] >= t)
            surv *= (at_risk - events) / at_risk
            curve.append((t, surv))
        i += sum(1 for o in obs[i:] if o[0] == t)
    return curve


def km_at(curve: list[tuple[float, float]], t: float) -> float:
    """Solved fraction by time t = 1 - KM survival (0 before the first event)."""
    surv = 1.0
    for ct, s in curve:
        if ct > t:
            break
        surv = s
    return 1.0 - surv


def km_median(curve: list[tuple[float, float]]) -> float | None:
    for t, s in curve:
        if s <= 0.5:
            return t
    return None


def logrank_contrib(times_t: list[float], events_t: list[bool],
                    times_c: list[float], events_c: list[bool]) -> tuple[float, float]:
    """Mantel-Cox (O - E, variance) for one cluster, treatment as group 1; events before censorings at ties.

    Summing contributions over instances keeps the log-rank statistic additive in the cluster, so the cluster
    sign-flip permutation applies exactly as it does for binary discordance.
    """
    pooled = sorted(set(times_t) | set(times_c))
    oe = var = 0.0
    for t in pooled:
        n1 = sum(1 for x in times_t if x >= t)
        n2 = sum(1 for x in times_c if x >= t)
        n, d = n1 + n2, sum(1 for x, e in zip(times_t, events_t) if x == t and e) \
            + sum(1 for x, e in zip(times_c, events_c) if x == t and e)
        if not n or not d or n1 == 0 or n2 == 0:
            continue
        e_ = d * n1 / n
        oe += sum(1 for x, e in zip(times_t, events_t) if x == t and e) - e_
        if n > 1:
            var += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    return oe, var


def signflip_p(values: list[float], resamples: int = RESAMPLES, seed: int = SEED) -> float:
    """Two-sided Monte-Carlo sign-flip p for a sum of independent per-cluster signed contributions."""
    informative = [v for v in values if v != 0.0]
    if not informative:
        return 1.0
    rng = random.Random(seed)
    observed, hits = abs(sum(informative)), 0
    for _ in range(resamples):
        s = sum(v if rng.random() < 0.5 else -v for v in informative)
        hits += abs(s) >= observed - 1e-12
    return (hits + 1) / (resamples + 1)


def _ert(costs: list[float]) -> float:
    """Conditional ERT: mean cost over the successful cells of one instance."""
    return fmean(costs)


# ------------------------------------------------------------------------------------------------- cell model
def load_cells(path: Path) -> list[dict]:
    """Cells from a campaign cells.csv, with the v3 alarm rule applied so success means what v3 analysis meant."""
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["status"] == "not_run":
                continue
            inst = P.by_id(r["instance_id"])
            gap = C.num(r["gap"]) if r["gap"] not in ("", None) else math.inf
            alarm = math.isfinite(gap) and gap < -(C.allowed_gap(inst) + C.ALARM_SLACK)
            success = r["success"] == "True" and not alarm
            rows.append({"arm_id": r["arm_id"], "instance_id": r["instance_id"], "family": r["family"],
                         "group": r["group"], "seed": int(r["seed"]), "success": success,
                         "evaluations": C.num(r["n_evaluations"]), "budget_evaluations": C.num(r["budget_evaluations"]),
                         "wall_clock_s": C.num(r["wall_clock_s"]), "wall_budget_s": A.BUDGET.wall_clock_s})
    return rows


def _cost(row: dict, endpoint: str) -> float:
    return row["evaluations"] if endpoint == "evaluations" else row["wall_clock_s"]


def _budget(row: dict, endpoint: str) -> float:
    return row["budget_evaluations"] if endpoint == "evaluations" else row["wall_budget_s"]


# -------------------------------------------------------------------------------------------------- families
def pos_arm(rows: list[dict]) -> dict:
    by_inst: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_inst[r["instance_id"]].append(r)
    rates = {i: sum(1 for r in c if r["success"]) / len(c) for i, c in by_inst.items()}
    strata = {i: P.by_id(i).family for i in rates}
    ci = M.cluster_bootstrap_ci(rates, strata, RESAMPLES, SEED, CONFIDENCE) if rates else (0.0, 0.0)
    return {"cells": len(rows), "instances": len(rates), "solved_cells": sum(1 for r in rows if r["success"]),
            "solve_rate": sum(rates.values()) / len(rates) if rates else None,
            "ci": [ci[0], ci[1]]}


def pos_paired(t_rows: list[dict], c_rows: list[dict], strata: dict) -> dict:
    t, c = _by_instance(t_rows), _by_instance(c_rows)
    insts = sorted(set(t) & set(c))
    disc, diff = [], {}
    mcmc = [0, 0]
    for i in insts:
        ts = {r["seed"]: r["success"] for r in t[i]}
        cs = {r["seed"]: r["success"] for r in c[i]}
        only_t = sum(1 for s in ts if ts[s] and not cs.get(s, False))
        only_c = sum(1 for s in cs if cs[s] and not ts.get(s, False))
        disc.append(only_t - only_c)
        diff[i] = (sum(ts.values()) - sum(cs.values())) / len(ts)
        if ts.get(0) and not cs.get(0):
            mcmc[0] += 1
        elif cs.get(0) and not ts.get(0):
            mcmc[1] += 1
    ci = M.cluster_bootstrap_ci(diff, strata, RESAMPLES, SEED, CONFIDENCE) if insts else (0.0, 0.0)
    informative = sum(1 for d in disc if d != 0)
    return {"sample_set": "all_cells", "n_cells": len(t_rows) + len(c_rows), "n_instances": len(insts),
            "n_informative": informative, "mean_rate_diff": fmean(diff.values()) if insts else None,
            "ci": [ci[0], ci[1]], "p": M.cluster_sign_flip_p(disc) if insts else 1.0,
            "mcnemar_seed0": M.exact_mcnemar_p(mcmc[0], mcmc[1])}


def _by_instance(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        out[r["instance_id"]].append(r)
    return out


def conditional_pair(t_rows: list[dict], c_rows: list[dict], endpoint: str, strata: dict) -> dict:
    """Cost conditional on solving, over instances where BOTH arms solved >= 1 seed; one sample, three statistics."""
    t, c = _by_instance(t_rows), _by_instance(c_rows)
    joint, ratios = [], {}
    for i in sorted(set(t) & set(c)):
        sc_t = [r for r in t[i] if r["success"]]
        sc_c = [r for r in c[i] if r["success"]]
        if sc_t and sc_c:
            joint.append(i)
            ratios[i] = math.log(_ert([_cost(r, endpoint) for r in sc_t])) \
                - math.log(_ert([_cost(r, endpoint) for r in sc_c]))
    neg = {i: -v for i, v in ratios.items()}
    ci = M.cluster_bootstrap_ci(neg, strata, RESAMPLES, SEED, CONFIDENCE) if joint else (0.0, 0.0)
    return {"sample_set": "joint_success", "n_cells": sum(1 for r in t_rows + c_rows if r["success"]),
            "n_instances": len(joint), "coverage": f"{len(joint)}/{len(set(t) | set(c))}",
            "instances": joint, "ert_treated": {i: _ert([_cost(r, endpoint) for r in t[i] if r["success"]])
                                                for i in joint},
            "ert_control": {i: _ert([_cost(r, endpoint) for r in c[i] if r["success"]]) for i in joint},
            "mean_neg_log_ratio": fmean(neg.values()) if joint else None,
            "ci": [ci[0], ci[1]], "p": M.wilcoxon_signed_rank_p([ratios[i] for i in joint]) if joint else 1.0,
            "test": "exact paired Wilcoxon on the same joint-success instances as the effect and CI"}


def ttt_family(t_rows: list[dict], c_rows: list[dict], endpoint: str) -> dict:
    """Time-to-target over ALL cells, failures right-censored at each cell's own budget.

    Times enter as fractions of the cell's budget so curves pool across instances with different budgets; the
    median is therefore read in budget fractions. Contributions are per-instance Mantel-Cox (raw times within
    the instance), summed and tested by cluster sign-flip.
    """
    scale = lambda r: (lambda cap, b: cap / b)(min(_cost(r, endpoint), _budget(r, endpoint)),  # noqa: E731
                                               _budget(r, endpoint) or 1.0)
    t_by, c_by = _by_instance(t_rows), _by_instance(c_rows)
    contribs = []
    for i in sorted(set(t_by) & set(c_by)):
        oe, _ = logrank_contrib([scale(r) for r in t_by[i]], [r["success"] for r in t_by[i]],
                                [scale(r) for r in c_by[i]], [r["success"] for r in c_by[i]])
        contribs.append(oe)
    obs = lambda rows: [(scale(r), r["success"]) for r in rows]  # noqa: E731
    kt, kc = km_curve(obs(t_rows)), km_curve(obs(c_rows))
    return {"sample_set": "all_cells", "n_cells": len(t_rows) + len(c_rows),
            "n_instances": len(set(t_by) | set(c_by)),
            "n_censored": sum(1 for r in t_rows + c_rows if not r["success"]),
            "km_solved_fraction": {arm: {str(f): km_at(k, f) for f in BUDGET_FRACTIONS}
                                   for arm, k in (("treatment", kt), ("control", kc))},
            "median_ttt_budget_fraction": {"treatment": km_median(kt), "control": km_median(kc)},
            "oe_sum": sum(contribs), "p": signflip_p(contribs)}


def profiles(rows: list[dict]) -> dict:
    """Per-arm performance profile (cost vs the best arm's cost on the cell) and data profile (vs the budget)."""
    by_cell: dict[tuple, dict[str, float]] = defaultdict(dict)
    for r in rows:
        cost = _cost(r, "evaluations") if r["success"] else math.inf
        by_cell[(r["instance_id"], r["seed"])][r["arm_id"]] = cost
    out = {}
    for arm in sorted({r["arm_id"] for r in rows}):
        perf, data = {}, {}
        for tau in TAU_GRID:
            hits = sum(1 for costs in by_cell.values()
                       if math.isfinite(costs.get(arm, math.inf))
                       and costs[arm] <= tau * min(costs.values()))
            perf[str(tau)] = hits / len(by_cell)
        for f in BUDGET_FRACTIONS:
            hits = sum(1 for r in rows if r["arm_id"] == arm and r["success"] and _cost(r, "evaluations")
                       <= f * _budget(r, "evaluations"))
            n_arm = sum(1 for r in rows if r["arm_id"] == arm)
            data[str(f)] = hits / n_arm if n_arm else 0.0
        out[arm] = {"performance_profile": perf, "data_profile": data}
    return out


# --------------------------------------------------------------------------------------------------- report
def analyze_v4(rows: list[dict], ran: list[str]) -> dict:
    """Every family, per scope and primary comparison, each statistic stamped with its own sample set."""
    strata = {i.id: i.family for i in P.INSTANCES}
    scoring = {i.id for i in P.INSTANCES if i.split == "scoring"}
    present = {r["instance_id"] for r in rows} & scoring
    scopes = {"overall": sorted(present)}
    for g, classes in M.ANALYSIS_GROUPS.items():
        scopes[g] = sorted(i for i in present if P.by_id(i).problem_class in classes)
    for cat in (PARTITION_SYMBOLIC, PARTITION_HIDDEN, PARTITION_NOVEL):
        scopes[cat] = sorted(i for i in present if PARTITION[i] == cat)
    arms_ran = sorted(set(ran) & {r["arm_id"] for r in rows})
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_arm[r["arm_id"]].append(r)
    marginals, profiles_scope = {}, {}
    for scope, ids in scopes.items():
        idset = set(ids)
        marginals[scope] = {arm: pos_arm([r for r in by_arm[arm] if r["instance_id"] in idset])
                            for arm in arms_ran} if ids else {}
        profiles_scope[scope] = profiles([r for r in rows if r["instance_id"] in idset]) if ids else {}
    comparisons = []
    pairs = [(p, "primary") for p in PRIMARY] + [(p, "exploratory (post-freeze, as in v3)") for p in EXPLORATORY]
    for scope, ids in scopes.items():
        idset = set(ids)
        for (treat, ctrl), family in pairs:
            if treat not in arms_ran or ctrl not in arms_ran or not ids:
                continue
            t = [r for r in by_arm[treat] if r["instance_id"] in idset]
            c = [r for r in by_arm[ctrl] if r["instance_id"] in idset]
            sub = {i: strata[i] for i in ids}
            comp = {"scope": scope, "treatment": treat, "control": ctrl, "family": family, "protocol": VERSION,
                    "pos": pos_paired(t, c, sub),
                    "conditional_cost": {ep: conditional_pair(t, c, ep, sub) for ep in ("evaluations", "wall_clock")},
                    "censored_ttt": {ep: ttt_family(t, c, ep) for ep in ("evaluations", "wall_clock")}}
            comparisons.append(comp)
    _holm_v4(comparisons)
    _verdicts_v4(comparisons)
    return {"protocol_digest": protocol_v4_digest(), "arms_run": arms_ran,
            "sample_note": "each family lists its own n; pos/ttt/profiles use all cells in scope, "
                           "conditional_cost uses joint-success instances only",
            "marginals": marginals, "profiles": profiles_scope, "comparisons": comparisons}


def _holm_v4(comparisons: list[dict]) -> None:
    """Holm over the primary comparisons x the three claim statistics, per scope and per family (as in v3)."""
    for key in {(c["scope"], c["family"]) for c in comparisons}:
        group = [c for c in comparisons if (c["scope"], c["family"]) == key]
        pv = {}
        for k, c in enumerate(group):
            pv[f"{k}:pos"] = c["pos"]["p"]
            for ep in ("evaluations", "wall_clock"):
                pv[f"{k}:cond:{ep}"] = c["conditional_cost"][ep]["p"]
        adj = M.holm(pv)
        for k, c in enumerate(group):
            c["pos"]["p_holm"] = adj[f"{k}:pos"]
            c["conditional_cost"]["holm_family_size"] = len(pv)
            for ep in ("evaluations", "wall_clock"):
                c["conditional_cost"][ep]["p_holm"] = adj[f"{k}:cond:{ep}"]


def _verdicts_v4(comparisons: list[dict]) -> None:
    """Per-family verdicts only. There is deliberately no combined verdict field anywhere in the document."""
    for c in comparisons:
        p = c["pos"]
        c["pos"]["verdict"] = M.verdict(p["p_holm"], tuple(p["ci"]), p["n_informative"])
        for ep in ("evaluations", "wall_clock"):
            cc = c["conditional_cost"][ep]
            cc["verdict"] = ("not testable" if cc["n_instances"] < M.MIN_CLUSTERS_FOR_CLAIM else
                             M.verdict(cc["p_holm"], tuple(cc["ci"]), cc["n_instances"]))
            cc["claim_wording"] = f"{cc['verdict']} (conditional on both arms solving, {cc['coverage']} instances)"
        c["censored_ttt"]["claim_wording"] = ("descriptive: sign-flip p on censored time-to-target over all cells; "
                                              "no superiority word by this family alone")


# --------------------------------------------------------------------------------------- campaign v4 live analysis
def analyze_campaign(cells: Path) -> dict:
    """The campaign's OWN scored cells analysed under protocol v4 (E14C-09's report path): not post hoc.
    Cells may cover any subset of arms; comparisons are computed only for arms that ran, and the report must
    publish arms_not_run beside them."""
    check_freeze()
    rows = load_cells(cells)
    ran = sorted({r["arm_id"] for r in rows})
    report = analyze_v4(rows, ran)
    report["schema"] = "orbitopt.e14-statistics.v4-analysis/1"
    report["post_hoc"] = None
    report["cells_source"] = cells.relative_to(REPO).as_posix() if cells.is_relative_to(REPO) else str(cells)
    report["arms_in_cells"] = ran
    return report


def _v4_tables(report: dict) -> list[str]:
    lines = ["## Probability of solving (all cells; verdict allowed)\n",
             "| comparison | scope | n_inst | informative | p_holm | CI | verdict |", "|---|---|---|---|---|---|---|"]
    for c in report["comparisons"]:
        p = c["pos"]
        lines.append(f"| {c['treatment']} vs {c['control']} | {c['scope']} | {p['n_instances']} "
                     f"| {p['n_informative']} | {p['p_holm']:.4g} | [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}] "
                     f"| {p['verdict']} |")
    for ep in ("evaluations", "wall_clock"):
        lines += [f"\n## Conditional cost ({ep}) — joint-success instances only (verdict is conditional)\n",
                  "| comparison | scope | joint n | coverage | mean −ln ratio | p_holm | CI | claim wording |",
                  "|---|---|---|---|---|---|---|---|"]
        for c in report["comparisons"]:
            cc = c["conditional_cost"][ep]
            mnr = cc["mean_neg_log_ratio"]
            nums = (f"{mnr:+.3f} | {cc['p_holm']:.4g} | [{cc['ci'][0]:+.3f}, {cc['ci'][1]:+.3f}] "
                    f"| {cc['claim_wording']}" if mnr is not None
                    else f"— | — | — | joint-success set empty ({cc['coverage']} instances)")
            lines.append(f"| {c['treatment']} vs {c['control']} | {c['scope']} | {cc['n_instances']} "
                         f"| {cc['coverage']} | {nums} |")
    for ep in ("evaluations", "wall_clock"):
        lines += [f"\n## Censored time-to-target ({ep}) — all cells, descriptive\n",
                  "| comparison | scope | cells | censored | KM median T/E (budget fraction) | p |",
                  "|---|---|---|---|---|---|"]
        for c in report["comparisons"]:
            tt = c["censored_ttt"][ep]
            med = tt["median_ttt_budget_fraction"]
            fmt = lambda v: "not reached" if v is None else f"{v:.3g}"  # noqa: E731
            lines.append(f"| {c['treatment']} vs {c['control']} | {c['scope']} | {tt['n_cells']} "
                         f"| {tt['n_censored']} | {fmt(med['treatment'])} / {fmt(med['control'])} | {tt['p']:.4g} |")
    return lines


def render_campaign(report: dict) -> str:
    lines = [f"# Campaign scored cells under statistical protocol v4\n",
             f"Protocol digest `{report['protocol_digest']}`; cells from `{report['cells_source']}`; "
             f"arms analysed: {', '.join(report['arms_run'])}. Every statistic is stamped with its own sample "
             f"set; no verdict splices families. Scores for arms absent from these cells are not in scope here.\n",
             "## Solve-rate marginals (overall; all cells, cluster bootstrap CI)\n",
             "| arm | cells | instances | solve rate | 95% CI |", "|---|---|---|---|---|"]
    for arm in report["arms_run"]:
        m = report["marginals"]["overall"].get(arm)
        if m and m["solve_rate"] is not None:
            lines.append(f"| {arm} | {m['cells']} | {m['instances']} | {m['solve_rate']:.3f} "
                         f"| [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}] |")
        else:
            lines.append(f"| {arm} | — | — | no scored cells in scope | — |")
    lines += [""] + _v4_tables(report)
    lines += ["\n## Performance and data profiles (descriptive; overall scope)\n",
              "```json", json.dumps(report["profiles"]["overall"], indent=2, sort_keys=True), "```"]
    return "\n".join(lines) + "\n"


def analyse_and_write(cells: Path) -> Path:
    report = analyze_campaign(cells)
    C.write_json_atomic(cells.parent / "statistics-v4.json", C.sealed(C.jsonable(report)))
    (cells.parent / "statistics-v4.md").write_text(render_campaign(report))
    return cells.parent


# --------------------------------------------------------------------------------------- retrospective (v3 data)
def retrospective(v3_cells: Path = V3_CELLS) -> dict:
    """POST HOC: v3's scored cells re-analysed under protocol v4. Labelled; not a new qualification run."""
    rows = load_cells(v3_cells)
    ran = sorted({r["arm_id"] for r in rows})
    report = analyze_v4(rows, ran)
    report["schema"] = "orbitopt.e14-statistics.v4-retrospective/1"
    report["post_hoc"] = ("protocol v4 (frozen by E14C-08 AFTER campaign v3) applied to v3's frozen cells.csv as "
                          "a retrospective check of the v3 anomaly; scored numbers in the v3 report are unchanged")
    report["v3_anomaly_check"] = _anomaly_check(report)
    return report


def _anomaly_check(report: dict) -> dict:
    """What v4 says about the comparisons the v3 report labelled on cost: the E-arm rows, overall."""
    out = {}
    for c in report["comparisons"]:
        if c["scope"] != "overall" or c["treatment"] != "E-LLM":
            continue
        out[f"{c['treatment']} vs {c['control']}"] = {
            "pos": {k: c["pos"][k] for k in ("n_informative", "p", "p_holm", "verdict")},
            "conditional_cost_evaluations": {k: c["conditional_cost"]["evaluations"][k]
                                             for k in ("n_instances", "coverage", "p", "p_holm", "claim_wording")},
            "censored_ttt_evaluations": {k: c["censored_ttt"]["evaluations"][k]
                                         for k in ("n_cells", "n_censored", "p", "median_ttt_budget_fraction")}}
    return out


def render_retrospective(report: dict) -> str:
    lines = [f"# Campaign v3 data under statistical protocol v4 — POST HOC\n",
             f"Protocol digest `{report['protocol_digest']}`. {report['post_hoc']}\n"]
    lines += _v4_tables(report)
    lines += ["\n## The v3 anomaly, re-read\n", "```json",
              json.dumps(report["v3_anomaly_check"], indent=2, sort_keys=True), "```"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------------ main
def main(argv: list[str]) -> int:
    what = argv[1] if len(argv) > 1 else "verify"
    if what == "freeze":
        doc = write_freeze()
        print(f"wrote {FREEZE_PATH} protocol_digest={doc['protocol_digest']}")
        return 0
    if what == "verify":
        print(f"protocol v4 digest {check_freeze()} — freeze intact")
        return 0
    if what == "analyze":
        cells = Path(argv[2]) if len(argv) > 2 else C.RESULTS_DIR / "cells.csv"
        out = analyse_and_write(cells)
        print(f"wrote {out / 'statistics-v4.json'} and {out / 'statistics-v4.md'} (protocol digest "
              f"{protocol_v4_digest()})")
        return 0
    if what == "retrospective":
        check_freeze()
        report = retrospective()
        C.write_json_atomic(V4_RESULTS / "retrospective-v3.json", C.sealed(C.jsonable(report)))
        (V4_RESULTS / "retrospective-v3.md").write_text(render_retrospective(report))
        print(f"wrote {V4_RESULTS}/retrospective-v3.{{json,md}}")
        return 0
    raise SystemExit(f"unknown command {what!r}; use freeze | verify | analyze [cells.csv] | retrospective")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
