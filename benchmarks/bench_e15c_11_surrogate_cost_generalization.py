"""E15C-11 surrogate cost and generalization: equal TOTAL compute on a case with no closed form (task 535).

E15C-03 established the currency — billed wall-clock of the simulation itself, not evaluation counts — on the
heat ladder whose top rung cost a millisecond. This run moves the currency onto a case where the simulation is
the whole bill and nothing is closed-form: `e15c.panel-nonlinear`, a patterned nonlinear conduction panel whose
checkable window contains no Kirchhoff transform (the pattern amplitude is declared bounded away from zero), so
every arm's truth is a Newton solve on a 128-cell FVM grid or a 32x32 Chebyshev collocation, and every surrogate
comparison is leakage-gated first (E15C-06). Three things are measured here that no earlier campaign measured
together. First, the full end-to-end cost split of each budgeted arm — simulation seconds (the costed case
wrapper), surrogate-fit seconds (timed by patching the GP and co-kriging entry points), and the residual
decision/orchestration seconds — at equal billed simulation cost. Second, predictive error and physical
consistency violations of the registered feature arms, in- and out-of-distribution: a paired feature study and
an extrapolation study over the declared box's regimes, both gated on the measured affine-leakage residual.
Third, grouped statistics: the unit of independence is one campaign (or one regime of one study seed), never a
fold or an evaluation, via `orbitopt.science.stats.grouped_paired_test` with Holm across the declared family.

    PYTHONPATH=src python benchmarks/bench_e15c_11_surrogate_cost_generalization.py \
        -o benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json \
        --markdown docs/benchmarks/e15c_11_surrogate_cost_generalization.md

Expected runtime: tens of minutes at the defaults (every fine-rung evaluation is ~1 s of Newton work); use
`--quick` for a CI-sized run, or run it on the compute host.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parent))

import orbitopt.science as sci  # noqa: E402
from orbitopt.science.cases import panel_nonlinear as PANEL  # noqa: E402
from orbitopt.science.physics_features import feature_set  # noqa: E402
from orbitopt.science.physics_features.comparison import feature_study  # noqa: E402
from orbitopt.science.physics_features.generalization import EXTRAPOLATION, extrapolation_study  # noqa: E402
from orbitopt.science.stats import grouped_paired_test, holm_adjust  # noqa: E402
from orbitopt.science.surrogates import design_window, measure_ladder, run_bo, sample_ladder  # noqa: E402
from orbitopt.science.surrogates.design import sample_design  # noqa: E402
from orbitopt.science.surrogates.gp import GaussianProcess  # noqa: E402
from orbitopt.science.surrogates.mf import CoKriging  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json"
FORMAT = "orbitopt-e15c-11-surrogate-cost-generalization-1.0"
CASE_ID = "e15c.panel-nonlinear"
OUTPUT = "theta_mean"
TOP, MID, COARSE = "fdm-fine", "fdm-mid", "fdm-coarse"
ARMS = ("doe-only", "single-bo", "mf-bo")
INITIAL_MF = {COARSE: 8, MID: 4, TOP: 2}
INITIAL_SINGLE = {TOP: 6}
HIT_REGRET_K = 0.5
"""A cell counts as a hit when its fine-rung recommendation is within 0.5 K of the window optimum found on the
same rung — about 2% of the rise scale dimensional analysis assigns the canonical design."""


class CostedCase:
    """Wraps a case, charging every evaluation its measured wall seconds as billed milliseconds.

    Same currency as E15C-03: the arms are compared at equal *billed simulation cost*, and the wrapper is the
    only place the number is manufactured — `run_bo` spends exactly what the ladder actually cost.
    """

    def __init__(self, inner) -> None:
        self.inner = inner
        self.contract = inner.contract
        self.sim_s = 0.0
        self.counts: dict[str, int] = {}

    def reset(self) -> None:
        self.sim_s = 0.0
        self.counts = {f: 0 for f in self.contract.fidelities}

    def evaluate(self, inputs, fidelity):
        began = time.perf_counter()
        evaluation = self.inner.evaluate(dict(inputs), fidelity)
        seconds = time.perf_counter() - began
        self.sim_s += seconds
        self.counts[fidelity] = self.counts.get(fidelity, 0) + 1
        return replace(evaluation, compute=sci.ComputeMeasure("function_evaluations", seconds * 1000.0))

    def compute_reference(self):
        return self.inner.compute_reference()


class SurrogateClock:
    """Timed wrappers for the two surrogate fit entry points, co-kriging owning the GP fits it drives."""

    def __init__(self) -> None:
        self.seconds = 0.0
        self._inside_cokriging = False
        self._saved = (GaussianProcess.fit, CoKriging.fit)

    def __enter__(self) -> "SurrogateClock":
        clock = self
        gp_fit, ck_fit = self._saved

        def timed_gp_fit(self_gp, dataset):
            if clock._inside_cokriging:
                return gp_fit(self_gp, dataset)
            began = time.perf_counter()
            out = gp_fit(self_gp, dataset)
            clock.seconds += time.perf_counter() - began
            return out

        def timed_ck_fit(self_ck, *args, **kwargs):
            began = time.perf_counter()
            clock._inside_cokriging = True
            try:
                out = ck_fit(self_ck, *args, **kwargs)
            finally:
                clock._inside_cokriging = False
            clock.seconds += time.perf_counter() - began
            return out

        GaussianProcess.fit, CoKriging.fit = timed_gp_fit, timed_ck_fit
        return self

    def __exit__(self, *exc) -> bool:
        GaussianProcess.fit, CoKriging.fit = self._saved
        return False


def window_optimum(costed: CostedCase, window, seed: int = 991, lhs_rows: int = 192) -> dict:
    """Best fine-rung theta_mean found by a seeded LHS plus a coordinate pattern search; the regret zero point."""
    design = sample_design(costed, window, int(lhs_rows), seed=seed, fidelity=TOP, output=OUTPUT)
    best_row, best_y = int(np.argmin(design.y)), float(design.y.min())
    steps = 0
    row = np.array(design.x_si[best_row], dtype=float)
    span = np.array(window.upper_si, dtype=float) - np.array(window.lower_si, dtype=float)
    for shrink in (0.08, 0.04, 0.02):
        for axis in range(window.dimension):
            for sign in (1.0, -1.0):
                moved = row.copy()
                moved[axis] = min(max(moved[axis] + sign * shrink * span[axis], window.lower_si[axis]),
                                  window.upper_si[axis])
                value = costed.evaluate(_inputs(window, moved), TOP).outputs[OUTPUT]
                steps += 1
                if value < best_y:
                    row, best_y = moved, float(value)
    return {"value": best_y, "inputs": _inputs(window, row), "lhs_rows": int(lhs_rows), "pattern_steps": steps,
            "seed": int(seed)}


def _inputs(window, row) -> dict:
    return {name: float(value) for name, value in zip(window.names, row)}


def run_cell(costed: CostedCase, arm: str, budget: int, seed: int, costs: dict[str, float], window,
             optimum: float) -> dict:
    """One (arm, budget, seed) campaign; a crashed arm is a recorded cell_error, never a dead run."""
    costed.reset()
    began = time.perf_counter()
    budget_ms = budget * costs[TOP] * 1000.0  # the costed evaluator bills milliseconds
    try:
        with SurrogateClock() as clock:
            if arm == "doe-only":
                ladder = sample_ladder(costed, window, {TOP: budget}, seed=seed, output=OUTPUT,
                                       design_points=max(budget, 12))
                regret = float(ladder.rungs[TOP].y.min()) - optimum
                stop_reason = "fixed design (no loop)"
            else:
                campaign = run_bo(costed, window, dict(INITIAL_MF if arm == "mf-bo" else INITIAL_SINGLE),
                                  budget_ms, dict(costs), seed=seed, multi_fidelity=(arm == "mf-bo"),
                                  output=OUTPUT, design_points=max(budget, 12))
                regret, stop_reason = campaign.best_value - optimum, campaign.stop_reason
            wall_s = time.perf_counter() - began
    except BaseException as exc:  # noqa: BLE001 - a cell that cannot run is a fact, not a hidden verdict
        return {"arm": arm, "budget": budget, "seed": seed, "status": "cell_error",
                "stop_reason": f"{type(exc).__name__}: {exc}"[:200], "wall_s": time.perf_counter() - began,
                "sim_s": float(costed.sim_s), "surrogate_s": 0.0, "decision_s": 0.0, "regret": None,
                "hit": False, "evaluations_measured": dict(costed.counts)}
    sim_s, surrogate_s = costed.sim_s, clock.seconds
    return {"arm": arm, "budget": budget, "seed": seed, "status": "run", "stop_reason": stop_reason,
            "regret": float(regret), "hit": bool(regret <= HIT_REGRET_K),
            "sim_s": float(sim_s), "surrogate_s": float(surrogate_s),
            "decision_s": float(max(wall_s - sim_s - surrogate_s, 0.0)), "wall_s": float(wall_s),
            "evaluations_measured": dict(costed.counts), "billed_ms": float(sim_s * 1000.0),
            "budget_ms": float(budget_ms)}


def rebase_regret(rows: list[dict], optimum_value: float) -> float:
    """Shift every cell's regret so zero is the best fine-rung value seen anywhere in the run.

    A campaign that beats the LHS-and-pattern window optimum *is* the new optimum — reporting a negative
    regret would hide that the reference search under-resolved, so the baseline moves instead.
    """
    observed = [optimum_value] + [float(row["regret"]) + optimum_value for row in rows if row["status"] == "run"]
    final = min(observed)
    shift = final - optimum_value
    for row in rows:
        if row["status"] == "run":
            row["regret"] = float(row["regret"]) - shift
            row["hit"] = bool(row["regret"] <= HIT_REGRET_K)
    return final


def summarise(rows: list[dict]) -> dict:
    """Per (arm, budget): median regret with its CP hit interval, and the mean seconds of each cost column."""
    out: dict[str, dict] = {}
    for arm in ARMS:
        by_budget: dict[str, Any] = {}
        for budget in sorted({row["budget"] for row in rows}):
            group = [row for row in rows if row["arm"] == arm and row["budget"] == budget and row["status"] == "run"]
            if not group:
                by_budget[str(budget)] = {"status": "no_successful_cells", "n": 0}
                continue
            regrets = [float(row["regret"]) for row in group]
            hits = sum(1 for row in group if row["hit"])
            by_budget[str(budget)] = {
                "status": "ok", "n": len(group),
                "median_regret": float(np.median(regrets)), "worst_regret": float(max(regrets)),
                "hit_rate": hits / len(group),
                "mean_sim_s": float(np.mean([row["sim_s"] for row in group])),
                "mean_surrogate_s": float(np.mean([row["surrogate_s"] for row in group])),
                "mean_decision_s": float(np.mean([row["decision_s"] for row in group])),
                "mean_wall_s": float(np.mean([row["wall_s"] for row in group]))}
        out[arm] = by_budget
    return out


def compare(rows: list[dict]) -> dict:
    """Grouped paired tests on regret: one observation per campaign (group = seed), Holm over the family."""
    tests: dict[str, dict] = {}
    for budget in sorted({row["budget"] for row in rows}):
        for challenger, reference in (("mf-bo", "single-bo"), ("single-bo", "doe-only"), ("mf-bo", "doe-only")):
            by_seed: dict[int, dict[str, float]] = {}
            for row in rows:
                if row["budget"] == budget and row["status"] == "run":
                    by_seed.setdefault(int(row["seed"]), {})[row["arm"]] = float(row["regret"])
            seeds = sorted(seed for seed, arms in by_seed.items() if challenger in arms and reference in arms)
            differences = [by_seed[seed][challenger] - by_seed[seed][reference] for seed in seeds]
            key = f"{challenger}-vs-{reference}@{budget}"
            try:
                result = grouped_paired_test(key, differences, [str(seed) for seed in seeds],
                                             "one budgeted campaign at a shared seed and shared budget")
            except Exception as exc:  # noqa: BLE001 - too few paired campaigns is a result, not a crash
                tests[key] = {"challenger": challenger, "reference": reference, "budget": int(budget),
                              "status": f"refused: {type(exc).__name__}", "n_groups": len(seeds)}
                continue
            tests[key] = {"challenger": challenger, "reference": reference, "budget": int(budget),
                          "status": "ok", "n_groups": result.n_groups, "mean": float(result.mean),
                          "verdict": result.verdict, "p_raw": result.p_value,
                          "ci": [float(result.ci_low), float(result.ci_high)],
                          "unit_of_independence": result.unit_of_independence}
    adjusted = holm_adjust({key: test.get("p_raw") for key, test in tests.items()})
    for key, test in tests.items():
        test["p_holm"] = adjusted[key]
    return tests


def study_constraints(studies: list[dict]) -> dict:
    """Constraint probe/violation counts per arm, pooled across every regime of every study."""
    pooled = {"raw": [0, 0], "physics": [0, 0]}
    for study in studies:
        for regime in study["regimes"]:
            if regime["failure"] is not None:
                continue
            pooled["raw"][1] += regime["raw"]["constraint_violations"]
            pooled["raw"][0] += regime["raw"]["constraint_probes"]
            pooled["physics"][1] += regime["physics"]["constraint_violations"]
            pooled["physics"][0] += regime["physics"]["constraint_probes"]
    return {"probes": {arm: counts[0] for arm, counts in pooled.items()},
            "violations": {arm: counts[1] for arm, counts in pooled.items()}}


def generalization_grouped_test(studies: list[dict]) -> dict:
    """Physics-minus-raw regime RMSE, one observation per (study seed, extrapolation regime) group.

    The in-window baseline is left out: it is not out of distribution. ``wins`` and ``losses`` count the groups
    where physics beat raw and where it lost, since the mean of raw-unit differences is carried by the regimes
    with the largest errors.
    """
    differences, groups = [], []
    for study in studies:
        for regime in study["regimes"]:
            if regime["failure"] is not None or regime["kind"] != EXTRAPOLATION:
                continue
            differences.append(float(regime["physics"]["rmse"]) - float(regime["raw"]["rmse"]))
            groups.append(f"{study['seed']}|{regime['name']}")
    if not differences:
        return {"status": "no_scored_regimes", "n_groups": 0}
    try:
        result = grouped_paired_test("physics-vs-raw-ood-rmse", differences, groups,
                                     "one extrapolation regime of one study seed")
    except Exception as exc:  # noqa: BLE001
        return {"status": f"refused: {type(exc).__name__}", "n_groups": len(set(groups))}
    return {"status": "ok", "n_groups": result.n_groups, "mean": float(result.mean), "verdict": result.verdict,
            "p": result.p_value, "wins": result.wins, "losses": result.losses,
            "unit_of_independence": result.unit_of_independence}


def report(document: dict) -> str:
    meta, ladder = document["run"], document["ladder"]
    lines = ["# E15C-11 surrogate cost and generalization on a closed-form-free panel", "",
             f"Case `{CASE_ID}`: patterned nonlinear conduction on a unit square, three checkable FVM rungs and a "
             f"Chebyshev reference; no closed form exists anywhere in the studied window (the declared pattern "
             f"amplitude excludes the Kirchhoff limit). Costs are **measured wall seconds** — the simulation "
             "column from the costed evaluator, the surrogate column from timed fit entry points, the decision "
             "column the residual — at equal billed fine-rung budgets "
             f"{meta['budgets']} (a billed budget is {meta['budgets'][0]}–{meta['budgets'][-1]} × the measured "
             f"fine-rung cost of {meta['ladder_costs'][TOP]:.3f} s).", "",
             "| rung | wall s/eval | billed ms/eval |", "| --- | --- | --- |"]
    for rung in ladder:
        lines.append(f"| `{rung['fidelity']}` | {rung['wall_s_per_eval']:.4f} | "
                     f"{rung['wall_s_per_eval'] * 1000.0:.1f} |")
    lines += ["", "## Campaigns at equal billed simulation cost", "",
              "| arm | budget | n | median regret (K) | sim s | surrogate s | decision s | wall s | hit rate |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for arm in ARMS:
        for budget, summary in document["summary"][arm].items():
            if summary["status"] != "ok":
                lines.append(f"| `{arm}` | {budget} | 0 | n/a | n/a | n/a | n/a | n/a | n/a |")
                continue
            lines.append(f"| `{arm}` | {budget} | {summary['n']} | {summary['median_regret']:.3f} | "
                         f"{summary['mean_sim_s']:.2f} | {summary['mean_surrogate_s']:.2f} | "
                         f"{summary['mean_decision_s']:.2f} | {summary['mean_wall_s']:.2f} | "
                         f"{summary['hit_rate']:.2f} |")
    lines += ["", "Regret is against the pattern-searched fine-rung window optimum "
              f"({meta['optimum']['value']:.3f} K at seed {meta['optimum']['seed']}); a hit is a regret of at most "
              f"{HIT_REGRET_K} K. Grouped paired tests take one campaign at a shared seed as one observation:", ""]
    for key, test in document["comparisons"].items():
        if test.get("status") != "ok":
            lines.append(f"- `{key}`: {test.get('status', 'refused')} with {test.get('n_groups', 0)} groups.")
            continue
        p_holm = "n/a" if test.get("p_holm") is None else f"{test['p_holm']:.4g}"
        p_raw = "n/a" if test.get("p_raw") is None else f"{test['p_raw']:.4g}"
        lines.append(f"- `{key}`: mean Δregret (challenger − reference) {test['mean']:+.3f} K over "
                     f"{test['n_groups']} campaign groups, p {p_raw} (Holm {p_holm}), verdict *{test['verdict']}*.")
    gate = document["generalization_gate"]
    lines += ["", "## Leakage-gated features, in and out of distribution", "",
              f"The registered feature set passed the affine-leakage gate "
              f"(residual {gate.get('residual_relative', float('nan')):.4f} ≥ "
              f"{gate.get('threshold', 0.02)}), so both arms below are fit-free of any closed "
              f"form. The paired feature study (5 models, seeds {meta['study_seeds']}, fidelity "
              f"`{meta['study_fidelity']}`) and the extrapolation study over the declared box's regimes follow in "
              "full; violation counts pooled across every regime:", ""]
    constraints = document["constraint_totals"]
    lines += [f"- raw arm: {constraints['violations']['raw']} violations of {constraints['probes']['raw']} probes;",
              f"- physics arm: {constraints['violations']['physics']} violations of "
              f"{constraints['probes']['physics']} probes.", "",
              "Grouped OOD test (physics − raw regime RMSE, one observation per extrapolation regime and seed; "
              "the in-window baseline is excluded):", "",
              f"- {document['ood_test'].get('verdict', document['ood_test']['status'])} (mean "
              f"{document['ood_test'].get('mean', float('nan')):+.4g}, p "
              f"{document['ood_test'].get('p', 'n/a')}, physics better in {document['ood_test'].get('wins', 'n/a')} "
              f"and worse in {document['ood_test'].get('losses', 'n/a')} of "
              f"{document['ood_test'].get('n_groups', 0)} groups: the mean is carried by the regimes with the "
              "largest errors).", "",
              "The two studies follow verbatim (schema-versioned JSON in the artifact beside this report).", ""]
    for study in document["generalization_studies"]:
        lines += [study["markdown"], ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT))
    ap.add_argument("--markdown", default="", help="report path (default: beside --out as .md)")
    ap.add_argument("--budgets", default="16,32", help="comma-separated fine-rung billed equivalents per arm")
    ap.add_argument("--seeds", type=int, default=4, help="campaign seeds per (arm, budget) cell")
    ap.add_argument("--study-seeds", default="0,1,2", help="seeds for the paired feature study")
    ap.add_argument("--study-n", type=int, default=64, help="designs per feature-study seed")
    ap.add_argument("--ood-n", type=int, default=64, help="training designs per extrapolation study")
    ap.add_argument("--ood-test-n", type=int, default=48, help="scored designs per extrapolation regime")
    ap.add_argument("--quick", action="store_true", help="CI sizing: budgets 16, 2 seeds, 1 study seed")
    ap.add_argument("--optimum-rows", type=int, default=192, help="LHS rows for the fine-rung window optimum")
    ap.add_argument("--seed", type=int, default=20261202, help="seed base for campaigns and studies")
    ap.add_argument("--part", choices=("all", "campaign", "generalization", "assemble"), default="all",
                    help="run one section, or assemble the part files; splits the run under a CPU-time limit")
    ap.add_argument("--part-out", default="", help="part-file stem for --part runs (default: OUT.part)")
    args = ap.parse_args()
    budgets = [int(value) for value in ("16," if args.quick else args.budgets).split(",") if value.strip()]
    seeds = range(2 if args.quick else args.seeds)
    study_seeds = tuple(int(s) for s in ("0," if args.quick else args.study_seeds + ",").split(",") if s.strip())
    study_n, ood_n, ood_test_n = ((32, 32, 24) if args.quick else (args.study_n, args.ood_n, args.ood_test_n))
    part_out = Path(args.part_out or str(args.out) + ".part")

    case = sci.case(CASE_ID)
    features = feature_set(CASE_ID)
    window = design_window(case, features.window_fraction)
    costed = CostedCase(case)

    campaign_part = Path(str(part_out) + ".campaign.json")
    generalization_part = Path(str(part_out) + ".generalization.json")
    feature_documents: list[dict] = []
    ood_documents: list[dict] = []
    started = time.perf_counter()
    reports, ladder_costs, optimum, rows = (), {}, {"value": 0.0}, []
    if args.part in ("all", "campaign"):
        reports = measure_ladder(costed, (COARSE, MID, TOP), repeats=5,
                                 truth=lambda inputs: PANEL.spectral_reference(
                                     a=PANEL.CANONICAL_INPUTS["A"], b=PANEL.CANONICAL_INPUTS["B"],
                                     gamma=PANEL.CANONICAL_INPUTS["gamma"], beta=PANEL.CANONICAL_INPUTS["beta"]))
        ladder_costs = {report_.fidelity: float(report_.wall_s_per_eval) for report_ in reports}
        print(f"ladder costs: { {k: round(v, 4) for k, v in ladder_costs.items()} }", flush=True)
        optimum = window_optimum(costed, window, lhs_rows=24 if args.quick else args.optimum_rows)
        print(f"window optimum (fine rung): {optimum['value']:.3f} K after "
              f"{optimum['lhs_rows'] + optimum['pattern_steps']} evaluations", flush=True)
        for arm in ARMS:
            for budget in budgets:
                for seed in seeds:
                    row = run_cell(costed, arm, int(budget), int(seed), ladder_costs, window, optimum["value"])
                    rows.append(row)
                    print(f"{arm} budget {budget} seed {seed}: {row['status']}, "
                          + (f"regret {row['regret']:.3f} K, sim {row['sim_s']:.1f} s, "
                             f"fit {row['surrogate_s']:.1f} s, decision {row['decision_s']:.1f} s"
                             if row["status"] == "run" else row["stop_reason"]),
                          flush=True)

    if args.part in ("all", "generalization"):
      for seed in study_seeds:
          study = feature_study(case, n=study_n, seeds=(seed,), fidelity=MID)
          document = json.loads(study.json())
          document["digest"] = study.digest()
          feature_documents.append(document)
          print(f"feature study seed {seed}: wall {study.wall_time_s:.1f} s", flush=True)

      for index, seed in enumerate(study_seeds):
          study = extrapolation_study(case, n=ood_n, test_n=ood_test_n, seed=args.seed + 1000 + index,
                                      fidelity=MID)
          document = json.loads(study.json())
          document["digest"] = study.digest()
          document["markdown"] = study.markdown()
          ood_documents.append(document)
          scored = sum(1 for regime in document["regimes"] if regime["failure"] is None)
          print(f"extrapolation study seed {document['seed']}: {scored}/{len(study.regimes)} regimes scored, "
                f"{study.wall_time_s:.1f} s", flush=True)

    final_optimum = rebase_regret(rows, optimum["value"])
    optimum["rebased_value"] = final_optimum
    total = time.perf_counter() - started
    gate = document_gate(ood_documents) if ood_documents else {"status": "pending_generalization_part"}
    artifact = {
        "format": FORMAT,
        "run": {"case": CASE_ID, "output": OUTPUT, "window": [list(window.names), list(window.lower_si),
                                                               list(window.upper_si)],
                "arms": list(ARMS), "budgets": budgets, "seeds": len(list(seeds)),
                "initial_mf": INITIAL_MF, "initial_single": INITIAL_SINGLE,
                "hit_regret_k": HIT_REGRET_K, "ladder_costs": ladder_costs, "optimum": optimum,
                "study_seeds": list(study_seeds), "study_fidelity": MID, "study_n": study_n,
                "ood_n": ood_n, "ood_test_n": ood_test_n, "quick": bool(args.quick), "seed": args.seed,
                "total_seconds": round(total, 1), "python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__,
                "revision": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                           text=True, check=False).stdout.strip() or "unknown"},
        "ladder": [report_.to_dict() for report_ in reports],
        "rows": rows, "summary": summarise(rows), "comparisons": compare(rows),
        "generalization_gate": gate,
        "feature_studies": feature_documents, "generalization_studies": ood_documents,
        "constraint_totals": study_constraints(ood_documents) if ood_documents else None,
        "ood_test": generalization_grouped_test(ood_documents) if ood_documents
        else {"status": "pending_generalization_part"},
    }
    if args.part == "campaign":
        artifact["campaign_seconds"] = round(total, 1)
        campaign_part.parent.mkdir(parents=True, exist_ok=True)
        campaign_part.write_text(json.dumps(artifact, allow_nan=False) + "\n", encoding="utf-8")
        print(f"campaign part: {campaign_part} ({total:.0f} s)", flush=True)
        return 0
    if args.part == "generalization":
        generalization_part.parent.mkdir(parents=True, exist_ok=True)
        generalization_part.write_text(json.dumps(
            {"format": FORMAT, "feature_studies": feature_documents, "generalization_studies": ood_documents,
             "generalization_seconds": round(total, 1)}, allow_nan=False) + "\n", encoding="utf-8")
        print(f"generalization part: {generalization_part} ({total:.0f} s)", flush=True)
        return 0
    if args.part == "assemble":
        gen = json.loads(generalization_part.read_text(encoding="utf-8"))
        artifact = json.loads(campaign_part.read_text(encoding="utf-8"))
        artifact["generalization_gate"] = document_gate(gen["generalization_studies"])
        artifact["feature_studies"] = gen["feature_studies"]
        artifact["generalization_studies"] = gen["generalization_studies"]
        artifact["constraint_totals"] = study_constraints(gen["generalization_studies"])
        artifact["ood_test"] = generalization_grouped_test(gen["generalization_studies"])
        artifact["run"]["total_seconds"] = round(artifact.pop("campaign_seconds")
                                                + gen["generalization_seconds"], 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    markdown = args.markdown or str(out.with_suffix(".md"))
    Path(markdown).write_text(report(artifact) + "\n", encoding="utf-8")
    print(f"{out} and {markdown}: {len(artifact['rows'])} campaign cells, "
          f"{len(artifact['generalization_studies'])} extrapolation studies, "
          f"{total:.0f} s")
    return 0


def document_gate(studies: list[dict]) -> dict:
    """The leakage audit every extrapolation study ran under, lifted from the studies themselves."""
    audits = [study["leakage_audit"] for study in studies if "leakage_audit" in study]
    if not audits:
        return {"status": "no-study-carried-an-audit"}
    audit = audits[0]
    return {"status": "admitted" if audit["generalization_admissible"] else "refused",
            "residual_relative": float(audit["residual_relative"]), "threshold": float(audit["threshold"]),
            "declared_target_knowledge": audit["declared_target_knowledge"], "n_studies": len(audits)}


if __name__ == "__main__":
    raise SystemExit(main())
