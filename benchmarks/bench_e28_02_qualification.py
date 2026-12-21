"""E28-02 qualification on holdouts: preregistered thresholds, OOD rejection, negative results.

The thresholds, holdout seeds and limits are pinned in
``orbitopt.science.qualification`` before this benchmark draws anything:
promotion holdout seeds 100-103 (E28-01 used 0, 1), rung-accuracy holdout
seed 9001 with 16 points, per-rung error caps sized from the canonical-input
errors, a 1.5x median spend cap against the fine-only control, and the
median-winner rule. The report publishes every losing seed and every limit,
whether or not the overall verdict passes.

    PYTHONPATH=src python benchmarks/bench_e28_02_qualification.py \
        -o docs/benchmarks/e28_02_qualification.json
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy

import orbitopt.science as sci
from orbitopt.science.cases import orbital_j2
from orbitopt.science.promotion import PromotionPlan, StageSpec, position_miss
from orbitopt.science.qualification import (DEFAULT_HOLDOUT_N, DEFAULT_HOLDOUT_SEED,
                                            DEFAULT_QUALIFICATION_SEEDS, build_report, measure_rung_accuracy,
                                            preregistered_thresholds, probe_out_of_domain, qualify_promotion)
from orbitopt.science.surrogates.design import design_window

DEFAULT_OUT = Path("docs/benchmarks/e28_02_qualification.json")
CASE = "e28.orbit-j2"
FRACTION = 0.25


def _ceilings(window) -> dict[str, float]:
    bounds = {row["name"]: (row["lower_si"], row["upper_si"]) for row in window.to_dict()["inputs"]}
    return {fidelity: orbital_j2.compute_ceiling(fidelity, bounds["a_m"][0], bounds["t_prop"][1])
            for fidelity in orbital_j2.FIDELITIES}


def _target() -> tuple[float, float, float]:
    truth = orbital_j2.truth_position({"a_m": 7_200_000.0, "e": 0.04, "i": 0.7, "t_prop": 5760.0})
    return (truth["final_x"], truth["final_y"], truth["final_z"])


def promotion_plan(ceilings: dict[str, float]) -> PromotionPlan:
    return PromotionPlan((
        StageSpec("kepler-2body", 48, 48 * 40.0, "flop_estimate", 40.0, promote_to_next=12),
        StageSpec("rk4-j2-coarse", 12, 12 * ceilings["rk4-j2-coarse"], "flop_estimate",
                  ceilings["rk4-j2-coarse"], promote_to_next=6),
        StageSpec("rk4-j2-fine", 6, 6 * ceilings["rk4-j2-fine"], "flop_estimate", ceilings["rk4-j2-fine"]),
    ))


def fine_only_plan(ceilings: dict[str, float], total_budget: float) -> PromotionPlan:
    n_fine = max(1, int(total_budget // ceilings["rk4-j2-fine"]))
    return PromotionPlan((
        StageSpec("rk4-j2-fine", n_fine, n_fine * ceilings["rk4-j2-fine"], "flop_estimate",
                  ceilings["rk4-j2-fine"]),
    ))


def ood_probes() -> list[dict[str, float]]:
    """One in-domain control and three rejections: two inside the contract but outside the window, one outside the contract."""
    canonical = dict(orbital_j2.CANONICAL)
    return [dict(canonical), {**canonical, "t_prop": 1800.0}, {**canonical, "e": 0.0},
            {**canonical, "a_m": 5_000_000.0}]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT), help="where to write the JSON document")
    ap.add_argument("--markdown", default="", help="where to write the report (default: beside --out as .md)")
    args = ap.parse_args()

    experiment = sci.case(CASE)
    window = design_window(experiment, FRACTION)
    ceilings = _ceilings(window)
    thresholds = preregistered_thresholds()
    started = time.perf_counter()
    accuracy = measure_rung_accuracy(experiment, orbital_j2.truth_position, window, thresholds)
    for row in accuracy:
        print(f"rung {row.fidelity}: max error {row.max_error_m:.6g} m (cap {row.threshold_m:.6g}) "
              f"{'PASS' if row.passed else 'FAIL'}", flush=True)
    promotion = qualify_promotion(experiment, promotion_plan(ceilings),
                                  fine_only_plan(ceilings, promotion_plan(ceilings).total_compute_budget),
                                  position_miss(_target()), thresholds, window=window,
                                  seeds=DEFAULT_QUALIFICATION_SEEDS)
    for row in promotion.comparisons:
        print(f"seed {row.seed}: promotion miss {row.promotion_miss_m:.1f} m versus fine-only "
              f"{row.fine_only_miss_m:.1f} m ({'promotion won' if row.promotion_won else 'promotion lost'}), "
              f"spent {row.promotion_spent:.0f} versus {row.fine_only_spent:.0f}", flush=True)
    probes = probe_out_of_domain(experiment, window, ood_probes())
    for probe in probes:
        print(f"probe {probe['status']}: {probe['inputs_si']} (evaluated={probe['evaluated']})", flush=True)
    report = build_report(experiment, window, thresholds, accuracy, promotion, probes)
    meta = {"case": CASE, "window_fraction": FRACTION, "ceilings": ceilings, "target_m": list(_target()),
            "seeds": list(DEFAULT_QUALIFICATION_SEEDS), "holdout_seed": DEFAULT_HOLDOUT_SEED,
            "holdout_n": DEFAULT_HOLDOUT_N, "total_seconds": round(time.perf_counter() - started, 1),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "revision": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                       text=True, check=False).stdout.strip() or "unknown"}
    document = report.to_dict()
    document["run"] = meta
    document["digest"] = report.digest()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    markdown = args.markdown or str(out.with_suffix(".md"))
    Path(markdown).write_text(report_markdown(report, meta) + "\n", encoding="utf-8")
    print(f"{out} and {markdown}: overall {'PASS' if report.overall_passed else 'FAIL'} "
          f"({time.perf_counter() - started:.0f} s)")
    return 0


def report_markdown(report, meta: dict) -> str:
    """Preregistration first, then measured rows, then negative results and limits -- in that order."""
    lines = ["# E28-02 qualification on holdouts", "",
             f"Case `{meta['case']}`: the E28-01 promotion plan (48 Kepler -> 12 coarse -> 6 fine) and a "
             "fine-only control drawing the same six fine evaluations, qualified on holdout seeds "
             f"{meta['seeds']} (E28-01 used 0, 1) and a rung-accuracy holdout of {meta['holdout_n']} points "
             f"at seed {meta['holdout_seed']}, all inside the {meta['window_fraction']:g}-fraction window "
             "around the canonical inputs. The thresholds below were pinned before the holdout was drawn "
             "(see `orbitopt.science.qualification.preregistered_thresholds`): per-rung error caps sized "
             "from the canonical-input errors, median spend at most 1.5x the fine-only control, and the "
             "median promotion winner miss no worse than the median fine-only winner miss.", "",
             f"Python {meta['python']}, numpy {meta['numpy']}, scipy {meta['scipy']}, orbitopt from git "
             f"{meta['revision']}, total {meta['total_seconds']:.0f} s.", "",
             "## Rung accuracy against the DOP853 truth", "",
             "| fidelity | n | max error (m) | median error (m) | max cost | threshold (m) | passed |",
             "|---|---|---|---|---|---|---|"]
    for row in report.rung_accuracy:
        lines.append(f"| `{row.fidelity}` | {row.n} | {row.max_error_m:.6g} | {row.median_error_m:.6g} | "
                     f"{row.max_cost:.0f} | {row.threshold_m:.6g} | {'yes' if row.passed else 'NO'} |")
    lines += ["", "## Promotion versus fine-only on holdout seeds", "",
              "| seed | promotion miss (m) | fine-only miss (m) | promotion spent | fine-only spent | "
              "within budget |", "|---|---|---|---|---|---|"]
    for row in report.promotion.comparisons:
        lines.append(f"| {row.seed} | {row.promotion_miss_m:.1f} | {row.fine_only_miss_m:.1f} | "
                     f"{row.promotion_spent:.0f} | {row.fine_only_spent:.0f} | "
                     f"{'yes' if row.within_budget else 'NO'} |")
    lines += ["", f"Median miss {report.promotion.promotion_median_miss_m:.1f} m versus fine-only "
              f"{report.promotion.fine_only_median_miss_m:.1f} m; median spend "
              f"{report.promotion.promotion_median_spent:.0f} versus {report.promotion.fine_only_median_spent:.0f} "
              f"(ratio {report.promotion.spend_ratio:.2f}, cap 1.50). Accuracy: "
              f"{'PASS' if report.accuracy_passed else 'FAIL'}. Promotion: "
              f"{'PASS' if report.promotion.overall_passed else 'FAIL'}. Overall: "
              f"{'PASS' if report.overall_passed else 'FAIL'}.", ""]
    if report.promotion.negative_results:
        lines += ["## Negative results", ""]
        lines += [f"- {note}." for note in report.promotion.negative_results]
        lines.append("")
    else:
        lines += ["## Negative results", "", "- None on these seeds.", ""]
    lines += ["## Out-of-domain rejection", "",
              "Each probe is classified before any evaluation runs; every probe below spent nothing.", ""]
    for probe in report.ood_probes:
        lines.append(f"- `{probe['status']}`: `{probe['inputs_si']}` "
                     f"({'; '.join(probe['reasons']) if probe['reasons'] else 'inside the qualified window'}).")
    lines += ["", "## Limits", ""]
    lines += [f"- {limit}" for limit in report.limits]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
