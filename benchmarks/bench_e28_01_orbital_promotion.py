"""E28-01 multi-fidelity orbital promotion: screen cheap, promote, report only the top rung.

The case is `e28.orbit-j2`: Keplerian screening (no J2, 40 flops), RK4+J2
coarse, then RK4+J2 fine at 512 steps per period. The objective is the miss
distance to a fixed target position. Each seed runs the promotion plan
(48 Kepler -> 12 coarse -> 6 fine) and a fine-only baseline that spends the same number of fine evaluations
as the promotion plan's fine stage, so both winners are fine-rung
observations and the comparison is what the cheap stages bought: a better
shortlist for the same number of expensive evaluations.

    PYTHONPATH=src python benchmarks/bench_e28_01_orbital_promotion.py \
        -o docs/benchmarks/e28_01_orbital_promotion.json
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
from orbitopt.science.promotion import PromotionPlan, StageSpec, position_miss, run_promotion
from orbitopt.science.surrogates.design import design_window

DEFAULT_OUT = Path("docs/benchmarks/e28_01_orbital_promotion.json")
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
    """Fine-only, through the same engine: one stage, sized to the whole budget.

    It draws a fresh fine design instead of promoting anything, so the
    comparison is what the cheap stages bought for the same number of
    expensive evaluations.
    """
    n_fine = max(1, int(total_budget // ceilings["rk4-j2-fine"]))
    return PromotionPlan((
        StageSpec("rk4-j2-fine", n_fine, n_fine * ceilings["rk4-j2-fine"], "flop_estimate",
                  ceilings["rk4-j2-fine"]),
    ))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT), help="where to write the JSON document")
    ap.add_argument("--markdown", default="", help="where to write the report (default: beside --out as .md)")
    ap.add_argument("--seeds", default="0,1", help="comma-separated seed list")
    args = ap.parse_args()

    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    window = design_window(sci.case(CASE), FRACTION)
    ceilings = _ceilings(window)
    objective = position_miss(_target())
    promoted = promotion_plan(ceilings)
    baseline = fine_only_plan(ceilings, promoted.total_compute_budget)

    runs = []
    started = time.perf_counter()
    for seed in seeds:
        for arm, plan in (("promotion", promoted), ("fine-only", baseline)):
            began = time.perf_counter()
            experiment = run_promotion(sci.case(CASE), plan, objective, window=window, seed=seed)
            document = experiment.to_dict()
            document["arm"] = arm
            document["seconds"] = round(time.perf_counter() - began, 3)
            runs.append(document)
            print(f"{arm} seed {seed}: winner miss {experiment.winner.objective:.1f} m, "
                  f"spent {experiment.total_spent:.0f} flop_estimate, "
                  f"{experiment.total_evaluations} evaluations, {document['seconds']:.1f} s", flush=True)
    total = time.perf_counter() - started
    meta = {"case": CASE, "window_fraction": FRACTION, "seeds": list(seeds), "ceilings": ceilings,
            "target_m": list(_target()), "total_seconds": round(total, 1),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "revision": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                       text=True, check=False).stdout.strip() or "unknown"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"format": "orbitopt-e28-01-orbital-promotion-1.0", "run": meta, "runs": runs},
                              indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    markdown = args.markdown or str(out.with_suffix(".md"))
    Path(markdown).write_text(report(runs, meta) + "\n", encoding="utf-8")
    print(f"{out} and {markdown}: {len(runs)} runs, {total:.0f} s")
    return 0


def report(runs: list[dict], meta: dict) -> str:
    """One table per arm, then the per-seed winner comparison."""
    lines = ["# E28-01 multi-fidelity orbital promotion", "",
             f"Case `{meta['case']}`: two-body + J2 propagation from perigee over a window of fraction "
             f"{meta['window_fraction']:g} around the canonical inputs. Objective: miss distance to the "
             f"fixed target position `{meta['target_m']}` (m). The promotion plan screens 48 Keplerian "
             "evaluations, promotes 12 to RK4+J2 coarse, then 6 to RK4+J2 fine; the fine-only baseline "
             "draws the same number of fine evaluations (6) directly, through the same engine. Every "
             "winner below is a fine-rung observation, never a screening score.", "",
             f"Python {meta['python']}, numpy {meta['numpy']}, scipy {meta['scipy']}, orbitopt from git "
             f"{meta['revision']}, seeds {meta['seeds']}, total {meta['total_seconds']:.0f} s.", ""]
    for arm in ("promotion", "fine-only"):
        lines += [f"## {arm}", ""]
        for run in [r for r in runs if r["arm"] == arm]:
            lines.append(f"- seed {run['seed']}: winner miss {run['winner']['objective']:.1f} m, "
                         f"spent {run['total_spent']:.0f} flop_estimate, "
                         f"{run['total_evaluations']} evaluations, {run['seconds']:.1f} s")
            for stage in run["stages"]:
                lines.append(f"  - `{stage['spec']['fidelity']}`: {stage['evaluations']} evaluations, "
                             f"spent {stage['spent']:.0f} of {stage['spec']['compute_budget']:.0f}, "
                             f"best objective {stage['candidates'][0]['objective']:.1f} m, "
                             f"stop: {stage['stop_reason']}")
        lines.append("")
    lines += ["## Winner comparison", "",
              "| seed | promotion miss (m) | fine-only miss (m) |",
              "|---|---|---|"]
    for seed in meta["seeds"]:
        promo = next(r for r in runs if r["arm"] == "promotion" and r["seed"] == seed)
        fine = next(r for r in runs if r["arm"] == "fine-only" and r["seed"] == seed)
        lines.append(f"| {seed} | {promo['winner']['objective']:.1f} | {fine['winner']['objective']:.1f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
