"""E15-06 multi-fidelity optimisation: the measured ladder, and the two BO arms at each of several shared flop budgets.

One `multifidelity_study` per budget on the `e15.heat-1d-phase` ladder: the measured cost and error of
every rung, then both arms per seed — single-fidelity BO on the top rung only, and multi-fidelity BO on
the whole ladder — facing the same flop budget and the same seeded initial design at the shared master
points, and the final recommendation of each arm scored against the analytic truth at the window's
optimum (regret). Nothing here is a summary of a test; every number is a row the study measured, and
`--out` writes the studies as JSON while the report beside it renders the same tables.

    PYTHONPATH=src python benchmarks/bench_e15_06_multifidelity.py \
        -o docs/benchmarks/e15_06_multifidelity.json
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
from orbitopt.science.cases import heat_phase
from orbitopt.science.surrogates import multifidelity_study

DEFAULT_OUT = Path("docs/benchmarks/e15_06_multifidelity.json")
CASE = "e15.heat-1d-phase"
FINE_FLOPS = 4104.0
OPTIMUM_INPUTS = {"k": 12.5, "q0": 750.0, "a": 0.625, "phi": 0.75}


def run(budget_rungs: float, seeds: tuple[int, ...], initial: dict[str, int], fraction: float,
        candidates: int, max_steps: int, restarts: int, exploit_penalty: float) -> tuple[dict, float, float]:
    """One equal-budget study; returns its document, optimum and wall clock."""
    optimum = float(heat_phase.analytic(dict(OPTIMUM_INPUTS))["T_mid"])
    began = time.perf_counter()
    study = multifidelity_study(sci.case(CASE), budget=budget_rungs * FINE_FLOPS, seeds=seeds,
                                initial=dict(initial), fraction=fraction, candidates=candidates,
                                max_steps=max_steps, restarts=restarts, exploit_penalty=exploit_penalty,
                                truth=heat_phase.analytic, optimum=optimum)
    document = study.to_dict()
    document["markdown"] = study.markdown()
    document["digest"] = json.dumps({row["fidelity"]: [row["compute_per_eval"], row["errors"]["T_mid"]]
                                    for row in document["ladder"]}, sort_keys=True)
    return document, optimum, time.perf_counter() - began


def report(studies: list[dict], meta: dict, optimum: float) -> str:
    """The budget sweep as one markdown report, with the verdict and the run recorded around it."""
    lines = ["# E15-06 multi-fidelity optimisation: cost-aware BO versus single-fidelity BO", "",
             f"Case `{meta['case']}`: one heat-conduction boundary-value problem solved on 16, 64 and "
             "512 cells (`fdm-coarse`, `fdm-mid`, `fdm-fine`), minimising `T_mid` over a window of fraction "
             f"{meta['window_fraction']:g} around the canonical inputs. Both arms of a study face one "
             "budget and the "
             "same seeded LHS: the initial points at each rung are leading points of one master design, so "
             "the multi-fidelity arm's fine rows are exactly the single-fidelity arm's. The multi-fidelity "
             "arm co-krigs the ladder (linear model of coregionalisation, slopes fitted) and buys the rung "
             "whose spending lags its square-root-cost share most, scoring candidates on the top-rung "
             f"posterior EI minus {meta['exploit_penalty']:g} latent std; the single-fidelity arm is the "
             "textbook baseline, top-rung EI only. Regret is the truth at each arm's top-rung observation "
             f"minus the analytic optimum {optimum:.4f}; every recommendation is a simulation output at the "
             "highest rung, never a surrogate mean.", "",
             f"Python {meta['python']}, numpy {meta['numpy']}, scipy {meta['scipy']}, orbitopt from git "
             f"{meta['revision']}, seeds {meta['seeds']}, {meta['restarts']} hyperparameter restarts, "
             f"{meta['candidates']} candidates per step, total {meta['total_seconds']:.0f} s.", ""]
    for study in studies:
        multi, single = study["mean_regret"]["multi-fidelity"], study["mean_regret"]["single-fidelity"]
        winner = "multi-fidelity" if multi < single else "single-fidelity"
        lines += [f"At a budget of {study['budget']:.0f} flop_estimate ({study['budget'] / FINE_FLOPS:g} "
                  f"top-rung evaluations) the mean regret is {multi:.4f} (multi-fidelity) against "
                  f"{single:.4f} (single-fidelity): the {winner} arm spent the budget better.", "",
                  study["markdown"], ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT), help="where to write the JSON document")
    ap.add_argument("--markdown", default="", help="where to write the report (default: beside --out as .md)")
    ap.add_argument("--budget-rungs", default="8,15,30",
                    help="comma-separated budgets, in top-rung evaluations")
    ap.add_argument("--seeds", default="0,1,2,3", help="comma-separated seed list")
    ap.add_argument("--initial", default="fdm-coarse=10,fdm-mid=6,fdm-fine=4",
                    help="initial design points per rung, rung=n pairs")
    ap.add_argument("--window-fraction", type=float, default=0.25)
    ap.add_argument("--candidates", type=int, default=32, help="BO candidates scored per step")
    ap.add_argument("--max-steps", type=int, default=96, help="BO step cap per campaign")
    ap.add_argument("--restarts", type=int, default=1, help="hyperparameter restarts per GP fit")
    ap.add_argument("--exploit-penalty", type=float, default=1.0, help="MF-arm latent-std penalty")
    args = ap.parse_args()

    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    initial = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in args.initial.split(",")}
    optimum = float(heat_phase.analytic(dict(OPTIMUM_INPUTS))["T_mid"])
    studies, started = [], time.perf_counter()
    for budget in (float(b) for b in args.budget_rungs.split(",") if b.strip()):
        study, _, took = run(budget, seeds, initial, args.window_fraction, args.candidates,
                             args.max_steps, args.restarts, args.exploit_penalty)
        study["budget_rungs"] = budget
        studies.append(study)
        multi, single = study["mean_regret"]["multi-fidelity"], study["mean_regret"]["single-fidelity"]
        print(f"budget {budget:g} fine-equiv ({study['budget']:.0f} flop_estimate): "
              f"mean regret {multi:.4f} multi vs {single:.4f} single, {took:.0f} s", flush=True)
    total = time.perf_counter() - started
    meta = {"case": CASE, "budget_rungs": [s["budget_rungs"] for s in studies], "seeds": list(seeds),
            "initial": initial,
            "window_fraction": args.window_fraction, "candidates": args.candidates,
            "max_steps": args.max_steps, "restarts": args.restarts,
            "exploit_penalty": args.exploit_penalty, "total_seconds": round(total, 1),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "revision": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                       text=True, check=False).stdout.strip() or "unknown"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"format": "orbitopt-e15-06-multifidelity-1.0", "run": meta, "studies": studies},
                              indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    markdown = args.markdown or str(out.with_suffix(".md"))
    Path(markdown).write_text(report(studies, meta, optimum) + "\n", encoding="utf-8")
    print(f"{out} and {markdown}: {len(studies)} budgets, {total:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

