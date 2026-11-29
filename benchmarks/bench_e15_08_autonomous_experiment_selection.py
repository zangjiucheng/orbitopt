"""E15-08 autonomous experiment selection: fixed DoE, pure BO and the deciding campaign at equal real evaluations.

One :func:`~orbitopt.science.surrogates.selection_study` per top-rung evaluation
count on the ``e15.heat-1d-phase`` ladder: the same seeded master design and the
same flop budget face all three arms — the fixed design of everything, textbook
top-rung EI, and the autonomous campaign that scores each candidate and rung by
objective (EI), information (expected posterior-variance reduction) and cost,
records every decision, and stops on its policy's budget, convergence or
uncertainty criterion. Regret is the analytic truth at each arm's top-rung
observation minus the analytic optimum; the JSON keeps the campaign's decision
records with their rationales, and the report renders the same tables.

    PYTHONPATH=src python benchmarks/bench_e15_08_autonomous_experiment_selection.py \
        -o docs/benchmarks/e15_08_autonomous_experiment_selection.json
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
from orbitopt.science.surrogates import StopPolicy, selection_study

DEFAULT_OUT = Path("docs/benchmarks/e15_08_autonomous_experiment_selection.json")
CASE = "e15.heat-1d-phase"
FINE_FLOPS = 4104.0
OPTIMUM_INPUTS = {"k": 12.5, "q0": 750.0, "a": 0.625, "phi": 0.75}
ARMS = ("fixed-doe", "pure-bo", "autonomous")


def run(evaluations: int, seeds: tuple[int, ...], initial: dict[str, int], initial_top: int, fraction: float,
        candidates: int, restarts: int, policy: StopPolicy, info_weight: float, cost_power: float,
        probe_points: int) -> tuple[dict, float, float]:
    """One equal-evaluation study; returns its document, the analytic optimum and the wall clock."""
    optimum = float(heat_phase.analytic(dict(OPTIMUM_INPUTS))["T_mid"])
    began = time.perf_counter()
    study = selection_study(sci.case(CASE), evaluations=int(evaluations), seeds=seeds, initial_top=int(initial_top),
                            fraction=fraction, candidates=candidates, restarts=restarts, info_weight=info_weight,
                            cost_power=cost_power, stop=policy, initial_by_level=initial, truth=heat_phase.analytic,
                            optimum=optimum)
    document = study.to_dict()
    document["markdown"] = study.markdown()
    document["digest"] = json.dumps({row["fidelity"]: [row["compute_per_eval"], row["errors"].get("T_mid")]
                                     for row in document["ladder"]}, sort_keys=True)
    return document, optimum, time.perf_counter() - began


def report(studies: list[dict], meta: dict, optimum: float) -> str:
    """The evaluation sweep as one markdown report, with the verdict and the run recorded around it."""
    lines = ["# E15-08 autonomous experiment selection: fixed DoE versus pure BO versus the deciding campaign", "",
             f"Case `{meta['case']}`: one heat-conduction boundary-value problem solved on 16, 64 and 512 cells "
             "(`fdm-coarse`, `fdm-mid`, `fdm-fine`), minimising `T_mid` over a window of fraction "
             f"{meta['window_fraction']:g} around the canonical inputs. Every study gives all three arms the same "
             "seeded master LHS and the same flop budget — the shared count of top-rung evaluations times the "
             "measured top-rung cost: the fixed design "
             "evaluates its whole top-rung master, pure BO is the E15-06 single-fidelity arm (top-rung EI only), "
             "and the autonomous campaign scores every candidate at every affordable rung by "
             f"(EI + {meta['info_weight']:g} * sqrt(EIG)) / cost^{meta['cost_power']:g} — EI credited only where "
             "it can move the recommendation — buys the argmax with a decision record, and stops on its policy: "
             f"budget, or {meta['patience']:d} top-rung purchases without a {meta['tolerance']:g} * data-scale "
             f"improvement, or a latent posterior std under {meta['uncertainty_threshold']:g} of the data scale, "
             f"or a cap of {meta['max_steps']:d} steps. Regret is the analytic truth at each arm's top-rung "
             f"observation minus the optimum {optimum:.4f}; the autonomous arm's real-evaluation count is what "
             "the policy let it spend, never more than the shared budget.", "",
             f"Python {meta['python']}, numpy {meta['numpy']}, scipy {meta['scipy']}, orbitopt from git "
             f"{meta['revision']}, seeds {meta['seeds']}, {meta['restarts']} hyperparameter restarts, "
             f"{meta['candidates']} candidates per step, {meta['probe_points']} probe points for the information "
             f"term, total {meta['total_seconds']:.0f} s.", ""]
    for study in studies:
        regrets = {arm: study["mean_regret"][arm] for arm in ARMS}
        evals = {arm: study["mean_top_evaluations"][arm] for arm in ARMS}
        best = min((arm for arm in ARMS if regrets[arm] is not None), key=lambda arm: regrets[arm])
        lines += [f"At {study['evaluations']} top-rung evaluations per arm the mean regret is "
                  + ", ".join(f"{arm} {regrets[arm]:.4f}" for arm in ARMS)
                  + f": the {best} arm recommended best. The autonomous arm actually spent "
                  f"{evals['autonomous']:g} of the {study['evaluations']} real evaluations (stops are decisions), "
                  f"and {json.dumps(study['mean_stop_reasons'])} on average.", "",
                  study["markdown"], ""]
    return "\n".join(lines)


def _stop_reasons(study: dict) -> dict:
    """One arm's stop reasons, counted over its seeds."""
    reasons: dict[str, int] = {}
    for row in study["rows"]:
        if row["arm"] == "autonomous":
            reasons[row["stop_reason"]] = reasons.get(row["stop_reason"], 0) + 1
    return reasons


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT), help="where to write the JSON document")
    ap.add_argument("--markdown", default="", help="where to write the report (default: beside --out as .md)")
    ap.add_argument("--evaluations", default="8,15,30", help="comma-separated shared real-evaluation budgets")
    ap.add_argument("--seeds", default="0,1,2,3", help="comma-separated seed list")
    ap.add_argument("--initial", default="fdm-coarse=10,fdm-mid=6,fdm-fine=4",
                    help="the campaign's initial design points per rung, rung=n pairs")
    ap.add_argument("--initial-top", type=int, default=4, help="BO arm's initial top-rung points")
    ap.add_argument("--window-fraction", type=float, default=0.25)
    ap.add_argument("--candidates", type=int, default=32, help="candidates scored per step")
    ap.add_argument("--restarts", type=int, default=1, help="hyperparameter restarts per GP fit")
    ap.add_argument("--info-weight", type=float, default=1.0, help="weight on sqrt(EIG) in the score")
    ap.add_argument("--cost-power", type=float, default=0.5, help="exponent on the rung cost")
    ap.add_argument("--probe-points", type=int, default=96, help="probe rows the information term integrates over")
    ap.add_argument("--patience", type=int, default=8, help="convergence patience, in top-rung purchases")
    ap.add_argument("--tolerance", type=float, default=1e-3, help="convergence tolerance, x data scale")
    ap.add_argument("--uncertainty-threshold", type=float, default=0.02, help="stop below this posterior std")
    ap.add_argument("--max-steps", type=int, default=128, help="campaign step cap")
    args = ap.parse_args()

    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    initial = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in args.initial.split(",")}
    policy = StopPolicy(tolerance=args.tolerance, patience=args.patience,
                        uncertainty_threshold=args.uncertainty_threshold, max_steps=args.max_steps)
    optimum = float(heat_phase.analytic(dict(OPTIMUM_INPUTS))["T_mid"])
    studies, started = [], time.perf_counter()
    for evaluations in (int(b) for b in args.evaluations.split(",") if b.strip()):
        study, _, took = run(evaluations, seeds, initial, args.initial_top, args.window_fraction, args.candidates,
                             args.restarts, policy, args.info_weight, args.cost_power, args.probe_points)
        study["mean_stop_reasons"] = _stop_reasons(study)
        studies.append(study)
        regrets = study["mean_regret"]
        print(f"{evaluations} real evaluations: mean regret {regrets['fixed-doe']:.4f} fixed-doe / "
              f"{regrets['pure-bo']:.4f} pure-bo / {regrets['autonomous']:.4f} autonomous "
              f"(autonomous spent {study['mean_top_evaluations']['autonomous']:g} top-rung, "
              f"{study['mean_flops']['autonomous']:.0f} flop_estimate), {took:.0f} s", flush=True)
    total = time.perf_counter() - started
    meta = {"case": CASE, "evaluations": [s["evaluations"] for s in studies], "seeds": list(seeds),
            "initial": initial, "initial_top": args.initial_top, "window_fraction": args.window_fraction,
            "candidates": args.candidates, "restarts": args.restarts, "info_weight": args.info_weight,
            "cost_power": args.cost_power, "probe_points": args.probe_points, "patience": args.patience,
            "tolerance": args.tolerance, "uncertainty_threshold": args.uncertainty_threshold,
            "max_steps": args.max_steps, "total_seconds": round(total, 1),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "revision": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                       text=True, check=False).stdout.strip() or "unknown"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"format": "orbitopt-e15-08-autonomous-selection-1.0", "run": meta,
                               "studies": studies}, indent=1, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    markdown = args.markdown or str(out.with_suffix(".md"))
    Path(markdown).write_text(report(studies, meta, optimum) + "\n", encoding="utf-8")
    print(f"{out} and {markdown}: {len(studies)} budgets, {total:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
