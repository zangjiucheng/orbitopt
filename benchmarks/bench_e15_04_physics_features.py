"""E15-04 physics-informed features: raw inputs versus domain features, paired, on every E15-01 case.

One `feature_study` per registered case on the default five-model roster, over several seeded designs each. Both
arms of a study are the *same* rows in different coordinates, split by the same permutation and the same fold
blocks, and scored in the output's declared unit — so every difference in these tables is a difference at the same
sample size, which is the comparison the acceptance asks for. Per-fold and per-point differences go to a two-sided
Wilcoxon signed-rank test, and every physical constraint is asked of both arms, so a model that buys accuracy by
predicting something impossible is caught rather than rewarded. Nothing here is a summary of a test; every number
is a row the study measured, `--out` writes the studies as JSON and the markdown report goes beside it.

    PYTHONPATH=src python benchmarks/bench_e15_04_physics_features.py \
        -o docs/benchmarks/e15_04_physics_features.json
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
from orbitopt.science.physics_features import feature_set, feature_study
from orbitopt.science.surrogates import default_models

DEFAULT_OUT = Path("docs/benchmarks/e15_04_physics_features.json")
DEFAULT_CASES = ("e15.heat-1d-steady", "e15.quadrature-sine", "e15.poisson-unit-square", "e15.surrogate-hohmann-dv")


def run(cases: tuple[str, ...], n: int, folds: int, seed: int, seeds_per_case: int,
        test_fraction: float) -> tuple[list[dict], float]:
    """One paired study per case, in the given order; returns the documents and the wall clock they took."""
    studies, started = [], time.perf_counter()
    for index, model_id in enumerate(cases):
        began = time.perf_counter()
        seeds = tuple(seed + index * seeds_per_case + offset for offset in range(seeds_per_case))
        study = feature_study(sci.case(model_id), models=default_models(), n=n, test_fraction=test_fraction,
                              folds=folds, seeds=seeds)
        document = study.to_dict()
        document["digest"] = study.digest()
        document["markdown"] = study.markdown()
        document["study_seconds"] = round(time.perf_counter() - began, 3)
        studies.append(document)
        fold = document["aggregate"]["fold_delta"]
        print(f"{model_id}: median CV RMSE difference {fold['median']:+.4g}, Wilcoxon p "
              f"{'n/a' if fold['p_value'] is None else format(fold['p_value'], '.3g')} "
              f"({fold['verdict']}), {document['study_seconds']:.1f} s", flush=True)
    return studies, time.perf_counter() - started


def _cell(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}g}"


def headline(studies: list[dict]) -> list[str]:
    """One row per case: the paired difference, its significance, and the constraint verdicts of both arms."""
    lines = [r"| case | output (unit) | features | fold pairs | median CV RMSE Δ | Wilcoxon p | verdict | "
             r"out-of-fold points | median \|err\| Δ | OOF p | violations raw | violations physics | unexplained "
             "raw | unexplained physics |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for study in studies:
        aggregate = study["aggregate"]
        fold, point = aggregate["fold_delta"], aggregate["pointwise_delta"]
        features = ", ".join("`{}`".format(spec["name"]) for spec in study["physics"]["features"])
        lines.append(f"| `{study['model_id']}` | `{study['output']}` ({study['unit']}) | {features} | {fold['n']} | "
                     f"{_cell(fold['median'])} | {_cell(fold['p_value'], 3)} | {fold['verdict']} | {point['n']} | "
                     f"{_cell(point['median'])} | {_cell(point['p_value'], 3)} | "
                     f"{aggregate['constraint_violations']['raw']} | {aggregate['constraint_violations']['physics']} | "
                     f"{aggregate['unexplained_violations']['raw']} | {aggregate['unexplained_violations']['physics']} |")
    return lines


def report(studies: list[dict], meta: dict) -> str:
    """The studies as one markdown report, with the run and the headline table above them."""
    lines = ["# E15-04 physics-informed features: paired against the raw inputs", "",
             f"{meta['n']} Latin-hypercube points per case per seed in the window each feature set was "
             f"derived over (fraction {meta['window_fractions']} of the distance from each contract's canonical "
             f"inputs to its declared bounds), split "
             f"{1 - meta['test_fraction']:.0%}/{meta['test_fraction']:.0%} into a training pool and an untouched "
             f"test set, {meta['folds']}-fold cross-validation inside the pool only, "
             f"{meta['seeds_per_case']} seeds per case. Both arms are the same rows: the raw arm is fitted in the "
             "contract's own inputs, the physics arm in the features registered for that output in "
             "`orbitopt.science.physics_features`, its target inverted back to the contract's unit before scoring. "
              f"The {meta['models']} models are the default roster of "
              "`orbitopt.science.surrogates.default_models()`.", "",
              "Every difference is `physics - raw`, so a negative median means the physics arm was better. The "
              "headline test is grouped (E15C-06): the mean difference per prior run — one model, one seed, one "
              "shared master sample — sign-flip tested with a bootstrap interval over runs, stated per case below. "
              "The Wilcoxon p-values are the older pooled statistic, two-sided signed-rank tests over the pooled "
              f"paired differences of all {meta['models']} models: per-fold for the cross-validated RMSE, per "
              "held-out point for the out-of-fold absolute "
             "error; folds and points of one fit are correlated, so they are reported as descriptive only. "
             "*Violations* counts the probes across every model and seed whose residual exceeded the "
             "constraint's tolerance, and *unexplained* the subset the model's own 95 % interval did not span — a "
             "model that admits it is unsure where the physics is broken is a different failure from one that "
             "asserts it. Python "
             f"{meta['python']}, numpy {meta['numpy']}, scipy {meta['scipy']}, orbitopt from git "
             f"{meta['revision']}, seed base {meta['seed']}, total {meta['total_seconds']:.0f} s.", "",
             "## The four cases at a glance", ""]
    lines += headline(studies)
    lines += ["", "Each study follows: its features and the argument for each, the paired accuracy tables, and "
                  "what each constraint claims and where that claim comes from.", ""]
    for study in studies:
        lines += [study["markdown"], ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT), help="where to write the JSON document")
    ap.add_argument("--markdown", default="", help="where to write the report (default: beside --out as .md)")
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES), help="comma-separated model ids")
    ap.add_argument("--n", type=int, default=40, help="design points per case per seed")
    ap.add_argument("--folds", type=int, default=5, help="cross-validation folds inside the training pool")
    ap.add_argument("--seed", type=int, default=20261129, help="seed base; case i starts at seed + i * seeds")
    ap.add_argument("--seeds", type=int, default=3, help="seeds per case")
    ap.add_argument("--test-fraction", type=float, default=0.25)
    args = ap.parse_args()

    cases = tuple(name.strip() for name in args.cases.split(",") if name.strip())
    studies, total = run(cases, args.n, args.folds, args.seed, args.seeds, args.test_fraction)
    meta = {"n": args.n, "folds": args.folds, "seed": args.seed, "seeds_per_case": args.seeds,
            "models": len(default_models()),
            "window_fraction": feature_set(cases[0]).window_fraction,
            "window_fractions": "/".join(sorted({f"{feature_set(case).window_fraction:g}" for case in cases})),
            "test_fraction": args.test_fraction, "cases": list(cases),
            "total_seconds": round(total, 1), "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__,
            "revision": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                       text=True, check=False).stdout.strip() or "unknown"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    markdown = args.markdown or str(out.with_suffix(".md"))
    document = report(studies, meta)
    out.write_text(json.dumps({"format": "orbitopt-e15-04-physics-features-1.0", "run": meta, "studies": studies},
                              indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    Path(markdown).write_text(document + "\n", encoding="utf-8")
    print(f"{out} and {markdown}: {len(cases)} cases, {total:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
