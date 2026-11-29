"""E15-03 surrogate registry: every registered model scored on every E15-01 case, with its calibration.

One `surrogate_study` per registered case, on the default five-model roster, over one seeded design each:
cross-validation inside the training pool, an untouched test set for the scored columns, interval coverage at
68% and 95%, the hyperparameters each model actually fitted, and the error against the contract's reference
solution next to the model's own error against it. Nothing here is a summary of a test; every number is a row
the study measured, and `--out` writes the studies as JSON while `--markdown` writes the same report as tables.

    PYTHONPATH=src python benchmarks/bench_e15_03_surrogate_registry.py \
        -o docs/benchmarks/e15_03_surrogate_registry.json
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
from orbitopt.science.surrogates import default_models, surrogate_study

DEFAULT_OUT = Path("docs/benchmarks/e15_03_surrogate_registry.json")
DEFAULT_CASES = ("e15.heat-1d-steady", "e15.quadrature-sine", "e15.poisson-unit-square", "e15.surrogate-hohmann-dv")


def run(cases: tuple[str, ...], n: int, folds: int, seed: int, window_fraction: float,
        test_fraction: float) -> tuple[list[dict], float]:
    """One study per case, in the given order; returns the documents and the wall clock they took."""
    studies, started = [], time.perf_counter()
    for index, model_id in enumerate(cases):
        case = sci.case(model_id)
        began = time.perf_counter()
        study = surrogate_study(case, models=default_models(), n=n, folds=folds, seed=seed + index,
                                window_fraction=window_fraction, test_fraction=test_fraction)
        document = study.to_dict()
        document["digest"] = study.digest()
        document["markdown"] = study.markdown()
        document["study_seconds"] = round(time.perf_counter() - began, 3)
        studies.append(document)
        scored = next((row.test for row in study.models if row.test is not None), None)
        print(f"{model_id}: best test RMSE {scored.rmse if scored else 'not measured'}, "
              f"{document['study_seconds']:.1f} s", flush=True)
    return studies, time.perf_counter() - started


def report(studies: list[dict], meta: dict) -> str:
    """The studies as one markdown report, with the run recorded above them."""
    lines = ["# E15-03 surrogate model registry: accuracy and calibration on the E15-01 cases", "",
             f"{meta['n']} Latin-hypercube points per case in a window of fraction {meta['window_fraction']:g} "
             f"around each contract's canonical inputs, split {1 - meta['test_fraction']:.0%}/"
             f"{meta['test_fraction']:.0%} into a training pool and an untouched test set; "
             f"{meta['folds']}-fold cross-validation inside the pool only. The five models are the default roster "
             "of `orbitopt.science.surrogates.default_models()`: a Gaussian process with an RBF kernel and one with "
             "a Matern-3/2 kernel, both with every hyperparameter fitted by marginal likelihood, and polynomial "
             "regressions with no penalty, ridge and lasso.", "",
             "Coverage is how often the model's own normal interval caught the held-out truth; a *z* standard "
             "deviation near 1 says the model sized its intervals correctly, below 1 that they were too wide, "
             "above 1 that it was over-confident. `R²` uses the mean of the held-out truth as its baseline, so it "
             "is comparable across the four cases. The reference table puts the simulator's own error against its "
             "reference first: a metamodel cannot be closer to a target than the model that generated it.", "",
             f"Python {meta['python']}, numpy {meta['numpy']}, scipy {meta['scipy']}, orbitopt from git "
             f"{meta['revision']}, seed base {meta['seed']}, total {meta['total_seconds']:.0f} s.", ""]
    for study in studies:
        lines += [study["markdown"], ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT), help="where to write the JSON document")
    ap.add_argument("--markdown", default="", help="where to write the report (default: beside --out as .md)")
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES), help="comma-separated model ids")
    ap.add_argument("--n", type=int, default=40, help="design points per case")
    ap.add_argument("--folds", type=int, default=5, help="cross-validation folds inside the training pool")
    ap.add_argument("--seed", type=int, default=20261129, help="seed base; case i uses seed + i")
    ap.add_argument("--window-fraction", type=float, default=0.25)
    ap.add_argument("--test-fraction", type=float, default=0.25)
    args = ap.parse_args()

    cases = tuple(name.strip() for name in args.cases.split(",") if name.strip())
    studies, total = run(cases, args.n, args.folds, args.seed, args.window_fraction, args.test_fraction)
    meta = {"n": args.n, "folds": args.folds, "seed": args.seed, "window_fraction": args.window_fraction,
            "test_fraction": args.test_fraction, "cases": list(cases), "total_seconds": round(total, 1),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "revision": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                       text=True, check=False).stdout.strip() or "unknown"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"format": "orbitopt-e15-03-surrogate-registry-1.0", "run": meta, "studies": studies},
                              indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    markdown = args.markdown or str(out.with_suffix(".md"))
    Path(markdown).write_text(report(studies, meta) + "\n", encoding="utf-8")
    print(f"{out} and {markdown}: {len(cases)} cases, {total:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
