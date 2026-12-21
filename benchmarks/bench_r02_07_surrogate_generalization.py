"""R02-07 (task #622): surrogate generalization on expensive simulations.

Experiment only. No surrogate model and no physics feature set is added here;
the roster is ``orbitopt.science.surrogates.default_models()`` exactly as
registered, fitted on raw inputs. This is the E28 boundary: feature work is
not this task.

Scope is capped and frozen in code before any run. ``CASES`` holds five
existing simulation cases (the suggested cap), each at a chosen fidelity:
the middle rung of a three-rung ladder, the top rung of the fin's two-rung
ladder, or the only rung of Poisson. The training window is
``design_window(case, 0.25)``; the scoring regimes are the training window
itself (interpolation), the contract's full declared box, and one shifted
window per input, one training width wide, touching a declared bound
(extrapolation). The frozen metrics are RMSE and MAE per model and regime,
pooled (mean over models) per regime, and the median pooled-RMSE ratio of
extrapolation regimes to the interpolation regime per case. ``EXPENSIVE_S`` is
the frozen cost threshold: a chosen fidelity is expensive only if its
``measure_ladder`` wall time clears it, and the report says which cases that
was, measured, not asserted.

Failures are findings, recorded in place: a case that will not run, a regime
the contract will not sample, a model that will not fit or predict. None of
them stops the run or is dropped from the counts; a run with no scored
regime at all is the only harness failure (exit 1).

``--cases`` may only select a subset of the frozen five and ``--quick`` only
switches to the predeclared quick sizes. There is no way to widen the window,
add a case, or tune a model from the command line.

    PYTHONPATH=src python benchmarks/bench_r02_07_surrogate_generalization.py \
        -o benchmarks/results/r02-07-surrogate-generalization/report.json \
        --markdown benchmarks/results/r02-07-surrogate-generalization/report.md

Expected runtime: a few minutes at the defaults (the panel's mid rung costs
about 0.1 s per evaluation and it is sampled most); ``--quick`` is a
CI-sized smoke run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import orbitopt.science as sci  # noqa: E402
from orbitopt.science.surrogates import design_window, measure_ladder, sample_design  # noqa: E402
from orbitopt.science.surrogates.base import regression_metrics  # noqa: E402
from orbitopt.science.surrogates.design import DesignWindow  # noqa: E402
from orbitopt.science.surrogates.study import default_models  # noqa: E402

DEFAULT_OUT = REPO / "benchmarks/results/r02-07-surrogate-generalization/report.json"
FORMAT = "orbitopt-r02-07-surrogate-generalization-1.0"
MAX_CASES = 5
WINDOW_FRACTION = 0.25
EXPENSIVE_S = 0.01
SEED_BASE = 20261221
# (model_id, fidelity, output) -- the whole case list, frozen. Order is the
# report order, and the seed offset is the position in this tuple.
CASES = (
    ("e15c.panel-nonlinear", "fdm-mid", "theta_center"),
    ("e15c.heat-2d-steady", "fdm-mid", "T_center"),
    ("e15.fin-radiative", "fvm-fine", "tip_temperature"),
    ("e15.poisson-unit-square", "dst-direct", "u_center"),
    ("e15.heat-1d-phase", "fdm-fine", "T_mid"),
)
DEFAULT_SIZES = {"train_n": 32, "test_n": 24, "seed_offsets": (0, 1)}
QUICK_SIZES = {"train_n": 16, "test_n": 12, "seed_offsets": (0,)}
INTERPOLATION = "interpolation"
EXTRAPOLATION = "extrapolation"


def frozen_protocol() -> dict:
    """The frozen scope: cases, window, fidelities, sizes, models, metrics."""
    return {
        "format": FORMAT,
        "max_cases": MAX_CASES,
        "cases": [list(case) for case in CASES],
        "window_fraction": WINDOW_FRACTION,
        "expensive_threshold_s_per_eval": EXPENSIVE_S,
        "seed_base": SEED_BASE,
        "default_sizes": {k: list(v) if isinstance(v, tuple) else v for k, v in DEFAULT_SIZES.items()},
        "quick_sizes": {k: list(v) if isinstance(v, tuple) else v for k, v in QUICK_SIZES.items()},
        "models": [model.label for model in default_models()],
        "metrics": ["rmse", "mae"],
        "regimes": ["train-window (interpolation)", "full-box (extrapolation)",
                    "one shifted window per input, both sides, clipped to the declared box (extrapolation)"],
        "aggregation": "mean over models per regime; median pooled RMSE, extrapolation over interpolation, per case",
    }


def protocol_digest(protocol: dict | None = None) -> str:
    body = json.dumps(protocol or frozen_protocol(), sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(body.encode()).hexdigest()[:16]


def select_cases(names: tuple[str, ...] | None) -> tuple[tuple[str, str, str], ...]:
    """The frozen cases, optionally restricted to a subset. Anything else is refused."""
    if not names:
        return CASES
    by_id = {case[0]: case for case in CASES}
    selected = []
    for name in names:
        if name not in by_id:
            raise ValueError(f"{name!r} is not one of the frozen {MAX_CASES} cases: {sorted(by_id)}")
        if by_id[name] not in selected:
            selected.append(by_id[name])
    if not selected:
        raise ValueError("at least one frozen case is required")
    return tuple(selected)


def declared_box(case) -> DesignWindow:
    """The contract's own input box as a design window: the full-box regime."""
    model = case.contract
    fields = [model.field(name) for name in [field.name for field in model.inputs]]
    return DesignWindow(model_id=model.model_id, names=tuple(f.name for f in fields),
                        lower_si=tuple(f.lower * f.si_scale for f in fields),
                        upper_si=tuple(f.upper * f.si_scale for f in fields),
                        unit=tuple(f.unit for f in fields),
                        integer=tuple(f.kind == "integer" for f in fields))


def _shift(train: DesignWindow, axis: int, low: float, high: float) -> DesignWindow:
    lowers, uppers = list(train.lower_si), list(train.upper_si)
    lowers[axis], uppers[axis] = low, high
    return DesignWindow(model_id=train.model_id, names=train.names, lower_si=tuple(lowers),
                        upper_si=tuple(uppers), unit=train.unit, integer=train.integer)


def build_regimes(train: DesignWindow, declared: DesignWindow) -> list[dict]:
    """Interpolation first, then the full box, then one shifted band per input side.

    Each shift is one training width wide, touches the declared bound on one
    side, and leaves every other input inside the training range. A shift that
    collapses against the declared box is skipped, never widened.
    """
    regimes = [
        {"name": "train-window", "kind": INTERPOLATION,
         "description": "the training window itself: the interpolation baseline", "window": train},
        {"name": "full-box", "kind": EXTRAPOLATION,
         "description": "the contract's full declared box: every input beyond the training face at once",
         "window": declared},
    ]
    for axis, name in enumerate(train.names):
        width = train.upper_si[axis] - train.lower_si[axis]
        for side, low, high in (("low", max(train.lower_si[axis] - width, declared.lower_si[axis]),
                                train.lower_si[axis]),
                               ("high", train.upper_si[axis],
                                min(train.upper_si[axis] + width, declared.upper_si[axis]))):
            if high - low <= 0.0:
                continue
            regimes.append({"name": f"shift-{name}-{side}", "kind": EXTRAPOLATION,
                            "description": f"a {name} band one training width wide, touching the declared "
                                           f"{'upper' if side == 'high' else 'lower'} bound, other inputs inside "
                                           "the training range",
                            "window": _shift(train, axis, low, high)})
    return regimes


def _pooled(per_model: list[dict]) -> dict | None:
    if not per_model:
        return None
    return {"rmse": float(np.mean([row["rmse"] for row in per_model])),
            "mae": float(np.mean([row["mae"] for row in per_model])), "n_models": len(per_model)}


def run_study(case, fidelity: str, output: str, sizes: dict, seed: int) -> dict:
    """Fit every model once inside the training window, then score every regime.

    Fit failures are recorded once per model and that model is absent from
    every regime; sampling or prediction failures are recorded per regime
    and the remaining models and regimes still run.
    """
    started = time.perf_counter()
    train = design_window(case, WINDOW_FRACTION)
    train_ds = sample_design(case, train, sizes["train_n"], seed=seed, fidelity=fidelity, output=output)
    fitted, fit_failures = [], []
    for model in default_models():
        try:
            fitted.append((model.label, model.fit(train_ds)))
        except Exception as exc:  # noqa: BLE001 - a refused fit is a finding, recorded per model
            fit_failures.append({"model": model.label, "stage": "fit",
                                 "error": f"{type(exc).__name__}: {exc}"[:200]})
    regimes = []
    for index, regime in enumerate(build_regimes(train, declared_box(case))):
        entry = {"name": regime["name"], "kind": regime["kind"], "description": regime["description"],
                 "window": regime["window"].to_dict(), "n_rows": 0, "pooled": None,
                 "per_model": [], "failures": []}
        try:
            test = sample_design(case, regime["window"], sizes["test_n"], seed=seed + 1000 + index,
                                 fidelity=fidelity, output=output)
        except Exception as exc:  # noqa: BLE001
            entry["failures"].append({"stage": "sample", "error": f"{type(exc).__name__}: {exc}"[:200]})
            regimes.append(entry)
            continue
        entry["n_rows"] = int(test.n)
        for label, fit in fitted:
            try:
                metrics = regression_metrics(test.y, fit.predict_si(test.x_si).mean)
            except Exception as exc:  # noqa: BLE001
                entry["failures"].append({"model": label, "stage": "predict",
                                          "error": f"{type(exc).__name__}: {exc}"[:200]})
                continue
            entry["per_model"].append({"model": label, "rmse": metrics.rmse, "mae": metrics.mae, "n": metrics.n})
        entry["pooled"] = _pooled(entry["per_model"])
        regimes.append(entry)
    return {"model_id": case.contract.model_id, "title": case.contract.title, "fidelity": fidelity,
            "output": output, "unit": case.contract.field(output).unit, "seed": int(seed),
            "train_n": int(sizes["train_n"]), "test_n": int(sizes["test_n"]),
            "train_window": train.to_dict(), "fit_failures": fit_failures, "regimes": regimes,
            "wall_time_s": round(time.perf_counter() - started, 3)}


def summarise_case(studies: list[dict]) -> dict:
    """Median pooled RMSE, interpolation vs extrapolation, and the failure count for one case."""
    interp = [r["pooled"]["rmse"] for s in studies for r in s["regimes"]
              if r["kind"] == INTERPOLATION and r["pooled"] is not None]
    extrap = [r["pooled"]["rmse"] for s in studies for r in s["regimes"]
              if r["kind"] == EXTRAPOLATION and r["pooled"] is not None]
    interp_mae = [r["pooled"]["mae"] for s in studies for r in s["regimes"]
                  if r["kind"] == INTERPOLATION and r["pooled"] is not None]
    extrap_mae = [r["pooled"]["mae"] for s in studies for r in s["regimes"]
                  if r["kind"] == EXTRAPOLATION and r["pooled"] is not None]
    failed = sum(1 for s in studies for r in s["regimes"] if r["pooled"] is None)
    scored = sum(1 for s in studies for r in s["regimes"] if r["pooled"] is not None)
    return {
        "model_id": studies[0]["model_id"], "fidelity": studies[0]["fidelity"], "n_studies": len(studies),
        "interpolation_rmse_median": float(np.median(interp)) if interp else None,
        "extrapolation_rmse_median": float(np.median(extrap)) if extrap else None,
        "interpolation_mae_median": float(np.median(interp_mae)) if interp_mae else None,
        "extrapolation_mae_median": float(np.median(extrap_mae)) if extrap_mae else None,
        "degradation_rmse_ratio": (float(np.median(extrap)) / float(np.median(interp))
                                   if interp and extrap and np.median(interp) > 0 else None),
        "regimes_scored": scored, "regimes_failed": failed,
        "fit_failures": sum(len(s["fit_failures"]) for s in studies),
        "regime_failures": sum(len(r["failures"]) for s in studies for r in s["regimes"]),
    }


def collect_failures(studies: list[dict], ladder_failures: list[dict]) -> list[dict]:
    out = [{"model_id": None, "seed": None, "regime": None, **failure} for failure in ladder_failures]
    for study in studies:
        for failure in study["fit_failures"]:
            out.append({"model_id": study["model_id"], "seed": study["seed"], "regime": None, **failure})
        for regime in study["regimes"]:
            for failure in regime["failures"]:
                out.append({"model_id": study["model_id"], "seed": study["seed"], "regime": regime["name"],
                            **failure})
    return out


def report(document: dict) -> str:
    protocol, run, summary = document["frozen_protocol"], document["run"], document["summary"]
    lines = ["# R02-07 surrogate generalization on expensive simulations", "",
             f"Experiment only: the registered `default_models()` roster, fitted on raw inputs, no new model "
             f"and no new physics feature set. Frozen protocol digest `{document['protocol_digest']}` "
             f"({run['n_cases']} of at most {protocol['max_cases']} cases, window fraction "
             f"{protocol['window_fraction']}, seed base {protocol['seed_base']}, "
             f"{'quick sizes' if run['quick'] else 'default sizes'}: {run['sizes']}); every number below is "
             f"from that protocol, run on Python {run['python']}, numpy {run['numpy']}, scipy {run['scipy']}, "
             f"orbitopt from git {run['revision']}, {run['total_seconds']:.0f} s in total.", "",
             "## Cost: which chosen fidelities are actually expensive", "",
             "| case | fidelity | wall s/eval | expensive (>= "
             f"{protocol['expensive_threshold_s_per_eval']:g} s) |", "| --- | --- | --- | --- |"]
    for entry in document["ladder"]:
        wall = "n/a" if entry["wall_s_per_eval"] is None else f"{entry['wall_s_per_eval']:.4f}"
        exp = "n/a" if entry["expensive"] is None else ("yes" if entry["expensive"] else "no")
        lines.append(f"| `{entry['model_id']}` | `{entry['fidelity']}` | {wall} | {exp} |")
    lines += ["", "Measured with `measure_ladder` (repeats=3) before the studies. A case that misses the "
                  "threshold is reported as not expensive rather than dropped: the cost claim is measured.",
              "", "## Interpolation vs extrapolation, per case", "",
              "| case | fidelity | interp RMSE (med) | extrap RMSE (med) | degradation ratio | interp MAE "
              "| extrap MAE | regimes scored / failed |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in summary:
        def fmt(value): return "n/a" if value is None else f"{value:.4g}"
        lines.append(f"| `{row['model_id']}` | `{row['fidelity']}` | {fmt(row['interpolation_rmse_median'])} | "
                     f"{fmt(row['extrapolation_rmse_median'])} | {fmt(row['degradation_rmse_ratio'])} | "
                     f"{fmt(row['interpolation_mae_median'])} | {fmt(row['extrapolation_mae_median'])} | "
                     f"{row['regimes_scored']} / {row['regimes_failed']} |")
    lines += ["", "Pooled means over the five models per regime, medians over seeds and regimes. A degradation "
                  "ratio above 1 is the expected cost of leaving the training window; the regime table below "
                  "shows whether it is uniform or driven by one axis.", "",
              "## Every regime", "",
              "| case | seed | regime | kind | pooled RMSE | pooled MAE | models | failures |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for study in document["studies"]:
        for regime in study["regimes"]:
            pooled = regime["pooled"]
            lines.append(f"| `{study['model_id']}` | {study['seed']} | {regime['name']} | {regime['kind']} | "
                         f"{'n/a' if pooled is None else format(pooled['rmse'], '.4g')} | "
                         f"{'n/a' if pooled is None else format(pooled['mae'], '.4g')} | "
                         f"{len(regime['per_model'])} | {len(regime['failures'])} |")
    failures = document["failures"]
    lines += ["", f"## Failures ({len(failures)})", ""]
    if not failures:
        lines.append("None recorded.")
    for failure in failures:
        lines.append(f"- `{failure['model_id']}` seed {failure['seed']} regime {failure['regime']} "
                     f"({failure.get('model', 'case')} / {failure['stage']}): {failure['error']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT))
    ap.add_argument("--markdown", default="", help="report path (default: beside --out as .md)")
    ap.add_argument("--quick", action="store_true", help="predeclared quick sizes only")
    ap.add_argument("--cases", default="", help="comma-separated subset of the frozen five case ids")
    args = ap.parse_args(argv)
    names = tuple(name.strip() for name in args.cases.split(",") if name.strip()) or None
    try:
        cases = select_cases(names)
    except ValueError as exc:
        print(f"protocol violation: {exc}", file=sys.stderr)
        return 2
    sizes = QUICK_SIZES if args.quick else DEFAULT_SIZES
    protocol = frozen_protocol()
    started = time.perf_counter()
    ladder, studies = [], []
    for index, (model_id, fidelity, output) in enumerate(cases):
        case = sci.case(model_id)
        try:
            reports = measure_ladder(case, case.contract.fidelities, repeats=3)
            chosen = next(r for r in reports if r.fidelity == fidelity)
            ladder.append({"model_id": model_id, "fidelity": fidelity,
                           "wall_s_per_eval": float(chosen.wall_s_per_eval),
                           "expensive": bool(chosen.wall_s_per_eval >= EXPENSIVE_S)})
            print(f"{model_id} {fidelity}: {chosen.wall_s_per_eval:.4f} s/eval", flush=True)
        except Exception as exc:  # noqa: BLE001 - a ladder failure is recorded, the studies still run
            ladder.append({"model_id": model_id, "fidelity": fidelity, "wall_s_per_eval": None,
                           "expensive": None})
            ladder_failures = [{"model_id": model_id, "stage": "measure_ladder",
                                "error": f"{type(exc).__name__}: {exc}"[:200]}]
            print(f"{model_id}: ladder failed: {ladder_failures[0]['error']}", flush=True)
            # Reuse the same shape through collect_failures below by stashing on the ladder entry.
            ladder[-1]["ladder_failures"] = ladder_failures
        else:
            ladder[-1]["ladder_failures"] = []
        for offset in sizes["seed_offsets"]:
            seed = SEED_BASE + index * 100 + int(offset)
            try:
                study = run_study(case, fidelity, output, sizes, seed)
            except Exception as exc:  # noqa: BLE001 - a whole-study failure is a finding, not a crash
                studies.append({"model_id": model_id, "title": case.contract.title, "fidelity": fidelity,
                                "output": output, "seed": seed, "fit_failures": [],
                                "regimes": [], "study_failure": f"{type(exc).__name__}: {exc}"[:200],
                                "wall_time_s": 0.0})
                print(f"{model_id} seed {seed}: study failed: {studies[-1]['study_failure']}", flush=True)
                continue
            studies.append(study)
            scored = sum(1 for regime in study["regimes"] if regime["pooled"] is not None)
            print(f"{model_id} seed {seed}: {scored}/{len(study['regimes'])} regimes scored, "
                  f"{study['wall_time_s']:.1f} s", flush=True)
    ladder_failures = [failure for entry in ladder for failure in entry.pop("ladder_failures", [])]
    # Whole-study failures are not in the per-regime shape; surface them as failures too.
    extra = [{"model_id": s["model_id"], "seed": s["seed"], "regime": None, "stage": "study",
              "error": s["study_failure"]} for s in studies if s.get("study_failure")]
    summary = [summarise_case([s for s in studies if s["model_id"] == model_id and not s.get("study_failure")])
               for model_id, _, _ in cases
               if any(s["model_id"] == model_id and not s.get("study_failure") for s in studies)]
    document = {
        "format": FORMAT,
        "frozen_protocol": protocol,
        "protocol_digest": protocol_digest(protocol),
        "run": {"quick": bool(args.quick), "n_cases": len(cases),
                "sizes": {k: list(v) if isinstance(v, tuple) else v for k, v in sizes.items()},
                "cases": [list(case) for case in cases],
                "total_seconds": round(time.perf_counter() - started, 1),
                "python": platform.python_version(), "numpy": np.__version__,
                "scipy": __import__("scipy").__version__,
                "revision": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                                           capture_output=True, text=True, check=False).stdout.strip()
                            or "unknown"},
        "ladder": ladder, "studies": studies, "summary": summary,
        "failures": collect_failures([s for s in studies if not s.get("study_failure")], ladder_failures) + extra,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    markdown = args.markdown or str(out.with_suffix(".md"))
    Path(markdown).write_text(report(document) + "\n", encoding="utf-8")
    scored_total = sum(1 for s in document["studies"] for r in s.get("regimes", []) if r["pooled"] is not None)
    print(f"{out} and {markdown}: {scored_total} regimes scored, {len(document['failures'])} failures")
    return 0 if scored_total else 1


if __name__ == "__main__":
    raise SystemExit(main())
