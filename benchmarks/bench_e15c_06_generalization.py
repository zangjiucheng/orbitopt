"""E15C-06 generalization and extrapolation: the leakage audit, then fit inside the window and score outside it.

Three things this measures that E15-04 could not. First, the leakage audit itself: every registered feature set
is sampled, an affine fit is made from its columns to its fitted target, and the residual is reported as a share
of the target's own spread — a set whose columns *are* the closed form shows a residual near zero and is refused
a generalization evaluation, which is stated per set rather than asserted in prose. Second, the extrapolation
studies: for the two sets that pass the gate, both arms are fitted on designs inside the registered window and
scored on regimes that leave it — the full declared box and one shifted window per input — so prediction error
and physical-consistency violation rates are both reported where the features cannot be the answer. Third, the
unit of independence: the studies are the grouped ones (schema 1.1), one paired run per model and seed.

    PYTHONPATH=src python benchmarks/bench_e15c_06_generalization.py \
        -o docs/benchmarks/e15c_06_generalization.json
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
from orbitopt.science.physics_features import (LEAKAGE_RESIDUAL_RELATIVE, audit_feature_set, extrapolation_study,
                                               feature_set, list_feature_sets)
from orbitopt.science.surrogates import design_window, sample_design

DEFAULT_OUT = Path("docs/benchmarks/e15c_06_generalization.json")
DEFAULT_CASES = ("e15.fin-radiative", "e15.surrogate-hohmann-dv")
AUDIT_SEED = 17
"""The leakage audit's design seed: fixed, independent of ``--seed``, so every run audits the same rows."""


def leakage_table() -> list[dict]:
    """The audit of every registered feature set, on designs drawn from its own window."""
    rows = []
    for model_id in sorted(list_feature_sets()):
        features = feature_set(model_id)
        case = sci.case(model_id)
        window = design_window(case, features.window_fraction)
        rows.append(audit_feature_set(features, *_design(case, window, features), list(window.names)).to_dict())
    return rows


def _design(case, window, features):
    rows = sample_design(case, window, 96, seed=AUDIT_SEED, output=features.output)
    return rows.x_si, rows.y


def run(cases: tuple[str, ...], n: int, test_n: int, seed: int, seeds_per_case: int) -> tuple[list[dict], float]:
    """One extrapolation study per case per seed; returns the documents and the wall clock they took."""
    studies, started = [], time.perf_counter()
    for index, model_id in enumerate(cases):
        for offset in range(seeds_per_case):
            began = time.perf_counter()
            study = extrapolation_study(sci.case(model_id), n=n, test_n=test_n, seed=seed + index * seeds_per_case
                                        + offset)
            document = json.loads(study.json())
            document["digest"] = study.digest()
            document["markdown"] = study.markdown()
            document["study_seconds"] = round(time.perf_counter() - began, 3)
            studies.append(document)
            scored = [regime for regime in document["regimes"] if regime["failure"] is None]
            print(f"{model_id} seed {document['seed']}: {len(scored)} of {len(study.regimes)} regimes scored, "
                  f"{document['study_seconds']:.1f} s", flush=True)
    return studies, time.perf_counter() - started


def audit_rows(audits: list[dict]) -> list[str]:
    lines = ["| feature set | output | declared target knowledge | affine residual | ceiling | gate |",
             "| --- | --- | --- | --- | --- | --- |"]
    for audit in audits:
        verdict = ("admissible" if audit["generalization_admissible"]
                   else f"refused: {audit['refusal_reason'].split(': ', 1)[-1][:70]}")
        lines.append(f"| `{audit['model_id']}` | `{audit['output']}` | {audit['declared_target_knowledge']} | "
                     f"{audit['residual_relative']:.4f} | {audit['threshold']:g} | {verdict} |")
    return lines


def regime_rows(studies: list[dict]) -> list[str]:
    lines = ["| case | seed | regime | raw RMSE | physics RMSE | phys/raw | raw violations | physics violations |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for study in studies:
        for regime in study["regimes"]:
            if regime["failure"] is not None:
                lines.append(f"| `{study['model_id']}` | {study['seed']} | {regime['name']} | n/a | n/a | — | n/a | "
                             "n/a |")
                continue
            ratio = "—" if regime["rmse_ratio"] is None else f"{regime['rmse_ratio']:.3f}"
            lines.append(f"| `{study['model_id']}` | {study['seed']} | {regime['name']} | {regime['raw']['rmse']:.4g} "
                         f"| {regime['physics']['rmse']:.4g} | {ratio} | "
                         f"{regime['raw']['constraint_violations']} / {regime['raw']['constraint_probes']} | "
                         f"{regime['physics']['constraint_violations']} / {regime['physics']['constraint_probes']} |")
    return lines


def report(audits: list[dict], studies: list[dict], meta: dict) -> str:
    lines = ["# E15C-06 generalization and extrapolation: leakage-audited features, scored outside their window", "",
             f"Every registered feature set is first audited ({meta['audit_n']} rows drawn from each set's own "
             f"window, seed {AUDIT_SEED}): a least-squares affine fit from the set's columns to its fitted "
             f"target must leave at least {meta['threshold']:g} of the target's spread unexplained before the set "
             "is allowed near a generalization evaluation; the declaration in the set is checked, not trusted. "
             "The sets the gate admits are then studied: the "
             f"{meta['models']}-model default roster of `orbitopt.science.surrogates.default_models()` is "
             f"fitted on {meta['n']} designs inside the registered window and scored on "
             f"{meta['test_n']} fresh designs per regime — the training window itself (interpolation baseline), the "
             "full declared box, and one shifted window per input touching that input's declared bound. Error is in "
             "the contract's unit; violations count the physical-constraint probes that failed, out of the probes "
             "run. A regime the *case* cannot answer (the hohmann surrogate is fitted for a ratio range narrower "
             "than its declared box) is recorded as not scorable, never as a pass. Python "
             f"{meta['python']}, numpy {meta['numpy']}, scipy {meta['scipy']}, orbitopt from git "
             f"{meta['revision']}, total {meta['total_seconds']:.0f} s.", "",
             "## The leakage audit: every registered feature set", ""]
    lines += audit_rows(audits)
    lines += ["", "The residual is the share of the fitted target an affine fit through the feature columns cannot "
                  "explain; near zero means the columns encode the answer, which is what the quadrature, heat and "
                  "Poisson sets admit in their `target_knowledge` declarations and the audit measures. The study "
                  "rows below are only ever run for sets the gate admitted.", "",
              "## Every regime, every study, at a glance", ""]
    lines += regime_rows(studies)
    lines += ["", "Each study follows in full: its audit, its features, and its regime table.", ""]
    for study in studies:
        lines += [study["markdown"], ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT), help="where to write the JSON document")
    ap.add_argument("--markdown", default="", help="where to write the report (default: beside --out as .md)")
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES), help="comma-separated model ids (must pass the gate)")
    ap.add_argument("--n", type=int, default=64, help="training designs per study, inside the window")
    ap.add_argument("--test-n", type=int, default=48, help="scored designs per regime and study")
    ap.add_argument("--seed", type=int, default=20261129, help="seed base; case i starts at seed + i * seeds")
    ap.add_argument("--seeds", type=int, default=2, help="seeds per case")
    args = ap.parse_args()

    cases = tuple(name.strip() for name in args.cases.split(",") if name.strip())
    audits = leakage_table()
    for audit in audits:
        if not audit["generalization_admissible"]:
            print(f"gate: {audit['refusal_reason']}")
    refused = [a["model_id"] for a in audits if not a["generalization_admissible"]]
    admitted = [a["model_id"] for a in audits if a["generalization_admissible"]]
    for case in cases:
        if case not in admitted:
            raise SystemExit(f"{case} did not pass the leakage gate; refusing to study it")
    studies, total = run(cases, args.n, args.test_n, args.seed, args.seeds)
    meta = {"n": args.n, "test_n": args.test_n, "seed": args.seed, "seeds_per_case": args.seeds,
            "models": len(sci.surrogates.default_models()), "threshold": LEAKAGE_RESIDUAL_RELATIVE,
            "audit_n": 96, "cases": list(cases), "audits": audits,
            "admitted": admitted, "refused": refused,
            "total_seconds": round(total, 1), "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__,
            "revision": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                       text=True, check=False).stdout.strip() or "unknown"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    markdown = args.markdown or str(out.with_suffix(".md"))
    out.write_text(json.dumps({"format": "orbitopt-e15c-06-generalization-1.0", "run": meta, "studies": studies},
                              indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    Path(markdown).write_text(report(audits, studies, meta) + "\n", encoding="utf-8")
    print(f"{out} and {markdown}: {len(audits)} audits, {len(cases)} studied cases "
          f"({len(admitted)} admitted, {len(refused)} refused), {total:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
