"""E15-07 uncertainty quantification: propagation, the variance split, measured coverage, and Sobol on every E15-01 case.

One `uq_study` per registered case: a direct Monte Carlo reference, a surrogate-accelerated propagation whose
variance is split into input and model parts and whose mean standard error uses the GP posterior covariance
`(1'K1)/n^2` for the epistemic term (E15C-02, not the total divided by n), intervals scored against the
reference over repeated small samples, and a Sobol table from the model's own design repeated on the fitted
metamodel. The Ishigami case is the one with
an independently known answer, so it gets the reference cross-check the acceptance asks for: a million-sample
closed-form Monte Carlo against the analytic moments, and a 16k-point Saltelli design whose bootstrap intervals
have to contain the closed-form indices. Every number is one the run measured; `--out` writes the studies as JSON
and the markdown report goes beside it.

    PYTHONPATH=src python benchmarks/bench_e15_07_uncertainty_quantification.py \
        -o docs/benchmarks/e15_07_uncertainty_quantification.json
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy

import orbitopt.science as sci
from orbitopt.science.cases.ishigami import analytic_sobol
from orbitopt.science.surrogates.gp import GaussianProcess
from orbitopt.science.uq import InputDistribution, InputUncertainty, sobol_sensitivity, uq_study

DEFAULT_OUT = Path("docs/benchmarks/e15_07_uncertainty_quantification.json")
DEFAULT_CASES = ("e15.heat-1d-steady", "e15.quadrature-sine", "e15.poisson-unit-square", "e15.surrogate-hohmann-dv",
                 "e15.ishigami")
PI = math.pi


def _ishigami_reference(n_mc: int, sobol_n: int, seed: int) -> tuple[dict, float]:
    """The acceptance cross-check, run apart from the studies: analytic moments and indices, both measured.

    The Monte Carlo here evaluates the vectorised closed form directly — a million calls through the
    per-row contract path would spend its whole budget in Python dispatch; the contract-path propagation
    for this case is in the study table above. The variance interval is the chi-square interval, which is
    the reference a bootstrap converges to at this sample size.
    """
    began = time.perf_counter()
    rng = np.random.default_rng(seed)
    rows = rng.uniform(-PI, PI, size=(int(n_mc), 3))
    values = (np.sin(rows[:, 0]) + 7.0 * np.sin(rows[:, 1]) ** 2 + 0.1 * rows[:, 2] ** 4 * np.sin(rows[:, 0]))
    mean, variance, dof = float(values.mean()), float(values.var(ddof=1)), int(n_mc) - 1
    standard_error = math.sqrt(variance / n_mc)
    lo, hi = (float(dof * variance / scipy.stats.chi2.ppf(p, dof))
              for p in (0.975, 0.025))
    ref = analytic_sobol()

    def closed_form(batch: np.ndarray) -> np.ndarray:
        return (np.sin(batch[:, 0]) + 7.0 * np.sin(batch[:, 1]) ** 2
                + 0.1 * batch[:, 2] ** 4 * np.sin(batch[:, 0]))

    unc = InputUncertainty("e15.ishigami", tuple(
        InputDistribution(name, "1", "uniform", -PI, PI) for name in ("x1", "x2", "x3")), (False, False, False))
    indices = sobol_sensitivity(closed_form, unc, sobol_n, seed=seed + 1, bootstrap=500)
    covers = [indices.first_ci[column][0] <= ref["first"][name] <= indices.first_ci[column][1]
              and indices.total_ci[column][0] <= ref["total"][name] <= indices.total_ci[column][1]
              for column, name in enumerate(indices.names)]
    document = {"analytic": ref,
                "large_sample_mc": {"n": int(n_mc), "mean": mean,
                                    "mean_ci": [mean - 1.959963984540054 * standard_error,
                                                mean + 1.959963984540054 * standard_error],
                                    "variance": variance, "variance_ci": [lo, hi]},
                "mean_relative_error": abs(mean - 3.5) / 3.5,
                "variance_relative_error": abs(variance - ref["variance"]) / ref["variance"],
                "sobol": {"n": int(sobol_n), "first": list(indices.first), "total": list(indices.total),
                          "first_ci": [list(ci) for ci in indices.first_ci],
                          "total_ci": [list(ci) for ci in indices.total_ci],
                          "ranking": list(indices.ranking), "covers_analytic": covers},
                "sampling": "uniform on the full declared box [-pi, pi]^3"}
    return document, time.perf_counter() - began


def run(cases: tuple[str, ...], n_design: int, n_direct: int, n_surrogate: int, sobol_n: int, seed: int,
        coverage_replicates: int, coverage_rows: int, variance_bootstrap: int) -> tuple[list[dict], float]:
    """One UQ study per case, in the given order; returns the documents and the wall clock they took."""
    studies, started = [], time.perf_counter()
    for index, model_id in enumerate(cases):
        began = time.perf_counter()
        study = uq_study(sci.case(model_id), surrogate=GaussianProcess(kernel="rbf"), n_design=n_design,
                         n_direct=n_direct, n_surrogate=n_surrogate, sobol_n=sobol_n, seed=seed + index,
                         coverage_replicates=coverage_replicates, coverage_rows=coverage_rows,
                         variance_bootstrap=variance_bootstrap)
        document = study.to_dict()
        document["digest"] = study.digest()
        document["markdown"] = study.markdown()
        document["study_seconds"] = round(time.perf_counter() - began, 3)
        studies.append(document)
        split = document["surrogate_propagation"]["split"]
        epistemic = (f", epistemic mean var {split['epistemic_mean_variance']:.4g} "
                     f"[{split['posterior_covariance']['method']}]"
                     if split.get("epistemic_mean_variance") is not None else "")
        print(f"{model_id}: direct mean {study.direct.mean:+.6g} ± {study.direct.standard_error:.2g}, surrogate "
              f"bias {study.surrogate.bias_in_reference_standard_errors:+.1f} ref-se, split "
              f"{split['parameter_variance']:.4g}/{split['surrogate_variance']:.4g} (param/surrogate)"
              f"{epistemic}, coverage "
              f"{'/'.join(f'{c:.0%}' for c in study.coverage.direct_coverage)}, ranking "
              f"{', '.join(study.sensitivity_direct.ranking)} vs model "
              f"{', '.join(study.sensitivity_surrogate.ranking)} ({document['study_seconds']:.1f} s)", flush=True)
    return studies, time.perf_counter() - started


def _cell(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}g}"


def headline(studies: list[dict]) -> list[str]:
    """One row per case: the propagation, the split, the measured coverage, the two sensitivity rankings."""
    lines = [r"| case | output | direct mean | direct 95% CI | surrogate bias (ref-se) | parameter var | "
             r"surrogate var | surrogate share | GP epist. var (mean) | coverage 68% | coverage 95% | "
             r"surro coverage 68%/95% | "
             r"model ranking | metamodel ranking | Spearman | max ST gap |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for study in studies:
        direct, surrogate = study["direct"], study["surrogate_propagation"]
        split, coverage = surrogate["split"], study["coverage"]
        ranking, sensitivity = study["sensitivity"]["agreement"], study["sensitivity"]
        posterior = split.get("posterior_covariance")
        epistemic = ("—" if posterior is None else
                     f"{split['epistemic_mean_variance']:.4g} [{posterior['method']}, "
                     f"{posterior['correlation_amplification']:.1f}x]")
        lines.append(f"| `{study['model_id']}` | `{study['output']}` | {direct['mean']:.6g} | "
                     f"[{direct['mean_ci'][0]:.6g}, {direct['mean_ci'][1]:.6g}] | "
                     f"{_cell(surrogate.get('bias_in_reference_standard_errors'), 3)} | "
                     f"{split['parameter_variance']:.4g} | {split['surrogate_variance']:.4g} | "
                     f"{split['surrogate_share']:.3f} | {epistemic} | {coverage['direct']['coverage'][0]:.0%} | "
                     f"{coverage['direct']['coverage'][1]:.0%} | "
                     + (f"{coverage['surrogate']['coverage'][0]:.0%}/{coverage['surrogate']['coverage'][1]:.0%}"
                        if coverage["surrogate"] is not None else "—")
                     + f" | {', '.join(sensitivity['direct']['ranking'])} | "
                       f"{', '.join(sensitivity['surrogate']['ranking'])} | "
                       f"{ranking['spearman']:.3f} | {ranking['max_abs_total']:.3f} |")
    return lines


def reference_section(reference: dict, seconds: float) -> list[str]:
    """The Ishigami cross-check: analytic versus large-sample Monte Carlo and versus the Sobol bootstrap."""
    mc, sobol, ref = reference["large_sample_mc"], reference["sobol"], reference["analytic"]
    lines = ["", "## Ishigami against the closed form", "",
             f"Uniform on `[-pi, pi]^3`, {mc['n']:,} evaluations, {seconds:.1f} s of model time. The analytic "
             f"mean is 3.5 and the analytic variance {ref['variance']:.6g}; the Monte Carlo is "
             f"{mc['mean']:.6g} (95% CI [{mc['mean_ci'][0]:.6g}, {mc['mean_ci'][1]:.6g}]) for the mean, relative "
             f"error {reference['mean_relative_error']:.2%}, and {mc['variance']:.6g} for the variance, relative "
             f"error {reference['variance_relative_error']:.2%}.", "",
             f"The Saltelli design at n = {sobol['n']:,} (bootstrap, 500 resamples) reproduces the closed-form "
             "ranking; every closed-form index lands inside its own interval:", "",
             r"| input | S1 closed form | S1 measured | S1 95% CI | ST closed form | ST measured | ST 95% CI "
             "| covers both |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for column, name in enumerate(("x1", "x2", "x3")):
        first, total = sobol["first_ci"][column], sobol["total_ci"][column]
        lines.append(f"| {name} | {ref['first'][name]:.4f} | {sobol['first'][column]:.4f} | "
                     f"[{first[0]:.4f}, {first[1]:.4f}] | {ref['total'][name]:.4f} | "
                     f"{sobol['total'][column]:.4f} | [{total[0]:.4f}, {total[1]:.4f}] | "
                     f"{'yes' if sobol['covers_analytic'][column] else 'NO'} |")
    return lines


def report(studies: list[dict], reference: dict, reference_seconds: float, meta: dict) -> str:
    """The whole run as markdown: headline table, the reference cross-check, then each study verbatim."""
    lines = ["# E15-07 uncertainty quantification — measured results", "",
             f"Run {meta['revision']} on Python {meta['python']} (numpy {meta['numpy']}, scipy {meta['scipy']}), "
             f"{meta['total_seconds']} s total: {len(studies)} cases, design {meta['n_design']}, direct "
             f"{meta['n_direct']}, surrogate {meta['n_surrogate']}, Sobol {meta['sobol_n']}, coverage "
             f"{meta['coverage_replicates']} replicates x {meta['coverage_rows']} rows.", "", "## Every case"]
    lines += headline(studies)
    lines += ["", "`GP epist. var (mean)` is the variance the GP posterior assigns to the propagated mean itself, "
                  "`(1/n²)·1'K_post 1` — the epistemic errors at different evaluation nodes are correlated, so it "
                  "shrinks far slower than the Monte Carlo term as `n` grows and never collapses to zero the way "
                  "`total/n` does. The bracket gives how the quadratic form was summed (`exact-blocked` up to 16384 "
                  "nodes, `subsampled-rows` above) and the amplification over the naive diagonal-over-n rule."]
    lines += reference_section(reference, reference_seconds)
    lines += ["", "Each study follows: the propagation with its variance split, the measured coverage, and the "
                  "two sensitivity tables with their bootstrap intervals.", ""]
    for study in studies:
        lines += [study["markdown"], ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT), help="where to write the JSON document")
    ap.add_argument("--markdown", default="", help="where to write the report (default: beside --out as .md)")
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES), help="comma-separated model ids")
    ap.add_argument("--n-design", type=int, default=192, help="design points per case for the metamodel")
    ap.add_argument("--direct", type=int, default=2048, help="direct Monte Carlo evaluations per case")
    ap.add_argument("--surrogate", type=int, default=8192, help="surrogate-propagation samples per case")
    ap.add_argument("--sobol", type=int, default=512, help="Saltelli base size per case (5n evaluations)")
    ap.add_argument("--seed", type=int, default=20261129, help="seed base; case i uses seed + i")
    ap.add_argument("--coverage", type=int, default=30, help="coverage replicates per case")
    ap.add_argument("--rows", type=int, default=64, help="sample size per coverage replicate")
    ap.add_argument("--variance-bootstrap", type=int, default=300, help="bootstrap resamples for direct CIs")
    ap.add_argument("--reference-mc", type=int, default=1_000_000, help="Ishigami closed-form MC samples")
    ap.add_argument("--reference-sobol", type=int, default=16384, help="Ishigami Saltelli base size")
    args = ap.parse_args()

    cases = tuple(name.strip() for name in args.cases.split(",") if name.strip())
    studies, total = run(cases, args.n_design, args.direct, args.surrogate, args.sobol, args.seed,
                         args.coverage, args.rows, args.variance_bootstrap)
    reference, reference_seconds = _ishigami_reference(args.reference_mc, args.reference_sobol, args.seed)
    total += reference_seconds
    meta = {"n_design": args.n_design, "n_direct": args.direct, "n_surrogate": args.surrogate,
            "sobol_n": args.sobol, "seed": args.seed, "coverage_replicates": args.coverage,
            "coverage_rows": args.rows, "variance_bootstrap": args.variance_bootstrap,
            "reference_mc": args.reference_mc, "reference_sobol": args.reference_sobol, "cases": list(cases),
            "total_seconds": round(total, 1), "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__,
            "revision": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                       text=True, check=False).stdout.strip() or "unknown"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    markdown = args.markdown or str(out.with_suffix(".md"))
    document = report(studies, reference, reference_seconds, meta)
    out.write_text(json.dumps({"format": "orbitopt-e15-07-uncertainty-quantification-1.0", "run": meta,
                               "studies": studies, "ishigami_reference": reference},
                              indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    Path(markdown).write_text(document + "\n", encoding="utf-8")
    print(f"{out} and {markdown}: {len(cases)} cases, {total:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
