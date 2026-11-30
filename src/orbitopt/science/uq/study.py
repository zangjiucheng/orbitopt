"""One UQ study per case: propagation, the variance split, measured coverage, and Sobol with a cross-check (E15-07).

:func:`uq_study` answers four questions on one seeded design of one registered
case and reports them as one document:

1. *What does the input uncertainty do to the output?* A large-sample direct
   Monte Carlo of the model is the reference answer.
2. *Would a metamodel have been enough?* The same uncertainty propagated
   through a fitted surrogate — with its variance reported as the split
   (parameter term separate from surrogate term, per
   :mod:`orbitopt.science.uq.propagate`), never as one merged spread — and its
   bias scored against the direct mean in units of the direct standard error.
3. *Do the confidence intervals mean anything?* Repeated small-sample runs of
   both propagations, and the fraction of their intervals that caught the
   large-sample direct mean — measured coverage, at every level asked for.
4. *Which inputs matter?* First-order and total Sobol indices of the model and
   of the fitted metamodel on the same Saltelli design; the agreement between
   the two rankings is the internal cross-check, and the external one for any
   estimator using this study is the Ishigami case's closed-form table.

The surrogate is fitted on the E15-03 machinery (seeded LHS in the contract
window, training pool only) so the UQ numbers and the registry's accuracy
numbers describe the same metamodel.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from orbitopt.optimization import canonical_digest
from scipy.stats import norm, spearmanr

from ..errors import ScienceError
from ..registry import ExperimentCase
from ..surrogates.base import CALIBRATION_LEVELS, Surrogate
from ..surrogates.design import DatasetSource, DesignWindow, design_window, sample_design, split_dataset
from ..surrogates.gp import GaussianProcess
from .distributions import InputUncertainty, conform_rows, sample_rows, uncertainty_for_case, uniform_window
from .propagate import (DEFAULT_BOOTSTRAP, MonteCarloEstimate, SurrogateEstimate, SurrogateVarianceSplit,
                        posterior_mean_variance, propagate_direct, propagate_surrogate)
from .sensitivity import Model, SobolIndices, case_model, sobol_sensitivity, surrogate_model

UQ_STUDY_FORMAT = "orbitopt-uq-study-1.1"
"""The ``format`` tag of a UQ study document: named and versioned, but not schema-validated."""

UQ_STUDY_SCHEMA_VERSION = "1.1"


def _without_timing(node):
    """A document copy with every wall-clock field removed, so a digest pins results, not runtime."""
    if isinstance(node, dict):
        return {key: _without_timing(value) for key, value in node.items() if key not in ("wall_time_s", "seconds")}
    if isinstance(node, list):
        return [_without_timing(value) for value in node]
    return node
"""The ``schemaVersion`` a UQ study document carries."""

DEFAULT_COVERAGE_REPLICATES = 30
"""Small-sample runs whose intervals are scored against the reference mean."""

DEFAULT_COVERAGE_ROWS = 96
"""Model evaluations per coverage replicate: small enough for the interval to be honest, big enough to be narrow."""


@dataclass(frozen=True)
class CoverageMeasurement:
    """How often repeated small-sample propagations' intervals caught the large-sample direct mean.

    Coverage is measured at every ``level`` for both propagation kinds —
    direct Monte Carlo, and the surrogate-accelerated interval sized by the
    full (parameter + surrogate) spread. A nominal 0.95 interval that covers
    0.70 of the time is an over-confident claim with its price on the record;
    the mean widths say how wide the intervals were, since coverage without
    width can be bought by padding. The reference is the large-sample direct
    mean, itself known to within ``reference_standard_error``.
    """

    levels: tuple[float, ...]
    replicates: int
    rows_per_replicate: int
    reference_mean: float
    reference_standard_error: float
    direct_covered: tuple[int, ...]
    surrogate_covered: tuple[int, ...] | None
    direct_mean_width: float
    surrogate_mean_width: float | None

    @property
    def direct_coverage(self) -> tuple[float, ...]:
        """Empirical coverage of the direct intervals, aligned with ``levels``."""
        return tuple(c / self.replicates for c in self.direct_covered)

    @property
    def surrogate_coverage(self) -> tuple[float, ...] | None:
        """Empirical coverage of the surrogate-accelerated intervals, or ``None`` if not measured."""
        return None if self.surrogate_covered is None else tuple(c / self.replicates for c in
                                                                 self.surrogate_covered)

    def to_dict(self) -> dict:
        return {"levels": list(self.levels), "replicates": self.replicates,
                "rows_per_replicate": self.rows_per_replicate, "reference_mean": self.reference_mean,
                "reference_standard_error": self.reference_standard_error,
                "direct": {"covered": list(self.direct_covered), "coverage": list(self.direct_coverage),
                           "mean_width": self.direct_mean_width},
                "surrogate": None if self.surrogate_covered is None else
                {"covered": list(self.surrogate_covered), "coverage": list(self.surrogate_coverage),
                 "mean_width": self.surrogate_mean_width}}


@dataclass(frozen=True)
class RankingAgreement:
    """Do the model's and the metamodel's sensitivity rankings say the same thing?

    ``spearman`` is the rank correlation of the total indices (1.0 for a
    one-input case, where every ranking is the same ranking);
    ``max_abs_first``/``max_abs_total`` are the largest per-input index
    disagreements, and ``same_ranking`` is whether the two orderings are
    literally identical.
    """

    spearman: float
    max_abs_first: float
    max_abs_total: float
    same_ranking: bool

    def to_dict(self) -> dict:
        return {"spearman": self.spearman, "max_abs_first": self.max_abs_first,
                "max_abs_total": self.max_abs_total, "same_ranking": self.same_ranking}


@dataclass(frozen=True)
class UQStudy:
    """The whole E15-07 report for one case: specification, propagations, coverage, sensitivity."""

    model_id: str
    title: str
    output: str
    unit: str
    fidelity: str
    uncertainty: InputUncertainty
    seed: int
    surrogate_label: str
    surrogate_hyperparameters: Mapping[str, Any]
    design: DatasetSource
    design_points: int
    direct: MonteCarloEstimate
    surrogate: SurrogateEstimate
    coverage: CoverageMeasurement
    sensitivity_direct: SobolIndices
    sensitivity_surrogate: SobolIndices
    ranking: RankingAgreement
    seconds: Mapping[str, float]

    def evaluations(self) -> int:
        """Model evaluations the study spent (design, both propagations, both Sobol designs, coverage)."""
        return (self.design_points + self.direct.evaluations + self.coverage.rows_per_replicate *
                self.coverage.replicates + self.sensitivity_direct.evaluations)

    def to_dict(self) -> dict:
        return {"format": UQ_STUDY_FORMAT, "schemaVersion": UQ_STUDY_SCHEMA_VERSION, "model_id": self.model_id,
                "title": self.title, "output": self.output, "unit": self.unit, "fidelity": self.fidelity,
                "seed": self.seed, "uncertainty": self.uncertainty.to_dict(),
                "surrogate": {"label": self.surrogate_label, "hyperparameters": dict(
                    self.surrogate_hyperparameters), "design_points": self.design_points,
                    "source": self.design.to_dict()},
                "direct": self.direct.to_dict(), "surrogate_propagation": self.surrogate.to_dict(),
                "coverage": self.coverage.to_dict(),
                "sensitivity": {"direct": self.sensitivity_direct.to_dict(),
                                "surrogate": self.sensitivity_surrogate.to_dict(),
                                "agreement": self.ranking.to_dict()},
                "evaluations_total": self.evaluations(), "seconds": dict(self.seconds)}

    def digest(self) -> str:
        """``sha256:`` digest of the study's facts at the IR's 12 significant digits, timings excluded."""
        return "sha256:" + canonical_digest(_without_timing(self.to_dict()))

    def markdown(self) -> str:
        """The study as report tables, the same facts :meth:`to_dict` writes."""
        return _study_markdown(self)


def _z(level: float) -> float:
    return float(norm.ppf(0.5 + level / 2.0))


def measure_coverage(experiment: ExperimentCase, uncertainty: InputUncertainty,
                     reference_mean: float, reference_standard_error: float, replicates: int,
                     rows: int, seed: int = 0, levels: Sequence[float] = CALIBRATION_LEVELS,
                     fitted=None) -> CoverageMeasurement:
    """Score repeated ``rows``-row propagations' mean intervals against the reference mean.

    Each replicate draws its own seeded sample, forms a normal interval for the
    mean at every level (direct: from its own sample variance; surrogate: from
    the fitted model's full spread, and from its posterior covariance of the
    mean when the model offers one), and counts a hit when the reference mean
    lands inside. ``fitted`` may be anything with ``predict_si``; without it
    only the direct half is measured.
    """
    if replicates < 2:
        raise ScienceError(f"coverage needs at least 2 replicates, got {replicates}")
    if rows < 2:
        raise ScienceError(f"a coverage replicate needs at least 2 rows, got {rows}")
    for level in levels:
        if not 0.0 < level < 1.0:
            raise ScienceError(f"coverage level must be in (0, 1), got {level!r}")
    names = list(uncertainty.names)
    model = experiment.contract
    output = model.outputs[0].name
    direct_hits = np.zeros(len(levels), dtype=int)
    surrogate_hits = None if fitted is None else np.zeros(len(levels), dtype=int)
    direct_widths: list[float] = []
    surrogate_widths: list[float] = []
    fidelity = model.fidelities[0]
    for replicate in range(int(replicates)):
        rows_si = conform_rows(sample_rows(uncertainty, int(rows), int(seed) + replicate), experiment, names)
        values = np.array([float(experiment.evaluate({name: float(rows_si[row, column])
                                                      for column, name in enumerate(names)},
                                                     fidelity).outputs[output])
                           for row in range(rows_si.shape[0])])
        sample_sd = float(values.std(ddof=1))
        half = _z(max(levels)) * sample_sd / math.sqrt(int(rows))
        direct_widths.append(2.0 * half)
        standard_error = sample_sd / math.sqrt(int(rows))
        for index, level in enumerate(levels):
            if abs(reference_mean - values.mean()) <= _z(level) * standard_error:
                direct_hits[index] += 1
        if fitted is not None:
            prediction = fitted.predict_si(rows_si)
            split = SurrogateVarianceSplit.from_prediction(prediction, posterior_mean_variance(fitted, rows_si))
            standard_error = split.standard_error
            surrogate_widths.append(2.0 * _z(max(levels)) * standard_error)
            mean = split.mean
            for index, level in enumerate(levels):
                if abs(reference_mean - mean) <= _z(level) * standard_error:
                    surrogate_hits[index] += 1
    return CoverageMeasurement(
        levels=tuple(float(level) for level in levels), replicates=int(replicates), rows_per_replicate=int(rows),
        reference_mean=reference_mean, reference_standard_error=reference_standard_error,
        direct_covered=tuple(int(hit) for hit in direct_hits),
        surrogate_covered=None if surrogate_hits is None else tuple(int(hit) for hit in surrogate_hits),
        direct_mean_width=float(np.mean(direct_widths)) if direct_widths else None,
        surrogate_mean_width=None if not surrogate_widths else float(np.mean(surrogate_widths)))


def _ranking_agreement(direct: SobolIndices, surrogate: SobolIndices) -> RankingAgreement:
    """Rank correlation and worst index gap between the model's and the metamodel's Sobol tables."""
    if direct.names != surrogate.names:
        raise ScienceError("the two sensitivity tables disagree about which inputs exist")
    d = len(direct.names)
    if d == 1:
        rho = 1.0
    else:
        rho = float(spearmanr(list(direct.total), list(surrogate.total)).statistic)
        if math.isnan(rho):
            rho = 1.0
    first_gap = max(abs(a - b) for a, b in zip(direct.first, surrogate.first))
    total_gap = max(abs(a - b) for a, b in zip(direct.total, surrogate.total))
    return RankingAgreement(spearman=rho, max_abs_first=first_gap, max_abs_total=total_gap,
                            same_ranking=direct.ranking == surrogate.ranking)


def uq_study(experiment: ExperimentCase, surrogate: Surrogate | None = None,
             uncertainty: InputUncertainty | None = None, n_design: int = 64, seed: int = 0,
             window_fraction: float = 0.25, window: DesignWindow | None = None, test_fraction: float = 0.25,
             fidelity: str | None = None,
             output: str | None = None, n_direct: int = 2048, n_surrogate: int = 2048,
             sobol_n: int = 256, sobol_bootstrap: int = 200, coverage_replicates: int = DEFAULT_COVERAGE_REPLICATES,
             coverage_rows: int = DEFAULT_COVERAGE_ROWS, coverage_levels: Sequence[float] = CALIBRATION_LEVELS,
             variance_bootstrap: int = DEFAULT_BOOTSTRAP) -> UQStudy:
    """Run the whole E15-07 report for one case on one seeded design; see the module docstring for the parts.

    The metamodel is fitted on ``n_design`` LHS points (training pool of an
    E15-03 split, seed ``seed``); the direct propagation is the reference the
    surrogate is scored and the coverage measured against. The uncertainty
    defaults to a uniform on the design window, so the propagated region is
    inside the region the metamodel was taught — a metamodel asked about a
    wider region than it was trained on is measured, not excused.
    """
    if surrogate is None:
        surrogate = GaussianProcess(kernel="rbf")
    model = experiment.contract
    if fidelity is None:
        fidelity = model.fidelities[0]
    if fidelity not in model.fidelities:
        raise ScienceError(f"{model.model_id} declares no fidelity {fidelity!r}")
    if output is None:
        output = model.outputs[0].name
    if output not in {f.name for f in model.outputs}:
        raise ScienceError(f"{model.model_id} declares no output {output!r}")
    if uncertainty is None:
        uncertainty = uniform_window(window) if window is not None else uncertainty_for_case(
            experiment, window_fraction)
    if uncertainty.model_id != model.model_id:
        raise ScienceError(f"uncertainty is for {uncertainty.model_id}, the case is {model.model_id}")
    seconds: dict[str, float] = {}
    window = window if window is not None else design_window(experiment, window_fraction)
    began = time.perf_counter()
    dataset = sample_design(experiment, window, n=int(n_design), seed=int(seed), fidelity=fidelity,
                            output=output)
    train, _test = split_dataset(dataset, test_fraction, seed)
    fitted = surrogate.fit(train)
    seconds["fit_s"] = time.perf_counter() - began
    began = time.perf_counter()
    direct = propagate_direct(experiment, uncertainty, int(n_direct), seed=int(seed) + 1, fidelity=fidelity,
                              output=output, bootstrap=int(variance_bootstrap))
    seconds["direct_s"] = time.perf_counter() - began
    began = time.perf_counter()
    accelerated = propagate_surrogate(fitted, uncertainty, int(n_surrogate), seed=int(seed) + 2,
                                      experiment=experiment, reference=direct,
                                      surrogate_label=surrogate.label, design_points=int(n_design))
    seconds["surrogate_s"] = time.perf_counter() - began
    began = time.perf_counter()
    coverage = measure_coverage(experiment, uncertainty, direct.mean, direct.standard_error,
                                int(coverage_replicates), int(coverage_rows), seed=int(seed) + 3,
                                levels=coverage_levels, fitted=fitted)
    seconds["coverage_s"] = time.perf_counter() - began
    began = time.perf_counter()
    sensitivity_direct = sobol_sensitivity(case_model(experiment, fidelity, output, uncertainty.names),
                                          uncertainty, int(sobol_n), seed=int(seed) + 4,
                                          bootstrap=int(sobol_bootstrap))
    seconds["sobol_direct_s"] = time.perf_counter() - began
    began = time.perf_counter()
    sensitivity_surrogate = sobol_sensitivity(surrogate_model(fitted, uncertainty.names, experiment),
                                              uncertainty, int(sobol_n), seed=int(seed) + 4,
                                              bootstrap=int(sobol_bootstrap))
    seconds["sobol_surrogate_s"] = time.perf_counter() - began
    return UQStudy(model_id=model.model_id, title=model.title, output=output,
                   unit=model.field(output).unit, fidelity=fidelity, uncertainty=uncertainty, seed=int(seed),
                   surrogate_label=surrogate.label,
                   surrogate_hyperparameters=fitted.hyperparameters(), design=dataset.source,
                   design_points=int(n_design), direct=direct, surrogate=accelerated, coverage=coverage,
                   sensitivity_direct=sensitivity_direct, sensitivity_surrogate=sensitivity_surrogate,
                   ranking=_ranking_agreement(sensitivity_direct, sensitivity_surrogate), seconds=seconds)


def _spec_line(uncertainty: InputUncertainty) -> str:
    parts = []
    for dist in uncertainty.distributions:
        if dist.kind == "uniform":
            parts.append(f"{dist.name} ~ U({dist.lower_si:g}, {dist.upper_si:g}) {dist.unit}".strip())
        else:
            parts.append(f"{dist.name} ~ N({dist.mean_si:g}, {dist.sd_si:g}) truncated to "
                         f"[{dist.lower_si:g}, {dist.upper_si:g}] {dist.unit}".strip())
    return ", ".join(parts)


def _study_markdown(study: UQStudy) -> str:
    split = study.surrogate.split
    level = max(study.coverage.levels)
    lines = [f"## {study.model_id} — {study.output} at fidelity {study.fidelity}", "",
             f"Specification: {_spec_line(study.uncertainty)}. One seeded run (seed base {study.seed}): "
             f"{study.design_points} LHS design points to fit the metamodel, {study.direct.evaluations} "
             f"evaluations for the direct propagation, {split.n} through the metamodel, "
             f"{study.coverage.replicates} coverage replicates of {study.coverage.rows_per_replicate} rows, "
             f"{study.sensitivity_direct.n} Saltelli base rows for each Sobol table. "
             f"Metamodel: {study.surrogate_label}. "
             f"{study.evaluations()} model evaluations in {sum(study.seconds.values()):.1f} s.", "",
             "### Propagation: direct Monte Carlo against the metamodel", "",
             "| Estimator | mean | variance | s.e. of mean | CI 95% |",
             "|---|---|---|---|---|"]
    direct, surrogate = study.direct, study.surrogate
    lines.append(f"| direct ({direct.n} evals) | {direct.mean:.6g} | {direct.variance:.6g} | "
                 f"{direct.standard_error:.3g} | [{direct.mean_ci[0]:.6g}, {direct.mean_ci[1]:.6g}] |")
    epistemic_se = None if split.epistemic_mean_variance is None else math.sqrt(split.epistemic_mean_variance)
    lines.append(f"| surrogate-accelerated ({split.n} rows) | {split.mean:.6g} | {split.total_variance:.6g} "
                 f"(param {split.parameter_variance:.6g} + surrogate {split.surrogate_variance:.6g}) | "
                 f"{split.standard_error:.3g}"
                 + ("" if epistemic_se is None else
                    f" (MC {math.sqrt(split.mc_mean_variance):.3g} + GP epistemic {epistemic_se:.3g})")
                 + f" | [{surrogate.mean_interval(level)[0]:.6g}, "
                 f"{surrogate.mean_interval(level)[1]:.6g}] |")
    bias = surrogate.bias_vs_direct
    lines += ["",
              f"The metamodel's mean sits {'+' if bias >= 0 else ''}{bias:.3g} from the direct mean — "
              f"{abs(surrogate.bias_in_reference_standard_errors):.1f} direct standard errors "
              f"(the direct mean itself is known to {direct.standard_error:.3g}). "
              f"The surrogate's own share of the reported output variance is {split.surrogate_share:.1%}; "
              f"the rest is the inputs' spread, which no metamodel can shrink.", "",
              "### Interval coverage, measured against the direct mean", "",
              f"{study.coverage.replicates} replicates of {study.coverage.rows_per_replicate} rows each; an "
              "interval covers when it contains the large-sample direct mean "
              f"({study.coverage.reference_mean:.6g} ± {study.coverage.reference_standard_error:.3g}).", "",
              "| level | direct coverage | surrogate coverage | mean width (direct) | mean width (surrogate) |",
              "|---|---|---|---|---|"]
    for index, cov_level in enumerate(study.coverage.levels):
        direct_coverage = study.coverage.direct_coverage[index]
        surrogate_coverage = ("not measured" if study.coverage.surrogate_coverage is None else
                              f"{study.coverage.surrogate_coverage[index]:.0%}")
        lines.append(f"| {cov_level:.0%} | {direct_coverage:.0%} | {surrogate_coverage} | "
                     f"{study.coverage.direct_mean_width:.3g} | "
                     f"{'—' if study.coverage.surrogate_mean_width is None else format(study.coverage.surrogate_mean_width, '.3g')} |")
    lines += ["", "### Sensitivity: Sobol indices from Saltelli's design", "",
              "| input | first-order (model) | total (model) | first-order (metamodel) | total (metamodel) |",
              "|---|---|---|---|---|"]
    for name in study.sensitivity_direct.names:
        model_first = study.sensitivity_direct.first[study.sensitivity_direct.names.index(name)]
        model_total = study.sensitivity_direct.total[study.sensitivity_direct.names.index(name)]
        meta_first = study.sensitivity_surrogate.first[study.sensitivity_surrogate.names.index(name)]
        meta_total = study.sensitivity_surrogate.total[study.sensitivity_surrogate.names.index(name)]
        lines.append(f"| {name} | {model_first:.3f} | {model_total:.3f} | {meta_first:.3f} | {meta_total:.3f} |")
    lines += ["", f"Model ranking (total, most influential first): {', '.join(study.sensitivity_direct.ranking)}. "
             f"Metamodel ranking: {', '.join(study.sensitivity_surrogate.ranking)}. "
             f"Rank correlation {study.ranking.spearman:.3f}; largest disagreement "
             f"{study.ranking.max_abs_total:.3f} (total), {study.ranking.max_abs_first:.3f} (first-order). "
             "Intervals are a row-wise bootstrap at 95% in the JSON document."]
    return "\n".join(lines)
