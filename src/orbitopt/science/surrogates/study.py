"""Score every registered surrogate on one E15-01 case, and write the report (E15-03).

One call, :func:`surrogate_study`, does the whole comparison for one case: draw a
seeded Latin hypercube inside the contract-derived design window, cut it into a
training pool and an independent test set, then for every model —
cross-validate inside the training pool only, fit on the pool once, score the
held-out test set, check the model's own intervals against the truth, and
compare the surrogate's answer at the contract's canonical inputs against the
reference solution. :meth:`SurrogateStudy.markdown` renders those numbers as the
tables the acceptance asks for; :meth:`SurrogateStudy.to_dict` writes the same
facts as data.

Two separations are the point of the exercise, so the study makes them visible
rather than implied:

* *cross-validation and the test set are different questions.* Cross-validation
  answers "what would this model do with a few more points"; the test set answers
  "what did it do with the points it was given". The study reports both, and the
  indices behind both, and no model is ever fitted on a test row.
* *a surrogate's error is measured against the reference, not against itself.*
  Every model's own error against the reference at the canonical inputs sits next
  to the simulator's error against the same reference, so a metamodel that
  reproduces a discretely-wrong answer is not counted as a success.

A model that fails to fit does not fail the study: the failure is recorded in its
row, and the other models carry on, because the reason a metamodel cannot learn a
given case is itself the result worth reporting.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from orbitopt.optimization import canonical_digest

from ..contract import to_si
from ..errors import FidelityMismatchError, SurrogateError
from ..registry import ExperimentCase
from ..record import check_reference
from .base import (CALIBRATION_LEVELS, Calibration, CrossValidation, Metrics, Surrogate, calibrate, cross_validate,
                   regression_metrics)
from .design import DatasetSource, DesignWindow, SurrogateDataset, design_window, sample_design, split_dataset
from .gp import GaussianProcess, LENGTH_SCALE_BOUNDS, NOISE_BOUNDS
from .poly import PolynomialLasso, PolynomialOLS, PolynomialRidge

STUDY_SCHEMA_VERSION = "1.0"
"""The ``schemaVersion`` of a surrogate study document."""

STUDY_FORMAT = "orbitopt-surrogate-study-1.0"
"""The ``format`` tag of a surrogate study document: named and versioned, but not schema-validated."""

DISJOINTNESS_NOTE = "cross-validation folds and the test set are drawn from the training pool only"
"""Says, in the report itself, why the two index sets are what they are."""


def default_models() -> tuple[Surrogate, ...]:
    """The roster a study runs by default: both Gaussian-process kernels and the three polynomials.

    Chosen so the comparison has a spread rather than a family: a smooth kernel
    and a rough one, an unregularized basis and two that shrink, all at their
    documented defaults, so nothing here is tuned to the cases it is scored on.
    """
    return (GaussianProcess(kernel="rbf"), GaussianProcess(kernel="matern32"), PolynomialOLS(degree=2),
            PolynomialRidge(degree=3, ridge=1e-3), PolynomialLasso(degree=3, lasso=1e-2))


@dataclass(frozen=True)
class ReferenceComparison:
    """One model's answer at the contract's canonical inputs, beside the simulator's and the reference's.

    All three values are in the output's declared unit. ``model_difference`` and
    ``tolerance`` are the contract's own comparison of the simulator against the
    reference — the baseline any metamodel has to live with — and
    ``surrogate_difference`` is the surrogate's deviation from the reference,
    passed against the same tolerance.
    """

    output: str
    unit: str
    canonical_inputs_si: Mapping[str, float]
    reference_value: float
    model_value: float
    surrogate_mean: float
    surrogate_std: float | None
    model_difference: float
    tolerance: float
    model_passed: bool
    surrogate_difference: float
    surrogate_passed: bool

    @property
    def surrogate_vs_model(self) -> float:
        """What the metamodel adds to the simulator's own error, signed."""
        return self.surrogate_mean - self.model_value

    @property
    def surrogate_relative(self) -> float:
        """``surrogate_difference`` over the reference's own magnitude."""
        return self.surrogate_difference / (abs(self.reference_value) or 1.0)

    def to_dict(self) -> dict:
        return {"output": self.output, "unit": self.unit, "canonical_inputs_si": dict(self.canonical_inputs_si),
                "reference_value": self.reference_value, "model_value": self.model_value,
                "surrogate_mean": self.surrogate_mean, "surrogate_std": self.surrogate_std,
                "surrogate_vs_model": self.surrogate_vs_model, "model_difference": self.model_difference,
                "model_tolerance": self.tolerance, "model_passed": self.model_passed,
                "surrogate_difference": self.surrogate_difference, "surrogate_relative": self.surrogate_relative,
                "surrogate_passed": self.surrogate_passed}


@dataclass(frozen=True)
class ModelStudy:
    """One model's whole scorecard on one case: cross-validation, test set, calibration, reference.

    A model that could not be fitted carries ``failure`` and nothing else, so a
    study still reports which model could not learn this case and why.
    """

    name: str
    label: str
    hyperparameters: Mapping[str, Any]
    cross_validation: CrossValidation | None
    test: Metrics | None
    test_calibration: Calibration | None
    reference: ReferenceComparison | None
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    fit_seconds: float
    warnings: tuple[str, ...] = ()
    failure: str | None = None

    @property
    def disjoint(self) -> bool:
        """Whether the training pool and the test set share no master row (they must not)."""
        return not (set(self.train_indices) & set(self.test_indices))

    def to_dict(self) -> dict:
        return {"name": self.name, "label": self.label, "failure": self.failure,
                "hyperparameters": dict(self.hyperparameters),
                "cross_validation": None if self.cross_validation is None else self.cross_validation.to_dict(),
                "test": None if self.test is None else self.test.to_dict(),
                "test_calibration": None if self.test_calibration is None else self.test_calibration.to_dict(),
                "reference": None if self.reference is None else self.reference.to_dict(),
                "train_indices": list(self.train_indices), "test_indices": list(self.test_indices),
                "warnings": list(self.warnings), "disjoint": self.disjoint, "fit_seconds": self.fit_seconds}


@dataclass(frozen=True)
class SurrogateStudy:
    """Every registered model scored on one case, with the dataset and window they were all scored on.

    ``dataset`` is the master sample the split was cut from, so a caller can
    re-derive both subsets; ``models`` holds one row per model, in the order it
    was passed. A study whose models all failed to fit is still a study — the
    failures are the finding.
    """

    model_id: str
    title: str
    fidelity: str
    output: str
    unit: str
    window: DesignWindow
    window_fraction: float
    source: DatasetSource
    dataset: SurrogateDataset = field(repr=False)
    test_fraction: float
    folds: int
    seed: int
    models: tuple[ModelStudy, ...]
    wall_time_s: float
    design_duplicates: int = 0
    """Test rows sitting on a design point the models were trained on; ``0`` is the clean case."""

    def to_dict(self) -> dict:
        """The study as a JSON-safe document, schema-versioned but deliberately not schema-validated."""
        return {"schemaVersion": STUDY_SCHEMA_VERSION, "format": STUDY_FORMAT, "model_id": self.model_id,
                "title": self.title, "fidelity": self.fidelity, "output": self.output, "unit": self.unit,
                "window": self.window.to_dict(), "window_fraction": self.window_fraction,
                "source": self.source.to_dict(), "dataset": self.dataset.to_dict(),
                "test_fraction": self.test_fraction, "folds": self.folds, "seed": self.seed,
                "separation": {"train_indices": [list(m.train_indices) for m in self.models],
                               "test_indices": [list(m.test_indices) for m in self.models],
                               "disjoint": all(m.disjoint for m in self.models), "note": DISJOINTNESS_NOTE,
                               "design_duplicates": self.design_duplicates},
                "reference_note": "reference comparison is per model, inside each model entry",
                "models": [m.to_dict() for m in self.models], "wall_time_s": self.wall_time_s}

    def json(self, indent: int | None = 2) -> str:
        """``to_dict`` as JSON text, with non-finite floats written as ``null``."""
        return json.dumps(_jsonable(self.to_dict()), indent=indent, allow_nan=False)

    def digest(self) -> str:
        """A ``sha256:`` digest over the study's numbers, so a report can be pinned by content."""
        return "sha256:" + canonical_digest(_jsonable(self.to_dict()))

    def markdown(self) -> str:
        """The study as report tables: what was sampled, accuracy, calibration, and the comparison against the reference."""
        lines = [f"### {self.title} — `{self.model_id}`", ""]
        lines.append(f"Fidelity `{self.fidelity}`, output `{self.output}` ({self.unit}), "
                     f"{self.dataset.n} Latin-hypercube points inside a window of fraction {self.window_fraction:g} "
                     f"around the reference's canonical inputs (seed {self.seed}, "
                     f"{_seconds(self.source.wall_time_s)} of model time).")
        first = self.models[0]
        lines.append(f"Training pool {len(first.train_indices)} rows, {self.folds}-fold cross-validation inside it; "
                     f"independent test set {len(first.test_indices)} rows ({self.test_fraction:.0%}), used for "
                     f"nothing but the test columns below; the two index sets share no row.")
        if self.design_duplicates:
            lines.append(f"Heads-up on that independence: {self.design_duplicates} of the "
                         f"{len(first.test_indices)} test rows carry a design point that is also in the training "
                         f"pool — distinct rows, same point, which an integer input sampled onto few levels does. "
                         f"Their test columns are optimistic by that much.")
        lines += ["", "| model | CV RMSE | CV R² | test RMSE | test MAE | test R² | fit (s) |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for model in self.models:
            if model.failure is not None or model.test is None or model.cross_validation is None:
                lines.append(f"| {model.label} | fit failed: {model.failure} | | | | | |")
                continue
            pooled = model.cross_validation.pooled
            lines.append(f"| {model.label} | {_number(pooled.rmse)} | {_number(pooled.r2)} | "
                         f"{_number(model.test.rmse)} | {_number(model.test.mae)} | {_number(model.test.r2)} | "
                         f"{_number(model.fit_seconds)} |")
        lines += ["", "Cross-validation asks what the model would do with a few more points; the test columns ask what "
                      "it did with the points it was given. Both are out-of-sample; only the test set was never used "
                      "for anything, including the choice of model.", "",
                  "| model | coverage 68% (CV) | coverage 95% (CV) | z std (CV) | coverage 95% (test) | "
                  "z std (test) | mean width (test) |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for model in self.models:
            if model.failure is not None:
                lines.append(f"| {model.label} | not measured | not measured | not measured | not measured | "
                             "not measured | not measured |")
                continue
            out_of_fold = model.cross_validation.oof
            test = model.test_calibration
            lines.append(f"| {model.label} | {_coverage(out_of_fold, 0.68)} | {_coverage(out_of_fold, 0.95)} | "
                         f"{_number(None if out_of_fold is None else out_of_fold.z_std)} | "
                         f"{_coverage(test, 0.95)} | {_number(None if test is None else test.z_std)} | "
                         f"{_number(None if test is None else test.mean_width)} |")
        lines += ["", "A z standard deviation near 1 means the model's own standard deviations are the right size; "
                      "coverage is then what it should be. Below 1 is over-dispersed, above 1 is over-confident.", "",
                  "What each model actually fitted:", "", "| model | fitted hyperparameters |", "| --- | --- |"]
        for model in self.models:
            lines.append(f"| {model.label} | {_hyper_summary(model.hyperparameters) or '—'} |")
        noted = [model for model in self.models if model.warnings]
        if noted:
            lines += ["", "Reading those rows: these are not failures, but they change what the numbers above are "
                          "allowed to mean.", ""]
            lines += [f"- {model.label}: {warning}" for model in noted for warning in model.warnings]
        lines += ["", "Against the contract's reference solution at its canonical inputs — the simulator's own "
                      "error first, since no metamodel can be judged against a target the model itself misses:", ""]
        lines += ["| model | surrogate value | model value | reference | surrogate − reference | relative | "
                  "model − reference | tolerance | surrogate within tolerance |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for model in self.models:
            comparison = model.reference
            if comparison is None:
                lines.append(f"| {model.label} | not comparable | | | | | | | |")
                continue
            lines.append(f"| {model.label} | {_number(comparison.surrogate_mean)} | {_number(comparison.model_value)} "
                         f"| {_number(comparison.reference_value)} | {_number(comparison.surrogate_difference)} | "
                         f"{_number(comparison.surrogate_relative)} | {_number(comparison.model_difference)} | "
                         f"{_number(comparison.tolerance)} | {'yes' if comparison.surrogate_passed else 'no'} |")
        lines += ["", "The tolerance is the contract's code-verification tolerance, measured on the simulator; no "
                      "metamodel fitted over a design box is expected to meet it, which is why the relative error is "
                      "reported beside the raw difference and the pass column is shown for the record rather than as "
                      "a gate."]
        return "\n".join(lines) + "\n"


def surrogate_study(experiment: ExperimentCase, models: Sequence[Surrogate] | None = None, n: int = 40,
                    window_fraction: float = 0.25, test_fraction: float = 0.25, folds: int = 5, seed: int = 0,
                    fidelity: str | None = None, output: str | None = None,
                    levels: Sequence[float] = CALIBRATION_LEVELS) -> SurrogateStudy:
    """Sample one case, hold a test set out, and score ``models`` on it; the body of an E15-03 report.

    ``models`` defaults to :func:`default_models`. Every model sees the same
    training pool and the same folds, and the test set is only ever read after
    each model has been fitted on the pool, so a slower or luckier model cannot
    buy itself an easier question. ``fidelity`` and ``output`` default to the
    contract's lowest fidelity and first output. A model that raises
    ``SurrogateError`` is recorded with the message instead of aborting the study.
    """
    roster = tuple(default_models() if models is None else models)
    if not roster:
        raise SurrogateError("a surrogate study needs at least one model")
    window = design_window(experiment, window_fraction)
    started = time.perf_counter()
    dataset = sample_design(experiment, window, n, seed=seed, fidelity=fidelity, output=output)
    train, test = split_dataset(dataset, test_fraction, seed=seed)
    studies = tuple(_study_model(model, experiment, window, train, test, dataset.source.fidelity, dataset.source.output,
                                 folds, seed, levels)
                    for model in roster)
    return SurrogateStudy(model_id=experiment.contract.model_id, title=experiment.contract.title,
                          fidelity=dataset.source.fidelity, output=dataset.source.output,
                          unit=experiment.contract.field(dataset.source.output).unit,
                          window=window, window_fraction=window_fraction, source=dataset.source, dataset=dataset,
                          test_fraction=test_fraction, folds=int(folds), seed=int(seed), models=studies,
                          wall_time_s=time.perf_counter() - started,
                          design_duplicates=_design_duplicates(train, test))


def _design_duplicates(train: SurrogateDataset, test: SurrogateDataset) -> int:
    """How many test rows sit on a design point that is also in the training pool.

    Distinct master rows can carry the same design point: an integer input
    sampled onto few levels repeats itself, and then a held-out row is a repeat
    of a trained one. The indices stay disjoint and the split stays honest as a
    split; the test score is simply less independent than it looks, and a
    reader of the report is entitled to know by how much.
    """
    trained = {tuple(np.round(row, 12)) for row in train.design}
    return int(sum(tuple(np.round(row, 12)) in trained for row in test.design))


def _study_model(model: Surrogate, experiment: ExperimentCase, window: DesignWindow, train: SurrogateDataset,
                 test: SurrogateDataset, fidelity: str, output: str, folds: int, seed: int,
                 levels: Sequence[float]) -> ModelStudy:
    """Cross-validate, fit, score the test set, and compare against the reference — for one model.

    Any exception becomes a ``failure`` line rather than ending the study: the
    reason a metamodel cannot learn a case is a result, and the other models'
    numbers are still wanted.
    """
    name = getattr(model, "surrogate_name", model.__class__.__name__)
    try:
        started = time.perf_counter()
        validation = cross_validate(model, train, folds=folds, seed=seed, levels=levels)
        fitted = model.fit(train)
        fit_seconds = time.perf_counter() - started
        guess = fitted.predict(test.design)
        test_metrics = regression_metrics(test.y, guess.mean)
        calibration = calibrate(test.y, guess, levels)
        comparison = _reference_comparison(experiment, window, fitted, fidelity, output)
    except Exception as exc:
        return ModelStudy(name=name, label=model.label, hyperparameters={}, cross_validation=None, test=None,
                          test_calibration=None, reference=None, train_indices=train.indices,
                          test_indices=test.indices, fit_seconds=0.0,
                          failure=f"{type(exc).__name__}: {exc}")
    return ModelStudy(name=name, label=model.label, hyperparameters=fitted.hyperparameters(),
                      cross_validation=validation, test=test_metrics, test_calibration=calibration,
                      reference=comparison, train_indices=train.indices, test_indices=test.indices,
                      fit_seconds=fit_seconds,
                      warnings=_model_warnings(fitted.hyperparameters(), validation, float(train.n)))


def _model_warnings(hyperparameters: Mapping[str, Any], validation: CrossValidation, rows: float) -> tuple[str, ...]:
    """Readings that make a calibration row need explaining, phrased so the table cannot be misread.

    These are not failures. A Gaussian process that pins a length scale to a bound, or a
    polynomial with as many terms as the folds have rows, is doing exactly what its
    likelihood or its least-squares criterion says; what changes is what the numbers in the
    report are allowed to mean.
    """
    notes: list[str] = []
    degrees = hyperparameters.get("dof")
    if validation is not None and degrees is not None and validation.results:
        smallest = min(fold.n_train for fold in validation.results)
        if float(degrees) >= 0.8 * smallest:
            notes.append(f"{degrees:g} fitted degrees of freedom against {smallest} rows per fold: the fit is "
                         f"nearly interpolating, so its residual scale and its intervals say little about the "
                         f"response between points")
    scales = [float(value) for value in hyperparameters.get("length_scale") or ()]
    if scales and any(value >= 0.999 * LENGTH_SCALE_BOUNDS[1] for value in scales):
        notes.append(f"a fitted length scale sits at its upper bound {LENGTH_SCALE_BOUNDS[1]:g}: the model reads "
                     f"that input as nearly linear across the window")
    if scales and any(value <= 1.001 * LENGTH_SCALE_BOUNDS[0] for value in scales):
        notes.append(f"a fitted length scale sits at its lower bound {LENGTH_SCALE_BOUNDS[0]:g}: the model reads "
                     f"that input as rougher than this design resolves, so its cross-validation score is the "
                     f"pessimistic one")
    noise = hyperparameters.get("noise_std")
    if noise is not None and float(noise) <= 1.01 * NOISE_BOUNDS[0]:
        notes.append("the fitted noise is at its lower bound, as it must be for a deterministic simulator: the "
                     "predictive interval is then the response surface's own")
    if hyperparameters.get("penalty") == "lasso" and not hyperparameters.get("n_active"):
        notes.append("the lasso kept no term: the penalty exceeds the signal this design can see, and the reported "
                     "residual scale is that of the mean alone")
    return tuple(notes)


def _reference_comparison(experiment: ExperimentCase, window: DesignWindow, fitted: Any, fidelity: str,
                          output: str) -> ReferenceComparison | None:
    """The surrogate, the simulator and the reference at the canonical inputs; ``None`` when not comparable.

    Not comparable means the contract checks no reference at this fidelity, or
    does not carry a reference value for this output. One more model evaluation
    is spent here, at the canonical point, so the simulator's number in the
    report is one the study observed rather than one copied out of the contract.
    """
    model = experiment.contract
    reference = model.reference
    if output not in reference.values:
        return None
    canonical = {}
    for io in model.inputs:
        spec = reference.inputs[io.name]
        canonical[io.name] = float(spec["value"]) * _si_scale(io, str(spec.get("unit", io.unit)))
    for name, low, high in zip(window.names, window.lower_si, window.upper_si):
        if not low <= canonical[name] <= high:
            return None
    try:
        evaluation = experiment.evaluate(dict(canonical), fidelity)
        check = check_reference(experiment, canonical, dict(evaluation.outputs), fidelity)
    except FidelityMismatchError:
        return None
    agreement = next((row for row in check.agreement if row.name == output), None)
    if agreement is None:
        return None
    guess = fitted.predict_si(np.array([[canonical[name] for name in window.names]], dtype=float))
    difference = abs(float(guess.mean[0]) - float(reference.values[output]))
    return ReferenceComparison(output=output, unit=model.field(output).unit, canonical_inputs_si=canonical,
                               reference_value=float(reference.values[output]),
                               model_value=float(evaluation.outputs[output]), surrogate_mean=float(guess.mean[0]),
                               surrogate_std=None if guess.std is None else float(guess.std[0]),
                               model_difference=agreement.difference, tolerance=agreement.tolerance,
                               model_passed=agreement.passed, surrogate_difference=difference,
                               surrogate_passed=difference <= agreement.tolerance)


def _si_scale(io: Any, unit: str) -> float:
    """How many SI one ``unit`` of this field is, falling back to the declared scale if the units disagree."""
    try:
        return to_si(io, 1.0, unit)
    except Exception:
        return io.si_scale


def _jsonable(data: Any) -> Any:
    """Plain JSON types: tuples to lists, numpy scalars to floats, non-finite floats to ``None``."""
    if isinstance(data, Mapping):
        return {str(key): _jsonable(value) for key, value in data.items()}
    if isinstance(data, (tuple, list)):
        return [_jsonable(value) for value in data]
    if isinstance(data, np.ndarray):
        return [_jsonable(value) for value in data.tolist()]
    if isinstance(data, (np.floating, float)):
        value = float(data)
        return value if math.isfinite(value) else None
    if isinstance(data, np.integer):
        return int(data)
    return data


_HYPER_KEYS = ("kernel", "degree", "penalty", "lambda", "length_scale", "signal_std", "noise_std", "n_terms",
               "n_active", "dof", "residual_std", "log_marginal_likelihood")
"""The fitted hyperparameters the report prints, in that order; the rest stay in the JSON."""


def _hyper_summary(hyperparameters: Mapping[str, Any]) -> str:
    """A one-cell summary of what a model fitted: the keys a reader needs to judge the row above."""
    parts = []
    for key in _HYPER_KEYS:
        if key not in hyperparameters:
            continue
        value = hyperparameters[key]
        if isinstance(value, (list, tuple)):
            body = ", ".join(_number(float(item)) for item in value)
            parts.append(f"{key}=[{body}]")
        elif isinstance(value, bool):
            parts.append(f"{key}={'yes' if value else 'no'}")
        elif isinstance(value, (int, float)):
            parts.append(f"{key}={_number(float(value))}")
        elif value is not None:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def _number(value: float | None) -> str:
    """A report figure: four significant digits, or an em dash when it was not measured."""
    if value is None or not math.isfinite(value):
        return "—"
    if value == 0.0:
        return "0"
    exponent = int(math.floor(math.log10(abs(value))))
    if -3 <= exponent < 4:
        return f"{value:.4g}"
    return f"{value:.3g}"


def _coverage(calibration: Calibration | None, level: float) -> str:
    """The coverage recorded at ``level``, or *not measured* — which is what a model without uncertainty gets."""
    if calibration is None:
        return "not measured"
    return f"{calibration.coverage(level):.0%}"


def _seconds(value: float) -> str:
    """Elapsed seconds in the shape a report table wants."""
    return f"{value:.3f} s" if value < 100.0 else f"{value:.1f} s"
