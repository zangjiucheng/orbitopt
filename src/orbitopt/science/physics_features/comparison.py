"""Paired raw-versus-physics comparison: same rows, same folds, two coordinate systems (E15-04).

The claim being tested is narrow enough to falsify: *at the same sample size, in
the same folds, scoring the same held-out observations in the output's own unit,
physics-informed features predict better than the contract's raw inputs.* Every
part of that sentence has to be pinned down or the comparison means nothing, so
this module pins all of them:

* one master sample per seed, shared by both arms — the physics arm is those same
  rows re-expressed by :func:`~orbitopt.science.physics_features.base.featurize`,
  never a second sample;
* one fold assignment, shared by both arms;
* scoring in the output's declared unit, which is why a response transform is
  inverted before any error is computed;
* the same model roster, in the same order, and every model fitted in both arms.

The statistics are paired for that reason. Per-fold RMSE differences and
per-point out-of-fold absolute-error differences go to a two-sided Wilcoxon
signed-rank test, with the median difference and the win count beside the
p-value: a p-value without its direction is not a result, and the direction here
is only interesting when it is negative, because every difference is computed as
``physics - raw``.

This is the one place in the science package that walks cross-validation folds
itself, and the reason is the response transform. ``cross_validate`` scores a
dataset against its own ``y``, which for a rescaled target is the wrong yardstick
— a dimensionless ``dv`` RMSE is not comparable to a km/s one — so the folds are
walked here and every prediction is inverted back to the contract's unit before
it is scored. The walk mirrors :func:`~orbitopt.science.surrogates.base.cross_validate`
line for line on the seed and the block split, and a test asserts it reproduces
that function's numbers exactly on an untransformed arm, so drift in the shared
logic fails loudly rather than quietly changing a headline number.

Physical constraints are asked of *both* arms, by the same probe rows, so a model
that gains accuracy by predicting something physically impossible is caught here
rather than admired for it.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from orbitopt.optimization import canonical_digest
from scipy.stats import wilcoxon

from ..errors import PhysicsFeatureError, SurrogateError
from ..registry import ExperimentCase
from ..surrogates.base import Calibration, FittedSurrogate, Metrics, Prediction, Surrogate, calibrate, \
    regression_metrics
from ..surrogates.design import DatasetSource, DesignWindow, SurrogateDataset, design_window, sample_design, \
    split_dataset
from ..stats import grouped_paired_test
from ..surrogates.study import default_models
from .base import PhysicsFeatureSet, featurize, feature_set
from .consistency import ConstraintCheck, PhysicalConstraint, check_constraints

COMPARISON_SCHEMA_VERSION = "1.1"
"""The ``schemaVersion`` of a physics-feature comparison document.

1.1 adds the grouped statistics of E15C-06: ``fold_delta_grouped``,
``pointwise_delta_grouped`` and ``unit_of_independence``, which test at the level
of a paired run instead of pooling every fold and point as if independent.
"""

COMPARISON_FORMAT = "orbitopt-physics-feature-study-1.1"
"""The ``format`` tag of a physics-feature comparison document."""

UNIT_OF_INDEPENDENCE = ("one paired run: one model, one seed, one shared master sample and fold assignment — "
                        "the grouped tests count runs, the pooled Wilcoxon counts their folds and points")
"""What a single observation of this study's headline test is, stated in the artifact itself (E15C-06)."""

RAW_ARM = "raw"
"""Label of the arm fitted in the contract's own input coordinates."""

PHYSICS_ARM = "physics"
"""Label of the arm fitted in the registered feature coordinates."""

PAIRING_NOTE = ("both arms are the same master rows in different coordinates, split by the same seeded permutation "
                "and cut by the same fold blocks, scored in the output's declared unit")
"""Says, in the report itself, what makes the two columns comparable."""


def _fold_blocks(n: int, folds: int, seed: int) -> list[np.ndarray]:
    """The fold assignment ``cross_validate`` uses: seeded permutation, then near-equal blocks."""
    order = np.random.default_rng(int(seed)).permutation(int(n))
    return [np.asarray(block, dtype=int) for block in np.array_split(order, int(folds))]


def _signed_rank_p(differences: Sequence[float] | np.ndarray) -> float | None:
    """Two-sided Wilcoxon signed-rank p, or ``None`` when the sample carries no test.

    ``None`` means the sample is too small to rank, or has no non-zero difference
    at all — cases in which the arms are indistinguishable on this sample and no
    p-value should be claimed for them.
    """
    values = np.asarray(differences, dtype=float).reshape(-1)
    if values.size < 3 or not np.any(values != 0.0):
        return None
    try:
        return float(wilcoxon(values, alternative="two-sided").pvalue)
    except ValueError:
        return None


@dataclass(frozen=True)
class PairedSample:
    """One error measure compared arm against arm: how much, how often, and with what significance.

    ``differences`` are always ``physics - raw``, so a negative median favours the
    physics arm. ``verdict`` reads the median and the p-value together, because a
    small median behind an unremarkable p-value is not a finding.
    """

    label: str
    n: int
    median: float
    mean: float
    wins: int
    losses: int
    ties: int
    p_value: float | None

    @property
    def verdict(self) -> str:
        """``better``, ``worse``, or ``no difference at this sample size`` for the physics arm."""
        if self.p_value is None or self.p_value > 0.05:
            return "no difference at this sample size"
        return "better" if self.median < 0.0 else "worse"

    @classmethod
    def of(cls, label: str, differences: Sequence[float] | np.ndarray) -> "PairedSample":
        """Summarise ``physics - raw`` differences."""
        values = np.asarray(differences, dtype=float).reshape(-1)
        return cls(label=label, n=int(values.size),
                   median=float(np.median(values)) if values.size else 0.0,
                   mean=float(np.mean(values)) if values.size else 0.0,
                   wins=int(np.sum(values < 0.0)), losses=int(np.sum(values > 0.0)),
                   ties=int(np.sum(values == 0.0)), p_value=_signed_rank_p(values))

    def to_dict(self) -> dict:
        return {"label": self.label, "n": self.n, "median": self.median, "mean": self.mean, "wins": self.wins,
                "losses": self.losses, "ties": self.ties, "p_value": self.p_value, "verdict": self.verdict}


@dataclass(frozen=True, eq=False)
class ArmResult:
    """One arm's scorecard for one model: accuracy in output units, calibration, cost, physics checks.

    ``cross_validation`` and ``test`` are in the output's declared unit for both
    arms, which is the only reason their numbers may be put side by side: the
    physics arm's fitted target may be a rescaling of it, and that rescaling is
    undone before anything here is measured. ``oof_error`` keeps the out-of-fold
    errors themselves, aligned to the training pool's rows, because that is what
    the per-point paired statistic is made of.
    """

    label: str
    fold_rmse: tuple[float, ...]
    fold_mae: tuple[float, ...]
    pooled_rmse: float
    pooled_mae: float
    pooled_r2: float | None
    oof_calibration: Calibration | None
    test: Metrics
    test_calibration: Calibration | None
    constraint_checks: tuple[ConstraintCheck, ...]
    hyperparameters: Mapping[str, Any]
    fit_seconds: float
    oof_error: np.ndarray = field(repr=False)

    @property
    def violations(self) -> int:
        """Probes across all constraints whose residual exceeded the constraint's tolerance."""
        return sum(check.violations for check in self.constraint_checks)

    @property
    def unexplained_violations(self) -> int:
        """Of those, the ones the model's own interval did not span."""
        return sum(check.violations - check.explained for check in self.constraint_checks)

    def to_dict(self) -> dict:
        return {"label": self.label, "fold_rmse": list(self.fold_rmse), "fold_mae": list(self.fold_mae),
                "pooled_rmse": self.pooled_rmse, "pooled_mae": self.pooled_mae, "pooled_r2": self.pooled_r2,
                "oof_calibration": None if self.oof_calibration is None else self.oof_calibration.to_dict(),
                "test": self.test.to_dict(),
                "test_calibration": None if self.test_calibration is None else self.test_calibration.to_dict(),
                "constraints": [check.to_dict() for check in self.constraint_checks],
                "violations": self.violations, "unexplained_violations": self.unexplained_violations,
                "hyperparameters": dict(self.hyperparameters), "fit_seconds": self.fit_seconds}


@dataclass(frozen=True)
class PairedModel:
    """Both arms for one model, with the paired statistics between them.

    ``cv_fold_delta`` pairs the arms fold by fold and ``oof_pointwise`` pairs them
    point by point over the training pool: the first asks whether the difference
    survives a different subset, the second is the more powerful version of the
    same question. A model that could not be fitted carries ``failure`` instead.
    """

    name: str
    label: str
    raw: ArmResult | None
    physics: ArmResult | None
    cv_fold_delta: PairedSample | None
    oof_pointwise: PairedSample | None
    test_delta: float | None
    test_ratio: float | None
    train_indices: tuple[int, ...] = ()
    test_indices: tuple[int, ...] = ()
    failure: str | None = None

    @property
    def disjoint(self) -> bool:
        """Whether training and test rows are disjoint by master index, as they must be."""
        return not (set(self.train_indices) & set(self.test_indices))

    def to_dict(self) -> dict:
        return {"name": self.name, "label": self.label, "failure": self.failure,
                "raw": None if self.raw is None else self.raw.to_dict(),
                "physics": None if self.physics is None else self.physics.to_dict(),
                "cv_fold_delta": None if self.cv_fold_delta is None else self.cv_fold_delta.to_dict(),
                "oof_pointwise": None if self.oof_pointwise is None else self.oof_pointwise.to_dict(),
                "test_delta": self.test_delta, "test_ratio": self.test_ratio,
                "train_indices": list(self.train_indices), "test_indices": list(self.test_indices),
                "disjoint": self.disjoint}


@dataclass(frozen=True)
class FeatureRun:
    """One seed's whole paired experiment: the shared sample, the shared split, both arms for every model."""

    seed: int
    dataset: SurrogateDataset = field(repr=False)
    train_indices: tuple[int, ...] = ()
    test_indices: tuple[int, ...] = ()
    models: tuple[PairedModel, ...] = ()
    design_duplicates: int = 0
    wall_time_s: float = 0.0

    @property
    def disjoint(self) -> bool:
        """Whether the training pool and the test set share no master index."""
        return not (set(self.train_indices) & set(self.test_indices))

    def to_dict(self) -> dict:
        return {"seed": self.seed, "dataset": self.dataset.to_dict(),
                "separation": {"train_indices": list(self.train_indices), "test_indices": list(self.test_indices),
                               "disjoint": self.disjoint, "design_duplicates": self.design_duplicates},
                "models": [model.to_dict() for model in self.models], "wall_time_s": self.wall_time_s}


@dataclass(frozen=True)
class FeatureStudy:
    """One case's registered physics features, measured against that case's raw inputs.

    ``document`` carries the physics itself — every feature's expression,
    dimension, rationale and provenance, every constraint's statement and
    provenance — so the numbers and the argument behind them travel in one
    artifact and a reader can disagree with a feature without reading code.
    ``aggregate()`` collapses the seeds; the per-seed runs stay in the document,
    because a difference that shows at one seed only is a different claim than one
    that shows at every seed.
    """

    model_id: str
    title: str
    fidelity: str
    output: str
    unit: str
    window: DesignWindow
    window_fraction: float
    source: DatasetSource
    document: Mapping[str, Any]
    folds: int
    test_fraction: float
    runs: tuple[FeatureRun, ...]
    wall_time_s: float

    @property
    def n(self) -> int:
        """Sample size per seed, shared by both arms."""
        return self.runs[0].dataset.n

    @property
    def seeds(self) -> tuple[int, ...]:
        """The seeds the paired experiment was run at."""
        return tuple(run.seed for run in self.runs)

    def aggregate(self) -> dict:
        """The study's finding, collapsed over models and seeds.

        ``fold_delta`` and ``pointwise_delta`` pool every per-fold and per-point
        difference across models and seeds — kept, but descriptive only: the
        pooled observations are not independent, folds share a sample and points
        share a fit, so their Wilcoxon p-values are optimistic (E15C-06). The
        headline tests are ``fold_delta_grouped`` and ``pointwise_delta_grouped``:
        differences are aggregated inside a paired run first and tested over the
        runs themselves, the exchangeable units, whose definition
        ``unit_of_independence`` states in the artifact. ``constraint_violations``
        counts probes per arm, which is where the question "are unphysical
        predictions detected" is answered.
        """
        fold_deltas: list[float] = []
        point_deltas: list[float] = []
        fold_groups: dict[str, list[float]] = {}
        point_groups: dict[str, list[float]] = {}
        failures: list[str] = []
        improved = 0
        worsened = 0
        probes = {RAW_ARM: 0, PHYSICS_ARM: 0}
        violations = {RAW_ARM: 0, PHYSICS_ARM: 0}
        unexplained = {RAW_ARM: 0, PHYSICS_ARM: 0}
        for run in self.runs:
            for model in run.models:
                if model.failure is not None or model.raw is None or model.physics is None:
                    if model.failure is not None:
                        failures.append(f"{model.label} (seed {run.seed}): {model.failure}")
                    continue
                fold_delta = [physics - raw for physics, raw in zip(model.physics.fold_rmse, model.raw.fold_rmse)]
                point_delta = [abs(physics) - abs(raw) for physics, raw in zip(model.physics.oof_error,
                                                                               model.raw.oof_error)]
                fold_deltas.extend(fold_delta)
                point_deltas.extend(point_delta)
                fold_groups.setdefault(f"{model.label}|{run.seed}", []).extend(fold_delta)
                point_groups.setdefault(f"{model.label}|{run.seed}", []).extend(point_delta)
                improved += int(model.cv_fold_delta is not None and model.cv_fold_delta.median < 0.0)
                worsened += int(model.cv_fold_delta is not None and model.cv_fold_delta.median > 0.0)
                for arm, result in ((RAW_ARM, model.raw), (PHYSICS_ARM, model.physics)):
                    probes[arm] += sum(check.probes for check in result.constraint_checks)
                    violations[arm] += result.violations
                    unexplained[arm] += result.unexplained_violations

        def grouped(label: str, groups: dict[str, list[float]]) -> dict | None:
            if len(groups) < 2:
                return None
            ordered = sorted(groups)
            return grouped_paired_test(
                label, [value for name in ordered for value in groups[name]],
                [name for name in ordered for _ in groups[name]], UNIT_OF_INDEPENDENCE).to_dict()

        return {"models_compared": improved + worsened, "models_improved": improved, "models_worsened": worsened,
                "fit_failures": failures, "unit_of_independence": UNIT_OF_INDEPENDENCE,
                "fold_delta": PairedSample.of("cross-validated RMSE per fold", fold_deltas).to_dict(),
                "pointwise_delta": PairedSample.of("out-of-fold absolute error", point_deltas).to_dict(),
                "fold_delta_grouped": grouped("cross-validated RMSE per fold", fold_groups),
                "pointwise_delta_grouped": grouped("out-of-fold absolute error", point_groups),
                "constraint_probes": probes, "constraint_violations": violations,
                "unexplained_violations": unexplained}

    def to_dict(self) -> dict:
        """The study as a JSON-safe document, with the physics documentation embedded."""
        return {"schemaVersion": COMPARISON_SCHEMA_VERSION, "format": COMPARISON_FORMAT, "model_id": self.model_id,
                "title": self.title, "fidelity": self.fidelity, "output": self.output, "unit": self.unit,
                "window": self.window.to_dict(), "window_fraction": self.window_fraction,
                "source": self.source.to_dict(), "n": self.n, "folds": self.folds, "seeds": list(self.seeds),
                "test_fraction": self.test_fraction,
                "pairing": {"arms": [RAW_ARM, PHYSICS_ARM], "shared_sample": True, "shared_folds": True,
                            "note": PAIRING_NOTE},
                "physics": dict(self.document), "aggregate": self.aggregate(),
                "runs": [run.to_dict() for run in self.runs], "wall_time_s": self.wall_time_s}

    def json(self, indent: int | None = 2) -> str:
        """``to_dict`` as JSON text, non-finite floats written as ``null``."""
        return json.dumps(_jsonable(self.to_dict()), indent=indent, allow_nan=False)

    def digest(self) -> str:
        """A ``sha256:`` digest over the study, so a report can pin it by content."""
        return "sha256:" + canonical_digest(_jsonable(self.to_dict()))

    def markdown(self) -> str:
        """The study as report tables: the physics first, then the paired numbers, then the checks."""
        aggregate = self.aggregate()
        fold_delta = aggregate["fold_delta"]
        point_delta = aggregate["pointwise_delta"]
        lines = [f"### {self.title} — `{self.model_id}`", ""]
        lines.append(f"Fidelity `{self.fidelity}`, output `{self.output}` ({self.unit}), {self.n} shared design "
                     f"points per seed inside a window of fraction {self.window_fraction:g} around the reference's "
                     f"canonical inputs, seeds {', '.join(str(seed) for seed in self.seeds)}, {self.folds}-fold "
                     f"cross-validation inside a training pool held out from a {self.test_fraction:.0%} test set.")
        lines += ["", "Both arms are fitted to the *same rows*: the physics arm is the raw sample re-expressed in the "
                      "features below, never a second sample, so every difference below is a difference at the same "
                      "sample size. The folds are shared too, fold for fold.", "", "#### The features", "",
                  "| feature | kind | expression | dimension | why | provenance |", "| --- | --- | --- | --- | --- "
                  "| --- |"]
        for spec in self.document["features"]:
            lines.append(f"| `{spec['name']}` | {spec['kind']} | `{spec['expression']}` | {spec['dimension']} | "
                         f"{spec['rationale']} | {spec['provenance']} |")
        response = self.document["response"]
        lines += ["", f"The target is fitted as `{response['expression']}` (dimension {response['dimension']}: "
                      f"{response['rationale']}); predictions are inverted back to {self.unit} before any error below "
                      f"is computed.", ""]
        if self.document.get("notes"):
            lines += [f"Notes on this set: {self.document['notes']}", ""]
        grouped_fold = aggregate["fold_delta_grouped"]
        grouped_point = aggregate["pointwise_delta_grouped"]
        lines += ["#### Accuracy, paired", ""]
        if grouped_fold is not None:
            lines.append(f"Headline (E15C-06): over {grouped_fold['n_groups']} paired runs — the unit of "
                         f"independence is {aggregate['unit_of_independence']} — the mean fold-RMSE difference "
                         f"(physics − raw) is {_number(grouped_fold['mean'])} {self.unit} "
                         f"[{_number(grouped_fold['ci_low'])}, {_number(grouped_fold['ci_high'])}] (bootstrap over "
                         f"runs), sign-flip p = {_number(grouped_fold['p_value'])} → {grouped_fold['verdict']}. "
                         f"Per-point version over the same runs: mean {_number(grouped_point['mean'])} {self.unit} "
                         f"[{_number(grouped_point['ci_low'])}, {_number(grouped_point['ci_high'])}], "
                         f"p = {_number(grouped_point['p_value'])} → {grouped_point['verdict']}.")
        lines += ["", f"For continuity with E15-04: pooled over {fold_delta['n']} fold pairs the median difference "
                      f"(physics − raw) is {_number(fold_delta['median'])} {self.unit}, Wilcoxon p = "
                      f"{_number(fold_delta['p_value'])}; pooled over {point_delta['n']} out-of-fold points the "
                      f"median absolute-error difference is {_number(point_delta['median'])} {self.unit}, p = "
                      f"{_number(point_delta['p_value'])}. These pooled p-values treat every fold and point as "
                      f"independent and are reported as descriptive only — the grouped test above is the one to "
                      f"quote. The physics arm won {fold_delta['wins']} of {fold_delta['n']} fold pairs on RMSE.",
                  ""]
        lines += [r"| model | seed | CV RMSE raw | CV RMSE physics | fold Δ | fold p | OOF \|err\| Δ | OOF p | test "
                  "RMSE raw | test RMSE physics | fit raw (s) | fit physics (s) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for run in self.runs:
            for model in run.models:
                if model.failure is not None or model.raw is None or model.physics is None:
                    lines.append(f"| {model.label} | {run.seed} | fit failed: {model.failure} | | | | | | | | | |")
                    continue
                lines.append(f"| {model.label} | {run.seed} | {_number(model.raw.pooled_rmse)} | "
                             f"{_number(model.physics.pooled_rmse)} | {_number(model.cv_fold_delta.median)} | "
                             f"{_number(model.cv_fold_delta.p_value)} | {_number(model.oof_pointwise.median)} | "
                             f"{_number(model.oof_pointwise.p_value)} | {_number(model.raw.test.rmse)} | "
                             f"{_number(model.physics.test.rmse)} | {_number(model.raw.fit_seconds)} | "
                             f"{_number(model.physics.fit_seconds)} |")
        duplicates = max((run.design_duplicates for run in self.runs), default=0)
        if duplicates:
            lines += ["", f"Heads-up on the test columns: up to {duplicates} test rows per seed sit on a design point "
                          f"that is also in the training pool — distinct rows, same point, which an integer input "
                          f"sampled onto few levels does. Both arms are inflated by exactly that much, so the "
                          f"differences above stand while the absolute test numbers are optimistic."]
        lines += ["", "#### Physical consistency of the predictions", "",
                  "Every constraint is asked of both arms by the same probe rows — the training designs — and scored "
                  "in the output's unit. *explained* is the subset of violations a model's own 95 % interval spans: a "
                  "model that says it is unsure where the physics is being broken is not the failure mode here.", "",
                  "| constraint | kind | probes | raw violations | raw explained | physics violations | physics "
                  "explained | worst residual raw | worst residual physics |", "| --- | --- | --- | --- | --- | --- "
                  "| --- | --- | --- |"]
        for row in _constraint_summary(self):
            lines.append(f"| {row['name']} | {row['kind']} | {row['probes']} | {row['raw_violations']} | "
                         f"{row['raw_explained']} | {row['physics_violations']} | {row['physics_explained']} | "
                         f"{_number(row['raw_worst'])} | {_number(row['physics_worst'])} |")
        lines += ["", "What each constraint claims, and where that claim comes from:", "",
                  "| constraint | kind | statement | provenance | tolerance |", "| --- | --- | --- | --- | --- |"]
        for spec in self.document["constraints"]:
            lines.append(f"| {spec['name']} | {spec['kind']} | {spec['statement']} | {spec['provenance']} | "
                         f"{spec['tolerance_absolute']:g} absolute + {spec['tolerance_relative']:g} relative |")
        lines += ["", f"Across the study: the raw arm violated "
                      f"{aggregate['constraint_violations'][RAW_ARM]} of "
                      f"{aggregate['constraint_probes'][RAW_ARM]} probes "
                      f"({aggregate['unexplained_violations'][RAW_ARM]} not covered by its own interval), the physics "
                      f"arm {aggregate['constraint_violations'][PHYSICS_ARM]} of "
                      f"{aggregate['constraint_probes'][PHYSICS_ARM]} "
                      f"({aggregate['unexplained_violations'][PHYSICS_ARM]} unexplained).", ""]
        if aggregate["fit_failures"]:
            lines += ["Models that could not be fitted, recorded rather than hidden:", ""]
            lines += [f"- {failure}" for failure in aggregate["fit_failures"]]
        return "\n".join(lines) + "\n"


def _constraint_summary(study: FeatureStudy) -> list[dict]:
    """Each constraint's verdict summed over every model, seed and arm, in registration order."""
    totals: dict[str, dict[str, Any]] = {}
    for spec in study.document["constraints"]:
        totals[spec["name"]] = {"name": spec["name"], "kind": spec["kind"], "probe_runs": 0, "probes": 0,
                                RAW_ARM: {"violations": 0, "explained": 0, "worst": 0.0},
                                PHYSICS_ARM: {"violations": 0, "explained": 0, "worst": 0.0}}
    for run in study.runs:
        for model in run.models:
            for arm, result in ((RAW_ARM, model.raw), (PHYSICS_ARM, model.physics)):
                if result is None:
                    continue
                for check in result.constraint_checks:
                    row = totals[check.name]
                    row["probe_runs"] += 1
                    row["probes"] += check.probes
                    row[arm]["violations"] += check.violations
                    row[arm]["explained"] += check.explained
                    row[arm]["worst"] = max(row[arm]["worst"], check.worst_residual)
    return [{"name": row["name"], "kind": row["kind"], "probes": row["probes"],
             "raw_violations": row[RAW_ARM]["violations"], "raw_explained": row[RAW_ARM]["explained"],
             "raw_worst": row[RAW_ARM]["worst"],
             "physics_violations": row[PHYSICS_ARM]["violations"], "physics_explained": row[PHYSICS_ARM]["explained"],
             "physics_worst": row[PHYSICS_ARM]["worst"]}
            for row in totals.values()]


@dataclass(frozen=True)
class _Arm:
    """One arm of the comparison: what the models fit, and how a raw design row gets an answer in output units."""

    label: str
    dataset: SurrogateDataset
    predict: Callable[[FittedSurrogate, np.ndarray], Prediction]


def _raw_arm(train: SurrogateDataset) -> _Arm:
    """The arm fitted in the contract's own inputs: no features, no transform, predictions as they come."""
    return _Arm(label=RAW_ARM, dataset=train, predict=lambda fitted, rows: fitted.predict_si(rows))


def _physics_arm(features: PhysicsFeatureSet, train: SurrogateDataset, physics_train: SurrogateDataset) -> _Arm:
    """The arm fitted in feature coordinates, with the response transform inverted on the way out."""
    names = train.window.names

    def predict(fitted: FittedSurrogate, rows: np.ndarray) -> Prediction:
        return features.invert_prediction(rows, fitted.predict_si(features.design_matrix(rows, names)), names)

    return _Arm(label=PHYSICS_ARM, dataset=physics_train, predict=predict)


def _score_arm(arm: _Arm, model: Surrogate, folds: int, seed: int, raw_x: np.ndarray, raw_y: np.ndarray,
               train_positions: np.ndarray, test_positions: np.ndarray, window: DesignWindow,
               constraints: Sequence[PhysicalConstraint] | None) -> ArmResult:
    """Cross-validate one arm in the shared folds, then fit the pool, score the test set, and probe the physics.

    The fold loop is ``cross_validate``'s, with two changes and both are the
    point of this module: the predictions are obtained through the arm, so the
    physics arm's target is inverted back to output units before it is scored, and
    the errors per point are kept for the paired statistic.
    """
    mean = np.full(train_positions.size, np.nan)
    std: np.ndarray | None = np.full(train_positions.size, np.nan)
    fold_rmse: list[float] = []
    fold_mae: list[float] = []
    seconds = 0.0
    for block in _fold_blocks(train_positions.size, folds, seed):
        keep = np.setdiff1d(np.arange(train_positions.size), block)
        held = raw_x[train_positions[block]]
        truth = raw_y[train_positions[block]]
        started = time.perf_counter()
        fitted = model.fit(arm.dataset.subset(keep))
        guess = arm.predict(fitted, held)
        seconds += time.perf_counter() - started
        fold = regression_metrics(truth, guess.mean)
        fold_rmse.append(fold.rmse)
        fold_mae.append(fold.mae)
        mean[block] = guess.mean
        if std is not None:
            if guess.std is None:
                std = None
            else:
                std[block] = guess.std
    trained = raw_y[train_positions]
    pool = regression_metrics(trained, mean)
    oof = None if std is None else calibrate(trained, Prediction(mean=mean, std=std))
    started = time.perf_counter()
    full = model.fit(arm.dataset)
    held_out = raw_x[test_positions]
    guess = arm.predict(full, held_out)
    seconds += time.perf_counter() - started
    checks = () if constraints is None else check_constraints(
        constraints, window, raw_x[train_positions], lambda rows: arm.predict(full, rows), list(window.names))
    result = ArmResult(label=arm.label, fold_rmse=tuple(fold_rmse), fold_mae=tuple(fold_mae),
                       pooled_rmse=pool.rmse, pooled_mae=pool.mae, pooled_r2=pool.r2, oof_calibration=oof,
                       test=regression_metrics(raw_y[test_positions], guess.mean),
                       test_calibration=calibrate(raw_y[test_positions], guess), constraint_checks=checks,
                       hyperparameters=dict(full.hyperparameters()), fit_seconds=float(seconds),
                       oof_error=mean - trained)
    return result


def _compare_model(model: Surrogate, raw_arm: _Arm, physics_arm: _Arm, features: PhysicsFeatureSet, folds: int,
                   seed: int, raw_x: np.ndarray, raw_y: np.ndarray, train_positions: np.ndarray,
                   test_positions: np.ndarray, window: DesignWindow) -> PairedModel:
    """Both arms for one model, with the paired statistics between them."""
    try:
        raw = _score_arm(raw_arm, model, folds, seed, raw_x, raw_y, train_positions, test_positions, window,
                         features.constraints)
        physics = _score_arm(physics_arm, model, folds, seed, raw_x, raw_y, train_positions, test_positions, window,
                             features.constraints)
    except (SurrogateError, PhysicsFeatureError) as error:
        return PairedModel(name=model.label, label=model.label, raw=None, physics=None, cv_fold_delta=None,
                           oof_pointwise=None, test_delta=None, test_ratio=None,
                           train_indices=tuple(int(index) for index in train_positions),
                           test_indices=tuple(int(index) for index in test_positions), failure=str(error))
    return PairedModel(
        name=model.label, label=model.label, raw=raw, physics=physics,
        cv_fold_delta=PairedSample.of("cross-validated RMSE per fold",
                                      [delta - fold for delta, fold in zip(physics.fold_rmse, raw.fold_rmse)]),
        oof_pointwise=PairedSample.of("out-of-fold absolute error",
                                      np.abs(physics.oof_error) - np.abs(raw.oof_error)),
        test_delta=physics.test.rmse - raw.test.rmse,
        test_ratio=(physics.test.rmse / raw.test.rmse) if raw.test.rmse > 0.0 else None,
        train_indices=tuple(int(index) for index in train_positions),
        test_indices=tuple(int(index) for index in test_positions))


def _design_duplicates(train: SurrogateDataset, test: SurrogateDataset) -> int:
    """Test rows sitting on a design point that is also in the training pool."""
    trained = {tuple(np.round(row, 12)) for row in train.x_si}
    return int(sum(tuple(np.round(row, 12)) in trained for row in test.x_si))


def feature_study(experiment: ExperimentCase, models: Sequence[Surrogate] | None = None, n: int = 40,
                  test_fraction: float = 0.25, folds: int = 5, seeds: Sequence[int] = (0,),
                  fidelity: str | None = None) -> FeatureStudy:
    """Measure one case's registered physics features against its raw inputs, seed by seed.

    The case needs a registered feature set, and the design window is the set's
    own: a feature argued over a 25 % box around the canonical point is not argued
    over some other box, so the fraction is read from the registration instead of
    being passed in. ``models`` defaults to :func:`~orbitopt.science.surrogates.study.default_models`,
    and both arms see the same roster, the same sample and the same folds.

    A model that cannot be fitted does not fail the study: the failure is recorded
    on its row, because the reason a metamodel cannot learn a case in one
    coordinate system and can in another is itself the result.
    """
    started = time.perf_counter()
    features = feature_set(experiment.contract.model_id)
    roster = tuple(default_models() if models is None else models)
    if not roster:
        raise PhysicsFeatureError("a feature study needs at least one model")
    if not 0.0 < test_fraction < 1.0:
        raise PhysicsFeatureError(f"test fraction must be in (0, 1), got {test_fraction!r}")
    if folds < 2:
        raise PhysicsFeatureError(f"a paired study needs at least 2 folds, got {folds}")
    if folds > int(round(n * (1.0 - test_fraction))):
        raise PhysicsFeatureError(f"{folds} folds need at least {folds} training rows, and a test fraction of "
                                  f"{test_fraction} leaves {int(round(n * (1.0 - test_fraction)))} of {n}")
    if not seeds:
        raise PhysicsFeatureError("a paired study needs at least one seed")
    window = design_window(experiment, features.window_fraction)
    document = features.document()
    runs: list[FeatureRun] = []
    for seed in seeds:
        seed_started = time.perf_counter()
        dataset = sample_design(experiment, window, n, seed=int(seed), fidelity=fidelity, output=features.output)
        train, test = split_dataset(dataset, test_fraction, seed=int(seed))
        physics_train = featurize(features, train)
        if train.indices != physics_train.indices:
            raise PhysicsFeatureError("the physics arm is not the same rows as the raw arm, so it cannot be paired")
        raw_x, raw_y = dataset.x_si, dataset.y
        train_positions = np.asarray(train.indices, dtype=int)
        test_positions = np.asarray(test.indices, dtype=int)
        raw_arm = _raw_arm(train)
        arm = _physics_arm(features, train, physics_train)
        compared = tuple(_compare_model(model, raw_arm, arm, features, folds, int(seed), raw_x, raw_y,
                                        train_positions, test_positions, window) for model in roster)
        runs.append(FeatureRun(seed=int(seed), dataset=dataset, train_indices=train.indices,
                               test_indices=test.indices, models=compared,
                               design_duplicates=_design_duplicates(train, test),
                               wall_time_s=time.perf_counter() - seed_started))
    return FeatureStudy(model_id=features.model_id, title=experiment.contract.title,
                        fidelity=runs[0].dataset.source.fidelity, output=features.output,
                        unit=experiment.contract.field(features.output).unit, window=window,
                        window_fraction=features.window_fraction, source=runs[0].dataset.source, document=document,
                        folds=int(folds), test_fraction=float(test_fraction), runs=tuple(runs),
                        wall_time_s=time.perf_counter() - started)


def _jsonable(data: Any) -> Any:
    """Plain JSON types: tuples to lists, numpy scalars to floats, non-finite floats to ``None``."""
    if isinstance(data, Mapping):
        return {str(key): _jsonable(value) for key, value in data.items()}
    if isinstance(data, (tuple, list, np.ndarray)):
        return [_jsonable(value) for value in (data.tolist() if isinstance(data, np.ndarray) else data)]
    if isinstance(data, bool):
        return data
    if isinstance(data, (np.floating, float)):
        value = float(data)
        return value if math.isfinite(value) else None
    if isinstance(data, np.integer):
        return int(data)
    return data


def _number(value: float | None) -> str:
    """A float for a report table: enough significant digits, no false precision."""
    if value is None or not math.isfinite(value):
        return "—"
    if value == 0.0:
        return "0"
    magnitude = abs(value)
    if 1e-3 <= magnitude < 1e4:
        return f"{value:.4g}"
    return f"{value:.3e}"
