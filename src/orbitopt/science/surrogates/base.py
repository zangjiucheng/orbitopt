"""The surrogate interface, its registry, and the scoring every model shares (E15-03).

One shape for every metamodel: a frozen dataclass of hyperparameters that
implements :class:`Surrogate` (a ``label`` and ``fit``), a fitted model that
implements :class:`FittedSurrogate` (``predict`` / ``predict_si`` in design and
SI coordinates), and module-level scoring that no model reimplements —
:class:`Metrics`, :class:`Calibration`, :func:`cross_validate`.

Two decisions worth stating. Cross-validation lives here rather than on each
model because the fold logic must be identical for a fair comparison; a model
that could pick its own folds could quietly pick easier ones. And uncertainty
is part of the interface, not an extra: :class:`Prediction` carries a
predictive standard deviation alongside the mean, and a model that cannot
provide one says so with ``std=None``, which the calibration metrics then
report as *not measured* instead of inventing a number.

The registry is a name-to-factory mapping, populated when this subpackage is
imported; :func:`register_surrogate` is the extension point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Protocol, Sequence, runtime_checkable

import numpy as np
from scipy.stats import norm

from ..errors import SurrogateError, UnknownSurrogateError

if TYPE_CHECKING:
    from .design import SurrogateDataset

CALIBRATION_LEVELS = (0.68, 0.95)
"""The nominal interval levels, in probability, whose empirical coverage gets reported."""

SURROGATES: dict[str, Callable[..., "Surrogate"]] = {}
"""surrogate name -> factory taking hyperparameters, populated by ``register_surrogate``."""


@dataclass(frozen=True)
class Prediction:
    """A fitted surrogate's answer at each design point: mean, and the standard deviation beside it.

    ``mean`` and ``std`` are 1-D float arrays of equal length; ``std`` is the
    *predictive* standard deviation (what the model says a fresh observation at
    that point would scatter by) and ``None`` when the model makes no such
    claim. ``latent_std`` is the response-surface standard deviation without
    observation noise, where the model distinguishes them (a Gaussian process
    does; a regression on fitted coefficients does not).
    """

    mean: np.ndarray
    std: np.ndarray | None = None
    latent_std: np.ndarray | None = None

    def __post_init__(self):
        mean = np.asarray(self.mean, dtype=float)
        if mean.ndim == 0:
            mean = mean.reshape(1)
        object.__setattr__(self, "mean", mean)
        for attr in ("std", "latent_std"):
            value = getattr(self, attr)
            if value is None:
                continue
            value = np.asarray(value, dtype=float)
            if value.ndim == 0:
                value = value.reshape(1)
            if value.shape != mean.shape:
                raise SurrogateError(f"Prediction.{attr} has {value.shape}, not the mean's {mean.shape}")
            if not np.all(np.isfinite(value)):
                raise SurrogateError(f"Prediction.{attr} is not finite")
            if np.any(value < 0.0):
                raise SurrogateError(f"Prediction.{attr} is negative")
            object.__setattr__(self, attr, value)
        if not np.all(np.isfinite(self.mean)):
            raise SurrogateError("Prediction.mean is not finite")

    def interval(self, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
        """``(lower, upper)`` normal interval at ``level``; ``SurrogateError`` when the model has no ``std``."""
        if not 0.0 < level < 1.0:
            raise SurrogateError(f"interval level must be in (0, 1), got {level!r}")
        if self.std is None:
            raise SurrogateError("this prediction carries no uncertainty, so it has no interval")
        z = float(norm.ppf(0.5 + level / 2.0))
        return self.mean - z * self.std, self.mean + z * self.std


def mean_variance_slack(mean_latent_variance: float) -> float:
    """How far a posterior mean variance may sit above the mean point variance before it is an error."""
    return 1e-9 * max(1.0, mean_latent_variance)


@dataclass(frozen=True)
class PosteriorMeanVariance:
    """The posterior variance of the sample mean ``(1/n) sum f(x_i)``, from the full posterior covariance.

    A fitted surrogate that distinguishes its response-surface uncertainty from
    independent observation noise can answer what the posterior says about the
    mean at a fixed set of evaluation nodes — not just the per-point spread.
    ``variance`` is ``(1/n^2) 1' K_post 1`` in the output's units: the
    epistemic variance of that mean, correlated across nodes included.
    ``mean_latent_variance`` is ``trace(K_post) / n``, the average per-point
    latent variance; their ratio times ``n`` is ``correlation_amplification``,
    how much the node correlations inflate the mean's uncertainty past the
    naive diagonal-over-n rule. ``method`` says how the sum was computed
    (``exact-blocked``, or ``subsampled-rows`` for a large node set), and
    ``estimator_standard_error`` accompanies the variance only when the sum
    was estimated from subsampled rows.
    """

    n: int
    variance: float
    mean_latent_variance: float
    method: str
    block_rows: int
    subsample_rows: int | None
    estimator_standard_error: float | None

    def __post_init__(self):
        if self.n < 1:
            raise SurrogateError(f"a posterior mean variance needs at least one node, got {self.n}")
        if not math.isfinite(self.variance) or self.variance < 0.0:
            raise SurrogateError("the posterior variance of a mean is finite and non-negative")
        if not math.isfinite(self.mean_latent_variance) or self.mean_latent_variance < 0.0:
            raise SurrogateError("the mean latent variance is finite and non-negative")
        if self.variance > self.mean_latent_variance + mean_variance_slack(self.mean_latent_variance):
            raise SurrogateError("the variance of the mean cannot exceed the mean of the point variances")
        if (self.method == "subsampled-rows") != (self.subsample_rows is not None):
            raise SurrogateError("only a subsampled row sum reports how many rows it read")
        if self.estimator_standard_error is not None and (not math.isfinite(self.estimator_standard_error)
                                                          or self.estimator_standard_error < 0.0):
            raise SurrogateError("an estimator standard error is finite and non-negative")
        if self.method == "subsampled-rows" and self.estimator_standard_error is None:
            raise SurrogateError("a subsampled covariance sum must report its estimator standard error")

    @property
    def diagonal_mean_variance(self) -> float:
        """``mean_latent_variance / n``: the variance of the mean if nodes were independent."""
        return self.mean_latent_variance / self.n

    @property
    def correlation_amplification(self) -> float:
        """``variance / diagonal_mean_variance``: 1.0 for independent nodes, up to ``n`` when fully coupled."""
        diagonal = self.diagonal_mean_variance
        if diagonal <= 0.0:
            return 1.0 if self.variance <= 0.0 else float("inf")
        return self.variance / diagonal

    def to_dict(self) -> dict:
        amplification = self.correlation_amplification
        return {"n": self.n, "variance": self.variance, "mean_latent_variance": self.mean_latent_variance,
                "method": self.method, "block_rows": self.block_rows, "subsample_rows": self.subsample_rows,
                "estimator_standard_error": self.estimator_standard_error,
                "diagonal_mean_variance": self.diagonal_mean_variance,
                "correlation_amplification": amplification if math.isfinite(amplification) else None}


@runtime_checkable
class SupportsPosteriorCovariance(Protocol):
    """A fitted surrogate that can report the posterior covariance of its surface at given nodes.

    A Gaussian process can: its errors across nodes are correlated by the
    kernel, so the variance of a quadrature or Monte Carlo mean over the
    nodes is not the sum of the point variances divided by ``n``. A model
    without this method is scored with the diagonal rule, explicitly flagged.
    """

    def posterior_mean_variance_si(self, inputs_si: np.ndarray) -> PosteriorMeanVariance:
        """``PosteriorMeanVariance`` of the mean of ``f`` over the SI rows."""
        ...


@runtime_checkable
class FittedSurrogate(Protocol):
    """What ``Surrogate.fit`` returns: a model that predicts mean and uncertainty."""

    def predict(self, design: np.ndarray) -> Prediction:
        """Predict at rows of ``design``, each a point of the unit design cube."""
        ...

    def predict_si(self, inputs_si: np.ndarray) -> Prediction:
        """Predict at rows of ``inputs_si``, each the contract's inputs in SI."""
        ...

    def hyperparameters(self) -> dict[str, Any]:
        """What the model actually used, after fitting: fitted length scales, active terms, residual scale."""
        ...


@runtime_checkable
class Surrogate(Protocol):
    """A surrogate model: hyperparameters in, a fitted model out."""

    @property
    def label(self) -> str:
        """The model and its hyperparameters, for report tables."""
        ...

    def fit(self, dataset: "SurrogateDataset") -> FittedSurrogate:
        """Learn the response surface from ``dataset``; ``SurrogateFitError`` when it cannot be learned."""
        ...


def register_surrogate(cls: type | None = None, *, name: str | None = None) -> Callable[[type], type] | type:
    """Class decorator that puts a :class:`Surrogate` implementation in the registry.

    The class registers under ``name``, or under its own ``surrogate_name``
    class attribute when no name is given, and is constructed by keyword from
    whatever :func:`surrogate` receives.
    """
    def decorate(target: type) -> type:
        key = name if name is not None else getattr(target, "surrogate_name", None)
        if not isinstance(key, str) or not key:
            raise SurrogateError(f"{target.__name__} declares no surrogate_name and no name was given")
        if key in SURROGATES:
            raise SurrogateError(f"surrogate {key!r} is already registered")
        SURROGATES[key] = target
        return target
    return decorate(cls) if cls is not None else decorate


def surrogate(name: str, **hyperparameters: Any) -> Surrogate:
    """Build a registered surrogate by name; ``UnknownSurrogateError`` when no such model exists."""
    factory = SURROGATES.get(name)
    if factory is None:
        raise UnknownSurrogateError(f"no surrogate model registered as {name!r}; registered: "
                                    f"{', '.join(sorted(SURROGATES)) or '(none)'}")
    return factory(**hyperparameters)


def list_surrogates() -> tuple[str, ...]:
    """Every registered surrogate name, sorted."""
    return tuple(sorted(SURROGATES))


@dataclass(frozen=True)
class Metrics:
    """Point-accuracy of one set of predictions: RMSE, MAE, R^2 and RMSE against the spread of the truth."""

    n: int
    rmse: float
    mae: float
    r2: float | None

    def to_dict(self) -> dict:
        return {"n": self.n, "rmse": self.rmse, "mae": self.mae, "r2": self.r2}


def regression_metrics(y: Sequence[float] | np.ndarray, yhat: Sequence[float] | np.ndarray) -> Metrics:
    """``Metrics`` of ``yhat`` against ``y``.

    ``r2`` takes the mean of ``y`` as its baseline, so it compares across
    cases; it is ``None`` when ``y`` is constant and no baseline exists.
    """
    truth = np.asarray(y, dtype=float).reshape(-1)
    guess = np.asarray(yhat, dtype=float).reshape(-1)
    if truth.shape != guess.shape:
        raise SurrogateError(f"metrics need equally long truth and prediction, got {truth.shape} and "
                             f"{guess.shape}")
    if truth.size == 0:
        raise SurrogateError("metrics of an empty set are undefined")
    error = guess - truth
    ss_res = float(np.sum(error * error))
    centre = float(np.mean(truth))
    ss_tot = float(np.sum((truth - centre) ** 2))
    rmse = float(np.sqrt(ss_res / truth.size))
    return Metrics(n=int(truth.size), rmse=rmse, mae=float(np.mean(np.abs(error))),
                   r2=(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None)


@dataclass(frozen=True)
class Calibration:
    """How often a model's own intervals caught the truth, at each level it was asked about.

    ``empirical`` is aligned with ``levels``; ``z_mean`` and ``z_std`` are the
    mean and standard deviation of the standardized residuals ``(truth - mean)
    / std``, whose ideal values are 0 and 1: coverage alone can hide a model
    that is biased but wildly over-dispersed. ``mean_width`` is the average
    interval width at the highest level, the price of the coverage.
    """

    n: int
    levels: tuple[float, ...]
    empirical: tuple[float, ...]
    z_mean: float
    z_std: float
    mean_width: float | None

    def coverage(self, level: float) -> float:
        """The empirical coverage recorded at ``level``; ``KeyError`` when it was not asked for."""
        for want, got in zip(self.levels, self.empirical):
            if abs(want - level) < 1e-12:
                return got
        raise KeyError(f"coverage at level {level} was not measured (levels: {self.levels})")

    def to_dict(self) -> dict:
        return {"n": self.n, "coverage": {"{:.2f}".format(level): value for level, value in
                                          zip(self.levels, self.empirical)},
                "z_mean": self.z_mean, "z_std": self.z_std, "mean_width": self.mean_width}


def calibrate(truth: Sequence[float] | np.ndarray, prediction: Prediction,
              levels: Sequence[float] = CALIBRATION_LEVELS) -> Calibration | None:
    """``Calibration`` of ``prediction`` against ``truth``; ``None`` when the model claims no uncertainty.

    A point is covered when the truth falls inside the prediction's normal
    interval at that level. ``levels`` must lie strictly inside ``(0, 1)``.
    """
    if not levels:
        raise SurrogateError("calibration needs at least one interval level")
    for level in levels:
        if not 0.0 < level < 1.0:
            raise SurrogateError(f"calibration level must be in (0, 1), got {level!r}")
    if prediction.std is None:
        return None
    truth = np.asarray(truth, dtype=float).reshape(-1)
    if truth.shape != prediction.mean.shape:
        raise SurrogateError(f"calibration needs equally long truth and prediction, got {truth.shape} and "
                             f"{prediction.mean.shape}")
    z = (truth - prediction.mean) / np.where(prediction.std > 0.0, prediction.std, np.inf)
    width = 2.0 * float(norm.ppf(0.5 + max(levels) / 2.0)) * float(np.mean(prediction.std))
    return Calibration(n=int(truth.size), levels=tuple(float(level) for level in levels),
                       empirical=tuple(float(np.mean(np.abs(z) <= float(norm.ppf(0.5 + level / 2.0))))
                                       for level in levels),
                       z_mean=float(np.mean(z)), z_std=float(np.std(z)), mean_width=width)


@dataclass(frozen=True)
class FoldResult:
    """One cross-validation fold: its sizes and its held-out accuracy."""

    fold: int
    n_train: int
    n_test: int
    rmse: float
    mae: float

    def to_dict(self) -> dict:
        return {"fold": self.fold, "n_train": self.n_train, "n_test": self.n_test, "rmse": self.rmse,
                "mae": self.mae}


@dataclass(frozen=True)
class CrossValidation:
    """k-fold cross-validation of one surrogate on one dataset.

    ``pooled`` and ``oof`` are measured on the out-of-fold predictions: each
    point is scored once, by the model that never saw it, which is the honest
    estimate of what this model would do on the independent test set.
    """

    label: str
    folds: int
    seed: int
    results: tuple[FoldResult, ...]
    pooled: Metrics
    oof: Calibration | None

    def to_dict(self) -> dict:
        return {"label": self.label, "folds": self.folds, "seed": self.seed,
                "results": [fold.to_dict() for fold in self.results], "pooled": self.pooled.to_dict(),
                "oof_calibration": None if self.oof is None else self.oof.to_dict()}


def cross_validate(model: Surrogate, dataset: "SurrogateDataset", folds: int = 5, seed: int = 0,
                   levels: Sequence[float] = CALIBRATION_LEVELS) -> CrossValidation:
    """Hold every point out once: fit on ``folds - 1`` blocks, predict the block left out, pool the result.

    The block assignment is a seeded permutation split into near-equal blocks,
    so the same ``seed`` reproduces the folds exactly and a different one does
    not. ``SurrogateError`` when ``folds`` cannot cut ``dataset`` into blocks
    that both train and test.
    """
    if folds < 2:
        raise SurrogateError(f"cross-validation needs at least 2 folds, got {folds}")
    if folds > dataset.n:
        raise SurrogateError(f"cannot give {dataset.n} points {folds} folds with held-out points in each")
    order = np.random.default_rng(seed).permutation(dataset.n)
    blocks = np.array_split(order, int(folds))
    mean = np.full(dataset.n, np.nan)
    std: np.ndarray | None = np.full(dataset.n, np.nan)
    rows: list[FoldResult] = []
    for index, block in enumerate(blocks):
        block = np.asarray(block, dtype=int)
        hold_out = set(int(i) for i in block)
        keep = np.array([i for i in range(dataset.n) if i not in hold_out], dtype=int)
        fitted = model.fit(dataset.subset(keep))
        guess = fitted.predict(dataset.design[block])
        fold_metrics = regression_metrics(dataset.y[block], guess.mean)
        rows.append(FoldResult(fold=index, n_train=int(keep.size), n_test=int(block.size),
                               rmse=fold_metrics.rmse, mae=fold_metrics.mae))
        mean[block] = guess.mean
        if std is not None:
            if guess.std is None:
                std = None
            else:
                std[block] = guess.std
    pooled = regression_metrics(dataset.y, mean)
    oof = None if std is None else calibrate(dataset.y, Prediction(mean=mean, std=std), levels)
    return CrossValidation(label=model.label, folds=int(folds), seed=int(seed), results=tuple(rows),
                           pooled=pooled, oof=oof)
