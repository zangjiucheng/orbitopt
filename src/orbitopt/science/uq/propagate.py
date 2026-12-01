"""Monte Carlo propagation of input uncertainty, direct and surrogate-accelerated (E15-07).

Two estimators of the same question — what does the output distribution look
like when the inputs are uncertain — that agree or fail to agree in the open:

* :func:`propagate_direct` spends real evaluations of the model: draw ``n``
  i.i.d. rows, evaluate, and the empirical mean, variance and quantiles *are*
  the estimate, with a standard error that says how much the finite sample cost;
* :func:`propagate_surrogate_accelerated` spends model evaluations instead on
  fitting a metamodel once, then evaluates the metamodel at the sample: free
  per row, but its answer carries the metamodel's own error on top of the
  Monte Carlo noise.

The split report is the point of the second one. By the law of total variance
the output variance decomposes as ``Var(E[Y|X]) + E[Var(Y|X])``: the first
term is the **input (parameter) variance** — spread the uncertainty in ``X``
produces even with a perfect model — and the second is the **surrogate
variance** — what the metamodel itself does not know about the surface at each
drawn point, taken from its predictive standard deviation. The two are reported
separately, never merged into one number without the parts beside it, because
they shrink under different actions: more evaluations of the true model shrink
the Monte Carlo error, retraining or refining the metamodel shrinks the
surrogate term, and only a narrower specification shrinks the parameter term.

Confidence intervals are normal-approximation on the sample mean, but the
standard error is not one formula for every metamodel. When the fitted model
can report its posterior covariance across the evaluation nodes — a Gaussian
process can, and says so by implementing ``posterior_mean_variance_si`` — the
epistemic part of the mean's variance is the full quadratic form
``(1/n^2) 1' K_post 1``, not ``E[s^2] / n``: posterior errors at nearby nodes
are correlated, so the epistemic uncertainty of the mean decays far slower than
one-over-n and stops decaying at all once the nodes densely cover the region
the metamodel knows. The split therefore carries two standard-error pieces —
``mc_mean_variance``, the Monte Carlo integration error (the old total divided
by ``n``, minus the posterior diagonal the other term now owns), and
``epistemic_mean_variance``, the posterior covariance term — and a model that
cannot supply the covariance keeps the old diagonal rule, visibly flagged. The
normal-approximation is the central limit theorem working the sample mean, and
the seeded percentile bootstrap for the variance, whose sampling distribution
is skewed whenever the output's is.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.stats import norm

from ..errors import ScienceError
from ..registry import ExperimentCase
from ..surrogates.base import CALIBRATION_LEVELS, PosteriorMeanVariance, Prediction
from .distributions import InputUncertainty, conform_rows, sample_rows

QUANTILE_LEVELS = (0.05, 0.50, 0.95)
"""The output quantiles a direct propagation reports: a 90% central band and its median."""

DEFAULT_BOOTSTRAP = 400
"""Percentile-bootstrap resamples for the variance interval."""


def _normal_mean_interval(mean: float, standard_error: float, level: float) -> tuple[float, float]:
    z = float(norm.ppf(0.5 + level / 2.0))
    return mean - z * standard_error, mean + z * standard_error


def _bootstrap_variance_interval(values: np.ndarray, level: float, resamples: int, seed: int) -> tuple[
        float, float] | None:
    """Percentile bootstrap for the variance; ``None`` when one row cannot resample anything."""
    if resamples < 2 or values.size < 2:
        return None
    rng = np.random.default_rng(int(seed))
    n = values.size
    means = rng.integers(0, n, size=(int(resamples), n))
    sample = values[means]
    variances = sample.var(axis=1, ddof=1)
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(variances, (alpha, 1.0 - alpha))
    return float(lo), float(hi)


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ScienceError(f"interval level must be in (0, 1), got {level!r}")


@dataclass(frozen=True)
class MonteCarloEstimate:
    """One direct Monte Carlo propagation: the sample's mean, variance, quantiles and their intervals.

    Everything is in the output's declared unit; ``variance_ci`` is the
    bootstrap interval at the highest reported level. ``wall_time_s`` and
    ``evaluations`` make the cost of the answer a number beside it, as every
    E15 record does.
    """

    n: int
    seed: int
    mean: float
    variance: float
    standard_error: float
    mean_ci: tuple[float, float]
    variance_ci: tuple[float, float] | None
    quantiles: tuple[float, ...]
    quantile_levels: tuple[float, ...]
    evaluations: int
    wall_time_s: float

    def __post_init__(self):
        if self.n < 2:
            raise ScienceError(f"a Monte Carlo estimate needs at least 2 rows, got {self.n}")
        if not math.isfinite(self.mean) or not math.isfinite(self.variance) or self.variance < 0.0:
            raise ScienceError("a Monte Carlo estimate must have a finite mean and a finite non-negative variance")

    def to_dict(self) -> dict:
        return {"n": self.n, "seed": self.seed, "mean": self.mean, "variance": self.variance,
                "standard_error": self.standard_error,
                "mean_ci": [self.mean_ci[0], self.mean_ci[1]] if self.mean_ci else None,
                "variance_ci": list(self.variance_ci) if self.variance_ci else None,
                "quantiles": dict(zip(self.quantile_levels, self.quantiles)),
                "evaluations": self.evaluations, "wall_time_s": self.wall_time_s}


@dataclass(frozen=True)
class SurrogateVarianceSplit:
    """Total output variance split into the parameter term and the surrogate term, with the mean's own parts.

    ``parameter_variance`` is ``Var(m(x))`` over the drawn inputs — the spread
    an exact model would still show. ``surrogate_variance`` is the mean
    squared predictive standard deviation — the metamodel's own uncertainty
    about the surface, averaged over the sample. ``total_variance`` is their
    sum (the law of total variance, with the two terms estimated on the same
    rows), so ``surrogate_share`` is how much of the reported spread is really
    the metamodel's ignorance rather than the physics.

    The mean's standard error then depends on whether the metamodel can say how
    its errors correlate across the nodes. ``posterior`` is the fitted model's
    ``(1/n^2) 1' K_post 1`` when it can: ``epistemic_mean_variance`` is that,
    ``mc_mean_variance`` the sampling error that remains (the total spread less
    the posterior's own diagonal, over ``n``), and ``standard_error`` the root
    of their sum. Without a posterior covariance every surrogate error is
    treated as independent and the split reduces to the total over ``n``,
    exactly as before the covariance existed.
    """

    n: int
    mean: float
    parameter_variance: float
    surrogate_variance: float
    mean_surrogate_std: float
    surrogate_share: float
    posterior: PosteriorMeanVariance | None = None

    @classmethod
    def from_prediction(cls, prediction: Prediction, posterior: PosteriorMeanVariance | None = None) -> \
            "SurrogateVarianceSplit":
        """The split of one ``predict_si`` answer, with the posterior mean variance beside it when known."""
        if prediction.std is None:
            raise ScienceError("the fitted model reports no predictive uncertainty, so its share of the variance "
                               "cannot be separated from the parameters'")
        parameter_variance = float(prediction.mean.var(ddof=1))
        surrogate_variance = float(np.mean(prediction.std ** 2))
        total = parameter_variance + surrogate_variance
        return cls(n=int(prediction.mean.shape[0]), mean=float(prediction.mean.mean()),
                   parameter_variance=parameter_variance, surrogate_variance=surrogate_variance,
                   mean_surrogate_std=float(prediction.std.mean()),
                   surrogate_share=surrogate_variance / total if total > 0.0 else 0.0, posterior=posterior)

    @property
    def total_variance(self) -> float:
        """``parameter_variance + surrogate_variance``."""
        return self.parameter_variance + self.surrogate_variance

    @property
    def epistemic_mean_variance(self) -> float | None:
        """The posterior covariance term of the mean's variance, or ``None`` if the model has no covariance."""
        return None if self.posterior is None else self.posterior.variance

    @property
    def mc_mean_variance(self) -> float:
        """Monte Carlo integration error of the mean: independent spread over ``n``, correlations excluded."""
        independent = self.total_variance if self.posterior is None else \
            max(self.total_variance - self.posterior.mean_latent_variance, 0.0)
        return independent / self.n

    @property
    def standard_error(self) -> float:
        """Standard error of the mean: Monte Carlo part plus the posterior covariance term (never below the old rule)."""
        return math.sqrt(self.mc_mean_variance + (0.0 if self.posterior is None else self.posterior.variance))

    def __post_init__(self):
        if self.n < 2:
            raise ScienceError(f"a surrogate propagation needs at least 2 rows, got {self.n}")
        if self.parameter_variance < 0.0 or self.surrogate_variance < 0.0:
            raise ScienceError("neither variance term may be negative")
        if self.posterior is not None and self.posterior.n != self.n:
            raise ScienceError(f"the posterior mean variance covers {self.posterior.n} nodes, "
                               f"the split was taken over {self.n}")

    def mean_interval(self, level: float = 0.95) -> tuple[float, float]:
        """Normal interval for the propagated mean, sized by the Monte Carlo and posterior-covariance parts."""
        _check_level(level)
        return _normal_mean_interval(self.mean, self.standard_error, level)

    def to_dict(self) -> dict:
        return {"n": self.n, "mean": self.mean, "parameter_variance": self.parameter_variance,
                "surrogate_variance": self.surrogate_variance, "total_variance": self.total_variance,
                "mean_surrogate_std": self.mean_surrogate_std, "surrogate_share": self.surrogate_share,
                "standard_error": self.standard_error, "mc_mean_variance": self.mc_mean_variance,
                "epistemic_mean_variance": self.epistemic_mean_variance,
                "posterior_covariance": None if self.posterior is None else self.posterior.to_dict(),
                "mean_ci_95": list(self.mean_interval(0.95))}


@dataclass(frozen=True)
class SurrogateEstimate:
    """A surrogate-accelerated propagation: the split variance and the metamodel's bias against a direct run.

    ``bias_vs_direct`` and its z-score are only as meaningful as the direct
    estimate they name: the study passes the large-sample direct propagation as
    the reference, and the score is the disagreement in units of the *direct*
    estimate's standard error — how wrong the surrogate is, measured against
    the uncertainty of the yardstick.
    """

    split: SurrogateVarianceSplit
    reference_mean: float | None
    reference_standard_error: float | None
    bias_vs_direct: float | None
    bias_in_reference_standard_errors: float | None
    surrogate_label: str
    design_points: int
    seed: int
    wall_time_s: float

    def mean_interval(self, level: float = 0.95) -> tuple[float, float]:
        """Normal interval for the propagated mean from the split's full spread."""
        return self.split.mean_interval(level)

    def to_dict(self) -> dict:
        return {"split": self.split.to_dict(), "reference_mean": self.reference_mean,
                "reference_standard_error": self.reference_standard_error,
                "bias_vs_direct": self.bias_vs_direct,
                "bias_in_reference_standard_errors": self.bias_in_reference_standard_errors,
                "surrogate_label": self.surrogate_label, "design_points": self.design_points, "seed": self.seed,
                "wall_time_s": self.wall_time_s}


def propagate_direct(experiment: ExperimentCase, uncertainty: InputUncertainty, n: int, seed: int = 0,
                     fidelity: str | None = None, output: str | None = None,
                     levels: Sequence[float] = CALIBRATION_LEVELS,
                     quantile_levels: Sequence[float] = QUANTILE_LEVELS,
                     bootstrap: int = DEFAULT_BOOTSTRAP) -> MonteCarloEstimate:
    """Evaluate the model at ``n`` i.i.d. uncertain inputs; the empirical distribution is the estimate.

    ``fidelity`` defaults to the lowest on the contract's ladder, ``output`` to
    its first output, ``levels`` gives the interval reported for the mean (the
    widest is kept), and ``bootstrap`` resamples are spent on the variance
    interval (0 for none). Rows are conformed to the contract first: integral
    inputs are rounded, and any row outside the contract's domain raises.
    """
    if n < 2:
        raise ScienceError(f"Monte Carlo propagation needs at least 2 evaluations, got {n}")
    for level in levels:
        _check_level(level)
    for level in quantile_levels:
        if not 0.0 < level < 1.0:
            raise ScienceError(f"quantile level must be in (0, 1), got {level!r}")
    model = experiment.contract
    if uncertainty.model_id != model.model_id:
        raise ScienceError(f"uncertainty is for {uncertainty.model_id}, the case is {model.model_id}")
    if fidelity is None:
        fidelity = model.fidelities[0]
    if fidelity not in model.fidelities:
        raise ScienceError(f"{model.model_id} declares no fidelity {fidelity!r}")
    if output is None:
        output = model.outputs[0].name
    if output not in {f.name for f in model.outputs}:
        raise ScienceError(f"{model.model_id} declares no output {output!r}")
    rows = conform_rows(sample_rows(uncertainty, int(n), int(seed)), experiment, list(uncertainty.names))
    values = np.empty(int(n))
    started = time.perf_counter()
    for row in range(int(n)):
        given = {name: float(rows[row, column]) for column, name in enumerate(uncertainty.names)}
        values[row] = float(experiment.evaluate(given, fidelity).outputs[output])
    wall = time.perf_counter() - started
    mean = float(values.mean())
    variance = float(values.var(ddof=1))
    standard_error = math.sqrt(variance / int(n))
    level = max(levels)
    quantile_levels = sorted(quantile_levels)
    return MonteCarloEstimate(
        n=int(n), seed=int(seed), mean=mean, variance=variance, standard_error=standard_error,
        mean_ci=_normal_mean_interval(mean, standard_error, level),
        variance_ci=_bootstrap_variance_interval(values, level, int(bootstrap), int(seed) + 1),
        quantiles=tuple(float(q) for q in np.quantile(values, quantile_levels)),
        quantile_levels=tuple(float(q) for q in quantile_levels), evaluations=int(n), wall_time_s=wall)


def posterior_mean_variance(fitted, rows_si: np.ndarray) -> PosteriorMeanVariance | None:
    """The fitted model's posterior variance of the mean over ``rows_si``, or ``None`` if it has no covariance.

    The one place that asks whether a metamodel can correlate its own errors
    across nodes: a model answering ``posterior_mean_variance_si`` (a Gaussian
    process) gets its epistemic mean uncertainty computed honestly, everything
    else falls back to the diagonal rule and is flagged as such downstream.
    """
    method = getattr(fitted, "posterior_mean_variance_si", None)
    if method is None:
        return None
    return method(np.atleast_2d(np.asarray(rows_si, dtype=float)))


def propagate_surrogate(fitted, uncertainty: InputUncertainty, n: int, seed: int = 0,
                        experiment: ExperimentCase | None = None,
                        reference: MonteCarloEstimate | None = None,
                        surrogate_label: str = "", design_points: int = 0) -> SurrogateEstimate:
    """Propagate the same uncertainty through a fitted metamodel; report the variance split, not one number.

    ``fitted`` is anything with ``predict_si(rows_si) -> Prediction(mean, std)``;
    the standard deviations are taken as the metamodel's predictive spread at
    each drawn input, so ``E[s^2]`` is its share of the output variance and
    ``Var(m(x))`` the parameters'. A model that also answers
    ``posterior_mean_variance_si`` contributes the correlated epistemic part of
    the mean's variance through the split's ``posterior`` record. When
    ``experiment`` is given, rows are conformed to the contract first (integral
    inputs rounded like a direct run); when ``reference`` is given, the
    metamodel's bias against that direct propagation is reported in units of the
    reference's standard error.
    """
    if n < 2:
        raise ScienceError(f"a surrogate propagation needs at least 2 rows, got {n}")
    rows = sample_rows(uncertainty, int(n), int(seed))
    if experiment is not None:
        rows = conform_rows(rows, experiment, list(uncertainty.names))
    started = time.perf_counter()
    prediction = fitted.predict_si(rows)
    posterior = posterior_mean_variance(fitted, rows)
    wall = time.perf_counter() - started
    if prediction.std is None:
        raise ScienceError("the fitted model reports no predictive uncertainty, so its share of the variance "
                           "cannot be separated from the parameters'")
    split = SurrogateVarianceSplit.from_prediction(prediction, posterior)
    mean = split.mean
    bias = None if reference is None else mean - reference.mean
    bias_z = None
    if reference is not None and reference.standard_error > 0.0:
        bias_z = bias / reference.standard_error
    return SurrogateEstimate(split=split, reference_mean=None if reference is None else reference.mean,
                             reference_standard_error=None if reference is None else reference.standard_error,
                             bias_vs_direct=bias, bias_in_reference_standard_errors=bias_z,
                             surrogate_label=surrogate_label, design_points=int(design_points), seed=int(seed),
                             wall_time_s=wall)
