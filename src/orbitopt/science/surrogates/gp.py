"""A Gaussian process surrogate fitted by marginal likelihood, from numpy and SciPy (E15-03).

The model is stationary with per-input (ARD) length scales, a constant mean, and
observation noise: ``y = f(x) + eps`` with ``f ~ GP(c, k)`` and ``eps ~ N(0,
sigma_n^2)``, on the window's unit cube. Two kernels are offered — ``rbf`` and
``matern32`` — and every hyperparameter (a length scale per input, the signal
standard deviation, the noise standard deviation) is either fitted or pinned by
the caller. Fitting maximizes the log marginal likelihood with the constant mean
profiled out, from a few deterministic restarts.

Nothing here comes from a Gaussian-process library: the covariance, its Cholesky
factorization and the marginal likelihood are written out, because what E15
wants from this model is the *uncertainty it reports*, and that number has to be
traceable to the arithmetic that produced it. The prediction carries both
standard deviations the posterior gives: the response surface's own, and the
predictive one that adds the fitted noise.

Cost is what a dense GP costs: one ``n x n`` factorization per likelihood
evaluation, so this is a surrogate for tens to a few hundred evaluations — the
regime E15 cares about, where each point of data was expensive.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from ..errors import SurrogateFitError
from .base import PosteriorMeanVariance, Prediction, mean_variance_slack, register_surrogate
from .design import DesignWindow, SurrogateDataset

KERNELS = ("rbf", "matern32")
"""The kernels :class:`GaussianProcess` implements: squared exponential, and Matern with nu = 3/2."""

POSTERIOR_BLOCK_ROWS = 2048
"""Rows of node pairs the posterior-mean covariance sum accumulates at a time: bounds memory, not the value."""

POSTERIOR_EXACT_MAX = 16384
"""Node counts up to this get the exact blocked kernel sum; above it the row sum is subsampled."""

POSTERIOR_SUBSAMPLE_ROWS = 1024
"""Rows read (and weighted up) to estimate the kernel-matrix sum when the node set is larger than the exact cap."""

POSTERIOR_TARGET_ENTRIES = 4_194_304
"""Node-pair entries one kernel block may hold (32 MB of doubles): the block shrinks to fit a large node set."""

ROUNDOFF = 1e-10
"""Fraction of the prior point variance below which a posterior mean variance's excess is always round-off."""

LENGTH_SCALE_BOUNDS = (0.02, 5.0)
"""Fitted length scales are kept inside this interval, in design units on the unit cube."""

AMPLITUDE_BOUNDS = (1e-4, 1e3)
"""Fitted signal standard deviation, in standard deviations of the training target."""

NOISE_BOUNDS = (1e-4, 10.0)
"""Fitted noise standard deviation, in standard deviations of the training target."""

START_LENGTH_SCALE = 0.5
"""Where the declared restart starts on the unit cube: half a dimension."""

_JITTER = (1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1)
"""Rising diagonal additions tried, in order, until the covariance factors."""

_PENALTY = 1e9
"""The objective value returned when a hyperparameter vector cannot be scored at all."""

_SQRT3 = math.sqrt(3.0)

_OPTIMIZER = {"maxiter": 120, "ftol": 1e-6, "gtol": 1e-4}
"""Where the marginal-likelihood search stops: 120 limited-memory steps, or a function or gradient change below these.

The marginal likelihood of a noiseless simulator is nearly flat in the log-amplitude,
so tightening further buys no usable precision and costs a factorization per step.
"""


def squared_distance(u: np.ndarray, v: np.ndarray, length_scale: np.ndarray) -> np.ndarray:
    """``sum_j ((u_ij - v_kj) / length_scale_j)^2`` for every pair of rows of ``u`` and ``v``.

    Clipped at zero: the expansion is algebraically non-negative but can come out
    a small negative number in floating point, which a Matern kernel would take
    the square root of.
    """
    scaled_u = np.atleast_2d(u) / length_scale
    scaled_v = np.atleast_2d(v) / length_scale
    norm_u = np.sum(scaled_u * scaled_u, axis=1)[:, None]
    norm_v = np.sum(scaled_v * scaled_v, axis=1)[None, :]
    return np.clip(norm_u + norm_v - 2.0 * scaled_u @ scaled_v.T, 0.0, None)


def covariance(u: np.ndarray, v: np.ndarray, kernel: str, length_scale: np.ndarray,
               signal_std: float) -> np.ndarray:
    """The covariance of every row of ``u`` against every row of ``v``, with no noise term added.

    ``length_scale`` holds one value per input (ARD). Passing the training rows
    twice gives the training covariance, whose diagonal is the signal variance.
    """
    if kernel not in KERNELS:
        raise SurrogateFitError(f"kernel {kernel!r} is not one of {KERNELS}")
    distance = squared_distance(u, v, np.asarray(length_scale, dtype=float))
    if kernel == "rbf":
        return float(signal_std) ** 2 * np.exp(-0.5 * distance)
    scaled = _SQRT3 * np.sqrt(distance)
    return float(signal_std) ** 2 * (1.0 + scaled) * np.exp(-scaled)


class _HyperPlan:
    """Which log-hyperparameters are free, their bounds, where the restarts start, and how to read them back."""

    def __init__(self, dimension: int, length_scale: float | None, signal_std: float | None,
                 noise_std: float | None):
        self.dimension = int(dimension)
        self.length_free = length_scale is None
        self.signal_free = signal_std is None
        self.noise_free = noise_std is None
        self.pinned_length = 1.0 if length_scale is None else float(length_scale)
        self.pinned_signal = 1.0 if signal_std is None else float(signal_std)
        self.pinned_noise = 0.1 if noise_std is None else float(noise_std)
        low: list[float] = []
        high: list[float] = []
        start: list[float] = []
        if self.length_free:
            low += [math.log(LENGTH_SCALE_BOUNDS[0])] * self.dimension
            high += [math.log(LENGTH_SCALE_BOUNDS[1])] * self.dimension
            start += [math.log(START_LENGTH_SCALE)] * self.dimension
        if self.signal_free:
            low.append(math.log(AMPLITUDE_BOUNDS[0]))
            high.append(math.log(AMPLITUDE_BOUNDS[1]))
            start.append(0.0)
        if self.noise_free:
            low.append(math.log(NOISE_BOUNDS[0]))
            high.append(math.log(NOISE_BOUNDS[1]))
            start.append(math.log(0.1))
        self.low = np.asarray(low, dtype=float)
        self.high = np.asarray(high, dtype=float)
        self.start = np.asarray(start, dtype=float)

    @property
    def free(self) -> bool:
        """Whether anything is left to fit."""
        return self.low.size > 0

    def starts(self, restarts: int, rng: np.random.Generator) -> list[np.ndarray]:
        """The declared start, then log-uniform draws over the bounds for the extra restarts."""
        out = [self.start.copy()]
        for _ in range(restarts - 1):
            out.append(self.low + rng.random(self.low.size) * (self.high - self.low))
        return out

    def unpack(self, theta: np.ndarray) -> tuple[np.ndarray, float, float]:
        """``(length scales, signal std, noise std)`` from the log-vector, filling in whatever is pinned."""
        index = 0
        if self.length_free:
            length_scale = np.exp(theta[0:self.dimension])
            index = self.dimension
        else:
            length_scale = np.full(self.dimension, self.pinned_length)
        if self.signal_free:
            signal_std = float(np.exp(theta[index]))
            index += 1
        else:
            signal_std = self.pinned_signal
        if self.noise_free:
            noise_std = float(np.exp(theta[index]))
        else:
            noise_std = self.pinned_noise
        return length_scale, signal_std, noise_std


def negative_log_marginal_likelihood(theta: np.ndarray, plan: _HyperPlan, kernel: str, design: np.ndarray,
                                     target: np.ndarray, jitter: float = _JITTER[0]) -> float:
    """``-log p(y | theta)``, up to a constant, with the constant mean profiled out. ``1e9`` when the covariance will not factor.

    With a flat prior on the constant mean, the profiled form is
    ``0.5 * (r' C^-1 r + log|C| + log(1' C^-1 1))`` for the residual ``r`` left
    after the weighted least-squares mean, which is what a prediction from that
    same mean has to be consistent with.
    """
    length_scale, signal_std, noise_std = plan.unpack(theta)
    size = design.shape[0]
    matrix = covariance(design, design, kernel, length_scale, signal_std) \
        + (noise_std ** 2 + jitter) * np.eye(size)
    try:
        factor = cho_factor(matrix, lower=True, check_finite=False)
    except Exception:
        return _PENALTY
    ones = np.ones(size)
    solved_target = cho_solve(factor, target, check_finite=False)
    solved_ones = cho_solve(factor, ones, check_finite=False)
    curvature = float(ones @ solved_ones)
    if not curvature > 0.0:
        return _PENALTY
    beta = float(ones @ solved_target) / curvature
    residual = target - beta
    quadratic = float(residual @ cho_solve(factor, residual, check_finite=False))
    log_determinant = 2.0 * float(np.sum(np.log(np.diag(factor[0]))))
    value = 0.5 * (quadratic + log_determinant + math.log(curvature))
    return value if math.isfinite(value) else _PENALTY


def _needed_jitter(plan: _HyperPlan, kernel: str, design: np.ndarray, theta: np.ndarray) -> float | None:
    """The first addition in ``_JITTER`` that lets the covariance factor at ``theta``, or ``None``."""
    length_scale, signal_std, noise_std = plan.unpack(theta)
    base = covariance(design, design, kernel, length_scale, signal_std) + (noise_std ** 2) * np.eye(design.shape[0])
    identity = np.eye(design.shape[0])
    for jitter in _JITTER:
        try:
            np.linalg.cholesky(base + jitter * identity)
        except np.linalg.LinAlgError:
            continue
        return float(jitter)
    return None


def _fit_hyperparameters(model: GaussianProcess, plan: _HyperPlan, design: np.ndarray,
                         target: np.ndarray) -> tuple[float, np.ndarray, float]:
    """The best of the model's restarts by marginal likelihood; ``SurrogateFitError`` when none can be scored."""
    best: tuple[float, np.ndarray, float] | None = None
    rng = np.random.default_rng(int(model.seed))
    for start in plan.starts(int(model.restarts), rng):
        try:
            result = minimize(negative_log_marginal_likelihood, start, args=(plan, model.kernel, design, target),
                              method="L-BFGS-B", bounds=list(zip(plan.low, plan.high)), options=_OPTIMIZER)
        except Exception:
            continue
        if not result.fun < _PENALTY / 10.0:
            continue
        jitter = _needed_jitter(plan, model.kernel, design, result.x)
        if jitter is None:
            continue
        value = float(negative_log_marginal_likelihood(result.x, plan, model.kernel, design, target, jitter))
        if not math.isfinite(value) or value >= _PENALTY / 10.0:
            continue
        if best is None or value < best[0]:
            best = (value, np.asarray(result.x, dtype=float), jitter)
    if best is None:
        raise SurrogateFitError(f"{model.label}: no restart reached a finite marginal likelihood on "
                                f"{design.shape[0]} points")
    return best


@dataclass(frozen=True)
class GaussianProcessFit:
    """The posterior of a fitted Gaussian process: the training rows, the kernel, and the factors of its covariance.

    Fitted in the window's unit cube on a standardized target, so
    ``y_mean``/``y_scale`` are what a prediction is converted back through.
    ``mean_variance`` is the constant-mean posterior variance
    ``1 / (1' C^-1 1)`` that the kriging correction is scaled by, and
    ``factor`` is the Cholesky factorization the solve reuses.
    """

    window: DesignWindow
    points: np.ndarray
    target: np.ndarray
    y_mean: float
    y_scale: float
    kernel: str
    length_scale: np.ndarray
    signal_std: float
    noise_std: float
    jitter: float
    factor: Any
    alpha: np.ndarray
    beta: float
    mean_variance: float
    log_marginal_likelihood: float

    def predict(self, design: np.ndarray) -> Prediction:
        """Posterior mean, response-surface standard deviation, and predictive standard deviation at unit-cube rows.

        Both standard deviations come from one posterior: ``std`` is the wider,
        predictive one, which adds the fitted noise variance to the latent
        variance, so a noiseless simulator drives the two together and a noisy
        one separates them by exactly the fitted noise.
        """
        query = np.atleast_2d(np.asarray(design, dtype=float))
        cross = covariance(query, self.points, self.kernel, self.length_scale, self.signal_std)
        solved = cho_solve(self.factor, cross.T, check_finite=False)
        mean = self.beta + cross @ self.alpha
        correction = 1.0 - np.sum(solved, axis=0)
        latent = self.signal_std ** 2 - np.einsum("ij,ji->i", cross, solved) + correction ** 2 * self.mean_variance
        latent = np.clip(latent, 0.0, None)
        predictive = np.clip(latent + self.noise_std ** 2, 0.0, None)
        return Prediction(mean=self.y_mean + self.y_scale * mean, std=self.y_scale * np.sqrt(predictive),
                          latent_std=self.y_scale * np.sqrt(latent))

    def predict_si(self, inputs_si: np.ndarray) -> Prediction:
        """The same posterior at SI rows."""
        return self.predict(self.window.normalize(inputs_si))

    def posterior_covariance(self, design: np.ndarray) -> np.ndarray:
        """The full posterior covariance of the response surface at unit-cube rows, in output units.

        ``(K_qq - K_qc C^-1 K_cq) + var(beta) * c c'`` scaled by ``y_scale^2``:
        the kernel posterior plus the universal-kriging term for the unknown
        constant mean, where ``c_i = 1 - 1' C^-1 k(x_i)`` is the kriging
        correction :meth:`predict` applies. Its diagonal is ``latent_std^2``
        and its quadratic form ``1' K 1 / n^2`` is the posterior variance of
        the node mean — the term the point-wise spread divided by ``n`` misses.
        """
        query = np.atleast_2d(np.asarray(design, dtype=float))
        cross = covariance(query, self.points, self.kernel, self.length_scale, self.signal_std)
        solved = cho_solve(self.factor, cross.T, check_finite=False)
        correction = 1.0 - np.sum(solved, axis=0)
        prior = covariance(query, query, self.kernel, self.length_scale, self.signal_std)
        return self.y_scale ** 2 * (prior - cross @ solved
                                    + self.mean_variance * np.outer(correction, correction))

    def posterior_covariance_si(self, inputs_si: np.ndarray) -> np.ndarray:
        """``posterior_covariance`` at SI rows."""
        return self.posterior_covariance(self.window.normalize(inputs_si))

    def posterior_mean_variance_si(self, inputs_si: np.ndarray, *, block_rows: int = POSTERIOR_BLOCK_ROWS,
                                  exact_max: int = POSTERIOR_EXACT_MAX,
                                  subsample_rows: int = POSTERIOR_SUBSAMPLE_ROWS,
                                  subsample_seed: int = 0) -> PosteriorMeanVariance:
        """``(1' K_post 1) / n^2`` at SI rows, without ever holding the whole node matrix.

        The quadratic form is the sum of the posterior covariance's row totals.
        Each row total is the prior kernel row sum minus that row's training
        solve and mean-correction — the large pieces cancel within the row, so
        what varies across rows is small: summed exactly in row blocks up to
        ``exact_max`` nodes, and estimated above that by reading
        ``subsample_rows`` full rows and weighting them up, with the estimator's
        standard error reported. The training solve and the diagonal average
        scale as ``n`` and are exact either way. ``mean_latent_variance`` says
        what the old diagonal-over-n rule would have used.
        """
        rows = np.atleast_2d(np.asarray(inputs_si, dtype=float))
        if rows.shape[0] < 1:
            raise SurrogateFitError("a posterior mean variance needs at least one node")
        if block_rows < 1:
            raise SurrogateFitError(f"the posterior covariance sum needs at least 1 row block, got {block_rows}")
        if subsample_rows < 2:
            raise SurrogateFitError(f"a subsampled covariance sum needs at least 2 rows, got {subsample_rows}")
        design = self.window.normalize(rows)
        n = int(design.shape[0])
        effective_block = max(1, min(int(block_rows), POSTERIOR_TARGET_ENTRIES // n))
        exact = n <= int(exact_max)
        kernel_sum = 0.0
        estimator_standard_error: float | None = None
        cross_sum = np.zeros(self.points.shape[0])
        quad_sum = 0.0
        correction_sum = 0.0
        correction_sq_sum = 0.0
        for start in range(0, n, effective_block):
            block = design[start:start + effective_block]
            cross_sum, quad_sum, correction_sum, correction_sq_sum = self._posterior_cross_sums(
                block, cross_sum, quad_sum, correction_sum, correction_sq_sum)
            if exact:
                kernel_sum += float(covariance(block, design, self.kernel, self.length_scale,
                                              self.signal_std).sum())
        solved_ones = cho_solve(self.factor, cross_sum, check_finite=False)
        if exact:
            quadratic = float(cross_sum @ solved_ones)
            total = kernel_sum - quadratic + self.mean_variance * correction_sum ** 2
        else:
            rng = np.random.default_rng(int(subsample_seed))
            picked = np.sort(rng.choice(n, size=min(int(subsample_rows), n), replace=False))
            row_totals = np.empty(picked.size)
            for start in range(0, picked.size, effective_block):
                indices = picked[start:start + effective_block]
                block = design[indices]
                cross = covariance(block, self.points, self.kernel, self.length_scale, self.signal_std)
                correction = 1.0 - np.sum(cho_solve(self.factor, cross.T, check_finite=False), axis=0)
                row_totals[start:start + indices.size] = (covariance(block, design, self.kernel, self.length_scale,
                                                                     self.signal_std).sum(axis=1)
                                                          - cross @ solved_ones
                                                          + self.mean_variance * correction * correction_sum)
            b = int(picked.size)
            total = n * float(row_totals.mean())
            estimator_standard_error = n * math.sqrt(max((1.0 - b / n) * float(row_totals.var(ddof=1)) / b, 0.0))
        variance = self.y_scale ** 2 * max(total, 0.0) / n ** 2
        mean_latent = self.y_scale ** 2 * max(self.signal_std ** 2 - quad_sum / n
                                              + self.mean_variance * correction_sq_sum / n, 0.0)
        # Both are prior-sized sums cancelled down to the posterior. Where the nodes sit on the training points
        # what is left of either is round-off on the prior's scale, which can put the mean's variance past
        # PosteriorMeanVariance's slack above the mean point variance it can never exceed. The solves magnify it by
        # the condition number of the training covariance, which is the square of its factor's. Only that excess is
        # clamped: anything within the slack, or above round-off, is passed on unchanged.
        if variance > mean_latent + mean_variance_slack(mean_latent):
            condition = np.linalg.cond(np.tril(self.factor[0]) if self.factor[1] else np.triu(self.factor[0])) ** 2
            prior = self.y_scale ** 2 * (self.signal_std ** 2 + self.mean_variance)
            if variance <= mean_latent + max(ROUNDOFF, np.finfo(float).eps * condition) * prior:
                variance = mean_latent
        return PosteriorMeanVariance(n=n, variance=float(variance), mean_latent_variance=float(mean_latent),
                                    method="exact-blocked" if exact else "subsampled-rows",
                                    block_rows=int(effective_block),
                                    subsample_rows=None if exact else int(min(subsample_rows, n)),
                                    estimator_standard_error=estimator_standard_error)

    def _posterior_cross_sums(self, block: np.ndarray, cross_sum: np.ndarray, quad_sum: float,
                              correction_sum: float, correction_sq_sum: float):
        """Accumulate one node block's training solve: ``K' 1``, the latent-variance deficit and the corrections."""
        cross = covariance(block, self.points, self.kernel, self.length_scale, self.signal_std)
        solved = cho_solve(self.factor, cross.T, check_finite=False)
        correction = 1.0 - np.sum(solved, axis=0)
        return (cross_sum + cross.sum(axis=0),
                quad_sum + float(np.einsum("ij,ji->i", cross, solved).sum()),
                correction_sum + float(correction.sum()),
                correction_sq_sum + float(np.sum(correction * correction)))

    def hyperparameters(self) -> dict[str, Any]:
        """Fitted length scale per input, the amplitude and noise scales in target units, and the marginal likelihood."""
        return {"kernel": self.kernel, "length_scale": [float(value) for value in self.length_scale],
                "signal_std": self.signal_std, "noise_std": self.noise_std, "jitter": self.jitter,
                "mean": self.beta, "mean_variance": self.mean_variance, "jitter_needed": self.jitter > _JITTER[0],
                "log_marginal_likelihood": self.log_marginal_likelihood, "y_mean": self.y_mean,
                "y_scale": self.y_scale, "n_points": int(self.points.shape[0])}

    def to_dict(self) -> dict:
        """The same scalars, JSON-safe, for a report."""
        return self.hyperparameters()


@register_surrogate
@dataclass(frozen=True)
class GaussianProcess:
    """A Gaussian process surrogate: the kernel, and whichever hyperparameters the caller pins.

    A hyperparameter given as a number is held there (one ``length_scale`` serves
    every input); given as ``None`` it is fitted. ``restarts`` counts the
    deterministic starting points of the optimizer and ``seed`` where the extra
    ones land, so two fits of the same dataset agree exactly.
    """

    kernel: str = "rbf"
    length_scale: float | None = None
    signal_std: float | None = None
    noise_std: float | None = None
    restarts: int = 3
    seed: int = 0
    surrogate_name: ClassVar[str] = "gp"

    def __post_init__(self):
        if self.kernel not in KERNELS:
            raise SurrogateFitError(f"kernel {self.kernel!r} is not one of {KERNELS}")
        if self.restarts < 1:
            raise SurrogateFitError(f"a Gaussian process needs at least one start, got {self.restarts}")
        for name, value in (("length_scale", self.length_scale), ("signal_std", self.signal_std),
                            ("noise_std", self.noise_std)):
            if value is not None and not value > 0.0:
                raise SurrogateFitError(f"{name} must be positive when pinned, got {value!r}")

    @property
    def label(self) -> str:
        """The kernel, plus whatever was pinned, plus the number of starts."""
        pinned = []
        if self.length_scale is not None:
            pinned.append(f"length_scale={self.length_scale:g}")
        if self.signal_std is not None:
            pinned.append(f"signal_std={self.signal_std:g}")
        if self.noise_std is not None:
            pinned.append(f"noise_std={self.noise_std:g}")
        return f"gp(kernel={self.kernel}, restarts={self.restarts}, {', '.join(pinned) or 'all fitted'})"

    def fit(self, dataset: SurrogateDataset) -> GaussianProcessFit:
        """Fit the hyperparameters to the dataset's rows and return the posterior.

        The target is standardized on the training rows, so the fitted amplitude
        and noise are comparable between cases whose outputs differ by orders of
        magnitude, and predictions are converted back. ``SurrogateFitError`` when
        no restart reaches a finite marginal likelihood, or when the covariance
        at the best hyperparameters will not factor even with jitter.
        """
        design = dataset.design
        y = dataset.y
        y_mean = float(np.mean(y))
        y_scale = float(np.std(y)) or 1.0
        target = (y - y_mean) / y_scale
        plan = _HyperPlan(dataset.window.dimension, self.length_scale, self.signal_std, self.noise_std)
        if plan.free:
            penalty, theta, jitter = _fit_hyperparameters(self, plan, design, target)
            log_marginal_likelihood = -penalty
        else:
            theta = np.zeros(0)
            jitter = _needed_jitter(plan, self.kernel, design, theta)
            if jitter is None:
                raise SurrogateFitError(f"{self.label}: the pinned covariance will not factor on "
                                        f"{design.shape[0]} points")
            log_marginal_likelihood = -float(negative_log_marginal_likelihood(theta, plan, self.kernel, design,
                                                                             target, jitter))
        length_scale, signal_std, noise_std = plan.unpack(theta)
        return _posterior(dataset.window, design, target, y_mean, y_scale, self.kernel, length_scale, signal_std,
                          noise_std, jitter, log_marginal_likelihood)


def _posterior(window: DesignWindow, design: np.ndarray, target: np.ndarray, y_mean: float, y_scale: float,
               kernel: str, length_scale: np.ndarray, signal_std: float, noise_std: float, jitter: float,
               log_marginal_likelihood: float) -> GaussianProcessFit:
    """Factor the covariance at the chosen hyperparameters and collect what prediction needs from it."""
    size = design.shape[0]
    matrix = covariance(design, design, kernel, length_scale, signal_std) + (noise_std ** 2 + jitter) * np.eye(size)
    try:
        factor = cho_factor(matrix, lower=True, check_finite=False)
    except Exception as exc:
        raise SurrogateFitError(f"the fitted covariance does not factor: {exc}") from None
    ones = np.ones(size)
    solved_target = cho_solve(factor, target, check_finite=False)
    solved_ones = cho_solve(factor, ones, check_finite=False)
    mean_variance = 1.0 / float(ones @ solved_ones)
    beta = float(ones @ solved_target) * mean_variance
    alpha = cho_solve(factor, target - beta, check_finite=False)
    return GaussianProcessFit(window=window, points=design, target=target, y_mean=y_mean, y_scale=y_scale,
                              kernel=kernel, length_scale=length_scale, signal_std=signal_std, noise_std=noise_std,
                              jitter=jitter, factor=factor, alpha=alpha, beta=beta, mean_variance=mean_variance,
                              log_marginal_likelihood=float(log_marginal_likelihood))
