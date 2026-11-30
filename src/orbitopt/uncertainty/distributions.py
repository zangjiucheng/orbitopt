"""Distributions of the uncertainty registry: kinds, moments, quantiles, seeded draws (E16-02).

One frozen dataclass per distribution kind, dispatched from a single table by
the ``kind`` string their ``to_dict`` writes, so serialization, validation and
construction all read the same table rather than parallel branches. Scalar
distributions carry their physical parameters (SI); the two multivariate kinds
carry a correlation matrix and map marginals through a Gaussian copula, so a
correlated vector comes from any set of marginals, and a correlated Gaussian
is the exact special case the covariance checks are stated against.

Every kind answers the same questions analytically — ``mean()``,
``covariance()``, ``support()``, ``quantile(p)`` — and every kind turns
uniforms into draws through ``from_uniforms`` (inverse CDF for the scalars,
copula inverse for the correlated ones), which is what makes a registry sample
reproducible from a seed alone: the sampler never invents randomness, it only
chooses which uniforms to hand over. The moment formulas are the textbook
closed forms, not estimator output, so a test can hold them against
``scipy.stats`` references independently of the sampling path.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import lognorm, norm, truncnorm

from .errors import UncertaintyError


def _number(value: float, label: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise UncertaintyError(f"{label} must be a number, got {value!r}") from exc
    if not math.isfinite(value):
        raise UncertaintyError(f"{label} must be finite, got {value!r}")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise UncertaintyError(message)


def _matrix(data: Sequence[Sequence[float]], label: str) -> np.ndarray:
    try:
        mat = np.array(data, dtype=float)
    except (TypeError, ValueError) as exc:
        raise UncertaintyError(f"{label} is not a rectangular numeric matrix") from exc
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] == 0:
        raise UncertaintyError(f"{label} must be a non-empty square matrix, got shape {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise UncertaintyError(f"{label} must have finite entries")
    return mat


def _correlation_factor(correlation: np.ndarray, label: str) -> np.ndarray:
    """Cholesky factor of a correlation matrix, after checking symmetry and unit diagonal."""
    if not np.allclose(correlation, correlation.T, atol=1e-12):
        raise UncertaintyError(f"{label} must be symmetric")
    diag = np.diag(correlation)
    if not np.allclose(diag, 1.0, atol=1e-12):
        raise UncertaintyError(f"{label} must have unit diagonal, got {tuple(round(v, 6) for v in diag)}")
    try:
        return np.linalg.cholesky(correlation)
    except np.linalg.LinAlgError as exc:
        raise UncertaintyError(f"{label} must be positive definite (a singular correlation cannot sample)") from exc


def _covariance_factor(covariance: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise UncertaintyError("a covariance matrix must be symmetric positive definite to sample; "
                               "check symmetry and that no variable is a linear duplicate of the others") from exc


@dataclass(frozen=True)
class Distribution:
    """Base of every registry distribution: the queries kinds share, in SI.

    ``dimension`` is 1 for the scalars and the vector length for the
    correlated kinds. ``support`` returns per-dimension ``(lower, upper)``
    tuples with ``math.inf`` for unbounded sides; ``quantile`` is per-marginal
    for vectors; ``from_uniforms`` maps an ``(n, dimension)`` block of uniforms
    in (0, 1) to ``(n, dimension)`` draws.
    """

    KIND: ClassVar[str] = ""

    @property
    def kind(self) -> str:
        """The dispatch key this distribution serializes under."""
        return type(self).KIND

    @property
    def dimension(self) -> int:
        """How many scalar draws one uniform row produces."""
        raise NotImplementedError

    def mean(self) -> np.ndarray:
        """The distribution's mean, one finite value per dimension."""
        raise NotImplementedError

    def covariance(self) -> np.ndarray:
        """The covariance as a ``(d, d)`` array; the variance on the diagonal for a scalar."""
        raise NotImplementedError

    def support(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Per-dimension ``(lower, upper)`` of where the density lives."""
        raise NotImplementedError

    def quantile(self, p: float) -> np.ndarray:
        """Per-marginal quantile at level ``p`` in (0, 1)."""
        raise NotImplementedError

    def from_uniforms(self, u: np.ndarray) -> np.ndarray:
        """Rows of draws from uniforms ``u`` shaped ``(n, dimension)``."""
        raise NotImplementedError

    def to_dict(self) -> dict:
        """Plain-data description round-tripped by :func:`distribution_from_dict`."""
        raise NotImplementedError


@dataclass(frozen=True)
class Normal(Distribution):
    """A scalar normal with SI mean and standard deviation."""

    mu: float = 0.0
    sigma: float = 1.0

    KIND: ClassVar[str] = "normal"

    def __post_init__(self):
        object.__setattr__(self, "mu", _number(self.mu, "normal mean"))
        object.__setattr__(self, "sigma", _number(self.sigma, "normal sigma"))
        _require(self.sigma > 0.0, f"normal sigma must be positive, got {self.sigma}")

    @property
    def dimension(self) -> int:
        return 1

    def mean(self) -> np.ndarray:
        return np.array([self.mu])

    def covariance(self) -> np.ndarray:
        return np.array([[self.sigma ** 2]])

    def support(self):
        return ((-math.inf,), (math.inf,))

    def quantile(self, p: float) -> np.ndarray:
        return np.array([norm.ppf(_probability(p)) * self.sigma + self.mu])

    def inverse_cdf(self, u: np.ndarray) -> np.ndarray:
        return norm.ppf(np.asarray(u, dtype=float)) * self.sigma + self.mu

    def from_uniforms(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        return self.inverse_cdf(u.reshape(-1, self.dimension)[:, 0])[:, None]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "mu": self.mu, "sigma": self.sigma}


@dataclass(frozen=True)
class LogNormal(Distribution):
    """A positive scalar whose logarithm is normal: SI parameters are the log-scale ones."""

    mu: float = 0.0
    sigma: float = 1.0

    KIND: ClassVar[str] = "log-normal"

    def __post_init__(self):
        object.__setattr__(self, "mu", _number(self.mu, "log-normal log-mean"))
        object.__setattr__(self, "sigma", _number(self.sigma, "log-normal log-sigma"))
        _require(self.sigma > 0.0, f"log-normal log-sigma must be positive, got {self.sigma}")

    @property
    def dimension(self) -> int:
        return 1

    def mean(self) -> np.ndarray:
        return np.array([math.exp(self.mu + self.sigma ** 2 / 2.0)])

    def covariance(self) -> np.ndarray:
        return np.array([[(math.exp(self.sigma ** 2) - 1.0) * math.exp(2.0 * self.mu + self.sigma ** 2)]])

    def support(self):
        return ((0.0,), (math.inf,))

    def quantile(self, p: float) -> np.ndarray:
        return np.array([lognorm.ppf(_probability(p), s=self.sigma, scale=math.exp(self.mu))])

    def inverse_cdf(self, u: np.ndarray) -> np.ndarray:
        return np.exp(norm.ppf(np.asarray(u, dtype=float)) * self.sigma + self.mu)

    def from_uniforms(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        return self.inverse_cdf(u.reshape(-1, self.dimension)[:, 0])[:, None]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "mu": self.mu, "sigma": self.sigma}


@dataclass(frozen=True)
class Uniform(Distribution):
    """A scalar flat on the closed SI interval ``[lower, upper]``."""

    lower: float = 0.0
    upper: float = 1.0

    KIND: ClassVar[str] = "uniform"

    def __post_init__(self):
        object.__setattr__(self, "lower", _number(self.lower, "uniform lower bound"))
        object.__setattr__(self, "upper", _number(self.upper, "uniform upper bound"))
        _require(self.lower < self.upper, f"uniform support [{self.lower}, {self.upper}] needs lower < upper")

    @property
    def dimension(self) -> int:
        return 1

    def mean(self) -> np.ndarray:
        return np.array([(self.lower + self.upper) / 2.0])

    def covariance(self) -> np.ndarray:
        return np.array([[(self.upper - self.lower) ** 2 / 12.0]])

    def support(self):
        return ((self.lower,), (self.upper,))

    def quantile(self, p: float) -> np.ndarray:
        return np.array([self.lower + _probability(p) * (self.upper - self.lower)])

    def inverse_cdf(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        return self.lower + u * (self.upper - self.lower)

    def from_uniforms(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        return self.inverse_cdf(u.reshape(-1, self.dimension)[:, 0])[:, None]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "lower": self.lower, "upper": self.upper}


@dataclass(frozen=True)
class Beta(Distribution):
    """A scalar Beta(a, b) stretched onto the SI interval ``[lower, upper]``."""

    alpha: float = 2.0
    beta: float = 5.0
    lower: float = 0.0
    upper: float = 1.0

    KIND: ClassVar[str] = "beta"

    def __post_init__(self):
        object.__setattr__(self, "alpha", _number(self.alpha, "beta alpha"))
        object.__setattr__(self, "beta", _number(self.beta, "beta beta"))
        object.__setattr__(self, "lower", _number(self.lower, "beta lower bound"))
        object.__setattr__(self, "upper", _number(self.upper, "beta upper bound"))
        _require(self.alpha > 0.0 and self.beta > 0.0,
                 f"beta shapes must be positive, got alpha={self.alpha}, beta={self.beta}")
        _require(self.lower < self.upper, f"beta support [{self.lower}, {self.upper}] needs lower < upper")

    @property
    def dimension(self) -> int:
        return 1

    def mean(self) -> np.ndarray:
        return np.array([self.lower + (self.upper - self.lower) * self.alpha / (self.alpha + self.beta)])

    def covariance(self) -> np.ndarray:
        a, b, span = self.alpha, self.beta, self.upper - self.lower
        return np.array([[span ** 2 * a * b / ((a + b) ** 2 * (a + b + 1.0))]])

    def support(self):
        return ((self.lower,), (self.upper,))

    def quantile(self, p: float) -> np.ndarray:
        return np.array([self.lower + (self.upper - self.lower) * beta_dist.ppf(_probability(p), self.alpha, self.beta)])

    def inverse_cdf(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        return self.lower + (self.upper - self.lower) * beta_dist.ppf(u, self.alpha, self.beta)

    def from_uniforms(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        return self.inverse_cdf(u.reshape(-1, self.dimension)[:, 0])[:, None]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "alpha": self.alpha, "beta": self.beta, "lower": self.lower,
                "upper": self.upper}


@dataclass(frozen=True)
class TruncatedNormal(Distribution):
    """A normal ``(mu, sigma)`` renormalized onto the closed SI interval ``[lower, upper]``.

    The same kind E15-07 uses for inputs whose belief is normal but whose
    contract domain is a window; the parameters are the *untruncated* ones, as
    in :class:`orbitopt.science.uq.InputDistribution`.
    """

    mu: float = 0.0
    sigma: float = 1.0
    lower: float = -1.0
    upper: float = 1.0

    KIND: ClassVar[str] = "truncated-normal"

    def __post_init__(self):
        object.__setattr__(self, "mu", _number(self.mu, "truncated-normal mean"))
        object.__setattr__(self, "sigma", _number(self.sigma, "truncated-normal sigma"))
        object.__setattr__(self, "lower", _number(self.lower, "truncated-normal lower bound"))
        object.__setattr__(self, "upper", _number(self.upper, "truncated-normal upper bound"))
        _require(self.sigma > 0.0, f"truncated-normal sigma must be positive, got {self.sigma}")
        _require(self.lower < self.upper,
                 f"truncated-normal support [{self.lower}, {self.upper}] needs lower < upper")

    def _bounds(self) -> tuple[float, float]:
        return (self.lower - self.mu) / self.sigma, (self.upper - self.mu) / self.sigma

    @property
    def dimension(self) -> int:
        return 1

    def mean(self) -> np.ndarray:
        a, b = self._bounds()
        return np.array([truncnorm.mean(a, b, loc=self.mu, scale=self.sigma)])

    def covariance(self) -> np.ndarray:
        a, b = self._bounds()
        return np.array([[truncnorm.var(a, b, loc=self.mu, scale=self.sigma)]])

    def support(self):
        return ((self.lower,), (self.upper,))

    def quantile(self, p: float) -> np.ndarray:
        a, b = self._bounds()
        return np.array([truncnorm.ppf(_probability(p), a, b, loc=self.mu, scale=self.sigma)])

    def inverse_cdf(self, u: np.ndarray) -> np.ndarray:
        a, b = self._bounds()
        u = np.asarray(u, dtype=float)
        return truncnorm.ppf(u, a, b, loc=self.mu, scale=self.sigma)

    def from_uniforms(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        return self.inverse_cdf(u.reshape(-1, self.dimension)[:, 0])[:, None]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "mu": self.mu, "sigma": self.sigma, "lower": self.lower,
                "upper": self.upper}


@dataclass(frozen=True)
class Empirical(Distribution):
    """A scalar known only through observed values, each with an optional weight.

    The moments are the (weighted) sample mean and variance, the support the
    observed extremes, and the quantile the inverse empirical CDF — a step,
    the first value whose cumulative weight reaches ``p`` — so a draw is
    always one of the observed values and never an interpolation between
    them. Use it for calibration data whose shape is not trusted enough to
    fit a parametric family.
    """

    values: tuple[float, ...]
    weights: tuple[float, ...] | None = None

    KIND: ClassVar[str] = "empirical"

    def __post_init__(self):
        values = tuple(_number(v, "empirical value") for v in self.values)
        _require(len(values) >= 1, "an empirical distribution needs at least one value")
        object.__setattr__(self, "values", values)
        if self.weights is None:
            return
        weights = tuple(_number(w, "empirical weight") for w in self.weights)
        _require(len(weights) == len(values),
                 f"empirical weights have {len(weights)} entries for {len(values)} values")
        _require(all(w > 0.0 for w in weights), "empirical weights must all be positive")
        object.__setattr__(self, "weights", weights)

    def _sorted(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = np.asarray(self.values, dtype=float)
        weights = np.ones_like(values) if self.weights is None else np.asarray(self.weights, dtype=float)
        order = np.argsort(values, kind="stable")
        values, weights = values[order], weights[order]
        return values, weights, np.cumsum(weights) / weights.sum()

    @property
    def dimension(self) -> int:
        return 1

    def mean(self) -> np.ndarray:
        values = np.asarray(self.values, dtype=float)
        weights = np.ones_like(values) if self.weights is None else np.asarray(self.weights, dtype=float)
        return np.array([float(np.dot(values, weights) / weights.sum())])

    def covariance(self) -> np.ndarray:
        values = np.asarray(self.values, dtype=float)
        weights = np.ones_like(values) if self.weights is None else np.asarray(self.weights, dtype=float)
        mean = np.dot(values, weights) / weights.sum()
        return np.array([[float(np.dot(weights, (values - mean) ** 2) / weights.sum())]])

    def support(self):
        return ((min(self.values),), (max(self.values),))

    def quantile(self, p: float) -> np.ndarray:
        values, _, cum = self._sorted()
        index = min(int(np.searchsorted(cum, _probability(p), side="left")), values.size - 1)
        return np.array([values[index]])

    def inverse_cdf(self, u: np.ndarray) -> np.ndarray:
        values, _, cum = self._sorted()
        u = np.asarray(u, dtype=float)
        index = np.searchsorted(cum, u, side="left")
        return values[np.clip(index, 0, values.size - 1)]

    def from_uniforms(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        return self.inverse_cdf(u.reshape(-1, self.dimension)[:, 0])[:, None]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "values": list(self.values),
                "weights": None if self.weights is None else list(self.weights)}


@dataclass(frozen=True)
class CorrelatedGaussian(Distribution):
    """A multivariate normal with SI mean vector and covariance matrix: the correlated Gaussian.

    The exact Gaussian-copula special case — the copula's latent correlation
    here *is* the variables' correlation — so its ``covariance()`` is the
    declared matrix exactly, and an independent Gaussian is a diagonal one.
    The matrix is checked symmetric with positive-definite curvature at
    registration, so the Cholesky sampler cannot fail later, mid-run.
    """

    mean_vector: tuple[float, ...]
    covariance_matrix: tuple[tuple[float, ...], ...]

    KIND: ClassVar[str] = "correlated-gaussian"

    def __post_init__(self):
        mean = np.array(self.mean_vector, dtype=float)
        if mean.ndim != 1 or mean.size == 0:
            raise UncertaintyError("a correlated Gaussian needs a non-empty mean vector")
        if not np.all(np.isfinite(mean)):
            raise UncertaintyError("a correlated Gaussian's mean vector must have finite entries")
        cov = _matrix(self.covariance_matrix, "correlated-gaussian covariance")
        if cov.shape != (mean.size, mean.size):
            raise UncertaintyError(f"correlated Gaussian covariance is {cov.shape} for {mean.size} means")
        if not np.allclose(cov, cov.T, atol=1e-12):
            raise UncertaintyError("a correlated Gaussian's covariance must be symmetric")
        _covariance_factor(cov)
        object.__setattr__(self, "mean_vector", tuple(float(v) for v in mean))
        object.__setattr__(self, "covariance_matrix", tuple(tuple(float(v) for v in row) for row in cov))

    @property
    def dimension(self) -> int:
        return len(self.mean_vector)

    def mean(self) -> np.ndarray:
        return np.array(self.mean_vector, dtype=float)

    def covariance(self) -> np.ndarray:
        return np.array(self.covariance_matrix, dtype=float)

    def support(self):
        d = self.dimension
        return (tuple(-math.inf for _ in range(d)), tuple(math.inf for _ in range(d)))

    def quantile(self, p: float) -> np.ndarray:
        std = np.sqrt(np.diag(self.covariance()))
        return self.mean() + std * float(norm.ppf(_probability(p)))

    def from_uniforms(self, u: np.ndarray) -> np.ndarray:
        u = np.clip(np.asarray(u, dtype=float), 1e-15, 1.0 - 1e-15)
        z = norm.ppf(u)
        factor = _covariance_factor(self.covariance())
        return self.mean() + z @ factor.T

    def to_dict(self) -> dict:
        return {"kind": self.kind, "mean_vector": list(self.mean_vector),
                "covariance_matrix": [list(row) for row in self.covariance_matrix]}


@dataclass(frozen=True)
class GaussianCopula(Distribution):
    """Marginals joined by a Gaussian copula: correlated scalar uncertainty of any shapes.

    Sampling is the textbook Gaussian-copula map — correlated standard normals
    through the copula's latent Cholesky factor, through the normal CDF back
    to uniforms, through each marginal's inverse CDF — so any registry
    distribution can carry any marginal. The declared correlation is exact on
    the latent normal scale and exact among the variables themselves when the
    marginals are normal; otherwise ``covariance()`` reports the
    standard-deviation-scaled correlation (the copula's working covariance),
    which is an approximation of the copula's true covariance for skewed
    marginals, and the class says so where downstream solvers will look.
    """

    marginals: tuple[Distribution, ...]
    correlation: tuple[tuple[float, ...], ...]

    KIND: ClassVar[str] = "gaussian-copula"

    def __post_init__(self):
        marginals = tuple(self.marginals)
        _require(len(marginals) >= 1, "a Gaussian copula needs at least one marginal")
        for dist in marginals:
            if not isinstance(dist, Distribution):
                raise UncertaintyError(f"copula marginal {dist!r} is not a registry distribution")
            if dist.dimension != 1:
                raise UncertaintyError(f"copula marginal {dist.kind} is multivariate; marginals must be scalar")
        corr = _matrix(self.correlation, "copula correlation")
        if corr.shape != (len(marginals), len(marginals)):
            raise UncertaintyError(f"copula correlation is {corr.shape} for {len(marginals)} marginals")
        _correlation_factor(corr, "copula correlation")
        object.__setattr__(self, "marginals", marginals)
        object.__setattr__(self, "correlation", tuple(tuple(float(v) for v in row) for row in corr))

    @property
    def dimension(self) -> int:
        return len(self.marginals)

    def mean(self) -> np.ndarray:
        return np.array([float(dist.mean()[0]) for dist in self.marginals])

    def marginal_std(self) -> np.ndarray:
        """Each marginal's own standard deviation."""
        return np.array([math.sqrt(float(dist.covariance()[0, 0])) for dist in self.marginals])

    def covariance(self) -> np.ndarray:
        std = self.marginal_std()
        return std[:, None] * np.array(self.correlation, dtype=float) * std[None, :]

    def support(self):
        supports = [dist.support() for dist in self.marginals]
        return (tuple(float(s[0][0]) for s in supports), tuple(float(s[1][0]) for s in supports))

    def quantile(self, p: float) -> np.ndarray:
        return np.array([float(dist.quantile(p)[0]) for dist in self.marginals])

    def from_uniforms(self, u: np.ndarray) -> np.ndarray:
        u = np.clip(np.asarray(u, dtype=float), 1e-15, 1.0 - 1e-15)
        z = norm.ppf(u)
        z = z @ _correlation_factor(np.array(self.correlation, dtype=float), "copula correlation").T
        latent = norm.cdf(z)
        return np.column_stack([dist.from_uniforms(latent[:, i:i + 1])[:, 0]
                                for i, dist in enumerate(self.marginals)])

    def to_dict(self) -> dict:
        return {"kind": self.kind, "marginals": [dist.to_dict() for dist in self.marginals],
                "correlation": [list(row) for row in self.correlation]}


def _probability(p: float) -> float:
    p = _number(p, "quantile level")
    _require(0.0 < p < 1.0, f"quantile level must be in (0, 1), got {p}")
    return p


_DISTRIBUTION_BUILDERS: dict[str, Callable[[Mapping], Distribution]] = {
    Normal.KIND: lambda d: Normal(mu=d["mu"], sigma=d["sigma"]),
    LogNormal.KIND: lambda d: LogNormal(mu=d["mu"], sigma=d["sigma"]),
    Uniform.KIND: lambda d: Uniform(lower=d["lower"], upper=d["upper"]),
    Beta.KIND: lambda d: Beta(alpha=d["alpha"], beta=d["beta"], lower=d["lower"], upper=d["upper"]),
    TruncatedNormal.KIND: lambda d: TruncatedNormal(mu=d["mu"], sigma=d["sigma"], lower=d["lower"],
                                                    upper=d["upper"]),
    Empirical.KIND: lambda d: Empirical(values=tuple(d["values"]),
                                        weights=None if d.get("weights") is None else tuple(d["weights"])),
    CorrelatedGaussian.KIND: lambda d: CorrelatedGaussian(
        mean_vector=tuple(d["mean_vector"]),
        covariance_matrix=tuple(tuple(row) for row in d["covariance_matrix"])),
    GaussianCopula.KIND: lambda d: GaussianCopula(
        marginals=tuple(distribution_from_dict(m) for m in d["marginals"]),
        correlation=tuple(tuple(row) for row in d["correlation"])),
}

DISTRIBUTION_KINDS = tuple(_DISTRIBUTION_BUILDERS)
"""Every ``kind`` string a serialized distribution may carry."""


def distribution_from_dict(data: Mapping) -> Distribution:
    """Rebuild a distribution from the dict its ``to_dict`` wrote."""
    if not isinstance(data, Mapping):
        raise UncertaintyError(f"a distribution must deserialize from a mapping, got {type(data).__name__}")
    kind = data.get("kind")
    builder = _DISTRIBUTION_BUILDERS.get(kind) if isinstance(kind, str) else None
    if builder is None:
        raise UncertaintyError(f"distribution kind {kind!r} is not one of {DISTRIBUTION_KINDS}")
    try:
        return builder(data)
    except KeyError as exc:
        raise UncertaintyError(f"{kind} distribution is missing the parameter {exc.args[0]!r}") from exc
