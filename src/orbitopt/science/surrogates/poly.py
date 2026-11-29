"""Total-degree polynomial surrogates, with and without a penalty (E15-03).

Three registered models over one basis: ``poly-ols`` (least squares),
``poly-ridge`` (L2 penalty) and ``poly-lasso`` (L1 penalty). The basis is every
monomial of total degree 1 to ``degree`` in the normalized design coordinates,
so a degree-3 fit in five inputs has 55 terms; columns are centred and scaled
to unit variance before the penalty is applied, and the intercept is never
penalised. Ridge uses a penalty that scales with the number of rows, so the
same ``ridge`` value means the same shrinkage on 20 or 200 points.

All three share their uncertainty model, which is the one a linear model can
honestly claim: a single residual scale ``s`` times the square root of one plus
the point's effective leverage. That covers estimation variance in the fitted
coefficients and observation noise, and nothing else — a polynomial of the
wrong degree has bias no leverage term knows about, which is exactly the gap
the calibration report shows.

``poly-ols`` on a basis richer than the data returns the least-squares
minimum-norm solution rather than failing; its leverage is then computed with a
pseudo-inverse and underestimates how much the fit should not be trusted, which
is why the study reports the term count beside the score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Any, ClassVar, Sequence

import numpy as np

from ..errors import SurrogateFitError
from .base import Prediction, register_surrogate
from .design import DesignWindow, SurrogateDataset

PENALTIES = ("none", "ridge", "lasso")
"""The penalties the polynomial family knows: no penalty, L2, L1."""


def total_degree_terms(dimension: int, degree: int) -> tuple[tuple[int, ...], ...]:
    """Every monomial exponent in ``dimension`` variables of total degree 1 to ``degree``, lowest degree first.

    Deterministic order: within a degree, exponents come out in the order
    ``combinations_with_replacement`` produces them, so a term list round-trips
    into the same design matrix.
    """
    if dimension < 1 or degree < 1:
        raise SurrogateFitError(f"a polynomial needs at least one input and degree, got {dimension} and {degree}")
    terms: list[tuple[int, ...]] = []
    for power in range(1, degree + 1):
        seen: set[tuple[int, ...]] = set()
        for pick in combinations_with_replacement(range(dimension), power):
            exponent = [0] * dimension
            for index in pick:
                exponent[index] += 1
            key = tuple(exponent)
            if key not in seen:
                seen.add(key)
                terms.append(key)
    return tuple(terms)


def term_label(exponent: Sequence[int]) -> str:
    """A readable name for one monomial exponent, e.g. ``(1, 2, 0)`` is ``x0*x1^2``."""
    parts = [f"x{i}" if power == 1 else f"x{i}^{power}" for i, power in enumerate(exponent) if power]
    return "*".join(parts) or "1"


def _design(u: np.ndarray, terms: tuple[tuple[int, ...], ...]) -> np.ndarray:
    """The basis columns at unit-cube rows ``u``; column ``j`` is the product in ``terms[j]``."""
    out = np.ones((u.shape[0], len(terms)))
    for column, exponent in enumerate(terms):
        for index, power in enumerate(exponent):
            if power:
                out[:, column] *= u[:, index] ** power
    return out


@dataclass(frozen=True)
class PolynomialFit:
    """A fitted polynomial surrogate: the basis, the scaling it was centred on, and its residual scale.

    Fitted in the window's unit cube. ``coefficients`` multiply the
    ``center``/``scale``-standardized columns, ``leverage`` is the matrix the
    predictive variance is built from (``M^-1 Z'Z M^-1``, pseudo-inverse for an
    under-determined least-squares fit), and ``active`` marks the terms with a
    non-zero coefficient — every term for a full-rank unpenalized fit, the
    survivors for a lasso.
    """

    window: DesignWindow
    terms: tuple[tuple[int, ...], ...]
    center: np.ndarray
    scale: np.ndarray
    intercept: float
    coefficients: np.ndarray
    residual_std: float
    dof: float
    leverage: np.ndarray
    penalty: str
    lam: float | None
    active: tuple[bool, ...]

    def predict(self, design: np.ndarray) -> Prediction:
        """Mean and predictive standard deviation at unit-cube rows."""
        u = np.atleast_2d(np.asarray(design, dtype=float))
        basis = _design(u, self.terms)
        z = (basis - self.center) / self.scale
        mean = self.intercept + z @ self.coefficients
        leverage = np.einsum("ij,jk,ik->i", z, self.leverage, z)
        variance = (self.residual_std ** 2) * (1.0 + np.clip(leverage, 0.0, None))
        return Prediction(mean=mean, std=np.sqrt(np.clip(variance, 0.0, None)))

    def predict_si(self, inputs_si: np.ndarray) -> Prediction:
        """The same prediction at SI rows."""
        return self.predict(self.window.normalize(inputs_si))

    def hyperparameters(self) -> dict[str, Any]:
        """Degree, penalty, what was kept, the residual scale and the effective degrees of freedom."""
        return {"penalty": self.penalty, "degree": max(sum(term) for term in self.terms),
                "n_terms": len(self.terms), "n_active": int(sum(self.active)),
                "intercept": self.intercept, "residual_std": self.residual_std, "dof": self.dof,
                "lambda": self.lam,
                "active_terms": [term_label(term) for term, on in zip(self.terms, self.active) if on]}

    def standardized_coefficients(self) -> tuple[tuple[str, float], ...]:
        """``(term label, standardized coefficient)`` for every kept term, largest first."""
        rows = [(term_label(term), float(value)) for term, value, on in zip(self.terms, self.coefficients,
                                                                            self.active) if on]
        return tuple(sorted(rows, key=lambda row: -abs(row[1])))

    def to_dict(self) -> dict:
        """Everything a report needs about the fit, in JSON-safe scalars."""
        return {"penalty": self.penalty, "degree": max(sum(term) for term in self.terms), "n_terms": len(self.terms),
                "n_active": int(sum(self.active)), "intercept": self.intercept, "lambda": self.lam,
                "residual_std": self.residual_std, "dof": self.dof,
                "active_terms": [term_label(term) for term, on in zip(self.terms, self.active) if on]}


def _scaled_basis(u: np.ndarray, terms: tuple[tuple[int, ...], ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The centred, unit-variance basis, its column means and its column scales."""
    basis = _design(u, terms)
    center = basis.mean(axis=0)
    scale = basis.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return (basis - center) / scale, center, scale


def _fit_polynomial(dataset: SurrogateDataset, degree: int, penalty: str,
                    lam: float) -> PolynomialFit:
    """Solve one penalized least-squares problem on the dataset's rows; shared by the three models."""
    if penalty not in PENALTIES:
        raise SurrogateFitError(f"polynomial penalty {penalty!r} is not one of {PENALTIES}")
    if not degree >= 1:
        raise SurrogateFitError(f"polynomial degree must be at least 1, got {degree}")
    terms = total_degree_terms(dataset.window.dimension, degree)
    z, center, scale = _scaled_basis(dataset.design, terms)
    y = dataset.y
    intercept = float(np.mean(y))
    centred = y - intercept
    n = float(dataset.n)
    weight = n * lam
    gram = z.T @ z
    if penalty == "none":
        inverse = np.linalg.pinv(gram)
        coefficients = inverse @ (z.T @ centred)
        dof = float(np.linalg.matrix_rank(z))
        leverage = inverse @ gram @ inverse
    elif penalty == "ridge":
        inverse = np.linalg.inv(gram + weight * np.eye(len(terms)))
        coefficients = inverse @ (z.T @ centred)
        dof = float(np.trace(inverse @ gram))
        leverage = inverse @ gram @ inverse
    else:
        coefficients = _lasso_coefficients(gram, z.T @ centred, weight)
        dof = float(sum(value != 0.0 for value in coefficients))
        leverage = _active_leverage(gram, tuple(value != 0.0 for value in coefficients), weight)
    active = tuple(value != 0.0 for value in coefficients)
    residual = centred - z @ coefficients
    freedom = max(n - min(dof, n - 1.0), 1.0)
    return PolynomialFit(window=dataset.window, terms=terms, center=center, scale=scale, intercept=intercept,
                         coefficients=coefficients,
                         residual_std=float(np.sqrt(float(residual @ residual) / freedom)),
                         dof=dof, leverage=leverage, penalty=penalty, lam=lam if penalty != "none" else None,
                         active=active)


def _active_leverage(gram: np.ndarray, active: tuple[bool, ...], weight: float) -> np.ndarray:
    """``M^-1 Z'Z M^-1`` restricted to the kept columns, padded back to the full basis."""
    kept = np.asarray(active, dtype=bool)
    padded = np.zeros_like(gram)
    if not kept.any():
        return padded
    sub_inverse = np.linalg.inv(gram[np.ix_(kept, kept)] + weight * np.eye(int(kept.sum())))
    block = gram[np.ix_(kept, kept)]
    padded[np.ix_(kept, kept)] = sub_inverse @ block @ sub_inverse
    return padded


def _lasso_coefficients(gram: np.ndarray, correlation: np.ndarray, weight: float, sweeps: int = 5000) -> np.ndarray:
    """Lasso coefficients by cyclic coordinate descent on the Gram matrix.

    Cycles over the columns, replacing one coefficient at a time by its soft-thresholded
    optimum given the others. The Gram matrix is precomputed, which is the point: the
    work per sweep is one column of the Gram matrix, not one pass over the rows, so a
    55-term basis costs the same per sweep as a 35-row dataset would cost per column.
    Converges when a full sweep moves every coefficient by less than ``1e-8`` times the
    largest one; an all-zero solution is a legitimate answer, and reported as such.
    """
    coefficients = np.zeros(gram.shape[0])
    gradient = np.asarray(correlation, dtype=float).copy()
    diagonal = np.diag(gram)
    scale = float(np.max(np.abs(correlation))) or 1.0
    tolerance = 1e-8 * scale
    for _ in range(sweeps):
        moved = 0.0
        for column in range(gram.shape[0]):
            old = coefficients[column]
            peak = gradient[column] + diagonal[column] * old
            replacement = math.copysign(max(abs(peak) - weight, 0.0), peak) / diagonal[column]
            if replacement != old:
                gradient -= gram[:, column] * (replacement - old)
                coefficients[column] = replacement
                moved = max(moved, abs(replacement - old))
        if moved < tolerance:
            break
    return coefficients


@register_surrogate
@dataclass(frozen=True)
class PolynomialOLS:
    """Total-degree polynomial by least squares; no penalty, so it is the honest baseline for the two that have one."""

    degree: int = 2
    surrogate_name: ClassVar[str] = "poly-ols"

    @property
    def label(self) -> str:
        return f"poly-ols(degree={self.degree})"

    def fit(self, dataset: SurrogateDataset) -> PolynomialFit:
        return _fit_polynomial(dataset, self.degree, "none", 0.0)


@register_surrogate
@dataclass(frozen=True)
class PolynomialRidge:
    """Total-degree polynomial with an L2 penalty that scales with the row count."""

    degree: int = 3
    ridge: float = 1e-3
    surrogate_name: ClassVar[str] = "poly-ridge"

    def __post_init__(self):
        if not self.ridge > 0.0:
            raise SurrogateFitError(f"the ridge penalty must be positive, got {self.ridge!r}")

    @property
    def label(self) -> str:
        return f"poly-ridge(degree={self.degree}, ridge={self.ridge:g})"

    def fit(self, dataset: SurrogateDataset) -> PolynomialFit:
        return _fit_polynomial(dataset, self.degree, "ridge", float(self.ridge))


@register_surrogate
@dataclass(frozen=True)
class PolynomialLasso:
    """Total-degree polynomial with an L1 penalty: the terms it keeps are reported, not just the score."""

    degree: int = 3
    lasso: float = 1e-2
    surrogate_name: ClassVar[str] = "poly-lasso"

    def __post_init__(self):
        if not self.lasso > 0.0:
            raise SurrogateFitError(f"the lasso penalty must be positive, got {self.lasso!r}")

    @property
    def label(self) -> str:
        return f"poly-lasso(degree={self.degree}, lasso={self.lasso:g})"

    def fit(self, dataset: SurrogateDataset) -> PolynomialFit:
        return _fit_polynomial(dataset, self.degree, "lasso", float(self.lasso))
