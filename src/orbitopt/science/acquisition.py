"""Acquisition functions for Bayesian optimization over a surrogate (E15-05).

Every function here is pure: it turns a fitted surrogate's mean and standard
deviation at a set of candidate points into a *score to maximise*. The mean is
always read in the sense the solver fits the surrogate in — the minimisation
sense of the E14 evaluator's objective — so a lower predicted objective is
better and every score below rises with both "how good the point looks" and
"how little we know about it". Nothing here knows about the problem, the
budget, or any solver; the E14 solver adapter owns those.

Three families, all on the same ``(mean, std)`` pair a Gaussian process returns:

* :func:`expected_improvement` — the expected drop below the incumbent, which
  vanishes where the surface is certain and not promising, and grows with both
  the promise and the uncertainty.
* :func:`probability_of_improvement` — how likely the point beats the incumbent
  at all; a greedy, purely-exploiting cousin of EI.
* :func:`upper_confidence_bound` — an optimism-bonus score ``beta * std - mean``
  where the tuning knob ``beta`` trades promise against uncertainty directly.

Constraints are handled the way a constrained GP-Bayesian-optimisation loop
handles them: a second surrogate is fitted to each residual and turned into a
probability that the constraint holds at the point —
:func:`inequality_feasibility` for ``residual <= allowance``,
:func:`equality_feasibility` for ``|residual| <= allowance`` — and the objective
score is multiplied by those probabilities. The residual convention is the E14
problem's own canonical one, so a residual within its allowance is feasible.

A model that reports no standard deviation (a polynomial, say) is treated as
certain: ``std is None`` is read as zero uncertainty everywhere.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.stats import norm

__all__ = [
    "ACQUISITIONS", "equality_feasibility", "expected_constrained_improvement", "expected_improvement",
    "inequality_feasibility", "probability_of_improvement", "acquisition", "upper_confidence_bound",
    "constraint_feasibility",
]

ACQUISITIONS = ("ei", "pi", "ucb")
"""The base objective scores :func:`acquisition` knows, keyed by the option value a solver passes."""

_MIN_STD = 1e-12
"""A standard deviation below this counts as certain: EI and PI fall back to the deterministic limit."""


def _as_score(mean: np.ndarray | Sequence[float], std: np.ndarray | Sequence[float] | None) -> tuple[np.ndarray, np.ndarray]:
    """Broadcast ``mean`` and ``std`` to equal-length float arrays; ``std is None`` becomes zeros."""
    mean = np.atleast_1d(np.asarray(mean, dtype=float))
    if std is None:
        return mean, np.zeros_like(mean)
    std = np.atleast_1d(np.asarray(std, dtype=float))
    if std.shape != mean.shape:
        std = np.broadcast_to(std, mean.shape).astype(float)
    return mean, std


def expected_improvement(mean: np.ndarray | Sequence[float], std: np.ndarray | Sequence[float] | None,
                         best: float, *, xi: float = 0.0) -> np.ndarray:
    """The expected improvement below ``best`` (minimisation sense) at each candidate.

    ``xi`` is an exploration margin: a candidate is scored against ``best - xi``,
    so a positive ``xi`` rewards points that are not just better than the
    incumbent but better by at least ``xi``. Where the surrogate is certain
    (``std`` below ``_MIN_STD``) the improvement is deterministic and EI is the
    positive part of that gap, so a certain in-improvement scores zero rather
    than a numerical artefact.
    """
    mean, std = _as_score(mean, std)
    best = float(best)
    xi = float(xi)
    certain = std <= _MIN_STD
    smooth = np.where(certain, 1.0, std)
    margin = best - xi - mean
    z = margin / smooth
    ei = margin * norm.cdf(z) + smooth * norm.pdf(z)
    ei = np.where(certain, np.maximum(margin, 0.0), ei)
    return np.where(np.isfinite(ei), ei, 0.0)


def probability_of_improvement(mean: np.ndarray | Sequence[float], std: np.ndarray | Sequence[float] | None,
                               best: float, *, xi: float = 0.0) -> np.ndarray:
    """The probability each candidate beats ``best - xi`` (minimisation sense).

    Greedy: it rewards only the chance of a better mean and ignores how much
    better, so it stops early once a point looks best. Certain points collapse to
    ``1`` when the mean beats the incumbent and ``0`` when it does not.
    """
    mean, std = _as_score(mean, std)
    margin = float(best) - float(xi) - mean
    certain = std <= _MIN_STD
    smooth = np.where(certain, 1.0, std)
    prob = norm.cdf(margin / smooth)
    prob = np.where(certain, (margin > 0.0).astype(float), prob)
    return np.where(np.isfinite(prob), prob, 0.0)


def upper_confidence_bound(mean: np.ndarray | Sequence[float], std: np.ndarray | Sequence[float] | None,
                           *, beta: float = 2.0) -> np.ndarray:
    """The optimistic-bound score ``beta * std - mean`` for a minimisation surrogate.

    Higher is more promising: a lower mean raises the score and so does a higher
    standard deviation, weighted by ``beta``. ``beta = 0`` is pure exploitation;
    a larger ``beta`` explores more. This is the confidence-bound form written for
    minimisation, so "upper confidence bound" names the bound on the *improvement*
    a point offers, not the objective value.
    """
    mean, std = _as_score(mean, std)
    return float(beta) * std - mean


def acquisition(name: str, mean: np.ndarray | Sequence[float], std: np.ndarray | Sequence[float] | None,
                *, best: float, beta: float = 2.0, xi: float = 0.0) -> np.ndarray:
    """The named base score (``"ei"``, ``"pi"`` or ``"ucb"``) at each candidate; ``ValueError`` otherwise.

    ``best`` is the incumbent objective, minimisation sense; it is required for
    EI and PI and ignored by UCB. ``beta`` tunes UCB and ``xi`` tunes the
    exploration margin of EI and PI.
    """
    key = str(name).lower()
    if key == "ei":
        return expected_improvement(mean, std, best, xi=xi)
    if key == "pi":
        return probability_of_improvement(mean, std, best, xi=xi)
    if key == "ucb":
        return upper_confidence_bound(mean, std, beta=beta)
    raise ValueError(f"unknown acquisition {name!r}; expected one of {list(ACQUISITIONS)}")


def inequality_feasibility(mean: np.ndarray | Sequence[float], std: np.ndarray | Sequence[float] | None,
                           allowance: float) -> np.ndarray:
    """The probability each residual (surrogate mean/std) is at most ``allowance``.

    This is ``Phi((allowance - mean) / std)``, the Gaussian chance the true
    residual lies under the E14 allowance. A certain point is ``1`` when its
    mean holds and ``0`` when it does not. The residual follows the E14 canonical
    convention, so "at most the allowance" is "feasible".
    """
    mean, std = _as_score(mean, std)
    allowance = float(allowance)
    certain = std <= _MIN_STD
    smooth = np.where(certain, 1.0, std)
    prob = norm.cdf((allowance - mean) / smooth)
    prob = np.where(certain, (mean <= allowance).astype(float), prob)
    return np.clip(np.where(np.isfinite(prob), prob, 0.0), 0.0, 1.0)


def equality_feasibility(mean: np.ndarray | Sequence[float], std: np.ndarray | Sequence[float] | None,
                         allowance: float) -> np.ndarray:
    """The probability each residual (surrogate mean/std) lies within ``|residual| <= allowance``.

    ``Phi((allowance - mean) / std) - Phi((-allowance - mean) / std)``: the mass
    inside the E14 equality band. A certain point is ``1`` when its mean is inside
    the band and ``0`` when it is outside.
    """
    mean, std = _as_score(mean, std)
    allowance = float(allowance)
    certain = std <= _MIN_STD
    smooth = np.where(certain, 1.0, std)
    upper = norm.cdf((allowance - mean) / smooth)
    lower = norm.cdf((-allowance - mean) / smooth)
    prob = upper - lower
    prob = np.where(certain, (np.abs(mean) <= allowance).astype(float), prob)
    return np.clip(np.where(np.isfinite(prob), prob, 0.0), 0.0, 1.0)


def constraint_feasibility(mean: np.ndarray | Sequence[float], std: np.ndarray | Sequence[float] | None,
                           allowance: float, *, equality: bool = False) -> np.ndarray:
    """The feasibility probability for one constraint: :func:`equality_feasibility` or :func:`inequality_feasibility`."""
    return equality_feasibility(mean, std, allowance) if equality else inequality_feasibility(mean, std, allowance)


def expected_constrained_improvement(mean: np.ndarray | Sequence[float], std: np.ndarray | Sequence[float] | None,
                                     best: float, constraint_means: Sequence[Sequence[float]],
                                     constraint_stds: Sequence[Sequence[float] | None],
                                     allowances: Sequence[float], *, equalities: Sequence[bool],
                                     name: str = "ei", beta: float = 2.0, xi: float = 0.0) -> np.ndarray:
    """The objective acquisition times the probability every constraint holds, per candidate.

    ``constraint_means`` and ``constraint_stds`` are one row per constraint, each
    the fitted residual surrogate's prediction at every candidate; ``allowances``
    and ``equalities`` are one entry per constraint, the E14 allowance and whether
    the constraint is an equality. The product is taken over constraints, which
    treats them as conditionally independent under their own surrogates — a
    deliberate, documented approximation rather than a joint model. A candidate no
    constraint model can call feasible scores zero, so it is never chosen.
    """
    score = acquisition(name, mean, std, best=best, beta=beta, xi=xi)
    for con_mean, con_std, allowance, equality in zip(constraint_means, constraint_stds, allowances, equalities):
        score = score * constraint_feasibility(con_mean, con_std, allowance, equality=equality)
    return score
