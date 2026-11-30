"""Deterministic recovery when a surrogate fit refuses to happen (E15C-04).

A budgeted campaign asks for one surrogate fit per step and the fit can answer
``SurrogateFitError``. The cause is measured, not guessed. The failing cell of
E15-10 (``al-physics``, budget 15, seed 8) reached twelve observations whose
featurized rows spanned 0.04 of a dimension while sitting 24 units off the
origin. Its one restart (the frozen protocol allows one) started at a finite
likelihood of 314.9, spent 260 evaluations pushing the signal standard deviation
to 89.6 and the noise to its floor, and came back ``ABNORMAL`` with the
objective sitting on the penalty wall — 1e9 — while the *returned* point
re-evaluates to a finite −47.1. ``_fit_hyperparameters`` gates on what the
optimizer reports, so the restart was discarded, and with one restart there was
no other: the campaign died at its twelfth step.

Two things about that point matter for where the fix belongs. Re-centring the
design on its own mean makes the same twelve points fit, so the failure sits on a
numerical knife-edge rather than on a dataset that is obviously hopeless. And the
posterior at the discarded point claims a latent standard deviation of 0 to
0.02 K on data that spans 1.59 K — twelve near-collinear points as a near-exact
interpolator. Accepting it would have kept a campaign alive on a surrogate that
has stopped believing it could be wrong, and for the active-learning arm, which
buys nothing but information, an information gain of essentially zero means it
stops learning anyway.

So the fitter is left alone — its results are frozen evidence — and the recovery
is taken at the policy layer, where it is recorded. Two policies, chosen by the
caller:

* ``"raise"`` — the error propagates unchanged, so the caller records a typed
  failure of its own;
* ``"regularized-gp"`` (the default) — a second fit that cannot repeat the
  failure, because nothing about it is searched: the amplitude is pinned at one
  standard deviation of the standardized target, a noise floor is pinned as a
  ridge, and the length scale is the design's own median pairwise distance, so
  the kernel reads the data at the scale the data actually has. No optimizer
  means no penalty wall; with every hyperparameter fixed the only thing left
  that can fail is the Cholesky, and the jitter ladder has a wide margin on a
  covariance whose diagonal is 1.0 and whose ridge is 2.5e-3.

The fallback is conservative by construction — one standard deviation of the
data in latent uncertainty at every point the campaign has not visited. That is
the honest reading of twelve collinear points, and it keeps the loop buying
information instead of stalling on an exception.

Every recovery is recorded as a :class:`SurrogateFitEvent`: what was asked for,
how the data was conditioned, what the fit said, what the fallback used. The
record is the point of the exercise. A mean regret that quietly drops the cells
where the surrogate gave up is a selection bias, and the event is what lets the
report separate *regret conditional on completing* from the *completion rate*
that has to be printed beside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np

from ..errors import SurrogateFitError
from .design import SurrogateDataset
from .gp import LENGTH_SCALE_BOUNDS, GaussianProcess, GaussianProcessFit

RECOVERY_RAISE = "raise"
"""Let ``SurrogateFitError`` propagate: the campaign records a typed failure instead of a fallback."""

RECOVERY_FALLBACK = "regularized-gp"
"""Fit the pinned, optimizer-free regularized Gaussian process instead."""

RECOVERY_POLICIES = (RECOVERY_FALLBACK, RECOVERY_RAISE)
"""The policies :func:`fit_with_recovery` accepts."""

FALLBACK_SIGNAL_STD = 1.0
"""The fallback amplitude, in standard deviations of the standardized target: one, because nothing was fitted."""

FALLBACK_NOISE_STD = 0.05
"""The fallback noise floor, in standard deviations of the target: a ridge that keeps the covariance factorable."""


@dataclass(frozen=True)
class SurrogateFitEvent:
    """One surrogate fit that failed, and what the campaign did about it.

    ``conditioning`` holds the data facts the failure turned on — the design's
    condition number and per-column spread, its median pairwise distance, the
    target's own scale — so a reviewer can tell an ill-conditioned dataset from
    a broken model without re-running the cell. ``fallback`` holds what the
    recovery actually used, and is ``None`` only under the ``raise`` policy,
    where no substitute was fitted.
    """

    stage: str
    requested: str
    kernel: str
    restarts: int
    points: int
    dimension: int
    policy: str
    reason: str
    conditioning: dict[str, float]
    step: int | None = None
    fallback: dict[str, Any] | None = None

    def to_dict(self) -> dict:
        return {"stage": self.stage, "requested": self.requested, "kernel": self.kernel,
                "restarts": int(self.restarts), "points": int(self.points), "dimension": int(self.dimension),
                "policy": self.policy, "reason": self.reason, "step": self.step,
                "conditioning": dict(self.conditioning),
                "fallback": None if self.fallback is None else dict(self.fallback)}


def describe_conditioning(design: np.ndarray, target: Sequence[float] | np.ndarray) -> dict[str, float]:
    """How badly conditioned this fit's data is: spread, conditioning, and the target's own scale.

    ``condition_number`` is of the mean-centred design, so it says what the
    surrogate sees rather than how far the box sits from the origin;
    ``median_pairwise_distance`` is the design's own characteristic length, which
    is also what the fallback pins its length scale to.
    """
    rows = np.atleast_2d(np.asarray(design, dtype=float))
    y = np.asarray(target, dtype=float).reshape(-1)
    centred = rows - rows.mean(axis=0)
    spread = np.std(rows, axis=0)
    distance = np.sqrt(squared_pairwise(centred))
    off = ~np.eye(rows.shape[0], dtype=bool)
    return {
        "condition_number": _condition_number(centred),
        "min_column_std": float(np.min(spread)) if spread.size else 0.0,
        "max_column_std": float(np.max(spread)) if spread.size else 0.0,
        "median_pairwise_distance": _finite(float(np.median(distance[off])) if off.any() else 0.0),
        "target_mean": _finite(float(np.mean(y)) if y.size else 0.0),
        "target_std": _finite(float(np.std(y)) if y.size else 0.0),
    }


def squared_pairwise(rows: np.ndarray) -> np.ndarray:
    """``sum_j (rows_ij - rows_kj)^2`` for every pair, by the direct difference, not the expanded norm."""
    diff = np.atleast_2d(rows)[:, None, :] - np.atleast_2d(rows)[None, :, :]
    return np.einsum("ijk,ijk->ij", diff, diff)


def fallback_length_scale(design: np.ndarray) -> float:
    """The design's median pairwise distance, inside the bounds a fitted length scale would have kept."""
    conditioning = describe_conditioning(design, np.zeros(np.atleast_2d(design).shape[0]))
    length = conditioning["median_pairwise_distance"]
    if not length > 0.0:
        length = LENGTH_SCALE_BOUNDS[0]
    return float(min(max(length, LENGTH_SCALE_BOUNDS[0]), LENGTH_SCALE_BOUNDS[1]))


def regularized_gp(design: np.ndarray, kernel: str = "rbf") -> GaussianProcess:
    """The fallback surrogate: a Gaussian process with every hyperparameter pinned from the data.

    Nothing here is searched, which is why it cannot fail the way a fitted one
    can — see the module docstring. ``length_scale`` comes from the design's own
    spread (a scalar over the inputs, since a degenerate design has no per-input
    information to trust), the amplitude is one standard deviation of the
    standardized target, and the noise floor is a ridge.
    """
    return GaussianProcess(kernel=kernel, length_scale=fallback_length_scale(design),
                           signal_std=FALLBACK_SIGNAL_STD, noise_std=FALLBACK_NOISE_STD, restarts=1)


def fit_with_recovery(dataset: SurrogateDataset, *, kernel: str = "rbf", restarts: int = 1, seed: int = 0,
                      stage: str = "", policy: str = RECOVERY_FALLBACK,
                      step: int | None = None) -> tuple[GaussianProcessFit, SurrogateFitEvent | None]:
    """Fit the surrogate the campaign asked for; on ``SurrogateFitError`` apply the recovery policy.

    Returns the fit and the recovery event, the event being ``None`` whenever the
    primary fit succeeded. ``"raise"`` lets the original error propagate;
    ``"regularized-gp"`` refits on :func:`regularized_gp` and records what it
    substituted. When even the fallback cannot be fitted the error that comes out
    names both attempts, so a recorded failure says what was tried.
    """
    if policy not in RECOVERY_POLICIES:
        raise SurrogateFitError(f"unknown surrogate recovery policy {policy!r}; expected {RECOVERY_POLICIES}")
    model = GaussianProcess(kernel=kernel, restarts=int(restarts), seed=int(seed))
    try:
        return model.fit(dataset), None
    except SurrogateFitError as failure:
        if policy == RECOVERY_RAISE:
            raise
        event = SurrogateFitEvent(stage=stage, requested=model.label, kernel=kernel, restarts=int(restarts),
                                  points=int(dataset.design.shape[0]), dimension=int(dataset.window.dimension),
                                  policy=policy, reason=str(failure), step=step,
                                  conditioning=describe_conditioning(dataset.design, dataset.y))
        fallback = regularized_gp(dataset.design, kernel)
        try:
            fitted = fallback.fit(dataset)
        except SurrogateFitError as second:
            raise SurrogateFitError(f"{event.requested}: {event.reason}; and the regularized fallback "
                                    f"({fallback.label}) failed too: {second}") from None
        event = _with_fallback(event, fitted)
        return fitted, event


def _with_fallback(event: SurrogateFitEvent, fitted: GaussianProcessFit) -> SurrogateFitEvent:
    """The same event, now carrying what the fallback actually used."""
    return replace(event, fallback=fitted.hyperparameters())


def _condition_number(rows: np.ndarray) -> float:
    """The design's conditioning, capped at the limit the arithmetic itself can resolve.

    An exactly rank-deficient design has an infinite condition number, which is a
    true statement and an unusable one in a JSON trace; measuring against the
    singular-value floor the factorization could distinguish anyway gives the
    number the fit actually has to live with, and keeps it finite.
    """
    if rows.shape[0] < 2:
        return 1.0
    values = np.linalg.svd(rows, compute_uv=False)
    floor = float(values[0]) * np.finfo(float).eps * max(rows.shape)
    return float(values[0] / max(float(values[-1]), floor))


def _finite(value: float) -> float:
    """The value as a float, ``0.0`` for anything that is not a number: a trace field is never NaN."""
    number = float(value)
    return number if math.isfinite(number) else 0.0
