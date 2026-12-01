"""Grouped (hierarchical) paired statistics: the unit of independence is a run, not a fold (E15C-06).

The E15-04 comparison pooled every per-fold and per-point error difference across
models and seeds into one Wilcoxon signed-rank test. That test is descriptive —
its p-value is optimistically small — because the pooled observations are not
independent: the folds of one cross-validation share one sample, and the points of
one out-of-fold error vector share one model fit. What *is* independent, across a
study, is a paired run: one model, one seed, one shared master sample. Two runs
share nothing; two folds of one run share everything but the held-out block.

This module tests at that level. Differences are aggregated to one signed
statistic per group (the group's mean, in the output's unit — the same sign
convention the study uses: ``physics - raw``), and the two-sided p-value comes
from a sign-flip permutation over the group aggregates: under the null of no
arm difference the within-group noise is symmetric, so each group's aggregate is
equally likely to carry either sign, and flipping all ``m`` signs independently
enumerates the reference distribution. Monte-Carlo replicates keep the test
feasible; the p-value carries the permutation's add-one floor, so an exact
"every group moved the same way" reports ``2 / (B + 1)`` rather than zero.

The interval is a percentile bootstrap over groups — resampling the *runs*, which
are the exchangeable units — never the pooled observations, so a study with many
correlated folds per run does not claim a spuriously narrow interval.

Every knob that could game the test is fixed in the open: equal weight per group
(a run counts once no matter how many folds it has), two-sided, add-one
smoothing, and a documented default seed, so two runs of the same study agree to
the last reported digit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .errors import StatsError

SIGN_FLIP_REPLICATES = 20000
"""Monte-Carlo sign-flips drawn for the grouped permutation p-value; the add-one floor is 2 / (B + 1)."""

BOOTSTRAP_RESAMPLES = 10000
"""Group resamplings drawn for the bootstrap interval on the mean of group means."""

DEFAULT_TEST_SEED = 20261129
"""The seed the permutation and bootstrap draw from by default, so a p-value is reproducible."""

GROUPED_METHOD = "two-sided grouped sign-flip permutation over group-mean differences"
"""What :func:`grouped_paired_test` does, in the words a report prints beside the p-value."""


def group_aggregates(differences: Sequence[float] | np.ndarray, groups: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per-group mean difference and group size, groups in sorted-label order.

    ``differences`` and ``groups`` must be the same length; a group contributes
    once, at its mean, no matter how many observations it holds.
    """
    values = np.asarray(differences, dtype=float).reshape(-1)
    labels = np.asarray(list(groups), dtype=object).reshape(-1)
    if values.size != labels.size:
        raise StatsError(f"{values.size} differences but {labels.size} group labels")
    if values.size == 0:
        raise StatsError("a grouped paired test needs at least one difference")
    if not np.all(np.isfinite(values)):
        raise StatsError("a grouped paired test cannot hold a non-finite difference")
    _, inverse = np.unique(labels, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    values = values[order]
    bounds = np.flatnonzero(np.diff(inverse[order])) + 1
    counts = np.diff(np.concatenate(([0], bounds, [labels.size])))
    first = np.concatenate(([0], bounds))[:counts.size]
    means = np.add.reduceat(values, first) / counts
    return means.astype(float), counts.astype(int)


@dataclass(frozen=True)
class GroupedPaired:
    """A paired effect measured over groups: the mean of per-group means, its bootstrap interval, its permutation p.

    ``differences`` follow the study's sign convention (``physics - raw``), so a
    negative ``mean`` favours the physics arm. ``verdict`` reads interval and
    p-value together — a small median behind an unremarkable p-value is not a
    finding — and the verdict wording matches
    :class:`orbitopt.science.physics_features.PairedSample` so both tests sit in
    one table.
    """

    label: str
    n_groups: int
    n_observations: int
    mean: float
    median: float
    ci_low: float
    ci_high: float
    wins: int
    losses: int
    ties: int
    p_value: float | None
    unit_of_independence: str
    method: str = GROUPED_METHOD

    @property
    def verdict(self) -> str:
        """``better``, ``worse``, or ``no difference at this sample size`` for the physics arm."""
        if self.p_value is None or self.p_value > 0.05:
            return "no difference at this sample size"
        return "better" if self.mean < 0.0 else "worse"

    def to_dict(self) -> dict:
        return {"label": self.label, "method": self.method, "n_groups": self.n_groups,
                "n_observations": self.n_observations, "mean": self.mean, "median": self.median,
                "ci_low": self.ci_low, "ci_high": self.ci_high, "wins": self.wins, "losses": self.losses,
                "ties": self.ties, "p_value": self.p_value, "verdict": self.verdict,
                "unit_of_independence": self.unit_of_independence}


def _sign_flip_p(means: np.ndarray, observed: float, replicates: int, seed: int) -> float | None:
    """Two-sided grouped sign-flip p, or ``None`` when the groups carry no signal to flip."""
    if means.size == 0 or not np.any(np.abs(means) > 0.0):
        return None
    rng = np.random.default_rng(int(seed))
    extremes = 0
    drawn = 0
    chunk = max(1, 2 ** 22 // max(1, means.size))
    remaining = int(replicates)
    while remaining > 0:
        size = min(chunk, remaining)
        signs = np.where(rng.random((size, means.size)) < 0.5, -1.0, 1.0)
        flipped = signs @ means / means.size
        extremes += int(np.sum(np.abs(flipped) >= abs(observed) - 1e-15))
        drawn += size
        remaining -= size
    return (1.0 + extremes) / (drawn + 1.0)


def _group_bootstrap_ci(means: np.ndarray, resamples: int, seed: int) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of group means, resampling the groups themselves."""
    rng = np.random.default_rng(int(seed) + 1)
    m = means.size
    out = np.empty(int(resamples))
    chunk = max(1, 2 ** 22 // max(1, m))
    cursor = 0
    while cursor < resamples:
        size = min(chunk, resamples - cursor)
        idx = rng.integers(0, m, size=(size, m))
        out[cursor:cursor + size] = means[idx].mean(axis=1)
        cursor += size
    low, high = np.percentile(out, [2.5, 97.5])
    return float(low), float(high)


def grouped_paired_test(label: str, differences: Sequence[float] | np.ndarray, groups: Sequence[str],
                        unit_of_independence: str, replicates: int = SIGN_FLIP_REPLICATES,
                        resamples: int = BOOTSTRAP_RESAMPLES, seed: int = DEFAULT_TEST_SEED) -> GroupedPaired:
    """Test ``differences`` at the group level: one observation per group, the groups are the units.

    ``groups`` labels every difference with the run it came from (a model-seed
    pair, say); the test statistic is the mean of per-group means, the p-value a
    two-sided sign-flip permutation over the groups, and the interval a percentile
    bootstrap over the groups. ``unit_of_independence`` states, in the object and
    every report rendered from it, what a single observation of this test is —
    that sentence is the point of the module, not a decoration.
    """
    if int(replicates) < 1:
        raise StatsError(f"a sign-flip test needs at least 1 replicate, got {replicates}")
    if int(resamples) < 2:
        raise StatsError(f"a bootstrap interval needs at least 2 resamples, got {resamples}")
    means, counts = group_aggregates(differences, groups)
    if means.size < 2:
        raise StatsError(f"a permutation test needs at least 2 groups to permute, got {means.size}")
    observed = float(np.mean(means))
    low, high = _group_bootstrap_ci(means, int(resamples), int(seed))
    return GroupedPaired(label=label, n_groups=int(means.size), n_observations=int(counts.sum()),
                         mean=observed, median=float(np.median(means)), ci_low=low, ci_high=high,
                         wins=int(np.sum(means < 0.0)), losses=int(np.sum(means > 0.0)),
                         ties=int(np.sum(means == 0.0)),
                         p_value=_sign_flip_p(means, observed, int(replicates), int(seed)),
                         unit_of_independence=unit_of_independence)


def holm_adjust(p_values: dict[str, float | None]) -> dict[str, float | None]:
    """Holm step-down adjustment of a family of p-values, by name; ``None`` passes through unmolested.

    The family is whatever a study declared in advance — the headline grouped
    tests of its cases — and adjusting it here keeps the adjustment in the
    artifact instead of the prose. Adjusted values are monotone in the raw ones
    and capped at 1.
    """
    named = [(name, value) for name, value in p_values.items() if value is not None]
    if not named:
        return dict(p_values)
    if any(v < 0.0 or not math.isfinite(v) for _, v in named):
        raise StatsError("Holm adjustment cannot hold a negative or non-finite p-value")
    named.sort(key=lambda pair: pair[1])
    m = len(named)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, value) in enumerate(named):
        running = max(running, (m - rank) * value)
        adjusted[name] = min(1.0, running)
    return {name: adjusted[name] if value is not None else None for name, value in p_values.items()}
