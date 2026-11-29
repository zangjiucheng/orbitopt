"""Variance-based sensitivity: Sobol first-order and total indices from Saltelli's design (E15-07).

The estimators are Saltelli's (2010), computed from three model matrices: two
independent ``n x d`` samples ``A`` and ``B`` of the input distribution and, for
each input ``i``, a hybrid ``AB_i`` equal to ``A`` except that column ``i`` is
taken from ``B``. With the sample mean products as the base estimate,

    f0^2 = mean(fA) * mean(fB)
    Var  = 0.5 * mean((fB - fA)^2)
    S1_i = (mean(fB * fAB_i) - f0^2) / Var          (first-order)
    ST_i = mean((fA - fAB_i)^2) / (2 * Var)         (total, all effects)

Each index gets a percentile bootstrap interval over the ``n`` design rows
(rows are the exchangeable unit: every f-array value of a row shares the same
input vector, so rows are resampled together), at the level the caller asked
for. ``total >= first`` holds within the estimator's own error, not to the last
decimal, and the report says so rather than hiding the wiggle.

:func:`sobol_sensitivity` takes a plain callable from SI rows to values, so the
same estimator runs on the simulator (expensive, the ground truth) and on a
fitted metamodel (cheap, the accelerator) over the *same* design — a ranking
the two agree on is the cross-check the acceptance asks for, and the Ishigami
case's closed-form indices (``e15.ishigami``'s ``analytic_sobol``) are the
independent check no agreement between two estimators can replace.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from ..errors import ScienceError
from ..registry import ExperimentCase
from .distributions import InputUncertainty, SALTELLI_SAMPLER, conform_rows, saltelli_matrices

DEFAULT_BOOTSTRAP = 200
"""Bootstrap resamples per index interval."""

Model = Callable[[np.ndarray], np.ndarray]
"""A model for sensitivity analysis: SI rows ``(n, d)`` in, one value per row out."""


def case_model(experiment: ExperimentCase, fidelity: str | None = None,
               output: str | None = None, names: Sequence[str] | None = None) -> Model:
    """A registered case as a sensitivity model: conform rows to the contract, evaluate, take one output."""
    model = experiment.contract
    if fidelity is None:
        fidelity = model.fidelities[0]
    if fidelity not in model.fidelities:
        raise ScienceError(f"{model.model_id} declares no fidelity {fidelity!r}")
    if output is None:
        output = model.outputs[0].name
    if output not in {f.name for f in model.outputs}:
        raise ScienceError(f"{model.model_id} declares no output {output!r}")
    wanted = tuple(names) if names is not None else tuple(f.name for f in model.inputs)

    def run(rows: np.ndarray) -> np.ndarray:
        conformed = conform_rows(rows, experiment, list(wanted))
        return np.array([float(experiment.evaluate({name: float(conformed[row, column])
                                                    for column, name in enumerate(wanted)},
                                                   fidelity).outputs[output])
                         for row in range(conformed.shape[0])])
    return run


def surrogate_model(fitted, names: Sequence[str], experiment: ExperimentCase | None = None) -> Model:
    """A fitted metamodel as a sensitivity model: its SI mean surface, conformed like a direct run.

    Sensitivity is computed on the metamodel's *mean* surface: the question is
    how the surface it believes in distributes variance, not how uncertain the
    metamodel is about that belief (the surrogate variance has its own report
    in :mod:`orbitopt.science.uq.propagate`).
    """
    wanted = tuple(names)

    def run(rows: np.ndarray) -> np.ndarray:
        if experiment is not None:
            rows = conform_rows(rows, experiment, list(wanted))
        return fitted.predict_si(np.atleast_2d(np.asarray(rows, dtype=float))).mean
    return run


@dataclass(frozen=True)
class SobolIndices:
    """First-order and total Sobol indices for every input, with bootstrap intervals and a ranking.

    ``first``/``total`` and the interval pairs are aligned with ``names``;
    ``ranking`` orders the names by total index, most influential first. The
    ``variance`` and ``mean`` columns are the estimator's own global Monte
    Carlo facts from the same design, so a report can put the propagation and
    the sensitivity side by side without a second run.
    """

    names: tuple[str, ...]
    first: tuple[float, ...]
    total: tuple[float, ...]
    first_ci: tuple[tuple[float, float], ...]
    total_ci: tuple[tuple[float, float], ...]
    level: float
    mean: float
    variance: float
    n: int
    evaluations: int
    sampler: str
    seed: int

    @property
    def ranking(self) -> tuple[str, ...]:
        """Input names by total index, most influential first."""
        return tuple(name for _, name in sorted(zip(self.total, self.names), reverse=True))

    def to_dict(self) -> dict:
        return {"names": list(self.names),
                "first": {name: value for name, value in zip(self.names, self.first)},
                "total": {name: value for name, value in zip(self.names, self.total)},
                "first_ci": {name: [lo, hi] for name, (lo, hi) in zip(self.names, self.first_ci)},
                "total_ci": {name: [lo, hi] for name, (lo, hi) in zip(self.names, self.total_ci)},
                "level": self.level, "mean": self.mean, "variance": self.variance, "n": self.n,
                "evaluations": self.evaluations, "sampler": self.sampler, "seed": self.seed,
                "ranking": list(self.ranking)}


def _indices(fa: np.ndarray, fb: np.ndarray, fab: np.ndarray, columns: range) -> tuple[np.ndarray, np.ndarray]:
    """The Saltelli first-order and total estimates for one bootstrap replicate of the design rows."""
    variance = 0.5 * float(np.mean((fb - fa) ** 2))
    if variance <= 0.0:
        return np.full(len(columns), np.nan), np.full(len(columns), np.nan)
    f0_squared = float(np.mean(fa)) * float(np.mean(fb))
    first = np.array([(float(np.mean(fb * fab[:, i])) - f0_squared) / variance for i in columns])
    total = np.array([float(np.mean((fa - fab[:, i]) ** 2)) / (2.0 * variance) for i in columns])
    return first, total


def _percentile_interval(samples: np.ndarray, level: float) -> tuple[float, float]:
    alpha = (1.0 - level) / 2.0
    lo, hi = np.nanquantile(samples, (alpha, 1.0 - alpha))
    return float(lo), float(hi)


def sobol_sensitivity(model: Model, uncertainty: InputUncertainty, n: int, seed: int = 0,
                      bootstrap: int = DEFAULT_BOOTSTRAP, level: float = 0.95) -> SobolIndices:
    """First-order and total Sobol indices of ``model`` under ``uncertainty``, from ``2n`` base rows.

    The design costs ``(d + 2) * n`` evaluations: the A and B blocks and one
    hybrid per input. Bootstrap intervals resample whole design rows
    (``bootstrap`` of them, seeded apart from the design); pass 0 for point
    estimates only. ``ScienceError`` when the model's output has no variance to
    decompose — a constant answer has no ranking to report.
    """
    if not 0.0 < level < 1.0:
        raise ScienceError(f"interval level must be in (0, 1), got {level!r}")
    a, b = saltelli_matrices(uncertainty, int(n), int(seed))
    d = uncertainty.dimension
    hybrids = []
    for column in range(d):
        # A with column i taken from B: the first-order pair (fB, fAB_i) then shares
        # exactly column i, and the total pair (fA, fAB_i) shares everything but it.
        hybrid = a.copy()
        hybrid[:, column] = b[:, column]
        hybrids.append(hybrid)
    joined = np.vstack([a, b] + hybrids)
    answers = np.asarray(model(joined), dtype=float).reshape(-1)
    if answers.size != joined.shape[0] or not np.all(np.isfinite(answers)):
        raise ScienceError("the sensitivity model returned a non-finite or wrong-length answer")
    fa, fb = answers[:n], answers[n:2 * n]
    fab = answers[2 * n:].reshape(d, n).T
    if 0.5 * float(np.mean((fb - fa) ** 2)) <= 0.0:
        raise ScienceError("the model's output variance on this design is zero; there is no sensitivity to "
                           "rank")
    columns = range(d)
    first, total = _indices(fa, fb, fab, columns)
    first_ci: list[tuple[float, float]] = []
    total_ci: list[tuple[float, float]] = []
    if bootstrap >= 2:
        rng = np.random.default_rng(int(seed) + 1)
        first_draws = np.empty((int(bootstrap), d))
        total_draws = np.empty((int(bootstrap), d))
        for draw in range(int(bootstrap)):
            rows = rng.integers(0, int(n), size=int(n))
            f_draw, t_draw = _indices(fa[rows], fb[rows], fab[rows], columns)
            first_draws[draw], total_draws[draw] = f_draw, t_draw
        first_ci = [_percentile_interval(first_draws[:, column], level) for column in columns]
        total_ci = [_percentile_interval(total_draws[:, column], level) for column in columns]
    else:
        first_ci = [(math.nan, math.nan)] * d
        total_ci = [(math.nan, math.nan)] * d
    return SobolIndices(names=uncertainty.names, first=tuple(float(v) for v in first),
                        total=tuple(float(v) for v in total), first_ci=tuple(first_ci),
                        total_ci=tuple(total_ci), level=float(level), mean=float(np.mean(np.concatenate(
                            [fa, fb]))), variance=0.5 * float(np.mean((fb - fa) ** 2)), n=int(n),
                        evaluations=int(joined.shape[0]), sampler=SALTELLI_SAMPLER, seed=int(seed))
