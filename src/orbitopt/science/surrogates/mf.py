"""Multi-fidelity surrogates and cost-aware Bayesian optimisation on a contract's ladder (E15-06).

The contract already says what a model's fidelities *are* — a ladder, with the
reference the arbiter. This module asks the economic question: when a rung is
cheaper per evaluation and only slightly wrong, should the next evaluation be
bought there instead of at the top? Three pieces answer it:

* :func:`sample_ladder` draws **one** Latin-hypercube design and evaluates its
  leading rows at each rung, so the levels of a :class:`MultiFidelityDataset`
  observe strictly nested points and each level's ``source`` records the cost
  that level actually took;
* :class:`CoKriging` fits the AR(1) co-kriging chain over that ladder — a
  Gaussian process (the registry's ``gp``) on the cheapest rung, then a slope
  and a difference GP per higher rung — so one fit predicts *every* rung and
  the cheap data inform the expensive prediction; prediction conditions the
  joint linear model of coregionalisation, not just the staged recursion;
* :func:`run_bo` spends a budget given in the model's own compute units,
  sampling rungs by equalised weighted spend and buying each evaluation where
  EI on the top-rung posterior is largest, and stops when no rung fits; the
  recommendation is always an observation made at the top rung.

The budget counts *model* evaluations (the flops the evaluator reports), not
surrogate algebra: a BO comparison at equal simulation cost is a comparison of
what the sampler learned per flop, and the surrogate's own arithmetic is the
method's cost, not the physics'. The two arms of the comparison
(``multi_fidelity=True/False``) see identical initial top-rung data because
both draw their master design from the same seeded Latin hypercube; the
multi-fidelity arm's extra low-rung points are bought from the same budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm
from scipy.stats.qmc import LatinHypercube

from ..contract import check_domain, coerce_input
from ..cost import timed
from ..errors import ContractError, FidelityMismatchError, SurrogateError, SurrogateFitError
from ..registry import ExperimentCase
from .base import Prediction
from .design import LHS_SAMPLER, DatasetSource, DesignWindow, SurrogateDataset, design_window
from .gp import GaussianProcess, GaussianProcessFit, covariance
from .recovery import RECOVERY_FALLBACK, SurrogateFitEvent, fit_with_recovery

__all__ = ["BoCampaign", "BoStep", "CoKriging", "CoKrigingFit", "FidelityReport", "MultiFidelityDataset",
           "MultiFidelityStudy", "MultiPrediction", "acquisition_score", "expected_improvement",
           "measure_ladder", "multifidelity_study", "run_bo", "sample_ladder"]


# ------------------------------------------------------------------ the nested ladder dataset

@dataclass(frozen=True)
class MultiFidelityDataset:
    """One seeded design observed at several rungs of a contract's ladder: rows are nested prefixes.

    ``rungs`` maps a fidelity name to the ``SurrogateDataset`` of the leading
    ``n`` master design points evaluated at that rung, ``levels`` lists the rungs
    in ascending ladder order, and ``design_si`` is the master design itself;
    ``__post_init__`` verifies the prefix property (a higher rung saw exactly a
    leading block of the same points), which is what lets difference estimates
    like co-kriging's work on comparable points.
    """

    window: DesignWindow
    output: str
    levels: tuple[str, ...]
    rungs: Mapping[str, SurrogateDataset]
    design_si: np.ndarray

    def __post_init__(self):
        if not self.levels or len(set(self.levels)) != len(self.levels):
            raise SurrogateError("a multi-fidelity dataset needs distinct, non-empty levels")
        if set(self.rungs) != set(self.levels):
            raise SurrogateError("a multi-fidelity dataset needs one dataset per level and no extras")
        design = np.atleast_2d(np.asarray(self.design_si, dtype=float))
        if design.shape[1] != self.window.dimension:
            raise SurrogateError(f"master design rows have {design.shape[1]} inputs, window has "
                                 f"{self.window.dimension}")
        for level in self.levels:
            dataset = self.rungs[level]
            if dataset.source.fidelity != level or dataset.source.output != self.output:
                raise SurrogateError(f"rung {level}: dataset source says fidelity "
                                     f"{dataset.source.fidelity!r}, output {dataset.source.output!r}")
            if dataset.window.model_id != self.window.model_id:
                raise SurrogateError(f"rung {level}: dataset window is for {dataset.window.model_id}")
            if dataset.n > design.shape[0]:
                raise SurrogateError(f"rung {level} has {dataset.n} rows but the master design has "
                                     f"{design.shape[0]}")
            if not np.allclose(dataset.x_si, design[:dataset.n], rtol=0.0, atol=1e-9):
                raise SurrogateError(f"rung {level}: its rows are not the leading points of the master design")
        object.__setattr__(self, "design_si", design)

    @property
    def top_level(self) -> str:
        """The most expensive rung of this dataset, in ladder order."""
        return self.levels[-1]

    @property
    def n_by_level(self) -> dict[str, int]:
        """Rows per rung."""
        return {level: self.rungs[level].n for level in self.levels}

    @property
    def total_evaluations(self) -> int:
        """Evaluations across all rungs (not distinct points)."""
        return sum(dataset.n for dataset in self.rungs.values())

    @property
    def total_compute(self) -> float:
        """Model-reported compute spent producing the whole dataset."""
        return float(sum(dataset.source.compute_magnitude for dataset in self.rungs.values()))

    def to_dict(self) -> dict:
        return {"window": self.window.to_dict(), "output": self.output, "levels": list(self.levels),
                "rungs": {level: self.rungs[level].to_dict() for level in self.levels},
                "total_evaluations": self.total_evaluations, "total_compute": self.total_compute}


def sample_ladder(experiment: ExperimentCase, window: DesignWindow, points_by_level: Mapping[str, int],
                  seed: int = 0, output: str | None = None,
                  design_points: int | None = None) -> MultiFidelityDataset:
    """Evaluate one shared LHS design at each rung: ``points_by_level[f]`` leading points at rung ``f``.

    The master design is a single seeded Latin hypercube of ``design_points``
    rows (default ``max(points)``); every rung evaluates a leading prefix of it
    (integral inputs are rounded first, exactly as ``sample_design`` does), so
    levels share points and the prefix check inside
    :class:`MultiFidelityDataset` holds by construction. Pass an explicit
    ``design_points`` when two arms must draw the same master: the LHS stream
    depends on the sample size, so a shared size is what makes their top-rung
    initial rows identical. Each rung's ``source`` records the evaluations and
    wall clock that rung spent, which is where the report's per-fidelity cost
    column comes from.
    """
    model = experiment.contract
    if not points_by_level:
        raise SurrogateError("points_by_level names at least one rung")
    unknown = sorted(set(points_by_level) - set(model.fidelities))
    if unknown:
        raise FidelityMismatchError(f"{model.model_id} declares no fidelity {unknown[0]!r}; ladder: "
                                    f"{', '.join(model.fidelities)}")
    for level, count in points_by_level.items():
        if int(count) < 2:
            raise SurrogateError(f"rung {level} needs at least 2 points to fit anything, got {count}")
    if window.model_id != model.model_id:
        raise SurrogateError(f"window is for {window.model_id}, the case is {model.model_id}")
    if output is None:
        output = model.outputs[0].name
    if output not in {f.name for f in model.outputs}:
        raise ContractError(f"{model.model_id} declares no output {output!r}")
    n_master = int(design_points) if design_points is not None else max(int(c) for c in points_by_level.values())
    if n_master < max(int(c) for c in points_by_level.values()):
        raise SurrogateError("design_points must cover every rung's requested rows")
    if n_master < 2:
        raise SurrogateError("a ladder design needs at least 2 master points")
    cube = LatinHypercube(d=window.dimension, seed=int(seed)).random(n_master)
    design = window.denormalize(cube)
    for row in range(n_master):
        for column, name in enumerate(window.names):
            field = model.field(name)
            value = float(design[row, column])
            if field.kind == "integer":
                value = round(value / field.si_scale) * field.si_scale
            design[row, column] = coerce_input(field, value)
    rungs: dict[str, SurrogateDataset] = {}
    for level in model.fidelities:
        if level not in points_by_level:
            continue
        count = int(points_by_level[level])
        targets = np.empty(count)
        wall = 0.0
        compute = 0.0
        kind = "function_evaluations"
        for row in range(count):
            given = {name: float(design[row, column]) for column, name in enumerate(window.names)}
            evaluation, seconds = timed(lambda: experiment.evaluate(dict(given), level))
            targets[row] = float(evaluation.outputs[output])
            wall += seconds
            compute += float(evaluation.compute.magnitude)
            kind = evaluation.compute.kind
        rungs[level] = SurrogateDataset(
            window=window, x_si=design[:count].copy(), y=targets, indices=tuple(range(count)),
            source=DatasetSource(model_id=model.model_id, fidelity=level, output=output, sampler=LHS_SAMPLER,
                                 seed=int(seed), evaluations=count, wall_time_s=wall, compute_kind=kind,
                                 compute_magnitude=compute))
    return MultiFidelityDataset(window=window, output=output,
                                levels=tuple(l for l in model.fidelities if l in rungs), rungs=rungs,
                                design_si=design.copy())


# ------------------------------------------------------------------ the co-kriging chain

@dataclass(frozen=True)
class MultiPrediction:
    """One chained prediction: a ``Prediction`` per rung, at the same candidate rows."""

    levels: tuple[str, ...]
    means: tuple[np.ndarray, ...]
    stds: tuple[np.ndarray, ...]
    latent_stds: tuple[np.ndarray, ...]

    def prediction(self, level: str) -> Prediction:
        """The rung's own mean/std/latent-std triple."""
        index = self.levels.index(level)
        return Prediction(self.means[index], self.stds[index], self.latent_stds[index])


@dataclass(frozen=True)
class CoKriging:
    """AR(1) co-kriging over a fidelity ladder: ``gp`` on the cheapest rung, a slope and a difference GP per step up.

    For rungs ``l-1 -> l`` the fit takes ``rho_l`` as the least-squares slope
    of the rung's observations against the running prediction at the very
    points the rung saw and fits a ``GaussianProcess`` to the residual — the
    staged fit gives one GP per rung on its own scale. The mean decomposes as
    ``mu_l = rho_l * mu_{l-1} + mu_delta``; prediction then conditions all
    rungs' observations jointly (see :class:`CoKrigingFit`), so the variance
    is the joint posterior, not the staged sum. A dataset on a single rung
    degrades to the plain ``gp``.
    """

    kernel: str = "rbf"
    restarts: int = 3
    seed: int = 0

    @property
    def label(self) -> str:
        """What the report calls this model."""
        return f"cokriging({self.kernel})"

    def fit(self, observations: MultiFidelityDataset | Mapping[str, SurrogateDataset],
            levels: Sequence[str] | None = None) -> CoKrigingFit:
        """Fit the chain, ascending the ladder. ``observations`` is a ladder dataset or a rung dict."""
        if isinstance(observations, MultiFidelityDataset):
            rungs, order = dict(observations.rungs), list(observations.levels)
        else:
            rungs = dict(observations)
            order = list(levels) if levels is not None else sorted(rungs)
        if not order or any(level not in rungs for level in order):
            raise SurrogateError("co-kriging needs a dataset for every rung of the chain")
        window = rungs[order[0]].window
        fits: list[GaussianProcessFit] = []
        rhos: list[float] = []
        designs: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        column = np.array([1.0])  # loadings of the latents fitted so far, for the previous rung
        for index, level in enumerate(order):
            dataset = rungs[level]
            if dataset.n < 2:
                raise SurrogateError(f"rung {level}: {dataset.n} rows cannot fit a chain link (needs 2)")
            designs.append(np.atleast_2d(np.asarray(dataset.design, dtype=float)))
            targets.append(np.asarray(dataset.y, dtype=float))
            if index == 0:
                fits.append(GaussianProcess(kernel=self.kernel, restarts=self.restarts,
                                            seed=self.seed).fit(dataset))
                continue
            # AR(1) slope: regress the rung on the running *chained* mean of the
            # rung below (not on its difference GP — that slope is not a slope
            # of the response and blows up when the difference is a small offset).
            mu_low = sum(weight * fit.predict(dataset.design).mean
                         for weight, fit in zip(column, fits))
            denominator = float(mu_low @ mu_low)
            rho = float(mu_low @ dataset.y) / denominator if denominator > 1e-12 else 1.0
            rhos.append(rho)
            column = np.append(column * rho, 1.0)
            residual = SurrogateDataset(
                window=window, x_si=dataset.x_si, y=dataset.y - rho * mu_low,
                indices=dataset.indices, source=dataset.source)
            fits.append(GaussianProcess(kernel=self.kernel, restarts=self.restarts,
                                        seed=self.seed + index).fit(residual))
        return CoKrigingFit(window=window, levels=tuple(order), low_fit=fits[0],
                            rhos=tuple(rhos), delta_fits=tuple(fits[1:]),
                            rung_designs=tuple(designs), rung_targets=tuple(targets))


@dataclass(frozen=True)
class CoKrigingFit:
    """A fitted co-kriging chain: the base GP, the slopes, the difference GPs; predicts every rung.

    ``predict`` conditions the *whole* linear model of coregionalisation at
    once — every rung's observations jointly, with the cross-covariances the
    staged AR(1) recursion would have to ignore. That matters: the recursive
    variance ``rho^2 var_low + var_delta`` keeps the base rung's uncertainty
    even where the top rung has already looked, so the chain overexplains and
    a budgeted loop driven by it never stops exploring. The joint posterior
    shrinks top-rung uncertainty around top-rung observations like any honest
    GP does. Hyperparameters stay as the staged fits found them (one GP per
    rung on its own scale, slopes by least squares); the joint solve conditions
    them, it does not refit them.
    """

    window: DesignWindow
    levels: tuple[str, ...]
    low_fit: GaussianProcessFit
    rhos: tuple[float, ...]
    delta_fits: tuple[GaussianProcessFit, ...]
    rung_designs: tuple[np.ndarray, ...] = ()
    rung_targets: tuple[np.ndarray, ...] = ()

    def _latents(self) -> tuple[GaussianProcessFit, ...]:
        return (self.low_fit,) + self.delta_fits

    def _loadings(self) -> np.ndarray:
        """``a[t, l]`` — the coefficient of latent ``t`` (0 = base) in rung ``l``."""
        size = len(self.levels)
        a = np.zeros((size, size))
        a[0, 0] = 1.0
        for rung in range(1, size):
            rho = float(self.rhos[rung - 1])
            for latent in range(rung):
                a[latent, rung] = a[latent, rung - 1] * rho
            a[rung, rung] = 1.0
        return a

    def predict(self, design: np.ndarray) -> MultiPrediction:
        """Joint-posterior mean/std/latent-std per rung at unit-cube rows; ``std`` includes fitted noise."""
        if len(self.rung_designs) != len(self.levels) or len(self.rung_targets) != len(self.levels):
            raise SurrogateError("co-kriging needs every rung's training design and target")
        query = np.atleast_2d(np.asarray(design, dtype=float))
        latents = self._latents()
        a = self._loadings()
        rows = np.vstack([np.atleast_2d(d) for d in self.rung_designs])
        rung_of = np.concatenate([np.full(design_rows.shape[0], index)
                                  for index, design_rows in enumerate(self.rung_designs)]).astype(int)
        observed = np.concatenate([np.asarray(y, dtype=float) for y in self.rung_targets])
        noise_by_rung = np.array([latents[0].noise_std]
                                 + [fit.noise_std for fit in self.delta_fits], dtype=float)
        # Ladder rungs observe nested points: identical design rows appear in
        # several rungs, and a deterministic simulator drives the fitted noise
        # to (numerically) zero — the joint covariance is therefore close to
        # singular by construction. A nugget relative to the signal scale, and
        # jitter that scales with the covariance rather than with raw units,
        # keep the solve finite; without them alpha explodes and the posterior
        # mean is nonsense (measured: -5e6 on a 331 K problem).
        size = rows.shape[0]
        sigma = np.zeros((size, size))
        weights: list[np.ndarray] = []
        for latent, fit in enumerate(latents):
            weight = a[latent, rung_of]
            weights.append(weight)
            sigma += np.outer(weight, weight) * covariance(rows, rows, fit.kernel, fit.length_scale,
                                                           fit.signal_std)
        scale = max(float(np.mean(np.diag(sigma))), 1e-12)
        sigma[np.diag_indices(size)] += noise_by_rung[rung_of] ** 2 + (1e-3 * np.sqrt(scale)) ** 2
        residual = observed - np.concatenate(
            [sum(a[latent, rung] * fit.predict(self.rung_designs[rung]).mean
                 for latent, fit in enumerate(latents[:rung + 1]))
             for rung in range(len(self.levels))])
        factor = None
        for jitter in (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1):
            try:
                factor = cho_factor(sigma + jitter * scale * np.eye(size), lower=True, check_finite=False)
                break
            except Exception:
                continue
        if factor is None:
            raise SurrogateFitError("co-kriging: joint covariance is not factorable at any jitter")
        alpha = cho_solve(factor, residual, check_finite=False)
        means: list[np.ndarray] = []
        latent_stds: list[np.ndarray] = []
        stds: list[np.ndarray] = []
        for rung in range(len(self.levels)):
            staged = np.zeros(query.shape[0])
            prior = 0.0
            v = np.zeros((query.shape[0], size))
            for latent, fit in enumerate(latents[:rung + 1]):
                if a[latent, rung] == 0.0:
                    continue
                staged = staged + a[latent, rung] * fit.predict(query).mean
                prior += a[latent, rung] ** 2 * fit.signal_std ** 2
                v += a[latent, rung] * (covariance(query, rows, fit.kernel, fit.length_scale, fit.signal_std)
                                        * weights[latent][None, :])
            solved = cho_solve(factor, v.T, check_finite=False)
            variance = np.clip(prior - np.einsum("ij,ji->i", v, solved), 0.0, None)
            means.append(staged + v @ alpha)
            latent_stds.append(np.sqrt(variance))
            stds.append(np.sqrt(np.clip(variance + noise_by_rung[rung] ** 2, 0.0, None)))
        return MultiPrediction(levels=self.levels, means=tuple(means), stds=tuple(stds),
                               latent_stds=tuple(latent_stds))

    def predict_si(self, inputs_si: np.ndarray) -> MultiPrediction:
        """``predict`` for SI rows, normalised through the window first."""
        return self.predict(self.window.normalize(inputs_si))

    def hyperparameters(self) -> dict[str, Any]:
        """Per rung: the slope and the GP hyperparameters of whatever fitted that rung."""
        rows: dict[str, Any] = {self.levels[0]: dict(self.low_fit.hyperparameters(), role="base")}
        for index, level in enumerate(self.levels[1:]):
            rows[level] = dict(self.delta_fits[index].hyperparameters(), role="difference", rho=self.rhos[index])
        return rows

    def to_dict(self) -> dict:
        return {"levels": list(self.levels), "rhos": list(self.rhos), "hyperparameters": self.hyperparameters()}


# ------------------------------------------------------------------ acquisition

def expected_improvement(mean: np.ndarray, std: np.ndarray, incumbent: float, maximize: bool = False) -> np.ndarray:
    """Classic EI against an incumbent observation; rows with ``std <= 0`` score zero, never negative."""
    mu = np.asarray(mean, dtype=float)
    sigma = np.maximum(np.asarray(std, dtype=float), 0.0)
    shift = (mu - incumbent) if maximize else (incumbent - mu)
    z = np.divide(shift, sigma, out=np.zeros_like(shift), where=sigma > 1e-12)
    return np.where(sigma > 1e-12, shift * norm.cdf(z) + sigma * norm.pdf(z), 0.0)


def acquisition_score(mean: np.ndarray, std: np.ndarray, incumbent: float, level_cost: float,
                      cost_power: float = 1.0, maximize: bool = False) -> np.ndarray:
    """``EI / cost^power``: the improvement a flop spent on this rung is expected to buy."""
    if level_cost <= 0.0:
        raise SurrogateError(f"rung cost must be positive to divide by, got {level_cost}")
    return expected_improvement(mean, std, incumbent, maximize) / level_cost ** cost_power


# ------------------------------------------------------------------ the budgeted optimisation loop

@dataclass(frozen=True)
class BoStep:
    """One budgeted evaluation: where it was bought, what it cost, what it scored, what it improved."""

    step: int
    level: str
    inputs_si: tuple[float, ...]
    value: float
    compute_magnitude: float
    wall_s: float
    spent_after: float
    incumbent: float
    score: float

    def to_dict(self) -> dict:
        return {"step": self.step, "level": self.level, "inputs_si": list(self.inputs_si), "value": self.value,
                "compute_magnitude": self.compute_magnitude, "wall_s": self.wall_s,
                "spent_after": self.spent_after, "incumbent": self.incumbent, "score": self.score}


@dataclass(frozen=True)
class BoCampaign:
    """A finished budgeted optimisation: every step, the spent budget, and the top-rung recommendation.

    ``surrogate_events`` holds every rung fit that refused and what the recovery
    policy substituted (E15C-04), so a study can report how much of its spend sat
    behind a fallback surrogate.
    """

    model_id: str
    output: str
    multi_fidelity: bool
    seed: int
    budget: float
    spent: float
    levels: tuple[str, ...]
    initial_by_level: Mapping[str, int]
    steps: tuple[BoStep, ...]
    evaluations_by_level: Mapping[str, int]
    recommendation: Mapping[str, Any]
    stop_reason: str
    surrogate_events: tuple[SurrogateFitEvent, ...] = ()

    @property
    def best_value(self) -> float:
        """The best value observed at the top rung — the recommendation's value."""
        return float(self.recommendation["value"])

    @property
    def best_inputs_si(self) -> tuple[float, ...]:
        """Where that value was observed, in SI."""
        return tuple(self.recommendation["inputs_si"])

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "output": self.output, "multi_fidelity": self.multi_fidelity,
                "seed": self.seed, "budget": self.budget, "spent": self.spent, "levels": list(self.levels),
                "initial_by_level": {k: int(v) for k, v in self.initial_by_level.items()},
                "steps": [step.to_dict() for step in self.steps],
                "evaluations_by_level": {k: int(v) for k, v in self.evaluations_by_level.items()},
                "recommendation": dict(self.recommendation), "stop_reason": self.stop_reason,
                "surrogate_events": [event.to_dict() for event in self.surrogate_events]}


class _RungLedger:
    """One rung's accumulating observations and the cost measured for them; the loop's working state."""

    def __init__(self, window: DesignWindow, model_id: str, output: str, level: str, seed: int):
        self.window = window
        self.model_id = model_id
        self.output = output
        self.level = level
        self.seed = seed
        self.x_si: list[np.ndarray] = []
        self.y: list[float] = []
        self.wall_s = 0.0
        self.compute = 0.0
        self.kind = "function_evaluations"

    def record(self, x_si: np.ndarray, value: float, seconds: float, evaluation) -> float:
        """Append one observation, book its measured cost, and return the compute spent."""
        self.x_si.append(np.asarray(x_si, dtype=float))
        self.y.append(float(value))
        self.wall_s += seconds
        self.compute += float(evaluation.compute.magnitude)
        self.kind = evaluation.compute.kind
        return float(evaluation.compute.magnitude)

    def absorb(self, dataset: SurrogateDataset) -> None:
        """Fold a sampled design's rows and booked cost into the ledger."""
        self.x_si.extend(dataset.x_si[i] for i in range(dataset.n))
        self.y.extend(float(v) for v in dataset.y)
        self.wall_s += dataset.source.wall_time_s
        self.compute += dataset.source.compute_magnitude
        self.kind = dataset.source.compute_kind

    @property
    def best(self) -> tuple[int, float]:
        """Position and value of the ledger's best (lowest) observation."""
        position = int(np.argmin(self.y))
        return position, float(self.y[position])

    def dataset(self) -> SurrogateDataset:
        """The ledger as a ``SurrogateDataset``, so the chain can fit on it."""
        return SurrogateDataset(
            window=self.window, x_si=np.array(self.x_si, dtype=float), y=np.array(self.y, dtype=float),
            indices=tuple(range(len(self.y))),
            source=DatasetSource(model_id=self.model_id, fidelity=self.level, output=self.output,
                                 sampler="bo", seed=self.seed, evaluations=len(self.y), wall_time_s=self.wall_s,
                                 compute_kind=self.kind, compute_magnitude=self.compute))


def run_bo(experiment: ExperimentCase, window: DesignWindow, points_by_level: Mapping[str, int],
           budget: float, level_cost: Mapping[str, float], seed: int = 0, multi_fidelity: bool = True,
           output: str | None = None, cost_power: float = 0.5, candidates: int = 256,
           max_steps: int = 128, restarts: int = 2, design_points: int | None = None,
           exploit_penalty: float = 0.0, fit_recovery: str = RECOVERY_FALLBACK) -> BoCampaign:
    """Spend ``budget`` (in the evaluator's own compute units) minimising ``output`` over ``window``.

    Both arms start from the same seeded LHS at the top rung (``points_by_level``
    names the initial rows per rung; the single-fidelity arm passes the top rung
    only). Each step picks the *least-spent affordable rung* under the weighting
    ``compute_so_far / cost^cost_power`` — cost-aware sampling that drives every
    rung toward an equal weighted share of the budget (``0.5`` is the square-root
    weighting that makes expensive rungs earn their price; ``0`` would demand
    strictly equal flop shares) — scores a fresh candidate pool by EI on the
    chain's **top-rung** posterior (cheap rungs inform the top rung through the
    fitted slopes, so a coarse purchase is chosen where it sharpens the fine
    prediction), buys that point, and invalidates the chain above the rung it
    fed. The loop stops when no rung fits the remaining budget; the
    recommendation is the best observation made at the top rung — the acceptance
    rule that low rungs may steer the search but never stand as its result.

    Raw ``EI / cost`` joint selection (``acquisition_score``) was tried first
    and rejected: at a 1:30 cost ratio it bought only the cheapest rung, the
    top-rung incumbent never moved, and the arm stopped with 60 % of its budget
    unspent. Equalising weighted per-rung spend is the honest cost-aware
    sampler here.

    The chain is refitted *incrementally*: buying a point at rung ``j`` invalidates
    the chain from rung ``j`` up (a lower rung's data changes nothing above until
    the link itself or a link below it is refitted), so a purchase at the top of a
    three-rung ladder refits one GP, not three.

    ``fit_recovery`` decides what a refused rung fit leads to, exactly as in
    :func:`~orbitopt.science.surrogates.active.run_autonomous`: by default the rung
    is refitted on the pinned regularized Gaussian process and the event is
    recorded on the campaign, so one degenerate rung cannot take a budgeted study
    down; ``"raise"`` propagates the ``SurrogateFitError`` instead.
    """
    model = experiment.contract
    if not points_by_level:
        raise SurrogateError("run_bo needs initial points")
    unknown = sorted(set(points_by_level) - set(model.fidelities))
    if unknown:
        raise FidelityMismatchError(f"{model.model_id} declares no fidelity {unknown[0]!r}")
    missing_cost = sorted(set(points_by_level) - set(level_cost))
    if missing_cost:
        raise SurrogateError(f"level_cost has no price for rung {missing_cost[0]!r}")
    if not multi_fidelity and len(points_by_level) != 1:
        raise SurrogateError("the single-fidelity arm observes the top rung only")
    ladder = sample_ladder(experiment, window, points_by_level, seed=seed, output=output,
                           design_points=design_points)
    output = ladder.output
    top = ladder.top_level
    if ladder.rungs[top].n < 2:
        raise SurrogateError("run_bo needs at least 2 initial points at the top rung")
    ledgers: dict[str, _RungLedger] = {}
    for level in ladder.levels:
        ledger = _RungLedger(window, model.model_id, output, level, seed)
        ledger.absorb(ladder.rungs[level])
        ledgers[level] = ledger
    spent = ladder.total_compute
    incumbent = ledgers[top].best[1]
    chain: list[GaussianProcessFit | None] = [None] * len(ladder.levels)
    chain_rhos: dict[int, float] = {}
    fit_events: list[SurrogateFitEvent] = []

    def invalidate_from(position: int) -> None:
        for index in range(position, len(chain)):
            chain[index] = None
            chain_rhos.pop(index, None)

    def recovered(position: int, dataset: SurrogateDataset, model_seed: int, at_step: int) -> GaussianProcessFit:
        fit, event = fit_with_recovery(dataset, restarts=restarts, seed=model_seed, policy=fit_recovery,
                                       stage=ladder.levels[position] if position == 0 else f"latent {position}",
                                       step=int(at_step))
        if event is not None:
            fit_events.append(event)
        return fit

    def predictions(pool_unit: np.ndarray, at_step: int) -> MultiPrediction:
        datasets = [ledgers[level].dataset() for level in ladder.levels]
        for position, dataset in enumerate(datasets):
            if chain[position] is not None:
                continue
            if position == 0:
                chain[0] = recovered(0, dataset, seed, at_step)
                continue
            column = np.array([1.0])
            for rung in range(1, position):
                column = np.append(column * chain_rhos[rung], 1.0)
            mu_low = sum(weight * chain[t].predict(dataset.design).mean
                         for t, weight in enumerate(column))
            denominator = float(mu_low @ mu_low)
            rho = float(mu_low @ dataset.y) / denominator if denominator > 1e-12 else 1.0
            chain_rhos[position] = rho
            residual = SurrogateDataset(window=window, x_si=dataset.x_si, y=dataset.y - rho * mu_low,
                                        indices=dataset.indices, source=dataset.source)
            chain[position] = recovered(position, residual, seed + position, at_step)
        fit = CoKrigingFit(window=window, levels=ladder.levels, low_fit=chain[0],
                           rhos=tuple(chain_rhos[position] for position in range(1, len(chain))),
                           delta_fits=tuple(chain[1:]),
                           rung_designs=tuple(np.atleast_2d(dataset.design) for dataset in datasets),
                           rung_targets=tuple(np.asarray(dataset.y, dtype=float) for dataset in datasets))
        return fit.predict(pool_unit)

    steps: list[BoStep] = []
    stop_reason = "budget exhausted" if spent >= budget else "step cap reached"
    for step in range(1, int(max_steps) + 1):
        affordable = [level for level in ladder.levels if level_cost[level] <= budget - spent + 1e-12]
        if not affordable:
            stop_reason = "budget exhausted"
            break
        level = min(affordable, key=lambda name: (ledgers[name].compute / float(level_cost[name]) ** cost_power,
                                                 ladder.levels.index(name)))
        pool = window.denormalize(LatinHypercube(d=window.dimension, seed=int(seed * 10007 + step)).random(
            int(candidates)))
        predicted = predictions(window.normalize(pool), step)
        top_prediction = predicted.prediction(top)
        score = expected_improvement(top_prediction.mean, top_prediction.std, incumbent)
        if exploit_penalty:
            score = score - float(exploit_penalty) * top_prediction.latent_std
        position = int(np.argmax(score))
        given = {name: float(pool[position, column]) for column, name in enumerate(window.names)}
        evaluation, seconds = timed(lambda: experiment.evaluate(dict(given), level))
        value = float(evaluation.outputs[output])
        spent += ledgers[level].record(pool[position], value, seconds, evaluation)
        invalidate_from(ladder.levels.index(level))
        if level == top:
            incumbent = min(incumbent, value)
        steps.append(BoStep(step=step, level=level, inputs_si=tuple(given[name] for name in window.names),
                            value=value, compute_magnitude=float(evaluation.compute.magnitude),
                            wall_s=seconds, spent_after=spent, incumbent=incumbent,
                            score=float(score[position])))
    position, value = ledgers[top].best
    recommendation = {"inputs_si": [float(v) for v in ledgers[top].x_si[position]], "value": value,
                      "rung": top, "provenance": "best observation at the top rung"}
    return BoCampaign(
        model_id=model.model_id, output=output, multi_fidelity=multi_fidelity, seed=int(seed),
        budget=float(budget), spent=float(spent), levels=ladder.levels, initial_by_level=dict(points_by_level),
        steps=tuple(steps), evaluations_by_level={level: len(ledgers[level].y) for level in ladder.levels},
        recommendation=recommendation, stop_reason=stop_reason, surrogate_events=tuple(fit_events))


# ------------------------------------------------------------------ measured ladder report

@dataclass(frozen=True)
class FidelityReport:
    """One rung as measured, not as promised: flops and wall per evaluation, error against the truth."""

    fidelity: str
    evaluations: int
    compute_kind: str
    compute_per_eval: float
    wall_s_per_eval: float
    reference_passed: bool | None
    errors: Mapping[str, float]

    def to_dict(self) -> dict:
        return {"fidelity": self.fidelity, "evaluations": self.evaluations, "compute_kind": self.compute_kind,
                "compute_per_eval": self.compute_per_eval, "wall_s_per_eval": self.wall_s_per_eval,
                "reference_passed": self.reference_passed, "errors": dict(self.errors)}


def measure_ladder(experiment: ExperimentCase, fidelities: Sequence[str], repeats: int = 5,
                   truth: Callable[[dict], dict] | None = None) -> tuple[FidelityReport, ...]:
    """Evaluate every rung at the reference's canonical inputs: measured cost, measured error.

    ``wall_s_per_eval`` is the median of ``repeats`` timed evaluations;
    ``compute_per_eval`` is the evaluator's own claim (deterministic per rung
    here). When ``truth(inputs)`` is given, ``errors`` holds the absolute error
    of every output against it at the canonical inputs; ``reference_passed`` is
    the contract's own verdict where the ladder allows a reference check.
    """
    model = experiment.contract
    canonical = {name: float(spec["value"]) * model.field(name).si_scale
                 for name, spec in model.reference.inputs.items()}
    rows: list[FidelityReport] = []
    for level in fidelities:
        if level not in model.fidelities:
            raise FidelityMismatchError(f"{model.model_id} declares no fidelity {level!r}")
        outputs: dict[str, float] = {}
        walls: list[float] = []
        kind = ""
        magnitude = 0.0
        for _ in range(int(repeats)):
            evaluation, seconds = timed(lambda: experiment.evaluate(dict(canonical), level))
            walls.append(seconds)
            kind, magnitude = evaluation.compute.kind, float(evaluation.compute.magnitude)
            outputs = {name: float(value) for name, value in evaluation.outputs.items()}
        passed: bool | None = None
        if level in model.checkable:
            from ..record import check_reference

            passed = bool(check_reference(experiment, dict(canonical), outputs, level).passed)
        errors = ({name: abs(outputs[name] - float(truth(dict(canonical))[name])) for name in outputs}
                  if truth is not None else {})
        rows.append(FidelityReport(fidelity=level, evaluations=int(repeats), compute_kind=kind,
                                   compute_per_eval=magnitude, wall_s_per_eval=float(np.median(walls)),
                                   reference_passed=passed, errors=errors))
    return tuple(rows)


# ------------------------------------------------------------------ the equal-budget study

@dataclass(frozen=True)
class MultiFidelityStudy:
    """The acceptance table: measured ladder, then both arms per seed at one shared budget.

    Each campaign carries its seed; ``truth_values`` holds ``truth``'s verdict at
    each campaign's recommendation (when a ``truth`` callable was supplied) and
    ``optimum`` turns it into a regret. ``markdown`` renders the ladder table,
    the per-seed arm table and the mean-regret verdict; ``to_dict`` is the same
    data as JSON-ready rows.
    """

    model_id: str
    output: str
    budget: float
    window: DesignWindow
    seeds: tuple[int, ...]
    ladder: tuple[FidelityReport, ...]
    campaigns: tuple[BoCampaign, ...]
    truth_values: Mapping[tuple[bool, int], Mapping[str, float]]
    optimum: float | None

    def regret(self, campaign: BoCampaign) -> float | None:
        """Truth at the recommendation minus the optimum, or ``None`` without truth/optimum."""
        if self.optimum is None:
            return None
        truth_row = self.truth_values.get((campaign.multi_fidelity, campaign.seed))
        if truth_row is None or self.output not in truth_row:
            return None
        return float(truth_row[self.output]) - float(self.optimum)

    def arm(self, multi_fidelity: bool) -> tuple[BoCampaign, ...]:
        """The arm's campaigns, in seed order."""
        return tuple(sorted((c for c in self.campaigns if c.multi_fidelity == multi_fidelity),
                            key=lambda c: c.seed))

    def mean_regret(self, multi_fidelity: bool) -> float | None:
        """Mean regret over the arm's seeds, or ``None`` when no regret is defined."""
        regrets = [self.regret(c) for c in self.arm(multi_fidelity)]
        regrets = [r for r in regrets if r is not None]
        return float(np.mean(regrets)) if regrets else None

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "output": self.output, "budget": self.budget,
                "window": self.window.to_dict(), "seeds": list(self.seeds),
                "ladder": [row.to_dict() for row in self.ladder],
                "campaigns": [dict(c.to_dict(), regret=self.regret(c)) for c in self.campaigns],
                "mean_regret": {"multi-fidelity": self.mean_regret(True),
                                "single-fidelity": self.mean_regret(False)}}

    def markdown(self) -> str:
        """The study as markdown: ladder costs and errors, per-seed arms, the equal-budget verdict."""
        lines = [f"### Ladder: measured cost and error per rung (`{self.model_id}`, output `{self.output}`)",
                 "", "| rung | flops / eval | wall ms / eval | reference check | error vs truth |",
                 "|---|---|---|---|---|"]
        for row in self.ladder:
            errors = ", ".join(f"{name} {value:.3g}" for name, value in sorted(row.errors.items())) or "—"
            check = "pass" if row.reference_passed else ("fail" if row.reference_passed is False else "n/a")
            lines.append(f"| `{row.fidelity}` | {row.compute_per_eval:.0f} | "
                         f"{1000.0 * row.wall_s_per_eval:.2f} | {check} | {errors} |")
        lines += ["", f"### Arms at equal budget ({self.budget:.0f} {self.ladder[0].compute_kind})", "",
                  "| arm | seed | spent | evaluations per rung | best observed | truth at best | regret |",
                  "|---|---|---|---|---|---|---|"]
        for campaign in self.campaigns:
            arm = "multi-fidelity" if campaign.multi_fidelity else "single-fidelity"
            counts = ", ".join(f"{level}={count}" for level, count in sorted(
                campaign.evaluations_by_level.items(), reverse=True))
            truth_row = self.truth_values.get((campaign.multi_fidelity, campaign.seed))
            truth_value = ("—" if truth_row is None else f"{truth_row[self.output]:.4f}")
            regret = self.regret(campaign)
            lines.append(f"| {arm} | {campaign.seed} | {campaign.spent:.0f} | {counts} | "
                         f"{campaign.best_value:.4f} | {truth_value} | "
                         f"{'—' if regret is None else format(regret, '.4f')} |")
        lines.append("")
        mean_mf, mean_single = self.mean_regret(True), self.mean_regret(False)
        if mean_mf is not None and mean_single is not None:
            verdict = ("the multi-fidelity arm spent the same budget better" if mean_mf < mean_single
                       else "the single-fidelity arm spent the same budget better" if mean_single < mean_mf
                       else "the arms tied")
            lines.append(f"At {self.budget:.0f} flops of simulation the mean regret is {mean_mf:.4f} "
                         f"(multi-fidelity) against {mean_single:.4f} (single-fidelity): {verdict}.")
        return "\n".join(lines)


def multifidelity_study(experiment: ExperimentCase, *, budget: float, seeds: Sequence[int] = (0, 1, 2, 3, 4),
                        initial: Mapping[str, int] | None = None, fraction: float = 0.25,
                        cost_power: float = 0.5, candidates: int = 256, max_steps: int = 128, restarts: int = 2,
                        exploit_penalty: float = 1.0,
                        truth: Callable[[dict], dict] | None = None,
                        optimum: float | None = None, ladder_repeats: int = 5) -> MultiFidelityStudy:
    """Measure the ladder, then run both arms per seed against one budget; the acceptance artifact.

    ``initial`` names the rows each rung sees before the loop starts (default:
    6 at the top rung, 14 and 30 at the two below when the ladder has three).
    The single-fidelity arm sees only the top-rung rows; both arms draw the same
    seeded design, so their first budgeted decision is comparable. ``truth`` and
    ``optimum`` come from the case's independent reference and turn each
    recommendation into a regret; without them the study still reports cost and
    values, just no regret.

    ``exploit_penalty`` is subtracted from EI per unit of top-rung latent
    standard deviation in the *multi-fidelity arm only*. A joint posterior
    conditioned on cheap data stays wide wherever the top rung has not looked,
    and plain EI then spends the scarce top-rung budget re-confirming cheap
    regions instead of chasing the minimum; the penalty (one sigma, following
    the exploitative variants of multi-fidelity EGO) is what makes the cheap
    rungs pay for themselves. The single-fidelity baseline keeps textbook EI —
    that is the comparator, not a tuned straw man.
    """
    model = experiment.contract
    window = design_window(experiment, fraction)
    if initial is None:
        rungs = len(model.fidelities)
        counts = {model.fidelities[-1]: 6, model.fidelities[-2]: 14, model.fidelities[0]: 30}
        initial = counts if rungs >= 3 else {model.fidelities[-1]: 6, model.fidelities[0]: 24}
    levels = [level for level in model.fidelities if level in initial]
    ladder = measure_ladder(experiment, levels, repeats=ladder_repeats, truth=truth)
    level_cost = {row.fidelity: row.compute_per_eval for row in ladder}
    if len({row.compute_kind for row in ladder}) != 1:
        raise SurrogateError("ladder rungs report different compute kinds; the budget cannot be shared")
    campaigns: list[BoCampaign] = []
    truth_values: dict[tuple[bool, int], Mapping[str, float]] = {}
    master = max(int(count) for count in initial.values())
    for seed in seeds:
        campaigns.append(run_bo(experiment, window, {levels[-1]: initial[levels[-1]]}, budget, level_cost,
                                seed=seed, multi_fidelity=False, cost_power=cost_power, candidates=candidates,
                                max_steps=max_steps, restarts=restarts, design_points=master))
        campaigns.append(run_bo(experiment, window, {level: initial[level] for level in levels}, budget,
                                level_cost, seed=seed, multi_fidelity=True, cost_power=cost_power,
                                candidates=candidates, max_steps=max_steps, restarts=restarts,
                                design_points=master, exploit_penalty=exploit_penalty))
    if truth is not None:
        for campaign in campaigns:
            inputs = {name: float(v) for name, v in zip(window.names, campaign.best_inputs_si)}
            truth_values[(campaign.multi_fidelity, campaign.seed)] = truth(inputs)
    return MultiFidelityStudy(model_id=model.model_id, output=model.outputs[0].name, budget=float(budget),
                              window=window, seeds=tuple(int(s) for s in seeds), ladder=ladder,
                              campaigns=tuple(campaigns), truth_values=truth_values,
                              optimum=None if optimum is None else float(optimum))
