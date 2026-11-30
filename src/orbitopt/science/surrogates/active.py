"""Autonomous experiment selection: the loop chooses the next experiment, and says why (E15-08).

E15-05 buys evaluations where EI says to; E15-06 buys them on the rung whose
spend lags its cost share most. This module closes the loop into a campaign that
*decides for itself*: each step it fits the surrogate to everything it has,
scores every candidate by three things the task names — the optimisation goal
(EI on the top-rung posterior), what the surrogate is uncertain about (the
expected information gain of the observation about to be bought), and the cost
of buying it at this rung — then buys the best candidate at the best rung and
writes a decision record: the point, the rung, the score split into its terms,
the expected information gain, and one sentence of rationale. The campaign stops
when one of three explicit criteria fires, and says which:

* **budget**: no rung's measured cost fits the remaining budget (or the step cap
  is hit, which is a budget in steps);
* **convergence**: the top-rung incumbent has not improved by the policy's
  tolerance within ``patience`` top-rung purchases;
* **uncertainty**: the posterior's largest latent standard deviation over a
  fixed seeded probe grid falls below the policy's fraction of the data scale —
  the surrogate no longer has anywhere to learn.

The information gain is exact conditional variance reduction under the fitted
GP: for a candidate x, the reduction of the latent posterior variance integrated
over a probe grid, ``mean_p c(p, x)^2 / var(x)`` for the cross-covariance ``c``
conditioned on the observations so far. A GP posterior variance does not depend
on the value observed, only on where, so "expected" is exact given the model —
what the estimate skips is the effect of refitting the hyperparameters. On a
fidelity ladder the credit decomposes over the co-kriging latents: a purchase at
rung ``l`` sharpens the top-rung posterior through every latent it loads, with
weight ``a[t, top]^2``, so cheap rungs earn information credit only through
their (fitted) coupling to the top — never by the flat "coarse is under-sampled"
argument that made naive per-rung EI/cost selection buy nothing but the cheapest
rung (measured, E15-06). The recommendation stays what it has always been in
E15: the best *observation* at the top rung, never a surrogate mean.

:func:`selection_study` is the acceptance comparison: fixed DoE, pure BO
(textbook EI at the top rung, the E15-06 single-fidelity arm) and the autonomous
campaign all face the same number of top-rung evaluations and the same seeded
master design, and each recommendation is scored against the case's independent
truth. The autonomous arm may stop *early* — budget, convergence or uncertainty
— which is the point of a stop policy; it can never exceed the shared budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.linalg import cho_solve
from scipy.stats.qmc import LatinHypercube

from ..acquisition import ACQUISITIONS, acquisition
from ..contract import check_domain, coerce_input
from ..cost import timed
from ..errors import FidelityMismatchError, SurrogateError
from ..registry import ExperimentCase
from .design import DesignWindow, SurrogateDataset, design_window
from .gp import GaussianProcess, GaussianProcessFit, covariance
from .mf import CoKrigingFit, measure_ladder, run_bo, sample_ladder
from .recovery import RECOVERY_FALLBACK, SurrogateFitEvent, fit_with_recovery

__all__ = ["AutonomousCampaign", "DecisionRecord", "SelectionStudy", "SelectionStudyRow", "StopDecision",
           "StopPolicy", "expected_information_gain", "run_autonomous", "selection_study"]

STOP_BUDGET = "budget exhausted"
STOP_CONVERGED = "converged"
STOP_UNCERTAINTY = "uncertainty below threshold"
STOP_STEP_CAP = "step cap reached"
STOP_REASONS = (STOP_BUDGET, STOP_CONVERGED, STOP_UNCERTAINTY, STOP_STEP_CAP)


# ------------------------------------------------------------------ the information term

def expected_information_gain(fit: GaussianProcessFit, probe_unit: np.ndarray,
                              query_unit: np.ndarray) -> np.ndarray:
    """Expected reduction of the latent posterior variance integrated over ``probe_unit``, per query row.

    Conditioning a GP on a new observation at ``x`` lowers the latent variance at
    probe point ``p`` by ``c(p, x)^2 / var(x)``, where ``c`` is the cross-covariance
    already conditioned on the observations (``k(p, x) - k(p, X) K^-1 k(X, x)``)
    and ``var(x)`` is the predictive variance of the observation about to be
    bought (signal variance plus fitted noise plus jitter). The result is
    averaged over the probe rows and converted to the objective's own squared
    units — a GP variance reduction does not depend on the value observed, so
    the "expected" is exact given the fitted hyperparameters; refitting them
    after the purchase, and the constant-mean kriging correction, are the parts
    this estimate leaves out. A candidate sitting
    on a training row scores near zero (its cross-covariance is spent); a
    candidate in an unsampled corner of the window scores high.
    """
    points = np.atleast_2d(np.asarray(fit.points, dtype=float))
    query = np.atleast_2d(np.asarray(query_unit, dtype=float))
    probe = np.atleast_2d(np.asarray(probe_unit, dtype=float))
    cross = covariance(query, points, fit.kernel, fit.length_scale, fit.signal_std)
    solved = cho_solve(fit.factor, cross.T, check_finite=False)
    cross_probe = covariance(probe, points, fit.kernel, fit.length_scale, fit.signal_std)
    conditioned = covariance(probe, query, fit.kernel, fit.length_scale, fit.signal_std) \
        - cross_probe @ solved
    variance = float(fit.signal_std) ** 2 + float(fit.noise_std) ** 2 + float(fit.jitter)
    gain = np.mean(conditioned * conditioned, axis=0) / variance
    return (float(fit.y_scale) ** 2) * gain


def _latent_loadings(rhos: Sequence[float]) -> np.ndarray:
    """``a[t, l]`` — the coefficient of latent ``t`` in rung ``l`` — from the AR(1) slopes."""
    size = len(rhos) + 1
    a = np.zeros((size, size))
    for latent in range(size):
        for rung in range(latent, size):
            a[latent, rung] = float(np.prod(np.asarray(rhos[latent:rung], dtype=float))) if rung > latent else 1.0
    return a


def _coordinated_gain(chain: CoKrigingFit, probe_unit: np.ndarray, query_unit: np.ndarray) -> dict[str, np.ndarray]:
    """Top-rung expected information gain per rung: each latent's exact gain, weighted by its loading on the top.

    A purchase at rung ``l`` is an observation of the latent combination that
    builds rung ``l``, so it sharpens every latent it loads; the top rung's
    variance falls by the loaded part, ``a[t, top]^2`` times that latent's own
    variance reduction. The decomposition is the staged (independent-latent)
    one — the same approximation the AR(1) chain itself makes — and for a
    single-rung ladder it is exactly :func:`expected_information_gain`.
    """
    latents: list[GaussianProcessFit] = [chain.low_fit, *chain.delta_fits]
    a = _latent_loadings(chain.rhos)
    top = len(chain.levels) - 1
    gains: dict[str, np.ndarray] = {}
    for rung, level in enumerate(chain.levels):
        total: np.ndarray | None = None
        for latent in range(rung + 1):
            weight = float(a[latent, top]) ** 2
            if weight <= 0.0:
                continue
            term = weight * expected_information_gain(latents[latent], probe_unit, query_unit)
            total = term if total is None else total + term
        gains[level] = total if total is not None else np.zeros(query_unit.shape[0])
    return gains


# ------------------------------------------------------------------ the stop policy

@dataclass(frozen=True)
class StopPolicy:
    """When the campaign is allowed to stop itself: budget, convergence, uncertainty, and a step cap.

    ``tolerance`` and ``uncertainty_threshold`` are fractions of the *initial
    top-rung data scale* (the standard deviation of the top-rung observations the
    campaign started with), so the policy means the same thing on a 300 K heat
    problem and a dimensionless coefficient. ``patience`` counts top-rung
    purchases: convergence fires when that many expensive observations in a row
    have failed to move the incumbent by ``tolerance * scale``.
    """

    tolerance: float = 1e-3
    patience: int = 8
    uncertainty_threshold: float = 0.02
    max_steps: int = 128

    def __post_init__(self):
        if not 0.0 < self.tolerance <= 1.0:
            raise SurrogateError(f"tolerance must be in (0, 1], got {self.tolerance!r}")
        if not 0.0 < self.uncertainty_threshold <= 1.0:
            raise SurrogateError(f"uncertainty_threshold must be in (0, 1], got {self.uncertainty_threshold!r}")
        if int(self.patience) < 1:
            raise SurrogateError(f"patience counts purchases and must be >= 1, got {self.patience!r}")
        if int(self.max_steps) < 1:
            raise SurrogateError(f"max_steps must be >= 1, got {self.max_steps!r}")

    def decide(self, *, spent: float, budget: float, cheapest_cost: float, step: int, stalled: int,
               posterior_std_max: float, scale: float) -> StopDecision | None:
        """The first criterion that fires before the next purchase, or ``None`` to buy again.

        Budget is checked first because it is the only externally imposed stop;
        among the two internal ones, uncertainty is checked before convergence
        because "nothing left to learn" explains "nothing improved".
        """
        if budget - spent < cheapest_cost:
            return StopDecision(STOP_BUDGET, step,
                                {"spent": float(spent), "budget": float(budget),
                                 "cheapest_rung_cost": float(cheapest_cost)})
        if step > int(self.max_steps):
            return StopDecision(STOP_STEP_CAP, step,
                                {"steps": int(self.max_steps), "spent": float(spent)})
        if posterior_std_max <= self.uncertainty_threshold * scale:
            return StopDecision(STOP_UNCERTAINTY, step,
                                {"posterior_std_max": float(posterior_std_max), "scale": float(scale),
                                 "threshold": float(self.uncertainty_threshold)})
        if stalled >= int(self.patience):
            return StopDecision(STOP_CONVERGED, step,
                                {"stalled_purchases": int(stalled), "patience": int(self.patience),
                                 "tolerance_x_scale": self.tolerance * float(scale)})
        return None


@dataclass(frozen=True)
class StopDecision:
    """Which stop criterion fired, at which step, with the numbers that tripped it."""

    reason: str
    step: int
    measurements: Mapping[str, float]

    def to_dict(self) -> dict:
        return {"reason": self.reason, "step": int(self.step), "measurements": dict(self.measurements)}


# ------------------------------------------------------------------ the decision record

@dataclass(frozen=True)
class DecisionRecord:
    """One auto-selected experiment: where, at which rung, and the full accounting of why.

    ``improvement`` is EI on the top-rung posterior (objective units),
    ``information_gain`` the expected integrated posterior-variance reduction
    (objective squared units, see :func:`expected_information_gain`) credited to
    the rung that was bought, and ``score`` their weighted combination divided
    by ``rung_cost ** cost_power``. ``rationale`` states the same in one
    sentence; the numbers are the record, the sentence is for the reader.
    ``source`` is ``"pool"`` when the bought point came from the seeded
    candidate pool and ``"proposed"`` when it came from a proposer hook that
    step — the ledger still decided, the field only says where the winner was
    born.
    """

    step: int
    inputs_si: tuple[float, ...]
    fidelity: str
    value: float
    compute_magnitude: float
    wall_s: float
    spent_after: float
    rung_cost: float
    improvement: float
    information_gain: float
    information_std: float
    score: float
    incumbent_after: float
    posterior_std_max: float
    rationale: str
    source: str = "pool"

    def to_dict(self) -> dict:
        return {"step": int(self.step), "inputs_si": [float(v) for v in self.inputs_si], "fidelity": self.fidelity,
                "value": float(self.value), "expected_improvement": float(self.improvement),
                "expected_information_gain": float(self.information_gain),
                "expected_information_std": float(self.information_std), "score": float(self.score),
                "rung_cost": float(self.rung_cost), "compute_magnitude": float(self.compute_magnitude),
                "wall_s": float(self.wall_s), "spent_after": float(self.spent_after),
                "incumbent_after": float(self.incumbent_after), "posterior_std_max": float(self.posterior_std_max),
                "rationale": self.rationale, "source": self.source}


def _rationale(improvement: float, information: float, information_std: float, info_weight: float,
               combined: float, rung_cost: float, cost_power: float, level: str, top_rung: bool,
               objective_credit: bool = True, objective: str = "ei") -> str:
    """One honest sentence: the two terms, the cost division, and what decided the rung."""
    label = str(objective).upper()
    if not top_rung:
        credit = f"no {label} credit (only a top-rung observation moves the recommendation)"
    elif not objective_credit:
        credit = "no objective credit (an active-learning campaign buys information, not improvement)"
    else:
        credit = f"{label} credited (this rung can move the recommendation)"
    return (f"{credit}: {label} {improvement:.4g} + {info_weight:g} * sqrt(EIG {information:.4g}) = {combined:.4g}, "
            f"divided by cost {rung_cost:.0f}^{cost_power:g}; this (rung, point) led the candidate pool at "
            f"this step, so the rung and the point were chosen together rather than in two passes")


# ------------------------------------------------------------------ the ledger (one rung's book)

class _Ledger:
    """One rung's observations and measured spend; the campaign's working state."""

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

    def absorb(self, dataset: SurrogateDataset) -> None:
        """Fold a sampled rung dataset's rows and booked cost into the ledger."""
        self.x_si.extend(dataset.x_si[position] for position in range(dataset.n))
        self.y.extend(float(value) for value in dataset.y)
        self.wall_s += dataset.source.wall_time_s
        self.compute += dataset.source.compute_magnitude
        self.kind = dataset.source.compute_kind

    def record(self, x_si: np.ndarray, value: float, seconds: float, evaluation) -> float:
        """Append one observation, book its measured cost, return the compute spent."""
        self.x_si.append(np.asarray(x_si, dtype=float))
        self.y.append(float(value))
        self.wall_s += seconds
        self.compute += float(evaluation.compute.magnitude)
        self.kind = evaluation.compute.kind
        return float(evaluation.compute.magnitude)

    @property
    def best(self) -> tuple[int, float]:
        """Position and value of the ledger's best (lowest) observation."""
        position = int(np.argmin(self.y))
        return position, float(self.y[position])

    def dataset(self) -> SurrogateDataset:
        """The ledger as a ``SurrogateDataset``, so a surrogate can fit on it."""
        from .design import DatasetSource
        return SurrogateDataset(
            window=self.window, x_si=np.array(self.x_si, dtype=float), y=np.array(self.y, dtype=float),
            indices=tuple(range(len(self.y))),
            source=DatasetSource(model_id=self.model_id, fidelity=self.level, output=self.output, sampler="active",
                                 seed=self.seed, evaluations=len(self.y), wall_time_s=self.wall_s,
                                 compute_kind=self.kind, compute_magnitude=self.compute))


# ------------------------------------------------------------------ the campaign

@dataclass(frozen=True)
class AutonomousCampaign:
    """A finished autonomous run: every decision record, the stop that ended it, and the recommendation.

    The recommendation is the best *observation* made at the top rung, in the
    same shape as the E15-05/06 campaigns, so all arms of a comparison are
    scored identically. ``policy`` records the stop policy the run answered to;
    ``stop`` says which criterion actually fired. ``surrogate_events`` holds every
    fit that failed and what the recovery policy substituted for it, so a report
    can say what fraction of its campaigns finished on a fallback surrogate.
    """

    model_id: str
    output: str
    seed: int
    budget: float
    spent: float
    levels: tuple[str, ...]
    initial_by_level: Mapping[str, int]
    decisions: tuple[DecisionRecord, ...]
    evaluations_by_level: Mapping[str, int]
    policy: Mapping[str, Any]
    stop: StopDecision
    recommendation: Mapping[str, Any]
    data_scale: float
    llm_calls: int = 0
    llm_proposals: int = 0
    llm_wins: int = 0
    llm_failures: int = 0
    llm_wall_s: float = 0.0
    surrogate_events: tuple[SurrogateFitEvent, ...] = ()

    @property
    def best_value(self) -> float:
        """The best value observed at the top rung."""
        return float(self.recommendation["value"])

    @property
    def best_inputs_si(self) -> tuple[float, ...]:
        """Where that value was observed, in SI."""
        return tuple(self.recommendation["inputs_si"])

    @property
    def top_evaluations(self) -> int:
        """How many top-rung (real) evaluations the campaign spent, initial points included."""
        return int(self.evaluations_by_level[self.levels[-1]])

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "output": self.output, "seed": int(self.seed),
                "budget": float(self.budget), "spent": float(self.spent), "levels": list(self.levels),
                "initial_by_level": {k: int(v) for k, v in self.initial_by_level.items()},
                "decisions": [d.to_dict() for d in self.decisions],
                "evaluations_by_level": {k: int(v) for k, v in self.evaluations_by_level.items()},
                "policy": dict(self.policy), "stop": self.stop.to_dict(),
                "recommendation": dict(self.recommendation), "data_scale": float(self.data_scale),
                "llm_calls": int(self.llm_calls), "llm_proposals": int(self.llm_proposals),
                "llm_wins": int(self.llm_wins), "llm_failures": int(self.llm_failures),
                "llm_wall_s": float(self.llm_wall_s),
                "surrogate_events": [event.to_dict() for event in self.surrogate_events]}

    def markdown(self) -> str:
        """The decision log as a report table, plus the stop verdict and the recommendation."""
        lines = [f"### Autonomous campaign — `{self.model_id}`, output `{self.output}`, seed {self.seed}", "",
                 f"Budget {self.budget:.0f}, spent {self.spent:.0f}; rungs "
                 f"{', '.join(f'{level}={n}' for level, n in sorted(self.evaluations_by_level.items()))}; "
                 f"reference scale {self.data_scale:.4g}.", "",
                 "| step | rung | value | EI | EIG | sqrt(EIG) | rung cost | score | incumbent | max latent std |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for record in self.decisions:
            lines.append(f"| {record.step} | {record.fidelity} | {record.value:.4f} | {record.improvement:.3g} | "
                         f"{record.information_gain:.3g} | {record.information_std:.3g} | "
                         f"{record.rung_cost:.0f} | {record.score:.3g} | {record.incumbent_after:.4f} | "
                         f"{record.posterior_std_max:.3g} |")
        lines += ["", f"Stopped: **{self.stop.reason}** at step {self.stop.step} "
                      f"({', '.join(f'{k} {v:.4g}' for k, v in sorted(self.stop.measurements.items()))}).", "",
                  f"Recommendation (top-rung observation): value {self.best_value:.4f} at "
                  + ", ".join(f"{name} = {value:.5g}" for name, value in
                              zip(self.recommendation["names"], self.recommendation["inputs_si"]))
                  + f" ({self.recommendation['provenance']})."]
        if self.decisions:
            lines += ["", f"The rationale of the last decision, in full: {self.decisions[-1].rationale}"]
        if self.surrogate_events:
            lines += ["", "Surrogate fits that refused, and what the recovery used instead:"]
            for event in self.surrogate_events:
                lines.append(f"* step {event.step}, {event.stage}: {event.reason} → {event.policy}, "
                             + ("no substitute fitted" if event.fallback is None else
                                f"{event.fallback['kernel']} at length scale "
                                f"{event.fallback['length_scale'][0]:.3g}, amplitude "
                                f"{event.fallback['signal_std']:g}, noise floor "
                                f"{event.fallback['noise_std']:g}"))
        return "\n".join(lines)


def _coerce(window: DesignWindow, model, design: np.ndarray) -> np.ndarray:
    """Round integer window inputs onto their declared unit, exactly as ``sample_ladder`` does."""
    out = np.atleast_2d(np.array(design, dtype=float))
    for row in range(out.shape[0]):
        for column, name in enumerate(window.names):
            field = model.field(name)
            value = float(out[row, column])
            if field.kind == "integer":
                value = round(value / field.si_scale) * field.si_scale
            out[row, column] = coerce_input(field, value)
            check_domain(field, out[row, column])
    return out


def _step_value(value: float | Callable[[int], float], step: int) -> float:
    """A campaign knob read at this step: a number is itself, a callable is asked."""
    return float(value(step)) if callable(value) else float(value)


def _schedule_note(value: float | Callable[[int], float]) -> float | str:
    """How a knob that may be a schedule is written into the campaign's recorded policy."""
    return "scheduled" if callable(value) else float(value)


def run_autonomous(experiment: ExperimentCase, window: DesignWindow, initial: Mapping[str, int], budget: float,
                   level_cost: Mapping[str, float], *, stop: StopPolicy | None = None, seed: int = 0,
                   output: str | None = None, candidates: int = 64, probe_points: int = 128,
                   info_weight: float | Callable[[int], float] = 1.0, cost_power: float = 0.5,
                   restarts: int = 2, objective: str = "ei", xi: float | Callable[[int], float] = 0.0,
                   beta: float | Callable[[int], float] = 2.0,
                   design_points: int | None = None, objective_credit: bool = True,
                   featurizer: "PhysicsFeatureSet | None" = None,
                   proposer: Callable[[Mapping[str, Any]], Sequence[Mapping[str, float]] | None]
                   | None = None,
                   propose_after: int = 2, propose_every: int = 2,
                   propose_cap: int = 8, fit_recovery: str = RECOVERY_FALLBACK) -> AutonomousCampaign:
    """Run the autonomous campaign: decide, record, buy, repeat, until a stop criterion says enough.

    ``initial`` names the nested leading rows per rung the campaign starts with
    (drawn by :func:`sample_ladder`, so arms comparing against it can share the
    master), ``budget`` is in the evaluator's own compute units and
    ``level_cost`` is the measured cost of one evaluation per rung. Every step
    scores ``candidates`` fresh pool points at every affordable rung by
    ``(objective + info_weight * sqrt(EIG)) / cost ** cost_power`` — the objective
    score on the top-rung joint posterior, credited **only to the top rung**: a
    cheap rung sharpens that posterior but can never move the recommendation, and
    giving it improvement credit anyway is exactly the failure measured in E15-06
    (per-rung EI/cost bought nothing but the cheapest rung) — EIG rung-credited
    through the co-kriging latents (:func:`_coordinated_gain`) — buys the
    argmax, and appends a :class:`DecisionRecord`. The chain is refitted
    incrementally: a purchase at rung ``j`` invalidates the latent link at
    ``j`` and above, so a top-rung purchase on a three-rung ladder refits one GP.

    Single-rung campaigns (``initial`` names one rung) skip the chain and score
    the plain GP's exact objective score and exact EIG. A campaign that cannot
    name a single affordable rung after the initial design still completes: zero
    decisions, a stop record, and a recommendation from its initial data.

    Four switches let the campaign stand in for neighbouring strategies, each one
    factor at a time (the E15-10 ablations). ``objective_credit=False`` turns the
    campaign into pure active learning: the objective score is never added to the
    score, every purchase is bought for ``info_weight * sqrt(EIG) / cost **
    cost_power`` alone, and the record says so. ``featurizer`` (single-rung
    only, identity response only) fits and scores the GP in a registered
    physics feature set's coordinates: the ledger still holds raw rows, the
    surrogate never sees them, and the frozen feature window makes every
    step's normalisation identical to the fit's. ``proposer`` is the E14C-03
    adaptive hook: a callable taking the campaign's state (incumbent, stall
    count, posterior std, spent, window, recent observations) and returning
    extra candidate points; it is invoked only once the loop has stalled for
    ``propose_after`` top-rung purchases, retried no sooner than every
    ``propose_every`` steps, and at most ``propose_cap`` times per campaign.
    A proposed point joins the pool but wins only by the same score as every
    pool row — an assistant may suggest, it never buys. Provider errors are
    counted (``llm_failures``) and never kill a campaign; the proposer is
    timed into ``llm_wall_s``, and calls, proposals and wins are tallied on
    the campaign.

    ``objective`` names the improvement-side score that ``info_weight``
    balances against information: any name in
    :data:`~orbitopt.science.acquisition.ACQUISITIONS` — ``"ei"`` (the default,
    what E15-10 ran), ``"pi"``, ``"ucb"``, or ``"kg"``, the one-step knowledge
    gradient, which discounts a point whose single noisy observation cannot move
    the posterior mean. ``beta`` tunes UCB, ``xi`` the exploration margin of EI
    and PI, and either may be a callable of the step index, so an annealing
    schedule is the caller's to write and the campaign evaluates it once per
    step. ``info_weight`` takes the same callable form, which is how a hybrid
    schedule anneals the information term out of the score.

    ``fit_recovery`` is what a refused surrogate fit leads to — see
    :mod:`orbitopt.science.surrogates.recovery`. The default refits that rung on a
    pinned, optimizer-free Gaussian process and records a
    :class:`~orbitopt.science.surrogates.recovery.SurrogateFitEvent`, so a campaign
    whose surrogate degenerates still finishes and says so; ``"raise"`` lets the
    ``SurrogateFitError`` propagate to the caller instead. Either way the fitted
    surrogate stays untouched, so no completed campaign's numbers move.
    """
    policy = StopPolicy() if stop is None else stop
    objective = str(objective).lower()
    if objective not in ACQUISITIONS:
        raise SurrogateError(f"run_autonomous has no objective {objective!r}; expected one of "
                             f"{', '.join(ACQUISITIONS)}")
    model = experiment.contract
    if not initial:
        raise SurrogateError("run_autonomous needs an initial design")
    unknown = sorted(set(initial) - set(model.fidelities))
    if unknown:
        raise FidelityMismatchError(f"{model.model_id} declares no fidelity {unknown[0]!r}; ladder: "
                                    f"{', '.join(model.fidelities)}")
    missing_cost = sorted(set(initial) - set(level_cost))
    if missing_cost:
        raise SurrogateError(f"level_cost has no price for rung {missing_cost[0]!r}")
    ladder = sample_ladder(experiment, window, initial, seed=seed, output=output, design_points=design_points)
    output = ladder.output
    levels = ladder.levels
    top = levels[-1]
    ledgers: dict[str, _Ledger] = {}
    for level in levels:
        ledger = _Ledger(window, model.model_id, output, level, seed)
        ledger.absorb(ladder.rungs[level])
        ledgers[level] = ledger
    spent = ladder.total_compute
    incumbent = ledgers[top].best[1]
    data_scale = float(np.std(ledgers[top].y)) or 1.0
    probe = LatinHypercube(d=window.dimension, seed=int(seed) * 7919 + 13).random(int(probe_points))
    cheapest = min(float(level_cost[level]) for level in levels)

    single = len(levels) == 1
    if featurizer is not None:
        from ..physics_features.base import IDENTITY_RESPONSE, feature_window
        if not single:
            raise SurrogateError("a featurized campaign is single-rung: the co-kriging latents are fitted on raw "
                                 "design rows")
        if featurizer.response is not IDENTITY_RESPONSE:
            raise SurrogateError("a featurized campaign requires the identity response, so EI, EIG and the decision "
                                 "record stay in the contract's output units")
        if featurizer.model_id != model.model_id or featurizer.output != output:
            raise SurrogateError(f"the feature set is for {featurizer.model_id} output {featurizer.output!r}, the "
                                 f"campaign is {model.model_id} output {output!r}")
        feature_box = feature_window(featurizer, window, np.array(ledgers[top].x_si, dtype=float))

        def score_rows(rows_si: np.ndarray) -> np.ndarray:
            return feature_box.normalize(featurizer.design_matrix(np.atleast_2d(rows_si), window.names))

        probe_score = score_rows(window.denormalize(probe))
    else:
        feature_box = None
        score_rows = window.normalize
        probe_score = probe

    def fit_dataset(ledger: _Ledger) -> SurrogateDataset:
        """The ledger's rows in the coordinates the surrogate is fitted on."""
        dataset = ledger.dataset()
        if featurizer is None:
            return dataset
        rows = np.array(ledger.x_si, dtype=float)
        return replace(dataset, window=feature_box, x_si=score_rows(rows),
                       y=featurizer.targets(rows, np.asarray(ledger.y, dtype=float), window.names))

    history: list[dict[str, Any]] = [{"inputs": [float(v) for v in x], "value": float(v), "fidelity": top}
                                     for x, v in zip(ledgers[top].x_si, ledgers[top].y)]
    llm_calls = llm_proposals = llm_wins = llm_failures = 0
    llm_wall = 0.0
    last_proposal: int | None = None
    latent_fits: list[GaussianProcessFit | None] = [None] * len(levels)
    link_rhos: dict[int, float] = {}
    fit_events: list[SurrogateFitEvent] = []
    step = 0

    def invalidate_from(position: int) -> None:
        for index in range(position, len(latent_fits)):
            latent_fits[index] = None
            link_rhos.pop(index, None)

    def recovered(position: int, dataset: SurrogateDataset, model_seed: int) -> GaussianProcessFit:
        fit, event = fit_with_recovery(dataset, restarts=restarts, seed=model_seed, policy=fit_recovery,
                                       stage=levels[position] if position == 0 else f"latent {position}",
                                       step=int(step))
        if event is not None:
            fit_events.append(event)
        return fit

    def ensure_fits() -> None:
        datasets = [fit_dataset(ledgers[level]) for level in levels]
        for position in range(len(levels)):
            if latent_fits[position] is not None:
                continue
            if position == 0:
                latent_fits[0] = recovered(0, datasets[0], seed)
                continue
            column = np.array([1.0])
            for rung in range(1, position):
                column = np.append(column * link_rhos[rung], 1.0)
            mu_low = sum(weight * latent_fits[t].predict(datasets[position].design).mean
                         for t, weight in enumerate(column))
            denominator = float(mu_low @ mu_low)
            rho = float(mu_low @ datasets[position].y) / denominator if denominator > 1e-12 else 1.0
            link_rhos[position] = rho
            residual = SurrogateDataset(window=window, x_si=datasets[position].x_si,
                                        y=datasets[position].y - rho * mu_low, indices=datasets[position].indices,
                                        source=datasets[position].source)
            latent_fits[position] = recovered(position, residual, seed + position)

    def top_prediction(pool_unit: np.ndarray):
        ensure_fits()
        if single:
            return latent_fits[0].predict(pool_unit)
        datasets = [ledgers[level].dataset() for level in levels]
        chain = CoKrigingFit(window=window, levels=levels, low_fit=latent_fits[0],
                             rhos=tuple(link_rhos[position] for position in range(1, len(levels))),
                             delta_fits=tuple(latent_fits[1:]),
                             rung_designs=tuple(np.atleast_2d(dataset.design) for dataset in datasets),
                             rung_targets=tuple(np.asarray(dataset.y, dtype=float) for dataset in datasets))
        return chain.predict(pool_unit).prediction(top)

    def latent_chain() -> CoKrigingFit:
        datasets = [ledgers[level].dataset() for level in levels]
        return CoKrigingFit(window=window, levels=levels, low_fit=latent_fits[0],
                            rhos=tuple(link_rhos[position] for position in range(1, len(levels))),
                            delta_fits=tuple(latent_fits[1:]),
                            rung_designs=tuple(np.atleast_2d(dataset.design) for dataset in datasets),
                            rung_targets=tuple(np.asarray(dataset.y, dtype=float) for dataset in datasets))

    def posterior_std_max() -> float:
        ensure_fits()
        if single:
            return float(np.max(latent_fits[0].predict(probe_score).latent_std))
        return float(np.max(latent_chain().predict(probe_score).prediction(top).latent_std))

    decisions: list[DecisionRecord] = []
    stalled = 0
    stop_decision = StopDecision(STOP_BUDGET, 0, {"spent": float(spent), "budget": float(budget),
                                                 "cheapest_rung_cost": float(cheapest)})
    while True:
        step += 1
        std_max = posterior_std_max()
        decision = policy.decide(spent=spent, budget=float(budget), cheapest_cost=cheapest, step=step,
                                 stalled=stalled, posterior_std_max=std_max, scale=data_scale)
        if decision is not None:
            stop_decision = decision
            break
        pool_si = _coerce(window, model, window.denormalize(
            LatinHypercube(d=window.dimension, seed=int(seed) * 10007 + step).random(int(candidates))))
        pool_base = int(pool_si.shape[0])
        if (proposer is not None and llm_calls < int(propose_cap) and stalled >= int(propose_after)
                and (last_proposal is None or step - int(last_proposal) >= int(propose_every))):
            last_proposal = step
            state = {"step": int(step), "incumbent": float(incumbent), "stalled": int(stalled),
                     "posterior_std_max": float(std_max), "data_scale": float(data_scale),
                     "budget": float(budget), "spent": float(spent),
                     "level_cost": {level: float(level_cost[level]) for level in levels},
                     "model_id": model.model_id, "output": output,
                     "window": {"names": list(window.names), "lower_si": list(window.lower_si),
                                "upper_si": list(window.upper_si), "unit": list(window.unit)},
                     "observations": list(history[-64:])}
            clock = perf_counter()
            try:
                offered = proposer(state)
            except Exception:
                offered = None
                llm_failures += 1
            llm_wall += perf_counter() - clock
            llm_calls += 1
            rows = []
            for item in offered or ():
                try:
                    rows.append([float(item[name]) for name in window.names])
                except (KeyError, TypeError, ValueError):
                    continue
            if rows:
                extra = _coerce(window, model, np.array(rows, dtype=float))
                pool_si = np.vstack([pool_si, extra])
                llm_proposals += int(extra.shape[0])
        pool_unit = score_rows(pool_si)
        predicted = top_prediction(pool_unit)
        weight = _step_value(info_weight, step)
        improvement = acquisition(objective, predicted.mean, predicted.std, best=incumbent,
                                  beta=_step_value(beta, step), xi=_step_value(xi, step),
                                  latent_std=predicted.latent_std)
        if single:
            gains = {top: expected_information_gain(latent_fits[0], probe_score, pool_unit)}
        else:
            gains = _coordinated_gain(latent_chain(), probe_score, pool_unit)
        best: tuple[int, int, float, float, float] | None = None
        for rung, level in enumerate(levels):
            price = float(level_cost[level])
            if price > budget - spent + 1e-12:
                continue
            combined = weight * np.sqrt(np.maximum(gains[level], 0.0))
            if rung == len(levels) - 1 and objective_credit:
                combined = combined + improvement
            score = combined / price ** float(cost_power)
            position = int(np.argmax(score))
            if best is None or float(score[position]) > best[0]:
                best = (float(score[position]), position, rung,
                        float(improvement[position]) if rung == len(levels) - 1 and objective_credit else 0.0,
                        float(gains[level][position]))
        if best is None:
            stop_decision = StopDecision(STOP_BUDGET, step, {"spent": float(spent), "budget": float(budget),
                                                             "cheapest_rung_cost": float(cheapest)})
            break
        _, position, rung, improvement_at, information_at = best
        level = levels[rung]
        price = float(level_cost[level])
        given = {name: float(pool_si[position, column]) for column, name in enumerate(window.names)}
        source = "proposed" if position >= pool_base else "pool"
        evaluation, seconds = timed(lambda: experiment.evaluate(dict(given), level))
        value = float(evaluation.outputs[output])
        spent += ledgers[level].record(pool_si[position], value, seconds, evaluation)
        history.append({"inputs": [float(v) for v in pool_si[position]], "value": float(value), "fidelity": level})
        invalidate_from(rung)
        if level == top:
            stalled = 0 if value < incumbent - policy.tolerance * data_scale else stalled + 1
            incumbent = min(incumbent, value)
        if source == "proposed":
            llm_wins += 1
        information_std = math.sqrt(max(information_at, 0.0))
        combined = improvement_at + weight * information_std
        score = combined / price ** float(cost_power)
        decisions.append(DecisionRecord(
            step=step, inputs_si=tuple(given[name] for name in window.names), fidelity=level, value=value,
            compute_magnitude=float(evaluation.compute.magnitude), wall_s=seconds, spent_after=spent,
            rung_cost=price, improvement=improvement_at, information_gain=information_at,
            information_std=information_std, score=score, incumbent_after=incumbent,
            posterior_std_max=posterior_std_max(),
            rationale=_rationale(improvement_at, information_at, information_std, weight, combined,
                                 price, float(cost_power), level, level == top, bool(objective_credit),
                                 objective=objective),
            source=source))

    position, value = ledgers[top].best
    recommendation = {"inputs_si": [float(v) for v in ledgers[top].x_si[position]],
                      "names": list(window.names), "value": value, "rung": top,
                      "provenance": "best observation at the top rung"}
    return AutonomousCampaign(
        model_id=model.model_id, output=output, seed=int(seed), budget=float(budget), spent=float(spent),
        levels=levels, initial_by_level=dict(initial), decisions=tuple(decisions),
        evaluations_by_level={level: len(ledgers[level].y) for level in levels},
        policy={"tolerance": policy.tolerance, "patience": int(policy.patience),
                "uncertainty_threshold": policy.uncertainty_threshold, "max_steps": int(policy.max_steps),
                "info_weight": _schedule_note(info_weight), "cost_power": float(cost_power),
                "objective": objective, "beta": _schedule_note(beta), "xi": _schedule_note(xi),
                "candidates": int(candidates), "probe_points": int(probe_points),
                "objective_credit": bool(objective_credit),
                "featurizer": featurizer.model_id if featurizer is not None else None,
                "fit_recovery": fit_recovery,
                "proposer": None if proposer is None else {"after": int(propose_after),
                                                           "every": int(propose_every),
                                                           "cap": int(propose_cap)}},
        stop=stop_decision, recommendation=recommendation, data_scale=data_scale,
        llm_calls=llm_calls, llm_proposals=llm_proposals, llm_wins=llm_wins, llm_failures=llm_failures,
        llm_wall_s=float(llm_wall), surrogate_events=tuple(fit_events))


# ------------------------------------------------------------------ the equal-real-evaluation study

@dataclass(frozen=True)
class SelectionStudyRow:
    """One arm, one seed: what it spent, what it recommends, and the regret of that recommendation."""

    arm: str
    seed: int
    top_evaluations: int
    flops_spent: float
    best_value: float
    best_inputs_si: tuple[float, ...]
    truth_value: float | None
    regret: float | None
    stop_reason: str
    detail: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"arm": self.arm, "seed": int(self.seed), "top_evaluations": int(self.top_evaluations),
                "flops_spent": float(self.flops_spent), "best_value": float(self.best_value),
                "best_inputs_si": [float(v) for v in self.best_inputs_si],
                "truth_value": None if self.truth_value is None else float(self.truth_value),
                "regret": None if self.regret is None else float(self.regret),
                "stop_reason": self.stop_reason, "detail": dict(self.detail)}


ARMS = ("fixed-doe", "pure-bo", "autonomous")
"""The three arms :func:`selection_study` runs, in the order the acceptance names them."""


@dataclass(frozen=True)
class SelectionStudy:
    """The acceptance table: three arms, the same real-evaluation budget, regret against the truth.

    Every row of ``rows`` is one (arm, seed) campaign; ``mean_regret`` folds a
    per-arm verdict and ``markdown`` renders the table with it.
    """

    model_id: str
    output: str
    evaluations: int
    window: DesignWindow
    seeds: tuple[int, ...]
    ladder: tuple[Mapping[str, Any], ...]
    optimum: float | None
    rows: tuple[SelectionStudyRow, ...]

    def mean_regret(self, arm: str) -> float | None:
        """Mean regret over the arm's seeds, or ``None`` when no row carries a regret."""
        regrets = [row.regret for row in self.rows if row.arm == arm and row.regret is not None]
        return float(np.mean(regrets)) if regrets else None

    def mean_top_evaluations(self, arm: str) -> float:
        """Mean number of top-rung (real) evaluations the arm actually spent."""
        return float(np.mean([row.top_evaluations for row in self.rows if row.arm == arm]))

    def mean_flops(self, arm: str) -> float:
        """Mean compute spent by the arm, in the evaluator's own units."""
        return float(np.mean([row.flops_spent for row in self.rows if row.arm == arm]))

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "output": self.output, "evaluations": int(self.evaluations),
                "window": self.window.to_dict(), "seeds": list(self.seeds), "ladder": [dict(r) for r in self.ladder],
                "optimum": None if self.optimum is None else float(self.optimum),
                "rows": [row.to_dict() for row in self.rows],
                "mean_regret": {arm: self.mean_regret(arm) for arm in ARMS},
                "mean_top_evaluations": {arm: self.mean_top_evaluations(arm) for arm in ARMS},
                "mean_flops": {arm: self.mean_flops(arm) for arm in ARMS}}

    def markdown(self) -> str:
        """The per-seed table and the verdict sentence."""
        lines = [f"### Arms at {self.evaluations} top-rung evaluations (`{self.model_id}`, `{self.output}`)", "",
                 "| arm | seed | real evals | flops spent | best observed | truth at best | regret | stop |",
                 "|---|---|---|---|---|---|---|---|"]
        for row in self.rows:
            truth = "—" if row.truth_value is None else f"{row.truth_value:.4f}"
            regret = "—" if row.regret is None else f"{row.regret:.4f}"
            lines.append(f"| {row.arm} | {row.seed} | {row.top_evaluations} | {row.flops_spent:.0f} | "
                         f"{row.best_value:.4f} | {truth} | {regret} | {row.stop_reason} |")
        regrets = {arm: self.mean_regret(arm) for arm in ARMS}
        if any(value is not None for value in regrets.values()):
            lines.append("")
            lines.append("Mean regret: " + ", ".join(
                f"{arm} {'—' if regrets[arm] is None else format(regrets[arm], '.4f')}" for arm in ARMS) + ".")
        return "\n".join(lines)


def _truth_at(truth: Callable[[dict], dict] | None, output: str, window: DesignWindow,
              inputs_si: Sequence[float]) -> float | None:
    """The independent truth at a recommendation, or ``None`` without a truth callable."""
    if truth is None:
        return None
    return float(truth({name: float(v) for name, v in zip(window.names, inputs_si)})[output])


def selection_study(experiment: ExperimentCase, *, evaluations: int, seeds: Sequence[int] = (0, 1, 2, 3, 4),
                    initial_top: int = 4, fraction: float = 0.25, candidates: int = 64, restarts: int = 1,
                    info_weight: float = 1.0, cost_power: float = 1.0, stop: StopPolicy | None = None,
                    initial_by_level: Mapping[str, int] | None = None, truth: Callable[[dict], dict] | None = None,
                    optimum: float | None = None, ladder_repeats: int = 3) -> SelectionStudy:
    """Compare fixed DoE, pure BO and the autonomous campaign at one shared top-rung evaluation count.

    All three arms face the same *master* design (``evaluations`` leading
    LHS rows at the top rung, same seed) and the same budget: 
    ``evaluations`` measured top-rung costs in the evaluator's compute units.

    * **fixed-doe**: evaluates the whole master top-rung and recommends its best
      observation — no surrogate, no adaptivity, exactly ``evaluations`` real
      evaluations;
    * **pure-bo**: the E15-06 single-fidelity arm — textbook EI at the top rung
      only, ``initial_top`` points to start, budget-limited;
    * **autonomous**: :func:`run_autonomous` with the ladder (when the contract
      has one) and the stop policy: same budget, but it may stop early and it
      may spend part of the budget on cheaper rungs, so its *real* top-rung
      count is what the table reports next to the regret.

    ``initial_by_level`` overrides the autonomous arm's starting rows per rung
    (default: ``initial_top`` at every rung of the ladder). Regret is truth at
    each recommendation minus ``optimum``; without ``truth``/``optimum`` the
    study still reports spend and values.
    """
    model = experiment.contract
    window = design_window(experiment, fraction)
    if int(evaluations) < 2:
        raise SurrogateError(f"a study needs at least 2 top-rung evaluations, got {evaluations}")
    top = model.fidelities[-1]
    levels = list(model.fidelities)
    ladder_report = measure_ladder(experiment, levels, repeats=ladder_repeats, truth=truth)
    level_cost = {row.fidelity: row.compute_per_eval for row in ladder_report}
    if len({row.compute_kind for row in ladder_report}) != 1:
        raise SurrogateError("ladder rungs report different compute kinds; the budget cannot be shared")
    budget = int(evaluations) * float(level_cost[top])
    output = model.outputs[0].name
    if initial_by_level is None:
        initial_by_level = {level: int(initial_top) for level in levels}
    else:
        initial_by_level = {level: int(initial_by_level.get(level, initial_top)) for level in levels}
    master = max(int(evaluations), max(initial_by_level.values()))
    policy = StopPolicy() if stop is None else stop
    rows: list[SelectionStudyRow] = []
    for seed in seeds:
        doe = sample_ladder(experiment, window, {top: int(evaluations)}, seed=int(seed), output=output,
                            design_points=master)
        doe_top = doe.rungs[top]
        position = int(np.argmin(doe_top.y))
        doe_inputs = tuple(float(v) for v in doe_top.x_si[position])
        rows.append(SelectionStudyRow(
            arm="fixed-doe", seed=int(seed), top_evaluations=int(evaluations),
            flops_spent=float(doe_top.source.compute_magnitude), best_value=float(doe_top.y[position]),
            best_inputs_si=doe_inputs, truth_value=_truth_at(truth, output, window, doe_inputs),
            regret=None if optimum is None or truth is None
            else float(_truth_at(truth, output, window, doe_inputs)) - float(optimum),
            stop_reason="fixed design (no loop)", detail={"sampler": doe_top.source.sampler}))

        bo = run_bo(experiment, window, {top: int(initial_top)}, budget, {top: float(level_cost[top])},
                    seed=int(seed), multi_fidelity=False, output=output, candidates=int(candidates),
                    max_steps=int(policy.max_steps), restarts=int(restarts), design_points=master)
        bo_inputs = tuple(bo.best_inputs_si)
        bo_truth = _truth_at(truth, output, window, bo_inputs)
        rows.append(SelectionStudyRow(
            arm="pure-bo", seed=int(seed), top_evaluations=int(bo.evaluations_by_level[top]),
            flops_spent=float(bo.spent), best_value=float(bo.best_value), best_inputs_si=bo_inputs,
            truth_value=bo_truth,
            regret=None if bo_truth is None or optimum is None else bo_truth - float(optimum),
            stop_reason=bo.stop_reason, detail={"campaign": _campaign_dict(bo)}))

        campaign = run_autonomous(experiment, window, initial_by_level, budget, level_cost, stop=policy,
                                  seed=int(seed), output=output, candidates=int(candidates), restarts=int(restarts),
                                  info_weight=info_weight, cost_power=cost_power, design_points=master)
        camp_inputs = tuple(campaign.best_inputs_si)
        camp_truth = _truth_at(truth, output, window, camp_inputs)
        rows.append(SelectionStudyRow(
            arm="autonomous", seed=int(seed), top_evaluations=campaign.top_evaluations,
            flops_spent=float(campaign.spent), best_value=float(campaign.best_value),
            best_inputs_si=camp_inputs, truth_value=camp_truth,
            regret=None if camp_truth is None or optimum is None else camp_truth - float(optimum),
            stop_reason=campaign.stop.reason, detail={"campaign": campaign.to_dict()}))
    return SelectionStudy(model_id=model.model_id, output=output, evaluations=int(evaluations), window=window,
                          seeds=tuple(int(s) for s in seeds),
                          ladder=tuple(r.to_dict() for r in ladder_report),
                          optimum=None if optimum is None else float(optimum), rows=tuple(rows))


def _campaign_dict(campaign) -> dict:
    """The E15-06 campaign document, stored in a study row's detail."""
    return campaign.to_dict()
