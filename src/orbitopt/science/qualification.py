"""Qualification on holdouts: preregistered thresholds, out-of-domain rejection (E28-02).

E28-01 built the promotion engine and ran it on seeds 0-1. Qualification
asks a different question, on data those seeds never touched: does each rung
stay accurate against the independent reference, does promotion beat the
fine-only control under equal fine-evaluation counts, and is every claim
made only inside the domain the qualification window covers?

The rules are pinned before the holdout is drawn:

* :func:`preregistered_thresholds` -- per-rung maximum errors against the
  DOP853 truth, a spend-ratio cap against the fine-only control, and the
  median-winner rule. Thresholds are sized from the canonical-input errors
  in E28-01 (31.8 km / 2.2 km / 5 m / 2 cm), not fitted to the holdout.
* The holdout seeds (100-103 for promotion, 9001 for rung accuracy) are
  disjoint from the E28-01 seeds (0, 1).
* :func:`classify_inputs` rejects anything outside the qualification window
  -- or outside the contract's declared bounds -- before any evaluation
  runs. A rejected input costs nothing and produces no observation.

Verdicts are aggregate and published with their negative results: a seed
where promotion loses is recorded, not dropped, and the overall verdict
fails when any preregistered gate fails.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.stats.qmc import LatinHypercube

from orbitopt.optimization import canonical_digest

from .contract import check_domain
from .errors import ContractError, QualificationError
from .promotion import PromotionPlan, PromotionExperiment, run_promotion
from .registry import ExperimentCase
from .surrogates.design import DesignWindow

__all__ = ["DEFAULT_LIMITS", "DEFAULT_HOLDOUT_N", "DEFAULT_HOLDOUT_SEED", "DEFAULT_QUALIFICATION_SEEDS",
           "DomainDecision", "PromotionQualification", "QualificationReport", "QualificationThresholds",
           "RungAccuracyRow", "SeedComparison", "build_report", "classify_inputs", "measure_rung_accuracy",
           "preregistered_thresholds", "probe_out_of_domain", "qualify_promotion", "require_in_domain"]

DEFAULT_QUALIFICATION_SEEDS = (100, 101, 102, 103)
"""Promotion holdout seeds, disjoint from the E28-01 seeds (0, 1)."""

DEFAULT_HOLDOUT_SEED = 9001
"""Rung-accuracy holdout seed, disjoint from the E28-01 seeds and qualification seeds."""

DEFAULT_HOLDOUT_N = 16
"""Latin-hypercube points in the rung-accuracy holdout."""

DEFAULT_LIMITS = (
    "Qualified only inside the 0.25 design window around the canonical inputs; outside it, "
    "inputs are rejected, not extrapolated.",
    "The reference is an independent DOP853 integration of the same two-body + J2 equations, "
    "not independent physics: agreement measures discretisation and the J2 omission only.",
    "Winner miss distance is dominated by design coverage (48 screened points versus 6 direct "
    "fine points), not by rung fidelity; four seeds cannot establish a promotion win.",
    "Costs are flop_estimate units from the case, not wall time or energy.",
)
"""Limits every qualification report carries, whatever its verdict."""


@dataclass(frozen=True)
class QualificationThresholds:
    """Preregistered gates, pinned before the holdout is drawn.

    ``max_error_m`` is per fidelity: the worst per-component absolute error
    against the truth on the holdout must stay at or below it.
    ``max_spend_ratio`` caps the median promotion spend at that multiple of
    the median fine-only spend over the same seeds. When
    ``require_median_winner_le`` is true, the median promotion winner miss
    must not exceed the median fine-only winner miss.
    """

    max_error_m: Mapping[str, float]
    max_spend_ratio: float = 1.5
    require_median_winner_le: bool = True

    def __post_init__(self):
        if not self.max_error_m:
            raise QualificationError("qualification thresholds need a per-rung error cap")
        for fidelity, cap in self.max_error_m.items():
            if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not math.isfinite(cap) or cap <= 0:
                raise QualificationError(f"threshold for {fidelity!r} must be a positive finite error cap, "
                                         f"got {cap!r}")
        if not math.isfinite(self.max_spend_ratio) or self.max_spend_ratio <= 0:
            raise QualificationError(f"max_spend_ratio must be positive, got {self.max_spend_ratio!r}")

    def to_dict(self) -> dict:
        return {"max_error_m": dict(self.max_error_m), "max_spend_ratio": self.max_spend_ratio,
                "require_median_winner_le": self.require_median_winner_le}


def preregistered_thresholds() -> QualificationThresholds:
    """The E28-02 thresholds, sized from canonical-input errors only.

    Canonical errors (E28-01): Kepler 31.8 km, coarse 2.2 km, mid 5 m,
    fine 2 cm. Each cap sits roughly an order of magnitude above its
    canonical error, so a pass means the rung stayed in its known error
    class across the window, and a failure means a genuine regime change.
    """
    return QualificationThresholds(
        max_error_m={"kepler-2body": 200_000.0, "rk4-j2-coarse": 10_000.0, "rk4-j2-mid": 100.0,
                     "rk4-j2-fine": 1.0},
        max_spend_ratio=1.5, require_median_winner_le=True)


@dataclass(frozen=True)
class DomainDecision:
    """Whether an input may be evaluated under qualification: ``in_domain``, ``out_of_window`` or ``out_of_contract``."""

    status: str
    reasons: tuple[str, ...] = ()

    @property
    def accepted(self) -> bool:
        return self.status == "in_domain"

    def to_dict(self) -> dict:
        return {"status": self.status, "reasons": list(self.reasons)}


def classify_inputs(experiment: ExperimentCase, window: DesignWindow,
                    inputs_si: Mapping[str, float]) -> DomainDecision:
    """Gate one SI input set against the contract bounds, then the qualification window.

    Pure classification: no evaluation runs. Contract violations (missing,
    non-finite or out-of-bounds values) outrank window violations, since
    the contract is the wider domain.
    """
    model = experiment.contract
    if window.model_id != model.model_id:
        raise QualificationError(f"window is for {window.model_id}, the case is {model.model_id}")
    problems: list[str] = []
    for name in window.names:
        if name not in inputs_si:
            problems.append(f"{name}: missing")
            continue
        value = inputs_si[name]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            problems.append(f"{name}: {value!r} is not a finite number")
            continue
        try:
            check_domain(model.field(name), float(value))
        except ContractError as exc:
            problems.append(str(exc))
    if problems:
        return DomainDecision("out_of_contract", tuple(problems))
    outside: list[str] = []
    for name, low, high in zip(window.names, window.lower_si, window.upper_si):
        unit = (float(inputs_si[name]) - low) / (high - low)
        if unit < -1e-12 or unit > 1.0 + 1e-12:
            outside.append(f"{name}: {inputs_si[name]} outside qualified window [{low}, {high}]")
    if outside:
        return DomainDecision("out_of_window", tuple(outside))
    return DomainDecision("in_domain")


def require_in_domain(experiment: ExperimentCase, window: DesignWindow,
                      inputs_si: Mapping[str, float]) -> None:
    """Raise :class:`QualificationError` unless :func:`classify_inputs` accepts the input."""
    decision = classify_inputs(experiment, window, inputs_si)
    if not decision.accepted:
        raise QualificationError(f"input rejected ({decision.status}): " + "; ".join(decision.reasons))


def probe_out_of_domain(experiment: ExperimentCase, window: DesignWindow,
                        probes: Sequence[Mapping[str, float]]) -> tuple[dict, ...]:
    """Classify each probe input, evaluating nothing; one record per probe, in probe order."""
    records = []
    for inputs in probes:
        decision = classify_inputs(experiment, window, inputs)
        records.append({"inputs_si": {name: float(inputs[name]) for name in window.names if name in inputs},
                        "status": decision.status, "reasons": list(decision.reasons), "evaluated": False})
    return tuple(records)


@dataclass(frozen=True)
class RungAccuracyRow:
    """One fidelity's holdout errors against the truth: worst and median per-component absolute error."""

    fidelity: str
    n: int
    max_error_m: float
    median_error_m: float
    max_cost: float
    threshold_m: float
    passed: bool

    def to_dict(self) -> dict:
        return {"fidelity": self.fidelity, "n": self.n, "max_error_m": self.max_error_m,
                "median_error_m": self.median_error_m, "max_cost": self.max_cost,
                "threshold_m": self.threshold_m, "passed": self.passed}


def measure_rung_accuracy(experiment: ExperimentCase, truth: Callable[[Mapping[str, float]], Mapping[str, float]],
                          window: DesignWindow, thresholds: QualificationThresholds,
                          *, n: int = DEFAULT_HOLDOUT_N, seed: int = DEFAULT_HOLDOUT_SEED) -> tuple[RungAccuracyRow, ...]:
    """Per-rung max/median error against ``truth`` on ``n`` holdout LHS points of ``window``.

    Error is the largest absolute deviation over the truth's output names,
    per point, as in the E28-01 rung tests. The holdout seed is preregistered
    and disjoint from the design seeds the promotion arms draw from.
    """
    model = experiment.contract
    missing = [fidelity for fidelity in model.fidelities if fidelity not in thresholds.max_error_m]
    if missing:
        raise QualificationError(f"thresholds cover no error cap for {missing}; preregister one per rung")
    if n < 2:
        raise QualificationError(f"rung-accuracy holdout needs at least 2 points, got {n}")
    cube = LatinHypercube(d=window.dimension, seed=int(seed)).random(int(n))
    errors: dict[str, list[float]] = {fidelity: [] for fidelity in model.fidelities}
    costs: dict[str, list[float]] = {fidelity: [] for fidelity in model.fidelities}
    for row in window.denormalize(cube):
        inputs = {name: float(value) for name, value in zip(window.names, row)}
        require_in_domain(experiment, window, inputs)
        reference = truth(inputs)
        if not reference or any(not math.isfinite(float(x)) for x in reference.values()):
            raise QualificationError("holdout truth must contain finite outputs")
        for fidelity in model.fidelities:
            evaluation = experiment.evaluate(dict(inputs), fidelity)
            errors[fidelity].append(max(abs(float(evaluation.outputs[name]) - float(reference[name]))
                                        for name in reference))
            costs[fidelity].append(float(evaluation.compute.magnitude))
    return tuple(
        RungAccuracyRow(fidelity=fidelity, n=int(n), max_error_m=float(max(errors[fidelity])),
                        median_error_m=float(np.median(errors[fidelity])), max_cost=float(max(costs[fidelity])),
                        threshold_m=float(thresholds.max_error_m[fidelity]),
                        passed=float(max(errors[fidelity])) <= float(thresholds.max_error_m[fidelity]))
        for fidelity in model.fidelities)


@dataclass(frozen=True)
class SeedComparison:
    """Promotion versus fine-only on one holdout seed: winner miss, spend and evaluation counts."""

    seed: int
    promotion_miss_m: float
    fine_only_miss_m: float
    promotion_spent: float
    fine_only_spent: float
    promotion_evaluations: int
    fine_only_evaluations: int
    within_budget: bool

    @property
    def promotion_won(self) -> bool:
        return self.promotion_miss_m < self.fine_only_miss_m

    def to_dict(self) -> dict:
        return {"seed": self.seed, "promotion_miss_m": self.promotion_miss_m,
                "fine_only_miss_m": self.fine_only_miss_m, "promotion_spent": self.promotion_spent,
                "fine_only_spent": self.fine_only_spent, "promotion_evaluations": self.promotion_evaluations,
                "fine_only_evaluations": self.fine_only_evaluations, "within_budget": self.within_budget,
                "promotion_won": self.promotion_won}


@dataclass(frozen=True)
class PromotionQualification:
    """Aggregate promotion verdict over holdout seeds, with every losing seed kept as a negative result."""

    thresholds: QualificationThresholds
    seeds: tuple[int, ...]
    comparisons: tuple[SeedComparison, ...]
    promotion_median_miss_m: float
    fine_only_median_miss_m: float
    promotion_median_spent: float
    fine_only_median_spent: float
    spend_ratio: float
    within_budget: bool
    winner_passed: bool
    cost_passed: bool
    overall_passed: bool
    negative_results: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"thresholds": self.thresholds.to_dict(), "seeds": list(self.seeds),
                "comparisons": [c.to_dict() for c in self.comparisons],
                "promotion_median_miss_m": self.promotion_median_miss_m,
                "fine_only_median_miss_m": self.fine_only_median_miss_m,
                "promotion_median_spent": self.promotion_median_spent,
                "fine_only_median_spent": self.fine_only_median_spent, "spend_ratio": self.spend_ratio,
                "within_budget": self.within_budget, "winner_passed": self.winner_passed,
                "cost_passed": self.cost_passed, "overall_passed": self.overall_passed,
                "negative_results": list(self.negative_results)}


def _within_budget(experiment: PromotionExperiment) -> bool:
    return all(stage.spent <= stage.spec.compute_budget + 1e-9 and stage.evaluations <= stage.spec.max_evaluations
               for stage in experiment.stages)


def qualify_promotion(experiment: ExperimentCase, promotion_plan: PromotionPlan,
                      fine_only_plan: PromotionPlan, objective: Callable[[Mapping[str, float]], float],
                      thresholds: QualificationThresholds, *, window: DesignWindow,
                      seeds: Sequence[int] = DEFAULT_QUALIFICATION_SEEDS) -> PromotionQualification:
    """Run promotion and fine-only on each holdout seed and grade them against the preregistered gates."""
    if not seeds:
        raise QualificationError("qualify_promotion needs at least one holdout seed")
    if len(set(seeds)) != len(seeds):
        raise QualificationError("holdout seeds must be distinct")
    fine = experiment.contract.fidelities[-1]
    if len(fine_only_plan.stages) != 1 or fine_only_plan.stages[0].fidelity != fine:
        raise QualificationError("fine-only control must use only the finest fidelity")
    if len(promotion_plan.stages) < 2 or promotion_plan.stages[-1].fidelity != fine:
        raise QualificationError("promotion must end at the finest fidelity")
    comparisons: list[SeedComparison] = []
    for seed in seeds:
        promoted = run_promotion(experiment, promotion_plan, objective, window=window, seed=int(seed))
        control = run_promotion(experiment, fine_only_plan, objective, window=window, seed=int(seed))
        comparisons.append(SeedComparison(
            seed=int(seed), promotion_miss_m=float(promoted.winner.objective),
            fine_only_miss_m=float(control.winner.objective), promotion_spent=float(promoted.total_spent),
            fine_only_spent=float(control.total_spent), promotion_evaluations=int(promoted.total_evaluations),
            fine_only_evaluations=int(control.total_evaluations),
            within_budget=_within_budget(promoted) and _within_budget(control)))
    promo_miss = float(np.median([c.promotion_miss_m for c in comparisons]))
    fine_miss = float(np.median([c.fine_only_miss_m for c in comparisons]))
    promo_spent = float(np.median([c.promotion_spent for c in comparisons]))
    fine_spent = float(np.median([c.fine_only_spent for c in comparisons]))
    winner_passed = (not thresholds.require_median_winner_le) or promo_miss <= fine_miss
    within = all(c.within_budget for c in comparisons)
    cost_passed = within and fine_spent > 0.0 and promo_spent <= thresholds.max_spend_ratio * fine_spent
    negative = tuple(
        f"seed {c.seed}: promotion lost, miss {c.promotion_miss_m:.1f} m versus fine-only "
        f"{c.fine_only_miss_m:.1f} m (spent {c.promotion_spent:.0f} versus {c.fine_only_spent:.0f})"
        for c in comparisons if not c.promotion_won)
    return PromotionQualification(thresholds=thresholds, seeds=tuple(int(s) for s in seeds),
                                  comparisons=tuple(comparisons), promotion_median_miss_m=promo_miss,
                                  fine_only_median_miss_m=fine_miss, promotion_median_spent=promo_spent,
                                  fine_only_median_spent=fine_spent,
                                  spend_ratio=(promo_spent / fine_spent if fine_spent else math.inf),
                                  within_budget=within, winner_passed=winner_passed, cost_passed=cost_passed,
                                  overall_passed=winner_passed and cost_passed, negative_results=negative)


@dataclass(frozen=True)
class QualificationReport:
    """The whole E28-02 verdict: rung accuracy, promotion, OOD probes, limits, and the overall gate."""

    model_id: str
    contract_digest: str
    window: DesignWindow
    thresholds: QualificationThresholds
    holdout_seed: int
    holdout_n: int
    rung_accuracy: tuple[RungAccuracyRow, ...]
    promotion: PromotionQualification
    ood_probes: tuple[dict, ...]
    limits: tuple[str, ...]

    @property
    def accuracy_passed(self) -> bool:
        caps = self.thresholds.max_error_m
        if len(self.rung_accuracy) != len(caps) or {r.fidelity for r in self.rung_accuracy} != set(caps):
            return False
        return self.holdout_n >= 2 and all(
            row.passed and row.n == self.holdout_n and row.threshold_m == caps[row.fidelity]
            and 0 <= row.max_error_m <= row.threshold_m for row in self.rung_accuracy
        )

    @property
    def overall_passed(self) -> bool:
        return self.accuracy_passed and self.promotion.overall_passed

    def digest(self) -> str:
        return "sha256:" + canonical_digest(self.to_dict())

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "contract_digest": self.contract_digest,
                "window": self.window.to_dict(), "thresholds": self.thresholds.to_dict(),
                "holdout_seed": self.holdout_seed, "holdout_n": self.holdout_n,
                "rung_accuracy": [row.to_dict() for row in self.rung_accuracy],
                "promotion": self.promotion.to_dict(), "ood_probes": list(self.ood_probes),
                "limits": list(self.limits), "accuracy_passed": self.accuracy_passed,
                "overall_passed": self.overall_passed}

    def markdown(self) -> str:
        lines = [f"### Qualification of `{self.model_id}` (holdout seed {self.holdout_seed}, n={self.holdout_n})", "",
                 "| fidelity | n | max error (m) | median error (m) | max cost | threshold (m) | passed |",
                 "|---|---|---|---|---|---|---|"]
        for row in self.rung_accuracy:
            lines.append(f"| `{row.fidelity}` | {row.n} | {row.max_error_m:.6g} | {row.median_error_m:.6g} | "
                         f"{row.max_cost:.0f} | {row.threshold_m:.6g} | {'yes' if row.passed else 'NO'} |")
        lines += ["", f"Promotion over seeds {list(self.promotion.seeds)}: median miss "
                  f"{self.promotion.promotion_median_miss_m:.1f} m versus fine-only "
                  f"{self.promotion.fine_only_median_miss_m:.1f} m; median spend "
                  f"{self.promotion.promotion_median_spent:.0f} versus {self.promotion.fine_only_median_spent:.0f} "
                  f"(ratio {self.promotion.spend_ratio:.2f}, cap "
                  f"{self.promotion.thresholds.max_spend_ratio:.2f}); overall "
                  f"{'PASS' if self.overall_passed else 'FAIL'}.", ""]
        for note in self.promotion.negative_results:
            lines.append(f"- Negative result: {note}")
        for probe in self.ood_probes:
            lines.append(f"- OOD probe {probe['status']}: {probe['inputs_si']} "
                         f"({'rejected, nothing evaluated' if not probe['evaluated'] else 'evaluated'})")
        lines += ["", "Limits:"] + [f"- {limit}" for limit in self.limits]
        return "\n".join(lines)


def build_report(experiment: ExperimentCase, window: DesignWindow, thresholds: QualificationThresholds,
                 rung_accuracy: Sequence[RungAccuracyRow], promotion: PromotionQualification,
                 ood_probes: Sequence[Mapping], *, holdout_seed: int = DEFAULT_HOLDOUT_SEED,
                 holdout_n: int | None = None,
                 limits: Sequence[str] = DEFAULT_LIMITS) -> QualificationReport:
    """Assemble the report from its measured parts; the verdict is computed, never asserted."""
    if set(thresholds.max_error_m) != set(experiment.contract.fidelities):
        raise QualificationError("accuracy thresholds must match the experiment ladder")
    if promotion.thresholds != thresholds:
        raise QualificationError("promotion was graded against different thresholds")
    if holdout_n is None:
        holdout_n = rung_accuracy[0].n if rung_accuracy else 0
    return QualificationReport(model_id=experiment.contract.model_id,
                               contract_digest=experiment.contract.digest, window=window,
                               thresholds=thresholds, holdout_seed=int(holdout_seed), holdout_n=int(holdout_n),
                               rung_accuracy=tuple(rung_accuracy), promotion=promotion,
                               ood_probes=tuple(dict(p) for p in ood_probes), limits=tuple(limits))
