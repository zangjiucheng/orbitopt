"""Orbital uncertainty regimes and frozen evaluation protocols (E27-01).

E16/E16C built the neutral uncertainty kernel and the statistical rules that
ride on it: sampling provenance (:mod:`orbitopt.uncertainty.provenance`),
the DRO certification boundary (:mod:`orbitopt.optimization.dro`). This
module adapts those to orbital workflows. It invents no new statistics and
no new solver: it pins, in one frozen and serializable place, *which*
orbital quantities vary, *how far* a shifted regime moves from the nominal
one, *how much* each stage may spend, and *which claims* each sampling
batch may support. E27-02 composes and verifies against this protocol; a
later task that needs a different regime must supersede the protocol, not
quietly re-tune it mid-run.

Two regimes
-----------
``NOMINAL`` is the calibrated reference law: a correlated-Gaussian
initial-state error (position in km, velocity in km/s, so position and
velocity errors are correlated, as navigation solutions produce them),
epoch offset, drag and SRP scale factors, burn execution scale and
direction error, and a central-parameter scale. ``SHIFTED`` is never
declared independently. It is derived from nominal by one
:class:`RegimeShift`: every variable's mean moves by a pinned number of
its own standard deviations and its spread inflates by one pinned factor,
with the support window widened about the nominal mean by the same factor.
A shifted registry that could not be recomputed from nominal plus the
shift would be a second, un-audited truth.

Budgets and stages
------------------
``SEARCH`` spends the smaller budget under scrambled Sobol (randomized
QMC). Search is for ranking designs, not for confidence statements.
``VERIFICATION`` spends the larger budget under plain Monte Carlo (IID)
with a seed disjoint from every search seed, and is the only stage that
may issue an i.i.d. confidence interval. The two stages are pinned in one
:class:`EvaluationBudget`; a protocol that let verification reuse the
search seed, or verification shrink below search, would not be a
verification.

IID confidence is not QMC convergence
-------------------------------------
:func:`convergence_assessment` names, for any :class:`SamplingPlan`, what
its error evidence *is*: an IID plan earns confidence intervals, a
randomized-QMC plan earns a replicate-spread interval, and a deterministic
Sobol or LHS plan earns neither — only a point estimate whose convergence
must be shown by refinement, never by an interval. The assessment is
derived from provenance, never self-declared, and
:func:`require_confidence_interval` refuses to let a non-IID batch pose
as one.

DRO applicability
-----------------
:func:`assess_dro_applicability` declares, before any solve, whether a
distributionally robust claim of a given kind can be searched for and
whether it can be certified over a continuum, in the sense of E16C-06.
Moment ambiguity sets need a bounded support carried by the protocol's
support windows; Wasserstein and total-variation balls need an empirical
reference law, which the continuous nominal/shifted laws are not, and
their continuum values are approximate bounds, never exact. Every DRO
certification also needs an IID verification plan, because the mean-shift
laws are refuted with i.i.d. intervals (E16C-05). The verdict is a
declaration with reasons, so a ``not_applicable`` verdict is a retained
negative result, not a silent skip.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .distributions import CorrelatedGaussian, Distribution, Normal
from .errors import UncertaintyError
from .provenance import SamplingContractError, iid_compatible, provenance_of, require_iid, require_rqmc
from .registry import UncertaintyRegistry
from .variables import RandomVariable, random_variable_from_dict

ORBITAL_PROTOCOL_SCHEMA_VERSION = "orbitopt-orbital-uncertainty/1"
"""Version stamped into every serialized :class:`OrbitalUncertaintyProtocol`."""

# One prime stride separates replicate seeds, as in StatisticalOptions.
_REPLICATE_STRIDE = 104729


class Regime(str, Enum):
    """The two pinned uncertainty regimes of an orbital protocol."""

    NOMINAL = "nominal"
    SHIFTED = "shifted"


class Stage(str, Enum):
    """Which half of a frozen protocol a sampling plan belongs to."""

    SEARCH = "search"
    VERIFICATION = "verification"


# ---------------------------------------------------------------------------
# Nominal variables
# ---------------------------------------------------------------------------

def nominal_variables() -> tuple[RandomVariable, ...]:
    """The pinned nominal orbital uncertain quantities, in registry order.

    Sigmas are stated in the declared unit. The initial-state error is a
    single 6-D correlated Gaussian (position then velocity, Cartesian in
    the frame the caller propagates in); its support window is +-3 sigma
    per axis, the window the registry clips to. Scale factors are centred
    on 1.0. These numbers are the E27-01 pin: changing one changes the
    protocol digest and is a protocol revision, not a tuning knob.
    """
    position_sd, velocity_sd = 0.5, 0.001  # km, km/s
    return (
        RandomVariable(
            "initial_state_error",
            ("km", "km", "km", "km/s", "km/s", "km/s"),
            CorrelatedGaussian(
                (0.0,) * 6,
                tuple(tuple(position_sd ** 2 if i == j and i < 3 else velocity_sd ** 2 if i == j else 0.0
                            for j in range(6)) for i in range(6))),
            lower=(-3 * position_sd,) * 3 + (-3 * velocity_sd,) * 3,
            upper=(3 * position_sd,) * 3 + (3 * velocity_sd,) * 3),
        RandomVariable("epoch_offset", "s", Normal(0.0, 10.0), lower=-30.0, upper=30.0),
        RandomVariable("drag_scale", "1", Normal(1.0, 0.05), lower=0.85, upper=1.15),
        RandomVariable("srp_scale", "1", Normal(1.0, 0.05), lower=0.85, upper=1.15),
        RandomVariable("burn_scale", "1", Normal(1.0, 0.01), lower=0.97, upper=1.03),
        RandomVariable("burn_direction_error", "rad", Normal(0.0, 0.001), lower=-0.003, upper=0.003),
        RandomVariable("central_parameter_scale", "1", Normal(1.0, 0.001), lower=0.997, upper=1.003),
    )


# ---------------------------------------------------------------------------
# Shift
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RegimeShift:
    """How the shifted regime is derived from nominal, per variable.

    ``mean_shift_sigmas`` gives one shift, in units of that variable's own
    nominal standard deviation, per variable name; ``scale_inflation``
    multiplies every standard deviation (and hence every covariance) and
    widens each support window about the nominal mean by the same factor.
    A shift with no entry for a variable leaves that variable's mean
    unmoved but still inflates its spread.
    """

    mean_shift_sigmas: tuple[tuple[str, float], ...] = ()
    scale_inflation: float = 1.5

    def __post_init__(self):
        if isinstance(self.mean_shift_sigmas, (str, bytes, Mapping)):
            raise UncertaintyError("RegimeShift mean_shift_sigmas must be a sequence of (name, shift) pairs")
        seen = set()
        entries = []
        try:
            raw_entries = tuple(self.mean_shift_sigmas)
        except TypeError as exc:
            raise UncertaintyError("RegimeShift mean_shift_sigmas must be a sequence of (name, shift) pairs") from exc
        for entry in raw_entries:
            if isinstance(entry, (str, bytes, Mapping)):
                raise UncertaintyError(f"RegimeShift entry {entry!r} must be a (name, shift) pair")
            try:
                pair = tuple(entry)
            except TypeError as exc:
                raise UncertaintyError(f"RegimeShift entry {entry!r} must be a (name, shift) pair") from exc
            if len(pair) != 2:
                raise UncertaintyError(f"RegimeShift entry {entry!r} must be a (name, shift) pair")
            name, shift = pair
            if not isinstance(name, str) or not name or name != name.strip():
                raise UncertaintyError(f"RegimeShift entry name {name!r} is blank")
            if name in seen:
                raise UncertaintyError(f"RegimeShift lists {name!r} twice")
            seen.add(name)
            if isinstance(shift, bool):
                raise UncertaintyError(f"RegimeShift for {name!r}: shift {shift!r} is not a number")
            try:
                value = float(shift)
            except (TypeError, ValueError) as exc:
                raise UncertaintyError(f"RegimeShift for {name!r}: shift {shift!r} is not a number") from exc
            if not math.isfinite(value):
                raise UncertaintyError(f"RegimeShift for {name!r}: shift must be finite")
            entries.append((name, value))
        object.__setattr__(self, "mean_shift_sigmas", tuple(entries))
        if isinstance(self.scale_inflation, bool):
            raise UncertaintyError(f"RegimeShift scale_inflation {self.scale_inflation!r} is not a number")
        try:
            inflation = float(self.scale_inflation)
        except (TypeError, ValueError) as exc:
            raise UncertaintyError(f"RegimeShift scale_inflation {self.scale_inflation!r} is not a number") from exc
        if not math.isfinite(inflation) or inflation < 1.0:
            raise UncertaintyError(f"RegimeShift scale_inflation must be finite and >= 1.0, got {inflation}")
        object.__setattr__(self, "scale_inflation", inflation)

    def shift_for(self, name: str) -> float:
        """The mean shift, in nominal sigmas, pinned for ``name`` (0 when unlisted)."""
        return dict(self.mean_shift_sigmas).get(name, 0.0)


def _widened_bounds(variable: RandomVariable, inflation: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Support window widened about the nominal mean by ``inflation`` (finite sides only)."""
    mean = np.asarray(variable.distribution.mean(), dtype=float)
    lower = tuple(m + (lo - m) * inflation if math.isfinite(lo) else lo
                  for lo, m in zip(variable.lower, mean))
    upper = tuple(m + (hi - m) * inflation if math.isfinite(hi) else hi
                  for hi, m in zip(variable.upper, mean))
    return lower, upper


def shifted_variable(variable: RandomVariable, shift: RegimeShift) -> RandomVariable:
    """``variable`` moved into the shifted regime by ``shift``.

    Only the Gaussian kinds the nominal pin uses can be shifted exactly:
    a scalar ``Normal`` and a ``CorrelatedGaussian``. Anything else raises
    rather than being approximated into a different law.
    """
    if not isinstance(variable, RandomVariable):
        raise UncertaintyError(f"shifted_variable needs a RandomVariable, got {type(variable).__name__}")
    if not isinstance(shift, RegimeShift):
        raise UncertaintyError(f"shifted_variable needs a RegimeShift, got {type(shift).__name__}")
    dist = variable.distribution
    lower, upper = _widened_bounds(variable, shift.scale_inflation)
    if isinstance(dist, Normal):
        sigma = dist.sigma * shift.scale_inflation
        return RandomVariable(variable.name, variable.unit,
                              Normal(dist.mu + shift.shift_for(variable.name) * dist.sigma, sigma),
                              lower=lower, upper=upper, integer=variable.integer)
    if isinstance(dist, CorrelatedGaussian):
        base_cov = np.asarray(dist.covariance_matrix, dtype=float)
        sym_cov = 0.5 * (base_cov + base_cov.T)
        sd = np.sqrt(np.diag(sym_cov))
        mean = tuple(m + shift.shift_for(variable.name) * s for m, s in zip(dist.mean_vector, sd))
        scaled_cov = sym_cov * (shift.scale_inflation ** 2)
        cov = tuple(tuple(float(v) for v in row) for row in scaled_cov)
        return RandomVariable(variable.name, variable.unit, CorrelatedGaussian(mean, cov),
                              lower=lower, upper=upper, integer=variable.integer)
    raise UncertaintyError(
        f"cannot shift {variable.name!r}: distribution kind {dist.kind!r} is not a Gaussian kind; "
        "the shifted regime is defined only for Normal / CorrelatedGaussian variables")


def shifted_variables(variables: Sequence[RandomVariable], shift: RegimeShift) -> tuple[RandomVariable, ...]:
    """Every nominal variable moved into the shifted regime by ``shift``."""
    return tuple(shifted_variable(v, shift) for v in variables)


# ---------------------------------------------------------------------------
# Budgets and sampling plans
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvaluationBudget:
    """The pinned spend of one protocol, split by stage.

    Verification must spend at least as much as search and must not draw
    under any search seed (including randomized-QMC replicate seeds), or
    it is not an independent audit. Confidence is an IID-stage property:
    it is recorded here so a verification plan cannot quietly re-tune it.
    """

    search_n: int = 512
    verification_n: int = 2048
    rqmc_replicates: int = 4
    confidence: float = 0.95
    search_seed: int = 20261201
    verification_seed: int = 20261202

    def __post_init__(self):
        for name in ("search_n", "verification_n"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 4:
                raise UncertaintyError(f"EvaluationBudget {name} must be an integer >= 4, got {value!r}")
        if (not isinstance(self.rqmc_replicates, int) or isinstance(self.rqmc_replicates, bool)
                or self.rqmc_replicates < 0 or self.rqmc_replicates == 1):
            raise UncertaintyError(f"rqmc_replicates must be 0 or an integer >= 2, got {self.rqmc_replicates!r}")
        if self.verification_n < self.total_search_draws():
            raise UncertaintyError(
                f"verification_n ({self.verification_n}) must be at least total search draws "
                f"({self.total_search_draws()} = search_n {self.search_n} * {max(self.rqmc_replicates, 1)}): "
                "verification is the larger, independent spend")
        if isinstance(self.confidence, bool):
            raise UncertaintyError(f"EvaluationBudget confidence {self.confidence!r} is not a number")
        try:
            confidence = float(self.confidence)
        except (TypeError, ValueError) as exc:
            raise UncertaintyError(f"EvaluationBudget confidence {self.confidence!r} is not a number") from exc
        if not 0.5 <= confidence < 1.0:
            raise UncertaintyError(f"EvaluationBudget confidence must lie in [0.5, 1), got {confidence}")
        object.__setattr__(self, "confidence", confidence)
        for name in ("search_seed", "verification_seed"):
            seed_val = getattr(self, name)
            if not isinstance(seed_val, int) or isinstance(seed_val, bool) or seed_val < 0:
                raise UncertaintyError(f"EvaluationBudget {name} must be a non-negative integer seed, got {seed_val!r}")
        if self.verification_seed in self.search_seeds():
            raise UncertaintyError(f"verification_seed {self.verification_seed} collides with a search seed "
                                   f"{self.search_seeds()}: verification must be seed-disjoint from search")

    def search_seeds(self) -> tuple[int, ...]:
        """Every seed search draws under: the base seed plus one per RQMC replicate."""
        if not self.rqmc_replicates:
            return (self.search_seed,)
        return tuple(self.search_seed + _REPLICATE_STRIDE * r for r in range(self.rqmc_replicates))

    def total_search_draws(self) -> int:
        """Rows search draws in total, counting every RQMC replicate."""
        return self.search_n * max(self.rqmc_replicates, 1)


@dataclass(frozen=True)
class SamplingPlan:
    """One stage's pinned sampling: method, scramble, spend, seed, provenance.

    Provenance is derived from ``(method, scramble)`` by the E16C-05
    contract, never declared, so a plan cannot call itself IID while
    drawing Sobol rows.
    """

    stage: Stage
    method: str
    scramble: bool
    n: int
    seed: int
    rqmc_replicates: int = 0

    def __post_init__(self):
        if not isinstance(self.stage, Stage):
            raise UncertaintyError(f"SamplingPlan stage must be a Stage, got {self.stage!r}")
        if not isinstance(self.scramble, bool):
            raise UncertaintyError(f"SamplingPlan scramble must be a bool, got {self.scramble!r}")
        if not isinstance(self.n, int) or isinstance(self.n, bool) or self.n < 4:
            raise UncertaintyError(f"SamplingPlan n must be an integer >= 4, got {self.n!r}")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise UncertaintyError(f"SamplingPlan seed must be a non-negative integer, got {self.seed!r}")
        if (not isinstance(self.rqmc_replicates, int) or isinstance(self.rqmc_replicates, bool)
                or self.rqmc_replicates < 0 or self.rqmc_replicates == 1):
            raise UncertaintyError(f"rqmc_replicates must be 0 or an integer >= 2, got {self.rqmc_replicates!r}")
        if self.rqmc_replicates and not (self.method == "sobol" and self.scramble):
            raise UncertaintyError("rqmc_replicates requires method 'sobol' with scramble=True "
                                   "(randomized QMC), the only batch with replicates to spread over")
        if not self.scramble and self.method != "sobol":
            raise UncertaintyError(f"scramble=False only describes the sobol method, not {self.method!r}")
        # provenance_of raises UncertaintyError on an unknown method.
        provenance_of(self.method, self.scramble)

    @property
    def provenance(self) -> str:
        """What the drawn batch is (E16C-05): derived, never self-declared."""
        return provenance_of(self.method, self.scramble)

    def seeds(self) -> tuple[int, ...]:
        """Every seed this plan draws under: base plus one per RQMC replicate."""
        if not self.rqmc_replicates:
            return (self.seed,)
        return tuple(self.seed + _REPLICATE_STRIDE * r for r in range(self.rqmc_replicates))


def search_plan(budget: EvaluationBudget) -> SamplingPlan:
    """The pinned search plan: scrambled Sobol, so ranking converges faster than IID rows."""
    return SamplingPlan(Stage.SEARCH, "sobol", True, budget.search_n, budget.search_seed,
                        rqmc_replicates=budget.rqmc_replicates)


def verification_plan(budget: EvaluationBudget) -> SamplingPlan:
    """The pinned verification plan: plain Monte Carlo, IID, seed-disjoint from search."""
    return SamplingPlan(Stage.VERIFICATION, "monte-carlo", True, budget.verification_n, budget.verification_seed)


@dataclass(frozen=True)
class ConvergenceAssessment:
    """What one plan's error evidence is, and what it may not be used for.

    ``interval_allowed`` is True only for IID plans (confidence intervals)
    and randomized-QMC plans (replicate-spread intervals). Deterministic
    Sobol and LHS plans support point estimates only; their convergence is
    shown by refinement (doubling ``n`` and watching the estimate move),
    never by an interval.
    """

    provenance: str
    kind: str
    interval_allowed: bool
    description: str


def convergence_assessment(plan: SamplingPlan) -> ConvergenceAssessment:
    """Classify ``plan`` by provenance: IID confidence vs QMC convergence.

    The kind is derived from provenance, so a plan cannot be re-labelled
    after the fact; a deterministic-Sobol plan asked for an interval
    here still gets the point-estimate-only verdict.
    """
    if not isinstance(plan, SamplingPlan):
        raise UncertaintyError(f"convergence_assessment needs a SamplingPlan, got {type(plan).__name__}")
    if plan.provenance == "IID":
        return ConvergenceAssessment(
            "IID", "iid_confidence", True,
            "independent draws: exact (Clopper-Pearson) and asymptotic (Student-t, bootstrap, "
            "Hoeffding) confidence intervals apply at the pinned confidence")
    if plan.provenance == "RANDOMIZED_QMC":
        if plan.rqmc_replicates:
            return ConvergenceAssessment(
                "RANDOMIZED_QMC", "rqmc_replicate_spread", True,
                f"{plan.rqmc_replicates} independently scrambled replicates: an expectation interval "
                "from the spread across replicates applies; feasibility (binomial) intervals do not")
        return ConvergenceAssessment(
            "RANDOMIZED_QMC", "rqmc_point_estimate_only", False,
            "one scrambled batch is unbiased but has no replicate spread to estimate error from: "
            "point estimate only until replicates are drawn")
    if plan.provenance == "QMC_SOBOL":
        return ConvergenceAssessment(
            "QMC_SOBOL", "qmc_point_estimate_only", False,
            "deterministic quadrature: convergence is a discrepancy / integrand-regularity "
            "statement, shown by refinement, never by a probabilistic interval")
    return ConvergenceAssessment(
        "LHS", "lhs_point_estimate_only", False,
        "stratified randomization: unbiased, but no replicate error estimate is in scope; "
        "point estimate only")


def require_confidence_interval(plan: SamplingPlan, statistic: str) -> None:
    """Refuse an i.i.d. confidence interval on any plan that is not IID.

    QMC convergence (replicate spread or refinement) is a different
    statement from IID confidence; this gate keeps the two from being
    quoted interchangeably.
    """
    if not isinstance(plan, SamplingPlan):
        raise UncertaintyError(f"require_confidence_interval needs a SamplingPlan, got {type(plan).__name__}")
    require_iid(plan.provenance, statistic)


def require_replicate_spread(plan: SamplingPlan, estimator: str) -> None:
    """Refuse a randomized-QMC replicate-spread estimate on a non-RQMC plan."""
    if not isinstance(plan, SamplingPlan):
        raise UncertaintyError(f"require_replicate_spread needs a SamplingPlan, got {type(plan).__name__}")
    require_rqmc(plan.provenance, estimator)
    if not plan.rqmc_replicates:
        raise SamplingContractError(
            f"{estimator} needs at least two independently scrambled replicates, but this "
            f"RANDOMIZED_QMC plan draws one batch under seed {plan.seed}")


# ---------------------------------------------------------------------------
# DRO applicability
# ---------------------------------------------------------------------------

DRO_KINDS = ("moment", "wasserstein", "total-variation")
"""Ambiguity-set kinds the E16 DRO machinery implements (E16-07)."""

DRO_SCOPES = ("moment_bound_exact_possible", "empirical_ambiguity_exact_only",
              "continuous_support_approximate_only", "not_applicable")
"""Certification scopes an orbital DRO declaration may take (cf. DroScope in E16C-06)."""


@dataclass(frozen=True)
class DroApplicability:
    """A pre-solve DRO declaration: searchable, certifiable, and why.

    ``searchable`` means a DRO objective can be evaluated over the
    ambiguity set at all; ``certifiable`` means a continuum (support)
    claim can stand up in independent verification, which additionally
    needs the verification plan to be IID and, for moment sets, a bounded
    support carried by the protocol. A declaration with
    ``searchable=False`` is a retained negative result, not a skip.
    """

    kind: str
    scope: str
    searchable: bool
    certifiable: bool
    reasons: tuple[str, ...] = ()

    def __post_init__(self):
        if self.kind not in DRO_KINDS:
            raise UncertaintyError(f"DroApplicability kind {self.kind!r} is not one of {DRO_KINDS}")
        if self.scope not in DRO_SCOPES:
            raise UncertaintyError(f"DroApplicability scope {self.scope!r} is not one of {DRO_SCOPES}")
        if self.certifiable and not self.searchable:
            raise UncertaintyError("a DRO declaration cannot be certifiable but not searchable")
        object.__setattr__(self, "reasons", tuple(self.reasons))


def assess_dro_applicability(*, kind: str, support_bounded: bool, empirical_reference: bool = False,
                             verification: SamplingPlan | None = None) -> DroApplicability:
    """Declare whether a DRO claim of ``kind`` applies under this protocol.

    ``support_bounded`` states whether the ambiguity set is confined to a
    bounded support the protocol's support windows carry (finite on every
    axis of the variables it ranges over). ``empirical_reference`` states
    whether an empirical reference law is supplied; the pinned nominal
    and shifted laws are continuous Gaussians, so it is False by default.
    ``verification`` defaults to an IID plan, since certification without
    one is not on offer; pass the protocol's verification plan to check.
    """
    reasons: list[str] = []
    if kind not in DRO_KINDS:
        raise UncertaintyError(f"unknown DRO ambiguity kind {kind!r}: not one of {DRO_KINDS}")
    if not isinstance(support_bounded, (bool, np.bool_)):
        raise UncertaintyError(f"support_bounded must be a bool, got {support_bounded!r}")
    if not isinstance(empirical_reference, (bool, np.bool_)):
        raise UncertaintyError(f"empirical_reference must be a bool, got {empirical_reference!r}")
    support_bounded = bool(support_bounded)
    empirical_reference = bool(empirical_reference)
    if verification is None:
        verification = verification_plan(EvaluationBudget())
    elif not isinstance(verification, SamplingPlan):
        raise UncertaintyError(f"verification must be a SamplingPlan, got {type(verification).__name__}")
    if not iid_compatible(verification.provenance):
        reasons.append(
            f"verification provenance is {verification.provenance}, not IID: mean-shift laws are "
            "refuted with i.i.d. intervals, so no DRO claim can be certified from this plan")

    if kind == "moment":
        if support_bounded:
            searchable, certifiable = True, iid_compatible(verification.provenance)
            reasons.append("moment set over a bounded, carried support: the continuum supremum is "
                           "attainable by a two-point chord law, subject to convexity declared at solve time")
            scope = "moment_bound_exact_possible"
        else:
            searchable, certifiable = True, False
            reasons.append("moment set over an unbounded support: searchable, but no continuum "
                           "exactness claim can stand without a declared, carried support")
            scope = "continuous_support_approximate_only"
    elif kind in ("wasserstein", "total-variation"):
        if not empirical_reference:
            searchable, certifiable = False, False
            reasons.append(f"{kind} balls are defined around an empirical reference law; the pinned "
                           "nominal/shifted orbital laws are continuous Gaussians, so no reference "
                           "exists to ball around")
            scope = "not_applicable"
        else:
            searchable, certifiable = True, False
            reasons.append(f"{kind} over an empirical reference is exact only on the reference atoms "
                           "and, over a continuum, only an approximate bound with stated slack")
            scope = "empirical_ambiguity_exact_only" if not support_bounded else "continuous_support_approximate_only"
    else:  # pragma: no cover - kind was validated above
        raise AssertionError(kind)

    if certifiable and not iid_compatible(verification.provenance):  # pragma: no cover - guarded above
        certifiable = False
    return DroApplicability(kind, scope, searchable, certifiable, tuple(reasons))


# ---------------------------------------------------------------------------
# The frozen protocol
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrbitalUncertaintyProtocol:
    """One frozen orbital uncertainty protocol: nominal laws, shift, budgets.

    Frozen in the dataclass sense and by convention: every field is
    validated at construction, serialization round-trips by value, and
    :meth:`digest` fingerprints the canonical JSON so two protocols that
    mean the same thing agree, and any re-tuning changes the digest.
    ``variables`` are the nominal laws; the shifted regime is always
    recomputed from them plus ``shift``, never stored separately.
    """

    protocol_id: str = "e27-01-orbital-uncertainty"
    variables: tuple[RandomVariable, ...] = field(default_factory=nominal_variables)
    shift: RegimeShift = field(default_factory=lambda: RegimeShift(
        mean_shift_sigmas=(("initial_state_error", 1.0), ("epoch_offset", 1.5), ("drag_scale", 2.0),
                           ("srp_scale", 1.0), ("burn_scale", 1.0), ("burn_direction_error", 1.0),
                           ("central_parameter_scale", 0.5)),
        scale_inflation=1.5))
    budget: EvaluationBudget = field(default_factory=EvaluationBudget)
    schema_version: str = ORBITAL_PROTOCOL_SCHEMA_VERSION

    def __post_init__(self):
        if not isinstance(self.protocol_id, str) or not self.protocol_id.strip():
            raise UncertaintyError(f"protocol_id {self.protocol_id!r} is blank")
        variables = tuple(self.variables)
        if not variables:
            raise UncertaintyError("a protocol needs at least one nominal variable")
        names = [v.name for v in variables]
        if len(set(names)) != len(names):
            raise UncertaintyError(f"duplicate variable names in protocol: {names}")
        for v in variables:
            if not isinstance(v, RandomVariable):
                raise UncertaintyError(f"protocol variable {v!r} is not a RandomVariable")
        if not isinstance(self.shift, RegimeShift):
            raise UncertaintyError(f"protocol shift {self.shift!r} is not a RegimeShift")
        for name, _ in self.shift.mean_shift_sigmas:
            if name not in names:
                raise UncertaintyError(f"shift names unknown variable {name!r}; known: {names}")
        if not isinstance(self.budget, EvaluationBudget):
            raise UncertaintyError(f"protocol budget {self.budget!r} is not an EvaluationBudget")
        if self.schema_version != ORBITAL_PROTOCOL_SCHEMA_VERSION:
            raise UncertaintyError(f"schema_version {self.schema_version!r} is not "
                                   f"{ORBITAL_PROTOCOL_SCHEMA_VERSION}")
        object.__setattr__(self, "variables", variables)
        # Force the shifted regime to be constructible now, so a protocol
        # that cannot produce its shifted registry fails at declaration.
        shifted_variables(variables, self.shift)

    # -- regimes ------------------------------------------------------------
    def variables_for(self, regime: Regime) -> tuple[RandomVariable, ...]:
        """The variables of ``regime``; shifted is derived, never stored."""
        if regime is Regime.NOMINAL:
            return self.variables
        if regime is Regime.SHIFTED:
            return shifted_variables(self.variables, self.shift)
        raise UncertaintyError(f"unknown regime {regime!r}")

    def registry(self, regime: Regime = Regime.NOMINAL) -> UncertaintyRegistry:
        """A fresh registry holding ``regime``'s variables, in protocol order."""
        registry = UncertaintyRegistry()
        for variable in self.variables_for(regime):
            registry.register_variable(variable)
        return registry

    def is_support_bounded(self, regime: Regime = Regime.NOMINAL) -> bool:
        """Whether every variable of ``regime`` has a finite support window on every axis."""
        return all(math.isfinite(lo) and math.isfinite(hi)
                   for v in self.variables_for(regime) for lo, hi in zip(*v.support_bounds))

    # -- stages -------------------------------------------------------------
    def plan_for(self, stage: Stage) -> SamplingPlan:
        """The pinned plan for ``stage`` under this protocol's budget."""
        if stage is Stage.SEARCH:
            return search_plan(self.budget)
        if stage is Stage.VERIFICATION:
            return verification_plan(self.budget)
        raise UncertaintyError(f"unknown stage {stage!r}")

    def dro_applicability(self, *, kind: str, regime: Regime = Regime.NOMINAL,
                          empirical_reference: bool = False) -> DroApplicability:
        """DRO declaration for ``kind`` under ``regime``'s support and this protocol's verification plan."""
        return assess_dro_applicability(kind=kind,
                                        support_bounded=self.is_support_bounded(regime),
                                        empirical_reference=empirical_reference,
                                        verification=self.plan_for(Stage.VERIFICATION))

    # -- serialization ------------------------------------------------------
    def to_dict(self) -> dict:
        """JSON-compatible plain data; round-trips by value through :meth:`from_dict`."""
        return {"schema_version": self.schema_version,
                "protocol_id": self.protocol_id,
                "variables": [v.to_dict() for v in self.variables],
                "shift": {"mean_shift_sigmas": [[name, shift] for name, shift in self.shift.mean_shift_sigmas],
                          "scale_inflation": self.shift.scale_inflation},
                "budget": {"search_n": self.budget.search_n, "verification_n": self.budget.verification_n,
                           "rqmc_replicates": self.budget.rqmc_replicates, "confidence": self.budget.confidence,
                           "search_seed": self.budget.search_seed,
                           "verification_seed": self.budget.verification_seed}}

    @classmethod
    def from_dict(cls, data: Mapping) -> "OrbitalUncertaintyProtocol":
        """Rebuild a protocol written by :meth:`to_dict`; the version must match."""
        if not isinstance(data, Mapping):
            raise UncertaintyError(f"a protocol must deserialize from a mapping, got {type(data).__name__}")
        if data.get("schema_version") != ORBITAL_PROTOCOL_SCHEMA_VERSION:
            raise UncertaintyError(f"protocol schema version {data.get('schema_version')!r} is not "
                                   f"{ORBITAL_PROTOCOL_SCHEMA_VERSION}")
        try:
            raw_variables = data["variables"]
            shift = data["shift"]
            budget = data["budget"]
            protocol_id = data["protocol_id"]
        except KeyError as exc:
            raise UncertaintyError(f"protocol document is missing the field {exc.args[0]!r}") from exc
        if isinstance(raw_variables, (str, bytes, Mapping)) or not isinstance(raw_variables, Sequence):
            raise UncertaintyError("protocol field 'variables' must be a sequence")
        if not isinstance(shift, Mapping):
            raise UncertaintyError("protocol field 'shift' must be a mapping")
        if not isinstance(budget, Mapping):
            raise UncertaintyError("protocol field 'budget' must be a mapping")
        try:
            raw_shifts = shift["mean_shift_sigmas"]
            scale_inflation = shift["scale_inflation"]
            budget_kwargs = {
                "search_n": budget["search_n"],
                "verification_n": budget["verification_n"],
                "rqmc_replicates": budget["rqmc_replicates"],
                "confidence": budget["confidence"],
                "search_seed": budget["search_seed"],
                "verification_seed": budget["verification_seed"],
            }
        except KeyError as exc:
            raise UncertaintyError(f"protocol document is missing the field {exc.args[0]!r}") from exc
        return cls(protocol_id=protocol_id,
                   variables=tuple(random_variable_from_dict(v) for v in raw_variables),
                   shift=RegimeShift(mean_shift_sigmas=raw_shifts, scale_inflation=scale_inflation),
                   budget=EvaluationBudget(**budget_kwargs))

    def digest(self) -> str:
        """SHA-256 of the canonical (sorted-key) JSON: the frozen protocol's identity."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def frozen_orbital_protocol() -> OrbitalUncertaintyProtocol:
    """The pinned E27-01 protocol: nominal pin, 1.5x shift, 512/2048 budgets."""
    return OrbitalUncertaintyProtocol()
