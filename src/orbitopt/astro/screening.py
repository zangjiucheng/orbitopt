"""Screening and promotion of interplanetary transfer candidates (E19-02).

Two fidelity tiers, composed through the E19-01 contract only:

1. **Low-cost screening** (:func:`screen_candidates`): every
   :class:`~orbitopt.astro.transfer.TransferCandidate` is checked with
   :func:`~orbitopt.astro.transfer.assess_candidate` -- window membership
   and binding constraint bounds -- and feasible candidates are ranked
   by a declared cost. No propagation happens here; this tier is cheap
   enough to run over a whole (departure, time-of-flight) grid.
2. **Higher-fidelity propagation**: the best-ranked feasible candidates
   are handed, in rank order, to an injected
   :class:`HighFidelityPropagator`. Its output is a typed
   :class:`PropagationResult`, rebuilt as a fresh
   :class:`~orbitopt.astro.transfer.TransferCandidate`, and assessed
   again against the same request. A candidate is promoted only if the
   propagated arc still satisfies every binding constraint, agrees with
   the screened arc within the policy tolerances, and the propagation
   converged.

The propagator is a protocol, not a dependency: this module imports
only the base package (``jsonschema``), so a tudatpy/SPICE propagator,
a patched-conic propagator, or a test double all plug into the same
seam. Nothing here invents ephemeris or dynamics -- the high-fidelity
tier is whatever the caller injects, and its ``model``/``fidelity``
are recorded verbatim in the report.

Every non-promoted candidate is recorded as a :class:`Rejection` with
a stable ``reason`` code and the stage that rejected it, and the
:class:`PromotionPolicy` that decided promotion is recorded in the
:class:`ScreeningReport` -- a report therefore states not only what was
promoted, but under which rules and what was turned away and why.

    from orbitopt.astro.transfer import preset_request
    from orbitopt.astro.screening import PromotionPolicy, screen_and_promote

    report = screen_and_promote(preset_request(), candidates,
                                policy=PromotionPolicy(max_promoted=3),
                                propagator=my_high_fidelity_propagator)
    report.promoted[0].candidate.c3_km2_s2   # propagated, re-assessed
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any, Iterable, Mapping, Protocol

import jsonschema

from orbitopt.astro.transfer import (
    DERIVED_MATCH_ATOL,
    DERIVED_MATCH_RTOL,
    CandidateAssessment,
    ConstraintViolation,
    Epoch,
    Observable,
    TransferCandidate,
    TransferContractError,
    TransferRequest,
    assess_candidate,
)

#: Schema file carrying the screening-report definitions.
SCREENING_SCHEMA_FILE = "interplanetary-transfer-1.0.json"
#: ``schema_version`` every screening report carries (the contract version).
SCREENING_SCHEMA_VERSION = "1.0"

#: Stages a rejection can come from, in pipeline order.
REJECTION_STAGES = ("screen", "promotion", "high_fidelity", "agreement")
#: Stable rejection reason codes.
REJECTION_REASONS = (
    "constraint_violation",
    "promotion_limit",
    "duplicate",
    "propagation_error",
    "not_converged",
    "agreement_exceeded",
    "high_fidelity_constraint_violation",
)
#: Cost keys a :class:`PromotionPolicy` may rank feasible candidates by.
RANK_KEYS = ("c3", "delta_v", "departure_vinf")

#: Fidelity labels recorded on propagation results.
FIDELITY_SCREEN = "screen"
FIDELITY_HIGH = "high-fidelity"

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class ScreeningError(ValueError):
    """A screening policy, input set or report document is malformed.

    Distinct from :class:`TransferContractError`, which a bad candidate
    or request raises through :func:`assess_candidate`; screening
    errors are about the *screening itself* (policy, duplicate ids,
    missing propagator, report algebra)."""


# ---------------------------------------------------------------------------
# validation helpers (same discipline as orbitopt.astro.transfer)
# ---------------------------------------------------------------------------


def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScreeningError(f"{where}: {value!r} is not a number")
    t = float(value)
    if not math.isfinite(t):
        raise ScreeningError(f"{where}: {value!r} is not finite")
    return t


def _pos(value: Any, where: str) -> float:
    t = _finite(value, where)
    if t <= 0.0:
        raise ScreeningError(f"{where}: must be > 0, got {t}")
    return t


def _nonneg(value: Any, where: str) -> float:
    t = _finite(value, where)
    if t < 0.0:
        raise ScreeningError(f"{where}: must be >= 0, got {t}")
    return t


def _nonempty_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise ScreeningError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _id(value: Any, where: str) -> str:
    name = _nonempty_str(value, where)
    if not _ID_RE.match(name):
        raise ScreeningError(
            f"{where} {name!r}: expected a lowercase identifier matching ^[a-z0-9][a-z0-9._-]*$")
    return name


def _optional(value: Any, where: str, convert):
    return None if value is None else convert(value, where)


def _bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ScreeningError(f"{where}: expected bool, got {value!r}")
    return value


def _tuple_of(value: Any, cls: type, where: str) -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise ScreeningError(f"{where}: expected a sequence of {cls.__name__}, got {value!r}")
    out = tuple(value)
    for item in out:
        if not isinstance(item, cls):
            raise ScreeningError(f"{where}: expected {cls.__name__}, got {item!r}")
    return out


def _cost(candidate: TransferCandidate, rank_by: str) -> float:
    if rank_by == "c3":
        return candidate.c3_km2_s2
    if rank_by == "delta_v":
        return candidate.delta_v_km_s
    if rank_by == "departure_vinf":
        return candidate.departure_vinf_km_s
    raise ScreeningError(f"rank_by {rank_by!r}: expected one of {list(RANK_KEYS)}")


# ---------------------------------------------------------------------------
# the promotion policy: the rules, as data
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromotionPolicy:
    """The promotion rules, recorded verbatim in every report.

    ``max_promoted`` caps how many candidates leave the pipeline.
    Feasible screened candidates are ranked by ``rank_by`` (ascending,
    ties broken by ``candidate_id``). When ``require_high_fidelity``
    (the default) a propagator is mandatory and every promoted
    candidate is re-assessed from its propagated arc; the ``max_*_error_*``
    tolerances (``None`` = no agreement check) bound how far the
    propagated arc may drift from the screened one. ``min_separation_days``
    ``(departure, tof)`` suppresses near-duplicates: a candidate within
    *both* separations of an already-promoted screened candidate is
    rejected as a duplicate.
    """

    max_promoted: int = 3
    rank_by: str = "c3"
    require_high_fidelity: bool = True
    require_converged: bool = True
    min_separation_days: "tuple[float, float] | None" = None
    max_vinf_error_km_s: "float | None" = None
    max_tof_error_days: "float | None" = None
    max_periapsis_error_km: "float | None" = None

    def __post_init__(self):
        if isinstance(self.max_promoted, bool) or not isinstance(self.max_promoted, int) \
                or self.max_promoted < 1:
            raise ScreeningError(
                f"PromotionPolicy.max_promoted must be an int >= 1, got {self.max_promoted!r}")
        if self.rank_by not in RANK_KEYS:
            raise ScreeningError(
                f"PromotionPolicy.rank_by {self.rank_by!r}: expected one of {list(RANK_KEYS)}")
        for name in ("require_high_fidelity", "require_converged"):
            if not isinstance(getattr(self, name), bool):
                raise ScreeningError(f"PromotionPolicy.{name}: expected bool, got {getattr(self, name)!r}")
        if self.min_separation_days is not None:
            sep = self.min_separation_days
            if isinstance(sep, (str, bytes)) or not isinstance(sep, Iterable) or len(tuple(sep)) != 2:
                raise ScreeningError(
                    f"PromotionPolicy.min_separation_days must be a (departure, tof) pair, got {sep!r}")
            dep, tof = (_nonneg(v, f"PromotionPolicy.min_separation_days[{i}]") for i, v in enumerate(sep))
            if dep == 0.0 or tof == 0.0:
                raise ScreeningError(
                    f"PromotionPolicy.min_separation_days ({dep}, {tof}) suppresses nothing "
                    "(both departure and tof separations must be > 0; use None to disable diversity)")
            object.__setattr__(self, "min_separation_days", (dep, tof))
        for name in ("max_vinf_error_km_s", "max_tof_error_days", "max_periapsis_error_km"):
            v = getattr(self, name)
            if v is not None:
                object.__setattr__(self, name, _nonneg(v, f"PromotionPolicy.{name}"))

    def to_document(self) -> dict:
        doc = {
            "max_promoted": self.max_promoted,
            "rank_by": self.rank_by,
            "require_high_fidelity": self.require_high_fidelity,
            "require_converged": self.require_converged,
        }
        if self.min_separation_days is not None:
            doc["min_separation_days"] = list(self.min_separation_days)
        for name in ("max_vinf_error_km_s", "max_tof_error_days", "max_periapsis_error_km"):
            if getattr(self, name) is not None:
                doc[name] = getattr(self, name)
        return doc

    @classmethod
    def from_document(cls, doc: Any) -> "PromotionPolicy":
        if not isinstance(doc, Mapping):
            raise ScreeningError(f"promotion_policy: expected a mapping, got {type(doc).__name__}")
        sep = doc.get("min_separation_days")
        if sep is not None:
            if isinstance(sep, (str, bytes)) or not isinstance(sep, Iterable):
                raise ScreeningError("promotion_policy.min_separation_days: expected a pair")
            sep = tuple(sep)
        return cls(
            max_promoted=doc.get("max_promoted"),
            rank_by=_nonempty_str(doc.get("rank_by"), "promotion_policy.rank_by"),
            require_high_fidelity=_bool(doc.get("require_high_fidelity"),
                                        "promotion_policy.require_high_fidelity"),
            require_converged=_bool(doc.get("require_converged"),
                                    "promotion_policy.require_converged"),
            min_separation_days=sep,
            max_vinf_error_km_s=_optional(doc.get("max_vinf_error_km_s"),
                                          "promotion_policy.max_vinf_error_km_s", _nonneg),
            max_tof_error_days=_optional(doc.get("max_tof_error_days"),
                                         "promotion_policy.max_tof_error_days", _nonneg),
            max_periapsis_error_km=_optional(doc.get("max_periapsis_error_km"),
                                             "promotion_policy.max_periapsis_error_km", _nonneg),
        )


# ---------------------------------------------------------------------------
# higher-fidelity propagation (injected)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PropagationResult:
    """One higher-fidelity arc, in the contract's quantities.

    Carries the full propagated state needed to rebuild a
    :class:`TransferCandidate`, plus the ``model`` and ``fidelity``
    that produced it. ``observables`` defaults to empty: a propagator
    that reports observables must report values agreeing with the
    propagated state fields (the candidate constructor enforces that).
    """

    fidelity: str
    model: str
    converged: bool
    departure_epoch: Epoch
    tof_days: float
    departure_vinf_km_s: float
    arrival_vinf_km_s: float
    delta_v_km_s: float
    arrival_periapsis_km: float
    departure_dla_deg: "float | None" = None
    observables: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "fidelity", _nonempty_str(self.fidelity, "PropagationResult.fidelity"))
        object.__setattr__(self, "model", _nonempty_str(self.model, "PropagationResult.model"))
        if not isinstance(self.converged, bool):
            raise ScreeningError(f"PropagationResult.converged: expected bool, got {self.converged!r}")
        if not isinstance(self.departure_epoch, Epoch):
            raise ScreeningError("PropagationResult.departure_epoch must be an Epoch")
        object.__setattr__(self, "tof_days", _pos(self.tof_days, "PropagationResult.tof_days"))
        object.__setattr__(self, "departure_vinf_km_s",
                           _pos(self.departure_vinf_km_s, "PropagationResult.departure_vinf_km_s"))
        object.__setattr__(self, "arrival_vinf_km_s",
                           _pos(self.arrival_vinf_km_s, "PropagationResult.arrival_vinf_km_s"))
        object.__setattr__(self, "delta_v_km_s", _nonneg(self.delta_v_km_s, "PropagationResult.delta_v_km_s"))
        object.__setattr__(self, "arrival_periapsis_km",
                           _pos(self.arrival_periapsis_km, "PropagationResult.arrival_periapsis_km"))
        if self.departure_dla_deg is not None:
            dla = _finite(self.departure_dla_deg, "PropagationResult.departure_dla_deg")
            if not -90.0 <= dla <= 90.0:
                raise ScreeningError(
                    f"PropagationResult.departure_dla_deg {dla} must lie in [-90, 90]")
            object.__setattr__(self, "departure_dla_deg", dla)
        obs = _tuple_of(self.observables, Observable, "PropagationResult.observables")
        names = [o.name for o in obs]
        if len(set(names)) != len(names):
            raise ScreeningError(f"PropagationResult.observables: duplicate observable names {names}")
        field_for = {
            "departure_vinf_km_s": self.departure_vinf_km_s,
            "departure_c3_km2_s2": self.departure_vinf_km_s ** 2,
            "departure_dla_deg": self.departure_dla_deg,
            "time_of_flight_days": self.tof_days,
            "delta_v_km_s": self.delta_v_km_s,
            "arrival_vinf_km_s": self.arrival_vinf_km_s,
            "arrival_periapsis_km": self.arrival_periapsis_km,
        }
        for o in obs:
            expected = field_for[o.name]
            if expected is None:
                raise ScreeningError(
                    f"PropagationResult.observables[{o.name}]: reported without the "
                    "corresponding result field set")
            if abs(o.value - expected) > max(DERIVED_MATCH_ATOL, DERIVED_MATCH_RTOL * abs(expected)):
                raise ScreeningError(
                    f"PropagationResult.observables[{o.name}]: {o.value!r} disagrees with "
                    f"result field {expected!r}")
        try:
            self.departure_epoch.plus_days(self.tof_days)
        except TransferContractError as exc:
            raise ScreeningError(f"PropagationResult arrival epoch out of range: {exc}") from exc
        object.__setattr__(self, "observables", obs)

    def to_candidate(self, screened: TransferCandidate) -> TransferCandidate:
        """Rebuild the contract candidate this result describes,
        keeping the screened candidate's id, request and frame."""
        return TransferCandidate(
            candidate_id=screened.candidate_id,
            request_id=screened.request_id,
            departure_epoch=self.departure_epoch,
            tof_days=self.tof_days,
            departure_vinf_km_s=self.departure_vinf_km_s,
            arrival_vinf_km_s=self.arrival_vinf_km_s,
            delta_v_km_s=self.delta_v_km_s,
            arrival_periapsis_km=self.arrival_periapsis_km,
            frame=screened.frame,
            departure_dla_deg=self.departure_dla_deg,
            observables=self.observables,
            provenance=screened.provenance,
        )

    def to_document(self) -> dict:
        doc = {
            "fidelity": self.fidelity,
            "model": self.model,
            "converged": self.converged,
            "departure_epoch_mjd2000_utc": self.departure_epoch.mjd2000_utc,
            "tof_days": self.tof_days,
            "departure_vinf_km_s": self.departure_vinf_km_s,
            "arrival_vinf_km_s": self.arrival_vinf_km_s,
            "delta_v_km_s": self.delta_v_km_s,
            "arrival_periapsis_km": self.arrival_periapsis_km,
        }
        if self.departure_dla_deg is not None:
            doc["departure_dla_deg"] = self.departure_dla_deg
        if self.observables:
            doc["observables"] = [o.to_document() for o in self.observables]
        return doc

    @classmethod
    def from_document(cls, doc: Any) -> "PropagationResult":
        if not isinstance(doc, Mapping):
            raise ScreeningError(f"propagation_result: expected a mapping, got {type(doc).__name__}")
        return cls(
            fidelity=_nonempty_str(doc.get("fidelity"), "propagation_result.fidelity"),
            model=_nonempty_str(doc.get("model"), "propagation_result.model"),
            converged=_bool(doc.get("converged"), "propagation_result.converged"),
            departure_epoch=Epoch(_finite(doc.get("departure_epoch_mjd2000_utc"),
                                          "propagation_result.departure_epoch_mjd2000_utc")),
            tof_days=_pos(doc.get("tof_days"), "propagation_result.tof_days"),
            departure_vinf_km_s=_pos(doc.get("departure_vinf_km_s"),
                                     "propagation_result.departure_vinf_km_s"),
            arrival_vinf_km_s=_pos(doc.get("arrival_vinf_km_s"),
                                   "propagation_result.arrival_vinf_km_s"),
            delta_v_km_s=_nonneg(doc.get("delta_v_km_s"), "propagation_result.delta_v_km_s"),
            arrival_periapsis_km=_pos(doc.get("arrival_periapsis_km"),
                                      "propagation_result.arrival_periapsis_km"),
            departure_dla_deg=_optional(doc.get("departure_dla_deg"),
                                        "propagation_result.departure_dla_deg", _finite),
            observables=tuple(Observable.from_document(o, f"propagation_result.observables[{i}]")
                              for i, o in enumerate(doc.get("observables", []))),
        )


class HighFidelityPropagator(Protocol):
    """The higher-fidelity tier: propagate one screened candidate.

    Implementations may be a tudatpy/SPICE propagator, a patched-conic
    solver, or a test double. ``propagate`` must return a
    :class:`PropagationResult` in the contract's quantities; raising is
    allowed -- the pipeline records it as a ``propagation_error``
    rejection instead of aborting the whole screen."""

    def propagate(self, candidate: TransferCandidate, request: TransferRequest) -> PropagationResult:
        ...


# ---------------------------------------------------------------------------
# typed outputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScreenedCandidate:
    """One candidate after the low-cost tier: assessment, cost, rank.

    ``rank`` is 1-based among feasible candidates (ascending cost,
    ties by ``candidate_id``) and ``None`` for infeasible ones."""

    candidate: TransferCandidate
    assessment: CandidateAssessment
    rank: "int | None"
    cost: float

    def __post_init__(self):
        if not isinstance(self.candidate, TransferCandidate):
            raise ScreeningError(f"ScreenedCandidate.candidate: expected TransferCandidate, got {self.candidate!r}")
        if not isinstance(self.assessment, CandidateAssessment):
            raise ScreeningError("ScreenedCandidate.assessment must be a CandidateAssessment")
        if self.assessment.candidate_id != self.candidate.candidate_id \
                or self.assessment.request_id != self.candidate.request_id:
            raise ScreeningError(
                f"ScreenedCandidate {self.candidate.candidate_id}: assessment is for "
                f"({self.assessment.candidate_id!r}, {self.assessment.request_id!r}), not "
                f"({self.candidate.candidate_id!r}, {self.candidate.request_id!r})")
        if self.rank is not None and (isinstance(self.rank, bool) or not isinstance(self.rank, int)
                                      or self.rank < 1):
            raise ScreeningError(f"ScreenedCandidate.rank must be an int >= 1 or None, got {self.rank!r}")
        if self.assessment.feasible and self.rank is None:
            raise ScreeningError(f"ScreenedCandidate {self.candidate.candidate_id}: feasible but unranked")
        if not self.assessment.feasible and self.rank is not None:
            raise ScreeningError(f"ScreenedCandidate {self.candidate.candidate_id}: infeasible but ranked")
        object.__setattr__(self, "cost", _finite(self.cost, "ScreenedCandidate.cost"))

    def to_document(self) -> dict:
        return {
            "candidate": self.candidate.to_document(),
            "assessment": self.assessment.to_document(),
            "rank": self.rank,
            "cost": self.cost,
        }


@dataclass(frozen=True)
class Rejection:
    """Why one candidate did not get promoted.

    ``stage`` is one of :data:`REJECTION_STAGES`, ``reason`` one of
    :data:`REJECTION_REASONS`. ``violations`` carries the binding
    constraint failures for ``constraint_violation`` and
    ``high_fidelity_constraint_violation``; ``rank``/``screened_cost``
    are the screened-tier values (``None`` for screen rejections)."""

    candidate_id: str
    stage: str
    reason: str
    detail: str
    rank: "int | None" = None
    screened_cost: "float | None" = None
    violations: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "candidate_id", _id(self.candidate_id, "Rejection.candidate_id"))
        if self.stage not in REJECTION_STAGES:
            raise ScreeningError(f"Rejection.stage {self.stage!r}: expected one of {list(REJECTION_STAGES)}")
        if self.reason not in REJECTION_REASONS:
            raise ScreeningError(f"Rejection.reason {self.reason!r}: expected one of {list(REJECTION_REASONS)}")
        object.__setattr__(self, "detail", _nonempty_str(self.detail, "Rejection.detail"))
        if self.rank is not None and (isinstance(self.rank, bool) or not isinstance(self.rank, int)
                                      or self.rank < 1):
            raise ScreeningError(f"Rejection.rank must be an int >= 1 or None, got {self.rank!r}")
        if self.screened_cost is not None:
            object.__setattr__(self, "screened_cost", _finite(self.screened_cost, "Rejection.screened_cost"))
        object.__setattr__(self, "violations",
                           _tuple_of(self.violations, ConstraintViolation, "Rejection.violations"))

    def to_document(self) -> dict:
        doc = {
            "candidate_id": self.candidate_id,
            "stage": self.stage,
            "reason": self.reason,
            "detail": self.detail,
            "rank": self.rank,
            "screened_cost": self.screened_cost,
            "violations": [v.to_document() for v in self.violations],
        }
        return doc


@dataclass(frozen=True)
class PromotedCandidate:
    """A candidate that survived promotion: its screened record, the
    (possibly propagated) candidate that was assessed, the
    propagation that produced it (``None`` when the policy did not
    require high fidelity), the assessment of the promoted candidate,
    and its 1-based promotion ``rank``."""

    screened: ScreenedCandidate
    candidate: TransferCandidate
    assessment: CandidateAssessment
    rank: int
    propagation: "PropagationResult | None" = None

    def __post_init__(self):
        if not isinstance(self.screened, ScreenedCandidate):
            raise ScreeningError("PromotedCandidate.screened must be a ScreenedCandidate")
        if not isinstance(self.candidate, TransferCandidate):
            raise ScreeningError("PromotedCandidate.candidate must be a TransferCandidate")
        if self.candidate.candidate_id != self.screened.candidate.candidate_id \
                or self.candidate.request_id != self.screened.candidate.request_id:
            raise ScreeningError(
                f"PromotedCandidate {self.candidate.candidate_id}: candidate does not match "
                f"its screened record")
        if not isinstance(self.assessment, CandidateAssessment) or not self.assessment.feasible:
            raise ScreeningError(
                f"PromotedCandidate {self.candidate.candidate_id}: assessment must be a feasible "
                f"CandidateAssessment, got {self.assessment!r}")
        if self.assessment.candidate_id != self.candidate.candidate_id \
                or self.assessment.request_id != self.candidate.request_id:
            raise ScreeningError(
                f"PromotedCandidate {self.candidate.candidate_id}: assessment is for "
                f"({self.assessment.candidate_id!r}, {self.assessment.request_id!r}), not "
                f"({self.candidate.candidate_id!r}, {self.candidate.request_id!r})")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ScreeningError(f"PromotedCandidate.rank must be an int >= 1, got {self.rank!r}")
        if self.propagation is not None:
            if not isinstance(self.propagation, PropagationResult):
                raise ScreeningError(
                    f"PromotedCandidate.propagation must be a PropagationResult or None, got {self.propagation!r}")
            expected_cand = self.propagation.to_candidate(self.screened.candidate)
            if self.candidate != expected_cand:
                raise ScreeningError(
                    f"PromotedCandidate {self.candidate.candidate_id}: promoted candidate disagrees "
                    "with propagation result")
        else:
            if self.candidate != self.screened.candidate or self.assessment != self.screened.assessment:
                raise ScreeningError(
                    f"PromotedCandidate {self.candidate.candidate_id}: screen-only promotion must "
                    "carry the screened candidate and assessment unchanged")

    def to_document(self) -> dict:
        return {
            "screened": self.screened.to_document(),
            "candidate": self.candidate.to_document(),
            "propagation": None if self.propagation is None else self.propagation.to_document(),
            "assessment": self.assessment.to_document(),
            "rank": self.rank,
        }


@dataclass(frozen=True)
class ScreeningReport:
    """The whole run, as data: the policy, every screened candidate
    (input order), the promoted ones (promotion order) and every
    rejection (screen rejections in input order, then promotion /
    high-fidelity rejections in rank order).

    Invariant: promoted and rejected partition the screened ids --
    every screened candidate is accounted for exactly once."""

    request_id: str
    policy: PromotionPolicy
    screened: tuple = ()
    promoted: tuple = ()
    rejected: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "request_id", _id(self.request_id, "ScreeningReport.request_id"))
        if not isinstance(self.policy, PromotionPolicy):
            raise ScreeningError(f"ScreeningReport.policy must be a PromotionPolicy, got {self.policy!r}")
        object.__setattr__(self, "screened", _tuple_of(self.screened, ScreenedCandidate, "ScreeningReport.screened"))
        object.__setattr__(self, "promoted", _tuple_of(self.promoted, PromotedCandidate, "ScreeningReport.promoted"))
        object.__setattr__(self, "rejected", _tuple_of(self.rejected, Rejection, "ScreeningReport.rejected"))
        ids = [s.candidate.candidate_id for s in self.screened]
        if len(set(ids)) != len(ids):
            raise ScreeningError(f"ScreeningReport: duplicate screened candidate ids {ids}")
        screened_by_id = {}
        for s in self.screened:
            if s.candidate.request_id != self.request_id:
                raise ScreeningError(
                    f"ScreeningReport: candidate {s.candidate.candidate_id} is for request "
                    f"{s.candidate.request_id!r}, not {self.request_id!r}")
            expected_cost = _cost(s.candidate, self.policy.rank_by)
            if not math.isclose(s.cost, expected_cost, rel_tol=DERIVED_MATCH_RTOL, abs_tol=DERIVED_MATCH_ATOL):
                raise ScreeningError(
                    f"ScreeningReport: candidate {s.candidate.candidate_id} cost {s.cost!r} "
                    f"disagrees with policy rank_by={self.policy.rank_by!r} cost {expected_cost!r}")
            screened_by_id[s.candidate.candidate_id] = s
        feasible_sorted = sorted((s for s in self.screened if s.assessment.feasible),
                                 key=lambda s: (s.cost, s.candidate.candidate_id))
        for expected_rank, s in enumerate(feasible_sorted, start=1):
            if s.rank != expected_rank:
                raise ScreeningError(
                    f"ScreeningReport: feasible candidate {s.candidate.candidate_id} has rank "
                    f"{s.rank}, expected {expected_rank}")
        promoted_ids = [p.candidate.candidate_id for p in self.promoted]
        rejected_ids = [r.candidate_id for r in self.rejected]
        if set(promoted_ids) & set(rejected_ids) or set(promoted_ids + rejected_ids) != set(ids) \
                or len(promoted_ids) + len(rejected_ids) != len(ids):
            raise ScreeningError(
                "ScreeningReport: promoted and rejected must partition the screened ids exactly once "
                f"(screened={ids}, promoted={promoted_ids}, rejected={rejected_ids})")
        if len(self.promoted) > self.policy.max_promoted:
            raise ScreeningError(
                f"ScreeningReport: {len(self.promoted)} promoted exceeds policy.max_promoted="
                f"{self.policy.max_promoted}")
        if [p.rank for p in self.promoted] != list(range(1, len(self.promoted) + 1)):
            raise ScreeningError("ScreeningReport: promoted ranks must be 1..n in promotion order")
        for p in self.promoted:
            if p.screened != screened_by_id[p.candidate.candidate_id]:
                raise ScreeningError(f"ScreeningReport: promoted {p.candidate.candidate_id} does not "
                                     "match its screened record")
            if self.policy.require_high_fidelity and p.propagation is None:
                raise ScreeningError(
                    f"ScreeningReport: promoted {p.candidate.candidate_id} has no propagation "
                    "under require_high_fidelity=True")
            if self.policy.require_high_fidelity and self.policy.require_converged \
                    and p.propagation is not None and not p.propagation.converged:
                raise ScreeningError(
                    f"ScreeningReport: promoted {p.candidate.candidate_id} did not converge "
                    "under require_converged=True")

    @property
    def n_feasible(self) -> int:
        return sum(1 for s in self.screened if s.assessment.feasible)

    def to_document(self) -> dict:
        return {
            "schema_version": SCREENING_SCHEMA_VERSION,
            "artifact_kind": "screening_report",
            "request_id": self.request_id,
            "policy": self.policy.to_document(),
            "screened": [s.to_document() for s in self.screened],
            "promoted": [p.to_document() for p in self.promoted],
            "rejected": [r.to_document() for r in self.rejected],
        }


# ---------------------------------------------------------------------------
# report parsing (schema first, then the algebra the schema cannot state)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _bundle() -> dict:
    traversable = resources.files("orbitopt").joinpath("schemas", SCREENING_SCHEMA_FILE)
    try:
        text = traversable.read_text(encoding="utf-8")
    except FileNotFoundError as exc:  # pragma: no cover -- packaging bug
        raise ScreeningError(
            f"No packaged schema orbitopt/schemas/{SCREENING_SCHEMA_FILE}") from exc
    return json.loads(text)


def _assessment_from_document(doc: Any, where: str) -> CandidateAssessment:
    if not isinstance(doc, Mapping):
        raise ScreeningError(f"{where}: expected a mapping, got {type(doc).__name__}")
    violations = []
    for i, v in enumerate(doc.get("violations", [])):
        if not isinstance(v, Mapping):
            raise ScreeningError(f"{where}.violations[{i}]: expected a mapping")
        violations.append(ConstraintViolation(
            constraint=_nonempty_str(v.get("constraint"), f"{where}.violations[{i}].constraint"),
            limit=_finite(v.get("limit"), f"{where}.violations[{i}].limit"),
            actual=_finite(v.get("actual"), f"{where}.violations[{i}].actual"),
            detail=str(v.get("detail", ""))))
    assessment = CandidateAssessment(
        _id(doc.get("candidate_id"), f"{where}.candidate_id"),
        _id(doc.get("request_id"), f"{where}.request_id"),
        tuple(violations))
    if "feasible" in doc and _bool(doc.get("feasible"), f"{where}.feasible") != assessment.feasible:
        raise ScreeningError(
            f"{where}: stored feasible={doc.get('feasible')!r} disagrees with "
            f"{len(assessment.violations)} violation(s)")
    return assessment


def _screened_from_document(doc: Any, where: str) -> ScreenedCandidate:
    if not isinstance(doc, Mapping):
        raise ScreeningError(f"{where}: expected a mapping, got {type(doc).__name__}")
    try:
        candidate = TransferCandidate.from_document(doc["candidate"])
    except TransferContractError as exc:
        raise ScreeningError(f"{where}.candidate: {exc}") from exc
    return ScreenedCandidate(
        candidate=candidate,
        assessment=_assessment_from_document(doc["assessment"], f"{where}.assessment"),
        rank=doc.get("rank"),
        cost=_finite(doc.get("cost"), f"{where}.cost"))


def _rejection_from_document(doc: Any, where: str) -> Rejection:
    if not isinstance(doc, Mapping):
        raise ScreeningError(f"{where}: expected a mapping, got {type(doc).__name__}")
    violations = []
    for i, v in enumerate(doc.get("violations", [])):
        violations.append(ConstraintViolation(
            constraint=_nonempty_str(v.get("constraint"), f"{where}.violations[{i}].constraint"),
            limit=_finite(v.get("limit"), f"{where}.violations[{i}].limit"),
            actual=_finite(v.get("actual"), f"{where}.violations[{i}].actual"),
            detail=str(v.get("detail", ""))))
    return Rejection(
        candidate_id=_id(doc.get("candidate_id"), f"{where}.candidate_id"),
        stage=_nonempty_str(doc.get("stage"), f"{where}.stage"),
        reason=_nonempty_str(doc.get("reason"), f"{where}.reason"),
        detail=_nonempty_str(doc.get("detail"), f"{where}.detail"),
        rank=doc.get("rank"),
        screened_cost=_optional(doc.get("screened_cost"), f"{where}.screened_cost", _finite),
        violations=tuple(violations))


def screening_report_from_document(doc: Any) -> ScreeningReport:
    """Parse/validate a screening report: schema first, then the
    typed algebra (candidate/assessment agreement, partition of the
    screened ids) enforced by the dataclass constructors."""
    if not isinstance(doc, Mapping):
        raise ScreeningError(f"screening_report document must be a mapping, got {type(doc).__name__}")
    if doc.get("schema_version") != SCREENING_SCHEMA_VERSION:
        raise ScreeningError(
            f"no screening_report schema for version {doc.get('schema_version')!r} (this "
            f"orbitopt implements {SCREENING_SCHEMA_VERSION!r})")
    if doc.get("artifact_kind") != "screening_report":
        raise ScreeningError(
            f"screening_report document has artifact_kind {doc.get('artifact_kind')!r}, "
            "expected 'screening_report'")
    bundle = _bundle()
    try:
        jsonschema.validate(instance=dict(doc), schema={
            "$schema": bundle["$schema"], "$id": bundle["$id"],
            "$defs": bundle["$defs"], "$ref": "#/$defs/screening_report"})
    except jsonschema.ValidationError as exc:
        raise ScreeningError(
            f"screening_report document violates {SCREENING_SCHEMA_FILE}: {exc.message}") from exc
    try:
        screened = tuple(_screened_from_document(s, f"screened[{i}]")
                         for i, s in enumerate(doc.get("screened", [])))
        promoted = []
        for i, p in enumerate(doc.get("promoted", [])):
            promoted.append(PromotedCandidate(
                screened=_screened_from_document(p["screened"], f"promoted[{i}].screened"),
                candidate=TransferCandidate.from_document(p["candidate"]),
                assessment=_assessment_from_document(p["assessment"], f"promoted[{i}].assessment"),
                rank=p["rank"],
                propagation=None if p.get("propagation") is None
                else PropagationResult.from_document(p["propagation"])))
        rejected = tuple(_rejection_from_document(r, f"rejected[{i}]")
                         for i, r in enumerate(doc.get("rejected", [])))
        return ScreeningReport(
            request_id=_id(doc.get("request_id"), "screening_report.request_id"),
            policy=PromotionPolicy.from_document(doc["policy"]),
            screened=screened, promoted=tuple(promoted), rejected=rejected)
    except TransferContractError as exc:
        raise ScreeningError(f"screening_report: {exc}") from exc


# ---------------------------------------------------------------------------
# the pipeline
# ---------------------------------------------------------------------------


def screen_candidates(request: TransferRequest, candidates: Iterable[TransferCandidate],
                      *, rank_by: str = "c3") -> tuple:
    """Low-cost tier only: assess every candidate against ``request``
    and rank the feasible ones (ascending ``rank_by``, ties by
    ``candidate_id``). Returns the :class:`ScreenedCandidate` tuple in
    input order. Raises :class:`TransferContractError` for a candidate
    belonging to another request -- an infeasible candidate is a
    result, not an error."""
    if not isinstance(request, TransferRequest):
        raise ScreeningError(f"screen_candidates: expected a TransferRequest, got {request!r}")
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Iterable):
        raise ScreeningError(f"screen_candidates: expected an iterable of TransferCandidate, got {candidates!r}")
    cands = list(candidates)
    for c in cands:
        if not isinstance(c, TransferCandidate):
            raise ScreeningError(f"screen_candidates: expected TransferCandidate, got {c!r}")
    ids = [c.candidate_id for c in cands]
    if len(set(ids)) != len(ids):
        raise ScreeningError(f"screen_candidates: duplicate candidate ids {ids}")
    assessed = [(c, assess_candidate(c, request), _cost(c, rank_by)) for c in cands]
    feasible = sorted((a for a in assessed if a[1].feasible),
                      key=lambda a: (a[2], a[0].candidate_id))
    rank_of = {c.candidate_id: i + 1 for i, (c, _a, _cost_v) in enumerate(feasible)}
    return tuple(ScreenedCandidate(candidate=c, assessment=assessment,
                                   rank=rank_of.get(c.candidate_id), cost=cost)
                 for c, assessment, cost in assessed)


def _agreement_rejection(screened: ScreenedCandidate, result: PropagationResult,
                         policy: PromotionPolicy) -> Rejection | None:
    c = screened.candidate
    checks = []
    if policy.max_vinf_error_km_s is not None:
        checks.append(("departure_vinf_km_s", policy.max_vinf_error_km_s,
                       abs(result.departure_vinf_km_s - c.departure_vinf_km_s)))
        checks.append(("arrival_vinf_km_s", policy.max_vinf_error_km_s,
                       abs(result.arrival_vinf_km_s - c.arrival_vinf_km_s)))
    if policy.max_tof_error_days is not None:
        checks.append(("tof_days", policy.max_tof_error_days, abs(result.tof_days - c.tof_days)))
    if policy.max_periapsis_error_km is not None:
        checks.append(("arrival_periapsis_km", policy.max_periapsis_error_km,
                       abs(result.arrival_periapsis_km - c.arrival_periapsis_km)))
    for name, limit, error in checks:
        if error > limit:
            return Rejection(
                candidate_id=c.candidate_id, stage="agreement", reason="agreement_exceeded",
                detail=f"propagated {name} differs from screened by {error} > tolerance {limit}",
                rank=screened.rank, screened_cost=screened.cost)
    return None


def _propagate(propagator: Any, candidate: TransferCandidate, request: TransferRequest) -> PropagationResult:
    propagate = getattr(propagator, "propagate", None)
    if callable(propagate):
        result = propagate(candidate, request)
    elif callable(propagator):
        result = propagator(candidate, request)
    else:
        raise ScreeningError(
            f"propagator {propagator!r}: expected an object with .propagate(candidate, request) "
            "or a callable")
    if not isinstance(result, PropagationResult):
        raise ScreeningError(
            f"propagator returned {type(result).__name__}, expected PropagationResult")
    return result


def screen_and_promote(request: TransferRequest, candidates: Iterable[TransferCandidate],
                       *, policy: PromotionPolicy = PromotionPolicy(),
                       propagator=None) -> ScreeningReport:
    """Compose screening with higher-fidelity propagation.

    Screens every candidate, then walks feasible ones in rank order,
    promoting at most ``policy.max_promoted``. With
    ``policy.require_high_fidelity`` (default) each candidate is
    propagated by ``propagator`` and the propagated arc is re-assessed
    before promotion; propagation failures, non-convergence,
    agreement drift and high-fidelity constraint violations are
    recorded as rejections, not raised. Without it, feasible screened
    candidates promote directly (``propagation=None``). Every
    non-promoted candidate appears exactly once in ``report.rejected``.
    """
    if not isinstance(policy, PromotionPolicy):
        raise ScreeningError(f"screen_and_promote: expected a PromotionPolicy, got {policy!r}")
    if policy.require_high_fidelity:
        if propagator is None:
            raise ScreeningError(
                "screen_and_promote: policy requires high-fidelity propagation but no propagator "
                "was supplied -- pass propagator=... or a policy with require_high_fidelity=False")
        if not (callable(getattr(propagator, "propagate", None)) or callable(propagator)):
            raise ScreeningError(
                f"screen_and_promote: propagator {propagator!r} must have a callable "
                ".propagate(candidate, request) method or be callable")
    screened = screen_candidates(request, candidates, rank_by=policy.rank_by)
    rejected: list = []
    for s in screened:
        if not s.assessment.feasible:
            rejected.append(Rejection(
                candidate_id=s.candidate.candidate_id, stage="screen",
                reason="constraint_violation",
                detail=f"{len(s.assessment.violations)} binding constraint(s) violated: "
                       + "; ".join(f"{v.constraint} actual {v.actual} vs limit {v.limit}"
                                    for v in s.assessment.violations),
                violations=s.assessment.violations))
    promoted: list = []
    promoted_screened: list = []
    for s in sorted((s for s in screened if s.assessment.feasible),
                    key=lambda s: (s.rank, s.candidate.candidate_id)):
        c = s.candidate
        if len(promoted) >= policy.max_promoted:
            rejected.append(Rejection(
                candidate_id=c.candidate_id, stage="promotion", reason="promotion_limit",
                detail=f"rank {s.rank} exceeds max_promoted={policy.max_promoted}",
                rank=s.rank, screened_cost=s.cost))
            continue
        if policy.min_separation_days is not None:
            dep_sep, tof_sep = policy.min_separation_days
            dup_of = next((p for p in promoted_screened
                           if abs(p.candidate.departure_epoch.mjd2000_utc
                                  - c.departure_epoch.mjd2000_utc) < dep_sep
                           and abs(p.candidate.tof_days - c.tof_days) < tof_sep), None)
            if dup_of is not None:
                rejected.append(Rejection(
                    candidate_id=c.candidate_id, stage="promotion", reason="duplicate",
                    detail=f"within min_separation_days {policy.min_separation_days} of promoted "
                           f"candidate {dup_of.candidate.candidate_id} in both departure epoch and tof",
                    rank=s.rank, screened_cost=s.cost))
                continue
        if not policy.require_high_fidelity:
            promoted.append(PromotedCandidate(screened=s, candidate=c,
                                              assessment=s.assessment, rank=len(promoted) + 1))
            promoted_screened.append(s)
            continue
        try:
            result = _propagate(propagator, c, request)
        except Exception as exc:  # a failed propagation rejects this candidate only
            rejected.append(Rejection(
                candidate_id=c.candidate_id, stage="high_fidelity", reason="propagation_error",
                detail=f"{type(exc).__name__}: {exc}", rank=s.rank, screened_cost=s.cost))
            continue
        if policy.require_converged and not result.converged:
            rejected.append(Rejection(
                candidate_id=c.candidate_id, stage="high_fidelity", reason="not_converged",
                detail=f"propagation ({result.model}, fidelity {result.fidelity}) did not converge",
                rank=s.rank, screened_cost=s.cost))
            continue
        disagreement = _agreement_rejection(s, result, policy)
        if disagreement is not None:
            rejected.append(disagreement)
            continue
        try:
            propagated = result.to_candidate(c)
            assessment = assess_candidate(propagated, request)
        except TransferContractError as exc:
            rejected.append(Rejection(
                candidate_id=c.candidate_id, stage="high_fidelity", reason="propagation_error",
                detail=f"{type(exc).__name__}: {exc}", rank=s.rank, screened_cost=s.cost))
            continue
        if not assessment.feasible:
            rejected.append(Rejection(
                candidate_id=c.candidate_id, stage="high_fidelity",
                reason="high_fidelity_constraint_violation",
                detail=f"propagated arc violates {len(assessment.violations)} binding "
                       "constraint(s): " + "; ".join(
                           f"{v.constraint} actual {v.actual} vs limit {v.limit}"
                           for v in assessment.violations),
                rank=s.rank, screened_cost=s.cost, violations=assessment.violations))
            continue
        promoted.append(PromotedCandidate(screened=s, candidate=propagated,
                                          assessment=assessment, rank=len(promoted) + 1,
                                          propagation=result))
        promoted_screened.append(s)
    return ScreeningReport(request_id=request.request_id, policy=policy,
                           screened=screened, promoted=tuple(promoted), rejected=tuple(rejected))


__all__ = [
    "FIDELITY_HIGH", "FIDELITY_SCREEN", "RANK_KEYS", "REJECTION_REASONS", "REJECTION_STAGES",
    "SCREENING_SCHEMA_FILE", "SCREENING_SCHEMA_VERSION",
    "HighFidelityPropagator", "PromotionPolicy", "PromotedCandidate", "PropagationResult",
    "Rejection", "ScreenedCandidate", "ScreeningError", "ScreeningReport",
    "screen_and_promote", "screen_candidates", "screening_report_from_document",
]
