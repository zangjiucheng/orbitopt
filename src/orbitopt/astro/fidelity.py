"""Benchmark fidelity tradeoffs for interplanetary transfer selection (E19-05).

The question is not whether a low-cost tier is faster -- it obviously is --
but what its selection costs against a fixed higher-fidelity baseline, and
where that cost stops being acceptable. This module measures both, on the
E19-02 seams only:

* **Baseline.** A :class:`HighFidelityPropagator` injected by the caller is
  applied to *every* candidate, no screening shortcut. Propagated arcs are
  re-assessed and ranked by a declared cost; the best ``max_promoted``
  feasible arcs are the baseline selection. The propagator is fixed for a
  whole run, so every arm is compared against the same reference.
* **Arms.** A :class:`FidelityArm` either skips propagation entirely
  (``screen_only``: the E19-02 low-cost tier) or promotes only the top
  ``max_promoted`` screened candidates through the same propagator
  (``high_fidelity_top_k``). Runtime (median wall time over repetitions),
  propagation count (the work proxy that does not depend on the host) and
  selection error against the baseline are recorded per arm.
* **Selection errors.** False positives, false negatives, false-feasible
  promotions (the baseline rejects the arc), rank displacement of the
  common selections, and best-cost regret measured in the *baseline's*
  propagated costs -- never in the arm's cheaper numbers.
* **Validity envelope.** :class:`PerturbedPropagator` wraps the baseline
  propagator and adds deterministic, per-candidate perturbations scaled by
  ``error_scale`` (a synthetic model-error dial, not physics). The envelope
  is the contiguous range of scales starting from the smallest, for which
  the perturbed selection still passes a :class:`ValidityCriteria`. The
  first failing scale ends the envelope; later passes do not resurrect it.

No ephemeris or dynamics live here: the baseline propagator and the
synthetic perturbation amplitudes are caller-supplied, and the published
benchmark script states them explicitly.

    from orbitopt.astro.fidelity import FidelityArm, benchmark_fidelity

    report = benchmark_fidelity(request, candidates, propagator=high_fid,
                                arms=[FidelityArm("screen-only", kind="screen_only"),
                                      FidelityArm("top-3")])
    report.arms[0].speedup_vs_baseline   # median runtime ratio, measured
    report.arms[0].false_feasible        # ids the baseline would reject
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Any, Iterable, Mapping, Sequence

import jsonschema

from orbitopt.astro.screening import (
    HighFidelityPropagator,
    PromotionPolicy,
    PropagationResult,
    screen_and_promote,
)
from orbitopt.astro.transfer import (
    Observable,
    TransferCandidate,
    TransferContractError,
    TransferRequest,
    assess_candidate,
)

#: Schema file carrying the fidelity-benchmark definitions.
FIDELITY_SCHEMA_FILE = "interplanetary-transfer-1.0.json"
#: ``schema_version`` every fidelity report carries (the contract version).
FIDELITY_SCHEMA_VERSION = "1.0"

#: Arm kinds.
ARM_KINDS = ("screen_only", "high_fidelity_top_k")
#: Per-candidate baseline outcome statuses, in pipeline order.
BASELINE_OUTCOME_STATUSES = (
    "promoted", "feasible_not_promoted", "infeasible", "not_converged",
    "propagation_error",
)


class FidelityError(ValueError):
    """A fidelity arm, criteria set or benchmark report document is malformed."""


# ---------------------------------------------------------------------------
# validation helpers (same discipline as orbitopt.astro.screening)
# ---------------------------------------------------------------------------

def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FidelityError(f"{where}: {value!r} is not a number")
    t = float(value)
    if not math.isfinite(t):
        raise FidelityError(f"{where}: {value!r} is not finite")
    return t


def _pos(value: Any, where: str) -> float:
    t = _finite(value, where)
    if t <= 0.0:
        raise FidelityError(f"{where}: must be > 0, got {t}")
    return t


def _nonneg(value: Any, where: str) -> float:
    t = _finite(value, where)
    if t < 0.0:
        raise FidelityError(f"{where}: must be >= 0, got {t}")
    return t


def _nonempty_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise FidelityError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _optional(value: Any, where: str, convert):
    return None if value is None else convert(value, where)


def _bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise FidelityError(f"{where}: expected bool, got {value!r}")
    return value


def _id(value: Any, where: str) -> str:
    import re
    name = _nonempty_str(value, where)
    if not re.match(r"^[a-z0-9][a-z0-9._-]*$", name):
        raise FidelityError(f"{where} {name!r}: expected a lowercase identifier")
    return name


def _tuple_of(value: Any, cls: type, where: str) -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise FidelityError(f"{where}: expected a sequence of {cls.__name__}, got {value!r}")
    out = tuple(value)
    for item in out:
        if not isinstance(item, cls):
            raise FidelityError(f"{where}: expected {cls.__name__}, got {item!r}")
    return out


def _int(value: Any, where: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise FidelityError(f"{where}: expected an int >= {minimum}, got {value!r}")
    return value


# ---------------------------------------------------------------------------
# arms and criteria
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FidelityArm:
    """One low-cost selection strategy, compared against the baseline.

    ``screen_only`` never propagates. ``high_fidelity_top_k`` screens,
    then propagates at most ``max_promoted`` screened candidates (in
    screened rank order) through the baseline propagator, with the
    optional agreement tolerances of a :class:`PromotionPolicy`.
    """

    name: str
    kind: str = "high_fidelity_top_k"
    max_promoted: int = 3
    rank_by: str = "c3"
    require_converged: bool = True
    max_vinf_error_km_s: "float | None" = None
    max_tof_error_days: "float | None" = None
    max_periapsis_error_km: "float | None" = None
    min_separation_days: "tuple[float, float] | None" = None

    def __post_init__(self):
        object.__setattr__(self, "name", _id(self.name, "FidelityArm.name"))
        if self.kind not in ARM_KINDS:
            raise FidelityError(f"FidelityArm.kind {self.kind!r}: expected one of {list(ARM_KINDS)}")
        object.__setattr__(self, "max_promoted", _int(self.max_promoted, "FidelityArm.max_promoted", minimum=1))
        if self.rank_by not in ("c3", "delta_v", "departure_vinf"):
            raise FidelityError(f"FidelityArm.rank_by {self.rank_by!r}: expected c3, delta_v or departure_vinf")
        if not isinstance(self.require_converged, bool):
            raise FidelityError(f"FidelityArm.require_converged: expected bool, got {self.require_converged!r}")
        for name in ("max_vinf_error_km_s", "max_tof_error_days", "max_periapsis_error_km"):
            v = getattr(self, name)
            if v is not None:
                object.__setattr__(self, name, _nonneg(v, f"FidelityArm.{name}"))
        if self.min_separation_days is not None:
            sep = self.min_separation_days
            if isinstance(sep, (str, bytes)) or not isinstance(sep, Iterable) or len(tuple(sep)) != 2:
                raise FidelityError(f"FidelityArm.min_separation_days must be a (departure, tof) pair, got {sep!r}")
            dep, tof = (_nonneg(v, f"FidelityArm.min_separation_days[{i}]") for i, v in enumerate(sep))
            if dep == 0.0 or tof == 0.0:
                raise FidelityError(
                    f"FidelityArm.min_separation_days ({dep}, {tof}) suppresses nothing "
                    "(both departure and tof separations must be > 0; use None)")
            object.__setattr__(self, "min_separation_days", (dep, tof))

    def policy(self) -> PromotionPolicy:
        return PromotionPolicy(
            max_promoted=self.max_promoted, rank_by=self.rank_by,
            require_high_fidelity=self.kind == "high_fidelity_top_k",
            require_converged=self.require_converged,
            min_separation_days=self.min_separation_days,
            max_vinf_error_km_s=self.max_vinf_error_km_s,
            max_tof_error_days=self.max_tof_error_days,
            max_periapsis_error_km=self.max_periapsis_error_km)

    def to_document(self) -> dict:
        doc = {"name": self.name, "kind": self.kind, "max_promoted": self.max_promoted,
                "rank_by": self.rank_by, "require_converged": self.require_converged}
        if self.min_separation_days is not None:
            doc["min_separation_days"] = list(self.min_separation_days)
        for name in ("max_vinf_error_km_s", "max_tof_error_days", "max_periapsis_error_km"):
            if getattr(self, name) is not None:
                doc[name] = getattr(self, name)
        return doc

    @classmethod
    def from_document(cls, doc: Any) -> "FidelityArm":
        if not isinstance(doc, Mapping):
            raise FidelityError(f"fidelity_arm: expected a mapping, got {type(doc).__name__}")
        sep = doc.get("min_separation_days")
        if sep is not None:
            if isinstance(sep, (str, bytes)) or not isinstance(sep, Iterable):
                raise FidelityError("fidelity_arm.min_separation_days: expected a pair")
            sep = tuple(sep)
        return cls(
            name=_id(doc.get("name"), "fidelity_arm.name"),
            kind=_nonempty_str(doc.get("kind"), "fidelity_arm.kind"),
            max_promoted=doc.get("max_promoted"), rank_by=_nonempty_str(doc.get("rank_by"), "fidelity_arm.rank_by"),
            require_converged=_bool(doc.get("require_converged"), "fidelity_arm.require_converged"),
            min_separation_days=sep,
            max_vinf_error_km_s=_optional(doc.get("max_vinf_error_km_s"), "fidelity_arm.max_vinf_error_km_s", _nonneg),
            max_tof_error_days=_optional(doc.get("max_tof_error_days"), "fidelity_arm.max_tof_error_days", _nonneg),
            max_periapsis_error_km=_optional(doc.get("max_periapsis_error_km"), "fidelity_arm.max_periapsis_error_km", _nonneg))


@dataclass(frozen=True)
class ValidityCriteria:
    """When a perturbed selection still counts as useful.

    ``max_cost_regret_rel`` bounds the best promoted candidate's
    baseline-cost regret relative to the baseline's best; ``None`` disables
    the regret check. ``min_overlap_fraction`` bounds the fraction of the
    baseline's promoted ids the arm also promotes.
    """

    max_false_positives: int = 0
    max_false_negatives: int = 0
    max_cost_regret_rel: "float | None" = 0.05
    min_overlap_fraction: float = 0.8

    def __post_init__(self):
        object.__setattr__(self, "max_false_positives", _int(self.max_false_positives, "ValidityCriteria.max_false_positives", minimum=0))
        object.__setattr__(self, "max_false_negatives", _int(self.max_false_negatives, "ValidityCriteria.max_false_negatives", minimum=0))
        if self.max_cost_regret_rel is not None:
            object.__setattr__(self, "max_cost_regret_rel", _nonneg(self.max_cost_regret_rel, "ValidityCriteria.max_cost_regret_rel"))
        object.__setattr__(self, "min_overlap_fraction", _finite(self.min_overlap_fraction, "ValidityCriteria.min_overlap_fraction"))
        if not 0.0 <= self.min_overlap_fraction <= 1.0:
            raise FidelityError(f"ValidityCriteria.min_overlap_fraction {self.min_overlap_fraction} must lie in [0, 1]")

    def to_document(self) -> dict:
        doc = {"max_false_positives": self.max_false_positives,
               "max_false_negatives": self.max_false_negatives,
               "min_overlap_fraction": self.min_overlap_fraction}
        if self.max_cost_regret_rel is not None:
            doc["max_cost_regret_rel"] = self.max_cost_regret_rel
        return doc

    @classmethod
    def from_document(cls, doc: Any) -> "ValidityCriteria":
        if not isinstance(doc, Mapping):
            raise FidelityError(f"validity_criteria: expected a mapping, got {type(doc).__name__}")
        return cls(max_false_positives=doc.get("max_false_positives"),
                   max_false_negatives=doc.get("max_false_negatives"),
                   max_cost_regret_rel=_optional(doc.get("max_cost_regret_rel"), "validity_criteria.max_cost_regret_rel", _nonneg),
                   min_overlap_fraction=_finite(doc.get("min_overlap_fraction"), "validity_criteria.min_overlap_fraction"))


# ---------------------------------------------------------------------------
# baseline
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BaselineOutcome:
    """One candidate under the fixed baseline: status and propagated cost.

    ``cost`` is the high-fidelity rank cost (``rank_by`` of the propagated
    arc) for feasible arcs, else ``None``.
    """

    candidate_id: str
    status: str
    cost: "float | None" = None

    def __post_init__(self):
        object.__setattr__(self, "candidate_id", _id(self.candidate_id, "BaselineOutcome.candidate_id"))
        if self.status not in BASELINE_OUTCOME_STATUSES:
            raise FidelityError(f"BaselineOutcome.status {self.status!r}: expected one of {list(BASELINE_OUTCOME_STATUSES)}")
        if self.cost is not None:
            object.__setattr__(self, "cost", _finite(self.cost, "BaselineOutcome.cost"))

    def to_document(self) -> dict:
        return {"candidate_id": self.candidate_id, "status": self.status, "cost": self.cost}

    @classmethod
    def from_document(cls, doc: Any) -> "BaselineOutcome":
        if not isinstance(doc, Mapping):
            raise FidelityError(f"baseline_outcome: expected a mapping, got {type(doc).__name__}")
        return cls(candidate_id=_id(doc.get("candidate_id"), "baseline_outcome.candidate_id"),
                   status=_nonempty_str(doc.get("status"), "baseline_outcome.status"),
                   cost=_optional(doc.get("cost"), "baseline_outcome.cost", _finite))


@dataclass(frozen=True)
class BaselineSummary:
    """The fixed baseline run: every candidate propagated, top-k promoted."""

    rank_by: str
    max_promoted: int
    runtime_s: float
    n_propagations: int
    promoted: tuple = ()
    outcomes: tuple = ()
    best_cost: "float | None" = None

    def __post_init__(self):
        if self.rank_by not in ("c3", "delta_v", "departure_vinf"):
            raise FidelityError(f"BaselineSummary.rank_by {self.rank_by!r}: expected c3, delta_v or departure_vinf")
        object.__setattr__(self, "max_promoted", _int(self.max_promoted, "BaselineSummary.max_promoted", minimum=1))
        object.__setattr__(self, "runtime_s", _nonneg(self.runtime_s, "BaselineSummary.runtime_s"))
        object.__setattr__(self, "n_propagations", _int(self.n_propagations, "BaselineSummary.n_propagations", minimum=0))
        object.__setattr__(self, "promoted", tuple(_id(p, "BaselineSummary.promoted") for p in self.promoted))
        object.__setattr__(self, "outcomes", _tuple_of(self.outcomes, BaselineOutcome, "BaselineSummary.outcomes"))
        if self.best_cost is not None:
            object.__setattr__(self, "best_cost", _finite(self.best_cost, "BaselineSummary.best_cost"))
        if len(set(self.promoted)) != len(self.promoted) or len(self.promoted) > self.max_promoted:
            raise FidelityError(f"BaselineSummary.promoted must be distinct ids, at most max_promoted={self.max_promoted}")

    @property
    def outcome_by_id(self) -> dict:
        return {o.candidate_id: o for o in self.outcomes}

    def to_document(self) -> dict:
        return {"rank_by": self.rank_by, "max_promoted": self.max_promoted,
                "runtime_s": self.runtime_s, "n_propagations": self.n_propagations,
                "promoted": list(self.promoted),
                "outcomes": [o.to_document() for o in self.outcomes], "best_cost": self.best_cost}

    @classmethod
    def from_document(cls, doc: Any) -> "BaselineSummary":
        if not isinstance(doc, Mapping):
            raise FidelityError(f"baseline_summary: expected a mapping, got {type(doc).__name__}")
        return cls(rank_by=_nonempty_str(doc.get("rank_by"), "baseline_summary.rank_by"),
                   max_promoted=doc.get("max_promoted"), runtime_s=_finite(doc.get("runtime_s"), "baseline_summary.runtime_s"),
                   n_propagations=doc.get("n_propagations"), promoted=tuple(doc.get("promoted", [])),
                   outcomes=tuple(BaselineOutcome.from_document(o) for o in doc.get("outcomes", [])),
                   best_cost=_optional(doc.get("best_cost"), "baseline_summary.best_cost", _finite))


# ---------------------------------------------------------------------------
# arm results and validity envelope
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FidelityArmResult:
    """One arm's runtime and selection error against the baseline."""

    arm: FidelityArm
    runtime_s: float
    speedup_vs_baseline: "float | None"
    n_propagations: int
    promoted: tuple = ()
    overlap_count: int = 0
    false_positives: tuple = ()
    false_negatives: tuple = ()
    false_feasible: tuple = ()
    mean_rank_displacement: "float | None" = None
    max_rank_displacement: "float | None" = None
    best_cost_regret: "float | None" = None
    best_cost_regret_rel: "float | None" = None
    selection_exact: bool = False

    def __post_init__(self):
        if not isinstance(self.arm, FidelityArm):
            raise FidelityError(f"FidelityArmResult.arm must be a FidelityArm, got {self.arm!r}")
        object.__setattr__(self, "runtime_s", _nonneg(self.runtime_s, "FidelityArmResult.runtime_s"))
        if self.speedup_vs_baseline is not None:
            object.__setattr__(self, "speedup_vs_baseline", _pos(self.speedup_vs_baseline, "FidelityArmResult.speedup_vs_baseline"))
        object.__setattr__(self, "n_propagations", _int(self.n_propagations, "FidelityArmResult.n_propagations", minimum=0))
        object.__setattr__(self, "promoted", tuple(_id(p, "FidelityArmResult.promoted") for p in self.promoted))
        for name in ("overlap_count",):
            object.__setattr__(self, name, _int(getattr(self, name), f"FidelityArmResult.{name}", minimum=0))
        for name in ("false_positives", "false_negatives", "false_feasible"):
            object.__setattr__(self, name, tuple(_id(p, f"FidelityArmResult.{name}") for p in getattr(self, name)))
        for name in ("mean_rank_displacement", "max_rank_displacement", "best_cost_regret", "best_cost_regret_rel"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _finite(getattr(self, name), f"FidelityArmResult.{name}"))
        if not isinstance(self.selection_exact, bool):
            raise FidelityError(f"FidelityArmResult.selection_exact: expected bool, got {self.selection_exact!r}")

    def to_document(self) -> dict:
        return {"arm": self.arm.to_document(), "runtime_s": self.runtime_s,
                "speedup_vs_baseline": self.speedup_vs_baseline, "n_propagations": self.n_propagations,
                "promoted": list(self.promoted), "overlap_count": self.overlap_count,
                "false_positives": list(self.false_positives),
                "false_negatives": list(self.false_negatives),
                "false_feasible": list(self.false_feasible),
                "mean_rank_displacement": self.mean_rank_displacement,
                "max_rank_displacement": self.max_rank_displacement,
                "best_cost_regret": self.best_cost_regret,
                "best_cost_regret_rel": self.best_cost_regret_rel,
                "selection_exact": self.selection_exact}

    @classmethod
    def from_document(cls, doc: Any) -> "FidelityArmResult":
        if not isinstance(doc, Mapping):
            raise FidelityError(f"fidelity_arm_result: expected a mapping, got {type(doc).__name__}")
        return cls(arm=FidelityArm.from_document(doc["arm"]),
                   runtime_s=_finite(doc.get("runtime_s"), "fidelity_arm_result.runtime_s"),
                   speedup_vs_baseline=_optional(doc.get("speedup_vs_baseline"), "fidelity_arm_result.speedup_vs_baseline", _pos),
                   n_propagations=doc.get("n_propagations"), promoted=tuple(doc.get("promoted", [])),
                   overlap_count=doc.get("overlap_count", 0),
                   false_positives=tuple(doc.get("false_positives", [])),
                   false_negatives=tuple(doc.get("false_negatives", [])),
                   false_feasible=tuple(doc.get("false_feasible", [])),
                   mean_rank_displacement=_optional(doc.get("mean_rank_displacement"), "fidelity_arm_result.mean_rank_displacement", _finite),
                   max_rank_displacement=_optional(doc.get("max_rank_displacement"), "fidelity_arm_result.max_rank_displacement", _finite),
                   best_cost_regret=_optional(doc.get("best_cost_regret"), "fidelity_arm_result.best_cost_regret", _finite),
                   best_cost_regret_rel=_optional(doc.get("best_cost_regret_rel"), "fidelity_arm_result.best_cost_regret_rel", _finite),
                   selection_exact=_bool(doc.get("selection_exact"), "fidelity_arm_result.selection_exact"))


@dataclass(frozen=True)
class ValidityEnvelopePoint:
    """One error scale: perturbed selection and whether it still passes."""

    error_scale: float
    runtime_s: float
    n_propagations: int
    promoted: tuple = ()
    false_positives: int = 0
    false_negatives: int = 0
    false_feasible: int = 0
    best_cost_regret_rel: "float | None" = None
    overlap_fraction: float = 0.0
    passed: bool = False

    def __post_init__(self):
        object.__setattr__(self, "error_scale", _nonneg(self.error_scale, "ValidityEnvelopePoint.error_scale"))
        object.__setattr__(self, "runtime_s", _nonneg(self.runtime_s, "ValidityEnvelopePoint.runtime_s"))
        object.__setattr__(self, "n_propagations", _int(self.n_propagations, "ValidityEnvelopePoint.n_propagations", minimum=0))
        object.__setattr__(self, "promoted", tuple(_id(p, "ValidityEnvelopePoint.promoted") for p in self.promoted))
        for name in ("false_positives", "false_negatives", "false_feasible"):
            object.__setattr__(self, name, _int(getattr(self, name), f"ValidityEnvelopePoint.{name}", minimum=0))
        if self.best_cost_regret_rel is not None:
            object.__setattr__(self, "best_cost_regret_rel", _finite(self.best_cost_regret_rel, "ValidityEnvelopePoint.best_cost_regret_rel"))
        object.__setattr__(self, "overlap_fraction", _finite(self.overlap_fraction, "ValidityEnvelopePoint.overlap_fraction"))
        if not isinstance(self.passed, bool):
            raise FidelityError(f"ValidityEnvelopePoint.passed: expected bool, got {self.passed!r}")

    def to_document(self) -> dict:
        return {"error_scale": self.error_scale, "runtime_s": self.runtime_s,
                "n_propagations": self.n_propagations, "promoted": list(self.promoted),
                "false_positives": self.false_positives, "false_negatives": self.false_negatives,
                "false_feasible": self.false_feasible,
                "best_cost_regret_rel": self.best_cost_regret_rel,
                "overlap_fraction": self.overlap_fraction, "passed": self.passed}

    @classmethod
    def from_document(cls, doc: Any) -> "ValidityEnvelopePoint":
        if not isinstance(doc, Mapping):
            raise FidelityError(f"validity_envelope_point: expected a mapping, got {type(doc).__name__}")
        return cls(error_scale=_finite(doc.get("error_scale"), "validity_envelope_point.error_scale"),
                   runtime_s=_finite(doc.get("runtime_s"), "validity_envelope_point.runtime_s"),
                   n_propagations=doc.get("n_propagations"), promoted=tuple(doc.get("promoted", [])),
                   false_positives=doc.get("false_positives", 0), false_negatives=doc.get("false_negatives", 0),
                   false_feasible=doc.get("false_feasible", 0),
                   best_cost_regret_rel=_optional(doc.get("best_cost_regret_rel"), "validity_envelope_point.best_cost_regret_rel", _finite),
                   overlap_fraction=_finite(doc.get("overlap_fraction"), "validity_envelope_point.overlap_fraction"),
                   passed=_bool(doc.get("passed"), "validity_envelope_point.passed"))


@dataclass(frozen=True)
class ValidityEnvelope:
    """The contiguous-from-smallest range of error scales still passing.

    ``valid_scales`` is a prefix of the swept scales: it stops at the
    first failing point even if a larger scale passes again.
    """

    criteria: ValidityCriteria
    points: tuple = ()
    valid_scales: tuple = ()
    max_valid_scale: "float | None" = None

    def __post_init__(self):
        if not isinstance(self.criteria, ValidityCriteria):
            raise FidelityError(f"ValidityEnvelope.criteria must be a ValidityCriteria, got {self.criteria!r}")
        object.__setattr__(self, "points", _tuple_of(self.points, ValidityEnvelopePoint, "ValidityEnvelope.points"))
        object.__setattr__(self, "valid_scales", tuple(_nonneg(v, "ValidityEnvelope.valid_scales") for v in self.valid_scales))
        if self.max_valid_scale is not None:
            object.__setattr__(self, "max_valid_scale", _nonneg(self.max_valid_scale, "ValidityEnvelope.max_valid_scale"))
        scales = [p.error_scale for p in self.points]
        if any(scales[i] >= scales[i + 1] for i in range(len(scales) - 1)):
            raise FidelityError("ValidityEnvelope.points must have strictly ascending error_scale values")
        for p in self.points:
            regret_ok = (self.criteria.max_cost_regret_rel is None
                         or (p.best_cost_regret_rel is not None
                             and p.best_cost_regret_rel <= self.criteria.max_cost_regret_rel)
                         or (p.best_cost_regret_rel is None and p.overlap_fraction == 1.0 and not p.promoted))
            expected_passed = (p.false_positives <= self.criteria.max_false_positives
                               and p.false_negatives <= self.criteria.max_false_negatives
                               and regret_ok
                               and p.overlap_fraction >= self.criteria.min_overlap_fraction)
            if p.passed != expected_passed:
                raise FidelityError(
                    f"ValidityEnvelope: point at error_scale={p.error_scale} has passed={p.passed}, "
                    f"disagrees with criteria (expected {expected_passed})")
        expected_valid = []
        for p in self.points:
            if not p.passed:
                break
            expected_valid.append(p.error_scale)
        if list(self.valid_scales) != expected_valid:
            raise FidelityError(
                f"ValidityEnvelope.valid_scales {list(self.valid_scales)} disagrees with the "
                f"contiguous passing prefix {expected_valid}")
        if self.valid_scales and self.max_valid_scale != self.valid_scales[-1]:
            raise FidelityError("ValidityEnvelope.max_valid_scale must be the last valid scale")
        if not self.valid_scales and self.max_valid_scale is not None:
            raise FidelityError("ValidityEnvelope: no valid scales but max_valid_scale is set")

    def to_document(self) -> dict:
        return {"criteria": self.criteria.to_document(),
                "points": [p.to_document() for p in self.points],
                "valid_scales": list(self.valid_scales), "max_valid_scale": self.max_valid_scale}

    @classmethod
    def from_document(cls, doc: Any) -> "ValidityEnvelope":
        if not isinstance(doc, Mapping):
            raise FidelityError(f"validity_envelope: expected a mapping, got {type(doc).__name__}")
        return cls(criteria=ValidityCriteria.from_document(doc["criteria"]),
                   points=tuple(ValidityEnvelopePoint.from_document(p) for p in doc.get("points", [])),
                   valid_scales=tuple(doc.get("valid_scales", [])),
                   max_valid_scale=_optional(doc.get("max_valid_scale"), "validity_envelope.max_valid_scale", _nonneg))


# ---------------------------------------------------------------------------
# whole-report type
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FidelityBenchmarkReport:
    """Baseline + arms + (optionally) the validity envelope, as data."""

    request_id: str
    rank_by: str
    max_promoted: int
    repetitions: int
    candidate_count: int
    baseline: BaselineSummary
    arms: tuple = ()
    validity_envelope: "ValidityEnvelope | None" = None

    def __post_init__(self):
        object.__setattr__(self, "request_id", _id(self.request_id, "FidelityBenchmarkReport.request_id"))
        if self.rank_by not in ("c3", "delta_v", "departure_vinf"):
            raise FidelityError(f"FidelityBenchmarkReport.rank_by {self.rank_by!r}: expected c3, delta_v or departure_vinf")
        object.__setattr__(self, "max_promoted", _int(self.max_promoted, "FidelityBenchmarkReport.max_promoted", minimum=1))
        object.__setattr__(self, "repetitions", _int(self.repetitions, "FidelityBenchmarkReport.repetitions", minimum=1))
        object.__setattr__(self, "candidate_count", _int(self.candidate_count, "FidelityBenchmarkReport.candidate_count", minimum=0))
        if not isinstance(self.baseline, BaselineSummary):
            raise FidelityError(f"FidelityBenchmarkReport.baseline must be a BaselineSummary, got {self.baseline!r}")
        if self.baseline.rank_by != self.rank_by:
            raise FidelityError(
                f"FidelityBenchmarkReport: baseline.rank_by {self.baseline.rank_by!r} != {self.rank_by!r}")
        if self.baseline.max_promoted != self.max_promoted:
            raise FidelityError(
                f"FidelityBenchmarkReport: baseline.max_promoted {self.baseline.max_promoted} != "
                f"{self.max_promoted}")
        if len(self.baseline.outcomes) != self.candidate_count:
            raise FidelityError(
                f"FidelityBenchmarkReport: {len(self.baseline.outcomes)} baseline outcomes != "
                f"candidate_count={self.candidate_count}")
        promoted_outcomes = {o.candidate_id for o in self.baseline.outcomes if o.status == "promoted"}
        if set(self.baseline.promoted) != promoted_outcomes:
            raise FidelityError(
                "FidelityBenchmarkReport: baseline.promoted disagrees with baseline outcomes")
        object.__setattr__(self, "arms", _tuple_of(self.arms, FidelityArmResult, "FidelityBenchmarkReport.arms"))
        arm_names = [a.arm.name for a in self.arms]
        if len(set(arm_names)) != len(arm_names):
            raise FidelityError(f"FidelityBenchmarkReport: duplicate arm names {arm_names}")
        if self.validity_envelope is not None and not isinstance(self.validity_envelope, ValidityEnvelope):
            raise FidelityError("FidelityBenchmarkReport.validity_envelope must be a ValidityEnvelope or None")

    def to_document(self) -> dict:
        doc = {"schema_version": FIDELITY_SCHEMA_VERSION, "artifact_kind": "fidelity_benchmark_report",
                "request_id": self.request_id, "rank_by": self.rank_by,
                "max_promoted": self.max_promoted, "repetitions": self.repetitions,
                "candidate_count": self.candidate_count,
                "baseline": self.baseline.to_document(),
                "arms": [a.to_document() for a in self.arms]}
        if self.validity_envelope is not None:
            doc["validity_envelope"] = self.validity_envelope.to_document()
        return doc


# ---------------------------------------------------------------------------
# perturbed propagator (synthetic model-error dial)
# ---------------------------------------------------------------------------

def _unit(candidate_id: str, field_name: str) -> float:
    """Deterministic pseudo-random value in [-1, 1] for (candidate, field)."""
    digest = hashlib.sha256(f"{candidate_id}:{field_name}".encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "big") / 2**64) * 2.0 - 1.0


@dataclass(frozen=True)
class PerturbedPropagator:
    """Wrap a propagator, adding deterministic error scaled by ``error_scale``.

    Amplitudes are caller-declared synthetic model error (km/s, days, km),
    not a physical model. ``error_scale == 0`` reproduces the base
    propagator exactly, so the envelope is anchored at zero error.
    """

    base: Any
    error_scale: float = 1.0
    vinf_scale_km_s: float = 0.25
    tof_scale_days: float = 4.0
    periapsis_scale_km: float = 120.0
    delta_v_scale_km_s: float = 0.03

    def __post_init__(self):
        if not (callable(getattr(self.base, "propagate", None)) or callable(self.base)):
            raise FidelityError(f"PerturbedPropagator.base {self.base!r}: expected a propagator")
        object.__setattr__(self, "error_scale", _nonneg(self.error_scale, "PerturbedPropagator.error_scale"))
        for name in ("vinf_scale_km_s", "tof_scale_days", "periapsis_scale_km", "delta_v_scale_km_s"):
            object.__setattr__(self, name, _nonneg(getattr(self, name), f"PerturbedPropagator.{name}"))

    def propagate(self, candidate: TransferCandidate, request: TransferRequest) -> PropagationResult:
        result = _call_propagator(self.base, candidate, request)
        if self.error_scale == 0.0:
            return result
        cid = candidate.candidate_id
        tof_days = max(0.1, result.tof_days + self.error_scale * self.tof_scale_days * _unit(cid, "tof"))
        dep_vinf = max(0.1, result.departure_vinf_km_s + self.error_scale * self.vinf_scale_km_s * _unit(cid, "departure_vinf"))
        arr_vinf = max(0.1, result.arrival_vinf_km_s + self.error_scale * self.vinf_scale_km_s * _unit(cid, "arrival_vinf"))
        delta_v = max(0.0, result.delta_v_km_s + self.error_scale * self.delta_v_scale_km_s * _unit(cid, "delta_v"))
        periapsis = max(1.0, result.arrival_periapsis_km + self.error_scale * self.periapsis_scale_km * _unit(cid, "periapsis"))
        field_for = {
            "departure_vinf_km_s": dep_vinf,
            "departure_c3_km2_s2": dep_vinf ** 2,
            "departure_dla_deg": result.departure_dla_deg,
            "time_of_flight_days": tof_days,
            "delta_v_km_s": delta_v,
            "arrival_vinf_km_s": arr_vinf,
            "arrival_periapsis_km": periapsis,
        }
        updated_obs = tuple(
            Observable(o.name, field_for[o.name], o.unit, o.stage)
            for o in result.observables
            if field_for.get(o.name) is not None
        )
        return PropagationResult(
            fidelity="low-fidelity", model=f"perturbed({result.model})",
            converged=result.converged, departure_epoch=result.departure_epoch,
            tof_days=tof_days, departure_vinf_km_s=dep_vinf,
            arrival_vinf_km_s=arr_vinf, delta_v_km_s=delta_v,
            arrival_periapsis_km=periapsis,
            departure_dla_deg=result.departure_dla_deg, observables=updated_obs)


# ---------------------------------------------------------------------------
# propagation plumbing
# ---------------------------------------------------------------------------

def _call_propagator(propagator: Any, candidate: TransferCandidate, request: TransferRequest) -> PropagationResult:
    propagate = getattr(propagator, "propagate", None)
    if callable(propagate):
        result = propagate(candidate, request)
    elif callable(propagator):
        result = propagator(candidate, request)
    else:
        raise FidelityError(f"propagator {propagator!r}: expected an object with .propagate(candidate, request) or a callable")
    if not isinstance(result, PropagationResult):
        raise FidelityError(f"propagator returned {type(result).__name__}, expected PropagationResult")
    return result


class _CountingPropagator:
    def __init__(self, base: Any):
        self.base = base
        self.attempts = 0

    def propagate(self, candidate: TransferCandidate, request: TransferRequest) -> PropagationResult:
        self.attempts += 1
        return _call_propagator(self.base, candidate, request)


def _validate_propagator(propagator: Any, where: str) -> None:
    if propagator is None or not (callable(getattr(propagator, "propagate", None)) or callable(propagator)):
        raise FidelityError(
            f"{where}: propagator {propagator!r} must have a callable "
            ".propagate(candidate, request) method or be callable")


def _cost_of(candidate: TransferCandidate, rank_by: str) -> float:
    if rank_by == "c3":
        return candidate.c3_km2_s2
    if rank_by == "delta_v":
        return candidate.delta_v_km_s
    if rank_by == "departure_vinf":
        return candidate.departure_vinf_km_s
    raise FidelityError(f"rank_by {rank_by!r}: expected c3, delta_v or departure_vinf")


def _check_inputs(request: Any, candidates: Any, *, repetitions: Any) -> list:
    if not isinstance(request, TransferRequest):
        raise FidelityError(f"expected a TransferRequest, got {request!r}")
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Iterable):
        raise FidelityError(f"expected an iterable of TransferCandidate, got {candidates!r}")
    cands = list(candidates)
    for c in cands:
        if not isinstance(c, TransferCandidate):
            raise FidelityError(f"expected TransferCandidate, got {c!r}")
        if c.request_id != request.request_id:
            raise TransferContractError(
                f"candidate {c.candidate_id} is for request {c.request_id!r}, not {request.request_id!r}")
    if len({c.candidate_id for c in cands}) != len(cands):
        raise FidelityError("duplicate candidate ids")
    _int(repetitions, "repetitions", minimum=1)
    return cands


def _timed(fn, repetitions: int):
    """Run ``fn`` ``repetitions`` times; return (median runtime, last result)."""
    runtimes = []
    result = None
    for _ in range(repetitions):
        start = time.perf_counter()
        result = fn()
        runtimes.append(time.perf_counter() - start)
    return statistics.median(runtimes), result


def _propagate_all(request: TransferRequest, candidates: Sequence[TransferCandidate],
                   propagator: Any, *, rank_by: str, max_promoted: int):
    """Propagate every candidate; return (promoted ids in rank order, outcomes, counting)."""
    _validate_propagator(propagator, "_propagate_all")
    counting = _CountingPropagator(propagator)
    outcomes: list[BaselineOutcome] = []
    feasible: list[tuple[float, str]] = []
    index_of = {c.candidate_id: i for i, c in enumerate(candidates)}
    for candidate in candidates:
        try:
            result = _call_propagator(counting, candidate, request)
        except Exception:
            outcomes.append(BaselineOutcome(candidate.candidate_id, "propagation_error"))
            continue
        if not result.converged:
            outcomes.append(BaselineOutcome(candidate.candidate_id, "not_converged"))
            continue
        try:
            propagated = result.to_candidate(candidate)
            assessment = assess_candidate(propagated, request)
        except TransferContractError:
            outcomes.append(BaselineOutcome(candidate.candidate_id, "propagation_error"))
            continue
        if not assessment.feasible:
            outcomes.append(BaselineOutcome(candidate.candidate_id, "infeasible"))
            continue
        feasible.append((_cost_of(propagated, rank_by), candidate.candidate_id))
    feasible.sort()
    promoted = tuple(cid for _cost, cid in feasible[:max_promoted])
    promoted_set = set(promoted)
    # outcomes so far hold only non-feasible candidates; add the feasible ones.
    outcomes.extend(BaselineOutcome(cid, "promoted" if cid in promoted_set else "feasible_not_promoted", cost)
                    for cost, cid in feasible)
    outcomes.sort(key=lambda o: index_of[o.candidate_id])
    best = feasible[0][0] if feasible else None
    return promoted, tuple(outcomes), counting.attempts, best


def _run_baseline(request: TransferRequest, candidates: Sequence[TransferCandidate],
                  propagator: Any, *, rank_by: str, max_promoted: int, repetitions: int) -> BaselineSummary:
    def once():
        return _propagate_all(request, candidates, propagator, rank_by=rank_by, max_promoted=max_promoted)
    runtime, (promoted, outcomes, n_prop, best) = _timed(once, repetitions)
    return BaselineSummary(rank_by=rank_by, max_promoted=max_promoted, runtime_s=runtime,
                           n_propagations=n_prop, promoted=promoted, outcomes=outcomes, best_cost=best)


def _run_arm(request: TransferRequest, candidates: Sequence[TransferCandidate],
             arm: FidelityArm, propagator: Any) -> tuple:
    counting = _CountingPropagator(propagator)
    report = screen_and_promote(request, candidates, policy=arm.policy(),
                                propagator=None if arm.kind == "screen_only" else counting)
    return tuple(p.candidate.candidate_id for p in report.promoted), counting.attempts


def _selection_metrics(baseline: BaselineSummary, promoted: Sequence[str]) -> dict:
    baseline_rank = {cid: i + 1 for i, cid in enumerate(baseline.promoted)}
    arm_rank = {cid: i + 1 for i, cid in enumerate(promoted)}
    common = [cid for cid in promoted if cid in baseline_rank]
    displacements = [abs(arm_rank[cid] - baseline_rank[cid]) for cid in common]
    by_id = baseline.outcome_by_id
    arm_costs = [by_id[cid].cost for cid in promoted if cid in by_id and by_id[cid].cost is not None]
    regret = min(arm_costs) - baseline.best_cost if arm_costs and baseline.best_cost is not None else None
    if regret is None or baseline.best_cost is None:
        regret_rel = None
    elif baseline.best_cost > 0.0:
        regret_rel = regret / baseline.best_cost
    elif regret == 0.0:
        regret_rel = 0.0
    else:
        regret_rel = None
    return {
        "overlap_count": len(common),
        "false_positives": tuple(cid for cid in promoted if cid not in baseline_rank),
        "false_negatives": tuple(cid for cid in baseline.promoted if cid not in arm_rank),
        "false_feasible": tuple(cid for cid in promoted if cid not in baseline_rank
                                and cid in by_id and by_id[cid].status in ("infeasible", "not_converged", "propagation_error")),
        "mean_rank_displacement": statistics.fmean(displacements) if displacements else None,
        "max_rank_displacement": max(displacements) if displacements else None,
        "best_cost_regret": regret,
        "best_cost_regret_rel": regret_rel,
        "selection_exact": tuple(promoted) == tuple(baseline.promoted),
    }


# ---------------------------------------------------------------------------
# public entry points
# ---------------------------------------------------------------------------

def benchmark_fidelity(request: TransferRequest, candidates: Iterable[TransferCandidate],
                       *, propagator: Any, arms: Sequence[FidelityArm] = (),
                       max_promoted: int = 3, rank_by: str = "c3", repetitions: int = 1,
                       validity_scales: "Iterable[float] | None" = None,
                       validity_criteria: "ValidityCriteria | None" = None) -> FidelityBenchmarkReport:
    """Run the fixed baseline and every arm; optionally sweep the envelope.

    ``arms`` defaults to screen-only, top-3 and top-10 promotion budgets.
    Each arm runs ``repetitions`` times and reports the median runtime;
    propagation counts are deterministic and taken from the last run.
    The validity envelope, when ``validity_scales`` is given, reuses the
    baseline computed here so the reference is literally identical.
    """
    cands = _check_inputs(request, candidates, repetitions=repetitions)
    _validate_propagator(propagator, "benchmark_fidelity")
    if rank_by not in ("c3", "delta_v", "departure_vinf"):
        raise FidelityError(f"rank_by {rank_by!r}: expected c3, delta_v or departure_vinf")
    _int(max_promoted, "max_promoted", minimum=1)
    if not arms:
        arms = (FidelityArm("screen-only", kind="screen_only", max_promoted=max_promoted, rank_by=rank_by),
                FidelityArm("top-3", max_promoted=3, rank_by=rank_by),
                FidelityArm("top-10", max_promoted=10, rank_by=rank_by))
    seen_arms: set[str] = set()
    for arm in arms:
        if not isinstance(arm, FidelityArm):
            raise FidelityError(f"benchmark_fidelity: expected FidelityArm, got {arm!r}")
        if arm.name in seen_arms:
            raise FidelityError(f"benchmark_fidelity: duplicate arm name {arm.name!r}")
        seen_arms.add(arm.name)
    baseline = _run_baseline(request, cands, propagator, rank_by=rank_by,
                             max_promoted=max_promoted, repetitions=repetitions)
    results = []
    for arm in arms:
        runtime, (promoted, n_prop) = _timed(
            lambda arm=arm: _run_arm(request, cands, arm, propagator), repetitions)
        metrics = _selection_metrics(baseline, promoted)
        results.append(FidelityArmResult(
            arm=arm, runtime_s=runtime,
            speedup_vs_baseline=baseline.runtime_s / runtime if runtime > 0.0 and baseline.runtime_s > 0.0 else None,
            n_propagations=n_prop, promoted=promoted, **metrics))
    envelope = None
    if validity_scales is not None:
        envelope = validity_envelope(request, cands, baseline_propagator=propagator,
                                     error_scales=validity_scales, max_promoted=max_promoted,
                                     rank_by=rank_by, repetitions=repetitions,
                                     criteria=validity_criteria or ValidityCriteria(),
                                     _baseline=baseline)
    return FidelityBenchmarkReport(request_id=request.request_id, rank_by=rank_by,
                                   max_promoted=max_promoted, repetitions=repetitions,
                                   candidate_count=len(cands), baseline=baseline,
                                   arms=tuple(results), validity_envelope=envelope)


def validity_envelope(request: TransferRequest, candidates: Iterable[TransferCandidate],
                      *, baseline_propagator: Any, error_scales: Iterable[float],
                      max_promoted: int = 3, rank_by: str = "c3", repetitions: int = 1,
                      criteria: "ValidityCriteria | None" = None,
                      _baseline: "BaselineSummary | None" = None) -> ValidityEnvelope:
    """Sweep perturbed propagators against the fixed baseline.

    Each scale propagates every candidate with
    :class:`PerturbedPropagator` and selects the top ``max_promoted``
    feasible arcs by ``rank_by`` -- the same protocol as the baseline,
    only the propagator degrades. ``valid_scales`` is the prefix of the
    ascending sweep that passes ``criteria``; the first failure ends it.
    """
    cands = _check_inputs(request, candidates, repetitions=repetitions)
    _validate_propagator(baseline_propagator, "validity_envelope")
    if rank_by not in ("c3", "delta_v", "departure_vinf"):
        raise FidelityError(f"rank_by {rank_by!r}: expected c3, delta_v or departure_vinf")
    _int(max_promoted, "max_promoted", minimum=1)
    if criteria is None:
        criteria = ValidityCriteria()
    elif not isinstance(criteria, ValidityCriteria):
        raise FidelityError(f"validity_envelope: expected ValidityCriteria or None, got {criteria!r}")
    if isinstance(error_scales, (str, bytes)) or not isinstance(error_scales, Iterable):
        raise FidelityError(f"validity_envelope: expected an iterable of error_scales, got {error_scales!r}")
    scales = sorted(_nonneg(s, "error_scales") for s in error_scales)
    if len(set(scales)) != len(scales):
        raise FidelityError(f"validity_envelope: duplicate error_scales {scales}")
    baseline = _baseline or _run_baseline(request, cands, baseline_propagator,
                                          rank_by=rank_by, max_promoted=max_promoted,
                                          repetitions=repetitions)
    points = []
    for scale in scales:
        perturbed = PerturbedPropagator(baseline_propagator, error_scale=scale)
        runtime, (promoted, _outcomes, n_prop, _best) = _timed(
            lambda perturbed=perturbed: _propagate_all(request, cands, perturbed,
                                                       rank_by=rank_by, max_promoted=max_promoted),
            repetitions)
        metrics = _selection_metrics(baseline, promoted)
        overlap_fraction = (metrics["overlap_count"] / len(baseline.promoted)
                            if baseline.promoted else (1.0 if not promoted else 0.0))
        regret_ok = (criteria.max_cost_regret_rel is None
                     or (metrics["best_cost_regret_rel"] is not None
                         and metrics["best_cost_regret_rel"] <= criteria.max_cost_regret_rel)
                     or (baseline.best_cost is None and not promoted))
        passed = (len(metrics["false_positives"]) <= criteria.max_false_positives
                  and len(metrics["false_negatives"]) <= criteria.max_false_negatives
                  and regret_ok
                  and overlap_fraction >= criteria.min_overlap_fraction)
        points.append(ValidityEnvelopePoint(
            error_scale=scale, runtime_s=runtime, n_propagations=n_prop, promoted=promoted,
            false_positives=len(metrics["false_positives"]),
            false_negatives=len(metrics["false_negatives"]),
            false_feasible=len(metrics["false_feasible"]),
            best_cost_regret_rel=metrics["best_cost_regret_rel"],
            overlap_fraction=overlap_fraction, passed=passed))
    valid = []
    for point in points:
        if not point.passed:
            break
        valid.append(point.error_scale)
    return ValidityEnvelope(criteria=criteria, points=tuple(points),
                            valid_scales=tuple(valid),
                            max_valid_scale=valid[-1] if valid else None)


# ---------------------------------------------------------------------------
# report parsing (schema first, then the typed algebra)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _bundle() -> dict:
    traversable = resources.files("orbitopt").joinpath("schemas", FIDELITY_SCHEMA_FILE)
    try:
        text = traversable.read_text(encoding="utf-8")
    except FileNotFoundError as exc:  # pragma: no cover -- packaging bug
        raise FidelityError(f"No packaged schema orbitopt/schemas/{FIDELITY_SCHEMA_FILE}") from exc
    return json.loads(text)


def fidelity_benchmark_report_from_document(doc: Any) -> FidelityBenchmarkReport:
    """Parse/validate a fidelity benchmark report: schema first, then the
    typed constructors."""
    if not isinstance(doc, Mapping):
        raise FidelityError(f"fidelity_benchmark_report document must be a mapping, got {type(doc).__name__}")
    if doc.get("schema_version") != FIDELITY_SCHEMA_VERSION:
        raise FidelityError(
            f"no fidelity_benchmark_report schema for version {doc.get('schema_version')!r} (this "
            f"orbitopt implements {FIDELITY_SCHEMA_VERSION!r})")
    if doc.get("artifact_kind") != "fidelity_benchmark_report":
        raise FidelityError(
            f"fidelity_benchmark_report document has artifact_kind {doc.get('artifact_kind')!r}, "
            "expected 'fidelity_benchmark_report'")
    bundle = _bundle()
    try:
        jsonschema.validate(instance=dict(doc), schema={
            "$schema": bundle["$schema"], "$id": bundle["$id"],
            "$defs": bundle["$defs"], "$ref": "#/$defs/fidelity_benchmark_report"})
    except jsonschema.ValidationError as exc:
        raise FidelityError(
            f"fidelity_benchmark_report document violates {FIDELITY_SCHEMA_FILE}: {exc.message}") from exc
    return FidelityBenchmarkReport(
        request_id=_id(doc.get("request_id"), "fidelity_benchmark_report.request_id"),
        rank_by=_nonempty_str(doc.get("rank_by"), "fidelity_benchmark_report.rank_by"),
        max_promoted=doc.get("max_promoted"), repetitions=doc.get("repetitions"),
        candidate_count=doc.get("candidate_count"),
        baseline=BaselineSummary.from_document(doc["baseline"]),
        arms=tuple(FidelityArmResult.from_document(a) for a in doc.get("arms", [])),
        validity_envelope=None if doc.get("validity_envelope") is None
        else ValidityEnvelope.from_document(doc["validity_envelope"]))


__all__ = [
    "ARM_KINDS", "BASELINE_OUTCOME_STATUSES", "FIDELITY_SCHEMA_FILE",
    "FIDELITY_SCHEMA_VERSION", "BaselineOutcome", "BaselineSummary",
    "FidelityArm", "FidelityArmResult", "FidelityBenchmarkReport",
    "FidelityError", "PerturbedPropagator", "ValidityCriteria",
    "ValidityEnvelope", "ValidityEnvelopePoint", "benchmark_fidelity",
    "fidelity_benchmark_report_from_document", "validity_envelope",
]
