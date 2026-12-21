"""Qualification of trajectory and launch-window search (E19-03).

The E19-02 screening tier assesses candidates it is *given*; nothing
yet generates a (departure, time-of-flight) grid, and nothing checks
the screening/contract algebra against a second implementation. This
module closes both gaps without inventing physics:

1. **Grid search** (:func:`search_launch_window`): the departure
   window and the TOF bounds of a :class:`TransferRequest` are walked
   on explicit steps. An injected :class:`ObservableEvaluator` supplies
   the arc quantities (departure/arrival ``v_inf``, ``delta_v``,
   arrival periapsis) for each grid point -- the same seam discipline
   as :class:`~orbitopt.astro.screening.HighFidelityPropagator`. An
   evaluator that raises (or returns something unusable) records an
   *arrival failure* for that point and the search continues; an
   evaluator result that violates a constraint is an *infeasible*
   point, not an error.
2. **Independent reference** (:func:`reference_observables`,
   :func:`reference_assessment`): derived quantities (arrival epoch,
   C3, periapsis altitude) and the full constraint assessment are
   re-implemented from the contract definitions in
   :mod:`orbitopt.astro.transfer`, *without* calling
   ``assess_candidate`` or the candidate's derived properties.
   :func:`compare_frozen_observables` checks a candidate's frozen
   ``observables`` (and derived properties) against that reference,
   and :func:`compare_assessments` checks ``assess_candidate``
   against the reference assessment.
3. **Grid-resolution qualification**
   (:func:`qualify_grid_resolution`, :func:`qualify_launch_window`):
   the search runs at a coarse and a finer resolution whose steps
   divide the coarse ones. The fine grid must contain every coarse
   point, find at least as many feasible points, and not worsen the
   best (minimum-C3) feasible cost. Frozen observables and
   assessments are compared against the reference on the fine grid.
   A window with no feasible point at either resolution *qualifies*
   as infeasible -- ``passed`` is about internal consistency, not
   about finding a transfer.

Reports round-trip through ``interplanetary-transfer-1.0.json`` like
the other E19 artifacts; ``passed`` is recomputed on parse.

    from orbitopt.astro.transfer import preset_request
    from orbitopt.astro.qualification import qualify_launch_window

    report = qualify_launch_window(preset_request(), my_evaluator,
                                   coarse_departure_step_days=30.0,
                                   coarse_tof_step_days=30.0,
                                   fine_departure_step_days=10.0,
                                   fine_tof_step_days=10.0)
    report.passed  # internal consistency of the search, at both grids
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
    CandidateAssessment,
    ConstraintViolation,
    Epoch,
    Observable,
    TransferCandidate,
    TransferContractError,
    TransferRequest,
    assess_candidate,
)

#: Schema file carrying the qualification-report definitions.
QUALIFICATION_SCHEMA_FILE = "interplanetary-transfer-1.0.json"
#: ``schema_version`` every qualification report carries (contract version).
QUALIFICATION_SCHEMA_VERSION = "1.0"

#: Statuses a grid point can end with.
SEARCH_POINT_STATUSES = ("feasible", "infeasible", "arrival_failure")

#: Default agreement demanded between frozen observables and the
#: independent reference (same tolerances as the contract's derived
#: quantities; callers may tighten them).
QUALIFICATION_RTOL = 1.0e-9
QUALIFICATION_ATOL = 1.0e-12

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class QualificationError(ValueError):
    """A grid, evaluator result or qualification document is malformed.

    Distinct from :class:`TransferContractError`, which a bad request
    or candidate raises through the contract layer."""


# ---------------------------------------------------------------------------
# validation helpers (same discipline as orbitopt.astro.transfer/screening)
# ---------------------------------------------------------------------------


def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QualificationError(f"{where}: {value!r} is not a number")
    t = float(value)
    if not math.isfinite(t):
        raise QualificationError(f"{where}: {value!r} is not finite")
    return t


def _pos(value: Any, where: str) -> float:
    t = _finite(value, where)
    if t <= 0.0:
        raise QualificationError(f"{where}: must be > 0, got {t}")
    return t


def _nonneg(value: Any, where: str) -> float:
    t = _finite(value, where)
    if t < 0.0:
        raise QualificationError(f"{where}: must be >= 0, got {t}")
    return t


def _nonempty_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise QualificationError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _id(value: Any, where: str) -> str:
    name = _nonempty_str(value, where)
    if not _ID_RE.match(name):
        raise QualificationError(
            f"{where} {name!r}: expected a lowercase identifier matching ^[a-z0-9][a-z0-9._-]*$")
    return name


def _optional(value: Any, where: str, convert):
    return None if value is None else convert(value, where)


def _bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise QualificationError(f"{where}: expected bool, got {value!r}")
    return value


def _tuple_of(value: Any, cls: type, where: str) -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise QualificationError(f"{where}: expected a sequence of {cls.__name__}, got {value!r}")
    out = tuple(value)
    for item in out:
        if not isinstance(item, cls):
            raise QualificationError(f"{where}: expected {cls.__name__}, got {item!r}")
    return out


# ---------------------------------------------------------------------------
# the evaluator seam: arc quantities for one (departure, tof) grid point
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluatorObservables:
    """Arc quantities an evaluator reports for one grid point.

    Scalar fields only; the search builds the
    :class:`~orbitopt.astro.transfer.TransferCandidate` from them.
    """

    departure_vinf_km_s: float
    arrival_vinf_km_s: float
    delta_v_km_s: float
    arrival_periapsis_km: float
    departure_dla_deg: "float | None" = None

    def __post_init__(self):
        object.__setattr__(self, "departure_vinf_km_s",
                            _pos(self.departure_vinf_km_s, "EvaluatorObservables.departure_vinf_km_s"))
        object.__setattr__(self, "arrival_vinf_km_s",
                            _pos(self.arrival_vinf_km_s, "EvaluatorObservables.arrival_vinf_km_s"))
        object.__setattr__(self, "delta_v_km_s",
                            _nonneg(self.delta_v_km_s, "EvaluatorObservables.delta_v_km_s"))
        object.__setattr__(self, "arrival_periapsis_km",
                            _pos(self.arrival_periapsis_km, "EvaluatorObservables.arrival_periapsis_km"))
        if self.departure_dla_deg is not None:
            dla = _finite(self.departure_dla_deg, "EvaluatorObservables.departure_dla_deg")
            if not -90.0 <= dla <= 90.0:
                raise QualificationError(
                    f"EvaluatorObservables.departure_dla_deg {dla} must lie in [-90, 90]")
            object.__setattr__(self, "departure_dla_deg", dla)


class ObservableEvaluator(Protocol):
    """The arc-quantity tier: evaluate one ``(departure, tof)`` point.

    Implementations may be a patched-conic solver, a propagator
    wrapper, or a test double. Raising is allowed -- the search
    records an ``arrival_failure`` for that point instead of aborting.
    """

    def evaluate(self, request: TransferRequest, departure_epoch: Epoch,
                 tof_days: float) -> EvaluatorObservables:
        ...


# ---------------------------------------------------------------------------
# the grid
# ---------------------------------------------------------------------------


def _walk(start: float, stop: float, step: float) -> tuple:
    """``start, start+step, ...`` while ``<= stop`` (1e-12 slack, as in
    ``EpochWindow.grid_epochs``; clamps 1-ULP overshoot on the final point)."""
    n = int(math.floor((stop - start) / step + 1e-12))
    out = []
    for i in range(n + 1):
        val = start + i * step
        if i == n and val > stop:
            val = stop
        out.append(val)
    return tuple(out)


def build_grid_points(request: TransferRequest, *, departure_step_days: float,
                      tof_step_days: float) -> tuple:
    """Departure-major ``(Epoch, tof_days)`` grid for ``request``.

    Departure epochs walk the departure window from its inclusive
    start; TOFs walk ``[min_tof_days, max_tof_days]`` from the
    transfer constraints. A step larger than the interval it walks
    leaves a single point and is rejected -- say so, do not search a
    one-point grid silently. Both TOF bounds are required: without
    them there is no TOF grid to qualify.
    """
    if not isinstance(request, TransferRequest):
        raise QualificationError(f"build_grid_points: expected a TransferRequest, got {request!r}")
    dep_step = _pos(departure_step_days, "departure_step_days")
    tof_step = _pos(tof_step_days, "tof_step_days")
    window = request.departure_window
    if dep_step > window.duration_days:
        raise QualificationError(
            f"departure_step_days {dep_step} exceeds departure window duration "
            f"{window.duration_days} days")
    tof = request.constraints.transfer
    if tof.min_tof_days is None or tof.max_tof_days is None:
        raise QualificationError(
            "build_grid_points: TOF grid needs both transfer.min_tof_days and "
            "transfer.max_tof_days in the request")
    if tof_step > tof.max_tof_days - tof.min_tof_days:
        raise QualificationError(
            f"tof_step_days {tof_step} exceeds TOF range "
            f"{tof.max_tof_days - tof.min_tof_days} days")
    departures = tuple(Epoch(window.start.mjd2000_utc + d)
                       for d in _walk(0.0, window.duration_days, dep_step))
    tofs = _walk(tof.min_tof_days, tof.max_tof_days, tof_step)
    return tuple((epoch, t) for epoch in departures for t in tofs)


def _evaluate(evaluator: Any, request: TransferRequest, departure_epoch: Epoch,
              tof_days: float) -> EvaluatorObservables:
    evaluate = getattr(evaluator, "evaluate", None)
    if callable(evaluate):
        result = evaluate(request, departure_epoch, tof_days)
    elif callable(evaluator):
        result = evaluator(request, departure_epoch, tof_days)
    else:
        raise QualificationError(
            f"evaluator {evaluator!r}: expected an object with "
            ".evaluate(request, departure_epoch, tof_days) or a callable")
    if not isinstance(result, EvaluatorObservables):
        raise QualificationError(
            f"evaluator returned {type(result).__name__}, expected EvaluatorObservables")
    return result


# ---------------------------------------------------------------------------
# search output
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchPoint:
    """One grid point: a candidate plus its assessment, or an arrival
    failure. Exactly one of ``candidate``/``error`` is present."""

    departure_epoch: Epoch
    tof_days: float
    status: str
    candidate: "TransferCandidate | None" = None
    assessment: "CandidateAssessment | None" = None
    error: "str | None" = None

    def __post_init__(self):
        if not isinstance(self.departure_epoch, Epoch):
            raise QualificationError("SearchPoint.departure_epoch must be an Epoch")
        object.__setattr__(self, "tof_days", _pos(self.tof_days, "SearchPoint.tof_days"))
        if self.status not in SEARCH_POINT_STATUSES:
            raise QualificationError(
                f"SearchPoint.status {self.status!r}: expected one of {list(SEARCH_POINT_STATUSES)}")
        if self.status == "arrival_failure":
            if self.candidate is not None or self.assessment is not None \
                    or not isinstance(self.error, str) or not self.error:
                raise QualificationError(
                    f"SearchPoint {self.departure_epoch.mjd2000_utc}/{self.tof_days}: an "
                    "arrival_failure needs an error and no candidate/assessment")
        else:
            if not isinstance(self.candidate, TransferCandidate) \
                    or not isinstance(self.assessment, CandidateAssessment) or self.error is not None:
                raise QualificationError(
                    f"SearchPoint {self.departure_epoch.mjd2000_utc}/{self.tof_days}: a "
                    f"{self.status} point needs a candidate and assessment and no error")
            if self.assessment.candidate_id != self.candidate.candidate_id \
                    or self.assessment.request_id != self.candidate.request_id:
                raise QualificationError(
                    f"SearchPoint {self.candidate.candidate_id}: assessment is for "
                    f"({self.assessment.candidate_id!r}, {self.assessment.request_id!r}), not "
                    f"({self.candidate.candidate_id!r}, {self.candidate.request_id!r})")
            if (self.status == "feasible") != self.assessment.feasible:
                raise QualificationError(
                    f"SearchPoint {self.candidate.candidate_id}: status {self.status!r} disagrees "
                    f"with assessment feasible={self.assessment.feasible}")
            if self.candidate.departure_epoch != self.departure_epoch \
                    or self.candidate.tof_days != self.tof_days:
                raise QualificationError(
                    f"SearchPoint {self.candidate.candidate_id}: candidate does not match "
                    "the grid point")

    def to_document(self) -> dict:
        doc = {
            "departure_epoch_mjd2000_utc": self.departure_epoch.mjd2000_utc,
            "tof_days": self.tof_days,
            "status": self.status,
            "candidate": None if self.candidate is None else self.candidate.to_document(),
            "assessment": None if self.assessment is None else self.assessment.to_document(),
            "error": self.error,
        }
        return doc


@dataclass(frozen=True)
class LaunchWindowSearch:
    """A whole grid run: request id, steps, and every point in grid
    order. Feasible, infeasible and arrival-failure points partition
    the grid -- a search accounts for every point exactly once."""

    request_id: str
    departure_step_days: float
    tof_step_days: float
    points: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "request_id", _id(self.request_id, "LaunchWindowSearch.request_id"))
        object.__setattr__(self, "departure_step_days",
                            _pos(self.departure_step_days, "LaunchWindowSearch.departure_step_days"))
        object.__setattr__(self, "tof_step_days",
                            _pos(self.tof_step_days, "LaunchWindowSearch.tof_step_days"))
        object.__setattr__(self, "points", _tuple_of(self.points, SearchPoint, "LaunchWindowSearch.points"))
        seen_ids: set[str] = set()
        for p in self.points:
            if p.candidate is not None:
                if p.candidate.request_id != self.request_id:
                    raise QualificationError(
                        f"LaunchWindowSearch: point candidate {p.candidate.candidate_id} is for "
                        f"request {p.candidate.request_id!r}, not {self.request_id!r}")
                if p.candidate.candidate_id in seen_ids:
                    raise QualificationError(
                        f"LaunchWindowSearch: duplicate candidate id {p.candidate.candidate_id!r}")
                seen_ids.add(p.candidate.candidate_id)

    @property
    def n_points(self) -> int:
        return len(self.points)

    @property
    def n_feasible(self) -> int:
        return sum(1 for p in self.points if p.status == "feasible")

    @property
    def n_infeasible(self) -> int:
        return sum(1 for p in self.points if p.status == "infeasible")

    @property
    def n_arrival_failures(self) -> int:
        return sum(1 for p in self.points if p.status == "arrival_failure")

    @property
    def feasible_candidates(self) -> tuple:
        return tuple(p.candidate for p in self.points if p.status == "feasible")

    @property
    def best_feasible(self) -> "TransferCandidate | None":
        """Lowest-C3 feasible candidate (ties by candidate_id), or None."""
        feasible = self.feasible_candidates
        if not feasible:
            return None
        return min(feasible, key=lambda c: (c.c3_km2_s2, c.candidate_id))

    @property
    def best_c3(self) -> "float | None":
        best = self.best_feasible
        return None if best is None else best.c3_km2_s2

    def to_document(self) -> dict:
        return {
            "schema_version": QUALIFICATION_SCHEMA_VERSION,
            "artifact_kind": "launch_window_search",
            "request_id": self.request_id,
            "departure_step_days": self.departure_step_days,
            "tof_step_days": self.tof_step_days,
            "points": [p.to_document() for p in self.points],
        }


def search_launch_window(request: TransferRequest, evaluator: Any, *,
                         departure_step_days: float, tof_step_days: float,
                         candidate_id_prefix: str = "grid-") -> LaunchWindowSearch:
    """Search the (departure, TOF) grid of ``request`` with ``evaluator``.

    Evaluator failures become ``arrival_failure`` points; constraint
    failures become ``infeasible`` points. Neither aborts the search.
    Candidate ids are ``<prefix>%04d`` in grid order, deterministic
    for a given grid.
    """
    if not isinstance(request, TransferRequest):
        raise QualificationError(f"search_launch_window: expected a TransferRequest, got {request!r}")
    if not (callable(getattr(evaluator, "evaluate", None)) or callable(evaluator)):
        raise QualificationError(
            f"search_launch_window: evaluator {evaluator!r} must have a callable "
            ".evaluate(request, departure_epoch, tof_days) method or be callable")
    prefix = _nonempty_str(candidate_id_prefix, "candidate_id_prefix")
    if not _ID_RE.match(f"{prefix}0000"):
        raise QualificationError(f"candidate_id_prefix {prefix!r}: expected a lowercase identifier")
    grid = build_grid_points(request, departure_step_days=departure_step_days,
                             tof_step_days=tof_step_days)
    points = []
    for index, (departure_epoch, tof_days) in enumerate(grid):
        try:
            observables = _evaluate(evaluator, request, departure_epoch, tof_days)
            candidate = _make_candidate(request, prefix, index, departure_epoch, tof_days, observables)
        except Exception as exc:  # one bad arrival rejects this point only
            points.append(SearchPoint(departure_epoch=departure_epoch, tof_days=tof_days,
                                      status="arrival_failure",
                                      error=f"{type(exc).__name__}: {exc}"))
            continue
        assessment = assess_candidate(candidate, request)
        points.append(SearchPoint(departure_epoch=departure_epoch, tof_days=tof_days,
                                  status="feasible" if assessment.feasible else "infeasible",
                                  candidate=candidate, assessment=assessment))
    return LaunchWindowSearch(request_id=request.request_id,
                              departure_step_days=_pos(departure_step_days, "departure_step_days"),
                              tof_step_days=_pos(tof_step_days, "tof_step_days"),
                              points=tuple(points))


def _make_candidate(request: TransferRequest, prefix: str, index: int,
                    departure_epoch: Epoch, tof_days: float,
                    observables: EvaluatorObservables) -> TransferCandidate:
    from orbitopt.astro.transfer import Provenance
    return TransferCandidate(
        candidate_id=f"{prefix}{index:04d}", request_id=request.request_id,
        departure_epoch=departure_epoch, tof_days=tof_days,
        departure_vinf_km_s=observables.departure_vinf_km_s,
        arrival_vinf_km_s=observables.arrival_vinf_km_s,
        delta_v_km_s=observables.delta_v_km_s,
        arrival_periapsis_km=observables.arrival_periapsis_km,
        departure_dla_deg=observables.departure_dla_deg,
        provenance=Provenance("orbitopt.astro.qualification"))


# ---------------------------------------------------------------------------
# independent reference: recomputed from the contract definitions only
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReferenceObservables:
    """Derived quantities recomputed from raw candidate fields, by
    plain MJD arithmetic -- no use of ``TransferCandidate`` properties."""

    c3_km2_s2: float
    arrival_mjd2000_utc: float
    arrival_epoch: Epoch
    periapsis_altitude_km: float


def reference_observables(candidate: TransferCandidate,
                          request: TransferRequest) -> ReferenceObservables:
    """Recompute C3, arrival epoch and periapsis altitude from the
    candidate's raw fields and the destination's cited radius."""
    if not isinstance(candidate, TransferCandidate) or not isinstance(request, TransferRequest):
        raise QualificationError("reference_observables: expected a TransferCandidate and a TransferRequest")
    if candidate.request_id != request.request_id:
        raise QualificationError(
            f"reference_observables: candidate {candidate.candidate_id} is for request "
            f"{candidate.request_id!r}, not {request.request_id!r}")
    arrival_mjd = candidate.departure_epoch.mjd2000_utc + candidate.tof_days
    return ReferenceObservables(
        c3_km2_s2=candidate.departure_vinf_km_s * candidate.departure_vinf_km_s,
        arrival_mjd2000_utc=arrival_mjd,
        arrival_epoch=Epoch(arrival_mjd),
        periapsis_altitude_km=candidate.arrival_periapsis_km - request.destination_body.radius_km)


@dataclass(frozen=True)
class ReferenceViolation:
    """One constraint failure, as the reference sees it."""

    constraint: str
    limit: float
    actual: float

    def __post_init__(self):
        _nonempty_str(self.constraint, "ReferenceViolation.constraint")
        object.__setattr__(self, "limit", _finite(self.limit, "ReferenceViolation.limit"))
        object.__setattr__(self, "actual", _finite(self.actual, "ReferenceViolation.actual"))

    def to_document(self) -> dict:
        return {"constraint": self.constraint, "limit": self.limit, "actual": self.actual}


@dataclass(frozen=True)
class ReferenceAssessment:
    """The reference assessment: feasible iff no violations."""

    candidate_id: str
    request_id: str
    violations: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "candidate_id", _id(self.candidate_id, "ReferenceAssessment.candidate_id"))
        object.__setattr__(self, "request_id", _id(self.request_id, "ReferenceAssessment.request_id"))
        object.__setattr__(self, "violations",
                            _tuple_of(self.violations, ReferenceViolation, "ReferenceAssessment.violations"))

    @property
    def feasible(self) -> bool:
        return not self.violations

    def to_document(self) -> dict:
        return {"candidate_id": self.candidate_id, "request_id": self.request_id,
                "feasible": self.feasible,
                "violations": [v.to_document() for v in self.violations]}


def reference_assessment(candidate: TransferCandidate,
                         request: TransferRequest) -> ReferenceAssessment:
    """Re-implement :func:`assess_candidate` from the contract text.

    Windows inclusive at both ends; upper bounds binding only when
    strictly exceeded (``actual == limit`` passes); TOF bounds likewise
    (below min fails, above max fails). Does not call
    ``assess_candidate`` or any derived candidate property, so agreement
    between the two is evidence, not construction.
    """
    if not isinstance(candidate, TransferCandidate) or not isinstance(request, TransferRequest):
        raise QualificationError("reference_assessment: expected a TransferCandidate and a TransferRequest")
    if candidate.request_id != request.request_id:
        raise QualificationError(
            f"reference_assessment: candidate {candidate.candidate_id} is for request "
            f"{candidate.request_id!r}, not {request.request_id!r}")
    violations: list = []
    dep_w, arr_w = request.departure_window, request.arrival_window
    dc, ac, tc = request.constraints.departure, request.constraints.arrival, request.constraints.transfer
    dep_mjd = candidate.departure_epoch.mjd2000_utc
    arr_mjd = dep_mjd + candidate.tof_days
    if dep_mjd < dep_w.start.mjd2000_utc or dep_mjd > dep_w.end.mjd2000_utc:
        dep_limit = dep_w.start.mjd2000_utc if dep_mjd < dep_w.start.mjd2000_utc else dep_w.end.mjd2000_utc
        violations.append(ReferenceViolation("departure_window", dep_limit, dep_mjd))
    c3 = candidate.departure_vinf_km_s * candidate.departure_vinf_km_s
    if dc.max_c3_km2_s2 is not None and c3 > dc.max_c3_km2_s2:
        violations.append(ReferenceViolation("departure.max_c3_km2_s2", dc.max_c3_km2_s2, c3))
    if dc.max_vinf_km_s is not None and candidate.departure_vinf_km_s > dc.max_vinf_km_s:
        violations.append(ReferenceViolation("departure.max_vinf_km_s", dc.max_vinf_km_s,
                                             candidate.departure_vinf_km_s))
    if dc.max_dla_deg is not None:
        if candidate.departure_dla_deg is None:
            raise QualificationError(
                f"reference_assessment: request binds departure.max_dla_deg={dc.max_dla_deg} deg "
                f"but candidate {candidate.candidate_id} omits departure_dla_deg")
        if abs(candidate.departure_dla_deg) > dc.max_dla_deg:
            violations.append(ReferenceViolation("departure.max_dla_deg", dc.max_dla_deg,
                                                 abs(candidate.departure_dla_deg)))
    if tc.max_inclination_deg is not None:
        raise QualificationError(
            f"reference_assessment: request binds transfer.max_inclination_deg={tc.max_inclination_deg} deg "
            "but v1.0 TransferCandidate carries no transfer inclination to assess it")
    if tc.min_tof_days is not None and candidate.tof_days < tc.min_tof_days:
        violations.append(ReferenceViolation("transfer.min_tof_days", tc.min_tof_days, candidate.tof_days))
    if tc.max_tof_days is not None and candidate.tof_days > tc.max_tof_days:
        violations.append(ReferenceViolation("transfer.max_tof_days", tc.max_tof_days, candidate.tof_days))
    if tc.max_delta_v_km_s is not None and candidate.delta_v_km_s > tc.max_delta_v_km_s:
        violations.append(ReferenceViolation("transfer.max_delta_v_km_s", tc.max_delta_v_km_s,
                                             candidate.delta_v_km_s))
    if arr_mjd < arr_w.start.mjd2000_utc or arr_mjd > arr_w.end.mjd2000_utc:
        arr_limit = arr_w.start.mjd2000_utc if arr_mjd < arr_w.start.mjd2000_utc else arr_w.end.mjd2000_utc
        violations.append(ReferenceViolation("arrival_window", arr_limit, arr_mjd))
    if ac.max_vinf_km_s is not None and candidate.arrival_vinf_km_s > ac.max_vinf_km_s:
        violations.append(ReferenceViolation("arrival.max_vinf_km_s", ac.max_vinf_km_s,
                                             candidate.arrival_vinf_km_s))
    if ac.min_periapsis_altitude_km is not None:
        altitude = candidate.arrival_periapsis_km - request.destination_body.radius_km
        if altitude < ac.min_periapsis_altitude_km:
            violations.append(ReferenceViolation("arrival.min_periapsis_altitude_km",
                                                 ac.min_periapsis_altitude_km, altitude))
    return ReferenceAssessment(candidate.candidate_id, request.request_id, tuple(violations))


# ---------------------------------------------------------------------------
# frozen-observable and assessment comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservableMismatch:
    """One frozen observable that disagrees with the reference."""

    name: str
    frozen: float
    reference: float
    unit: str

    def __post_init__(self):
        object.__setattr__(self, "name", _nonempty_str(self.name, "ObservableMismatch.name"))
        object.__setattr__(self, "frozen", _finite(self.frozen, "ObservableMismatch.frozen"))
        object.__setattr__(self, "reference", _finite(self.reference, "ObservableMismatch.reference"))
        object.__setattr__(self, "unit", _nonempty_str(self.unit, "ObservableMismatch.unit"))

    def to_document(self) -> dict:
        return {"name": self.name, "frozen": self.frozen,
                "reference": self.reference, "unit": self.unit}


def compare_frozen_observables(candidate: TransferCandidate, request: TransferRequest,
                               *, rtol: float = QUALIFICATION_RTOL,
                               atol: float = QUALIFICATION_ATOL) -> tuple:
    """Compare a candidate's frozen observables and derived properties
    against the independent reference.

    Every entry of ``candidate.observables`` is checked against the
    reference value for its name (the derived ``departure_c3_km2_s2``
    from ``v_inf**2``; the rest are the raw fields the observable
    reports), and the candidate's derived ``c3_km2_s2`` /
    ``arrival_epoch`` properties are checked against the reference
    recomputation. Returns the mismatches (empty = agreement).
    """
    rtol = _nonneg(rtol, "rtol")
    atol = _nonneg(atol, "atol")
    ref = reference_observables(candidate, request)
    by_name = {
        "departure_vinf_km_s": candidate.departure_vinf_km_s,
        "departure_c3_km2_s2": ref.c3_km2_s2,
        "departure_dla_deg": candidate.departure_dla_deg,
        "time_of_flight_days": candidate.tof_days,
        "delta_v_km_s": candidate.delta_v_km_s,
        "arrival_vinf_km_s": candidate.arrival_vinf_km_s,
        "arrival_periapsis_km": candidate.arrival_periapsis_km,
    }
    mismatches = []
    for observable in candidate.observables:
        expected = by_name.get(observable.name)
        if expected is None:
            raise QualificationError(
                f"compare_frozen_observables: observable {observable.name!r} has no reference "
                "value on the candidate")
        if not math.isclose(observable.value, expected, rel_tol=rtol, abs_tol=atol):
            mismatches.append(ObservableMismatch(observable.name, observable.value,
                                                 expected, observable.unit))
    if not math.isclose(candidate.c3_km2_s2, ref.c3_km2_s2, rel_tol=rtol, abs_tol=atol):
        mismatches.append(ObservableMismatch("c3_km2_s2", candidate.c3_km2_s2,
                                             ref.c3_km2_s2, "km^2/s^2"))
    if not math.isclose(candidate.arrival_epoch.mjd2000_utc, ref.arrival_mjd2000_utc,
                        rel_tol=rtol, abs_tol=atol):
        mismatches.append(ObservableMismatch("arrival_epoch_mjd2000_utc",
                                             candidate.arrival_epoch.mjd2000_utc,
                                             ref.arrival_mjd2000_utc, "d"))
    return tuple(mismatches)


def compare_assessments(candidate: TransferCandidate,
                        request: TransferRequest) -> bool:
    """True iff ``assess_candidate`` and the independent reference
    agree: same feasibility and the same violation set (constraint,
    limit, actual -- numbers compared exactly, as both derive them
    from the same inputs)."""
    production = assess_candidate(candidate, request)
    reference = reference_assessment(candidate, request)
    if production.feasible != reference.feasible:
        return False
    prod = {(v.constraint, v.limit, v.actual) for v in production.violations}
    ref = {(v.constraint, v.limit, v.actual) for v in reference.violations}
    return prod == ref


@dataclass(frozen=True)
class ObservableCheck:
    """Frozen-observable comparison for one candidate."""

    candidate_id: str
    passed: bool
    mismatches: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "candidate_id", _id(self.candidate_id, "ObservableCheck.candidate_id"))
        object.__setattr__(self, "passed", _bool(self.passed, "ObservableCheck.passed"))
        object.__setattr__(self, "mismatches",
                            _tuple_of(self.mismatches, ObservableMismatch, "ObservableCheck.mismatches"))
        if self.passed != (not self.mismatches):
            raise QualificationError(
                f"ObservableCheck {self.candidate_id}: passed={self.passed} disagrees with "
                f"{len(self.mismatches)} mismatch(es)")

    def to_document(self) -> dict:
        return {"candidate_id": self.candidate_id, "passed": self.passed,
                "mismatches": [m.to_document() for m in self.mismatches]}


@dataclass(frozen=True)
class AssessmentCheck:
    """Assessment agreement (production vs independent reference) for
    one candidate."""

    candidate_id: str
    agreed: bool
    production_violations: tuple = ()
    reference_violations: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "candidate_id", _id(self.candidate_id, "AssessmentCheck.candidate_id"))
        object.__setattr__(self, "agreed", _bool(self.agreed, "AssessmentCheck.agreed"))
        object.__setattr__(self, "production_violations",
                            _tuple_of(self.production_violations, ConstraintViolation,
                                      "AssessmentCheck.production_violations"))
        object.__setattr__(self, "reference_violations",
                            _tuple_of(self.reference_violations, ReferenceViolation,
                                      "AssessmentCheck.reference_violations"))
        prod_set = {(v.constraint, v.limit, v.actual) for v in self.production_violations}
        ref_set = {(v.constraint, v.limit, v.actual) for v in self.reference_violations}
        if self.agreed != (prod_set == ref_set):
            raise QualificationError(
                f"AssessmentCheck {self.candidate_id}: agreed={self.agreed} disagrees with "
                "production/reference violation sets")

    def to_document(self) -> dict:
        return {"candidate_id": self.candidate_id, "agreed": self.agreed,
                "production_violations": [v.to_document() for v in self.production_violations],
                "reference_violations": [v.to_document() for v in self.reference_violations]}


# ---------------------------------------------------------------------------
# grid-resolution qualification
# ---------------------------------------------------------------------------


def _divides(coarse: float, fine: float, where: str) -> None:
    coarse_v = _pos(coarse, f"{where} (coarse)")
    fine_v = _pos(fine, f"{where} (fine)")
    ratio = coarse_v / fine_v
    if not math.isclose(ratio, round(ratio), rel_tol=1e-9, abs_tol=1e-12) or ratio < 1:
        raise QualificationError(
            f"{where}: fine step {fine_v} must divide coarse step {coarse_v} (ratio {ratio})")


def _points_subset(coarse: LaunchWindowSearch, fine: LaunchWindowSearch) -> bool:
    """True iff every coarse (departure, tof) point matches a fine point within
    floating-point rounding tolerance (handles non-dyadic step sizes like 19/3 vs 19/9)."""
    tol = 1e-9
    buckets: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for p in fine.points:
        dep, tof = p.departure_epoch.mjd2000_utc, p.tof_days
        key = (round(dep / tol), round(tof / tol))
        buckets.setdefault(key, []).append((dep, tof))
    for p in coarse.points:
        dep, tof = p.departure_epoch.mjd2000_utc, p.tof_days
        bx, by = round(dep / tol), round(tof / tol)
        found = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for fd, ft in buckets.get((bx + dx, by + dy), ()):
                    if math.isclose(dep, fd, rel_tol=1e-12, abs_tol=QUALIFICATION_ATOL) \
                            and math.isclose(tof, ft, rel_tol=1e-12, abs_tol=QUALIFICATION_ATOL):
                        found = True
                        break
                if found:
                    break
            if found:
                break
        if not found:
            return False
    return True


def _grid_resolution_flags(coarse: LaunchWindowSearch, fine: LaunchWindowSearch) -> tuple[bool, bool, bool]:
    subset = _points_subset(coarse, fine)
    monotonic = fine.n_feasible >= coarse.n_feasible
    if coarse.best_c3 is None:
        nonworsening = True
    elif fine.best_c3 is None:
        nonworsening = False
    else:
        nonworsening = fine.best_c3 <= coarse.best_c3 + QUALIFICATION_ATOL
    return subset, monotonic, nonworsening


@dataclass(frozen=True)
class GridResolutionReport:
    """Coarse-vs-fine search comparison. ``passed`` is derived, not
    stored independently: coarse points subset of fine, feasible
    count non-decreasing, and best C3 non-worsening."""

    request_id: str
    coarse: LaunchWindowSearch
    fine: LaunchWindowSearch
    coarse_points_subset_of_fine: bool
    feasible_count_monotonic: bool
    best_cost_nonworsening: bool

    def __post_init__(self):
        object.__setattr__(self, "request_id", _id(self.request_id, "GridResolutionReport.request_id"))
        if not isinstance(self.coarse, LaunchWindowSearch) or not isinstance(self.fine, LaunchWindowSearch):
            raise QualificationError("GridResolutionReport: coarse/fine must be LaunchWindowSearch")
        if self.coarse.request_id != self.request_id or self.fine.request_id != self.request_id:
            raise QualificationError("GridResolutionReport: coarse/fine request_id must match")
        for name in ("coarse_points_subset_of_fine", "feasible_count_monotonic", "best_cost_nonworsening"):
            object.__setattr__(self, name, _bool(getattr(self, name), f"GridResolutionReport.{name}"))
        exp_subset, exp_monotonic, exp_nonworsening = _grid_resolution_flags(self.coarse, self.fine)
        if self.coarse_points_subset_of_fine != exp_subset:
            raise QualificationError(
                f"GridResolutionReport: coarse_points_subset_of_fine={self.coarse_points_subset_of_fine} "
                f"disagrees with recomputed {exp_subset}")
        if self.feasible_count_monotonic != exp_monotonic:
            raise QualificationError(
                f"GridResolutionReport: feasible_count_monotonic={self.feasible_count_monotonic} "
                f"disagrees with recomputed {exp_monotonic}")
        if self.best_cost_nonworsening != exp_nonworsening:
            raise QualificationError(
                f"GridResolutionReport: best_cost_nonworsening={self.best_cost_nonworsening} "
                f"disagrees with recomputed {exp_nonworsening}")

    @property
    def passed(self) -> bool:
        return (self.coarse_points_subset_of_fine and self.feasible_count_monotonic
                and self.best_cost_nonworsening)

    @property
    def best_cost_improvement(self) -> "float | None":
        """Coarse best C3 minus fine best C3 (>= 0 when passing and
        both grids have a feasible point), else None."""
        if self.coarse.best_c3 is None or self.fine.best_c3 is None:
            return None
        return self.coarse.best_c3 - self.fine.best_c3

    def to_document(self) -> dict:
        return {
            "schema_version": QUALIFICATION_SCHEMA_VERSION,
            "artifact_kind": "grid_resolution_report",
            "request_id": self.request_id,
            "coarse": self.coarse.to_document(),
            "fine": self.fine.to_document(),
            "coarse_points_subset_of_fine": self.coarse_points_subset_of_fine,
            "feasible_count_monotonic": self.feasible_count_monotonic,
            "best_cost_nonworsening": self.best_cost_nonworsening,
            "passed": self.passed,
        }


def qualify_grid_resolution(request: TransferRequest, evaluator: Any, *,
                            coarse_departure_step_days: float, coarse_tof_step_days: float,
                            fine_departure_step_days: float,
                            fine_tof_step_days: float) -> GridResolutionReport:
    """Run the search at coarse and fine resolutions and compare.

    The fine steps must divide the coarse steps, so every coarse grid
    point is also a fine grid point and the three checks are
    meaningful rather than comparing different searches.
    """
    _divides(coarse_departure_step_days, fine_departure_step_days, "departure step")
    _divides(coarse_tof_step_days, fine_tof_step_days, "tof step")
    coarse = search_launch_window(request, evaluator,
                                  departure_step_days=coarse_departure_step_days,
                                  tof_step_days=coarse_tof_step_days)
    fine = search_launch_window(request, evaluator,
                                departure_step_days=fine_departure_step_days,
                                tof_step_days=fine_tof_step_days)
    subset, monotonic, nonworsening = _grid_resolution_flags(coarse, fine)
    return GridResolutionReport(
        request_id=request.request_id, coarse=coarse, fine=fine,
        coarse_points_subset_of_fine=subset,
        feasible_count_monotonic=monotonic,
        best_cost_nonworsening=nonworsening)


# ---------------------------------------------------------------------------
# aggregate qualification report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QualificationReport:
    """Grid-resolution comparison plus frozen-observable and
    assessment checks on the fine grid. ``passed`` requires all of
    them; it does not require any feasible point -- an infeasible
    window that is consistently infeasible at both resolutions
    qualifies."""

    request_id: str
    grid_resolution: GridResolutionReport
    observable_checks: tuple = ()
    assessment_checks: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "request_id", _id(self.request_id, "QualificationReport.request_id"))
        if not isinstance(self.grid_resolution, GridResolutionReport):
            raise QualificationError("QualificationReport.grid_resolution must be a GridResolutionReport")
        if self.grid_resolution.request_id != self.request_id:
            raise QualificationError("QualificationReport: grid_resolution request_id must match")
        object.__setattr__(self, "observable_checks",
                            _tuple_of(self.observable_checks, ObservableCheck, "QualificationReport.observable_checks"))
        object.__setattr__(self, "assessment_checks",
                            _tuple_of(self.assessment_checks, AssessmentCheck, "QualificationReport.assessment_checks"))
        fine_ids = [p.candidate.candidate_id for p in self.grid_resolution.fine.points
                    if p.candidate is not None]
        obs_ids = [c.candidate_id for c in self.observable_checks]
        ass_ids = [c.candidate_id for c in self.assessment_checks]
        if obs_ids != fine_ids:
            raise QualificationError(
                f"QualificationReport: observable_checks ids {obs_ids} do not match fine-grid "
                f"candidates {fine_ids}")
        if ass_ids != fine_ids:
            raise QualificationError(
                f"QualificationReport: assessment_checks ids {ass_ids} do not match fine-grid "
                f"candidates {fine_ids}")

    @property
    def passed(self) -> bool:
        return (self.grid_resolution.passed
                and all(c.passed for c in self.observable_checks)
                and all(c.agreed for c in self.assessment_checks))

    def to_document(self) -> dict:
        return {
            "schema_version": QUALIFICATION_SCHEMA_VERSION,
            "artifact_kind": "qualification_report",
            "request_id": self.request_id,
            "grid_resolution": self.grid_resolution.to_document(),
            "observable_checks": [c.to_document() for c in self.observable_checks],
            "assessment_checks": [c.to_document() for c in self.assessment_checks],
            "passed": self.passed,
        }


def qualify_launch_window(request: TransferRequest, evaluator: Any, *,
                          coarse_departure_step_days: float, coarse_tof_step_days: float,
                          fine_departure_step_days: float, fine_tof_step_days: float,
                          rtol: float = QUALIFICATION_RTOL,
                          atol: float = QUALIFICATION_ATOL) -> QualificationReport:
    """Qualify the launch-window search for ``request``.

    Runs :func:`qualify_grid_resolution`, then compares frozen
    observables and assessments against the independent reference for
    every fine-grid point that produced a candidate. Arrival-failure
    points have no candidate to compare and are accounted for in the
    search itself, not here.
    """
    grid_resolution = qualify_grid_resolution(
        request, evaluator,
        coarse_departure_step_days=coarse_departure_step_days,
        coarse_tof_step_days=coarse_tof_step_days,
        fine_departure_step_days=fine_departure_step_days,
        fine_tof_step_days=fine_tof_step_days)
    observable_checks = []
    assessment_checks = []
    for point in grid_resolution.fine.points:
        if point.candidate is None:
            continue
        mismatches = compare_frozen_observables(point.candidate, request, rtol=rtol, atol=atol)
        observable_checks.append(ObservableCheck(candidate_id=point.candidate.candidate_id,
                                                 passed=not mismatches,
                                                 mismatches=mismatches))
        production = point.assessment
        reference = reference_assessment(point.candidate, request)
        assessment_checks.append(AssessmentCheck(
            candidate_id=point.candidate.candidate_id,
            agreed=compare_assessments(point.candidate, request),
            production_violations=production.violations,
            reference_violations=reference.violations))
    return QualificationReport(request_id=request.request_id,
                               grid_resolution=grid_resolution,
                               observable_checks=tuple(observable_checks),
                               assessment_checks=tuple(assessment_checks))


# ---------------------------------------------------------------------------
# report parsing (schema first, then the algebra the schema cannot state)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _bundle() -> dict:
    traversable = resources.files("orbitopt").joinpath("schemas", QUALIFICATION_SCHEMA_FILE)
    try:
        text = traversable.read_text(encoding="utf-8")
    except FileNotFoundError as exc:  # pragma: no cover -- packaging bug
        raise QualificationError(
            f"No packaged schema orbitopt/schemas/{QUALIFICATION_SCHEMA_FILE}") from exc
    return json.loads(text)


def _assessment_from_document(doc: Any, where: str) -> CandidateAssessment:
    if not isinstance(doc, Mapping):
        raise QualificationError(f"{where}: expected a mapping, got {type(doc).__name__}")
    violations = []
    for i, v in enumerate(doc.get("violations", [])):
        if not isinstance(v, Mapping):
            raise QualificationError(f"{where}.violations[{i}]: expected a mapping")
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
        raise QualificationError(
            f"{where}: stored feasible={doc.get('feasible')!r} disagrees with "
            f"{len(assessment.violations)} violation(s)")
    return assessment


def _search_point_from_document(doc: Any, where: str) -> SearchPoint:
    if not isinstance(doc, Mapping):
        raise QualificationError(f"{where}: expected a mapping, got {type(doc).__name__}")
    try:
        candidate = None if doc.get("candidate") is None else TransferCandidate.from_document(doc["candidate"])
        assessment = None if doc.get("assessment") is None else _assessment_from_document(
            doc["assessment"], f"{where}.assessment")
    except TransferContractError as exc:
        raise QualificationError(f"{where}: {exc}") from exc
    return SearchPoint(
        departure_epoch=Epoch(_finite(doc.get("departure_epoch_mjd2000_utc"),
                                      f"{where}.departure_epoch_mjd2000_utc")),
        tof_days=_finite(doc.get("tof_days"), f"{where}.tof_days"),
        status=_nonempty_str(doc.get("status"), f"{where}.status"),
        candidate=candidate, assessment=assessment, error=doc.get("error"))


def _search_from_document(doc: Any, where: str) -> LaunchWindowSearch:
    if not isinstance(doc, Mapping):
        raise QualificationError(f"{where}: expected a mapping, got {type(doc).__name__}")
    if doc.get("schema_version") != QUALIFICATION_SCHEMA_VERSION:
        raise QualificationError(f"{where}: no launch_window_search schema for version "
                                 f"{doc.get('schema_version')!r} (this orbitopt implements "
                                 f"{QUALIFICATION_SCHEMA_VERSION!r})")
    if doc.get("artifact_kind") != "launch_window_search":
        raise QualificationError(f"{where}: artifact_kind {doc.get('artifact_kind')!r}, "
                                 "expected 'launch_window_search'")
    bundle = _bundle()
    try:
        jsonschema.validate(instance=dict(doc), schema={
            "$schema": bundle["$schema"], "$id": bundle["$id"],
            "$defs": bundle["$defs"], "$ref": "#/$defs/launch_window_search"})
    except jsonschema.ValidationError as exc:
        raise QualificationError(
            f"{where} violates {QUALIFICATION_SCHEMA_FILE}: {exc.message}") from exc
    return LaunchWindowSearch(
        request_id=_id(doc.get("request_id"), f"{where}.request_id"),
        departure_step_days=_finite(doc.get("departure_step_days"), f"{where}.departure_step_days"),
        tof_step_days=_finite(doc.get("tof_step_days"), f"{where}.tof_step_days"),
        points=tuple(_search_point_from_document(p, f"{where}.points[{i}]")
                     for i, p in enumerate(doc.get("points", []))))


def launch_window_search_from_document(doc: Any) -> LaunchWindowSearch:
    """Parse/validate a launch-window search document: schema first,
    then the point algebra enforced by the dataclass constructors."""
    return _search_from_document(doc, "launch_window_search")


def _grid_resolution_from_document(doc: Any, where: str) -> GridResolutionReport:
    if not isinstance(doc, Mapping):
        raise QualificationError(f"{where}: expected a mapping, got {type(doc).__name__}")
    if doc.get("schema_version") != QUALIFICATION_SCHEMA_VERSION \
            or doc.get("artifact_kind") != "grid_resolution_report":
        raise QualificationError(f"{where}: expected a grid_resolution_report v"
                                 f"{QUALIFICATION_SCHEMA_VERSION}")
    bundle = _bundle()
    try:
        jsonschema.validate(instance=dict(doc), schema={
            "$schema": bundle["$schema"], "$id": bundle["$id"],
            "$defs": bundle["$defs"], "$ref": "#/$defs/grid_resolution_report"})
    except jsonschema.ValidationError as exc:
        raise QualificationError(
            f"{where} violates {QUALIFICATION_SCHEMA_FILE}: {exc.message}") from exc
    report = GridResolutionReport(
        request_id=_id(doc.get("request_id"), f"{where}.request_id"),
        coarse=_search_from_document(doc["coarse"], f"{where}.coarse"),
        fine=_search_from_document(doc["fine"], f"{where}.fine"),
        coarse_points_subset_of_fine=_bool(doc.get("coarse_points_subset_of_fine"),
                                           f"{where}.coarse_points_subset_of_fine"),
        feasible_count_monotonic=_bool(doc.get("feasible_count_monotonic"),
                                       f"{where}.feasible_count_monotonic"),
        best_cost_nonworsening=_bool(doc.get("best_cost_nonworsening"),
                                     f"{where}.best_cost_nonworsening"))
    if report.passed != doc.get("passed"):
        raise QualificationError(f"{where}: stored passed={doc.get('passed')!r} disagrees with "
                                 f"recomputed passed={report.passed}")
    return report


def qualification_report_from_document(doc: Any) -> QualificationReport:
    """Parse/validate a qualification report: schema first, then the
    typed algebra (checks against the fine grid, ``passed`` recomputed)."""
    if not isinstance(doc, Mapping):
        raise QualificationError(f"qualification_report document must be a mapping, got {type(doc).__name__}")
    if doc.get("schema_version") != QUALIFICATION_SCHEMA_VERSION:
        raise QualificationError(
            f"no qualification_report schema for version {doc.get('schema_version')!r} (this "
            f"orbitopt implements {QUALIFICATION_SCHEMA_VERSION!r})")
    if doc.get("artifact_kind") != "qualification_report":
        raise QualificationError(
            f"qualification_report document has artifact_kind {doc.get('artifact_kind')!r}, "
            "expected 'qualification_report'")
    bundle = _bundle()
    try:
        jsonschema.validate(instance=dict(doc), schema={
            "$schema": bundle["$schema"], "$id": bundle["$id"],
            "$defs": bundle["$defs"], "$ref": "#/$defs/qualification_report"})
    except jsonschema.ValidationError as exc:
        raise QualificationError(
            f"qualification_report document violates {QUALIFICATION_SCHEMA_FILE}: {exc.message}") from exc
    try:
        observable_checks = tuple(
            ObservableCheck(
                candidate_id=_id(c.get("candidate_id"), f"observable_checks[{i}].candidate_id"),
                passed=_bool(c.get("passed"), f"observable_checks[{i}].passed"),
                mismatches=tuple(ObservableMismatch(
                    name=_nonempty_str(m.get("name"), f"observable_checks[{i}].mismatches[{j}].name"),
                    frozen=_finite(m.get("frozen"), f"observable_checks[{i}].mismatches[{j}].frozen"),
                    reference=_finite(m.get("reference"),
                                       f"observable_checks[{i}].mismatches[{j}].reference"),
                    unit=_nonempty_str(m.get("unit"), f"observable_checks[{i}].mismatches[{j}].unit"))
                    for j, m in enumerate(c.get("mismatches", []))))
            for i, c in enumerate(doc.get("observable_checks", [])))
        assessment_checks = tuple(
            AssessmentCheck(
                candidate_id=_id(c.get("candidate_id"), f"assessment_checks[{i}].candidate_id"),
                agreed=_bool(c.get("agreed"), f"assessment_checks[{i}].agreed"),
                production_violations=tuple(
                    ConstraintViolation(
                        constraint=_nonempty_str(v.get("constraint"),
                                                 f"assessment_checks[{i}].production_violations[{j}].constraint"),
                        limit=_finite(v.get("limit"),
                                      f"assessment_checks[{i}].production_violations[{j}].limit"),
                        actual=_finite(v.get("actual"),
                                       f"assessment_checks[{i}].production_violations[{j}].actual"),
                        detail=str(v.get("detail", "")))
                    for j, v in enumerate(c.get("production_violations", []))),
                reference_violations=tuple(
                    ReferenceViolation(
                        constraint=_nonempty_str(v.get("constraint"),
                                                 f"assessment_checks[{i}].reference_violations[{j}].constraint"),
                        limit=_finite(v.get("limit"),
                                      f"assessment_checks[{i}].reference_violations[{j}].limit"),
                        actual=_finite(v.get("actual"),
                                       f"assessment_checks[{i}].reference_violations[{j}].actual"))
                    for j, v in enumerate(c.get("reference_violations", []))))
            for i, c in enumerate(doc.get("assessment_checks", [])))
        report = QualificationReport(
            request_id=_id(doc.get("request_id"), "qualification_report.request_id"),
            grid_resolution=_grid_resolution_from_document(doc["grid_resolution"],
                                                           "qualification_report.grid_resolution"),
            observable_checks=observable_checks,
            assessment_checks=assessment_checks)
    except TransferContractError as exc:
        raise QualificationError(f"qualification_report: {exc}") from exc
    if report.passed != doc.get("passed"):
        raise QualificationError(f"qualification_report: stored passed={doc.get('passed')!r} "
                                 f"disagrees with recomputed passed={report.passed}")
    return report


__all__ = [
    "QUALIFICATION_ATOL", "QUALIFICATION_RTOL", "QUALIFICATION_SCHEMA_FILE", "QUALIFICATION_SCHEMA_VERSION",
    "SEARCH_POINT_STATUSES",
    "AssessmentCheck", "EvaluatorObservables", "GridResolutionReport", "LaunchWindowSearch",
    "ObservableCheck", "ObservableEvaluator", "ObservableMismatch", "QualificationError",
    "QualificationReport", "ReferenceAssessment", "ReferenceObservables", "ReferenceViolation",
    "SearchPoint",
    "build_grid_points", "compare_assessments", "compare_frozen_observables",
    "launch_window_search_from_document", "qualify_grid_resolution", "qualify_launch_window",
    "qualification_report_from_document", "reference_assessment", "reference_observables",
    "search_launch_window",
]
