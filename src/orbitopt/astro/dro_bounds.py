"""Independent DRO bounds (R02-05, task #620), on top of the R02-03 catalog.

R02-03 verified one published DRO against the in-house corrector. This
module verifies *candidates* -- in-house states presented as distant
retrograde orbits -- independently of the machinery that produced them:
the right-hand side and Jacobi constant are
:mod:`orbitopt.astro.external_cr3bp`'s, written separately from
:mod:`orbitopt.astro.cr3bp`, and no corrector, STM or family builder is
consulted. A candidate is judged against criteria frozen in
:data:`DRO_BOUNDS` below, before any candidate is run:

* **Independent checks** (refutation only): the candidate must close over
  one period under the independent propagation, be planar at its crossing,
  keep its Jacobi constant under the independent formula, be symmetric at
  half period, and stay inside the DRO physical bounds -- the Moon-centred
  annulus ``0.18..0.85`` DU and Earth-centred range ``0.08..2.2`` DU with
  ``|winding| == 1`` about the Moon, the filter :func:`build_dro` already
  uses to tell a DRO from an Earth satellite orbit. A candidate that fails
  one is ``fail``: the independent evidence refutes the DRO claim.
* **External anchor** (confirmation only): the candidate's period and
  Jacobi constant must match the pinned JPL DRO entry
  (:func:`load_jpl_catalog`, mass ratio and Jacobi convention offset as in
  R02-03) within the frozen ``TOLERANCES``. Only then is the verdict
  ``pass``.

Everything else is ``inconclusive`` -- never a pass by default. In
particular, a candidate that passes every independent check but has no
anchor counterpart (a different family member, a different mass ratio, a
missing reported Jacobi constant) is ``inconclusive``: the independent
checks confirm a DRO-shaped periodic orbit, not an externally verified
one. An incomplete independent propagation is likewise ``inconclusive``,
not a refutation.

    from orbitopt.astro.dro_bounds import DroCandidate, verify_dro_candidate
    result = verify_dro_candidate(DroCandidate(state=..., period_tu=...,
                                               jacobi_c=..., mu=...))
    result.status   # "pass" | "fail" | "inconclusive"
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from orbitopt.astro.external_cr3bp import (
    TOLERANCES,
    independent_jacobi,
    independent_rhs,
    load_jpl_catalog,
)

#: Verdicts this module ever returns. ``pass`` is the only verdict that
#: confirms a candidate, and it requires both legs below.
STATUSES = ("pass", "fail", "inconclusive")


class DroBoundsError(ValueError):
    """A candidate or bound is malformed: non-finite state, bad period."""


@dataclass(frozen=True)
class DroBounds:
    """Frozen DRO acceptance criteria, stated before any candidate is run.

    The propagation and agreement gates reuse R02-03's ``TOLERANCES`` so a
    candidate is held to the same notch as the catalog comparison. The
    physical bounds are :func:`build_dro`'s own DRO filter, restated here
    as the independent definition of a DRO-shaped orbit.
    """

    independent_closure: float = TOLERANCES.independent_closure
    half_period_residual: float = TOLERANCES.independent_closure
    jacobi: float = TOLERANCES.jacobi
    nonfree: float = TOLERANCES.nonfree
    period: float = TOLERANCES.period
    mu_rel: float = TOLERANCES.mu_rel
    r_moon_min: float = 0.18
    r_moon_max: float = 0.85
    r_earth_min: float = 0.08
    r_earth_max: float = 2.2
    winding_abs: int = 1
    trajectory_samples: int = 2001

    def __post_init__(self):
        for name in ("independent_closure", "half_period_residual", "jacobi",
                     "nonfree", "period", "mu_rel", "r_moon_min", "r_moon_max",
                     "r_earth_min", "r_earth_max"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise DroBoundsError(f"DroBounds.{name}: expected a finite non-negative number, got {value!r}")
        if not self.r_moon_max > self.r_moon_min or not self.r_earth_max > self.r_earth_min:
            raise DroBoundsError("DroBounds: annulus bounds must be ordered (min < max)")
        if self.winding_abs < 1:
            raise DroBoundsError(f"DroBounds.winding_abs must be >= 1, got {self.winding_abs!r}")
        if self.trajectory_samples < 8:
            raise DroBoundsError(f"DroBounds.trajectory_samples must be >= 8, got {self.trajectory_samples!r}")


DRO_BOUNDS = DroBounds()


@dataclass(frozen=True)
class DroCandidate:
    """A state presented as a DRO, at its crossing, in canonical units.

    ``jacobi_c`` is the candidate's own reported Jacobi constant in the
    contract convention (``C_J = 2*Omega - |v|^2`` including the
    ``0.5*mu*(1-mu)`` term); ``None`` means the candidate reports none,
    which makes the verdict ``inconclusive`` even if propagation closes.
    """

    state: tuple
    period_tu: float
    mu: float
    jacobi_c: float | None = None
    label: str = ""

    def __post_init__(self):
        if isinstance(self.state, (str, bytes)) or not hasattr(self.state, "__len__") or len(self.state) != 6:
            raise DroBoundsError(f"DroCandidate.state: expected 6 numbers, got {self.state!r}")
        for i, value in enumerate(self.state):
            if not math.isfinite(float(value)):
                raise DroBoundsError(f"DroCandidate.state[{i}]: expected a finite number, got {value!r}")
        object.__setattr__(self, "state", tuple(float(v) for v in self.state))
        if not math.isfinite(float(self.period_tu)) or float(self.period_tu) <= 0.0:
            raise DroBoundsError(f"DroCandidate.period_tu must be finite and > 0, got {self.period_tu!r}")
        object.__setattr__(self, "period_tu", float(self.period_tu))
        if not 0.0 < float(self.mu) <= 0.5:
            raise DroBoundsError(f"DroCandidate.mu must lie in (0, 0.5], got {self.mu!r}")
        object.__setattr__(self, "mu", float(self.mu))
        if self.jacobi_c is not None and not math.isfinite(float(self.jacobi_c)):
            raise DroBoundsError(f"DroCandidate.jacobi_c must be finite or None, got {self.jacobi_c!r}")
        if self.jacobi_c is not None:
            object.__setattr__(self, "jacobi_c", float(self.jacobi_c))


@dataclass(frozen=True)
class DroCheck:
    """One frozen gate: ``ok`` holds, ``fail`` refutes, ``inconclusive``
    could not be decided. ``measured`` is the number behind the gate."""

    name: str
    status: str
    measured: float | None = None
    detail: str = ""

    def __post_init__(self):
        if self.status not in ("ok", "fail", "inconclusive"):
            raise DroBoundsError(f"DroCheck.status {self.status!r}: expected ok/fail/inconclusive")

    def to_document(self) -> dict:
        return {"name": self.name, "status": self.status, "measured": self.measured,
                "detail": self.detail}


@dataclass(frozen=True)
class DroVerification:
    """Per-candidate verdict. ``pass`` requires every check ``ok``;
    ``fail`` requires one check ``fail``; otherwise ``inconclusive``."""

    label: str
    status: str
    checks: tuple = ()
    anchor_entry_id: str | None = None
    error: str | None = None

    def __post_init__(self):
        if self.status not in STATUSES:
            raise DroBoundsError(f"DroVerification.status {self.status!r}: expected one of {STATUSES}")

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def check(self, name: str) -> DroCheck | None:
        return next((c for c in self.checks if c.name == name), None)

    def to_document(self) -> dict:
        return {"label": self.label, "status": self.status,
                "anchor_entry_id": self.anchor_entry_id,
                "checks": [c.to_document() for c in self.checks],
                "error": self.error}


def _decide(checks: Sequence[DroCheck]) -> str:
    """Fail-closed aggregation: any refutation is a fail, all-ok is a
    pass, and any undecided gate caps the verdict at inconclusive."""
    if any(c.status == "fail" for c in checks):
        return "fail"
    if checks and all(c.status == "ok" for c in checks):
        return "pass"
    return "inconclusive"


def _propagate(mu: float, state: tuple, period_tu: float, *, samples: int | None = None):
    """One independent DOP853 propagation; ``None`` when it does not
    complete. ``samples=None`` propagates to the endpoint only."""
    from scipy.integrate import solve_ivp

    kwargs: dict[str, Any] = {}
    if samples is not None:
        kwargs["t_eval"] = [period_tu * i / (samples - 1) for i in range(samples)]
    sol = solve_ivp(independent_rhs(mu), (0.0, float(period_tu)), list(state),
                    method="DOP853", rtol=2.3e-14, atol=3.0e-15, **kwargs)
    return sol if sol.status == 0 else None


def verify_dro_candidate(candidate: DroCandidate, *, catalog: Any = None,
                         bounds: DroBounds = DRO_BOUNDS) -> DroVerification:
    """Independently verify one DRO candidate against the frozen bounds.

    ``catalog`` defaults to :func:`load_jpl_catalog` (pinned digest). The
    anchor leg uses the catalog's DRO entry; a catalog with no DRO entry
    leaves every candidate ``inconclusive`` on that leg.
    """
    checks: list[DroCheck] = []
    try:
        catalog = load_jpl_catalog() if catalog is None else catalog
    except Exception as exc:  # a catalog that cannot load anchors nothing
        return DroVerification(label=candidate.label, status="inconclusive",
                               checks=(DroCheck("anchor", "inconclusive",
                                                detail=f"the JPL catalog could not be loaded: {exc}"),),
                               error=f"catalog load failed: {exc}")
    anchor = next((e for e in catalog.entries if e.family == "dro"), None)
    if anchor is None:
        checks.append(DroCheck("anchor", "inconclusive",
                               detail="the catalog declares no DRO entry to anchor against"))

    if anchor is not None:
        mu_rel_err = abs(candidate.mu - anchor.mass_ratio) / anchor.mass_ratio
        checks.append(DroCheck(
            "mu", "ok" if mu_rel_err <= bounds.mu_rel else "inconclusive",
            measured=mu_rel_err,
            detail=("candidate mass ratio matches the catalog anchor" if mu_rel_err <= bounds.mu_rel else
                    f"candidate mu {candidate.mu!r} differs from the catalog mass ratio "
                    f"{anchor.mass_ratio!r} by {mu_rel_err:.3g} > {bounds.mu_rel:g}: the anchor does not "
                    "cover this system, so the verdict cannot be a pass")))

    # planar crossing: the components the planar symmetry holds at zero
    nonfree = max(abs(candidate.state[i]) for i in (1, 2, 3, 5))
    checks.append(DroCheck(
        "planarity", "ok" if nonfree <= bounds.nonfree else "fail", measured=nonfree,
        detail=("crossing state is planar" if nonfree <= bounds.nonfree else
                f"crossing state has non-planar components up to {nonfree:.3g} > {bounds.nonfree:g}: "
                "a DRO is a planar orbit by definition")))

    sol = None
    try:
        sol = _propagate(candidate.mu, candidate.state, candidate.period_tu,
                         samples=bounds.trajectory_samples)
    except Exception as exc:  # integrator unavailable / singular start: undecided, not refuted
        sol = None
        checks.append(DroCheck("independent_propagation", "inconclusive",
                               detail=f"independent propagation raised: {exc}"))
    if sol is None and not any(c.name == "independent_propagation" for c in checks):
        checks.append(DroCheck("independent_propagation", "inconclusive",
                               detail="independent propagation did not complete"))
    if sol is not None:
        end = sol.y[:, -1]
        closure = max(abs(float(end[i]) - candidate.state[i]) for i in range(6))
        checks.append(DroCheck(
            "independent_closure", "ok" if closure <= bounds.independent_closure else "fail",
            measured=closure,
            detail=("one-period closure under the independent right-hand side" if
                    closure <= bounds.independent_closure else
                    f"independent closure {closure:.3g} > {bounds.independent_closure:g}: "
                    "the state does not close under dynamics written independently of its producer")))
        moon = 1.0 - candidate.mu
        r_moon = [math.hypot(float(sol.y[0, k]) - moon, float(sol.y[1, k])) for k in range(sol.y.shape[1])]
        r_earth = [math.hypot(float(sol.y[0, k]), float(sol.y[1, k])) for k in range(sol.y.shape[1])]
        moon_ok = bounds.r_moon_min <= min(r_moon) and max(r_moon) <= bounds.r_moon_max
        earth_ok = bounds.r_earth_min <= min(r_earth) and max(r_earth) <= bounds.r_earth_max
        checks.append(DroCheck(
            "physical_bounds", "ok" if moon_ok and earth_ok else "fail",
            measured=min(r_moon),
            detail=(f"Moon-centred range [{min(r_moon):.6g}, {max(r_moon):.6g}] and Earth-centred range "
                    f"[{min(r_earth):.6g}, {max(r_earth):.6g}] inside the frozen DRO annulus"
                    if moon_ok and earth_ok else
                    f"Moon-centred range [{min(r_moon):.6g}, {max(r_moon):.6g}] and Earth-centred range "
                    f"[{min(r_earth):.6g}, {max(r_earth):.6g}] outside the frozen DRO annulus "
                    f"[{bounds.r_moon_min:g}, {bounds.r_moon_max:g}] / [{bounds.r_earth_min:g}, "
                    f"{bounds.r_earth_max:g}]: not DRO-shaped")))
        total, prev = 0.0, None
        for k in range(sol.y.shape[1]):
            cur = math.atan2(float(sol.y[1, k]), float(sol.y[0, k]) - moon)
            if prev is not None:
                delta = cur - prev
                if delta > math.pi:
                    delta -= 2.0 * math.pi
                elif delta < -math.pi:
                    delta += 2.0 * math.pi
                total += delta
            prev = cur
        winding = round(total / (2.0 * math.pi))
        checks.append(DroCheck(
            "winding", "ok" if abs(winding) == bounds.winding_abs else "fail",
            measured=float(winding),
            detail=(f"|winding| = {abs(winding)} about the Moon" if abs(winding) == bounds.winding_abs else
                    f"|winding| = {abs(winding)} about the Moon, expected {bounds.winding_abs}: "
                    "the orbit does not encircle the Moon once per period")))
    else:
        for name in ("independent_closure", "physical_bounds", "winding"):
            checks.append(DroCheck(name, "inconclusive",
                                   detail="skipped: independent propagation did not complete"))

    try:
        half = _propagate(candidate.mu, candidate.state, candidate.period_tu / 2.0)
    except Exception:
        half = None
    if half is None:
        checks.append(DroCheck("half_period_symmetry", "inconclusive",
                               detail="half-period propagation did not complete"))
    else:
        residual = max(abs(float(half.y[1, -1])), abs(float(half.y[3, -1])), abs(float(half.y[5, -1])))
        checks.append(DroCheck(
            "half_period_symmetry", "ok" if residual <= bounds.half_period_residual else "fail",
            measured=residual,
            detail=("half-period state is symmetric about the x-axis" if
                    residual <= bounds.half_period_residual else
                    f"half-period symmetry residual {residual:.3g} > {bounds.half_period_residual:g}")))

    if candidate.jacobi_c is None:
        checks.append(DroCheck("reported_jacobi", "inconclusive",
                               detail="the candidate reports no Jacobi constant; self-consistency "
                                      "and the anchor Jacobi leg cannot be decided"))
    else:
        recomputed = independent_jacobi(candidate.state, candidate.mu)
        diff = abs(recomputed - candidate.jacobi_c)
        checks.append(DroCheck(
            "reported_jacobi", "ok" if diff <= bounds.jacobi else "fail", measured=diff,
            detail=("reported Jacobi constant matches the independent recomputation" if
                    diff <= bounds.jacobi else
                    f"independent Jacobi {recomputed:.12g} differs from the reported "
                    f"{candidate.jacobi_c:.12g} by {diff:.3g} > {bounds.jacobi:g}")))

    if anchor is not None:
        mu_ok = any(c.name == "mu" and c.status == "ok" for c in checks)
        period_diff = abs(candidate.period_tu - anchor.period_tu)
        jacobi_anchor = anchor.jacobi_c + anchor.mass_ratio * (1.0 - anchor.mass_ratio)
        jacobi_diff = None if candidate.jacobi_c is None else abs(candidate.jacobi_c - jacobi_anchor)
        if not mu_ok or jacobi_diff is None:
            checks.append(DroCheck(
                "anchor", "inconclusive", measured=period_diff,
                detail="the anchor leg is undecided: mass ratio or reported Jacobi constant "
                       "does not support a comparison with the published DRO"))
        elif period_diff <= bounds.period and jacobi_diff <= bounds.jacobi:
            checks.append(DroCheck(
                "anchor", "ok", measured=period_diff,
                detail=f"period and Jacobi constant match the published DRO {anchor.entry_id!r} "
                       "within the frozen tolerances (Jacobi in the contract convention)"))
        else:
            checks.append(DroCheck(
                "anchor", "inconclusive", measured=period_diff,
                detail=f"period differs from the published DRO by {period_diff:.3g} and Jacobi by "
                       f"{jacobi_diff:.3g}: a different family member or orbit -- no external evidence "
                       "for it, so the verdict stays inconclusive rather than passing"))

    return DroVerification(label=candidate.label, status=_decide(checks), checks=tuple(checks),
                           anchor_entry_id=anchor.entry_id if anchor is not None else None)


@dataclass(frozen=True)
class DroFamilyVerification:
    """Per-member verdicts for a family, aggregated fail-closed: any
    failed member fails the family, and a family passes only when at
    least one member is anchor-verified and none failed. Members that
    are merely inconclusive never promote the family to a pass."""

    members: tuple = ()
    status: str = "inconclusive"

    def __post_init__(self):
        if self.status not in STATUSES:
            raise DroBoundsError(f"DroFamilyVerification.status {self.status!r}: expected one of {STATUSES}")

    def to_document(self) -> dict:
        return {"status": self.status,
                "members": [m.to_document() for m in self.members],
                "counts": {s: sum(1 for m in self.members if m.status == s) for s in STATUSES}}


def verify_dro_family(candidates: Sequence[DroCandidate], *, catalog: Any = None,
                      bounds: DroBounds = DRO_BOUNDS) -> DroFamilyVerification:
    """Verify every member independently and aggregate fail-closed."""
    members = tuple(verify_dro_candidate(c, catalog=catalog, bounds=bounds) for c in candidates)
    if any(m.status == "fail" for m in members):
        status = "fail"
    elif members and any(m.status == "pass" for m in members):
        status = "pass"
    else:
        status = "inconclusive"
    return DroFamilyVerification(members=members, status=status)


__all__ = [
    "DRO_BOUNDS", "STATUSES", "DroBounds", "DroBoundsError", "DroCandidate",
    "DroCheck", "DroFamilyVerification", "DroVerification",
    "verify_dro_candidate", "verify_dro_family",
]
