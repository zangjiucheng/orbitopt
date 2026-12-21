"""Closest-approach screening and encounter-plane collision probability (E25-01).

Pure-Python, stdlib only, like the contract layer. Each state is propagated
linearly (constant velocity) from its own epoch to the screening window;
the time of closest approach is then exact for straight-line motion, and
the miss vector is the secondary-minus-primary position at that time.
Covariances are used exactly as stated at their epochs -- never propagated
-- and only when :func:`~orbitopt.ssa.contracts.assess_covariance_applicability`
says they are applicable at the TCA.

Collision probability is the 2-D Gaussian mass inside the combined
hard-body disc in the encounter plane (the plane perpendicular to the
relative velocity, with the combined position covariance projected into
it). The integral is evaluated by deterministic composite Simpson
quadrature in polar coordinates around the disc centre, so a published Pc
is reproducible bit-for-bit from the evidence it was computed from.
"""
from __future__ import annotations

import math

from .contracts import (NOT_MODELLED, SSAContractError, CatalogObject, CatalogSource,
                        EncounterEvidence, ExcludedEntry, PrimaryState, ScreeningConfig,
                        ScreeningReport, ScreeningRequest, assess_covariance_applicability)

_ZERO_SPEED = 1e-12


def propagate_position(state, epoch_s: float, t_s: float) -> tuple[float, float, float]:
    """Position of a 6-component state at ``t_s`` under constant velocity."""
    return tuple(state[i] + state[3 + i] * (t_s - epoch_s) for i in range(3))


def _sub(a, b) -> tuple[float, float, float]:
    return tuple(x - y for x, y in zip(a, b))


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b) -> tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(a) -> float:
    return math.sqrt(_dot(a, a))


def _unit(a, where: str) -> tuple[float, float, float]:
    n = _norm(a)
    if n <= 0.0:
        raise SSAContractError(f"{where}: zero vector has no unit direction")
    return tuple(c / n for c in a)


def closest_approach(primary: PrimaryState, secondary: CatalogObject,
                     config: ScreeningConfig) -> tuple[float, tuple[float, float, float],
                                                     tuple[float, float, float]]:
    """``(tca_s, miss_vector_m, relative_velocity_m_s)`` for straight-line
    motion over ``[start_s, end_s]``. The TCA is clamped into the window;
    with (near-)zero relative speed the window start is the TCA."""
    if not isinstance(primary, PrimaryState) or not isinstance(secondary, CatalogObject):
        raise SSAContractError("closest_approach needs a PrimaryState and a CatalogObject")
    r_start = _sub(propagate_position(secondary.state, secondary.epoch_s, config.start_s),
                   propagate_position(primary.state, primary.epoch_s, config.start_s))
    rel_vel = _sub(secondary.state[3:], primary.state[3:])
    speed_sq = _dot(rel_vel, rel_vel)
    if speed_sq <= _ZERO_SPEED ** 2:
        tca = config.start_s
    else:
        tca = min(max(config.start_s - _dot(r_start, rel_vel) / speed_sq, config.start_s), config.end_s)
    miss = _sub(propagate_position(secondary.state, secondary.epoch_s, tca),
                propagate_position(primary.state, primary.epoch_s, tca))
    return tca, miss, rel_vel


def unclamped_tca(primary: PrimaryState, secondary: CatalogObject, config: ScreeningConfig) -> float | None:
    """The straight-line TCA before clamping to the window, or ``None``
    for (near-)zero relative speed (no TCA)."""
    r_start = _sub(propagate_position(secondary.state, secondary.epoch_s, config.start_s),
                   propagate_position(primary.state, primary.epoch_s, config.start_s))
    rel_vel = _sub(secondary.state[3:], primary.state[3:])
    speed_sq = _dot(rel_vel, rel_vel)
    if speed_sq <= _ZERO_SPEED ** 2:
        return None
    return config.start_s - _dot(r_start, rel_vel) / speed_sq


def miss_vector_ric(primary: PrimaryState, miss_vector, tca_s: float) -> tuple[float, float, float]:
    """Miss vector in the primary's radial / in-track / cross-track basis
    at ``tca_s`` (radial = primary position direction, in-track = primary
    velocity direction projected perpendicular to radial)."""
    pos = propagate_position(primary.state, primary.epoch_s, tca_s)
    radial = _unit(pos, "primary position")
    along_raw = tuple(v - _dot(primary.state[3:], radial) * c for v, c in zip(primary.state[3:], radial))
    if _norm(along_raw) <= _ZERO_SPEED * max(1.0, _norm(primary.state[3:])):
        raise SSAContractError("primary velocity is (near-)radial: no in-track direction")
    along = _unit(along_raw, "primary in-track direction")
    cross = _cross(radial, along)
    return (_dot(miss_vector, radial), _dot(miss_vector, along), _dot(miss_vector, cross))


def _position_covariance(covariance) -> list[list[float]]:
    return [[covariance[i * 6 + j] for j in range(3)] for i in range(3)]


def encounter_plane_covariance(primary_covariance, secondary_covariance,
                               relative_velocity) -> tuple[tuple[float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Project the combined position covariance into the encounter plane.

    Returns ``(sigmas, e_u, e_w)`` where ``sigmas`` is the marginal 1-sigma
    of each projected axis (``sqrt`` of the projected diagonal). The basis
    is orthonormal and perpendicular to ``relative_velocity``.
    """
    if _norm(relative_velocity) <= _ZERO_SPEED:
        raise SSAContractError("zero relative speed: no encounter plane")
    combined = [[a + b for a, b in zip(row_p, row_s)]
                for row_p, row_s in zip(_position_covariance(primary_covariance),
                                        _position_covariance(secondary_covariance))]
    axis = (1.0, 0.0, 0.0) if abs(relative_velocity[0]) < 0.9 * _norm(relative_velocity) else (0.0, 1.0, 0.0)
    e_u = _unit(_cross(relative_velocity, axis), "encounter plane axis u")
    e_w = _cross(relative_velocity, e_u)
    e_w = _unit(e_w, "encounter plane axis w")
    diag_u = _dot(e_u, tuple(_dot(combined[i], e_u) for i in range(3)))
    diag_w = _dot(e_w, tuple(_dot(combined[i], e_w) for i in range(3)))
    if diag_u <= 0.0 or diag_w <= 0.0:
        raise SSAContractError("encounter-plane covariance is not positive definite")
    return (math.sqrt(diag_u), math.sqrt(diag_w)), e_u, e_w


def _simpson(f, a: float, b: float, n: int) -> float:
    """Composite Simpson rule with even ``n`` subintervals."""
    h = (b - a) / n
    total = f(a) + f(b)
    total += 4.0 * sum(f(a + (2 * k - 1) * h) for k in range(1, n // 2 + 1))
    total += 2.0 * sum(f(a + 2 * k * h) for k in range(1, n // 2))
    return total * h / 3.0


def collision_probability(*, miss_vector, relative_velocity, primary_covariance,
                           secondary_covariance, hard_body_radius_m: float,
                           radial_steps: int = 32, angular_steps: int = 64) -> float:
    """2-D Gaussian mass of the combined encounter-plane offset inside the
    disc of radius ``hard_body_radius_m`` centred on zero miss.

    The Gaussian mean is the miss vector projected into the encounter
    plane and the covariance is the combined position covariance projected
    the same way. Deterministic Simpson quadrature in polar coordinates
    (``radial_steps`` x ``angular_steps``); the result is in [0, 1].
    """
    if hard_body_radius_m <= 0.0:
        raise SSAContractError("hard_body_radius_m must be positive")
    if radial_steps < 2 or radial_steps % 2 or angular_steps < 2 or angular_steps % 2:
        raise SSAContractError("quadrature steps must be even and >= 2")
    _sigmas, e_u, e_w = encounter_plane_covariance(primary_covariance, secondary_covariance,
                                                   relative_velocity)
    mean = (_dot(miss_vector, e_u), _dot(miss_vector, e_w))
    # Projected covariance, including the cross term.
    combined = [[a + b for a, b in zip(row_p, row_s)]
                for row_p, row_s in zip(_position_covariance(primary_covariance),
                                        _position_covariance(secondary_covariance))]

    def _bilinear(a, b):
        return sum(a[i] * combined[i][j] * b[j] for i in range(3) for j in range(3))

    c_uu, c_uw, c_ww = _bilinear(e_u, e_u), _bilinear(e_u, e_w), _bilinear(e_w, e_w)
    det = c_uu * c_ww - c_uw * c_uw
    if det <= 0.0:
        raise SSAContractError("encounter-plane covariance is not positive definite")
    inv = ((c_ww / det, -c_uw / det), (-c_uw / det, c_uu / det))
    norm = 1.0 / (2.0 * math.pi * math.sqrt(det))

    def density(x: float, y: float) -> float:
        dx, dy = x - mean[0], y - mean[1]
        exponent = -0.5 * (inv[0][0] * dx * dx + 2.0 * inv[0][1] * dx * dy + inv[1][1] * dy * dy)
        return norm * math.exp(exponent) if exponent > -745.0 else 0.0

    def angular_integral(r: float) -> float:
        return _simpson(lambda th: density(r * math.cos(th), r * math.sin(th)), 0.0, 2.0 * math.pi,
                        angular_steps)

    return min(1.0, max(0.0, _simpson(lambda r: r * angular_integral(r), 0.0, hard_body_radius_m,
                                      radial_steps)))


def _assess(primary: PrimaryState, secondary: CatalogObject, tca_s: float):
    return assess_covariance_applicability(
        covariance_kind=primary.covariance_kind, covariance=primary.covariance,
        tca_s=tca_s, epoch_s=primary.epoch_s, covariance_validity_s=primary.covariance_validity_s)
def _assess_secondary(secondary: CatalogObject, tca_s: float):
    return assess_covariance_applicability(
        covariance_kind=secondary.covariance_kind, covariance=secondary.covariance,
        tca_s=tca_s, epoch_s=secondary.epoch_s,
        covariance_validity_s=secondary.covariance_validity_s)


def _screen_one(request: ScreeningRequest, secondary: CatalogObject) -> EncounterEvidence | None:
    primary, config = request.primary, request.config
    tca, miss, rel_vel = closest_approach(primary, secondary, config)
    miss_distance = _norm(miss)
    if miss_distance > config.screening_radius_m:
        return None
    primary_applicability, primary_reason = _assess(primary, secondary, tca)
    secondary_applicability, secondary_reason = _assess_secondary(secondary, tca)
    pc_applicable = (primary_applicability == "applicable"
                     and secondary_applicability == "applicable"
                     and _norm(rel_vel) > _ZERO_SPEED)
    radius = primary.hard_body_radius_m + secondary.hard_body_radius_m
    if pc_applicable:
        pc = collision_probability(miss_vector=miss, relative_velocity=rel_vel,
                                   primary_covariance=primary.covariance,
                                   secondary_covariance=secondary.covariance,
                                   hard_body_radius_m=radius)
        sigmas, _, _ = encounter_plane_covariance(primary.covariance, secondary.covariance, rel_vel)
        return EncounterEvidence(
            encounter_id=f"{request.request_id}:{secondary.object_id}", primary_id=primary.primary_id,
            secondary_id=secondary.object_id, secondary_label=secondary.label,
            object_class=secondary.object_class, source_id=secondary.source.source_id,
            catalog_quality=secondary.source.quality,
            catalog_completeness=secondary.source.completeness, tca_s=tca,
            miss_distance_m=miss_distance, miss_vector_m=miss,
            miss_vector_ric_m=miss_vector_ric(primary, miss, tca),
            relative_velocity_m_s=rel_vel, relative_speed_m_s=_norm(rel_vel),
            hard_body_radius_m=radius,
            primary_covariance_applicability=primary_applicability,
            secondary_covariance_applicability=secondary_applicability,
            pc_applicable=True, collision_probability=pc, pc_reason="",
            encounter_plane_sigmas_m=sigmas, pc_threshold=config.pc_threshold,
            flagged=(pc >= config.pc_threshold or miss_distance <= radius),
            not_modelled=NOT_MODELLED)
    if _norm(rel_vel) <= _ZERO_SPEED:
        reason = "zero relative speed: no encounter plane"
    elif primary_applicability != "applicable":
        reason = f"primary covariance {primary_applicability}: {primary_reason}"
    else:
        reason = f"secondary covariance {secondary_applicability}: {secondary_reason}"
    return EncounterEvidence(
        encounter_id=f"{request.request_id}:{secondary.object_id}", primary_id=primary.primary_id,
        secondary_id=secondary.object_id, secondary_label=secondary.label,
        object_class=secondary.object_class, source_id=secondary.source.source_id,
        catalog_quality=secondary.source.quality,
        catalog_completeness=secondary.source.completeness, tca_s=tca,
        miss_distance_m=miss_distance, miss_vector_m=miss,
        miss_vector_ric_m=miss_vector_ric(primary, miss, tca),
        relative_velocity_m_s=rel_vel, relative_speed_m_s=_norm(rel_vel),
        hard_body_radius_m=radius,
        primary_covariance_applicability=primary_applicability,
        secondary_covariance_applicability=secondary_applicability,
        pc_applicable=False, collision_probability=None, pc_reason=reason,
        encounter_plane_sigmas_m=None, pc_threshold=config.pc_threshold,
        flagged=miss_distance <= radius, not_modelled=NOT_MODELLED)


def screen_conjunctions(request: ScreeningRequest, *, provenance: str = "") -> ScreeningReport:
    """Screen a civil catalog snapshot against one primary over the
    request's window. Stale catalog entries (catalog epoch older than the
    source's ``max_age_s`` at the window start) are excluded with reasons
    and never screened; every other entry is screened linearly and only
    misses within ``screening_radius_m`` are published as evidence. The
    report is sorted by TCA, then secondary id, for a stable record."""
    if not isinstance(request, ScreeningRequest):
        raise SSAContractError(f"screen_conjunctions needs a ScreeningRequest, got {request!r}")
    excluded = []
    screened_entries = []
    for entry in request.catalog_entries:
        if request.config.start_s - entry.source.epoch_s > entry.source.max_age_s:
            excluded.append(ExcludedEntry(
                object_id=entry.object_id, reason="stale_catalog",
                detail=(f"catalog {entry.source.source_id} epoch {entry.source.epoch_s} is older "
                        f"than max_age_s {entry.source.max_age_s} at window start "
                        f"{request.config.start_s}")))
        else:
            screened_entries.append(entry)
    encounters = []
    n_in_window = 0
    for entry in screened_entries:
        unclamped = unclamped_tca(request.primary, entry, request.config)
        # Count entries whose unclamped TCA fell in the window, plus
        # encounters published at a window edge after clamping (including
        # zero-relative-speed entries, which have no unclamped TCA) --
        # otherwise published encounters could exceed n_in_window.
        if (unclamped is not None and request.config.start_s <= unclamped <= request.config.end_s) \
                or _norm(closest_approach(request.primary, entry, request.config)[1]) \
                <= request.config.screening_radius_m:
            n_in_window += 1
        evidence = _screen_one(request, entry)
        if evidence is not None:
            encounters.append(evidence)
    encounters.sort(key=lambda e: (e.tca_s, e.secondary_id))
    return ScreeningReport(request_id=request.request_id, encounters=tuple(encounters),
                           excluded=tuple(excluded),
                           n_catalog_entries=len(request.catalog_entries),
                           n_screened=len(screened_entries), n_in_window=n_in_window,
                           not_modelled=NOT_MODELLED, provenance=provenance)


def _diagonal_covariance(position_sigma_m: float, velocity_sigma_m_s: float) -> tuple[float, ...]:
    sigmas = (position_sigma_m,) * 3 + (velocity_sigma_m_s,) * 3
    return tuple(sig * sig if i == j else 0.0 for i, sig in enumerate(sigmas) for j in range(6))


def reference_case() -> ScreeningRequest:
    """A labelled reference screening: one primary and four catalog
    entries exercising each evidence path -- a close head-on encounter
    with both covariances applicable, a close encounter whose secondary
    carries only a nominal covariance, a far miss outside the screening
    radius, and a stale catalog entry. The panel and the tests share this
    one fixture instead of each inventing a geometry."""
    fresh = CatalogSource(source_id="civil-public-1", provider="Public civil catalog",
                          source_kind="public_catalog", quality="high", completeness=0.95,
                          epoch_s=0.0, max_age_s=3600.0, terms="public civil catalog; illustrative")
    stale = CatalogSource(source_id="civil-public-old", provider="Public civil catalog",
                          source_kind="public_catalog", quality="medium", completeness=0.8,
                          epoch_s=-7200.0, max_age_s=3600.0, terms="public civil catalog; illustrative")
    primary = PrimaryState(primary_id="primary-1", label="Primary spacecraft",
                           state=(7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0), epoch_s=0.0,
                           hard_body_radius_m=5.0,
                           covariance=_diagonal_covariance(100.0, 0.1),
                           covariance_validity_s=60.0)
    close = CatalogObject(object_id="sec-close", label="Close debris", object_class="debris",
                          source=fresh, state=(7.0e6, 1000.0, 0.0, 0.0, -7500.0, 0.0), epoch_s=0.0,
                          hard_body_radius_m=5.0,
                          covariance=_diagonal_covariance(100.0, 0.1),
                          covariance_kind="covariance", covariance_validity_s=60.0)
    nominal = CatalogObject(object_id="sec-nominal", label="Nominal-covariance debris",
                            object_class="debris", source=fresh,
                            state=(7.0e6, 800.0, 100.0, 0.0, -7500.0, 0.0), epoch_s=0.0,
                            hard_body_radius_m=5.0,
                            covariance=_diagonal_covariance(500.0, 0.5),
                            covariance_kind="nominal")
    far = CatalogObject(object_id="sec-far", label="Far spacecraft", object_class="spacecraft",
                        source=fresh, state=(7.0e6 + 5000.0, 1000.0, 0.0, 0.0, -7500.0, 0.0),
                        epoch_s=0.0, hard_body_radius_m=5.0,
                        covariance=_diagonal_covariance(100.0, 0.1),
                        covariance_kind="covariance", covariance_validity_s=60.0)
    stale_entry = CatalogObject(object_id="sec-stale", label="Stale debris", object_class="debris",
                                source=stale, state=(7.0e6, 500.0, 0.0, 0.0, -7500.0, 0.0),
                                epoch_s=-7200.0, hard_body_radius_m=5.0,
                                covariance=_diagonal_covariance(100.0, 0.1),
                                covariance_kind="covariance", covariance_validity_s=60.0)
    return ScreeningRequest(
        request_id="reference-screening", primary=primary,
        catalog_entries=(close, nominal, far, stale_entry),
        config=ScreeningConfig(start_s=0.0, end_s=10.0, screening_radius_m=1000.0,
                               pc_threshold=1e-4))
