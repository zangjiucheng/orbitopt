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
it). The 2-D integral is reduced analytically along the minor principal
axis via ``math.erf``/``math.erfc`` and evaluated along the major axis
by deterministic composite Simpson quadrature with angular substitution
and feature-aligned breakpoints, so a published Pc is reproducible
bit-for-bit and accurate across small, elongated, and strongly correlated
covariances.
"""
from __future__ import annotations

import math

from .contracts import (NOT_MODELLED, SSAContractError, CatalogObject, CatalogSource,
                        EncounterEvidence, ExcludedEntry, PrimaryState, ScreeningConfig,
                        ScreeningReport, ScreeningRequest, _finite, _vec3, _vec6,
                        assess_covariance_applicability, validate_covariance)

_ZERO_SPEED = 1e-12


def propagate_position(state, epoch_s: float, t_s: float) -> tuple[float, float, float]:
    """Position of a 6-component state at ``t_s`` under constant velocity."""
    vec = _vec6(state, "propagate_position.state")
    dt = _finite(t_s, "propagate_position.t_s") - _finite(epoch_s, "propagate_position.epoch_s")
    return tuple(vec[i] + vec[3 + i] * dt for i in range(3))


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
    if not math.isfinite(n) or n <= 0.0:
        raise SSAContractError(f"{where}: zero or non-finite vector has no unit direction")
    return tuple(c / n for c in a)


def _check_pair(primary: PrimaryState, secondary: CatalogObject, config: ScreeningConfig,
                where: str) -> None:
    if not isinstance(primary, PrimaryState) or not isinstance(secondary, CatalogObject):
        raise SSAContractError(f"{where} needs a PrimaryState and a CatalogObject")
    if not isinstance(config, ScreeningConfig):
        raise SSAContractError(f"{where} needs a ScreeningConfig, got {config!r}")
    if secondary.frame != primary.frame or secondary.timescale != primary.timescale:
        raise SSAContractError(
            f"{where}: frame/timescale {secondary.frame}/{secondary.timescale} != "
            f"primary {primary.frame}/{primary.timescale} (convert before screening; never mixed)")


def closest_approach(primary: PrimaryState, secondary: CatalogObject,
                     config: ScreeningConfig) -> tuple[float, tuple[float, float, float],
                                                     tuple[float, float, float]]:
    """``(tca_s, miss_vector_m, relative_velocity_m_s)`` for straight-line
    motion over ``[start_s, end_s]``. The TCA is clamped into the window;
    with (near-)zero relative speed the window start is the TCA."""
    _check_pair(primary, secondary, config, "closest_approach")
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
    _check_pair(primary, secondary, config, "unclamped_tca")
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
    if not isinstance(primary, PrimaryState):
        raise SSAContractError(f"miss_vector_ric needs a PrimaryState, got {primary!r}")
    miss = _vec3(miss_vector, "miss_vector_ric.miss_vector")
    tca = _finite(tca_s, "miss_vector_ric.tca_s")
    pos = propagate_position(primary.state, primary.epoch_s, tca)
    radial = _unit(pos, "primary position")
    along_raw = tuple(v - _dot(primary.state[3:], radial) * c for v, c in zip(primary.state[3:], radial))
    if _norm(along_raw) <= _ZERO_SPEED * max(1.0, _norm(primary.state[3:])):
        raise SSAContractError("primary velocity is (near-)radial: no in-track direction")
    along = _unit(along_raw, "primary in-track direction")
    cross = _cross(radial, along)
    return (_dot(miss, radial), _dot(miss, along), _dot(miss, cross))


def _position_covariance(covariance) -> list[list[float]]:
    return [[covariance[i * 6 + j] for j in range(3)] for i in range(3)]


def encounter_plane_covariance(primary_covariance, secondary_covariance,
                               relative_velocity) -> tuple[tuple[float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Project the combined position covariance into the encounter plane.

    Returns ``(sigmas, e_u, e_w)`` where ``sigmas`` is the marginal 1-sigma
    of each projected axis (``sqrt`` of the projected diagonal). The basis
    is orthonormal and perpendicular to ``relative_velocity``.
    """
    p_cov = validate_covariance(primary_covariance, 6, "encounter_plane_covariance.primary_covariance")
    s_cov = validate_covariance(secondary_covariance, 6, "encounter_plane_covariance.secondary_covariance")
    rel_v = _vec3(relative_velocity, "encounter_plane_covariance.relative_velocity")
    speed = _norm(rel_v)
    if speed <= _ZERO_SPEED:
        raise SSAContractError("zero relative speed: no encounter plane")
    combined = [[a + b for a, b in zip(row_p, row_s)]
                for row_p, row_s in zip(_position_covariance(p_cov),
                                        _position_covariance(s_cov))]
    axis = (1.0, 0.0, 0.0) if abs(rel_v[0]) < 0.9 * speed else (0.0, 1.0, 0.0)
    e_u = _unit(_cross(rel_v, axis), "encounter plane axis u")
    e_w = _cross(rel_v, e_u)
    e_w = _unit(e_w, "encounter plane axis w")
    c_uu = _dot(e_u, tuple(_dot(combined[i], e_u) for i in range(3)))
    c_uw = _dot(e_u, tuple(_dot(combined[i], e_w) for i in range(3)))
    c_ww = _dot(e_w, tuple(_dot(combined[i], e_w) for i in range(3)))
    if c_uu <= 0.0 or c_ww <= 0.0 or c_uu * c_ww - c_uw * c_uw <= 0.0:
        raise SSAContractError("encounter-plane covariance is not positive definite")
    return (math.sqrt(c_uu), math.sqrt(c_ww)), e_u, e_w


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
    the same way. Diagonalised into the encounter-plane principal axes,
    the minor-axis integral is evaluated in closed form with ``erf``/``erfc``
    and the remaining 1-D integral over the disc is evaluated with
    deterministic composite Simpson quadrature; the result is in [0, 1].
    """
    radius = _finite(hard_body_radius_m, "collision_probability.hard_body_radius_m")
    if radius <= 0.0:
        raise SSAContractError("hard_body_radius_m must be positive")
    for name, val in (("radial_steps", radial_steps), ("angular_steps", angular_steps)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 2 or val % 2:
            raise SSAContractError(f"quadrature {name} must be an even int >= 2")
    miss = _vec3(miss_vector, "collision_probability.miss_vector")
    rel_v = _vec3(relative_velocity, "collision_probability.relative_velocity")
    _sigmas, e_u, e_w = encounter_plane_covariance(primary_covariance, secondary_covariance, rel_v)
    mean_u, mean_w = _dot(miss, e_u), _dot(miss, e_w)
    # Projected 2x2 covariance, including the cross term.
    combined = [[a + b for a, b in zip(row_p, row_s)]
                for row_p, row_s in zip(_position_covariance(primary_covariance),
                                        _position_covariance(secondary_covariance))]

    def _bilinear(a, b):
        return sum(a[i] * combined[i][j] * b[j] for i in range(3) for j in range(3))

    c_uu, c_uw, c_ww = _bilinear(e_u, e_u), _bilinear(e_u, e_w), _bilinear(e_w, e_w)
    det = c_uu * c_ww - c_uw * c_uw
    if det <= 0.0:
        raise SSAContractError("encounter-plane covariance is not positive definite")

    # Closed-form symmetric 2x2 eigendecomposition: C = Q diag(lam1, lam2) Q^T, lam1 >= lam2 > 0.
    half_tr = 0.5 * (c_uu + c_ww)
    half_diff = 0.5 * (c_uu - c_ww)
    eig_rad = math.hypot(half_diff, c_uw)
    lam1 = half_tr + eig_rad
    lam2 = det / lam1
    if lam1 <= 0.0 or lam2 <= 0.0:
        raise SSAContractError("encounter-plane covariance is not positive definite")
    if c_uw == 0.0:
        q1 = (1.0, 0.0) if c_uu >= c_ww else (0.0, 1.0)
    elif half_diff >= 0.0:
        vx, vy = half_diff + eig_rad, c_uw
        norm_q = math.hypot(vx, vy)
        q1 = (vx / norm_q, vy / norm_q)
    else:
        vx, vy = c_uw, eig_rad - half_diff
        norm_q = math.hypot(vx, vy)
        q1 = (vx / norm_q, vy / norm_q)
    q2 = (-q1[1], q1[0])

    sig1, sig2 = math.sqrt(lam1), math.sqrt(lam2)
    mu1 = mean_u * q1[0] + mean_w * q1[1]
    mu2 = mean_u * q2[0] + mean_w * q2[1]

    # Outside mu1 +/- 39*sig1 the 1-D Gaussian density underflows float64.
    x_lo = max(-radius, mu1 - 39.0 * sig1)
    x_hi = min(radius, mu1 + 39.0 * sig1)
    if x_lo >= x_hi:
        return 0.0

    def _to_theta(x: float) -> float:
        return math.asin(max(-1.0, min(1.0, x / radius)))

    th_lo, th_hi = _to_theta(x_lo), _to_theta(x_hi)
    # Place sub-interval boundaries at the Gaussian core and the slab-edge transitions
    # so narrow or highly elongated covariances are never undersampled.
    pts = [th_lo, th_hi]
    for k in (-8.0, -3.0, 0.0, 3.0, 8.0):
        x = mu1 + k * sig1
        if x_lo < x < x_hi:
            pts.append(_to_theta(x))
    abs_mu2 = abs(mu2)
    for k in (-8.0, -3.0, 0.0, 3.0, 8.0):
        y = abs_mu2 + k * sig2
        if 0.0 < y < radius:
            t = math.acos(max(-1.0, min(1.0, y / radius)))
            for cand in (-t, t):
                if th_lo < cand < th_hi:
                    pts.append(cand)
    pts.sort()
    clean = [pts[0]]
    for p in pts[1:]:
        if p - clean[-1] > 1e-12:
            clean.append(p)
    if clean[-1] < th_hi:
        clean[-1] = th_hi

    inv_sqrt2_s2 = 1.0 / (math.sqrt(2.0) * sig2)
    inv_sqrt2pi_s1 = 1.0 / (math.sqrt(2.0 * math.pi) * sig1)

    def _slab_prob(y: float) -> float:
        a = (-y - mu2) * inv_sqrt2_s2
        b = (y - mu2) * inv_sqrt2_s2
        if a >= 0.0:
            return 0.5 * (math.erfc(a) - math.erfc(b))
        if b <= 0.0:
            return 0.5 * (math.erfc(-b) - math.erfc(-a))
        return 0.5 * (math.erf(b) - math.erf(a))

    def _integrand(th: float) -> float:
        c = math.cos(th)
        x = radius * math.sin(th)
        z = (x - mu1) / sig1
        exponent = -0.5 * z * z
        if exponent <= -745.0:
            return 0.0
        return radius * c * inv_sqrt2pi_s1 * math.exp(exponent) * _slab_prob(radius * c)

    n_sub = max(64, radial_steps, angular_steps)
    total = sum(_simpson(_integrand, a, b, n_sub) for a, b in zip(clean[:-1], clean[1:]))
    return min(1.0, max(0.0, total))


def _assess(primary: PrimaryState, secondary: CatalogObject, tca_s: float):
    return assess_covariance_applicability(
        covariance_kind=primary.covariance_kind, covariance=primary.covariance,
        tca_s=tca_s, epoch_s=primary.epoch_s, covariance_validity_s=primary.covariance_validity_s)


def _assess_secondary(secondary: CatalogObject, tca_s: float):
    return assess_covariance_applicability(
        covariance_kind=secondary.covariance_kind, covariance=secondary.covariance,
        tca_s=tca_s, epoch_s=secondary.epoch_s,
        covariance_validity_s=secondary.covariance_validity_s)


def _screen_one(request: ScreeningRequest, secondary: CatalogObject, *,
                provenance: str = "",
                approach: tuple[float, tuple[float, float, float], tuple[float, float, float]] | None = None,
                ) -> EncounterEvidence | None:
    primary, config = request.primary, request.config
    tca, miss, rel_vel = approach if approach is not None else closest_approach(primary, secondary, config)
    miss_distance = _norm(miss)
    if miss_distance > config.screening_radius_m:
        return None
    primary_applicability, primary_reason = _assess(primary, secondary, tca)
    secondary_applicability, secondary_reason = _assess_secondary(secondary, tca)
    rel_speed = _norm(rel_vel)
    pc_applicable = (primary_applicability == "applicable"
                     and secondary_applicability == "applicable"
                     and rel_speed > _ZERO_SPEED)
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
            relative_velocity_m_s=rel_vel, relative_speed_m_s=rel_speed,
            hard_body_radius_m=radius,
            primary_covariance_applicability=primary_applicability,
            secondary_covariance_applicability=secondary_applicability,
            pc_applicable=True, collision_probability=pc, pc_reason="",
            encounter_plane_sigmas_m=sigmas, pc_threshold=config.pc_threshold,
            flagged=(pc >= config.pc_threshold or miss_distance <= radius),
            not_modelled=NOT_MODELLED, provenance=provenance)
    if rel_speed <= _ZERO_SPEED:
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
        relative_velocity_m_s=rel_vel, relative_speed_m_s=rel_speed,
        hard_body_radius_m=radius,
        primary_covariance_applicability=primary_applicability,
        secondary_covariance_applicability=secondary_applicability,
        pc_applicable=False, collision_probability=None, pc_reason=reason,
        encounter_plane_sigmas_m=None, pc_threshold=config.pc_threshold,
        flagged=miss_distance <= radius, not_modelled=NOT_MODELLED, provenance=provenance)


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
        approach = closest_approach(request.primary, entry, request.config)
        # Count entries whose unclamped TCA fell in the window, plus
        # encounters published at a window edge after clamping (including
        # zero-relative-speed entries, which have no unclamped TCA) --
        # otherwise published encounters could exceed n_in_window.
        if (unclamped is not None and request.config.start_s <= unclamped <= request.config.end_s) \
                or _norm(approach[1]) <= request.config.screening_radius_m:
            n_in_window += 1
        evidence = _screen_one(request, entry, provenance=provenance, approach=approach)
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
