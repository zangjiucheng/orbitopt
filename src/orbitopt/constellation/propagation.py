"""Keplerian propagation and elevation geometry for access/coverage stages.

Two-body only, spherical Earth, sidereal rotation. A satellite's mean
anomaly advances linearly from ``mean_anomaly0_deg`` at epoch ``t = 0``;
Kepler's equation is solved by Newton iteration. Access intervals are
bracketed on the stage's sample grid and then refined by bisection on
elevation, so interval edges do not depend on where samples happen to
fall. Coverage is built from the same refined intervals per grid cell:
covered time is the union of intervals, multiplicity is a sweep over
interval endpoints, and the longest below-required run is measured on
the union (for required multiplicity 1 that is the longest uncovered run).
"""
from __future__ import annotations

import math
from typing import Sequence

from .contracts import (AccessInterval, AccessStage, CoverageCellResult,
                        CoverageMetrics, CoverageStage, GroundPoint,
                        ConstellationContractError, ConstellationGeometry)

EARTH_RADIUS_KM = 6371.0088
MU_EARTH_KM3_S2 = 398600.4418
SIDEREAL_DAY_S = 86164.0905
_EARTH_RATE_RAD_S = 2.0 * math.pi / SIDEREAL_DAY_S


def _solve_kepler(mean_anomaly_rad: float, eccentricity: float, tol: float = 1e-12,
                  max_iter: int = 50) -> float:
    """Eccentric anomaly for mean anomaly ``M`` (wrapped to [-pi, pi])."""
    m = (mean_anomaly_rad + math.pi) % (2.0 * math.pi) - math.pi
    e_anom = m if eccentricity < 0.8 else math.pi
    for _ in range(max_iter):
        f = e_anom - eccentricity * math.sin(e_anom) - m
        if abs(f) < tol:
            return e_anom
        e_anom -= f / (1.0 - eccentricity * math.cos(e_anom))
    raise ConstellationContractError("Kepler solver did not converge")


def satellite_position_km(geometry: ConstellationGeometry, index: int, t_s: float) -> tuple[float, float, float]:
    """ECI (J2000-equator) position [km] of satellite ``index`` at ``t_s``."""
    el = geometry.satellite_elements(index)
    a_km = EARTH_RADIUS_KM + el["altitude_km"]
    ecc = el["eccentricity"]
    n = math.sqrt(MU_EARTH_KM3_S2 / a_km ** 3)
    mean_anom = math.radians(el["mean_anomaly0_deg"]) + n * t_s
    e_anom = _solve_kepler(mean_anom, ecc)
    cos_e, sin_e = math.cos(e_anom), math.sin(e_anom)
    p = a_km * (1.0 - ecc)
    radius = a_km * (1.0 - ecc * cos_e)
    true_anom = math.atan2(math.sqrt(max(1.0 - ecc * ecc, 0.0)) * sin_e, cos_e - ecc)
    u = math.radians(el["argument_of_perigee_deg"]) + true_anom
    cos_u, sin_u, cos_i = math.cos(u), math.sin(u), math.cos(math.radians(el["inclination_deg"]))
    sin_i = math.sin(math.radians(el["inclination_deg"]))
    cos_o, sin_o = math.cos(math.radians(el["raan_deg"])), math.sin(math.radians(el["raan_deg"]))
    # Perifocal (cos u, sin u, 0) rotated by (RAAN, inclination, argument of perigee).
    x = radius * (cos_o * cos_u - sin_o * cos_i * sin_u)
    y = radius * (sin_o * cos_u + cos_o * cos_i * sin_u)
    z = radius * (sin_i * sin_u)
    return (x, y, z)


def ground_position_rotating_km(point: GroundPoint) -> tuple[float, float, float]:
    """Ground point in the rotating (Earth-fixed) frame, spherical Earth."""
    r = EARTH_RADIUS_KM + point.altitude_m / 1000.0
    lat, lon = math.radians(point.lat_deg), math.radians(point.lon_deg)
    return (r * math.cos(lat) * math.cos(lon), r * math.cos(lat) * math.sin(lon),
            r * math.sin(lat))


def elevation_deg(sat_eci_km: Sequence[float], point: GroundPoint, t_s: float) -> float:
    """Elevation [deg] of a satellite at ``t_s`` above ``point``'s horizon.

    The satellite is rotated from ECI into the Earth-fixed frame by
    sidereal rotation; the ground point is fixed in that frame.
    """
    angle = _EARTH_RATE_RAD_S * t_s
    c, s = math.cos(angle), math.sin(angle)
    # Rotate ECI by -angle about z (ECI -> rotating frame).
    sat = (c * sat_eci_km[0] + s * sat_eci_km[1], -s * sat_eci_km[0] + c * sat_eci_km[1],
           sat_eci_km[2])
    gx, gy, gz = ground_position_rotating_km(point)
    dx, dy, dz = sat[0] - gx, sat[1] - gy, sat[2] - gz
    range_km = math.sqrt(dx * dx + dy * dy + dz * dz)
    lat, lon = math.radians(point.lat_deg), math.radians(point.lon_deg)
    # Local east/north/up basis in the rotating frame.
    up = (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))
    east = (-math.sin(lon), math.cos(lon), 0.0)
    north = (-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat))
    z_local = dx * up[0] + dy * up[1] + dz * up[2]
    return math.degrees(math.asin(max(-1.0, min(1.0, z_local / range_km))))


def _refine_boundary(geometry, index, point, lo_s: float, hi_s: float,
                     min_elevation_deg: float, *, want_in: bool) -> float:
    """Bisect the elevation crossing between ``lo_s`` and ``hi_s``.

    ``want_in`` is True when elevation rises through the threshold from
    ``lo_s`` to ``hi_s`` (interval start), False for a falling edge.
    """
    for _ in range(24):
        mid = 0.5 * (lo_s + hi_s)
        above = elevation_deg(satellite_position_km(geometry, index, mid), point, mid) \
            >= min_elevation_deg
        if above == want_in:
            hi_s = mid
        else:
            lo_s = mid
    return 0.5 * (lo_s + hi_s)


def access_intervals(geometry: ConstellationGeometry, index: int, point: GroundPoint,
                     start_s: float, end_s: float, sample_step_s: float,
                     min_elevation_deg: float) -> list[AccessInterval]:
    """Refined access intervals of one satellite over one ground point.

    Samples bracket each crossing; both edges are bisected, and a pass
    already in progress at ``start_s`` (or still up at ``end_s``) is
    clipped to the window.
    """
    if end_s <= start_s or sample_step_s <= 0.0:
        raise ConstellationContractError("access_intervals needs end_s > start_s and a positive step")
    times = [start_s + i * sample_step_s for i in range(int(math.floor((end_s - start_s) / sample_step_s + 1e-9)) + 1)]
    if times[-1] < end_s:
        times.append(end_s)
    above = [elevation_deg(satellite_position_km(geometry, index, t), point, t) >= min_elevation_deg
             for t in times]
    intervals: list[AccessInterval] = []
    i = 0
    while i < len(times):
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(times) and above[j + 1]:
            j += 1
        start = start_s if i == 0 else _refine_boundary(geometry, index, point,
                                                        times[i - 1], times[i], min_elevation_deg,
                                                        want_in=True)
        end = end_s if j == len(times) - 1 else _refine_boundary(geometry, index, point,
                                                                  times[j], times[j + 1],
                                                                  min_elevation_deg, want_in=False)
        peak = max(elevation_deg(satellite_position_km(geometry, index, t), point, t)
                   for t in times[i:j + 1])
        intervals.append(AccessInterval(satellite_id=geometry.satellite_id(index),
                                        ground_id=point.point_id, start_s=start, end_s=end,
                                        max_elevation_deg=peak))
        i = j + 1
    return intervals


def _union_stats(intervals: Sequence[AccessInterval], start_s: float, end_s: float,
                 required: int) -> tuple[float, int, float, float, bool]:
    """(covered_s, max_multiplicity, mean_multiplicity, longest_uncovered_s, meets)."""
    if not intervals:
        return 0.0, 0, 0.0, end_s - start_s, False
    events: list[tuple[float, int]] = []
    for iv in intervals:
        events.append((max(iv.start_s, start_s), 1))
        events.append((min(iv.end_s, end_s), -1))
    events.sort(key=lambda e: (e[0], e[1]))  # ends before starts at equal times
    covered_s = 0.0
    longest_gap = 0.0        # longest run with depth below the requirement
    below_since = start_s if required > 0 else None  # start of open below-required run
    prev_t, depth = start_s, 0
    max_depth = 0
    integral = 0.0
    for t, delta in events:
        if t > prev_t:
            if depth > 0:
                covered_s += t - prev_t
            integral += depth * (t - prev_t)
            prev_t = t
        depth += delta
        max_depth = max(max_depth, depth)
        # A below-required run spans events: depth 1 -> 2 at a required
        # multiplicity of 2 is still below, and depth 0 -> 1 likewise.
        # Only close the run when depth reaches the requirement.
        if depth >= required and below_since is not None:
            longest_gap = max(longest_gap, prev_t - below_since)
            below_since = None
        elif depth < required and below_since is None:
            below_since = prev_t
    if below_since is not None:
        longest_gap = max(longest_gap, end_s - below_since)
    mean_multiplicity = integral / max(end_s - start_s, 1e-12)
    # A cell meets the requirement only when every instant has enough
    # satellites; covered_fraction alone would pass a cell that is
    # singly covered at a required multiplicity of 2.
    meets = longest_gap == 0.0
    return covered_s, max_depth, mean_multiplicity, longest_gap, meets


def run_access(stage: AccessStage) -> list[AccessInterval]:
    """All satellites' access intervals to the stage's ground point."""
    intervals: list[AccessInterval] = []
    for index in range(stage.geometry.satellite_count):
        intervals.extend(access_intervals(
            stage.geometry, index, stage.ground_point, stage.scale.start_s, stage.scale.end_s,
            stage.scale.sample_step_s, stage.min_elevation_deg))
    intervals.sort(key=lambda iv: (iv.start_s, iv.satellite_id))
    return intervals


def run_coverage(stage: CoverageStage) -> tuple[list[CoverageCellResult], CoverageMetrics]:
    """Per-cell coverage from refined access intervals to each cell centre."""
    cells: list[CoverageCellResult] = []
    for point in stage.grid.cells():
        intervals: list[AccessInterval] = []
        for index in range(stage.geometry.satellite_count):
            intervals.extend(access_intervals(
                stage.geometry, index, point, stage.scale.start_s, stage.scale.end_s,
                stage.scale.sample_step_s, stage.min_elevation_deg))
        covered_s, max_depth, mean_mult, longest_gap, meets = _union_stats(
            intervals, stage.scale.start_s, stage.scale.end_s, stage.required_multiplicity)
        cells.append(CoverageCellResult(
            point_id=point.point_id, lat_deg=point.lat_deg, lon_deg=point.lon_deg,
            covered_fraction=covered_s / stage.scale.duration_s, covered_s=covered_s,
            max_multiplicity=max_depth, mean_multiplicity=mean_mult,
            longest_uncovered_s=longest_gap, meets_requirement=meets))
    metrics = CoverageMetrics(
        cells_total=len(cells),
        cells_meeting=sum(1 for c in cells if c.meets_requirement),
        fraction_meeting=(sum(1 for c in cells if c.meets_requirement) / len(cells)) if cells else 0.0,
        mean_covered_fraction=sum(c.covered_fraction for c in cells) / len(cells) if cells else 0.0,
        min_covered_fraction=min((c.covered_fraction for c in cells), default=0.0),
        mean_max_multiplicity=sum(c.max_multiplicity for c in cells) / len(cells) if cells else 0.0,
        longest_uncovered_s=max((c.longest_uncovered_s for c in cells), default=0.0))
    return cells, metrics
