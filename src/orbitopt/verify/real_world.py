"""Real-world ground-truth validation benchmarks for OrbitOpt.

Compares OrbitOpt's physics and astrodynamics models against three external,
provenance-pinned empirical datasets shipped under ``orbitopt/data/validation/``:

1. **Historical interplanetary missions** (``historical_missions.json``):
   Evaluates OrbitOpt's patched-conic Lambert/gravity-assist solver at actual
   flown encounter dates (Cassini, MRO, New Horizons, Juno, Tianwen-1,
   Perseverance, Voyager 2 Grand Tour through Uranus & Neptune, Europa Clipper)
   and measures launch C3 residuals against published navigation figures.
2. **Active Earth satellite GP orbital elements** (``celestrak_gp_reference.json``):
   Verifies physical orbit mechanics and EGM2008 spherical-harmonic J2 nodal
   precession against live CelesTrak NORAD GP elements for ISS, LAGEOS-1,
   GRACE-FO 1, Sentinel-3A (SSO), Jason-3 and GOES-16.
3. **Falcon 9 Block 5 ascent milestones** (``falcon9_ascent_reference.json``):
   Measures honest altitude and speed residuals against public press-kit and
   webcast checkpoints without tuning drag or mass parameters.
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime
from importlib import resources
from typing import Any

from orbitopt.environment import EnvironmentSample, SphericalHarmonicGravityModel
from orbitopt.environment.gravity import load_catalog_field
from orbitopt.evolve.problems.gravity_assist import GravityAssist

MU_EARTH_KM3_S2 = 398600.4418
R_EARTH_EQ_KM = 6378.1363
SECONDS_PER_DAY = 86400.0
MJD2000_ORIGIN = date(2000, 1, 1)


def _load_validation_json(filename: str) -> dict[str, Any]:
    raw = resources.files("orbitopt").joinpath("data", "validation", filename).read_text(encoding="utf-8")
    return json.loads(raw)


def load_historical_missions() -> dict[str, Any]:
    """Load the packaged historical interplanetary mission ground-truth dataset."""
    return _load_validation_json("historical_missions.json")


def load_celestrak_reference() -> dict[str, Any]:
    """Load the packaged CelesTrak NORAD GP reference satellite dataset."""
    return _load_validation_json("celestrak_gp_reference.json")


def load_falcon9_ascent_reference() -> dict[str, Any]:
    """Load the packaged Falcon 9 Block 5 public ascent checkpoint dataset."""
    return _load_validation_json("falcon9_ascent_reference.json")


def _mjd2000_from_iso(iso_date: str) -> float:
    return float((date.fromisoformat(iso_date) - MJD2000_ORIGIN).days)


def validate_historical_mission(mission: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one historical mission's flown encounter dates through OrbitOpt's
    ``GravityAssist`` model and return the computed vs published launch C3 residual."""
    dates = [_mjd2000_from_iso(d) for d in mission["encounter_dates_utc"]]
    legs = [b - a for a, b in zip(dates, dates[1:])]
    seq = tuple(mission["sequence"])
    n_flybys = len(seq) - 2
    problem = GravityAssist(
        id=str(mission["id"]),
        sequence=seq,
        launch_window=(dates[0] - 1.0, dates[0] + 1.0),
        leg_days=tuple((max(1.0, dt - 1.0), dt + 1.0) for dt in legs),
        flyby_min_radius_km=tuple(1000.0 for _ in range(n_flybys)),
        flyby_penalty_km_s_per_km=tuple(0.0 for _ in range(n_flybys)),
        arrival_pericentre_km=10000.0,
        arrival_eccentricity=0.5,
    )
    traj = problem.evaluate([dates[0], *legs])
    computed_c3 = (traj.launch_dv_m_s / 1000.0) ** 2
    published_c3 = float(mission["published_launch_c3_km2_s2"])
    tol = float(mission["launch_c3_tolerance_km2_s2"])
    residual = computed_c3 - published_c3
    # Missions with large deep-space manoeuvres (e.g. Juno 730 m/s DSM) have wider
    # patched-conic residuals because Lambert legs have no mid-course impulse.
    return {
        "id": mission["id"],
        "name": mission["name"],
        "sequence": seq,
        "published_c3_km2_s2": published_c3,
        "computed_c3_km2_s2": computed_c3,
        "residual_km2_s2": residual,
        "tolerance_km2_s2": tol,
        "deep_space_manoeuvre": bool(mission.get("deep_space_manoeuvre", False)),
        "passed": abs(residual) <= tol,
    }


def validate_all_historical_missions() -> list[dict[str, Any]]:
    """Run :func:`validate_historical_mission` across all packaged historical missions."""
    doc = load_historical_missions()
    return [validate_historical_mission(m) for m in doc["missions"]]


def celestrak_orbital_summary(sat: dict[str, Any]) -> dict[str, Any]:
    """Derive semi-major axis, perigee/apogee altitude and EGM2008 J2 secular RAAN
    precession rate [deg/day] from a CelesTrak GP element record."""
    n_rad_s = float(sat["mean_motion_rev_day"]) * 2.0 * math.pi / SECONDS_PER_DAY
    a_km = (MU_EARTH_KM3_S2 / (n_rad_s ** 2)) ** (1.0 / 3.0)
    ecc = float(sat["eccentricity"])
    inc_rad = math.radians(float(sat["inclination_deg"]))
    perigee_km = a_km * (1.0 - ecc) - R_EARTH_EQ_KM
    apogee_km = a_km * (1.0 + ecc) - R_EARTH_EQ_KM
    egm = load_catalog_field("EGM2008_70")
    j2 = egm.j2_unnormalized
    r_eq = egm.radius_m / 1000.0
    p_km = a_km * (1.0 - ecc * ecc)
    raan_dot_rad_s = -1.5 * n_rad_s * j2 * ((r_eq / p_km) ** 2) * math.cos(inc_rad)
    raan_dot_deg_day = math.degrees(raan_dot_rad_s) * SECONDS_PER_DAY
    return {
        "id": sat["id"],
        "object_name": sat["object_name"],
        "regime": sat["regime"],
        "semi_major_axis_km": a_km,
        "perigee_alt_km": perigee_km,
        "apogee_alt_km": apogee_km,
        "inclination_deg": float(sat["inclination_deg"]),
        "j2_raan_rate_deg_day": raan_dot_deg_day,
    }


def compare_ascent_checkpoints(times_s: list[float], altitudes_km: list[float],
                               speeds_m_s: list[float], flight_id: str) -> dict[str, Any]:
    """Interpolate a simulated ascent track at the public reference checkpoint times
    for ``flight_id`` and report altitude and speed residuals honestly."""
    doc = load_falcon9_ascent_reference()
    flight = next((f for f in doc["flights"] if f["id"] == flight_id), None)
    if flight is None:
        raise KeyError(f"unknown reference flight {flight_id!r}")
    if len(times_s) < 2 or len(times_s) != len(altitudes_km) or len(times_s) != len(speeds_m_s):
        raise ValueError("times_s, altitudes_km and speeds_m_s must have matching lengths >= 2")

    def _interp(xs: list[float], ys: list[float], x: float) -> float:
        if x <= xs[0]:
            return float(ys[0])
        if x >= xs[-1]:
            return float(ys[-1])
        for i in range(len(xs) - 1):
            if xs[i] <= x <= xs[i + 1]:
                span = xs[i + 1] - xs[i]
                w = 0.0 if span <= 0.0 else (x - xs[i]) / span
                return float(ys[i] + w * (ys[i + 1] - ys[i]))
        return float(ys[-1])

    rows = []
    for cp in flight["checkpoints"]:
        t = float(cp["t_s"])
        sim_alt = _interp(times_s, altitudes_km, t)
        sim_spd = _interp(times_s, speeds_m_s, t)
        d_alt = sim_alt - float(cp["altitude_km"])
        d_spd = sim_spd - float(cp["speed_rel_m_s"])
        rows.append({
            "event": cp["event"],
            "t_s": t,
            "ref_altitude_km": float(cp["altitude_km"]),
            "sim_altitude_km": sim_alt,
            "altitude_residual_km": d_alt,
            "ref_speed_m_s": float(cp["speed_rel_m_s"]),
            "sim_speed_m_s": sim_spd,
            "speed_residual_m_s": d_spd,
            "within_tolerance": abs(d_alt) <= float(cp["tol_altitude_km"]) and abs(d_spd) <= float(cp["tol_speed_m_s"]),
        })
    return {
        "flight_id": flight_id,
        "checkpoints": rows,
        "all_within_tolerance": all(r["within_tolerance"] for r in rows),
    }


def _gp_to_gcrs_state(sat: dict[str, Any], mu_m3_s2: float) -> tuple[list[float], list[float], float]:
    """Convert a CelesTrak GP mean-element record to an initial GCRS Cartesian
    state ``(r_m, v_m_s, t_mjd2000)`` for numerical propagation checks."""
    n_rad_s = float(sat["mean_motion_rev_day"]) * 2.0 * math.pi / SECONDS_PER_DAY
    a_m = (mu_m3_s2 / (n_rad_s ** 2)) ** (1.0 / 3.0)
    e = float(sat["eccentricity"])
    inc = math.radians(float(sat["inclination_deg"]))
    raan = math.radians(float(sat["ra_of_asc_node_deg"]))
    argp = math.radians(float(sat["arg_of_pericenter_deg"]))
    mean_anom = math.radians(float(sat["mean_anomaly_deg"]))
    ecc_anom = mean_anom
    for _ in range(16):
        step = (ecc_anom - e * math.sin(ecc_anom) - mean_anom) / (1.0 - e * math.cos(ecc_anom))
        ecc_anom -= step
        if abs(step) < 1e-13:
            break
    cos_e, sin_e = math.cos(ecc_anom), math.sin(ecc_anom)
    sqrt_1me2 = math.sqrt(1.0 - e * e)
    r_orb_x = a_m * (cos_e - e)
    r_orb_y = a_m * sqrt_1me2 * sin_e
    r_mag = a_m * (1.0 - e * cos_e)
    fac = math.sqrt(mu_m3_s2 * a_m) / r_mag
    v_orb_x = -fac * sin_e
    v_orb_y = fac * sqrt_1me2 * cos_e
    co, so = math.cos(raan), math.sin(raan)
    cw, sw = math.cos(argp), math.sin(argp)
    ci, si = math.cos(inc), math.sin(inc)
    px, py, pz = co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si
    qx, qy, qz = -co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si
    r_m = [px * r_orb_x + qx * r_orb_y, py * r_orb_x + qy * r_orb_y, pz * r_orb_x + qz * r_orb_y]
    v_m_s = [px * v_orb_x + qx * v_orb_y, py * v_orb_x + qy * v_orb_y, pz * v_orb_x + qz * v_orb_y]
    dt = datetime.fromisoformat(str(sat["epoch_utc"]).replace("Z", "+00:00"))
    epoch_mjd2000 = (dt.replace(tzinfo=None) - datetime(2000, 1, 1)).total_seconds() / SECONDS_PER_DAY
    return r_m, v_m_s, epoch_mjd2000


def propagate_celestrak_egm2008(sat: dict[str, Any], *, duration_s: float = 86400.0,
                                degree: int = 8) -> dict[str, Any]:
    """Numerically propagate a live CelesTrak GP satellite state in 3D under
    OrbitOpt's ``EGM2008_70`` spherical-harmonic gravity field (truncated to
    ``degree``) and measure the simulated secular RAAN precession rate [deg/day]."""
    import numpy as np
    from scipy.integrate import solve_ivp

    field = load_catalog_field("EGM2008_70").truncated(degree)
    model = SphericalHarmonicGravityModel(field=field, field_id=f"EGM2008_{degree}", model_id="real-world-pod")
    r0, v0, t0_mjd = _gp_to_gcrs_state(sat, field.gm_m3_s2)

    def _rhs(t_s: float, y: np.ndarray) -> np.ndarray:
        acc = model.acceleration(EnvironmentSample(
            frame="GCRS", r_m=(float(y[0]), float(y[1]), float(y[2])),
            v_m_s=(float(y[3]), float(y[4]), float(y[5])),
            t_mjd2000=t0_mjd + t_s / SECONDS_PER_DAY,
        ))
        return np.array([y[3], y[4], y[5], acc[0], acc[1], acc[2]], dtype=float)

    sol = solve_ivp(_rhs, (0.0, float(duration_s)), np.array([*r0, *v0], dtype=float),
                    method="DOP853", rtol=1e-10, atol=1e-7)
    if not sol.success:
        raise RuntimeError(f"EGM2008 propagation failed for {sat['id']}: {sol.message}")

    def _raan_deg(state: np.ndarray) -> float:
        h = np.cross(state[:3], state[3:])
        return math.degrees(math.atan2(h[0], -h[1])) % 360.0

    raan0 = _raan_deg(sol.y[:, 0])
    raan1 = _raan_deg(sol.y[:, -1])
    delta_raan = ((raan1 - raan0 + 180.0) % 360.0) - 180.0
    measured_rate = delta_raan / (float(duration_s) / SECONDS_PER_DAY)
    analytic = celestrak_orbital_summary(sat)
    return {
        "id": sat["id"],
        "degree": degree,
        "duration_s": float(duration_s),
        "analytic_raan_rate_deg_day": analytic["j2_raan_rate_deg_day"],
        "propagated_raan_rate_deg_day": measured_rate,
        "rate_diff_deg_day": measured_rate - analytic["j2_raan_rate_deg_day"],
    }


__all__ = [
    "celestrak_orbital_summary",
    "compare_ascent_checkpoints",
    "load_celestrak_reference",
    "load_falcon9_ascent_reference",
    "load_historical_missions",
    "propagate_celestrak_egm2008",
    "validate_all_historical_missions",
    "validate_historical_mission",
]
