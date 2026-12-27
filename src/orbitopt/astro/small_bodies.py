"""Real small-body (asteroid and comet) catalog sourced from NASA/JPL SBDB.

The packaged catalog (``orbitopt/data/small_bodies.json``) carries osculating
J2000 ecliptic orbital elements and physical parameters retrieved from the
NASA/JPL Small-Body Database API (``https://ssd-api.jpl.nasa.gov/sbdb.api``),
with SHA-256 digests of every raw API response recorded alongside each body.

    from orbitopt.astro.small_bodies import get_small_body, small_body_state
    apophis = get_small_body("apophis")
    r_km, v_km_s = small_body_state(apophis, 10695.5)  # 2029-04-13 close approach

Stdlib only: propagates two-body heliocentric Keplerian motion in ECLIPJ2000
from the catalog's osculating epoch. Suitable for mission planning, porkchop
screening and tour targeting; high-precision close-approach analysis should
propagate with planetary perturbations (e.g. TudatPy/SPICE).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

#: Standard gravitational parameter of the Sun [km^3/s^2] (JPL DE440).
MU_SUN_KM3_S2 = 1.3271244004127942e11
#: IAU 2012 exact astronomical unit [km].
AU_KM = 149597870.7
#: Julian day of MJD2000 = 0 (2000-01-01 00:00:00 TDB/UTC label).
JD_MJD2000_ZERO = 2451544.5
SECONDS_PER_DAY = 86400.0
CATALOG_RESOURCE = "data/small_bodies.json"


@dataclass(frozen=True)
class SmallBodyOrbit:
    """Osculating heliocentric Keplerian elements in ECLIPJ2000."""

    epoch_jd: float
    equinox: str
    a_au: float
    e: float
    i_deg: float
    om_deg: float
    w_deg: float
    ma_deg: float
    q_au: float
    period_days: float
    source: str
    solution_id: str


@dataclass(frozen=True)
class SmallBodyPhysical:
    """Published physical parameters (None when not measured in SBDB)."""

    diameter_km: float | None
    gm_km3_s2: float | None
    h_mag: float | None
    albedo: float | None
    rot_per_h: float | None
    spec_b: str | None
    spec_t: str | None


@dataclass(frozen=True)
class SmallBody:
    """One catalogued asteroid or comet with JPL SBDB provenance."""

    id: str
    des: str
    fullname: str
    spkid: str
    kind: str
    neo: bool
    pha: bool
    orbit_class: str
    mission_context: str
    orbit: SmallBodyOrbit
    physical: SmallBodyPhysical
    source_url: str
    raw_sha256: str


@dataclass(frozen=True)
class SmallBodyCatalog:
    """Loaded JPL SBDB small-body catalog."""

    schema_version: str
    source: str
    source_url: str
    license: str
    retrieved_on: str
    bodies: tuple[SmallBody, ...]

    def __len__(self) -> int:
        return len(self.bodies)

    def __iter__(self):
        return iter(self.bodies)

    def ids(self) -> tuple[str, ...]:
        """Sorted catalog identifiers."""
        return tuple(body.id for body in self.bodies)

    def get(self, name: str) -> SmallBody:
        """Look up by id, designation, SPK-ID or substring of fullname (case-insensitive)."""
        needle = name.strip().lower()
        for body in self.bodies:
            if needle in (body.id.lower(), body.des.lower(), body.spkid.lower(), body.fullname.lower()):
                return body
        for body in self.bodies:
            if needle and needle in body.fullname.lower():
                return body
        raise KeyError(f"unknown small body {name!r} (known: {', '.join(self.ids())})")


def _parse_body(doc: dict[str, Any]) -> SmallBody:
    orb = doc["orbit"]
    phys = doc["physical"]
    raw = doc["raw_response"]
    return SmallBody(
        id=str(doc["id"]),
        des=str(doc["des"]),
        fullname=str(doc["fullname"]),
        spkid=str(doc["spkid"]),
        kind=str(doc["kind"]),
        neo=bool(doc["neo"]),
        pha=bool(doc["pha"]),
        orbit_class=str(doc["orbit_class"]),
        mission_context=str(doc["mission_context"]),
        orbit=SmallBodyOrbit(
            epoch_jd=float(orb["epoch_jd"]),
            equinox=str(orb["equinox"]),
            a_au=float(orb["a_au"]),
            e=float(orb["e"]),
            i_deg=float(orb["i_deg"]),
            om_deg=float(orb["om_deg"]),
            w_deg=float(orb["w_deg"]),
            ma_deg=float(orb["ma_deg"]),
            q_au=float(orb["q_au"]),
            period_days=float(orb["period_days"]),
            source=str(orb["source"]),
            solution_id=str(orb["solution_id"]),
        ),
        physical=SmallBodyPhysical(
            diameter_km=phys.get("diameter_km"),
            gm_km3_s2=phys.get("gm_km3_s2"),
            h_mag=phys.get("h_mag"),
            albedo=phys.get("albedo"),
            rot_per_h=phys.get("rot_per_h"),
            spec_b=phys.get("spec_B"),
            spec_t=phys.get("spec_T"),
        ),
        source_url=str(raw["url"]),
        raw_sha256=str(raw["sha256"]),
    )


def load_small_bodies(path: Path | str | None = None) -> SmallBodyCatalog:
    """Load the packaged (or a custom) JPL SBDB small-body catalog."""
    if path is None:
        return _default_catalog()
    raw = Path(path).read_text(encoding="utf-8")
    return _catalog_from_dict(json.loads(raw))


@lru_cache(maxsize=1)
def _default_catalog() -> SmallBodyCatalog:
    raw = resources.files("orbitopt").joinpath(CATALOG_RESOURCE).read_text(encoding="utf-8")
    return _catalog_from_dict(json.loads(raw))


def _catalog_from_dict(doc: dict[str, Any]) -> SmallBodyCatalog:
    return SmallBodyCatalog(
        schema_version=str(doc["schema_version"]),
        source=str(doc["source"]),
        source_url=str(doc["source_url"]),
        license=str(doc["license"]),
        retrieved_on=str(doc["retrieved_on"]),
        bodies=tuple(_parse_body(entry) for entry in doc["bodies"]),
    )


def get_small_body(name: str) -> SmallBody:
    """Look up a body in the packaged JPL SBDB catalog."""
    return _default_catalog().get(name)


def small_body_state(body: SmallBody | str, mjd2000: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Two-body heliocentric position [km] and velocity [km/s] in ECLIPJ2000 at ``mjd2000``."""
    target = get_small_body(body) if isinstance(body, str) else body
    orb = target.orbit
    a_km = orb.a_au * AU_KM
    e = orb.e
    if not (a_km > 0.0 and 0.0 <= e < 1.0):
        raise ValueError(f"{target.id}: only elliptical orbits are supported (a={orb.a_au}, e={e})")
    n_rad_s = math.sqrt(MU_SUN_KM3_S2 / (a_km ** 3))
    dt_s = ((float(mjd2000) + JD_MJD2000_ZERO) - orb.epoch_jd) * SECONDS_PER_DAY
    mean_anom = (math.radians(orb.ma_deg) + n_rad_s * dt_s) % (2.0 * math.pi)
    ecc_anom = mean_anom if e < 0.8 else math.pi
    for _ in range(32):
        step = (ecc_anom - e * math.sin(ecc_anom) - mean_anom) / (1.0 - e * math.cos(ecc_anom))
        ecc_anom -= step
        if abs(step) < 1e-13:
            break
    cos_e, sin_e = math.cos(ecc_anom), math.sin(ecc_anom)
    sqrt_1me2 = math.sqrt(1.0 - e * e)
    r_orb_x = a_km * (cos_e - e)
    r_orb_y = a_km * sqrt_1me2 * sin_e
    r_mag = a_km * (1.0 - e * cos_e)
    fac = math.sqrt(MU_SUN_KM3_S2 * a_km) / r_mag
    v_orb_x = -fac * sin_e
    v_orb_y = fac * sqrt_1me2 * cos_e

    inc = math.radians(orb.i_deg)
    node = math.radians(orb.om_deg)
    arg = math.radians(orb.w_deg)
    co, so = math.cos(node), math.sin(node)
    cw, sw = math.cos(arg), math.sin(arg)
    ci, si = math.cos(inc), math.sin(inc)

    px, py, pz = co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si
    qx, qy, qz = -co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si

    pos = (px * r_orb_x + qx * r_orb_y, py * r_orb_x + qy * r_orb_y, pz * r_orb_x + qz * r_orb_y)
    vel = (px * v_orb_x + qx * v_orb_y, py * v_orb_x + qy * v_orb_y, pz * v_orb_x + qz * v_orb_y)
    return pos, vel


def _earth_state_eclipj2000(mjd2000: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Earth-Moon barycenter heliocentric state [km, km/s] in ECLIPJ2000
    (Standish 1992 Table 1, 1800-2050)."""
    t_cy = (float(mjd2000) - 0.5) / 36525.0
    a_km = (1.00000261 + 0.00000562 * t_cy) * AU_KM
    e = 0.01671123 - 0.00004392 * t_cy
    inc = math.radians(-0.00001531 - 0.01294668 * t_cy)
    l_deg = 100.46457166 + 35999.37244981 * t_cy
    wbar_deg = 102.93768193 + 0.32327364 * t_cy
    node = 0.0
    arg = math.radians(wbar_deg)
    mean_anom = math.radians(l_deg - wbar_deg) % (2.0 * math.pi)
    ecc_anom = mean_anom
    for _ in range(16):
        step = (ecc_anom - e * math.sin(ecc_anom) - mean_anom) / (1.0 - e * math.cos(ecc_anom))
        ecc_anom -= step
        if abs(step) < 1e-13:
            break
    cos_e, sin_e = math.cos(ecc_anom), math.sin(ecc_anom)
    sqrt_1me2 = math.sqrt(1.0 - e * e)
    r_orb_x = a_km * (cos_e - e)
    r_orb_y = a_km * sqrt_1me2 * sin_e
    r_mag = a_km * (1.0 - e * cos_e)
    fac = math.sqrt(MU_SUN_KM3_S2 * a_km) / r_mag
    v_orb_x = -fac * sin_e
    v_orb_y = fac * sqrt_1me2 * cos_e
    co, so = math.cos(node), math.sin(node)
    cw, sw = math.cos(arg), math.sin(arg)
    ci, si = math.cos(inc), math.sin(inc)
    px, py, pz = co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si
    qx, qy, qz = -co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si
    pos = (px * r_orb_x + qx * r_orb_y, py * r_orb_x + qy * r_orb_y, pz * r_orb_x + qz * r_orb_y)
    vel = (px * v_orb_x + qx * v_orb_y, py * v_orb_x + qy * v_orb_y, pz * v_orb_x + qz * v_orb_y)
    return pos, vel


def _stumpff_c(z: float) -> float:
    if z > 1e-6:
        s = math.sqrt(z)
        return (1.0 - math.cos(s)) / z
    if z < -1e-6:
        s = math.sqrt(-z)
        return (math.cosh(s) - 1.0) / (-z)
    return 0.5 - z / 24.0 + (z * z) / 720.0


def _stumpff_s(z: float) -> float:
    if z > 1e-6:
        s = math.sqrt(z)
        return (s - math.sin(s)) / (s * s * s)
    if z < -1e-6:
        s = math.sqrt(-z)
        return (math.sinh(s) - s) / (s * s * s)
    return 1.0 / 6.0 - z / 120.0 + (z * z) / 5040.0


def _lambert_prograde(r1: tuple[float, float, float], r2: tuple[float, float, float],
                      tof_s: float, mu: float = MU_SUN_KM3_S2) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Zero-revolution prograde universal-variable Lambert solver (km, s)."""
    r1_m = math.sqrt(r1[0] ** 2 + r1[1] ** 2 + r1[2] ** 2)
    r2_m = math.sqrt(r2[0] ** 2 + r2[1] ** 2 + r2[2] ** 2)
    dot = r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2]
    cross_z = r1[0] * r2[1] - r1[1] * r2[0]
    cos_dnu = max(-1.0, min(1.0, dot / (r1_m * r2_m)))
    dnu = math.acos(cos_dnu) if cross_z >= 0.0 else (2.0 * math.pi - math.acos(cos_dnu))
    sin_dnu = math.sin(dnu)
    if abs(sin_dnu) < 1e-12:
        raise ValueError("degenerate 0 or 180 deg Lambert transfer")
    a_param = sin_dnu * math.sqrt(r1_m * r2_m / (1.0 - cos_dnu))

    def _y(z: float) -> float:
        c = _stumpff_c(z)
        s = _stumpff_s(z)
        return r1_m + r2_m + a_param * (z * s - 1.0) / math.sqrt(c)

    def _tof(z: float) -> float:
        y = _y(z)
        if y <= 0.0:
            return -1.0
        c = _stumpff_c(z)
        s = _stumpff_s(z)
        chi = math.sqrt(y / c)
        return (chi ** 3 * s + a_param * math.sqrt(y)) / math.sqrt(mu)

    # Bracket z in (-4*pi^2, 4*pi^2)
    lo, hi = -20.0, 4.0 * math.pi * math.pi - 1e-6
    while _y(lo) <= 0.0 and lo < hi:
        lo += 0.5
    if _tof(lo) > tof_s:
        lo = -50.0
        while _y(lo) <= 0.0:
            lo += 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _y(mid) <= 0.0:
            lo = mid
            continue
        t_mid = _tof(mid)
        if abs(t_mid - tof_s) / tof_s < 1e-11:
            lo = hi = mid
            break
        if t_mid < tof_s:
            lo = mid
        else:
            hi = mid
    z = 0.5 * (lo + hi)
    y = _y(z)
    f = 1.0 - y / r1_m
    g = a_param * math.sqrt(y / mu)
    g_dot = 1.0 - y / r2_m
    v1 = tuple((r2[i] - f * r1[i]) / g for i in range(3))
    v2 = tuple((g_dot * r2[i] - r1[i]) / g for i in range(3))
    return v1, v2


@dataclass(frozen=True)
class SmallBodyTransfer:
    """One ballistic Earth-to-small-body Lambert transfer."""

    body_id: str
    fullname: str
    launch_mjd2000: float
    arrival_mjd2000: float
    tof_days: float
    v_inf_launch_km_s: float
    c3_km2_s2: float
    v_inf_arrival_km_s: float

    @property
    def total_v_inf_km_s(self) -> float:
        """Sum of departure and arrival hyperbolic excess speeds [km/s]."""
        return self.v_inf_launch_km_s + self.v_inf_arrival_km_s


def plan_small_body_transfer(body: SmallBody | str, launch_mjd2000: float,
                             tof_days: float) -> SmallBodyTransfer:
    """Compute a direct prograde ballistic transfer from Earth to ``body``
    departing at ``launch_mjd2000`` for ``tof_days`` days."""
    target = get_small_body(body) if isinstance(body, str) else body
    if tof_days <= 0.0:
        raise ValueError("tof_days must be positive")
    arr = float(launch_mjd2000) + float(tof_days)
    r_e, v_e = _earth_state_eclipj2000(float(launch_mjd2000))
    r_t, v_t = small_body_state(target, arr)
    v1, v2 = _lambert_prograde(r_e, r_t, float(tof_days) * SECONDS_PER_DAY)
    v_inf_dep = math.sqrt(sum((v1[i] - v_e[i]) ** 2 for i in range(3)))
    v_inf_arr = math.sqrt(sum((v2[i] - v_t[i]) ** 2 for i in range(3)))
    return SmallBodyTransfer(
        body_id=target.id,
        fullname=target.fullname,
        launch_mjd2000=float(launch_mjd2000),
        arrival_mjd2000=arr,
        tof_days=float(tof_days),
        v_inf_launch_km_s=v_inf_dep,
        c3_km2_s2=v_inf_dep * v_inf_dep,
        v_inf_arrival_km_s=v_inf_arr,
    )


def search_small_body_window(body: SmallBody | str, launch_start_mjd2000: float,
                             launch_end_mjd2000: float, tof_min_days: float,
                             tof_max_days: float, *, launch_steps: int = 25,
                             tof_steps: int = 25,
                             objective: str = "rendezvous") -> SmallBodyTransfer:
    """Grid-search a launch-date / time-of-flight porkchop window for ``body``.

    ``objective`` may be ``"rendezvous"`` (minimises ``v_inf_launch + v_inf_arrival``)
    or ``"flyby"`` (minimises launch ``c3_km2_s2``).
    """
    target = get_small_body(body) if isinstance(body, str) else body
    if objective not in ("rendezvous", "flyby"):
        raise ValueError(f"unknown objective {objective!r}; use 'rendezvous' or 'flyby'")
    best: SmallBodyTransfer | None = None
    best_score = math.inf
    for i in range(max(1, launch_steps)):
        frac_l = 0.0 if launch_steps <= 1 else i / (launch_steps - 1)
        t0 = launch_start_mjd2000 + frac_l * (launch_end_mjd2000 - launch_start_mjd2000)
        for j in range(max(1, tof_steps)):
            frac_t = 0.0 if tof_steps <= 1 else j / (tof_steps - 1)
            tof = tof_min_days + frac_t * (tof_max_days - tof_min_days)
            try:
                cand = plan_small_body_transfer(target, t0, tof)
            except ValueError:
                continue
            score = cand.total_v_inf_km_s if objective == "rendezvous" else cand.c3_km2_s2
            if score < best_score:
                best_score = score
                best = cand
    if best is None:
        raise ValueError(f"no valid Lambert transfer found for {target.id} in window")
    return best


__all__ = [
    "AU_KM",
    "CATALOG_RESOURCE",
    "JD_MJD2000_ZERO",
    "MU_SUN_KM3_S2",
    "SmallBody",
    "SmallBodyCatalog",
    "SmallBodyOrbit",
    "SmallBodyPhysical",
    "SmallBodyTransfer",
    "get_small_body",
    "load_small_bodies",
    "plan_small_body_transfer",
    "search_small_body_window",
    "small_body_state",
]
