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


__all__ = [
    "AU_KM",
    "CATALOG_RESOURCE",
    "JD_MJD2000_ZERO",
    "MU_SUN_KM3_S2",
    "SmallBody",
    "SmallBodyCatalog",
    "SmallBodyOrbit",
    "SmallBodyPhysical",
    "get_small_body",
    "load_small_bodies",
    "small_body_state",
]
