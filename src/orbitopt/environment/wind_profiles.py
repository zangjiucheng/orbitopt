"""Seasonal upper-air wind climatology for global launch sites.

Provides altitude-indexed wind speed and meteorological direction profiles
(0 - 60 km) sourced from NASA Terrestrial Environment Guidelines
(TM-2008-215633), Range Reference Atmospheres and radiosonde climatology
(``orbitopt/data/atmosphere/launch_site_winds.yaml``).

Profiles interpolate linearly in vector (east/north) components rather than
azimuth angles so wrap-around across north never introduces spurious shears,
and export directly to OpenTsiolkovsky v1.0.0's ``wind.profile`` format.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

DATA_RESOURCE = "data/atmosphere/launch_site_winds.yaml"


@dataclass(frozen=True)
class WindLevel:
    """One altitude node: altitude [m MSL], speed [m/s], meteorological direction
    [deg clockwise from north, blowing FROM]."""

    altitude_m: float
    speed_mps: float
    direction_deg: float

    @property
    def velocity_en_mps(self) -> tuple[float, float]:
        """Air-parcel motion vector ``(east_mps, north_mps)`` blowing TOWARD."""
        rad = math.radians(self.direction_deg)
        return (-self.speed_mps * math.sin(rad), -self.speed_mps * math.cos(rad))


@dataclass(frozen=True)
class WindProfile:
    """One seasonal upper-air wind profile for a launch site."""

    site_id: str
    site_name: str
    season: str
    description: str
    provenance: str
    source: str
    accuracy: str
    as_of: str
    levels: tuple[WindLevel, ...]

    def peak_wind(self) -> WindLevel:
        """Return the altitude level with the highest wind speed."""
        return max(self.levels, key=lambda lv: lv.speed_mps)

    def to_opentsiolkovsky_wind(self) -> dict[str, Any]:
        """Format as an OpenTsiolkovsky v1.0.0 ``wind`` configuration block."""
        return {
            "profile": [
                [lv.altitude_m, lv.speed_mps, lv.direction_deg] for lv in self.levels
            ]
        }


def _parse_catalog(doc: dict[str, Any]) -> dict[str, dict[str, WindProfile]]:
    out: dict[str, dict[str, WindProfile]] = {}
    for site_id, sdoc in doc["sites"].items():
        profiles: dict[str, WindProfile] = {}
        for season, pdoc in sdoc["profiles"].items():
            levels = tuple(
                WindLevel(float(row[0]), float(row[1]), float(row[2]))
                for row in pdoc["levels"]
            )
            if len(levels) < 2:
                raise ValueError(f"{site_id}/{season}: wind profile needs at least 2 levels")
            if any(b.altitude_m <= a.altitude_m for a, b in zip(levels, levels[1:])):
                raise ValueError(f"{site_id}/{season}: wind profile altitudes must strictly increase")
            profiles[season] = WindProfile(
                site_id=str(site_id),
                site_name=str(sdoc["name"]),
                season=str(season),
                description=str(pdoc.get("description", "")),
                provenance=str(sdoc["provenance"]),
                source=str(sdoc["source"]),
                accuracy=str(sdoc.get("accuracy", "")),
                as_of=str(sdoc.get("as_of", "")),
                levels=levels,
            )
        out[str(site_id)] = profiles
    return out


@lru_cache(maxsize=1)
def _default_catalog() -> dict[str, dict[str, WindProfile]]:
    text = resources.files("orbitopt").joinpath(DATA_RESOURCE).read_text(encoding="utf-8")
    return _parse_catalog(yaml.safe_load(text))


def load_wind_profiles(path: Path | str | None = None) -> dict[str, dict[str, WindProfile]]:
    """Load the packaged (or a custom) launch-site upper-air wind catalog."""
    if path is None:
        return _default_catalog()
    return _parse_catalog(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def get_wind_profile(site_id: str, season: str = "winter_mean") -> WindProfile:
    """Fetch a seasonal wind profile for ``site_id`` (falls back to ``annual_mean``
    when the site has a single equatorial profile and ``season`` is omitted)."""
    cat = _default_catalog()
    key = site_id.strip().lower()
    if key not in cat:
        raise KeyError(f"no wind profile for site {site_id!r} (have: {', '.join(sorted(cat))})")
    seasons = cat[key]
    if season in seasons:
        return seasons[season]
    if season == "winter_mean" and "annual_mean" in seasons:
        return seasons["annual_mean"]
    raise KeyError(f"{site_id}: no season {season!r} (have: {', '.join(sorted(seasons))})")


def interpolate_wind(profile: WindProfile, altitude_m: float) -> tuple[float, float, float, float]:
    """Interpolate wind at ``altitude_m`` [m MSL] in north/east vector components
    (clamped at boundaries).

    Returns ``(speed_mps, from_direction_deg, east_mps, north_mps)`` where
    ``(east_mps, north_mps)`` is the air velocity vector blowing TOWARD.
    """
    levels = profile.levels
    h = float(altitude_m)
    if h <= levels[0].altitude_m:
        e, n = levels[0].velocity_en_mps
        return levels[0].speed_mps, levels[0].direction_deg, e, n
    if h >= levels[-1].altitude_m:
        e, n = levels[-1].velocity_en_mps
        return levels[-1].speed_mps, levels[-1].direction_deg, e, n
    for lo, hi in zip(levels, levels[1:]):
        if lo.altitude_m <= h <= hi.altitude_m:
            w = (h - lo.altitude_m) / (hi.altitude_m - lo.altitude_m)
            e0, n0 = lo.velocity_en_mps
            e1, n1 = hi.velocity_en_mps
            e = e0 + w * (e1 - e0)
            n = n0 + w * (n1 - n0)
            speed = math.hypot(e, n)
            from_deg = (math.degrees(math.atan2(-e, -n)) % 360.0) if speed > 1e-12 else 0.0
            return speed, from_deg, e, n
    e, n = levels[-1].velocity_en_mps
    return levels[-1].speed_mps, levels[-1].direction_deg, e, n


__all__ = [
    "DATA_RESOURCE",
    "WindLevel",
    "WindProfile",
    "get_wind_profile",
    "interpolate_wind",
    "load_wind_profiles",
]
