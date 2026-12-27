"""Deep-space and Earth-orbit ground station database with rotating-Earth visibility.

Loads the packaged global station catalog (NASA DSN, ESA ESTRACK, CNSA CDSN,
JAXA Misasa, KSAT polar stations, NASA NSN) validated against
``orbitopt/schemas/ground-stations-1.0.json``, and computes true topocentric
azimuth, elevation, slant range, one-way light time and free-space path loss
with Earth rotation (IAU-82 GMST via :mod:`orbitopt.launch.ground_track`).

Because Earth rotates properly between ECI and WGS-84 ECEF, a geostationary
spacecraft remains fixed at constant azimuth and elevation from any station
that sees it (100% visibility over a full 24-hour day).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Sequence

import jsonschema
import numpy as np
import yaml

from orbitopt.launch.ground_track import eci_to_ecef, geodetic_to_ecef

DATA_RESOURCE = "data/ground_stations.yaml"
SCHEMA_RESOURCE = "schemas/ground-stations-1.0.json"
SPEED_OF_LIGHT_M_S = 299_792_458.0


@dataclass(frozen=True)
class GroundStation:
    """One deep-space or near-Earth tracking station."""

    id: str
    name: str
    network: str
    country: str
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    aperture_m: float
    bands: tuple[str, ...]
    min_elevation_deg: float
    provenance: str
    source: str
    as_of: str
    g_over_t_db_k_x: float | None = None
    accuracy: str = ""
    aliases: tuple[str, ...] = ()

    @property
    def ecef_m(self) -> np.ndarray:
        """Station position in WGS-84 ECEF [m]."""
        return geodetic_to_ecef(self.latitude_deg, self.longitude_deg, self.altitude_m)


@dataclass(frozen=True)
class StationLookAngle:
    """Topocentric look angles and link geometry from one station at one epoch."""

    station_id: str
    t_mjd2000: float
    azimuth_deg: float
    elevation_deg: float
    slant_range_m: float
    visible: bool
    one_way_light_time_s: float


def _normalize(name: str) -> str:
    return " ".join(name.replace("_", " ").replace("-", " ").split()).casefold()


@lru_cache(maxsize=1)
def _schema() -> dict[str, Any]:
    return json.loads(resources.files("orbitopt").joinpath(SCHEMA_RESOURCE).read_text(encoding="utf-8"))


class GroundStationDatabase:
    """Indexed collection of :class:`GroundStation` records."""

    def __init__(self, stations: Sequence[GroundStation]):
        self._stations = {s.id: s for s in stations}
        self._index: dict[str, str] = {}
        for s in stations:
            for key in (s.id, s.name, *s.aliases):
                self._index[_normalize(key)] = s.id

    def __len__(self) -> int:
        return len(self._stations)

    def __iter__(self):
        return iter(self._stations.values())

    def names(self) -> list[str]:
        return list(self._stations)

    def by_network(self, network: str) -> list[GroundStation]:
        needle = _normalize(network)
        return [s for s in self._stations.values() if needle in _normalize(s.network)]

    def get(self, name: str) -> GroundStation:
        sid = self._index.get(_normalize(name))
        if sid is None:
            raise KeyError(f"unknown ground station {name!r} (known: {', '.join(self._stations)})")
        return self._stations[sid]

    __getitem__ = get


def load_ground_stations(path: Path | str | None = None) -> GroundStationDatabase:
    """Load and schema-validate the packaged (or custom) ground-station catalog."""
    if path is None:
        return _default_database()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return _parse_database(data)


@lru_cache(maxsize=1)
def _default_database() -> GroundStationDatabase:
    text = resources.files("orbitopt").joinpath(DATA_RESOURCE).read_text(encoding="utf-8")
    return _parse_database(yaml.safe_load(text))


def _parse_database(data: dict[str, Any]) -> GroundStationDatabase:
    jsonschema.validate(instance=data, schema=_schema())
    stations = [
        GroundStation(
            id=str(s["id"]),
            name=str(s["name"]),
            network=str(s["network"]),
            country=str(s["country"]),
            latitude_deg=float(s["latitude_deg"]),
            longitude_deg=float(s["longitude_deg"]),
            altitude_m=float(s["altitude_m"]),
            aperture_m=float(s["aperture_m"]),
            bands=tuple(str(b) for b in s["bands"]),
            min_elevation_deg=float(s["min_elevation_deg"]),
            provenance=str(s["provenance"]),
            source=str(s["source"]),
            as_of=str(s["as_of"]),
            g_over_t_db_k_x=float(s["g_over_t_db_k_x"]) if "g_over_t_db_k_x" in s else None,
            accuracy=str(s.get("accuracy", "")),
            aliases=tuple(str(a) for a in s.get("aliases", ())),
        )
        for s in data["stations"]
    ]
    return GroundStationDatabase(stations)


def get_ground_station(name: str) -> GroundStation:
    """Look up a station in the packaged database by id, name or alias."""
    return _default_database().get(name)


def look_angles_eci(station: GroundStation | str, r_eci_m: Sequence[float],
                    t_mjd2000: float) -> StationLookAngle:
    """Compute topocentric azimuth, elevation, slant range and visibility from
    ``station`` to an Earth-centred inertial state ``r_eci_m`` [m] at UTC
    ``t_mjd2000`` (rotating Earth via IAU-82 GMST)."""
    gs = get_ground_station(station) if isinstance(station, str) else station
    r_ecef = eci_to_ecef(np.asarray(r_eci_m, dtype=float).reshape(1, 3), float(t_mjd2000))[0]
    return look_angles_ecef(gs, r_ecef, float(t_mjd2000))


def look_angles_ecef(station: GroundStation | str, r_ecef_m: Sequence[float],
                     t_mjd2000: float = 0.0) -> StationLookAngle:
    """Compute topocentric look angles from ``station`` to an ECEF position [m]."""
    gs = get_ground_station(station) if isinstance(station, str) else station
    dr = np.asarray(r_ecef_m, dtype=float) - gs.ecef_m
    slant = float(np.linalg.norm(dr))
    if slant <= 0.0:
        return StationLookAngle(gs.id, float(t_mjd2000), 0.0, 90.0, 0.0, True, 0.0)
    lat = math.radians(gs.latitude_deg)
    lon = math.radians(gs.longitude_deg)
    slat, clat = math.sin(lat), math.cos(lat)
    slon, clon = math.sin(lon), math.cos(lon)
    east = -slon * dr[0] + clon * dr[1]
    north = -slat * clon * dr[0] - slat * slon * dr[1] + clat * dr[2]
    up = clat * clon * dr[0] + clat * slon * dr[1] + slat * dr[2]
    elev = math.degrees(math.asin(max(-1.0, min(1.0, up / slant))))
    az = math.degrees(math.atan2(east, north)) % 360.0
    return StationLookAngle(
        station_id=gs.id,
        t_mjd2000=float(t_mjd2000),
        azimuth_deg=az,
        elevation_deg=elev,
        slant_range_m=slant,
        visible=elev >= gs.min_elevation_deg,
        one_way_light_time_s=slant / SPEED_OF_LIGHT_M_S,
    )


def free_space_path_loss_db(distance_m: float, frequency_ghz: float) -> float:
    """Free-space path loss [dB] at ``distance_m`` [m] and carrier ``frequency_ghz`` [GHz]."""
    if distance_m <= 0.0 or frequency_ghz <= 0.0:
        raise ValueError("distance_m and frequency_ghz must be positive")
    wavelength_m = SPEED_OF_LIGHT_M_S / (frequency_ghz * 1.0e9)
    return 20.0 * math.log10(4.0 * math.pi * distance_m / wavelength_m)


__all__ = [
    "DATA_RESOURCE",
    "GroundStation",
    "GroundStationDatabase",
    "SCHEMA_RESOURCE",
    "SPEED_OF_LIGHT_M_S",
    "StationLookAngle",
    "free_space_path_loss_db",
    "get_ground_station",
    "load_ground_stations",
    "look_angles_ecef",
    "look_angles_eci",
]
