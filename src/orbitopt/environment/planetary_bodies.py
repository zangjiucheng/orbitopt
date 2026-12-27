"""Solar-system planetary physical, atmospheric, ring, radiation and moon reference data.

Loads ``orbitopt/data/planetary_bodies.yaml`` validated against
``orbitopt/schemas/planetary-bodies-1.0.json`` and provides flyby/insertion
hazard checks (atmospheric entry, main ring-plane crossing, and intense
trapped-radiation belt passage).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import jsonschema
import yaml

DATA_RESOURCE = "data/planetary_bodies.yaml"
SCHEMA_RESOURCE = "schemas/planetary-bodies-1.0.json"


@dataclass(frozen=True)
class NaturalSatellite:
    """One major natural satellite of a planet."""

    id: str
    name: str
    semi_major_axis_km: float
    period_days: float
    radius_km: float
    gm_km3_s2: float


@dataclass(frozen=True)
class PlanetaryBody:
    """Physical, atmospheric, ring and radiation-belt parameters of one planet."""

    key: str
    name: str
    equatorial_radius_km: float
    gm_km3_s2: float
    j2: float
    rotation_period_h: float
    obliquity_deg: float
    entry_interface_km: float
    surface_pressure_bar: float | None
    scale_height_km: float | None
    main_ring_outer_radius_km: float | None
    radiation_belt_outer_radii: float | None
    moons: tuple[NaturalSatellite, ...]
    provenance: str
    source: str
    as_of: str

    def check_flyby_hazards(self, pericentre_altitude_km: float) -> list[str]:
        """Return human-readable hazard warnings for a pericentre altitude [km]
        above the body's equatorial radius."""
        warnings: list[str] = []
        r_peri_km = self.equatorial_radius_km + float(pericentre_altitude_km)
        if pericentre_altitude_km <= 0.0:
            warnings.append(f"{self.name}: pericentre impacts surface (alt {pericentre_altitude_km:.1f} km)")
        elif self.entry_interface_km > 0.0 and pericentre_altitude_km < self.entry_interface_km:
            warnings.append(
                f"{self.name}: pericentre {pericentre_altitude_km:.1f} km enters atmosphere "
                f"(< {self.entry_interface_km:.1f} km entry interface)"
            )
        if self.main_ring_outer_radius_km is not None and r_peri_km <= self.main_ring_outer_radius_km:
            warnings.append(
                f"{self.name}: pericentre radius {r_peri_km:,.0f} km crosses main ring zone "
                f"(<= {self.main_ring_outer_radius_km:,.0f} km)"
            )
        if self.radiation_belt_outer_radii is not None:
            r_rad_km = self.radiation_belt_outer_radii * self.equatorial_radius_km
            if r_peri_km <= r_rad_km:
                warnings.append(
                    f"{self.name}: pericentre {r_peri_km / self.equatorial_radius_km:.2f} R_p passes through "
                    f"trapped radiation belt (<= {self.radiation_belt_outer_radii:.1f} R_p)"
                )
        return warnings


@lru_cache(maxsize=1)
def _schema() -> dict[str, Any]:
    return json.loads(resources.files("orbitopt").joinpath(SCHEMA_RESOURCE).read_text(encoding="utf-8"))


def _parse_bodies(data: dict[str, Any]) -> dict[str, PlanetaryBody]:
    jsonschema.validate(instance=data, schema=_schema())
    out: dict[str, PlanetaryBody] = {}
    for key, b in data["bodies"].items():
        moons = tuple(
            NaturalSatellite(
                id=str(m["id"]),
                name=str(m["name"]),
                semi_major_axis_km=float(m["semi_major_axis_km"]),
                period_days=float(m["period_days"]),
                radius_km=float(m["radius_km"]),
                gm_km3_s2=float(m["gm_km3_s2"]),
            )
            for m in b.get("moons", ())
        )
        out[str(key)] = PlanetaryBody(
            key=str(key),
            name=str(b["name"]),
            equatorial_radius_km=float(b["equatorial_radius_km"]),
            gm_km3_s2=float(b["gm_km3_s2"]),
            j2=float(b["j2"]),
            rotation_period_h=float(b["rotation_period_h"]),
            obliquity_deg=float(b["obliquity_deg"]),
            entry_interface_km=float(b["entry_interface_km"]),
            surface_pressure_bar=b.get("surface_pressure_bar"),
            scale_height_km=b.get("scale_height_km"),
            main_ring_outer_radius_km=b.get("main_ring_outer_radius_km"),
            radiation_belt_outer_radii=b.get("radiation_belt_outer_radii"),
            moons=moons,
            provenance=str(b["provenance"]),
            source=str(b["source"]),
            as_of=str(b["as_of"]),
        )
    return out


@lru_cache(maxsize=1)
def _default_bodies() -> dict[str, PlanetaryBody]:
    text = resources.files("orbitopt").joinpath(DATA_RESOURCE).read_text(encoding="utf-8")
    return _parse_bodies(yaml.safe_load(text))


def load_planetary_bodies(path: Path | str | None = None) -> dict[str, PlanetaryBody]:
    """Load and schema-validate the packaged (or custom) planetary body database."""
    if path is None:
        return dict(_default_bodies())
    return _parse_bodies(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def get_planetary_body(name: str) -> PlanetaryBody:
    """Look up a planet in the packaged database (case-insensitive)."""
    key = name.strip().lower()
    db = _default_bodies()
    if key in db:
        return db[key]
    raise KeyError(f"unknown planetary body {name!r} (known: {', '.join(sorted(db))})")


__all__ = [
    "DATA_RESOURCE",
    "NaturalSatellite",
    "PlanetaryBody",
    "SCHEMA_RESOURCE",
    "get_planetary_body",
    "load_planetary_bodies",
]
