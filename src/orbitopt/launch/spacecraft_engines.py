"""Flight-proven spacecraft propulsion and upper-stage engine catalog.

Loads ``orbitopt/data/spacecraft_engines.yaml`` validated against
``orbitopt/schemas/spacecraft-engines-1.0.json`` and provides Tsiolkovsky
propellant sizing, burn-duration estimation and parameter export for
:class:`orbitopt.solve.arrival.ArrivalRequest`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import jsonschema
import yaml

DATA_RESOURCE = "data/spacecraft_engines.yaml"
SCHEMA_RESOURCE = "schemas/spacecraft-engines-1.0.json"
G0_M_S2 = 9.80665


@dataclass(frozen=True)
class SpacecraftEngine:
    """One flight-proven spacecraft thruster or upper-stage engine."""

    key: str
    name: str
    manufacturer: str
    propulsion_type: str
    propellant: str
    thrust_vac_n: float
    isp_vac_s: float
    provenance: str
    source: str
    as_of: str
    dry_mass_kg: float | None = None
    power_w: float | None = None
    flight_heritage: str = ""
    accuracy: str = ""

    @property
    def exhaust_velocity_m_s(self) -> float:
        """Effective vacuum exhaust velocity ``g0 * Isp`` [m/s]."""
        return G0_M_S2 * self.isp_vac_s

    @property
    def mass_flow_kg_s(self) -> float:
        """Propellant mass flow rate at full vacuum thrust [kg/s]."""
        return self.thrust_vac_n / self.exhaust_velocity_m_s

    def propellant_required_kg(self, initial_mass_kg: float, delta_v_m_s: float) -> float:
        """Tsiolkovsky propellant mass [kg] required for ``delta_v_m_s`` from ``initial_mass_kg``."""
        if initial_mass_kg <= 0.0 or delta_v_m_s < 0.0:
            raise ValueError("initial_mass_kg must be positive and delta_v_m_s non-negative")
        return initial_mass_kg * (1.0 - math.exp(-delta_v_m_s / self.exhaust_velocity_m_s))

    def burn_duration_s(self, initial_mass_kg: float, delta_v_m_s: float, *, count: int = 1) -> float:
        """Constant-thrust burn duration [s] using ``count`` identical engines."""
        if count < 1:
            raise ValueError("count must be >= 1")
        prop = self.propellant_required_kg(initial_mass_kg, delta_v_m_s)
        return prop / (count * self.mass_flow_kg_s)

    def to_arrival_kwargs(self, *, count: int = 1) -> dict[str, float]:
        """Return ``{"thrust_n", "isp_s"}`` for ``orbitopt.solve.arrival.ArrivalRequest``."""
        if count < 1:
            raise ValueError("count must be >= 1")
        return {"thrust_n": self.thrust_vac_n * count, "isp_s": self.isp_vac_s}


@lru_cache(maxsize=1)
def _schema() -> dict[str, Any]:
    return json.loads(resources.files("orbitopt").joinpath(SCHEMA_RESOURCE).read_text(encoding="utf-8"))


def _parse_engines(data: dict[str, Any]) -> dict[str, SpacecraftEngine]:
    jsonschema.validate(instance=data, schema=_schema())
    out: dict[str, SpacecraftEngine] = {}
    for key, e in data["engines"].items():
        out[str(key)] = SpacecraftEngine(
            key=str(key),
            name=str(e["name"]),
            manufacturer=str(e["manufacturer"]),
            propulsion_type=str(e["propulsion_type"]),
            propellant=str(e["propellant"]),
            thrust_vac_n=float(e["thrust_vac_n"]),
            isp_vac_s=float(e["isp_vac_s"]),
            provenance=str(e["provenance"]),
            source=str(e["source"]),
            as_of=str(e["as_of"]),
            dry_mass_kg=float(e["dry_mass_kg"]) if "dry_mass_kg" in e else None,
            power_w=float(e["power_w"]) if "power_w" in e else None,
            flight_heritage=str(e.get("flight_heritage", "")),
            accuracy=str(e.get("accuracy", "")),
        )
    return out


@lru_cache(maxsize=1)
def _default_engines() -> dict[str, SpacecraftEngine]:
    text = resources.files("orbitopt").joinpath(DATA_RESOURCE).read_text(encoding="utf-8")
    return _parse_engines(yaml.safe_load(text))


def load_spacecraft_engines(path: Path | str | None = None) -> dict[str, SpacecraftEngine]:
    """Load and schema-validate the packaged (or custom) spacecraft engine catalog."""
    if path is None:
        return dict(_default_engines())
    return _parse_engines(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def known_spacecraft_engines() -> tuple[str, ...]:
    """Sorted keys of the packaged spacecraft engine database."""
    return tuple(sorted(_default_engines()))


def get_spacecraft_engine(key: str) -> SpacecraftEngine:
    """Look up a packaged spacecraft engine by key (case-insensitive)."""
    norm = key.strip().lower()
    db = _default_engines()
    if norm in db:
        return db[norm]
    raise KeyError(f"unknown spacecraft engine {key!r} (known: {', '.join(sorted(db))})")


__all__ = [
    "DATA_RESOURCE",
    "G0_M_S2",
    "SCHEMA_RESOURCE",
    "SpacecraftEngine",
    "get_spacecraft_engine",
    "known_spacecraft_engines",
    "load_spacecraft_engines",
]
