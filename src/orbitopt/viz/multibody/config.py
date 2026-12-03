"""Qt-free study configuration: what a multi-body study is asked to do.

The page assembles a plain mapping; :func:`parse_spec` is the single
boundary that turns it into a validated, frozen :class:`StudySpec` (and
:func:`system_for_spec` resolves the CR3BP system -- preset or custom --
into the E17-01 contract :class:`MultiBodySystem`). Everything
downstream trusts the types this module already checked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from orbitopt.astro.cr3bp import DEFAULT_ATOL, DEFAULT_RTOL, INTEGRATION_METHODS
from orbitopt.astro.multibody import (
    MultiBodyContractError,
    MultiBodySystem,
    Primary,
    Provenance,
    preset_system_ids,
    system_from_preset,
)
from orbitopt.data_provenance import DataSource

SPEC_FORMAT = "orbitopt.studio.multibody.spec/1"
LIBRATION_POINTS = ("L1", "L2", "L3")


class SpecError(ValueError):
    """The page (or a loaded study file) asked for something unphysical."""


def _slug(name: str) -> str:
    out = "".join(ch if ch.isalnum() and ch.isascii() else "-" for ch in name.lower())
    out = out.strip("-.") or "system"
    return out if out[0].isalnum() else "s-" + out


def _num(doc, key, lo, hi, default=None):
    if key not in doc:
        if default is None:
            raise SpecError(f"spec: {key!r} is required")
        return default
    value = doc[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError(f"spec.{key}: expected a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise SpecError(f"spec.{key}: must be finite, got {value!r}")
    if not lo <= value <= hi:
        raise SpecError(f"spec.{key}: {value:g} is outside [{lo}, {hi}]")
    return value


def _text(doc, key, default=None):
    if key not in doc:
        if default is None:
            raise SpecError(f"spec: {key!r} is required")
        return default
    value = doc[key]
    if not isinstance(value, str) or not value.strip():
        raise SpecError(f"spec.{key}: expected a non-empty string, got {value!r}")
    return value.strip()


def _bool(doc, key, default):
    if key not in doc:
        return default
    value = doc[key]
    if not isinstance(value, bool):
        raise SpecError(f"spec.{key}: expected a boolean, got {value!r}")
    return value


@dataclass(frozen=True)
class StudySpec:
    """One multi-body study, fully described so it can be re-run verbatim.

    Times are TU and states are canonical synodic (DU, DU/TU); the system
    is either a preset id or an explicit ``custom`` block whose primaries
    are cited as ``illustrative`` unless the caller cites them itself."""

    preset_id: str | None
    custom: dict | None
    state: tuple
    t0_tu: float = 0.0
    t1_tu: float = 10.0
    nodes: int = 401
    method: str = "DOP853"
    rtol: float = DEFAULT_RTOL
    atol: float = DEFAULT_ATOL
    poincare: bool = True
    hill_extent_du: float = 2.6
    hill_grid: int = 201
    family_point: str | None = "L1"
    family_amplitude0: float = 0.002
    family_factor: float = 1.25
    family_count: int = 5

    def to_document(self) -> dict:
        doc = {
            "format": SPEC_FORMAT,
            "state": [float(v) for v in self.state],
            "t0_tu": self.t0_tu,
            "t1_tu": self.t1_tu,
            "nodes": int(self.nodes),
            "method": self.method,
            "rtol": self.rtol,
            "atol": self.atol,
            "poincare": self.poincare,
            "hill_extent_du": self.hill_extent_du,
            "hill_grid": int(self.hill_grid),
            "family_amplitude0": self.family_amplitude0,
            "family_factor": self.family_factor,
            "family_count": int(self.family_count),
        }
        if self.preset_id is not None:
            doc["preset"] = self.preset_id
        else:
            doc["custom"] = dict(self.custom)
        if self.family_point is not None:
            doc["family_point"] = self.family_point
        return doc

    def replaced(self, **changes):
        return replace(self, **changes)


def parse_spec(doc: dict) -> StudySpec:
    """Validate a page-built mapping into a frozen :class:`StudySpec`."""
    if not isinstance(doc, dict):
        raise SpecError(f"spec: expected a mapping, got {type(doc).__name__}")
    preset = doc.get("preset")
    custom = doc.get("custom")
    if (preset is None) == (custom is None):
        raise SpecError("spec: exactly one of 'preset' / 'custom' must be given")
    if preset is not None:
        preset = _text(doc, "preset")
        if preset not in preset_system_ids():
            raise SpecError(f"spec.preset: unknown preset {preset!r}; "
                            f"known: {', '.join(preset_system_ids())}")
    else:
        if not isinstance(custom, dict):
            raise SpecError(f"spec.custom: expected a mapping, got {custom!r}")
        gm1 = _num(custom, "gm1_km3_s2", 1.0e-6, 1.0e18)
        gm2 = _num(custom, "gm2_km3_s2", 1.0e-6, 1.0e18)
        distance = _num(custom, "distance_km", 1.0, 1.0e12)
        if gm2 > gm1:
            raise SpecError("spec.custom: primary_1 must carry at least as much GM "
                            "as primary_2 (the mu <= 0.5 convention)")
        custom = {"name": _text(custom, "name", "custom-system"),
                  "gm1_km3_s2": gm1, "gm2_km3_s2": gm2, "distance_km": distance,
                  "source": _text(custom, "source", "workspace entry")}
    state = doc.get("state")
    if (not isinstance(state, (list, tuple)) or len(state) != 6
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in state)):
        raise SpecError(f"spec.state: expected six finite canonical values, got {state!r}")
    state = tuple(float(v) for v in state)
    if not any(abs(v) > 0.0 for v in state[3:]):
        raise SpecError("spec.state: a static particle has nothing to propagate")
    method = _text(doc, "method", "DOP853")
    if method not in INTEGRATION_METHODS:
        raise SpecError(f"spec.method: {method!r} not in {', '.join(INTEGRATION_METHODS)}")
    family_point = doc.get("family_point")
    if family_point is not None and family_point not in LIBRATION_POINTS:
        raise SpecError(f"spec.family_point: {family_point!r} is not a collinear point")
    rtol = _num(doc, "rtol", 1.0e-14, 1.0e-4, DEFAULT_RTOL)
    atol = _num(doc, "atol", 1.0e-16, 1.0e-6, DEFAULT_ATOL)
    if atol > rtol:
        raise SpecError(f"spec: atol {atol:g} exceeds rtol {rtol:g}")
    t0 = _num(doc, "t0_tu", 0.0, 1.0e4, 0.0)
    t1 = _num(doc, "t1_tu", t0 + 1.0e-6, 1.0e4, 10.0)
    return StudySpec(
        preset_id=preset,
        custom=custom,
        state=state,
        t0_tu=t0,
        t1_tu=t1,
        nodes=int(_num(doc, "nodes", 3, 20001, 401)),
        method=method,
        rtol=rtol,
        atol=atol,
        poincare=_bool(doc, "poincare", True),
        hill_extent_du=_num(doc, "hill_extent_du", 0.6, 6.0, 2.6),
        hill_grid=int(_num(doc, "hill_grid", 21, 801, 201)),
        family_point=family_point,
        family_amplitude0=_num(doc, "family_amplitude0", 1.0e-5, 0.4, 0.002),
        family_factor=_num(doc, "family_factor", 1.01, 4.0, 1.25),
        family_count=int(_num(doc, "family_count", 1, 40, 5)),
    )


def system_for_spec(spec: StudySpec) -> MultiBodySystem:
    """Resolve the spec's system block into the contract system object."""
    if spec.preset_id is not None:
        return system_from_preset(spec.preset_id)
    custom = spec.custom
    slug = _slug(custom["name"])
    items = [("gm_km3_s2[primary_1]", custom["gm1_km3_s2"]),
             ("gm_km3_s2[primary_2]", custom["gm2_km3_s2"]),
             ("distance_km", custom["distance_km"])]
    citations = tuple(DataSource(item=item, provenance="illustrative",
                                source=f"{custom['source']} (workspace custom system)")
                      for item, _ in items)
    try:
        return MultiBodySystem(
            system_id=f"custom.{slug}",
            primary_1=Primary(name=f"{custom['name']}-1", gm_km3_s2=custom["gm1_km3_s2"]),
            primary_2=Primary(name=f"{custom['name']}-2", gm_km3_s2=custom["gm2_km3_s2"]),
            distance_km=custom["distance_km"],
            value_citations=citations,
            provenance=Provenance("orbitopt.viz.multibody",
                                  notes="custom system entered in the Multi-body workspace"),
        )
    except MultiBodyContractError as exc:
        raise SpecError(f"spec.custom: {exc}") from exc
