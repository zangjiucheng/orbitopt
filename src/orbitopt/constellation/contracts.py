"""Typed access and coverage stage contracts (E26-01).

One typed shape for every constellation access / coverage stage, so a
planner, a propagator and a Workbench panel all read the same declaration:

* :class:`ConstellationGeometry` -- a Walker-delta constellation: plane
  count, satellites per plane, inclination, altitude, eccentricity and
  the Walker phase offset ``F``. Satellite elements are *derived* from
  it (never stored per satellite), so geometry and satellite count
  cannot disagree.
* :class:`Scale` -- the run's scale: the time window, the sampling
  step used to bracket access boundaries, and (for coverage) the
  ground grid. Scale is checked against a :class:`ResourceEnvelope`
  before any propagation runs.
* :class:`ResourceEnvelope` -- hard budgets: satellites, planes,
  duration, grid cells and the estimated elevation evaluations
  (``satellites * targets * time samples``). Exceeding one refuses the
  stage -- the envelope is a gate, not a warning.
* :class:`AccessStage` / :class:`CoverageStage` -- what to compute:
  access to one ground point, or coverage of a ground grid at a
  required multiplicity.
* :class:`AccessArtifact` / :class:`CoverageArtifact` -- what a run
  produces: refined access intervals, per-cell coverage, metrics, and
  the not-modelled disclosure of the run that made it.

Conventions: spherical Earth (mean radius 6371.0088 km), rotating
sidereal; Keplerian two-body propagation from epoch ``t = 0``; times
are elapsed seconds. Stdlib only (plus jsonschema, a base dependency),
like the rest of the contract layer.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Mapping, Sequence

SCHEMA_VERSION = "constellation-stage-1.0"
SCHEMA_FILE = "constellation-stage-1.0.json"

GEOMETRY_PATTERNS = ("walker_delta",)
STAGE_KINDS = ("access", "coverage")
NOT_MODELLED = ("j2_and_perturbations", "aerodynamic_drag", "eclipse",
                "terrain_masking", "link_budget_and_attenuation",
                "satellite_availability_and_outages")


class ConstellationContractError(ValueError):
    """A geometry, scale, envelope, stage or artifact document violates the contract."""


def _finite(value, where: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ConstellationContractError(f"{where}: {value!r} is not a number") from exc
    if not math.isfinite(out):
        raise ConstellationContractError(f"{where}: {value!r} is not finite")
    return out


def _positive_int(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConstellationContractError(f"{where}: expected a positive integer, got {value!r}")
    return value


def _nonempty(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConstellationContractError(f"{where} must be a non-blank string, got {value!r}")
    return value


@lru_cache(maxsize=None)
def _schema() -> dict:
    traversable = resources.files("orbitopt").joinpath("schemas", SCHEMA_FILE)
    try:
        return json.loads(traversable.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConstellationContractError(f"No packaged schema file orbitopt/schemas/{SCHEMA_FILE}") from exc


def validate_document(doc: Mapping, *, where: str = "constellation document") -> None:
    """Validate a stage / artifact document against the packaged schema.

    Cross-field rules the schema cannot express (Walker phase range,
    envelope fit, window order, history/stage identity) are enforced by
    the dataclass constructors, which every ``from_dict`` calls.
    """
    import jsonschema

    try:
        jsonschema.validate(instance=dict(doc), schema=_schema())
    except jsonschema.ValidationError as exc:
        raise ConstellationContractError(f"{where} violates {SCHEMA_FILE}: {exc.message}") from exc


@dataclass(frozen=True)
class ConstellationGeometry:
    """A Walker-delta constellation, derived per satellite on demand."""

    pattern: str = "walker_delta"
    num_planes: int = 3
    satellites_per_plane: int = 4
    inclination_deg: float = 53.0
    altitude_km: float = 550.0
    eccentricity: float = 0.0
    argument_of_perigee_deg: float = 0.0
    phase_offset: int = 0
    raan0_deg: float = 0.0

    def __post_init__(self):
        if self.pattern not in GEOMETRY_PATTERNS:
            raise ConstellationContractError(
                f"geometry pattern {self.pattern!r} not in {GEOMETRY_PATTERNS}")
        _positive_int(self.num_planes, "ConstellationGeometry.num_planes")
        _positive_int(self.satellites_per_plane, "ConstellationGeometry.satellites_per_plane")
        inc = _finite(self.inclination_deg, "ConstellationGeometry.inclination_deg")
        if not 0.0 <= inc <= 180.0:
            raise ConstellationContractError("inclination_deg must be in [0, 180]")
        alt = _finite(self.altitude_km, "ConstellationGeometry.altitude_km")
        if alt <= 0.0:
            raise ConstellationContractError("altitude_km must be positive")
        ecc = _finite(self.eccentricity, "ConstellationGeometry.eccentricity")
        if not 0.0 <= ecc < 1.0:
            raise ConstellationContractError("eccentricity must be in [0, 1)")
        for name in ("argument_of_perigee_deg", "raan0_deg"):
            object.__setattr__(self, name, _finite(getattr(self, name), f"ConstellationGeometry.{name}"))
        object.__setattr__(self, "inclination_deg", inc)
        object.__setattr__(self, "altitude_km", alt)
        object.__setattr__(self, "eccentricity", ecc)
        if isinstance(self.phase_offset, bool) or not isinstance(self.phase_offset, int) \
                or not 0 <= self.phase_offset < self.num_planes * self.satellites_per_plane:
            raise ConstellationContractError(
                f"phase_offset must be an integer in [0, {self.num_planes * self.satellites_per_plane}), "
                f"got {self.phase_offset!r}")

    @property
    def satellite_count(self) -> int:
        return self.num_planes * self.satellites_per_plane

    def satellite_id(self, index: int) -> str:
        plane, slot = divmod(index, self.satellites_per_plane)
        return f"plane-{plane}-sat-{slot}"

    def satellite_elements(self, index: int) -> dict:
        """Keplerian elements for satellite ``index`` (plane-major order).

        Walker-delta phasing: plane ``p`` is rotated by ``p * 360/P`` in
        RAAN, and its first satellite is phased by
        ``360 * F * p / (P * S)`` in mean anomaly.
        """
        if not 0 <= index < self.satellite_count:
            raise ConstellationContractError(
                f"satellite index {index} out of range for {self.satellite_count} satellites")
        plane, slot = divmod(index, self.satellites_per_plane)
        return {
            "satellite_id": self.satellite_id(index),
            "plane": plane,
            "slot": slot,
            "raan_deg": (self.raan0_deg + plane * 360.0 / self.num_planes) % 360.0,
            "inclination_deg": self.inclination_deg,
            "eccentricity": self.eccentricity,
            "argument_of_perigee_deg": self.argument_of_perigee_deg % 360.0,
            "mean_anomaly0_deg": (slot * 360.0 / self.satellites_per_plane
                                  + self.phase_offset * plane * 360.0
                                  / (self.num_planes * self.satellites_per_plane)) % 360.0,
            "altitude_km": self.altitude_km,
        }

    def to_dict(self) -> dict:
        return {"pattern": self.pattern, "num_planes": self.num_planes,
                "satellites_per_plane": self.satellites_per_plane,
                "inclination_deg": self.inclination_deg, "altitude_km": self.altitude_km,
                "eccentricity": self.eccentricity,
                "argument_of_perigee_deg": self.argument_of_perigee_deg,
                "phase_offset": self.phase_offset, "raan0_deg": self.raan0_deg}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "ConstellationGeometry":
        return cls(pattern=str(doc["pattern"]), num_planes=doc["num_planes"],
                   satellites_per_plane=doc["satellites_per_plane"],
                   inclination_deg=_finite(doc["inclination_deg"], "inclination_deg"),
                   altitude_km=_finite(doc["altitude_km"], "altitude_km"),
                   eccentricity=_finite(doc["eccentricity"], "eccentricity"),
                   argument_of_perigee_deg=_finite(doc["argument_of_perigee_deg"],
                                                   "argument_of_perigee_deg"),
                   phase_offset=doc["phase_offset"],
                   raan0_deg=_finite(doc["raan0_deg"], "raan0_deg"))


@dataclass(frozen=True)
class GroundPoint:
    """A ground target on the spherical Earth, in rotating-frame lat/lon."""

    point_id: str
    lat_deg: float
    lon_deg: float
    altitude_m: float = 0.0

    def __post_init__(self):
        _nonempty(self.point_id, "GroundPoint.point_id")
        lat = _finite(self.lat_deg, "GroundPoint.lat_deg")
        if not -90.0 <= lat <= 90.0:
            raise ConstellationContractError("lat_deg must be in [-90, 90]")
        lon = _finite(self.lon_deg, "GroundPoint.lon_deg")
        if not -180.0 <= lon <= 180.0:
            raise ConstellationContractError("lon_deg must be in [-180, 180]")
        alt = _finite(self.altitude_m, "GroundPoint.altitude_m")
        if alt < 0.0:
            raise ConstellationContractError("altitude_m must be non-negative")
        object.__setattr__(self, "lat_deg", lat)
        object.__setattr__(self, "lon_deg", lon)
        object.__setattr__(self, "altitude_m", alt)

    def to_dict(self) -> dict:
        return {"point_id": self.point_id, "lat_deg": self.lat_deg, "lon_deg": self.lon_deg,
                "altitude_m": self.altitude_m}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "GroundPoint":
        return cls(point_id=str(doc["point_id"]),
                   lat_deg=_finite(doc["lat_deg"], "lat_deg"),
                   lon_deg=_finite(doc["lon_deg"], "lon_deg"),
                   altitude_m=_finite(doc["altitude_m"], "altitude_m"))


@dataclass(frozen=True)
class CoverageGrid:
    """Latitude/longitude cell centres, step-inclusive at both ends."""

    lat_min_deg: float
    lat_max_deg: float
    lon_min_deg: float
    lon_max_deg: float
    lat_step_deg: float
    lon_step_deg: float

    def __post_init__(self):
        for name in ("lat_min_deg", "lat_max_deg", "lon_min_deg", "lon_max_deg",
                     "lat_step_deg", "lon_step_deg"):
            object.__setattr__(self, name, _finite(getattr(self, name), f"CoverageGrid.{name}"))
        if not (-90.0 <= self.lat_min_deg <= self.lat_max_deg <= 90.0):
            raise ConstellationContractError("grid latitudes must satisfy -90 <= lat_min <= lat_max <= 90")
        if not (-180.0 <= self.lon_min_deg <= self.lon_max_deg <= 180.0):
            raise ConstellationContractError("grid longitudes must satisfy -180 <= lon_min <= lon_max <= 180")
        if self.lat_step_deg <= 0.0 or self.lon_step_deg <= 0.0:
            raise ConstellationContractError("grid steps must be positive")

    @staticmethod
    def _axis_count(start: float, stop: float, step: float) -> int:
        span = (stop - start) / step
        if not math.isfinite(span):
            raise ConstellationContractError("grid axis too large to count")
        return math.floor(span + 1e-9) + 1

    @classmethod
    def _axis(cls, start: float, stop: float, step: float) -> tuple[float, ...]:
        count = cls._axis_count(start, stop, step)
        return tuple(round(start + i * step, 10) for i in range(count))

    def latitudes(self) -> tuple[float, ...]:
        return self._axis(self.lat_min_deg, self.lat_max_deg, self.lat_step_deg)

    def longitudes(self) -> tuple[float, ...]:
        return self._axis(self.lon_min_deg, self.lon_max_deg, self.lon_step_deg)

    @property
    def cell_count(self) -> int:
        # Check the envelope before allocating either coordinate array.
        rows = self._axis_count(self.lat_min_deg, self.lat_max_deg, self.lat_step_deg)
        cols = self._axis_count(self.lon_min_deg, self.lon_max_deg, self.lon_step_deg)
        return rows * cols

    def cells(self) -> tuple[GroundPoint, ...]:
        return tuple(GroundPoint(point_id=f"cell-{i:04d}", lat_deg=lat, lon_deg=lon)
                     for i, (lat, lon) in enumerate(
                         (lat, lon) for lat in self.latitudes() for lon in self.longitudes()))

    def to_dict(self) -> dict:
        return {"lat_min_deg": self.lat_min_deg, "lat_max_deg": self.lat_max_deg,
                "lon_min_deg": self.lon_min_deg, "lon_max_deg": self.lon_max_deg,
                "lat_step_deg": self.lat_step_deg, "lon_step_deg": self.lon_step_deg}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "CoverageGrid":
        return cls(lat_min_deg=_finite(doc["lat_min_deg"], "lat_min_deg"),
                   lat_max_deg=_finite(doc["lat_max_deg"], "lat_max_deg"),
                   lon_min_deg=_finite(doc["lon_min_deg"], "lon_min_deg"),
                   lon_max_deg=_finite(doc["lon_max_deg"], "lon_max_deg"),
                   lat_step_deg=_finite(doc["lat_step_deg"], "lat_step_deg"),
                   lon_step_deg=_finite(doc["lon_step_deg"], "lon_step_deg"))


@dataclass(frozen=True)
class Scale:
    """The run's scale: window and sampling. Grid lives on the coverage stage."""

    start_s: float = 0.0
    end_s: float = 3600.0
    sample_step_s: float = 30.0

    def __post_init__(self):
        for name in ("start_s", "end_s", "sample_step_s"):
            object.__setattr__(self, name, _finite(getattr(self, name), f"Scale.{name}"))
        if self.end_s <= self.start_s:
            raise ConstellationContractError("Scale.end_s must be greater than start_s")
        if self.sample_step_s <= 0.0:
            raise ConstellationContractError("sample_step_s must be positive")

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def sample_count(self) -> int:
        # Include both window edges, even for a partial final step.
        steps = self.duration_s / self.sample_step_s
        if not math.isfinite(steps):
            raise ConstellationContractError("time grid too large to count")
        return max(1, math.ceil(steps)) + 1

    def to_dict(self) -> dict:
        return {"start_s": self.start_s, "end_s": self.end_s, "sample_step_s": self.sample_step_s}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "Scale":
        return cls(start_s=_finite(doc["start_s"], "start_s"),
                   end_s=_finite(doc["end_s"], "end_s"),
                   sample_step_s=_finite(doc["sample_step_s"], "sample_step_s"))


@dataclass(frozen=True)
class ResourceEnvelope:
    """Hard budgets a stage must fit; checked before propagation."""

    max_satellites: int = 256
    max_planes: int = 64
    max_duration_s: float = 86400.0
    max_grid_cells: int = 4096
    max_evaluations: int = 4_000_000

    def __post_init__(self):
        for name in ("max_satellites", "max_planes", "max_grid_cells", "max_evaluations"):
            _positive_int(getattr(self, name), f"ResourceEnvelope.{name}")
        dur = _finite(self.max_duration_s, "ResourceEnvelope.max_duration_s")
        if dur <= 0.0:
            raise ConstellationContractError("max_duration_s must be positive")
        object.__setattr__(self, "max_duration_s", dur)

    def check(self, geometry: ConstellationGeometry, scale: Scale, *,
              target_count: int) -> None:
        """Refuse (fail-closed) when the declared scale exceeds a budget."""
        if geometry.satellite_count > self.max_satellites:
            raise ConstellationContractError(
                f"{geometry.satellite_count} satellites exceed envelope max_satellites={self.max_satellites}")
        if geometry.num_planes > self.max_planes:
            raise ConstellationContractError(
                f"{geometry.num_planes} planes exceed envelope max_planes={self.max_planes}")
        if scale.duration_s > self.max_duration_s:
            raise ConstellationContractError(
                f"duration {scale.duration_s} s exceeds envelope max_duration_s={self.max_duration_s}")
        if target_count > self.max_grid_cells:
            raise ConstellationContractError(
                f"{target_count} targets exceed envelope max_grid_cells={self.max_grid_cells}")
        evaluations = self.estimated_evaluations(geometry, scale, target_count=target_count)
        if evaluations > self.max_evaluations:
            raise ConstellationContractError(
                f"estimated evaluations {evaluations} exceed envelope max_evaluations={self.max_evaluations}")

    @staticmethod
    def estimated_evaluations(geometry: ConstellationGeometry, scale: Scale, *,
                              target_count: int) -> int:
        return geometry.satellite_count * target_count * scale.sample_count

    def to_dict(self) -> dict:
        return {"max_satellites": self.max_satellites, "max_planes": self.max_planes,
                "max_duration_s": self.max_duration_s, "max_grid_cells": self.max_grid_cells,
                "max_evaluations": self.max_evaluations}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "ResourceEnvelope":
        return cls(max_satellites=doc["max_satellites"], max_planes=doc["max_planes"],
                   max_duration_s=_finite(doc["max_duration_s"], "max_duration_s"),
                   max_grid_cells=doc["max_grid_cells"], max_evaluations=doc["max_evaluations"])


def _stage_common(stage_id, min_elevation_deg, geometry, scale, envelope):
    _nonempty(stage_id, "stage_id")
    elev = _finite(min_elevation_deg, "min_elevation_deg")
    if not 0.0 <= elev < 90.0:
        raise ConstellationContractError("min_elevation_deg must be in [0, 90)")
    if not isinstance(geometry, ConstellationGeometry):
        raise ConstellationContractError(f"geometry must be a ConstellationGeometry, got {geometry!r}")
    if not isinstance(scale, Scale):
        raise ConstellationContractError(f"scale must be a Scale, got {scale!r}")
    if not isinstance(envelope, ResourceEnvelope):
        raise ConstellationContractError(f"envelope must be a ResourceEnvelope, got {envelope!r}")
    return elev


@dataclass(frozen=True)
class AccessStage:
    """Access intervals between one constellation and one ground point."""

    stage_id: str
    geometry: ConstellationGeometry
    scale: Scale = Scale()
    min_elevation_deg: float = 10.0
    ground_point: GroundPoint = GroundPoint(point_id="site-1", lat_deg=0.0, lon_deg=0.0)
    envelope: ResourceEnvelope = ResourceEnvelope()
    kind: str = "access"

    def __post_init__(self):
        object.__setattr__(self, "min_elevation_deg",
                           _stage_common(self.stage_id, self.min_elevation_deg, self.geometry,
                                         self.scale, self.envelope))
        if self.kind != "access":
            raise ConstellationContractError(f"AccessStage kind must be 'access', got {self.kind!r}")
        if not isinstance(self.ground_point, GroundPoint):
            raise ConstellationContractError(f"ground_point must be a GroundPoint, got {self.ground_point!r}")
        self.envelope.check(self.geometry, self.scale, target_count=1)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "access", "stage_id": self.stage_id,
                "geometry": self.geometry.to_dict(), "scale": self.scale.to_dict(),
                "min_elevation_deg": self.min_elevation_deg,
                "ground_point": self.ground_point.to_dict(), "envelope": self.envelope.to_dict()}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "AccessStage":
        return cls(stage_id=str(doc["stage_id"]), geometry=ConstellationGeometry.from_dict(doc["geometry"]),
                   scale=Scale.from_dict(doc["scale"]),
                   min_elevation_deg=_finite(doc["min_elevation_deg"], "min_elevation_deg"),
                   ground_point=GroundPoint.from_dict(doc["ground_point"]),
                   envelope=ResourceEnvelope.from_dict(doc["envelope"]))


@dataclass(frozen=True)
class CoverageStage:
    """Coverage of a ground grid at a required simultaneous multiplicity."""

    stage_id: str
    geometry: ConstellationGeometry
    scale: Scale = Scale()
    min_elevation_deg: float = 10.0
    grid: CoverageGrid = CoverageGrid(-30.0, 30.0, -30.0, 30.0, 15.0, 15.0)
    required_multiplicity: int = 1
    envelope: ResourceEnvelope = ResourceEnvelope()
    kind: str = "coverage"

    def __post_init__(self):
        object.__setattr__(self, "min_elevation_deg",
                           _stage_common(self.stage_id, self.min_elevation_deg, self.geometry,
                                         self.scale, self.envelope))
        if self.kind != "coverage":
            raise ConstellationContractError(f"CoverageStage kind must be 'coverage', got {self.kind!r}")
        if not isinstance(self.grid, CoverageGrid):
            raise ConstellationContractError(f"grid must be a CoverageGrid, got {self.grid!r}")
        _positive_int(self.required_multiplicity, "CoverageStage.required_multiplicity")
        self.envelope.check(self.geometry, self.scale, target_count=self.grid.cell_count)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "coverage", "stage_id": self.stage_id,
                "geometry": self.geometry.to_dict(), "scale": self.scale.to_dict(),
                "min_elevation_deg": self.min_elevation_deg, "grid": self.grid.to_dict(),
                "required_multiplicity": self.required_multiplicity,
                "envelope": self.envelope.to_dict()}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "CoverageStage":
        return cls(stage_id=str(doc["stage_id"]), geometry=ConstellationGeometry.from_dict(doc["geometry"]),
                   scale=Scale.from_dict(doc["scale"]),
                   min_elevation_deg=_finite(doc["min_elevation_deg"], "min_elevation_deg"),
                   grid=CoverageGrid.from_dict(doc["grid"]),
                   required_multiplicity=doc["required_multiplicity"],
                   envelope=ResourceEnvelope.from_dict(doc["envelope"]))


ConstellationStage = AccessStage | CoverageStage


@dataclass(frozen=True)
class AccessInterval:
    satellite_id: str
    ground_id: str
    start_s: float
    end_s: float
    max_elevation_deg: float

    def __post_init__(self):
        _nonempty(self.satellite_id, "AccessInterval.satellite_id")
        _nonempty(self.ground_id, "AccessInterval.ground_id")
        for name in ("start_s", "end_s", "max_elevation_deg"):
            object.__setattr__(self, name, _finite(getattr(self, name), f"AccessInterval.{name}"))
        if self.end_s <= self.start_s:
            raise ConstellationContractError("AccessInterval end_s must be greater than start_s")
        if not 0.0 <= self.max_elevation_deg <= 90.0:
            raise ConstellationContractError("max_elevation_deg must be in [0, 90]")

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def to_dict(self) -> dict:
        return {"satellite_id": self.satellite_id, "ground_id": self.ground_id,
                "start_s": self.start_s, "end_s": self.end_s,
                "max_elevation_deg": self.max_elevation_deg}


@dataclass(frozen=True)
class CoverageCellResult:
    point_id: str
    lat_deg: float
    lon_deg: float
    covered_fraction: float
    covered_s: float
    max_multiplicity: int
    mean_multiplicity: float
    longest_uncovered_s: float
    meets_requirement: bool

    def __post_init__(self):
        _nonempty(self.point_id, "CoverageCellResult.point_id")
        for name in ("lat_deg", "lon_deg", "covered_fraction", "covered_s", "mean_multiplicity",
                     "longest_uncovered_s"):
            object.__setattr__(self, name, _finite(getattr(self, name), f"CoverageCellResult.{name}"))
        if not 0.0 <= self.covered_fraction <= 1.0:
            raise ConstellationContractError("covered_fraction must be in [0, 1]")
        if not isinstance(self.max_multiplicity, int) or self.max_multiplicity < 0:
            raise ConstellationContractError("max_multiplicity must be a non-negative integer")
        if not isinstance(self.meets_requirement, bool):
            raise ConstellationContractError("meets_requirement must be a bool")

    def to_dict(self) -> dict:
        return {"point_id": self.point_id, "lat_deg": self.lat_deg, "lon_deg": self.lon_deg,
                "covered_fraction": self.covered_fraction, "covered_s": self.covered_s,
                "max_multiplicity": self.max_multiplicity,
                "mean_multiplicity": self.mean_multiplicity,
                "longest_uncovered_s": self.longest_uncovered_s,
                "meets_requirement": self.meets_requirement}


@dataclass(frozen=True)
class CoverageMetrics:
    cells_total: int
    cells_meeting: int
    fraction_meeting: float
    mean_covered_fraction: float
    min_covered_fraction: float
    mean_max_multiplicity: float
    longest_uncovered_s: float

    def to_dict(self) -> dict:
        return {"cells_total": self.cells_total, "cells_meeting": self.cells_meeting,
                "fraction_meeting": self.fraction_meeting,
                "mean_covered_fraction": self.mean_covered_fraction,
                "min_covered_fraction": self.min_covered_fraction,
                "mean_max_multiplicity": self.mean_max_multiplicity,
                "longest_uncovered_s": self.longest_uncovered_s}


def _artifact_common(stage, not_modelled, provenance):
    if not isinstance(stage, (AccessStage, CoverageStage)):
        raise ConstellationContractError(f"stage must be an AccessStage or CoverageStage, got {stage!r}")
    if not isinstance(not_modelled, Sequence) or isinstance(not_modelled, (str, bytes)) \
            or any(not isinstance(n, str) or not n for n in not_modelled):
        raise ConstellationContractError("not_modelled must be a sequence of non-blank strings")
    if not isinstance(provenance, str):
        raise ConstellationContractError(f"provenance must be a string, got {provenance!r}")
    return tuple(not_modelled)


@dataclass(frozen=True)
class AccessArtifact:
    """A completed access stage: refined intervals plus the stage that made them."""

    stage: AccessStage
    intervals: tuple[AccessInterval, ...] = ()
    not_modelled: Sequence[str] = NOT_MODELLED
    provenance: str = ""
    timescale: str = "UTC"

    def __post_init__(self):
        if not isinstance(self.stage, AccessStage):
            raise ConstellationContractError(f"AccessArtifact stage must be an AccessStage, got {self.stage!r}")
        if any(not isinstance(i, AccessInterval) for i in self.intervals):
            raise ConstellationContractError("intervals must be AccessInterval instances")
        object.__setattr__(self, "not_modelled", _artifact_common(self.stage, self.not_modelled, self.provenance))
        if self.timescale not in ("UTC", "TT", "TDB"):
            raise ConstellationContractError(f"timescale {self.timescale!r} not in ('UTC', 'TT', 'TDB')")

    @property
    def total_access_s(self) -> float:
        return sum(i.duration_s for i in self.intervals)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "access-artifact",
                "stage": self.stage.to_dict(), "intervals": [i.to_dict() for i in self.intervals],
                "not_modelled": list(self.not_modelled), "provenance": self.provenance,
                "timescale": self.timescale}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "AccessArtifact":
        return cls(stage=AccessStage.from_dict(doc["stage"]),
                   intervals=tuple(AccessInterval(**{k: doc_i[k] for k in
                                                     ("satellite_id", "ground_id", "start_s", "end_s",
                                                      "max_elevation_deg")})
                                   for doc_i in doc["intervals"]),
                   not_modelled=tuple(doc["not_modelled"]), provenance=doc["provenance"],
                   timescale=doc["timescale"])


@dataclass(frozen=True)
class CoverageArtifact:
    """A completed coverage stage: per-cell results, metrics, and its stage."""

    stage: CoverageStage
    cells: tuple[CoverageCellResult, ...] = ()
    metrics: CoverageMetrics | None = None
    not_modelled: Sequence[str] = NOT_MODELLED
    provenance: str = ""
    timescale: str = "UTC"

    def __post_init__(self):
        if not isinstance(self.stage, CoverageStage):
            raise ConstellationContractError(f"CoverageArtifact stage must be a CoverageStage, got {self.stage!r}")
        if any(not isinstance(c, CoverageCellResult) for c in self.cells):
            raise ConstellationContractError("cells must be CoverageCellResult instances")
        object.__setattr__(self, "not_modelled", _artifact_common(self.stage, self.not_modelled, self.provenance))
        if self.timescale not in ("UTC", "TT", "TDB"):
            raise ConstellationContractError(f"timescale {self.timescale!r} not in ('UTC', 'TT', 'TDB')")
        if self.metrics is not None and not isinstance(self.metrics, CoverageMetrics):
            raise ConstellationContractError("metrics must be a CoverageMetrics or None")

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "coverage-artifact",
                "stage": self.stage.to_dict(), "cells": [c.to_dict() for c in self.cells],
                "metrics": self.metrics.to_dict() if self.metrics is not None else None,
                "not_modelled": list(self.not_modelled), "provenance": self.provenance,
                "timescale": self.timescale}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "CoverageArtifact":
        m = doc.get("metrics")
        metrics = None if m is None else CoverageMetrics(
            cells_total=m["cells_total"], cells_meeting=m["cells_meeting"],
            fraction_meeting=_finite(m["fraction_meeting"], "fraction_meeting"),
            mean_covered_fraction=_finite(m["mean_covered_fraction"], "mean_covered_fraction"),
            min_covered_fraction=_finite(m["min_covered_fraction"], "min_covered_fraction"),
            mean_max_multiplicity=_finite(m["mean_max_multiplicity"], "mean_max_multiplicity"),
            longest_uncovered_s=_finite(m["longest_uncovered_s"], "longest_uncovered_s"))
        return cls(stage=CoverageStage.from_dict(doc["stage"]),
                   cells=tuple(CoverageCellResult(**{k: doc_i[k] for k in
                                                     ("point_id", "lat_deg", "lon_deg", "covered_fraction",
                                                      "covered_s", "max_multiplicity", "mean_multiplicity",
                                                      "longest_uncovered_s", "meets_requirement")})
                               for doc_i in doc["cells"]),
                   metrics=metrics, not_modelled=tuple(doc["not_modelled"]),
                   provenance=doc["provenance"], timescale=doc["timescale"])
