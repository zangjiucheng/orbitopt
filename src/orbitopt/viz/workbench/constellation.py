"""Workbench controls for constellation access / coverage stages (E26-01).

Qt-free, like the rest of ``viz.workbench``: the page layer renders
:meth:`controls` as widgets and runs :meth:`run` on demand. The model
owns no physics. It builds the typed stage from control values, plans
it through :class:`ConstellationPlanner` and hands back the artifact
document, so a Workbench run and a planner run produce the identical
artifact. :func:`summarise_artifact` is the display model for an
artifact document -- the numbers a panel shows without importing the
stage types.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from orbitopt.constellation import (AccessStage, ConstellationGeometry, ConstellationPlanner,
                                    CoverageGrid, CoverageStage, GroundPoint, ResourceEnvelope,
                                    Scale, capability_report)

DEFAULT_ENVELOPE = ResourceEnvelope()


def _float(values: Mapping, key: str, default: float) -> float:
    value = values.get(key, default)
    return float(default if value is None or value == "" else value)


def _int(values: Mapping, key: str, default: int) -> int:
    value = values.get(key, default)
    return int(default if value is None or value == "" else value)


def stage_from_controls(values: Mapping):
    """Build the typed stage a panel's control values describe.

    ``kind`` is ``"access"`` (one ground point) or ``"coverage"``
    (grid + ``required_multiplicity``). Geometry, scale and envelope
    are all control values, so the envelope gate runs on every panel
    run exactly as it does for a planner run.
    """
    kind = str(values.get("kind", "access"))
    geometry = ConstellationGeometry(
        pattern=str(values.get("geometry_pattern", "walker_delta")),
        num_planes=_int(values, "num_planes", 3),
        satellites_per_plane=_int(values, "satellites_per_plane", 4),
        inclination_deg=_float(values, "inclination_deg", 53.0),
        altitude_km=_float(values, "altitude_km", 550.0),
        eccentricity=_float(values, "eccentricity", 0.0),
        argument_of_perigee_deg=_float(values, "argument_of_perigee_deg", 0.0),
        phase_offset=_int(values, "phase_offset", 0),
        raan0_deg=_float(values, "raan0_deg", 0.0))
    scale = Scale(start_s=_float(values, "start_s", 0.0),
                  end_s=_float(values, "end_s", 3600.0),
                  sample_step_s=_float(values, "sample_step_s", 30.0))
    envelope = ResourceEnvelope(
        max_satellites=_int(values, "max_satellites", DEFAULT_ENVELOPE.max_satellites),
        max_planes=_int(values, "max_planes", DEFAULT_ENVELOPE.max_planes),
        max_duration_s=_float(values, "max_duration_s", DEFAULT_ENVELOPE.max_duration_s),
        max_grid_cells=_int(values, "max_grid_cells", DEFAULT_ENVELOPE.max_grid_cells),
        max_evaluations=_int(values, "max_evaluations", DEFAULT_ENVELOPE.max_evaluations))
    if kind == "access":
        return AccessStage(
            stage_id=str(values.get("stage_id", "access-1")),
            geometry=geometry, scale=scale,
            min_elevation_deg=_float(values, "min_elevation_deg", 10.0),
            ground_point=GroundPoint(point_id=str(values.get("ground_id", "site-1")),
                                     lat_deg=_float(values, "ground_lat_deg", 0.0),
                                     lon_deg=_float(values, "ground_lon_deg", 0.0)),
            envelope=envelope)
    if kind == "coverage":
        return CoverageStage(
            stage_id=str(values.get("stage_id", "coverage-1")),
            geometry=geometry, scale=scale,
            min_elevation_deg=_float(values, "min_elevation_deg", 10.0),
            grid=CoverageGrid(lat_min_deg=_float(values, "lat_min_deg", -30.0),
                              lat_max_deg=_float(values, "lat_max_deg", 30.0),
                              lon_min_deg=_float(values, "lon_min_deg", -30.0),
                              lon_max_deg=_float(values, "lon_max_deg", 30.0),
                              lat_step_deg=_float(values, "lat_step_deg", 15.0),
                              lon_step_deg=_float(values, "lon_step_deg", 15.0)),
            required_multiplicity=_int(values, "required_multiplicity", 1),
            envelope=envelope)
    raise ValueError(f"unknown constellation stage kind {kind!r} (access, coverage)")


def summarise_artifact(doc: Mapping) -> dict:
    """Display model for an ``access-artifact`` / ``coverage-artifact`` document."""
    kind = doc["kind"]
    if kind == "access-artifact":
        intervals = list(doc["intervals"])
        return {"kind": kind, "stage_id": doc["stage"]["stage_id"],
                "interval_count": len(intervals),
                "total_access_s": sum(i["end_s"] - i["start_s"] for i in intervals),
                "max_elevation_deg": max((i["max_elevation_deg"] for i in intervals), default=None),
                "satellites": doc["stage"]["geometry"]["num_planes"]
                * doc["stage"]["geometry"]["satellites_per_plane"],
                "not_modelled": list(doc["not_modelled"])}
    if kind == "coverage-artifact":
        metrics = doc.get("metrics") or {}
        return {"kind": kind, "stage_id": doc["stage"]["stage_id"],
                "cells_total": metrics.get("cells_total"),
                "cells_meeting": metrics.get("cells_meeting"),
                "fraction_meeting": metrics.get("fraction_meeting"),
                "mean_covered_fraction": metrics.get("mean_covered_fraction"),
                "min_covered_fraction": metrics.get("min_covered_fraction"),
                "longest_uncovered_s": metrics.get("longest_uncovered_s"),
                "satellites": doc["stage"]["geometry"]["num_planes"]
                * doc["stage"]["geometry"]["satellites_per_plane"],
                "not_modelled": list(doc["not_modelled"])}
    raise ValueError(f"unknown artifact kind {kind!r}")


@dataclass(frozen=True)
class ConstellationWorkbench:
    """The Qt-free model behind a constellation panel."""

    planner: ConstellationPlanner = field(default_factory=ConstellationPlanner)

    def controls(self) -> dict:
        """Selectable control values, straight from the capability report."""
        report = capability_report()
        return {
            "stage_kinds": report["stage_kinds"],
            "geometry_patterns": report["geometry_patterns"],
            "earth_model": report["earth_model"],
            "propagation_model": report["propagation_model"],
            "not_modelled": report["not_modelled"],
            "defaults": {"kind": "access", "geometry_pattern": "walker_delta",
                         "num_planes": 3, "satellites_per_plane": 4,
                         "inclination_deg": 53.0, "altitude_km": 550.0,
                         "eccentricity": 0.0, "phase_offset": 0, "raan0_deg": 0.0,
                         "start_s": 0.0, "end_s": 3600.0, "sample_step_s": 30.0,
                         "min_elevation_deg": 10.0, "ground_lat_deg": 0.0,
                         "ground_lon_deg": 0.0, "lat_min_deg": -30.0, "lat_max_deg": 30.0,
                         "lon_min_deg": -30.0, "lon_max_deg": 30.0,
                         "lat_step_deg": 15.0, "lon_step_deg": 15.0,
                         "required_multiplicity": 1},
            "envelope": DEFAULT_ENVELOPE.to_dict(),
        }

    def run(self, values: Mapping, *, provenance: str = "workbench") -> dict:
        """Plan the stage the controls describe; return the artifact document."""
        return self.planner.plan_document(stage_from_controls(values), provenance=provenance)

    def summary(self, artifact_doc: Mapping) -> dict:
        return summarise_artifact(artifact_doc)
