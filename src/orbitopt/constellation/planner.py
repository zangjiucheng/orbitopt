"""Planner capability metadata for access and coverage stages (E26-01).

A planner (the agent runtime, a Workbench panel, a future constellation
planner) asks :func:`capability_report` what this package can do before
it writes a stage -- stage kinds, geometry patterns, and what a run
discloses as not modelled. The report is plain JSON-safe data derived
from the contract vocabularies, so it cannot drift from what the stage
constructors accept: :func:`check_stage_supported` re-validates a stage
against it, and the stage constructor enforces the resource envelope.

:class:`ConstellationPlanner` is the thin entry point: plan a stage and
get back a serialized-ready artifact carrying the fidelity disclosure.
Planning never invents geometry, a window or an envelope -- all are
caller-supplied.
"""
from __future__ import annotations

from dataclasses import dataclass

from .contracts import (GEOMETRY_PATTERNS, NOT_MODELLED, STAGE_KINDS,
                        AccessArtifact, AccessStage, ConstellationContractError,
                        CoverageArtifact, CoverageStage)
from .propagation import run_access, run_coverage

PLANNER_CAPABILITY_VERSION = "constellation-planner-1.0"


@dataclass(frozen=True)
class ConstellationCapability:
    """What the constellation planner can plan, in planner-facing terms."""

    stage_kinds: tuple[str, ...] = STAGE_KINDS
    geometry_patterns: tuple[str, ...] = GEOMETRY_PATTERNS
    earth_model: str = "spherical_mean_radius_sidereal_rotation"
    propagation_model: str = "keplerian_two_body"
    not_modelled: tuple[str, ...] = NOT_MODELLED

    def to_dict(self) -> dict:
        return {"schema_version": PLANNER_CAPABILITY_VERSION,
                "kind": "constellation-planner-capability",
                "stage_kinds": list(self.stage_kinds),
                "geometry_patterns": list(self.geometry_patterns),
                "earth_model": self.earth_model,
                "propagation_model": self.propagation_model,
                "not_modelled": list(self.not_modelled)}


def capability_report(capability: ConstellationCapability | None = None) -> dict:
    """The JSON-safe capability report a planner embeds in its plan."""
    return (capability or ConstellationCapability()).to_dict()


def check_stage_supported(stage, capability: ConstellationCapability | None = None) -> None:
    """Refuse a stage the capability report does not cover (fail-closed)."""
    cap = capability or ConstellationCapability()
    if not isinstance(stage, (AccessStage, CoverageStage)):
        raise ConstellationContractError(
            f"stage must be an AccessStage or CoverageStage, got {stage!r}")
    if stage.kind not in cap.stage_kinds:
        raise ConstellationContractError(
            f"stage kind {stage.kind!r} not in planner capabilities {cap.stage_kinds}")
    if stage.geometry.pattern not in cap.geometry_patterns:
        raise ConstellationContractError(
            f"geometry pattern {stage.geometry.pattern!r} not in planner "
            f"capabilities {cap.geometry_patterns}")


class ConstellationPlanner:
    """Plan access and coverage stages into artifacts, with disclosure."""

    def __init__(self, capability: ConstellationCapability | None = None):
        self.capability = capability or ConstellationCapability()

    def report(self) -> dict:
        return self.capability.to_dict()

    def plan_access(self, stage: AccessStage, *, provenance: str = "",
                    timescale: str = "UTC") -> AccessArtifact:
        check_stage_supported(stage, self.capability)
        return AccessArtifact(stage=stage, intervals=tuple(run_access(stage)),
                              not_modelled=self.capability.not_modelled,
                              provenance=provenance, timescale=timescale)

    def plan_coverage(self, stage: CoverageStage, *, provenance: str = "",
                      timescale: str = "UTC") -> CoverageArtifact:
        check_stage_supported(stage, self.capability)
        cells, metrics = run_coverage(stage)
        return CoverageArtifact(stage=stage, cells=tuple(cells), metrics=metrics,
                                not_modelled=self.capability.not_modelled,
                                provenance=provenance, timescale=timescale)

    def plan(self, stage, **kwargs):
        """Dispatch on stage kind; returns an AccessArtifact or CoverageArtifact."""
        if isinstance(stage, AccessStage):
            return self.plan_access(stage, **kwargs)
        if isinstance(stage, CoverageStage):
            return self.plan_coverage(stage, **kwargs)
        raise ConstellationContractError(
            f"stage must be an AccessStage or CoverageStage, got {stage!r}")

    def plan_document(self, stage, **kwargs) -> dict:
        """Plan and serialize in one call (the planner's wire format)."""
        return self.plan(stage, **kwargs).to_dict()
