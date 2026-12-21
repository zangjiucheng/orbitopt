"""Planner capability metadata for conjunction screening (E25-01).

Derived from the contract registries, so the report cannot drift from
what :class:`~orbitopt.ssa.contracts.ScreeningRequest` accepts:
:func:`check_request_supported` re-validates a request against it. The
capability states plainly what screening does and does not do: linear
closest approach, encounter-plane Pc only when both covariances are
applicable, and no covariance propagation.
"""
from __future__ import annotations

from dataclasses import dataclass

from .contracts import (CATALOG_SOURCE_KINDS, CATALOG_QUALITIES, COVARIANCE_KINDS,
                        INERTIAL_FRAMES, MISSION_FRAMES, NOT_MODELLED, OBJECT_CLASSES,
                        SSAContractError, ScreeningRequest)
from orbitopt.mission.contract import EPOCH_TIMESCALES

PLANNER_CAPABILITY_VERSION = "ssa-planner-1.0"


@dataclass(frozen=True)
class SsaCapability:
    """What the conjunction-screening planner can declare, in planner-facing terms."""

    source_kinds: tuple[str, ...] = CATALOG_SOURCE_KINDS
    catalog_qualities: tuple[str, ...] = CATALOG_QUALITIES
    object_classes: tuple[str, ...] = OBJECT_CLASSES
    covariance_kinds: tuple[str, ...] = COVARIANCE_KINDS
    frames: tuple[str, ...] = MISSION_FRAMES
    inertial_frames: tuple[str, ...] = INERTIAL_FRAMES
    timescales: tuple[str, ...] = EPOCH_TIMESCALES
    screening_method: str = "linear_closest_approach"
    pc_method: str = "encounter_plane_2d_gaussian"
    pc_requires_both_covariances_applicable: bool = True
    covariance_propagation_modelled: bool = False
    not_modelled: tuple[str, ...] = NOT_MODELLED

    def to_dict(self) -> dict:
        return {"schema_version": PLANNER_CAPABILITY_VERSION,
                "kind": "ssa-planner-capability",
                "source_kinds": list(self.source_kinds),
                "catalog_qualities": list(self.catalog_qualities),
                "object_classes": list(self.object_classes),
                "covariance_kinds": list(self.covariance_kinds),
                "frames": list(self.frames),
                "inertial_frames": list(self.inertial_frames),
                "timescales": list(self.timescales),
                "screening_method": self.screening_method,
                "pc_method": self.pc_method,
                "pc_requires_both_covariances_applicable": self.pc_requires_both_covariances_applicable,
                "covariance_propagation_modelled": self.covariance_propagation_modelled,
                "not_modelled": list(self.not_modelled)}


def capability_report(capability: SsaCapability | None = None) -> dict:
    """The JSON-safe capability report a planner embeds in its plan."""
    return (capability or SsaCapability()).to_dict()


def check_request_supported(request: ScreeningRequest,
                            capability: SsaCapability | None = None) -> None:
    """Refuse a request the capability report does not cover (fail-closed)."""
    if not isinstance(request, ScreeningRequest):
        raise SSAContractError(f"check_request_supported needs a ScreeningRequest, got {request!r}")
    cap = capability or SsaCapability()
    if request.primary.frame not in cap.inertial_frames:
        raise SSAContractError(f"primary frame {request.primary.frame!r} not in planner inertial "
                               f"capabilities {cap.inertial_frames}")
    if request.primary.timescale not in cap.timescales:
        raise SSAContractError(f"primary timescale {request.primary.timescale!r} not in planner "
                               f"capabilities {cap.timescales}")
    for entry in request.catalog_entries:
        if entry.source.source_kind not in cap.source_kinds:
            raise SSAContractError(f"source kind {entry.source.source_kind!r} not in planner "
                                   f"capabilities {cap.source_kinds}")
        if entry.source.quality not in cap.catalog_qualities:
            raise SSAContractError(f"catalog quality {entry.source.quality!r} not in planner "
                                   f"capabilities {cap.catalog_qualities}")
        if entry.object_class not in cap.object_classes:
            raise SSAContractError(f"object class {entry.object_class!r} not in planner "
                                   f"capabilities {cap.object_classes}")
        if entry.covariance_kind not in cap.covariance_kinds:
            raise SSAContractError(f"covariance kind {entry.covariance_kind!r} not in planner "
                                   f"capabilities {cap.covariance_kinds}")


class SsaPlanner:
    """Declare and check screening requests against the capability report.

    Running a screen is :func:`orbitopt.ssa.screening.screen_conjunctions`;
    this class owns only the capability surface, like
    :class:`orbitopt.od.planner.OdPlanner` owns its report.
    """

    def __init__(self, capability: SsaCapability | None = None):
        self.capability = capability or SsaCapability()

    def report(self) -> dict:
        return self.capability.to_dict()

    def check(self, request: ScreeningRequest) -> None:
        check_request_supported(request, self.capability)
