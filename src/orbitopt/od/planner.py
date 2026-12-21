"""Planner capability metadata for orbit-determination stages (E24-01).

Derived from the contract registries, so the report cannot drift from
what :class:`~orbitopt.od.contracts.EstimationStage` accepts:
:func:`check_stage_supported` re-validates a stage against it.
"""
from __future__ import annotations

from dataclasses import dataclass

from .contracts import (BIAS_KINDS, ESTIMATION_KINDS, INERTIAL_FRAMES, MEASUREMENT_TYPES,
                        MISSION_FRAMES, NOT_MODELLED, ODContractError, STATE_COMPONENTS,
                        EPOCH_TIMESCALES, EstimationStage)

PLANNER_CAPABILITY_VERSION = "od-planner-1.0"


@dataclass(frozen=True)
class OdCapability:
    """What the OD planner can declare, in planner-facing terms."""

    measurement_kinds: tuple[str, ...] = tuple(MEASUREMENT_TYPES)
    bias_kinds: tuple[str, ...] = BIAS_KINDS
    estimation_kinds: tuple[str, ...] = tuple(ESTIMATION_KINDS)
    frames: tuple[str, ...] = MISSION_FRAMES
    inertial_frames: tuple[str, ...] = INERTIAL_FRAMES
    timescales: tuple[str, ...] = EPOCH_TIMESCALES
    state_components: tuple[str, ...] = STATE_COMPONENTS
    batch_least_squares_solved: bool = True
    not_modelled: tuple[str, ...] = NOT_MODELLED

    def to_dict(self) -> dict:
        return {"schema_version": PLANNER_CAPABILITY_VERSION,
                "kind": "od-planner-capability",
                "measurement_kinds": list(self.measurement_kinds),
                "bias_kinds": list(self.bias_kinds),
                "estimation_kinds": list(self.estimation_kinds),
                "frames": list(self.frames),
                "inertial_frames": list(self.inertial_frames),
                "timescales": list(self.timescales),
                "state_components": list(self.state_components),
                "batch_least_squares_solved": self.batch_least_squares_solved,
                "not_modelled": list(self.not_modelled)}


def capability_report(capability: OdCapability | None = None) -> dict:
    """The JSON-safe capability report a planner embeds in its plan."""
    return (capability or OdCapability()).to_dict()


def check_stage_supported(stage: EstimationStage, capability: OdCapability | None = None) -> None:
    """Refuse a stage the capability report does not cover (fail-closed)."""
    cap = capability or OdCapability()
    if stage.kind not in cap.estimation_kinds:
        raise ODContractError(f"estimation kind {stage.kind!r} not in planner capabilities "
                              f"{cap.estimation_kinds}")
    for kind in stage.measurement_kinds:
        if kind not in cap.measurement_kinds:
            raise ODContractError(f"measurement kind {kind!r} not in planner capabilities "
                                  f"{cap.measurement_kinds}")
    if stage.frame not in cap.inertial_frames:
        raise ODContractError(f"frame {stage.frame!r} not in planner inertial capabilities "
                              f"{cap.inertial_frames}")
    if stage.timescale not in cap.timescales:
        raise ODContractError(f"timescale {stage.timescale!r} not in planner capabilities "
                              f"{cap.timescales}")
    for bias in stage.biases:
        if bias.kind not in cap.bias_kinds:
            raise ODContractError(f"bias kind {bias.kind!r} not in planner capabilities "
                                  f"{cap.bias_kinds}")


class OdPlanner:
    """Declare and check estimation stages against the capability report.

    Planning a batch fit is :func:`orbitopt.od.estimation.estimate_batch`;
    this class owns only the capability surface, like
    :class:`orbitopt.attitude.planner.AttitudePlanner` owns its report.
    """

    def __init__(self, capability: OdCapability | None = None):
        self.capability = capability or OdCapability()

    def report(self) -> dict:
        return self.capability.to_dict()

    def check(self, stage: EstimationStage) -> None:
        check_stage_supported(stage, self.capability)
