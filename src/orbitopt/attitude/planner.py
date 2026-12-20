"""Planner capability metadata for attitude stages (E21-01).

A planner (the agent runtime, a Workbench panel, a future mission
planner) asks :func:`capability_report` what this package can do before
it writes a stage -- stage kinds, actuator kinds and the fidelity each
kind can honestly claim, frames, torque models, and what the run
discloses as not modelled. The report is plain JSON-safe data derived
from the contract vocabularies, so it cannot drift from what
:class:`~orbitopt.attitude.contracts.AttitudeStage` accepts:
:func:`check_stage_supported` re-validates a stage against it.

:class:`AttitudePlanner` is the thin entry point: plan a stage over an
orbit history and get back a serialized-ready :class:`AttitudeArtifact`
carrying the fidelity disclosure. Planning never invents an orbit
history or an initial state -- both are caller-supplied.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .contracts import (ACTUATOR_FIDELITIES, ACTUATOR_KINDS, MISSION_FRAMES,
                        NOT_MODELLED, POINTING_MODES, STAGE_KINDS,
                        AttitudeArtifact, AttitudeContractError, AttitudeHistory,
                        AttitudeStage, AttitudeState)
from .propagation import OrbitHistory, run_stage

PLANNER_CAPABILITY_VERSION = "attitude-planner-1.0"


@dataclass(frozen=True)
class AttitudeCapability:
    """What the attitude planner can plan, in planner-facing terms."""

    stage_kinds: tuple[str, ...] = STAGE_KINDS
    actuator_kinds: tuple[str, ...] = ACTUATOR_KINDS
    actuator_fidelities: tuple[str, ...] = ACTUATOR_FIDELITIES
    pointing_modes: tuple[str, ...] = POINTING_MODES
    frames: tuple[str, ...] = MISSION_FRAMES
    torque_models: tuple[str, ...] = ("torque_free", "constant_torque", "pd_control")
    drives_from_orbit_history: bool = True
    not_modelled: tuple[str, ...] = NOT_MODELLED

    def to_dict(self) -> dict:
        return {"schema_version": PLANNER_CAPABILITY_VERSION,
                "kind": "attitude-planner-capability",
                "stage_kinds": list(self.stage_kinds),
                "actuator_kinds": list(self.actuator_kinds),
                "actuator_fidelities": list(self.actuator_fidelities),
                "pointing_modes": list(self.pointing_modes),
                "frames": list(self.frames),
                "torque_models": list(self.torque_models),
                "drives_from_orbit_history": self.drives_from_orbit_history,
                "not_modelled": list(self.not_modelled)}


def capability_report(capability: AttitudeCapability | None = None) -> dict:
    """The JSON-safe capability report a planner embeds in its plan."""
    return (capability or AttitudeCapability()).to_dict()


def check_stage_supported(stage: AttitudeStage,
                          capability: AttitudeCapability | None = None) -> None:
    """Refuse a stage the capability report does not cover (fail-closed)."""
    cap = capability or AttitudeCapability()
    if stage.kind not in cap.stage_kinds:
        raise AttitudeContractError(
            f"stage kind {stage.kind!r} not in planner capabilities {cap.stage_kinds}")
    if stage.actuator.kind not in cap.actuator_kinds:
        raise AttitudeContractError(
            f"actuator kind {stage.actuator.kind!r} not in planner capabilities {cap.actuator_kinds}")
    if stage.actuator.fidelity.level not in cap.actuator_fidelities:
        raise AttitudeContractError(
            f"actuator fidelity {stage.actuator.fidelity.level!r} not in planner "
            f"capabilities {cap.actuator_fidelities}")
    if stage.frame not in cap.frames:
        raise AttitudeContractError(
            f"frame {stage.frame!r} not in planner capabilities {cap.frames}")
    if stage.kind == "pointing":
        from .contracts import PointingStage

        if isinstance(stage, PointingStage) and stage.target.mode not in cap.pointing_modes:
            raise AttitudeContractError(
                f"pointing mode {stage.target.mode!r} not in planner capabilities {cap.pointing_modes}")


class AttitudePlanner:
    """Plan attitude stages into artifacts, with fidelity disclosure."""

    def __init__(self, capability: AttitudeCapability | None = None):
        self.capability = capability or AttitudeCapability()

    def report(self) -> dict:
        return self.capability.to_dict()

    def plan(self, stage: AttitudeStage, initial: AttitudeState, *,
             orbit_history: OrbitHistory | None = None, dt_s: float = 0.01,
             sample_every: int = 1,
             external_torque_n_m: Sequence[float] = (0.0, 0.0, 0.0),
             timescale: str = "TDB", provenance: str = "") -> AttitudeArtifact:
        """Run ``stage`` from ``initial`` and return its artifact.

        ``timescale`` / ``provenance`` label the artifact only; the
        integration itself is on elapsed seconds from ``stage.start_s``."""
        check_stage_supported(stage, self.capability)
        history: AttitudeHistory = run_stage(
            stage, initial, orbit_history=orbit_history, dt_s=dt_s,
            sample_every=sample_every, external_torque_n_m=external_torque_n_m)
        return AttitudeArtifact(stage=stage, history=history, timescale=timescale,
                                actuator_fidelity=stage.actuator.fidelity.level,
                                not_modelled=self.capability.not_modelled,
                                provenance=provenance)

    def plan_document(self, stage: AttitudeStage, initial: AttitudeState, **kwargs) -> dict:
        """Plan and serialize in one call (the planner's wire format)."""
        return self.plan(stage, initial, **kwargs).to_dict()
