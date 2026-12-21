"""Workbench controls for attitude stages (E21-01). Qt-free, like the
rest of ``viz.workbench``: the page layer renders :meth:`controls` as
widgets and runs :meth:`run` off the UI thread.

The panel owns no physics. It builds the typed stage from the control
values, plans it through :class:`AttitudePlanner` and hands back the
artifact document, so a Workbench run and a planner run produce the
identical artifact. :func:`summarise_history` is the display model for
an attitude history (sample count, span, worst pointing error, final
rate) -- the numbers a panel shows without importing the history type.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

from orbitopt.attitude import (ActuatorFidelity, ActuatorSpec, AttitudePlanner,
                               AttitudeStage, AttitudeState, InertiaTensor, PointingStage,
                               PointingTarget, SlewStage, capability_report)
from orbitopt.attitude.contracts import MISSION_FRAMES
from orbitopt.attitude.propagation import OrbitHistory, OrbitSample

DEFAULT_ORBIT_SAMPLES = (
    OrbitSample(0.0, (7.0e6, 0.0, 0.0), (0.0, 7.5e3, 0.0)),
    OrbitSample(60.0, (6.9e6, 7.0e5, 0.0), (-7.5e2, 7.4e3, 0.0)),
    OrbitSample(120.0, (6.6e6, 1.4e6, 0.0), (-1.5e3, 7.3e3, 0.0)),
)


def stage_from_controls(values: Mapping) -> "AttitudeStage":
    """Build the typed stage a panel's control values describe.

    ``kind`` is ``"pointing"`` or ``"slew"``; pointing needs ``mode``
    (``nadir`` / ``velocity`` / ``sun`` / ``fixed_inertial``) and slew
    needs ``desired_quaternion``; ``hold`` keeps the initial attitude.
    Every kind the capability report offers is buildable here. Actuator fidelity is a control, not a
    constant: ``saturated`` / ``saturated_lagged`` require the matching
    limit fields, enforced by :class:`ActuatorSpec`.
    """
    kind = str(values.get("kind", "pointing"))
    actuator = ActuatorSpec(
        kind=str(values.get("actuator_kind", "reaction_wheel")),
        fidelity=ActuatorFidelity(str(values.get("actuator_fidelity", "ideal"))),
        max_torque_n_m=values.get("max_torque_n_m"),
        lag_time_constant_s=values.get("lag_time_constant_s"))
    common = dict(
        stage_id=str(values.get("stage_id", "attitude-1")),
        start_s=float(values.get("start_s", 0.0)),
        end_s=float(values.get("end_s", 120.0)),
        frame=str(values.get("frame", "GCRS")),
        inertia=InertiaTensor(tuple(values.get("inertia_kg_m2", (10.0, 10.0, 10.0)))),
        actuator=actuator,
        kp=float(values.get("kp", 20.0)),
        kd=float(values.get("kd", 5.0)),
        tolerance_rad=float(values.get("tolerance_rad", 0.01)))
    if kind == "pointing":
        target = PointingTarget(
            mode=str(values.get("mode", "nadir")),
            body_axis=tuple(values.get("body_axis", (1.0, 0.0, 0.0))),
            fixed_direction=values.get("fixed_direction"))
        return PointingStage(kind="pointing", target=target, **common)
    if kind == "slew":
        desired = tuple(values.get("desired_quaternion", (1.0, 0.0, 0.0, 0.0)))
        if len(desired) != 4:
            raise ValueError(f"desired_quaternion needs 4 components, got {len(desired)}")
        return SlewStage(kind="slew", desired_quaternion=desired, **common)
    if kind == "hold":
        return AttitudeStage(kind="hold", **common)
    raise ValueError(f"unknown attitude stage kind {kind!r} (pointing, slew, hold)")


def default_orbit_history(frame: str = "GCRS") -> OrbitHistory:
    """A short circular-orbit history for a first Workbench run."""
    if frame not in MISSION_FRAMES:
        raise ValueError(f"frame {frame!r} not in {MISSION_FRAMES}")
    return OrbitHistory(frame=frame, samples=DEFAULT_ORBIT_SAMPLES)


def summarise_history(history_doc: Mapping) -> dict:
    """Display model for an ``attitude-history`` document (no types needed)."""
    samples = list(history_doc["samples"])
    errors = [s["pointing_error_rad"] for s in samples if s.get("pointing_error_rad") is not None]
    final = samples[-1]
    return {
        "stage_id": history_doc["stage_id"],
        "stage_kind": history_doc["stage_kind"],
        "frame": history_doc["frame"],
        "sample_count": len(samples),
        "start_s": samples[0]["t_s"],
        "end_s": samples[-1]["t_s"],
        "duration_s": samples[-1]["t_s"] - samples[0]["t_s"],
        "max_pointing_error_rad": max(errors) if errors else None,
        "max_pointing_error_deg": (math.degrees(max(errors)) if errors else None),
        "final_quaternion": list(final["quaternion"]),
        "final_omega_rad_s": list(final["omega_rad_s"]),
    }


@dataclass(frozen=True)
class AttitudeWorkbench:
    """The Qt-free model behind an attitude panel."""

    planner: AttitudePlanner = field(default_factory=AttitudePlanner)
    orbit_history: OrbitHistory = field(default_factory=default_orbit_history)

    def controls(self) -> dict:
        """Selectable control values, straight from the capability report."""
        report = capability_report()
        return {
            "stage_kinds": report["stage_kinds"],
            "actuator_kinds": report["actuator_kinds"],
            "actuator_fidelities": report["actuator_fidelities"],
            "pointing_modes": report["pointing_modes"],
            "frames": report["frames"],
            "torque_models": report["torque_models"],
            "not_modelled": report["not_modelled"],
            "defaults": {"kind": "pointing", "mode": "nadir",
                         "actuator_kind": "reaction_wheel", "actuator_fidelity": "ideal",
                         "frame": "GCRS", "start_s": 0.0, "end_s": 120.0,
                         "kp": 20.0, "kd": 5.0, "tolerance_rad": 0.01},
        }

    def run(self, values: Mapping, *, initial: AttitudeState | None = None,
            dt_s: float = 0.05, sample_every: int = 1, provenance: str = "workbench") -> dict:
        """Plan the stage the controls describe; return the artifact document."""
        stage = stage_from_controls(values)
        if initial is None:
            initial = AttitudeState(t_s=stage.start_s, quaternion=(1.0, 0.0, 0.0, 0.0))
        return self.planner.plan_document(
            stage, initial, orbit_history=self.orbit_history, dt_s=dt_s,
            sample_every=sample_every, provenance=provenance)

    def history_summary(self, artifact_doc: Mapping) -> dict:
        return summarise_history(artifact_doc["history"])
