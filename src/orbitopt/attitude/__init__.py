"""Typed attitude and pointing stages (E21-01, epic #539).

Register rigid-body pointing and slew stages driven by orbit histories,
with declared actuator fidelity, propagated attitude histories, planner
capability metadata and Workbench exposure. Reuses the package's one
frame vocabulary and epoch timescales; independent qualification of the
propagation itself is E21-02.

* :mod:`.contracts` -- typed stages, actuators, fidelity, histories,
  artifacts and the ``attitude-stage-1.0.json`` schema.
* :mod:`.propagation` -- Euler rigid-body propagation, PD slew/pointing
  control through the declared actuator fidelity, orbit-history targets.
* :mod:`.planner` -- planner capability report and :class:`AttitudePlanner`.
"""
from .contracts import (ACTUATOR_FIDELITIES, ACTUATOR_KINDS, MISSION_FRAMES,
                        NOT_MODELLED, POINTING_MODES, SCHEMA_FILE, SCHEMA_VERSION,
                        STAGE_KINDS, ActuatorFidelity, ActuatorSpec, AttitudeArtifact,
                        AttitudeContractError, AttitudeHistory,
                        AttitudeSample, AttitudeStage, AttitudeState, InertiaTensor,
                        PointingStage, PointingTarget, SlewStage, validate_document)
from .planner import (PLANNER_CAPABILITY_VERSION, AttitudeCapability, AttitudePlanner,
                      capability_report, check_stage_supported)
from .propagation import (OrbitHistory, OrbitSample, apply_dcm, dcm_from_quaternion,
                          history_target, pointing_error_rad, propagate_constant_torque,
                          propagate_torque_free, quat_inverse, quat_mul, quat_normalize,
                          run_stage, shortest_arc_quaternion)

__all__ = [
    "ACTUATOR_FIDELITIES", "ACTUATOR_KINDS", "MISSION_FRAMES", "NOT_MODELLED",
    "PLANNER_CAPABILITY_VERSION", "POINTING_MODES", "SCHEMA_FILE", "SCHEMA_VERSION",
    "STAGE_KINDS", "ActuatorFidelity", "ActuatorSpec", "AttitudeArtifact",
    "AttitudeCapability", "AttitudeContractError", "AttitudeHistory", "AttitudePlanner",
    "AttitudeSample", "AttitudeStage", "AttitudeState", "InertiaTensor", "OrbitHistory",
    "OrbitSample", "PointingStage", "PointingTarget", "SlewStage", "apply_dcm",
    "capability_report", "check_stage_supported", "dcm_from_quaternion",
    "history_target", "pointing_error_rad", "propagate_constant_torque",
    "propagate_torque_free", "quat_inverse", "quat_mul", "quat_normalize", "run_stage",
    "shortest_arc_quaternion", "validate_document",
]
