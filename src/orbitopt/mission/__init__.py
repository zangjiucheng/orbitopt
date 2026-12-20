"""orbitopt mission integration (Epic #215, End-to-End Mission Integration).

The chain ``Launch Site -> Liftoff -> MECO -> Separation -> SECO -> Parking
Orbit -> Orbit Propagation`` stitched together through one contract: every
segment (Ascent, Flight Lab / 6-DOF, TudatPy propagation, ...) consumes and
produces a :class:`~orbitopt.mission.contract.HandoffState` and implements
:class:`~orbitopt.mission.contract.MissionSegment`, and every boundary is
gated by the continuity/conservation checks of
:mod:`orbitopt.mission.contract`.

Like orbitopt.flightlab.contract, this package is contract-first and needs
nothing but the standard library + jsonschema (+ orbitopt.timescales): no
numpy, no Qt, no compute stack, so producers and consumers on either side
of a segment boundary never import each other. The M-02 ascent transform
(:mod:`orbitopt.mission.ascent`) adds only the pure-stdlib flightlab
checks; the numpy/astropy frame bridge is imported lazily when a track
actually needs converting. The one exception is the opt-in M-04 unified
runner :mod:`orbitopt.mission.launch_pipeline` (import it directly, never
through this package): it drives the real ascent optimizer and therefore
needs the compute stack.

E12-01 (:mod:`orbitopt.mission.multispacecraft`) builds on this contract
for rendezvous missions: two or more spacecraft share one frame/epoch, fly
Target/Chaser roles, and replay on one unified TDB-seconds timeline --
without changing the single-spacecraft ``HandoffState`` interface at all.
"""
from orbitopt.mission.ascent import (
    AscentHandoffReport,
    ElementTolerances,
    ascent_handoff_state,
    check_ascent_to_parking_orbit,
    epoch_at_ascent_time,
    parking_orbit_elements,
)
from orbitopt.mission.contract import (
    EPOCH_TIMESCALES,
    MISSION_FRAMES,
    SCHEMA_VERSION,
    Epoch,
    HandoffCheck,
    HandoffReport,
    HandoffState,
    HandoffTolerances,
    MissionSegment,
    SegmentResult,
    check_epoch_continuity,
    check_handoff,
    check_handoff_chain,
    check_mass_conservation,
    check_position_continuity,
    check_velocity_continuity,
    is_valid_state_document,
    run_checked,
    state_from_dict,
    state_to_dict,
    validate_state,
)
from orbitopt.mission.plan import (
    PLAN_SCHEMA,
    PLAN_SCHEMA_VERSION,
    PLAN_SCHEMAS,
    SUPPORTED_TOOLS,
    Approval,
    Binding,
    Constraint,
    InvalidPlanError,
    MissionPlan,
    OutputDecl,
    PlanError,
    PlanErrorCode,
    ResourceBudget,
    ResourceRequirement,
    Stage,
    VerifierRequirement,
    approve,
    is_approved,
    load_plan,
    parse_plan,
    schema_for,
    validate_approval,
    validate_plan,
    write_plan,
)
from orbitopt.mission.multispacecraft import (
    MISSION_EVENT_KINDS,
    ROLES,
    MissionEvent,
    MissionTolerances,
    MissionValidationReport,
    MultiSpacecraftMission,
    RelativeState,
    SpacecraftSpec,
    Zone,
    build_unified_replay,
    mission_from_dict,
    mission_to_dict,
    relative_state_from_dict,
    relative_state_from_tracks,
    relative_state_to_dict,
    validate_mission,
)

__all__ = [
    "PLAN_SCHEMA",
    "PLAN_SCHEMA_VERSION",
    "PLAN_SCHEMAS",
    "SUPPORTED_TOOLS",
    "Approval",
    "AscentHandoffReport",
    "Binding",
    "Constraint",
    "EPOCH_TIMESCALES",
    "ElementTolerances",
    "MISSION_EVENT_KINDS",
    "MISSION_FRAMES",
    "ROLES",
    "SCHEMA_VERSION",
    "Epoch",
    "HandoffCheck",
    "HandoffReport",
    "HandoffState",
    "HandoffTolerances",
    "InvalidPlanError",
    "MissionEvent",
    "MissionPlan",
    "MissionSegment",
    "MissionTolerances",
    "MissionValidationReport",
    "MultiSpacecraftMission",
    "RelativeState",
    "SegmentResult",
    "SpacecraftSpec",
    "OutputDecl",
    "PlanError",
    "PlanErrorCode",
    "ResourceBudget",
    "ResourceRequirement",
    "Stage",
    "VerifierRequirement",
    "Zone",
    "approve",
    "ascent_handoff_state",
    "build_unified_replay",
    "check_ascent_to_parking_orbit",
    "check_epoch_continuity",
    "check_handoff",
    "check_handoff_chain",
    "check_mass_conservation",
    "check_position_continuity",
    "check_velocity_continuity",
    "epoch_at_ascent_time",
    "is_approved",
    "is_valid_state_document",
    "load_plan",
    "mission_from_dict",
    "mission_to_dict",
    "parking_orbit_elements",
    "parse_plan",
    "relative_state_from_dict",
    "relative_state_from_tracks",
    "relative_state_to_dict",
    "run_checked",
    "schema_for",
    "state_from_dict",
    "state_to_dict",
    "validate_approval",
    "validate_mission",
    "validate_plan",
    "validate_state",
    "write_plan",
]
