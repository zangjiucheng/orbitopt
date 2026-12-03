"""The Space Environment Contract (E20-01, epic #504).

One contract for every perturbation model, so high-fidelity environment
work has a place to plug in without touching the dynamics engine:

* :class:`~orbitopt.environment.contract.ForceModel` -- the protocol a
  perturbation implements: ``acceleration(sample)`` returning m/s^2,
  optional analytical partials, and a mandatory
  :class:`~orbitopt.environment.contract.ForceModelMetadata`` disclosure
  (frame requirement, validity domain, fidelity, accuracy claim,
  authoritative reference, per-number data provenance).
* :class:`~orbitopt.environment.registry.ForceModelRegistry` -- registration
  (fail-closed: incomplete metadata never registers), capability lookup
  (``suitable_for``) and same-sample comparison (``compare``).
* :class:`~orbitopt.environment.stack.ForceModelStack` -- the composable,
  toggleable selection a propagator would consume: frame contract,
  per-member validity enforcement (warnings or errors), summed
  acceleration, and a strict-JSON deterministic configuration
  (``orbitopt/schemas/force-stack-1.0.json``, SHA-256 ``canonical_digest``).
* :class:`~orbitopt.environment.spacecraft.SpacecraftProperties` -- the
  standardized mass / area / C_D / C_R record the non-gravitational models
  demand.

Stdlib + jsonschema only, like the rest of the contract layer: importing
this package must never drag in numpy/astropy/tudat.
"""
from .adapters import (ECLIPTIC_J2000_OBLIQUITY_RAD, POSITION_UNITS,
                       REFERENCE_THIRD_BODY_GM,
                       SPICE_STANDARD_KERNELS_COVERAGE_MJD2000, BackendGate,
                       EphemerisBackend, NbodyKeplerPointMassBackend,
                       ReferenceThirdBodyModel, TudatSpiceBackend,
                       catalogue_accuracy, ecliptic_to_equatorial,
                       foundation_models, normalize_backend_center,
                       normalize_backend_frame, require_backend,
                       third_body_direct_acceleration, unit_factor_to_metres,
                       validate_backend, validate_coverage)
from .constants import (EARTH_EQUATORIAL_RADIUS_M, EARTH_J2_UNNORMALIZED,
                        EARTH_OMEGA_RAD_S, MU_EARTH_M3_S2,
                        SRP_PRESSURE_AT_1AU_PA)
from .contract import (REQUIRED_INPUT_VOCABULARY, EnvironmentSample,
                       ForceModel, ForceModelMetadata)
from .errors import (BackendUnavailableError, ConfigSerializationError,
                     ContractRegistrationError, FrameContractError,
                     SpacecraftContractError, SpaceEnvironmentError,
                     UnitContractError, ValidityViolationError)
from .frames import INERTIAL_FRAMES, MISSION_FRAMES
from .models import (BUILTIN_MODEL_CLASSES, CannonballSRPModel,
                     CentralGravityModel, ExponentialAtmosphereDragModel,
                     J2GravityModel, builtin_models)
from .registry import REGISTRY_SCHEMA_VERSION, ForceModelRegistry, default_registry
from .spacecraft import SpacecraftProperties
from .stack import (STACK_SCHEMA_FILE, STACK_SCHEMA_VERSION, ForceModelStack)
from .validity import (BREACH_POLICIES, ValidityDomain, ValidityFinding,
                       check_domain, enforce_findings)

__all__ = [
    "BREACH_POLICIES", "BUILTIN_MODEL_CLASSES", "BackendGate",
    "BackendUnavailableError", "CannonballSRPModel",
    "CentralGravityModel", "ConfigSerializationError", "ContractRegistrationError",
    "EARTH_EQUATORIAL_RADIUS_M", "EARTH_J2_UNNORMALIZED", "EARTH_OMEGA_RAD_S",
    "ECLIPTIC_J2000_OBLIQUITY_RAD", "EnvironmentSample", "EphemerisBackend",
    "ExponentialAtmosphereDragModel", "FrameContractError", "ForceModel",
    "ForceModelMetadata", "ForceModelRegistry", "ForceModelStack",
    "INERTIAL_FRAMES", "J2GravityModel", "MISSION_FRAMES", "MU_EARTH_M3_S2",
    "NbodyKeplerPointMassBackend", "POSITION_UNITS",
    "REGISTRY_SCHEMA_VERSION", "REQUIRED_INPUT_VOCABULARY",
    "REFERENCE_THIRD_BODY_GM",
    "SRP_PRESSURE_AT_1AU_PA", "SPICE_STANDARD_KERNELS_COVERAGE_MJD2000",
    "STACK_SCHEMA_FILE", "STACK_SCHEMA_VERSION",
    "ReferenceThirdBodyModel", "SpacecraftContractError", "SpacecraftProperties",
    "SpaceEnvironmentError", "TudatSpiceBackend", "UnitContractError",
    "ValidityDomain", "ValidityFinding", "ValidityViolationError",
    "builtin_models", "catalogue_accuracy", "check_domain", "default_registry",
    "ecliptic_to_equatorial", "enforce_findings", "foundation_models",
    "normalize_backend_center", "normalize_backend_frame", "require_backend",
    "third_body_direct_acceleration", "unit_factor_to_metres",
    "validate_backend", "validate_coverage",
]
