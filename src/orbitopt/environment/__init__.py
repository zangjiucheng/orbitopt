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
* :class:`~orbitopt.environment.spaceweather.SpaceWeatherIndices` -- the
  F10.7 / Ap / Kp activity record the tiered atmosphere models of
  :mod:`.atmosphere` consume through the ``"space_weather"`` required-input
  hook (fed by E20-07).

Stdlib + jsonschema only, like the rest of the contract layer: importing
this package must never drag in numpy/astropy/tudat.
"""
from .atmosphere import (ATMOSPHERE_MODEL_CLASSES, EmpiricalThermosphereDragModel,
                         HarrisPriesterDragModel, USStdAtmosphere1976DragModel,
                         empirical_density_kg_m3, harris_priester_density_kg_m3,
                         solar_unit_vector_eci, us76_density_kg_m3, us76_state)
from .constants import (EARTH_EQUATORIAL_RADIUS_M, EARTH_J2_UNNORMALIZED,
                        EARTH_OMEGA_RAD_S, MU_EARTH_M3_S2,
                        SRP_PRESSURE_AT_1AU_PA)
from .contract import (REQUIRED_INPUT_VOCABULARY, EnvironmentSample,
                       ForceModel, ForceModelMetadata)
from .errors import (ConfigSerializationError, ContractRegistrationError,
                     FrameContractError, SpacecraftContractError,
                     SpaceEnvironmentError, ValidityViolationError)
from .frames import INERTIAL_FRAMES, MISSION_FRAMES
from .models import (BUILTIN_MODEL_CLASSES, CannonballSRPModel,
                     CentralGravityModel, ExponentialAtmosphereDragModel,
                     J2GravityModel, builtin_models)
from .registry import REGISTRY_SCHEMA_VERSION, ForceModelRegistry, default_registry
from .spacecraft import SpacecraftProperties
from .spaceweather import SpaceWeatherIndices
from .stack import (STACK_SCHEMA_FILE, STACK_SCHEMA_VERSION, ForceModelStack)
from .validity import (BREACH_POLICIES, ValidityDomain, ValidityFinding,
                       check_domain, enforce_findings)

__all__ = [
    "ATMOSPHERE_MODEL_CLASSES", "BREACH_POLICIES", "BUILTIN_MODEL_CLASSES",
    "CannonballSRPModel", "CentralGravityModel", "ConfigSerializationError",
    "ContractRegistrationError", "EARTH_EQUATORIAL_RADIUS_M", "EARTH_J2_UNNORMALIZED",
    "EARTH_OMEGA_RAD_S",
    "EmpiricalThermosphereDragModel", "EnvironmentSample", "ExponentialAtmosphereDragModel",
    "FrameContractError", "ForceModel",
    "ForceModelMetadata", "ForceModelRegistry", "ForceModelStack",
    "HarrisPriesterDragModel",
    "INERTIAL_FRAMES", "J2GravityModel", "MISSION_FRAMES", "MU_EARTH_M3_S2",
    "REGISTRY_SCHEMA_VERSION", "REQUIRED_INPUT_VOCABULARY",
    "SRP_PRESSURE_AT_1AU_PA", "STACK_SCHEMA_FILE", "STACK_SCHEMA_VERSION",
    "SpaceWeatherIndices",
    "SpacecraftContractError", "SpacecraftProperties", "SpaceEnvironmentError",
    "USStdAtmosphere1976DragModel",
    "ValidityDomain", "ValidityFinding", "ValidityViolationError",
    "builtin_models", "check_domain", "default_registry", "empirical_density_kg_m3",
    "enforce_findings", "harris_priester_density_kg_m3", "solar_unit_vector_eci",
    "us76_density_kg_m3", "us76_state",
]
