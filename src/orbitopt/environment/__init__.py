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
* :mod:`~orbitopt.environment.ephemerides` and
  :mod:`~orbitopt.environment.third_body` (E20-03) -- pluggable body-position
  providers (an analytical JPL-fit fallback plus the interface a DE/SPICE
  provider implements) and Sun/Moon/planet gravity evaluated through Battin's
  cancellation-free ``f(q)`` grouping with analytical partials.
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
from .ephemerides import (AU_M, AnalyticalKeplerianEphemeris, CallableEphemeris, CENTRAL_BODY,
                          EphemerisProvider, FixedPositionEphemeris,
                          J2000_OBLIQUITY_DEG, JPL_KEPLERIAN_ELEMENTS,
                          JPL_TABLE1_EPOCH_RANGE_MJD2000,
                          LUNAR_MEAN_ELEMENTS, LUNISOLAR_BODIES, PERTURBING_BODIES,
                          PLANET_BODIES, PerturbingBody, known_bodies,
                          require_ephemeris_provider, require_perturbing_body)
from .errors import (ConfigSerializationError, ContractRegistrationError,
                     EphemerisContractError, FrameContractError,
                     SpacecraftContractError, SpaceEnvironmentError,
                     ValidityViolationError)
from .frames import INERTIAL_FRAMES, MISSION_FRAMES
from .gravity import (BUILTIN_EARTH_GRAVITY_FIELD_ID, BUILTIN_EARTH_GRAVITY_MODEL_ID,
                      GravityField, SphericalHarmonicGravityModel, alf_table,
                      builtin_earth_gravity_model, catalog_field_ids, load_catalog_field,
                      load_gfc, prime_meridian_rad)
from .models import (BUILTIN_MODEL_CLASSES, CannonballSRPModel,
                     CentralGravityModel, ExponentialAtmosphereDragModel,
                     J2GravityModel, builtin_models)
from .registry import REGISTRY_SCHEMA_VERSION, ForceModelRegistry, default_registry
from .spacecraft import SpacecraftProperties
from .spaceweather import SpaceWeatherIndices
from .stack import (STACK_SCHEMA_FILE, STACK_SCHEMA_VERSION, ForceModelStack)
from .third_body import (ThirdBodyGravityModel, third_body_acceleration,
                         third_body_direct_acceleration, third_body_jacobian,
                         third_body_models)
from .validity import (BREACH_POLICIES, ValidityDomain, ValidityFinding,
                       check_domain, enforce_findings)

__all__ = [
    "ATMOSPHERE_MODEL_CLASSES", "AU_M", "AnalyticalKeplerianEphemeris", "BREACH_POLICIES",
    "BUILTIN_EARTH_GRAVITY_FIELD_ID", "BUILTIN_EARTH_GRAVITY_MODEL_ID", "BUILTIN_MODEL_CLASSES",
    "CENTRAL_BODY", "CallableEphemeris", "CannonballSRPModel", "CentralGravityModel",
    "ConfigSerializationError", "ContractRegistrationError", "EARTH_EQUATORIAL_RADIUS_M",
    "EARTH_J2_UNNORMALIZED", "EARTH_OMEGA_RAD_S", "EmpiricalThermosphereDragModel",
    "EnvironmentSample", "EphemerisContractError", "EphemerisProvider",
    "ExponentialAtmosphereDragModel", "FixedPositionEphemeris", "ForceModel",
    "ForceModelMetadata", "ForceModelRegistry", "ForceModelStack", "FrameContractError",
    "GravityField", "HarrisPriesterDragModel", "INERTIAL_FRAMES", "J2000_OBLIQUITY_DEG",
    "J2GravityModel", "JPL_KEPLERIAN_ELEMENTS", "JPL_TABLE1_EPOCH_RANGE_MJD2000",
    "LUNAR_MEAN_ELEMENTS", "LUNISOLAR_BODIES", "MISSION_FRAMES", "MU_EARTH_M3_S2",
    "PERTURBING_BODIES", "PLANET_BODIES", "PerturbingBody", "REGISTRY_SCHEMA_VERSION",
    "REQUIRED_INPUT_VOCABULARY", "SRP_PRESSURE_AT_1AU_PA", "STACK_SCHEMA_FILE",
    "STACK_SCHEMA_VERSION", "SpaceEnvironmentError", "SpaceWeatherIndices",
    "SpacecraftContractError", "SpacecraftProperties", "SphericalHarmonicGravityModel",
    "ThirdBodyGravityModel", "USStdAtmosphere1976DragModel", "ValidityDomain", "ValidityFinding",
    "ValidityViolationError", "alf_table", "builtin_earth_gravity_model", "builtin_models",
    "catalog_field_ids", "check_domain", "default_registry", "empirical_density_kg_m3",
    "enforce_findings", "harris_priester_density_kg_m3", "known_bodies", "load_catalog_field",
    "load_gfc", "prime_meridian_rad", "require_ephemeris_provider", "require_perturbing_body",
    "solar_unit_vector_eci", "third_body_acceleration", "third_body_direct_acceleration",
    "third_body_jacobian", "third_body_models", "us76_density_kg_m3", "us76_state",
]
