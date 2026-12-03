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
from .space_weather import (BUNDLED_CACHE_DIR, BUNDLED_TABLE_VERSION, CacheRecord,
                            ConstantSpaceWeather, DailyIndexRow, DailyIndexTable,
                            HistoricalSpaceWeather, SpaceWeatherCacheError,
                            SpaceWeatherOutOfRange, SpaceWeatherParseError,
                            SpaceWeatherProvider, SpaceWeatherSample,
                            StochasticSpaceWeather, StormPreset, StormPresetSpaceWeather,
                            StormTimelineNode, centered_rolling_f107a, list_storm_presets,
                            load_space_weather_cache, merge_daily_index_rows, parse_gfz_kp_daily,
                            parse_kyoto_dst_1min, parse_swpc_cssi_csv, storm_preset,
                            to_space_weather_indices, write_space_weather_cache)
from .spacecraft import SpacecraftProperties
from .stack import (STACK_SCHEMA_FILE, STACK_SCHEMA_VERSION, ForceModelStack)
from .validity import (BREACH_POLICIES, ValidityDomain, ValidityFinding,
                       check_domain, enforce_findings)

__all__ = [
    "BREACH_POLICIES", "BUILTIN_MODEL_CLASSES", "BUNDLED_CACHE_DIR", "BUNDLED_TABLE_VERSION",
    "CacheRecord", "CannonballSRPModel",
    "CentralGravityModel", "ConfigSerializationError", "ConstantSpaceWeather",
    "ContractRegistrationError", "DailyIndexRow", "DailyIndexTable",
    "EARTH_EQUATORIAL_RADIUS_M", "EARTH_J2_UNNORMALIZED", "EARTH_OMEGA_RAD_S",
    "EnvironmentSample", "ExponentialAtmosphereDragModel", "FrameContractError", "ForceModel",
    "ForceModelMetadata", "ForceModelRegistry", "ForceModelStack",
    "HistoricalSpaceWeather",
    "INERTIAL_FRAMES", "J2GravityModel", "MISSION_FRAMES", "MU_EARTH_M3_S2",
    "REGISTRY_SCHEMA_VERSION", "REQUIRED_INPUT_VOCABULARY",
    "SRP_PRESSURE_AT_1AU_PA", "STACK_SCHEMA_FILE", "STACK_SCHEMA_VERSION",
    "SpaceWeatherCacheError", "SpaceWeatherOutOfRange", "SpaceWeatherParseError",
    "SpaceWeatherProvider", "SpaceWeatherSample", "SpacecraftContractError",
    "SpacecraftProperties", "SpaceEnvironmentError", "StochasticSpaceWeather",
    "StormPreset", "StormPresetSpaceWeather", "StormTimelineNode",
    "ValidityDomain", "ValidityFinding", "ValidityViolationError",
    "builtin_models", "centered_rolling_f107a", "check_domain", "default_registry",
    "enforce_findings", "list_storm_presets", "load_space_weather_cache",
    "merge_daily_index_rows", "parse_gfz_kp_daily", "parse_kyoto_dst_1min",
    "parse_swpc_cssi_csv", "storm_preset", "to_space_weather_indices",
    "write_space_weather_cache",
]
