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
* :mod:`orbitopt.environment.srp` (E20-05) -- the shadow-coupled cannonball
  and faceted box-wing SRP models, opt-in through ``srp_models()``, with
  the illumination seam E20-06's eclipse functions implement.
* :mod:`~orbitopt.environment.shadow` -- eclipse and shadow geometry
  (E20-06): conical umbra/penumbra/antumbra with exact disk-overlap
  illumination fractions, a cylindrical fast baseline, oblate and
  multi-occulter (Earth + Moon) support, :class:`EclipseIllumination` as
  the illumination provider the SRP models consume, and continuous
  boundary event functions for exact eclipse entry/exit epochs.
* :class:`~orbitopt.environment.spaceweather.SpaceWeatherIndices` -- the
  F10.7 / Ap / Kp activity record the tiered atmosphere models of
  :mod:`.atmosphere` consume through the ``"space_weather"`` required-input
  hook (fed by E20-07).
* :mod:`~orbitopt.environment.adapters` (E20-11) -- reference adapters that
  re-expose the existing SPICE and point-mass body-state paths as contract
  force models, refusing invalid coverage, frames, centers, units and absent
  backends at registration rather than at the first acceleration call.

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
                       unit_factor_to_metres, validate_backend,
                       validate_coverage)
from .atmosphere import (ATMOSPHERE_MODEL_CLASSES, EmpiricalThermosphereDragModel,
                         HarrisPriesterDragModel, USStdAtmosphere1976DragModel,
                         empirical_density_kg_m3, harris_priester_density_kg_m3,
                         solar_unit_vector_eci, us76_density_kg_m3, us76_state)
from .constants import (AU_M, EARTH_EQUATORIAL_RADIUS_M, EARTH_J2_UNNORMALIZED,
                        EARTH_OMEGA_RAD_S, MU_EARTH_M3_S2,
                        SRP_PRESSURE_AT_1AU_PA)
from .contract import (REQUIRED_INPUT_VOCABULARY, EnvironmentSample,
                       ForceModel, ForceModelMetadata)
from .ephemerides import (AnalyticalKeplerianEphemeris, CallableEphemeris, CENTRAL_BODY,
                          EphemerisProvider, FixedPositionEphemeris,
                          J2000_OBLIQUITY_DEG, JPL_KEPLERIAN_ELEMENTS,
                          JPL_TABLE1_EPOCH_RANGE_MJD2000,
                          LUNAR_MEAN_ELEMENTS, LUNISOLAR_BODIES, PERTURBING_BODIES,
                          PLANET_BODIES, PerturbingBody, known_bodies,
                          require_ephemeris_provider, require_perturbing_body)
from .errors import (BackendUnavailableError, ConfigSerializationError,
                     ContractRegistrationError, EphemerisContractError,
                     FrameContractError, IlluminationContractError,
                     SpacecraftContractError, SpaceEnvironmentError,
                     UnitContractError, ValidityViolationError)
from .frames import INERTIAL_FRAMES, MISSION_FRAMES
from .gravity import (BUILTIN_EARTH_GRAVITY_FIELD_ID, BUILTIN_EARTH_GRAVITY_MODEL_ID,
                      GravityField, SphericalHarmonicGravityModel, alf_table,
                      builtin_earth_gravity_model, catalog_field_ids, load_catalog_field,
                      load_gfc, prime_meridian_rad)
from .models import (BUILTIN_MODEL_CLASSES, CannonballSRPModel,
                     CentralGravityModel, ExponentialAtmosphereDragModel,
                     J2GravityModel, builtin_models)
from .registry import REGISTRY_SCHEMA_VERSION, ForceModelRegistry, default_registry
from .selection import (SELECTION_SCHEMA_VERSION, SelectionContext, limits_summary,
                        measure_model_cost, selection_report, selection_report_json)
from .shadow import (CombinedShadow, EclipseIllumination, MOON_MEAN_RADIUS_M,
                     ShadowBody, ShadowEvent, ShadowResult, ShadowState,
                     SUN_RADIUS_M, angular_separation, apparent_angular_radius,
                     circle_overlap_area, combined_illumination_fraction,
                     conical_shadow_fraction, cylindrical_shadow_fraction,
                     locate_shadow_events, penumbra_boundary_event,
                     umbra_boundary_event)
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
from .spaceweather import SpaceWeatherIndices
from .srp import (ConstantIllumination, ConstantSunPosition, IlluminationProvider,
                  SRP_MODEL_CLASSES, SRPBoxwingModel, SRPCannonballModel,
                  SurfacePanel, SunPositionProvider, nominal_boxwing_panels,
                  panels_digest, srp_models)
from .stack import (STACK_SCHEMA_FILE, STACK_SCHEMA_VERSION, ForceModelStack)
from .third_body import (ThirdBodyGravityModel, third_body_acceleration,
                         third_body_direct_acceleration, third_body_jacobian,
                         third_body_models)
from .validity import (BREACH_POLICIES, ValidityDomain, ValidityFinding,
                       check_domain, enforce_findings)

__all__ = [
    "ATMOSPHERE_MODEL_CLASSES", "AU_M", "AnalyticalKeplerianEphemeris", "BREACH_POLICIES",
    "BUILTIN_EARTH_GRAVITY_FIELD_ID", "BUILTIN_EARTH_GRAVITY_MODEL_ID", "BUILTIN_MODEL_CLASSES",
    "BUNDLED_CACHE_DIR", "BUNDLED_TABLE_VERSION", "BackendGate", "BackendUnavailableError",
    "CENTRAL_BODY", "CacheRecord", "CallableEphemeris", "CannonballSRPModel",
    "CentralGravityModel", "CombinedShadow", "ConfigSerializationError", "ConstantIllumination",
    "ConstantSpaceWeather", "ConstantSunPosition", "ContractRegistrationError", "DailyIndexRow",
    "DailyIndexTable", "EARTH_EQUATORIAL_RADIUS_M", "EARTH_J2_UNNORMALIZED", "EARTH_OMEGA_RAD_S",
    "ECLIPTIC_J2000_OBLIQUITY_RAD", "EclipseIllumination", "EmpiricalThermosphereDragModel",
    "EnvironmentSample", "EphemerisBackend", "EphemerisContractError", "EphemerisProvider",
    "ExponentialAtmosphereDragModel", "FixedPositionEphemeris", "ForceModel",
    "ForceModelMetadata", "ForceModelRegistry", "ForceModelStack", "FrameContractError",
    "GravityField", "HarrisPriesterDragModel", "HistoricalSpaceWeather", "INERTIAL_FRAMES",
    "IlluminationContractError", "IlluminationProvider", "J2000_OBLIQUITY_DEG", "J2GravityModel",
    "JPL_KEPLERIAN_ELEMENTS", "JPL_TABLE1_EPOCH_RANGE_MJD2000", "LUNAR_MEAN_ELEMENTS",
    "LUNISOLAR_BODIES", "MISSION_FRAMES", "MOON_MEAN_RADIUS_M", "MU_EARTH_M3_S2",
    "NbodyKeplerPointMassBackend", "PERTURBING_BODIES", "PLANET_BODIES", "POSITION_UNITS",
    "PerturbingBody", "REFERENCE_THIRD_BODY_GM", "REGISTRY_SCHEMA_VERSION",
    "REQUIRED_INPUT_VOCABULARY", "ReferenceThirdBodyModel",
    "SPICE_STANDARD_KERNELS_COVERAGE_MJD2000", "SRPBoxwingModel", "SRPCannonballModel",
    "SELECTION_SCHEMA_VERSION", "SelectionContext",
    "SRP_MODEL_CLASSES", "SRP_PRESSURE_AT_1AU_PA", "STACK_SCHEMA_FILE", "STACK_SCHEMA_VERSION",
    "SUN_RADIUS_M", "ShadowBody", "ShadowEvent", "ShadowResult", "ShadowState",
    "SpaceEnvironmentError", "SpaceWeatherCacheError", "SpaceWeatherIndices",
    "SpaceWeatherOutOfRange", "SpaceWeatherParseError", "SpaceWeatherProvider",
    "SpaceWeatherSample", "SpacecraftContractError", "SpacecraftProperties",
    "SphericalHarmonicGravityModel", "StochasticSpaceWeather", "StormPreset",
    "StormPresetSpaceWeather", "StormTimelineNode", "SunPositionProvider", "SurfacePanel",
    "ThirdBodyGravityModel", "TudatSpiceBackend", "USStdAtmosphere1976DragModel",
    "UnitContractError", "ValidityDomain", "ValidityFinding", "ValidityViolationError",
    "alf_table", "angular_separation", "apparent_angular_radius", "builtin_earth_gravity_model",
    "builtin_models", "catalog_field_ids", "catalogue_accuracy", "centered_rolling_f107a",
    "check_domain", "circle_overlap_area", "combined_illumination_fraction",
    "conical_shadow_fraction", "cylindrical_shadow_fraction", "default_registry",
    "ecliptic_to_equatorial", "empirical_density_kg_m3", "enforce_findings", "foundation_models",
    "harris_priester_density_kg_m3", "known_bodies", "limits_summary", "list_storm_presets",
    "load_catalog_field",
    "load_gfc", "load_space_weather_cache", "locate_shadow_events", "measure_model_cost",
    "merge_daily_index_rows",
    "nominal_boxwing_panels", "normalize_backend_center", "normalize_backend_frame",
    "panels_digest", "parse_gfz_kp_daily", "parse_kyoto_dst_1min", "parse_swpc_cssi_csv",
    "penumbra_boundary_event", "prime_meridian_rad", "require_backend",
    "require_ephemeris_provider", "require_perturbing_body", "selection_report",
    "selection_report_json", "solar_unit_vector_eci",
    "srp_models", "storm_preset", "third_body_acceleration", "third_body_direct_acceleration",
    "third_body_jacobian", "third_body_models", "to_space_weather_indices",
    "umbra_boundary_event", "unit_factor_to_metres", "us76_density_kg_m3", "us76_state",
    "validate_backend", "validate_coverage", "write_space_weather_cache"
]
