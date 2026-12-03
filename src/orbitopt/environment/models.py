"""The built-in force models of the space-environment contract (E20-01).

Four models cover the perturbations every LEO/GEO stack starts with, each a
frozen, dependency-free (stdlib-only) class implementing the
:class:`~orbitopt.environment.contract.ForceModel` protocol: the central
point mass, the J2 oblateness term, exponential-atmosphere drag with the
co-rotating wind, and cannonball solar radiation pressure -- completed by
the E20-04 tiered atmosphere models of :mod:`.atmosphere` (US Standard
Atmosphere 1976, Harris-Priester, empirical thermosphere), which are
defined there and seeded into the built-in set here. They exist so
the registry has something to register and two runs can compare *the same
named models*: their ``model_id`` strings are the contract, and their
parameters (theta) are a JSON-safe mapping replaceable through
``with_parameters`` without subclassing.

Every acceleration is in m/s^2 in the model's declared frame (GCRS here,
the package's recommended interchange frame), computed from the constants
in :mod:`orbitopt.environment.constants` whose provenance each model's
metadata declares. The two gravity models carry analytical partials
(Jacobians derived by hand, verified against central differences in the
test suite); the drag and SRP models declare ``supports_partials=False``
rather than fake them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from .atmosphere import (EmpiricalThermosphereDragModel, HarrisPriesterDragModel,
                         USStdAtmosphere1976DragModel)
from .constants import (EARTH_EQUATORIAL_RADIUS_M, EARTH_J2_UNNORMALIZED,
                        EARTH_OMEGA_RAD_S, MU_EARTH_M3_S2,
                        SRP_PRESSURE_AT_1AU_PA)
from .contract import ForceModelMetadata
from .errors import ContractRegistrationError
from .spacecraft import SpacecraftProperties
from .validity import ValidityDomain
from orbitopt.data_provenance import DataSource

GCRS = "GCRS"

_EGM2008 = ("NGA EGM2008 Earth Gravitational Model concept model, "
            "Table 2.1 (NGA NTP83P018B, 2008)")


def _norm3(v: tuple) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _cross_z(scale: float, r: tuple) -> tuple:
    """scale * (k x r) for the z-rotation vector -- the co-rotating wind."""
    return (-scale * r[1], scale * r[0], 0.0)


def _positive_number(theta: Mapping, key: str, model_id: str) -> float:
    value = theta[key]
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ContractRegistrationError(f"{model_id}: parameter {key}={value!r} is not a number") from None
    if not math.isfinite(value) or value <= 0.0:
        raise ContractRegistrationError(f"{model_id}: parameter {key}={value!r} must be finite and positive")
    return value


def _merge_theta(model, theta: Mapping, keys: tuple, model_id: str) -> dict:
    """Merge a partial theta over the model's own, rejecting unknown keys
    (a typo in a serialized config must fail, not silently no-op)."""
    current = dict(model.parameters())
    for key in theta:
        if key not in keys:
            raise ContractRegistrationError(
                f"{model_id}: unknown parameter {key!r}; this model takes {sorted(keys)}")
    current.update(dict(theta))
    return current


# ---------------------------------------------------------------------------
# gravity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CentralGravityModel:
    """a = -mu r/|r|^3: the two-body central force, spherical Earth."""

    mu_m3_s2: float = MU_EARTH_M3_S2
    model_id: str = "earth-two-body"

    def __post_init__(self):
        object.__setattr__(self, "mu_m3_s2", _positive_number({"mu": self.mu_m3_s2}, "mu", self.model_id))

    @property
    def metadata(self) -> ForceModelMetadata:
        return ForceModelMetadata(
            model_id=self.model_id, frame=GCRS,
            validity=ValidityDomain(None, None, None, None, "error",
                                    "point-mass gravity is unbounded; the sample itself must be "
                                    "a finite radius"),
            fidelity="two-body",
            accuracy="exact under its own assumptions (spherical Earth); the difference against a "
                     "degree-2 field is the J2 term itself, order 1e-6 m/s^2 at 400 km",
            reference="Newton, Principia (1687) Book III Prop. VII; Vallado & McClain, "
                      "Fundamentals of Astrodynamics and Applications, 4th ed., §8.3",
            provenance=(DataSource(item="mu_earth", provenance="official", source=_EGM2008,
                                   accuracy="defined constant of the model", as_of="2008"),),
            supports_partials=True,
            summary="Earth central-body point-mass gravity")

    def acceleration(self, sample) -> tuple:
        r = sample.r_m
        rn = _norm3(r)
        if rn <= 0.0:
            raise ContractRegistrationError(f"{self.model_id}: |r| must be positive")
        f = -self.mu_m3_s2 / rn ** 3
        return tuple(f * c for c in r)

    def partials(self, sample) -> tuple:
        r = sample.r_m
        rn = _norm3(r)
        mu, r3, r5 = self.mu_m3_s2, rn ** 3, rn ** 5
        j_r = tuple(tuple(mu * (3.0 * r[i] * r[j] / r5) - (mu / r3 if i == j else 0.0)
                          for j in range(3)) for i in range(3))
        j_v = tuple(tuple(0.0 for _ in range(3)) for _ in range(3))
        return j_r, j_v

    def parameters(self) -> dict:
        return {"mu_m3_s2": self.mu_m3_s2}

    def with_parameters(self, theta: Mapping) -> "CentralGravityModel":
        merged = _merge_theta(self, theta, ("mu_m3_s2",), self.model_id)
        return CentralGravityModel(mu_m3_s2=_positive_number(merged, "mu_m3_s2", self.model_id),
                                   model_id=self.model_id)


@dataclass(frozen=True)
class J2GravityModel:
    """The classical J2 oblateness acceleration (Vallado eq. 8-32/8-34),
    with its analytical Jacobian in r (zeros in v)."""

    j2: float = EARTH_J2_UNNORMALIZED
    mu_m3_s2: float = MU_EARTH_M3_S2
    radius_m: float = EARTH_EQUATORIAL_RADIUS_M
    model_id: str = "earth-j2"

    def __post_init__(self):
        for key in ("j2", "mu_m3_s2", "radius_m"):
            object.__setattr__(self, key, _positive_number(vars(self), key, self.model_id))
        if not 0.0 < self.j2 < 0.01:
            raise ContractRegistrationError(
                f"{self.model_id}: j2={self.j2!r} is not a plausible zonal harmonic (expected order 1e-3)")

    def _c(self) -> float:
        return -1.5 * self.j2 * self.mu_m3_s2 * self.radius_m ** 2

    @property
    def metadata(self) -> ForceModelMetadata:
        return ForceModelMetadata(
            model_id=self.model_id, frame=GCRS,
            validity=ValidityDomain(100.0e3, None, None, None, "error",
                                    "below ~100 km a truncated geopotential is meaningless and the "
                                    "sample is in free-molecular flow, not orbit; above, J2 is the "
                                    "dominant non-spherical term well past GEO"),
            fidelity="analytic",
            accuracy="J2 term of the truncated field only; degree/order 3+ residual is order 1e-8 "
                     "m/s^2 at LEO (Montenbruck & Gill §3.5)",
            reference="Vallado & McClain, Fundamentals of Astrodynamics and Applications, 4th ed., "
                      "eq. 8-32/8-34; Montenbruck & Gill, Satellite Orbit, revised ed., §3.5",
            provenance=(
                DataSource(item="j2_unnormalized", provenance="official",
                           source="EGM2008 normalized C20 = -0.48416514379e-3, un-normalized J2 "
                                  "= 1.08262668e-3 (NGA EGM2008 concept model)",
                           accuracy="as published", as_of="2008"),
                DataSource(item="mu_earth", provenance="official", source=_EGM2008,
                           accuracy="defined constant of the model", as_of="2008"),
                DataSource(item="earth_radius", provenance="official",
                           source="WGS84/EGM2008 equatorial radius 6378137.0 m", as_of="2008")),
            supports_partials=True,
            summary="Earth J2 oblateness perturbation")

    def acceleration(self, sample) -> tuple:
        x, y, z = sample.r_m
        s = x * x + y * y + z * z
        c = self._c()
        inv_s52 = s ** -2.5
        g = 1.0 - 5.0 * z * z / s
        return (c * x * inv_s52 * g, c * y * inv_s52 * g, c * z * inv_s52 * (3.0 - 5.0 * z * z / s))

    def partials(self, sample) -> tuple:
        x, y, z = sample.r_m
        s = x * x + y * y + z * z
        c = self._c()
        f = c * s ** -2.5
        q = z * z / s
        g = 1.0 - 5.0 * q
        h = 3.0 - 5.0 * q
        j_r = (
            (f * (g * (1.0 - 5.0 * x * x / s) + 10.0 * x * x * q / s),
             f * (-5.0 * x * y * g / s + 10.0 * x * y * q / s),
             f * (-5.0 * x * z * g / s - 10.0 * x * z / s + 10.0 * x * z * q / s)),
            (f * (-5.0 * x * y * g / s + 10.0 * x * y * q / s),
             f * (g * (1.0 - 5.0 * y * y / s) + 10.0 * y * y * q / s),
             f * (-5.0 * y * z * g / s + 10.0 * y * z * q / s)),
            (f * (-5.0 * x * z * h / s + 10.0 * x * z * q / s),
             f * (-5.0 * y * z * h / s + 10.0 * y * z * q / s),
             f * (3.0 - 30.0 * q + 35.0 * q * q)))
        j_v = tuple(tuple(0.0 for _ in range(3)) for _ in range(3))
        return j_r, j_v

    def parameters(self) -> dict:
        return {"j2": self.j2, "mu_m3_s2": self.mu_m3_s2, "radius_m": self.radius_m}

    def with_parameters(self, theta: Mapping) -> "J2GravityModel":
        merged = _merge_theta(self, theta, ("j2", "mu_m3_s2", "radius_m"), self.model_id)
        return J2GravityModel(j2=_positive_number(merged, "j2", self.model_id),
                              mu_m3_s2=_positive_number(merged, "mu_m3_s2", self.model_id),
                              radius_m=_positive_number(merged, "radius_m", self.model_id),
                              model_id=self.model_id)


# ---------------------------------------------------------------------------
# non-gravitational
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExponentialAtmosphereDragModel:
    """a = -0.5 rho(h) Cd (A/m) |v_rel| v_rel with the exponential density
    rho = rho0 exp(-(h-h0)/H) and the co-rotating wind v_rel = v - omega x r
    (GCRS): treating v_rel = v in an inertial frame would overstate LEO
    drag by the ~460 m/s ground speed, so the wind is part of the model,
    not an afterthought."""

    rho0_kg_m3: float = 2.79e-10
    h0_m: float = 400.0e3
    scale_height_m: float = 58.5e3
    omega_rad_s: float = EARTH_OMEGA_RAD_S
    model_id: str = "earth-drag-exponential"

    def __post_init__(self):
        for key in ("rho0_kg_m3", "h0_m", "scale_height_m", "omega_rad_s"):
            object.__setattr__(self, key, _positive_number(vars(self), key, self.model_id))

    @property
    def metadata(self) -> ForceModelMetadata:
        return ForceModelMetadata(
            model_id=self.model_id, frame=GCRS,
            validity=ValidityDomain(175.0e3, 1000.0e3, None, None, "error",
                                    "the Vallado exponential table band; below 175 km the profile "
                                    "shape is wrong and above 1000 km the density is unmodelled "
                                    "(and below drag)"),
            fidelity="analytic",
            accuracy="factor ~2-5 against mean MSIS density; unmodelled solar/geomagnetic activity "
                     "dominates the error",
            reference="Vallado & McClain, Fundamentals of Astrodynamics and Applications, 4th ed., "
                      "§8.6.3 (exponential model, Table 8-6)",
            provenance=(
                DataSource(item="rho0_h400", provenance="public_estimate",
                           source="Vallado Table 8-6 mean exponential fit (MSIS-derived)",
                           accuracy="mean-activity value; factor ~5 low-to-high", as_of="2013"),
                DataSource(item="scale_height_h400", provenance="public_estimate",
                           source="Vallado Table 8-6 mean exponential fit (MSIS-derived)",
                           accuracy="±20%", as_of="2013"),
                DataSource(item="earth_rotation_rate", provenance="official",
                           source="IERS Conventions (2010), Table 3.1", as_of="2010")),
            required_inputs=("spacecraft",),
            supports_partials=False,
            summary="Exponential-atmosphere aerodynamic drag (co-rotating wind)")

    def acceleration(self, sample) -> tuple:
        craft: SpacecraftProperties = sample.spacecraft
        cd = craft.require_drag_cd(self.model_id)
        area = craft.require_reference_area_m2()
        mass = craft.require_mass_kg()
        x, y, z = sample.r_m
        altitude = _norm3((x, y, z)) - self.radius_of_center()
        rho = self.rho0_kg_m3 * math.exp(-(altitude - self.h0_m) / self.scale_height_m)
        wind = _cross_z(self.omega_rad_s, (x, y, z))
        u = (sample.v_m_s[0] - wind[0], sample.v_m_s[1] - wind[1], sample.v_m_s[2] - wind[2])
        un = _norm3(u)
        k = 0.5 * rho * cd * area / mass * un
        return tuple(-k * c for c in u)

    def radius_of_center(self) -> float:
        return EARTH_EQUATORIAL_RADIUS_M

    def parameters(self) -> dict:
        return {"rho0_kg_m3": self.rho0_kg_m3, "h0_m": self.h0_m, "scale_height_m": self.scale_height_m,
                "omega_rad_s": self.omega_rad_s}

    def with_parameters(self, theta: Mapping) -> "ExponentialAtmosphereDragModel":
        merged = _merge_theta(self, theta, ("rho0_kg_m3", "h0_m", "scale_height_m", "omega_rad_s"),
                              self.model_id)
        return ExponentialAtmosphereDragModel(
            rho0_kg_m3=_positive_number(merged, "rho0_kg_m3", self.model_id),
            h0_m=_positive_number(merged, "h0_m", self.model_id),
            scale_height_m=_positive_number(merged, "scale_height_m", self.model_id),
            omega_rad_s=_positive_number(merged, "omega_rad_s", self.model_id), model_id=self.model_id)


@dataclass(frozen=True)
class CannonballSRPModel:
    """a = -(flux/d^2) Cr (A/m) s_hat: cannonball (full diffuse) solar
    radiation pressure along the sun line. The sun direction and distance
    are model parameters (theta), not ephemeris reads -- pointing them from
    real ephemeris is the caller's job, and the validity domain plus
    ``limitations`` below say what that buys and what it does not (no
    shadowing)."""

    flux_pa_at_1au: float = SRP_PRESSURE_AT_1AU_PA
    sun_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    sun_distance_au: float = 1.0
    model_id: str = "sun-srp-cannonball"

    def __post_init__(self):
        object.__setattr__(self, "flux_pa_at_1au",
                           _positive_number({"f": self.flux_pa_at_1au}, "f", self.model_id))
        object.__setattr__(self, "sun_distance_au",
                           _positive_number({"d": self.sun_distance_au}, "d", self.model_id))
        direction = tuple(float(c) for c in self.sun_direction)
        if len(direction) != 3 or not all(math.isfinite(c) for c in direction):
            raise ContractRegistrationError(
                f"{self.model_id}: sun_direction must be 3 finite components")
        norm = _norm3(direction)
        if norm <= 0.0:
            raise ContractRegistrationError(f"{self.model_id}: sun_direction must be non-zero")
        object.__setattr__(self, "sun_direction", tuple(c / norm for c in direction))

    @property
    def metadata(self) -> ForceModelMetadata:
        return ForceModelMetadata(
            model_id=self.model_id, frame=GCRS,
            validity=ValidityDomain(0.0, None, None, None, "error",
                                    "valid outside the central body; eclipse is NOT modelled, so "
                                    "inside the shadow cone the model still reports full pressure"),
            fidelity="analytic",
            accuracy="few % of real flux at solar minimum when the spacecraft is sunlit and surface "
                     "properties match a cannonball; ±5% solar-cycle variability unmodelled",
            reference="Montenbruck & Gill, Satellite Orbit, revised ed., §3.7.4; Vallado 4th ed., "
                      "§8.7 (cannonball model)",
            provenance=(
                DataSource(item="solar_flux_1au", provenance="public_estimate",
                           source="solar constant 1367 W/m^2 / c (Vallado §8.7 nominal)",
                           accuracy="±5% over the solar cycle", as_of="2013"),),
            required_inputs=("spacecraft",),
            supports_partials=False,
            summary="Cannonball solar radiation pressure")

    def acceleration(self, sample) -> tuple:
        craft: SpacecraftProperties = sample.spacecraft
        cr = craft.require_radiation_cr(self.model_id)
        area = craft.require_reference_area_m2()
        mass = craft.require_mass_kg()
        pressure = self.flux_pa_at_1au / (self.sun_distance_au ** 2)
        k = -pressure * cr * area / mass
        return tuple(k * c for c in self.sun_direction)

    def parameters(self) -> dict:
        return {"flux_pa_at_1au": self.flux_pa_at_1au, "sun_direction": list(self.sun_direction),
                "sun_distance_au": self.sun_distance_au}

    def with_parameters(self, theta: Mapping) -> "CannonballSRPModel":
        merged = _merge_theta(self, theta, ("flux_pa_at_1au", "sun_direction", "sun_distance_au"),
                              self.model_id)
        return CannonballSRPModel(
            flux_pa_at_1au=_positive_number(merged, "flux_pa_at_1au", self.model_id),
            sun_direction=tuple(merged["sun_direction"]),
            sun_distance_au=_positive_number(merged, "sun_distance_au", self.model_id),
            model_id=self.model_id)


BUILTIN_MODEL_CLASSES = (CentralGravityModel, J2GravityModel, ExponentialAtmosphereDragModel,
                         CannonballSRPModel, USStdAtmosphere1976DragModel,
                         HarrisPriesterDragModel, EmpiricalThermosphereDragModel)


def builtin_models() -> tuple:
    """One instance per built-in model class, at default parameters, plus
    the built-in catalogue gravity field -- the seed of
    :func:`orbitopt.environment.default_registry`."""
    from .gravity import builtin_earth_gravity_model
    return tuple(cls() for cls in BUILTIN_MODEL_CLASSES) + (builtin_earth_gravity_model(),)
