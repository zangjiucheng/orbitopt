"""Solar radiation pressure models with an eclipse seam (E20-05, epic #504).

Two registered ForceModels go beyond the E20-01 cannonball seed: a
shadow-coupled cannonball with analytical partials, and a faceted box-wing
model whose per-panel specular + diffuse law is the interface E21/E22
spacecraft geometry will populate. Both take the sun geometry from a
provider seam or from flat theta (like the seed model), and both multiply
their answer by an illumination factor ``nu in [0, 1]`` supplied by an
:class:`IlluminationProvider` -- the seam E20-06's eclipse/shadow functions
implement. No provider wired means full sun (``nu = 1``), so the models
degrade to the E20-01 behaviour rather than to silence.

The physics, in one place:

* flux at the spacecraft scales as the inverse square of the sun distance:
  ``P = P_0 (1 AU / rho)^2`` with ``P_0 = SRP_PRESSURE_AT_1AU_PA``;
* cannonball: ``a = -P Cr (A/m) s_hat``, ``s_hat`` pointing spacecraft->sun;
* box-wing (Montenbruck & Gill 3.7.5): each illuminated panel with outward
  unit normal ``n_hat``, incidence ``cos_theta = s_hat . n_hat``, and
  front-side coefficients absorption ``alpha``, specularity ``sigma``,
  diffusivity ``delta`` (``alpha + sigma + delta = 1``) contributes::

      a_panel = -(P A / m) cos_theta [ alpha s_hat + (2 sigma cos_theta + 2/3 delta) n_hat ]
   summed over illuminated panels (``cos_theta > 0``; rear faces feel
   nothing). Two exact limits anchor the model and its tests: a coplanar
   sun-pointing panel set equals the cannonball with
   ``Cr = alpha + 2 sigma + 2/3 delta``, and a closed isotropic surface
   (sphere limit) equals the cannonball with ``Cr = alpha + sigma + 4/9
   delta`` -- the specular law contributes ``2 sigma * int cos^3 = sigma``
   and the Lambert term ``2/3 delta * int cos^2 = 4/9 delta`` of the
   cannonball cross-section.

Partials follow the E20-01 rule: analytical or absent, never faked. The
cannonball exposes ``da/dr`` (zero in theta-sun mode; the exact point-radial
Jacobian ``K (I - 3 s s^T)/rho``, ``K = P(rho) Cr (A/m) nu``, in provider mode)
and exactly-zero ``da/dv``, whenever the illumination seam is
state-independent; a state-dependent shadow factor would need ``dnu/dr``
the model does not own, so those instances declare ``supports_partials =
False`` and :meth:`SRPCannonballModel.partials` says so instead of
returning a lied-about matrix. The box-wing's panel-sum Jacobian is honest
physics but not derived here -- ``supports_partials = False``, documented.

Stdlib only, frozen dataclasses, flat JSON-safe theta like the rest of
:mod:`orbitopt.environment`: the provider objects are *identity keys* in
parameters (a serialized config names the seam, it cannot smuggle a new
one through ``with_parameters``), mirroring the E20-03 ephemeris decision.
The model classes are opt-in through :func:`srp_models` -- the default
registry keeps its four E20-01 built-ins so existing stack digests do not
move.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Mapping, Protocol, runtime_checkable

from .constants import AU_M, SRP_PRESSURE_AT_1AU_PA
from .contract import EnvironmentSample, ForceModelMetadata
from .errors import (ContractRegistrationError, IlluminationContractError,
                     SpacecraftContractError)
from .spacecraft import MAX_PLAUSIBLE_AREA_M2
from .validity import ValidityDomain
from orbitopt.data_provenance import DataSource

GCRS = "GCRS"

#: Fidelity rungs, lowest first: a model may never advertise more than its
#: sun provider delivers (the E20-03 rule, applied to the sun seam).
_FIDELITY_LADDER = ("none", "analytic", "patched-conic", "two-body", "high-fidelity")

_SOLAR_FLUX_SOURCE = DataSource(
    item="solar_flux_1au", provenance="public_estimate",
    source="solar constant 1367 W/m^2 / c (Vallado 4th ed. nominal; "
           "Montenbruck & Gill 3.7.4 uses 4.56e-6 N/m^2 at 1 AU)",
    accuracy="+/-5% over the solar cycle", as_of="2013")

_AU_SOURCE = DataSource(
    item="astronomical_unit", provenance="official",
    source="IAU 2012 Resolution B3, exact definition 149597870700 m",
    accuracy="exact by definition", as_of="2012")


def _norm3(v: tuple) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _positive_number(theta: Mapping, key: str, model_id: str) -> float:
    value = theta[key]
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ContractRegistrationError(f"{model_id}: parameter {key}={value!r} is not a number") from None
    if not math.isfinite(value) or value <= 0.0:
        raise ContractRegistrationError(f"{model_id}: parameter {key}={value!r} must be finite and positive")
    return value


def _coefficient_setting(theta: Mapping, key: str, model_id: str) -> float | str:
    """A radiation coefficient knob: a positive finite number, or the
    literal string ``"spacecraft"`` meaning "take it from the spacecraft
    record". Both are schema-legal theta values (number / string)."""
    value = theta[key]
    if value == "spacecraft":
        return "spacecraft"
    return _positive_number(theta, key, model_id)


# ---------------------------------------------------------------------------
# illumination seam (E20-06 plugs in here)
# ---------------------------------------------------------------------------


@runtime_checkable
class IlluminationProvider(Protocol):
    """Eclipse/shadow seam: the fraction of the solar flux that reaches the
    spacecraft, ``nu in [0, 1]`` (1 full sun, 0 umbra, in between penumbra).

    E20-06 implements cone/penumbra shadow functions behind this protocol;
    a model only ever asks ``illumination(sample)`` and treats the answer
    fail-closed (finite, inside the unit interval, or the call raises).
    """

    provider_id: str

    def illumination(self, sample: EnvironmentSample) -> float: ...


@dataclass(frozen=True)
class ConstantIllumination:
    """A state-independent illumination factor: ``nu`` everywhere. Not a
    shadow model -- a declared assumption (or a test hook), and the one
    provider under which the cannonball's analytical partials stay exact
    (``dnu/dr = 0``)."""

    nu: float = 1.0
    provider_id: str = "constant-illumination"

    def __post_init__(self):
        try:
            nu = float(self.nu)
        except (TypeError, ValueError):
            raise IlluminationContractError(
                f"constant illumination nu={self.nu!r} is not a number") from None
        if not math.isfinite(nu) or not 0.0 <= nu <= 1.0:
            raise IlluminationContractError(
                f"constant illumination nu={nu!r} must be finite and in [0, 1]")
        object.__setattr__(self, "nu", nu)
        object.__setattr__(self, "provider_id", f"constant-illumination:{nu!r}")

    def illumination(self, sample: EnvironmentSample) -> float:
        return self.nu


def _illumination_id(illumination) -> str:
    if illumination is None:
        return "full-sun"
    return str(illumination.provider_id)


def _illumination_factor(model_id: str, illumination, sample: EnvironmentSample) -> float:
    """Ask the seam and validate the answer fail-closed: an out-of-range or
    non-finite illumination is a contract breach, not a clamp."""
    if illumination is None:
        return 1.0
    nu = illumination.illumination(sample)
    try:
        nu = float(nu)
    except (TypeError, ValueError):
        raise IlluminationContractError(
            f"{model_id}: illumination provider {illumination.provider_id!r} returned {nu!r}, "
            "not a number") from None
    if not math.isfinite(nu) or not 0.0 <= nu <= 1.0:
        raise IlluminationContractError(
            f"{model_id}: illumination provider {illumination.provider_id!r} returned nu={nu!r} "
            "outside [0, 1] -- the shadow function must not exceed full sun nor go negative")
    return nu


# ---------------------------------------------------------------------------
# sun geometry seam
# ---------------------------------------------------------------------------


@runtime_checkable
class SunPositionProvider(Protocol):
    """Geocentric sun position seam: ``position_m(body, t)`` in metres in a
    declared inertial frame, depending on time only (never on the
    spacecraft state). The models subtract the spacecraft state before
    using it, so flux and direction are topocentric. The signature matches
    ``orbitopt.environment.ephemerides.EphemerisProvider`` (E20-03) so a
    real ephemeris plugs in by duck typing; ``fidelity``,
    ``epoch_range_mjd2000`` and ``provenance`` are read when present and
    folded into the model's disclosure."""

    provider_id: str
    frame: str

    def position_m(self, body: str, t_mjd2000: float) -> tuple: ...


@dataclass(frozen=True)
class ConstantSunPosition:
    """A fixed geocentric sun vector: the provider-mode analogue of the
    seed model's fixed ``sun_direction``/``sun_distance_au`` theta -- the
    reference geometry for tests and first cuts, not an ephemeris."""

    sun_position_m: tuple
    provider_id: str = "constant-sun-position"
    frame: str = GCRS

    def __post_init__(self):
        position = tuple(float(c) for c in self.sun_position_m)
        if len(position) != 3 or not all(math.isfinite(c) for c in position):
            raise ContractRegistrationError(
                f"{self.provider_id}: sun_position_m must be 3 finite components")
        if _norm3(position) <= 0.0:
            raise ContractRegistrationError(f"{self.provider_id}: sun at the origin is not a direction")
        object.__setattr__(self, "sun_position_m", position)

    def position_m(self, body: str, t_mjd2000: float) -> tuple:
        if body != "sun":
            raise ContractRegistrationError(f"{self.provider_id}: only the sun is fixed here, asked for {body!r}")
        return self.sun_position_m


def _sun_geometry_from_provider(model_id: str, sun, sample) -> tuple:
    """(unit direction spacecraft->sun, topocentric distance in AU),
    validated fail-closed. The provider states the geocentric sun vector;
    the model subtracts the spacecraft state, so flux and direction are
    topocentric (parallax-correct) -- which is also what makes the
    cannonball's point-radial Jacobian consistent with this function."""
    position = tuple(sun.position_m("sun", sample.t_mjd2000))
    if len(position) != 3:
        raise ContractRegistrationError(
            f"{model_id}: sun provider {sun.provider_id!r} returned {position!r}, not 3 components")
    try:
        position = tuple(float(c) for c in position)
    except (TypeError, ValueError):
        raise ContractRegistrationError(
            f"{model_id}: sun provider {sun.provider_id!r} returned {position!r} with a non-numeric "
            "component") from None
    if not all(math.isfinite(c) for c in position):
        raise ContractRegistrationError(
            f"{model_id}: sun provider {sun.provider_id!r} returned a non-finite position {position}")
    delta = tuple(position[i] - sample.r_m[i] for i in range(3))
    rho = _norm3(delta)
    if rho <= 0.0:
        raise ContractRegistrationError(
            f"{model_id}: sun provider {sun.provider_id!r} places the sun on the spacecraft")
    return tuple(c / rho for c in delta), rho / AU_M


def _fidelity_floor(sun) -> str:
    """min(model's own analytic rung, provider's claimed fidelity)."""
    claimed = getattr(sun, "fidelity", None)
    if claimed not in _FIDELITY_LADDER:
        return "analytic"
    return claimed if _FIDELITY_LADDER.index(claimed) < _FIDELITY_LADDER.index("analytic") else "analytic"


def _provider_provenance(sun) -> tuple:
    return tuple(getattr(sun, "provenance", ()) or ())


def _provider_epoch_range(sun) -> tuple:
    epoch_range = getattr(sun, "epoch_range_mjd2000", None)
    if epoch_range is None:
        return (None, None)
    lo, hi = epoch_range
    return (None if lo is None else float(lo), None if hi is None else float(hi))


# ---------------------------------------------------------------------------
# cannonball
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SRPCannonballModel:
    """Shadow-coupled cannonball SRP: ``a = -P(rho) Cr (A/m) nu s_hat`` with
    ``P = P_0 (1 AU / rho)^2``.

    ``cr`` and ``area_to_mass_m2_kg`` are configurable theta (AC); either
    may be the string ``"spacecraft"`` to fall back to the standardized
    :class:`~orbitopt.environment.spacecraft.SpacecraftProperties` record,
    which then becomes a required input. The sun comes from the
    ``sun_direction`` / ``sun_distance_au`` theta (the E20-01 seed
    convention: a fixed vector the caller re-points) unless a
    :class:`SunPositionProvider` is wired at construction -- provider mode
    hides the two theta keys and exposes the provider id instead, and the
    model never lets a serialized config re-point the seam. Partials are
    analytical exactly when the illumination seam is state-independent.
    """

    cr: float | str = "spacecraft"
    area_to_mass_m2_kg: float | str = "spacecraft"
    flux_pa_at_1au: float = SRP_PRESSURE_AT_1AU_PA
    sun_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    sun_distance_au: float = 1.0
    sun: SunPositionProvider | None = None
    illumination: IlluminationProvider | None = None
    model_id: str = "srp-cannonball"

    def __post_init__(self):
        object.__setattr__(self, "cr", _coefficient_setting({"cr": self.cr}, "cr", self.model_id))
        object.__setattr__(self, "area_to_mass_m2_kg",
                           _coefficient_setting({"am": self.area_to_mass_m2_kg}, "am", self.model_id))
        object.__setattr__(self, "flux_pa_at_1au",
                           _positive_number({"f": self.flux_pa_at_1au}, "f", self.model_id))
        object.__setattr__(self, "sun_distance_au",
                           _positive_number({"d": self.sun_distance_au}, "d", self.model_id))
        if self.sun is not None:
            frame = getattr(self.sun, "frame", None)
            if frame != GCRS:
                raise ContractRegistrationError(
                    f"{self.model_id}: sun provider {self.sun.provider_id!r} states positions in "
                    f"{frame!r}, but this model consumes {GCRS}")
        else:
            direction = tuple(float(c) for c in self.sun_direction)
            if len(direction) != 3 or not all(math.isfinite(c) for c in direction):
                raise ContractRegistrationError(
                    f"{self.model_id}: sun_direction must be 3 finite components")
            norm = _norm3(direction)
            if norm <= 0.0:
                raise ContractRegistrationError(f"{self.model_id}: sun_direction must be non-zero")
            object.__setattr__(self, "sun_direction", tuple(c / norm for c in direction))

    # -- disclosure ----------------------------------------------------------
    @property
    def _state_independent_illumination(self) -> bool:
        return self.illumination is None or isinstance(self.illumination, ConstantIllumination)

    @property
    def _needs_spacecraft(self) -> bool:
        return self.cr == "spacecraft" or self.area_to_mass_m2_kg == "spacecraft"

    @property
    def metadata(self) -> ForceModelMetadata:
        provenance = [_SOLAR_FLUX_SOURCE]
        if self.sun is not None:
            provenance.append(_AU_SOURCE)
            provenance.extend(_provider_provenance(self.sun))
        if self.sun is None:
            accuracy = ("few % of real flux at solar minimum when sunlit and surface properties "
                        "match a cannonball; +/-5% solar-cycle variability unmodelled; illumination "
                        "factor is the wired provider's claim")
        else:
            provider_accuracy = getattr(self.sun, "accuracy_note", None)
            accuracy = ("few % of real flux at solar minimum when sunlit, gated by the wired "
                        "illumination provider"
                        + (f"; sun geometry: {provider_accuracy}" if provider_accuracy else ""))
        epoch_lo, epoch_hi = _provider_epoch_range(self.sun) if self.sun is not None else (None, None)
        return ForceModelMetadata(
            model_id=self.model_id, frame=GCRS,
            validity=ValidityDomain(0.0, None, epoch_lo, epoch_hi, "error",
                                     "valid outside the central body and, in provider mode, inside "
                                     "the sun provider's epoch range; eclipse itself is the wired "
                                     "illumination provider's claim (no seam wired = full sun)"),
            fidelity=_fidelity_floor(self.sun) if self.sun is not None else "analytic",
            accuracy=accuracy,
            reference="Montenbruck & Gill, Satellite Orbit, revised ed., 3.7.4; Vallado 4th ed., "
                      "8.7 (cannonball); illumination seam per E20-06 shadow-function contract",
            provenance=tuple(provenance),
            required_inputs=("spacecraft",) if self._needs_spacecraft else (),
            supports_partials=self._state_independent_illumination,
            summary="Shadow-coupled cannonball SRP with configurable Cr and area-to-mass")

    # -- physics -------------------------------------------------------------
    def _sun_geometry(self, sample) -> tuple:
        if self.sun is not None:
            return _sun_geometry_from_provider(self.model_id, self.sun, sample)
        return self.sun_direction, self.sun_distance_au

    def _cr_am(self, sample) -> tuple:
        cr, am = self.cr, self.area_to_mass_m2_kg
        if cr == "spacecraft" or am == "spacecraft":
            craft = sample.spacecraft
            if craft is None:
                raise SpacecraftContractError(
                    f"{self.model_id}: cr={self.cr!r}/area_to_mass_m2_kg="
                    f"{self.area_to_mass_m2_kg!r} falls back to the spacecraft record; provide "
                    "EnvironmentSample(spacecraft=SpacecraftProperties(...)) or set the theta knobs")
            if cr == "spacecraft":
                cr = craft.require_radiation_cr(self.model_id)
            if am == "spacecraft":
                am = craft.reference_area_m2 / craft.mass_kg
        return cr, am

    def acceleration(self, sample) -> tuple:
        direction, distance_au = self._sun_geometry(sample)
        cr, am = self._cr_am(sample)
        pressure = self.flux_pa_at_1au / (distance_au * distance_au)
        nu = _illumination_factor(self.model_id, self.illumination, sample)
        k = -pressure * cr * am * nu
        return tuple(k * c for c in direction)

    def partials(self, sample) -> tuple:
        """Analytical ``(da/dr, da/dv)``: zero in theta-sun mode (a fixed
        sun vector makes the acceleration constant over state), the exact
        point-radial kernel ``K (I - 3 s s^T)/rho`` in provider mode, and
        exactly zero in velocity in both, with ``K = P(rho) Cr (A/m) nu`` and
        ``P(rho)`` the pressure at the spacecraft's Sun distance ``rho``.
        Raises when the illumination seam is state-dependent -- the missing
        ``dnu/dr`` belongs to the shadow model, and a partial without it is
        a lie."""
        if not self._state_independent_illumination:
            raise ContractRegistrationError(
                f"{self.model_id}: illumination provider {self.illumination.provider_id!r} depends "
                "on the sample, so dnu/dr is not owned here; supports_partials is False and the "
                "propagator must use its own scheme")
        j_v = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        if self.sun is None:
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), j_v
        direction, distance_au = _sun_geometry_from_provider(self.model_id, self.sun, sample)
        cr, am = self._cr_am(sample)
        nu = _illumination_factor(self.model_id, self.illumination, sample)
        pressure = self.flux_pa_at_1au / (distance_au * distance_au)
        k = pressure * cr * am * nu
        inv_rho = 1.0 / (distance_au * AU_M)
        # a = K (r - r_sun)/rho^3 with K = k rho^2 (k already carries the
        # 1/rho^2 of the pressure), and s = (r_sun - r)/rho; since
        # (r - r_sun)(r - r_sun)^T = rho^2 s s^T, da/dr = K (I - 3 s s^T)/rho^3
        # = k (I - 3 s s^T)/rho.
        j_r = tuple(tuple(
            k * ((1.0 if i == j else 0.0) - 3.0 * direction[i] * direction[j]) * inv_rho
            for j in range(3)) for i in range(3))
        return j_r, j_v

    # -- theta ---------------------------------------------------------------
    def parameters(self) -> dict:
        params = {"cr": self.cr, "area_to_mass_m2_kg": self.area_to_mass_m2_kg,
                  "flux_pa_at_1au": self.flux_pa_at_1au,
                  "sun": self.sun.provider_id if self.sun is not None else "theta",
                  "illumination": _illumination_id(self.illumination)}
        if self.sun is None:
            params["sun_direction"] = list(self.sun_direction)
            params["sun_distance_au"] = self.sun_distance_au
        return params

    _THETA_KEYS = ("cr", "area_to_mass_m2_kg", "flux_pa_at_1au", "sun_direction",
                   "sun_distance_au", "sun", "illumination")

    def with_parameters(self, theta: Mapping) -> "SRPCannonballModel":
        for key in theta:
            if key not in self._THETA_KEYS:
                raise ContractRegistrationError(
                    f"{self.model_id}: unknown parameter {key!r}; this model takes "
                    f"{sorted(self._THETA_KEYS)}")
        self._check_identity_keys(theta)
        merged = dict(self.parameters())
        merged.update(dict(theta))
        if self.sun is not None and {"sun_direction", "sun_distance_au"} & set(theta):
            raise ContractRegistrationError(
                f"{self.model_id}: sun_direction/sun_distance_au are inert while a sun provider is "
                "wired; rejected instead of silently ignored")
        if self.sun is None and isinstance(merged.get("sun_direction"), (list, tuple)):
            direction = tuple(merged["sun_direction"])
        else:
            direction = self.sun_direction
        return SRPCannonballModel(
            cr=_coefficient_setting(merged, "cr", self.model_id),
            area_to_mass_m2_kg=_coefficient_setting(merged, "area_to_mass_m2_kg", self.model_id),
            flux_pa_at_1au=_positive_number(merged, "flux_pa_at_1au", self.model_id),
            sun_direction=direction,
            sun_distance_au=merged.get("sun_distance_au", self.sun_distance_au),
            sun=self.sun, illumination=self.illumination, model_id=self.model_id)

    def _check_identity_keys(self, theta: Mapping) -> None:
        wanted = {"sun": self.sun.provider_id if self.sun is not None else "theta",
                  "illumination": _illumination_id(self.illumination)}
        for key, identity in wanted.items():
            if key in theta and theta[key] != identity:
                raise ContractRegistrationError(
                    f"{self.model_id}: {key} is an identity key (this instance is {identity!r}); "
                    "a seam is rewired at construction, never through with_parameters")

    # -- eclipse hook ----------------------------------------------------------
    def with_illumination(self, illumination: IlluminationProvider | None) -> "SRPCannonballModel":
        """The explicit eclipse-coupling hook: the same model, shadowed by
        ``illumination`` (``None`` restores the full-sun assumption)."""
        return SRPCannonballModel(
            cr=self.cr, area_to_mass_m2_kg=self.area_to_mass_m2_kg,
            flux_pa_at_1au=self.flux_pa_at_1au, sun_direction=self.sun_direction,
            sun_distance_au=self.sun_distance_au, sun=self.sun, illumination=illumination,
            model_id=self.model_id)


# ---------------------------------------------------------------------------
# box-wing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SurfacePanel:
    """One flat surface: outward unit ``normal`` (body axes aligned with the
    model frame, i.e. a non-rotating spacecraft), ``area_m2``, and the
    front-side coefficients absorption / specularity / diffusivity summing
    to one. E21/E22 spacecraft-geometry work will populate these from a
    real facet mesh; the model below never assumes anything else about the
    arrangement, which is what makes it a box-wing *interface*."""

    normal: tuple[float, float, float]
    area_m2: float
    absorptivity: float
    specularity: float
    diffusivity: float

    def __post_init__(self):
        normal = tuple(float(c) for c in self.normal)
        if len(normal) != 3 or not all(math.isfinite(c) for c in normal):
            raise ContractRegistrationError("surface panel normal must be 3 finite components")
        norm = _norm3(normal)
        if norm <= 0.0:
            raise ContractRegistrationError("surface panel normal must be non-zero")
        if abs(norm - 1.0) > 1e-9:
            raise ContractRegistrationError(
                f"surface panel normal {normal} is not unit (|n|={norm!r}); normalize at the boundary")
        object.__setattr__(self, "normal", tuple(c / norm for c in normal))
        area = _positive_number({"a": self.area_m2}, "a", "surface panel")
        if area > MAX_PLAUSIBLE_AREA_M2:
            raise ContractRegistrationError(
                f"surface panel area {area!r} m^2 exceeds the plausible ceiling "
                f"{MAX_PLAUSIBLE_AREA_M2:g} (unit error?)")
        object.__setattr__(self, "area_m2", area)
        for name in ("absorptivity", "specularity", "diffusivity"):
            value = getattr(self, name)
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ContractRegistrationError(
                    f"surface panel {name}={getattr(self, name)!r} is not a number") from None
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ContractRegistrationError(
                    f"surface panel {name}={value!r} must be finite and in [0, 1]")
            object.__setattr__(self, name, value)
        total = self.absorptivity + self.specularity + self.diffusivity
        if abs(total - 1.0) > 1e-9:
            raise ContractRegistrationError(
                f"surface panel coefficients must conserve energy: alpha+sigma+delta={total!r} != 1")

    def to_dict(self) -> dict:
        return {"normal": list(self.normal), "area_m2": self.area_m2,
                "absorptivity": self.absorptivity, "specularity": self.specularity,
                "diffusivity": self.diffusivity}


def panels_digest(panels: tuple) -> str:
    """SHA-256 over the canonical JSON of a panel set: the identity a
    serialized config carries, so a faceted model is nameable in strict
    JSON without smuggling the mesh through a string parameter."""
    canonical = json.dumps([p.to_dict() for p in panels], sort_keys=True,
                           separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def nominal_boxwing_panels() -> tuple:
    """The shipped reference geometry: a 1 m x 1 m x 2 m bus box (six faces)
    with a flat two-wing solar array (6 m^2 per wing, normals +-z). Purely
    illustrative -- replace it by constructing :class:`SRPBoxwingModel`
    with the real facet set (that is the E21/E22 handoff)."""
    bare = dict(absorptivity=0.20, specularity=0.70, diffusivity=0.10)
    cell = dict(absorptivity=0.90, specularity=0.05, diffusivity=0.05)
    white = dict(absorptivity=0.90, specularity=0.05, diffusivity=0.05)
    return (
        SurfacePanel((1.0, 0.0, 0.0), 2.0, **bare), SurfacePanel((-1.0, 0.0, 0.0), 2.0, **bare),
        SurfacePanel((0.0, 1.0, 0.0), 2.0, **bare), SurfacePanel((0.0, -1.0, 0.0), 2.0, **bare),
        SurfacePanel((0.0, 0.0, 1.0), 1.0, **white), SurfacePanel((0.0, 0.0, -1.0), 1.0, **white),
        SurfacePanel((0.0, 0.0, 1.0), 6.0, **cell), SurfacePanel((0.0, 0.0, -1.0), 6.0, **cell),
    )


_REFERENCE_GEOMETRY_SOURCE = DataSource(
    item="nominal_boxwing_geometry", provenance="illustrative",
    source="reference bus+array facet set shipped with SRPBoxwingModel "
           "(1x1x2 m bus, 2x6 m^2 +-z array); user-replaceable",
    accuracy="not a real spacecraft", as_of="2026")


@dataclass(frozen=True)
class SRPBoxwingModel:
    """Faceted box-wing SRP: the Montenbruck & Gill per-panel specular +
    diffuse law summed over illuminated panels, gated by the same
    illumination seam as the cannonball. ``mass_kg`` is theta or the string
    ``"spacecraft"``; panel areas are absolute, so the record's reference
    area plays no role. The panel set (``panels_sha256``/``panel_count``)
    and the seams are identity keys -- new geometry means a new instance,
    exactly like rewiring a seam.

    ``supports_partials`` is False: the panel-sum Jacobian exists but is
    not derived here, and the contract forbids faking it. The two exact
    limits (coplanar sun-pointing set -> ``Cr = alpha + 2 sigma + 2/3
    delta``; isotropic closed surface -> ``Cr = alpha + sigma + 4/9
    delta``) are pinned by tests, which is what makes this an interface
    E21/E22 geometry can be trusted through."""

    panels: tuple = ()
    mass_kg: float | str = "spacecraft"
    flux_pa_at_1au: float = SRP_PRESSURE_AT_1AU_PA
    sun_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    sun_distance_au: float = 1.0
    sun: SunPositionProvider | None = None
    illumination: IlluminationProvider | None = None
    model_id: str = "srp-boxwing"

    def __post_init__(self):
        panels = tuple(self.panels)
        if not panels:
            raise ContractRegistrationError(
                f"{self.model_id}: a box-wing model with no panels has no cross-section -- pass "
                "panels=nominal_boxwing_panels() or a real facet set")
        for panel in panels:
            if not isinstance(panel, SurfacePanel):
                raise ContractRegistrationError(
                    f"{self.model_id}: panels must be SurfacePanel, got {type(panel).__name__}")
        object.__setattr__(self, "panels", panels)
        if self.mass_kg != "spacecraft":
            object.__setattr__(self, "mass_kg",
                               _positive_number({"m": self.mass_kg}, "m", self.model_id))
        object.__setattr__(self, "flux_pa_at_1au",
                           _positive_number({"f": self.flux_pa_at_1au}, "f", self.model_id))
        object.__setattr__(self, "sun_distance_au",
                           _positive_number({"d": self.sun_distance_au}, "d", self.model_id))
        if self.sun is not None:
            frame = getattr(self.sun, "frame", None)
            if frame != GCRS:
                raise ContractRegistrationError(
                    f"{self.model_id}: sun provider {self.sun.provider_id!r} states positions in "
                    f"{frame!r}, but this model consumes {GCRS}")
        else:
            direction = tuple(float(c) for c in self.sun_direction)
            if len(direction) != 3 or not all(math.isfinite(c) for c in direction):
                raise ContractRegistrationError(
                    f"{self.model_id}: sun_direction must be 3 finite components")
            norm = _norm3(direction)
            if norm <= 0.0:
                raise ContractRegistrationError(f"{self.model_id}: sun_direction must be non-zero")
            object.__setattr__(self, "sun_direction", tuple(c / norm for c in direction))

    # -- disclosure ----------------------------------------------------------
    @property
    def metadata(self) -> ForceModelMetadata:
        provenance = [_SOLAR_FLUX_SOURCE]
        if self.sun is not None:
            provenance.append(_AU_SOURCE)
            provenance.extend(_provider_provenance(self.sun))
        if self.panels == nominal_boxwing_panels():
            provenance.append(_REFERENCE_GEOMETRY_SOURCE)
        epoch_lo, epoch_hi = _provider_epoch_range(self.sun) if self.sun is not None else (None, None)
        return ForceModelMetadata(
            model_id=self.model_id, frame=GCRS,
            validity=ValidityDomain(0.0, None, epoch_lo, epoch_hi, "error",
                                     "valid outside the central body and inside the sun provider's "
                                     "epoch range (when wired); mutual panel shading is not modelled"),
            fidelity=_fidelity_floor(self.sun) if self.sun is not None else "analytic",
            accuracy=("exact under its own per-panel law for a rigid non-rotating facet set; "
                      "no mutual shading, no re-radiation anisotropy beyond Lambert, +/-5% flux"),
            reference="Montenbruck & Gill, Satellite Orbit, revised ed., 3.7.5 (panel model); "
                      "illumination seam per E20-06 shadow-function contract",
            provenance=tuple(provenance),
            required_inputs=("spacecraft",) if self.mass_kg == "spacecraft" else (),
            supports_partials=False,
            summary="Faceted box-wing SRP (specular + diffuse panels, eclipse-coupled)")

    # -- physics -------------------------------------------------------------
    def acceleration(self, sample) -> tuple:
        if self.sun is not None:
            direction, distance_au = _sun_geometry_from_provider(self.model_id, self.sun, sample)
        else:
            direction, distance_au = self.sun_direction, self.sun_distance_au
        if self.mass_kg == "spacecraft":
            craft = sample.spacecraft
            if craft is None:
                raise SpacecraftContractError(
                    f"{self.model_id}: mass_kg is taken from the spacecraft record; provide "
                    "EnvironmentSample(spacecraft=SpacecraftProperties(...)) or set the theta knob")
            mass = craft.require_mass_kg()
        else:
            mass = self.mass_kg
        pressure = self.flux_pa_at_1au / (distance_au * distance_au)
        nu = _illumination_factor(self.model_id, self.illumination, sample)
        total = [0.0, 0.0, 0.0]
        for panel in self.panels:
            cos_theta = sum(direction[i] * panel.normal[i] for i in range(3))
            if cos_theta <= 0.0:
                continue
            k = -pressure * panel.area_m2 / mass * cos_theta * nu
            normal_term = 2.0 * panel.specularity * cos_theta + (2.0 / 3.0) * panel.diffusivity
            for i in range(3):
                total[i] += k * (panel.absorptivity * direction[i] + normal_term * panel.normal[i])
        return tuple(total)

    def partials(self, sample) -> tuple:
        raise ContractRegistrationError(
            f"{self.model_id}: the panel-sum Jacobian is not derived in this implementation; "
            "supports_partials is False and the propagator must use its own scheme")

    # -- theta ---------------------------------------------------------------
    def parameters(self) -> dict:
        params = {"mass_kg": self.mass_kg, "flux_pa_at_1au": self.flux_pa_at_1au,
                  "sun": self.sun.provider_id if self.sun is not None else "theta",
                  "illumination": _illumination_id(self.illumination),
                  "panel_count": float(len(self.panels)),
                  "panels_sha256": panels_digest(self.panels)}
        if self.sun is None:
            params["sun_direction"] = list(self.sun_direction)
            params["sun_distance_au"] = self.sun_distance_au
        return params

    _THETA_KEYS = ("mass_kg", "flux_pa_at_1au", "sun_direction", "sun_distance_au", "sun",
                   "illumination", "panel_count", "panels_sha256")

    def with_parameters(self, theta: Mapping) -> "SRPBoxwingModel":
        for key in theta:
            if key not in self._THETA_KEYS:
                raise ContractRegistrationError(
                    f"{self.model_id}: unknown parameter {key!r}; this model takes "
                    f"{sorted(self._THETA_KEYS)}")
        identity = {"sun": self.sun.provider_id if self.sun is not None else "theta",
                    "illumination": _illumination_id(self.illumination),
                    "panel_count": float(len(self.panels)),
                    "panels_sha256": panels_digest(self.panels)}
        for key, wanted in identity.items():
            if key in theta and theta[key] != wanted:
                raise ContractRegistrationError(
                    f"{self.model_id}: {key} is an identity key (this instance is {wanted!r}); "
                    "geometry and seams are rewired at construction, never through with_parameters")
        merged = dict(self.parameters())
        merged.update(dict(theta))
        if self.sun is not None and {"sun_direction", "sun_distance_au"} & set(theta):
            raise ContractRegistrationError(
                f"{self.model_id}: sun_direction/sun_distance_au are inert while a sun provider is "
                "wired; rejected instead of silently ignored")
        if self.sun is None and isinstance(merged.get("sun_direction"), (list, tuple)):
            direction = tuple(merged["sun_direction"])
        else:
            direction = self.sun_direction
        mass = merged["mass_kg"]
        if mass != "spacecraft":
            mass = _positive_number(merged, "mass_kg", self.model_id)
        return SRPBoxwingModel(
            panels=self.panels, mass_kg=mass,
            flux_pa_at_1au=_positive_number(merged, "flux_pa_at_1au", self.model_id),
            sun_direction=direction, sun_distance_au=merged["sun_distance_au"],
            sun=self.sun, illumination=self.illumination, model_id=self.model_id)

    # -- eclipse hook ----------------------------------------------------------
    def with_illumination(self, illumination: IlluminationProvider | None) -> "SRPBoxwingModel":
        """The explicit eclipse-coupling hook (see the cannonball's)."""
        return SRPBoxwingModel(
            panels=self.panels, mass_kg=self.mass_kg, flux_pa_at_1au=self.flux_pa_at_1au,
            sun_direction=self.sun_direction, sun_distance_au=self.sun_distance_au,
            sun=self.sun, illumination=illumination, model_id=self.model_id)


SRP_MODEL_CLASSES = (SRPCannonballModel, SRPBoxwingModel)


def srp_models() -> tuple:
    """One instance per E20-05 SRP model class at default parameters -- the
    opt-in registration seam (the default registry keeps its four E20-01
    built-ins so existing stack digests do not move)."""
    return (SRPCannonballModel(), SRPBoxwingModel(panels=nominal_boxwing_panels()))
