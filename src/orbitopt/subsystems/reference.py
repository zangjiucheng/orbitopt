"""Reference subsystem models: analytic power, thermal and communications
budgets over an orbit history (E22-01).

Three first-principles models, each a :class:`~orbitopt.subsystems.ports.SubsystemModel`
with fail-closed metadata, so the Workbench can compose them over the same
history without knowing any physics:

* :class:`LumpedSolarPower` -- panel power from the solar constant, eclipse
  illumination (E20 cylindrical shadow) and the incidence on a zenith-facing
  array of a nadir-pointing bus,
  folded against a constant bus load into a battery state of charge.
* :class:`LumpedNodeThermal` -- one thermal node, absorbed solar vs
  Stefan-Boltzmann radiation plus internal dissipation, integrated over
  the history.
* :class:`FreeSpaceLinkBudget` -- Friis free-space loss, received power
  and link margin against a ground station that turns with the Earth.

Histories come from :func:`orbit_history`: a circular, equatorial,
two-body orbit for a named :class:`ConsumerProfile` -- the "named consumer"
the task selects. Two ship: ``leo-reference-bus`` (400 km) and
``geo-reference-bus`` (GEO). Models are deliberately lumped and analytic;
their metadata says exactly what that leaves out.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Mapping

from orbitopt.data_provenance import DataSource
from orbitopt.environment.constants import (EARTH_EQUATORIAL_RADIUS_M, EARTH_OMEGA_RAD_S,
                                            MU_EARTH_M3_S2)
from orbitopt.environment.shadow import ShadowBody, cylindrical_shadow_fraction
from orbitopt.environment.spacecraft import SpacecraftProperties

from .ports import (BudgetSample, BudgetSeries, SubsystemContext, SubsystemContractError,
                    SubsystemMetadata, SubsystemRegistry, assemble_series)

SOLAR_CONSTANT_W_M2 = 1361.0
STEFAN_BOLTZMANN_W_M2_K4 = 5.670374419e-8
BOLTZMANN_J_K = 1.380649e-23
SPEED_OF_LIGHT_M_S = 299792458.0
SUN_DISTANCE_M = 1.495978707e11

REPORT_SCHEMA_VERSION = "subsystem-budget-report-1.0"


def _num(value, name: str, *, lo=None, hi=None, exclusive_lo=False) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise SubsystemContractError(f"parameter {name}={value!r} is not a number") from None
    if not math.isfinite(value):
        raise SubsystemContractError(f"parameter {name} must be finite")
    if lo is not None and (value <= lo if exclusive_lo else value < lo):
        raise SubsystemContractError(f"parameter {name}={value} below minimum {lo}")
    if hi is not None and value > hi:
        raise SubsystemContractError(f"parameter {name}={value} above maximum {hi}")
    return value


def _vec3(value, name: str) -> tuple[float, float, float]:
    try:
        vec = tuple(float(c) for c in value)
    except (TypeError, ValueError):
        raise SubsystemContractError(f"{name}={value!r} is not a 3-component vector") from None
    if len(vec) != 3 or not all(math.isfinite(c) for c in vec):
        raise SubsystemContractError(f"{name} must have 3 finite components")
    return vec


def _unit(vec):
    norm = math.sqrt(sum(c * c for c in vec))
    if norm <= 0.0:
        raise SubsystemContractError("vector must be non-zero")
    return tuple(c / norm for c in vec)


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def range_and_elevation(r_m, ground_station_m, t_s: float) -> tuple[float, float]:
    """Range [m] and elevation [deg] of inertial position ``r_m`` seen at
    ``t_s`` from an Earth-fixed station (see :class:`SubsystemContext`)."""
    angle = EARTH_OMEGA_RAD_S * t_s
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    x, y, z = ground_station_m
    station = (cos_a * x - sin_a * y, sin_a * x + cos_a * y, z)
    los = tuple(r_m[i] - station[i] for i in range(3))
    up = _unit(station)
    vertical = _dot(los, up)
    # atan2, not asin: asin loses 1e-6 deg near the zenith, where a GEO bus sits.
    horizontal = math.sqrt(sum((los[i] - vertical * up[i]) ** 2 for i in range(3)))
    return (math.sqrt(sum(c * c for c in los)), math.degrees(math.atan2(vertical, horizontal)))


@dataclass(frozen=True)
class ConsumerProfile:
    """A named consumer of the budgets: orbit altitude and vehicle geometry
    (mass, reference area) plus the Earth-fixed ground station the link model
    talks to. Loads, efficiencies and battery size stay model parameters."""

    consumer_id: str
    label: str
    altitude_km: float
    mass_kg: float
    reference_area_m2: float
    ground_station_m: tuple[float, float, float] = (EARTH_EQUATORIAL_RADIUS_M, 0.0, 0.0)

    def __post_init__(self):
        if not self.consumer_id or self.consumer_id != self.consumer_id.strip() or not self.label.strip():
            raise SubsystemContractError("ConsumerProfile needs a non-blank consumer_id and label")
        object.__setattr__(self, "altitude_km", _num(self.altitude_km, "altitude_km", lo=0.0, exclusive_lo=True))
        object.__setattr__(self, "mass_kg", _num(self.mass_kg, "mass_kg", lo=0.0, exclusive_lo=True))
        object.__setattr__(self, "reference_area_m2",
                            _num(self.reference_area_m2, "reference_area_m2", lo=0.0, exclusive_lo=True))
        object.__setattr__(self, "ground_station_m", _vec3(self.ground_station_m, "ground_station_m"))

    def spacecraft(self) -> SpacecraftProperties:
        return SpacecraftProperties(mass_kg=self.mass_kg, reference_area_m2=self.reference_area_m2)

    def to_dict(self) -> dict:
        return {"consumer_id": self.consumer_id, "label": self.label, "altitude_km": self.altitude_km,
                "mass_kg": self.mass_kg, "reference_area_m2": self.reference_area_m2,
                "ground_station_m": list(self.ground_station_m)}


#: The named consumers E22-01 selects. Both are illustrative reference
#: buses (metadata provenance says so); neither claims to be a real vehicle.
CONSUMERS: tuple[ConsumerProfile, ...] = (
    ConsumerProfile("leo-reference-bus", "LEO reference bus (400 km)", 400.0, 1000.0, 10.0),
    ConsumerProfile("geo-reference-bus", "GEO reference bus (35,786 km)", 35786.0, 3000.0, 20.0),
)


def get_consumer(consumer_id: str) -> ConsumerProfile:
    for consumer in CONSUMERS:
        if consumer.consumer_id == consumer_id:
            return consumer
    raise SubsystemContractError(
        f"unknown consumer {consumer_id!r}; named consumers: {[c.consumer_id for c in CONSUMERS]}")


def orbit_history(consumer: ConsumerProfile, *, samples: int = 36, t0_mjd2000: float = 0.0,
                  sun_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)) -> tuple[SubsystemContext, ...]:
    """One circular, equatorial, two-body orbit at the consumer's altitude:
    ``samples`` contexts, evenly spaced, starting at angle 0 on +x. Sun
    direction is fixed over the orbit (stated assumption); illumination is
    E20's cylindrical Earth shadow, so eclipse falls where geometry says."""
    if not isinstance(samples, int) or samples < 2:
        raise SubsystemContractError(f"samples must be an int >= 2, got {samples!r}")
    radius = EARTH_EQUATORIAL_RADIUS_M + consumer.altitude_km * 1e3
    speed = math.sqrt(MU_EARTH_M3_S2 / radius)
    period = 2.0 * math.pi * radius / speed
    sun = _unit(_vec3(sun_direction, "sun_direction"))
    sun_pos = tuple(c * SUN_DISTANCE_M for c in sun)
    earth = ShadowBody.earth()
    contexts = []
    for k in range(samples):
        angle = 2.0 * math.pi * k / samples
        r = (radius * math.cos(angle), radius * math.sin(angle), 0.0)
        v = (-speed * math.sin(angle), speed * math.cos(angle), 0.0)
        fraction = cylindrical_shadow_fraction(r, sun_pos, (0.0, 0.0, 0.0), earth).illumination_fraction
        contexts.append(SubsystemContext(
            r_m=r, v_m_s=v, t_mjd2000=t0_mjd2000 + k * period / samples / 86400.0,
            t_s=k * period / samples, illumination_fraction=fraction, sun_direction=sun,
            spacecraft=consumer.spacecraft(), ground_station_m=consumer.ground_station_m))
    return tuple(contexts)


@dataclass(frozen=True)
class LumpedSolarPower:
    """Lumped solar-array power and battery state of charge.

    The bus points nadir and the array is body-mounted on its zenith face,
    so the array normal is ``+unit(r)`` and incidence is the angle between
    zenith and the Sun direction (Earth -> Sun); generated power scales
    with illumination, panel
    area (``panel_fraction`` of the reference area), efficiency and
    ``cos(incidence)``, clipped at zero -- a panel edge-on to the sun makes
    nothing. ``simulate`` trapezoid-integrates net power into battery
    energy and clamps stored energy to ``[0, battery_capacity_wh]``.
    """

    model_id: str = "lumped-solar-power"
    solar_constant_w_m2: float = SOLAR_CONSTANT_W_M2
    panel_efficiency: float = 0.30
    panel_fraction: float = 0.5
    bus_load_w: float = 200.0
    battery_capacity_wh: float = 100.0
    initial_soc: float = 0.8

    def __post_init__(self):
        object.__setattr__(self, "solar_constant_w_m2", _num(self.solar_constant_w_m2, "solar_constant_w_m2", lo=0.0, exclusive_lo=True))
        object.__setattr__(self, "panel_efficiency", _num(self.panel_efficiency, "panel_efficiency", lo=0.0, hi=1.0))
        object.__setattr__(self, "panel_fraction", _num(self.panel_fraction, "panel_fraction", lo=0.0, hi=1.0))
        object.__setattr__(self, "bus_load_w", _num(self.bus_load_w, "bus_load_w", lo=0.0))
        object.__setattr__(self, "battery_capacity_wh", _num(self.battery_capacity_wh, "battery_capacity_wh", lo=0.0, exclusive_lo=True))
        object.__setattr__(self, "initial_soc", _num(self.initial_soc, "initial_soc", lo=0.0, hi=1.0))

    @property
    def metadata(self) -> SubsystemMetadata:
        return SubsystemMetadata(
            model_id=self.model_id, kind="power", fidelity="analytic",
            accuracy="Order-of-magnitude bus power for a lumped panel; real arrays add "
                     "degradation, cell temperature and shadowing between panels.",
            reference="Solar constant 1361 W/m2 (WCDR consensus); panel power = flux * "
                      "illumination * area * efficiency * cos(incidence).",
            provenance=(DataSource("solar_constant_w_m2", "public_estimate",
                                   "WCDR / NASA solar constant consensus", accuracy="~0.1%"),
                        DataSource("panel_efficiency / panel_fraction / bus_load_w / battery_capacity_wh",
                                   "illustrative", "E22-01 reference-model defaults", accuracy="authored")),
            assumptions=("Nadir-pointing bus with a body-mounted zenith-face array: "
                         "array normal is +unit(r) at every sample.",
                         "Sun direction fixed over the history; eclipse is the E20 cylindrical shadow.",
                         "Constant bus load, no peak / duty-cycle loads.",
                         "Battery energy integrates trapezoidally and clamps to [0, capacity]; "
                         "charge/discharge efficiency is 1.0."),
            required_inputs=("spacecraft",),
            summary="Lumped solar-array power and battery SOC over an orbit history.")

    CHANNEL_SPECS = (("generated_w", "W"), ("bus_load_w", "W"), ("net_w", "W"),
                     ("battery_energy_wh", "Wh"), ("battery_soc_fraction", "1"),
                     ("illumination_fraction", "1"), ("incidence_cos", "1"))

    def _generated(self, context: SubsystemContext) -> tuple[float, float]:
        craft = context.spacecraft
        if craft is None:
            raise SubsystemContractError(f"{self.model_id}: context carries no spacecraft")
        cos_incidence = max(0.0, _dot(_unit(context.r_m), context.sun_direction))
        generated = (self.solar_constant_w_m2 * context.illumination_fraction
                     * craft.reference_area_m2 * self.panel_fraction * self.panel_efficiency
                     * cos_incidence)
        return generated, cos_incidence

    def evaluate(self, context: SubsystemContext) -> BudgetSample:
        generated, cos_incidence = self._generated(context)
        return BudgetSample(t_s=context.t_s, t_mjd2000=context.t_mjd2000,
                            values={"generated_w": generated, "bus_load_w": self.bus_load_w,
                                    "net_w": generated - self.bus_load_w,
                                    "illumination_fraction": context.illumination_fraction,
                                    "incidence_cos": cos_incidence})

    def simulate(self, contexts, *, consumer_id: str) -> BudgetSeries:
        contexts = list(contexts)
        if not contexts:
            raise SubsystemContractError(f"{self.model_id}: simulate needs at least one context")
        rows, energy_wh = [], self.initial_soc * self.battery_capacity_wh
        for i, context in enumerate(contexts):
            generated, cos_incidence = self._generated(context)
            if i:
                previous = contexts[i - 1]
                net_avg = ((self._generated(previous)[0] - self.bus_load_w)
                           + (generated - self.bus_load_w)) / 2.0
                energy_wh = min(max(energy_wh + net_avg * (context.t_s - previous.t_s) / 3600.0, 0.0),
                                self.battery_capacity_wh)
            rows.append({"generated_w": generated, "bus_load_w": self.bus_load_w,
                         "net_w": generated - self.bus_load_w, "battery_energy_wh": energy_wh,
                         "battery_soc_fraction": energy_wh / self.battery_capacity_wh,
                         "illumination_fraction": context.illumination_fraction,
                         "incidence_cos": cos_incidence})
        return assemble_series(self.model_id, consumer_id, contexts, rows, self.CHANNEL_SPECS)

    def parameters(self) -> Mapping:
        return {"solar_constant_w_m2": self.solar_constant_w_m2, "panel_efficiency": self.panel_efficiency,
                "panel_fraction": self.panel_fraction, "bus_load_w": self.bus_load_w,
                "battery_capacity_wh": self.battery_capacity_wh, "initial_soc": self.initial_soc}

    def with_parameters(self, theta: Mapping) -> "LumpedSolarPower":
        unknown = set(theta) - set(self.parameters())
        if unknown:
            raise SubsystemContractError(f"{self.model_id}: unknown parameters {sorted(unknown)}")
        return replace(self, **dict(theta))


@dataclass(frozen=True)
class LumpedNodeThermal:
    """One-node thermal model: absorbed solar over the whole reference area
    vs Stefan-Boltzmann radiation, plus constant internal dissipation.

    ``simulate`` steps explicit Euler between history samples; ``evaluate``
    reports the instantaneous balance at ``initial_temperature_k`` (the
    stateless port cannot know the integrated state)."""

    model_id: str = "lumped-node-thermal"
    absorptivity: float = 0.85
    emissivity: float = 0.85
    thermal_mass_fraction: float = 0.25
    specific_heat_j_kg_k: float = 900.0
    internal_dissipation_w: float = 200.0
    initial_temperature_k: float = 293.15

    def __post_init__(self):
        object.__setattr__(self, "absorptivity", _num(self.absorptivity, "absorptivity", lo=0.0, hi=1.0))
        object.__setattr__(self, "emissivity", _num(self.emissivity, "emissivity", lo=0.0, hi=1.0))
        object.__setattr__(self, "thermal_mass_fraction", _num(self.thermal_mass_fraction, "thermal_mass_fraction", lo=0.0, hi=1.0))
        object.__setattr__(self, "specific_heat_j_kg_k", _num(self.specific_heat_j_kg_k, "specific_heat_j_kg_k", lo=0.0, exclusive_lo=True))
        object.__setattr__(self, "internal_dissipation_w", _num(self.internal_dissipation_w, "internal_dissipation_w", lo=0.0))
        object.__setattr__(self, "initial_temperature_k", _num(self.initial_temperature_k, "initial_temperature_k", lo=0.0, exclusive_lo=True))

    @property
    def metadata(self) -> SubsystemMetadata:
        return SubsystemMetadata(
            model_id=self.model_id, kind="thermal", fidelity="analytic",
            accuracy="Tens of kelvin over an orbit for a single lumped node; no "
                     "panel/body temperature split, no heater control law.",
            reference="Absorbed solar vs Stefan-Boltzmann radiation (sigma exact, CODATA).",
            provenance=(DataSource("stefan_boltzmann_constant", "official", "CODATA exact SI value"),
                        DataSource("absorptivity / emissivity / thermal_mass_fraction / "
                                   "specific_heat / internal_dissipation_w",
                                   "illustrative", "E22-01 reference-model defaults", accuracy="authored")),
            assumptions=("One isothermal node at thermal_mass_fraction of the spacecraft mass.",
                         "Absorption over the full reference area, independent of attitude.",
                         "No heater control, no conduction/radiation split between parts.",
                         "Explicit Euler between history samples; stability is the caller's "
                         "sample-density responsibility."),
            required_inputs=("spacecraft",),
            summary="One-node absorbed-vs-radiated thermal balance over an orbit history.")

    CHANNEL_SPECS = (("temperature_k", "K"), ("absorbed_w", "W"), ("radiated_w", "W"), ("net_w", "W"))

    def _balance(self, context: SubsystemContext, temperature_k: float) -> tuple[float, float]:
        if context.spacecraft is None:
            raise SubsystemContractError(f"{self.model_id}: context carries no spacecraft")
        area = context.spacecraft.reference_area_m2
        absorbed = (self.absorptivity * SOLAR_CONSTANT_W_M2 * context.illumination_fraction * area)
        radiated = self.emissivity * STEFAN_BOLTZMANN_W_M2_K4 * temperature_k ** 4 * area
        return absorbed, radiated

    def evaluate(self, context: SubsystemContext) -> BudgetSample:
        absorbed, radiated = self._balance(context, self.initial_temperature_k)
        return BudgetSample(t_s=context.t_s, t_mjd2000=context.t_mjd2000,
                            values={"temperature_k": self.initial_temperature_k,
                                    "absorbed_w": absorbed, "radiated_w": radiated,
                                    "net_w": absorbed + self.internal_dissipation_w - radiated})

    def simulate(self, contexts, *, consumer_id: str) -> BudgetSeries:
        contexts = list(contexts)
        if not contexts or contexts[0].spacecraft is None:
            raise SubsystemContractError(f"{self.model_id}: simulate needs contexts with a spacecraft")
        capacity = (self.thermal_mass_fraction * contexts[0].spacecraft.mass_kg
                    * self.specific_heat_j_kg_k)
        if capacity <= 0.0:
            raise SubsystemContractError(f"{self.model_id}: thermal mass capacity must be positive")
        temperature, rows = self.initial_temperature_k, []
        for i, context in enumerate(contexts):
            absorbed, radiated = self._balance(context, temperature)
            rows.append({"temperature_k": temperature, "absorbed_w": absorbed,
                         "radiated_w": radiated,
                         "net_w": absorbed + self.internal_dissipation_w - radiated})
            if i + 1 < len(contexts):
                net = absorbed + self.internal_dissipation_w - radiated
                temperature += net * (contexts[i + 1].t_s - context.t_s) / capacity
        return assemble_series(self.model_id, consumer_id, contexts, rows, self.CHANNEL_SPECS)

    def parameters(self) -> Mapping:
        return {"absorptivity": self.absorptivity, "emissivity": self.emissivity,
                "thermal_mass_fraction": self.thermal_mass_fraction,
                "specific_heat_j_kg_k": self.specific_heat_j_kg_k,
                "internal_dissipation_w": self.internal_dissipation_w,
                "initial_temperature_k": self.initial_temperature_k}

    def with_parameters(self, theta: Mapping) -> "LumpedNodeThermal":
        unknown = set(theta) - set(self.parameters())
        if unknown:
            raise SubsystemContractError(f"{self.model_id}: unknown parameters {sorted(unknown)}")
        return replace(self, **dict(theta))


@dataclass(frozen=True)
class FreeSpaceLinkBudget:
    """Friis free-space link budget to an Earth-fixed ground station.

    Received power from transmit power, antenna gains and the
    ``(4*pi*range*f/c)^2`` loss; link margin against thermal noise in the
    receiver bandwidth and a required SNR. Visibility is an elevation cut,
    not a pointing or scheduling model."""

    model_id: str = "free-space-link-budget"
    tx_power_w: float = 10.0
    tx_gain_dbi: float = 30.0
    rx_gain_dbi: float = 20.0
    carrier_hz: float = 2.2e9
    bandwidth_hz: float = 12500.0
    system_noise_temp_k: float = 290.0
    required_snr_db: float = 10.0
    min_elevation_deg: float = 10.0

    def __post_init__(self):
        object.__setattr__(self, "tx_power_w", _num(self.tx_power_w, "tx_power_w", lo=0.0, exclusive_lo=True))
        for name in ("tx_gain_dbi", "rx_gain_dbi", "required_snr_db", "min_elevation_deg"):
            object.__setattr__(self, name, _num(getattr(self, name), name))
        object.__setattr__(self, "carrier_hz", _num(self.carrier_hz, "carrier_hz", lo=0.0, exclusive_lo=True))
        object.__setattr__(self, "bandwidth_hz", _num(self.bandwidth_hz, "bandwidth_hz", lo=0.0, exclusive_lo=True))
        object.__setattr__(self, "system_noise_temp_k", _num(self.system_noise_temp_k, "system_noise_temp_k", lo=0.0, exclusive_lo=True))
        if not 0.0 <= self.min_elevation_deg < 90.0:
            raise SubsystemContractError("min_elevation_deg must be in [0, 90)")

    @property
    def metadata(self) -> SubsystemMetadata:
        return SubsystemMetadata(
            model_id=self.model_id, kind="communications", fidelity="analytic",
            accuracy="Free-space loss only; atmosphere, rain, pointing error and "
                     "polarisation losses are not modelled.",
            reference="Friis transmission equation; thermal noise kTB (k exact, CODATA).",
            provenance=(DataSource("boltzmann_constant / speed_of_light", "official", "CODATA exact SI values"),
                        DataSource("tx_power_w / antenna gains / carrier_hz / bandwidth_hz / "
                                   "noise temperature / required SNR / min elevation",
                                   "illustrative", "E22-01 reference-model defaults", accuracy="authored")),
            assumptions=("Fixed carrier, fixed antenna gains (no pointing loss).",
                         "The ground station turns about inertial +z at the mean Earth rate; Earth-fixed "
                         "and inertial axes coincide at t_s = 0, not at the epoch's sidereal angle.",
                         "Free-space loss only: no atmosphere, rain, ionosphere or polarisation loss.",
                         "Visibility is a pure elevation cut; no pass scheduling or duty cycle."),
            required_inputs=("ground_station",),
            summary="Friis free-space link budget and elevation visibility over an orbit history.")

    CHANNEL_SPECS = (("range_m", "m"), ("path_loss_db", "dB"), ("received_power_dbm", "dBm"),
                     ("noise_power_dbm", "dBm"), ("link_margin_db", "dB"),
                     ("elevation_deg", "deg"), ("visible", "1"))

    def evaluate(self, context: SubsystemContext) -> BudgetSample:
        if context.ground_station_m is None:
            raise SubsystemContractError(f"{self.model_id}: context carries no ground_station_m")
        range_m, elevation = range_and_elevation(context.r_m, context.ground_station_m, context.t_s)
        if range_m <= 0.0:
            raise SubsystemContractError(f"{self.model_id}: spacecraft is at the ground station")
        path_loss = 20.0 * math.log10(4.0 * math.pi * range_m * self.carrier_hz / SPEED_OF_LIGHT_M_S)
        tx_dbm = 10.0 * math.log10(self.tx_power_w * 1000.0)
        received = tx_dbm + self.tx_gain_dbi + self.rx_gain_dbi - path_loss
        noise = 10.0 * math.log10(BOLTZMANN_J_K * self.system_noise_temp_k * self.bandwidth_hz * 1000.0)
        return BudgetSample(t_s=context.t_s, t_mjd2000=context.t_mjd2000,
                            values={"range_m": range_m, "path_loss_db": path_loss,
                                    "received_power_dbm": received, "noise_power_dbm": noise,
                                    "link_margin_db": received - noise - self.required_snr_db,
                                    "elevation_deg": elevation,
                                    "visible": 1.0 if elevation >= self.min_elevation_deg else 0.0})

    def simulate(self, contexts, *, consumer_id: str) -> BudgetSeries:
        contexts = list(contexts)
        if not contexts:
            raise SubsystemContractError(f"{self.model_id}: simulate needs at least one context")
        rows = [self.evaluate(context).values for context in contexts]
        return assemble_series(self.model_id, consumer_id, contexts, rows, self.CHANNEL_SPECS)

    def parameters(self) -> Mapping:
        return {"tx_power_w": self.tx_power_w, "tx_gain_dbi": self.tx_gain_dbi,
                "rx_gain_dbi": self.rx_gain_dbi, "carrier_hz": self.carrier_hz,
                "bandwidth_hz": self.bandwidth_hz, "system_noise_temp_k": self.system_noise_temp_k,
                "required_snr_db": self.required_snr_db, "min_elevation_deg": self.min_elevation_deg}

    def with_parameters(self, theta: Mapping) -> "FreeSpaceLinkBudget":
        unknown = set(theta) - set(self.parameters())
        if unknown:
            raise SubsystemContractError(f"{self.model_id}: unknown parameters {sorted(unknown)}")
        return replace(self, **dict(theta))


#: The reference models, in budget-composition order.
REFERENCE_MODELS: tuple = (LumpedSolarPower(), LumpedNodeThermal(), FreeSpaceLinkBudget())


def default_registry() -> SubsystemRegistry:
    """A registry holding exactly the three reference models."""
    return SubsystemRegistry(REFERENCE_MODELS)


def budget_report(registry: SubsystemRegistry, consumer_id: str, *, samples: int = 36,
                  t0_mjd2000: float = 0.0) -> dict:
    """Compose every registered model's series over one orbit history for a
    named consumer, plus each model's assumptions and provenance -- the
    JSON-ready disclosure the Workbench panel renders."""
    consumer = get_consumer(consumer_id)
    contexts = orbit_history(consumer, samples=samples, t0_mjd2000=t0_mjd2000)
    models = []
    for model_id in registry.ids():
        series = registry.simulate(model_id, contexts, consumer_id=consumer_id)
        models.append({"model_id": model_id, "kind": registry.metadata(model_id).kind,
                       "metadata": registry.metadata(model_id).to_dict(),
                       "series": series.to_dict(), "series_digest": series.digest()})
    return {"schema_version": REPORT_SCHEMA_VERSION, "kind": "subsystem-budget-report",
            "consumer": consumer.to_dict(), "samples": samples,
            "models": models}
