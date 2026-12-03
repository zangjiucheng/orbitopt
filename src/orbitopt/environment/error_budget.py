"""E20-08 physical model error budget.

A systematic, reproducible answer to "which force models does a propagator
need, and at what fidelity, for a given orbit and accuracy target". For each
canonical regime (LEO 400 km, LEO 800 km, MEO/GPS, GEO, HEO Molniya,
cislunar) this module runs one high-fidelity reference stack and a table of
single-cause variants -- gravity degree truncations, drag model swaps, SRP
shadow variants, third-body dropouts, space-weather scalars and a
step-halved numerical floor -- and reports, per variant:

* the per-model acceleration budget of the reference run (magnitude and RIC
  components over the horizon), and
* the orbit-propagation error relative to the reference at each day
  boundary, projected into the reference RIC frame.

Every stack behind a number is stored as its strict-JSON configuration (or
model list) and verifiable by canonical digest, and the model disclosures
that travel with it are embedded, so a sealed report is self-auditing:
:func:`verify_report` rebuilds the stacks and disclosures and re-checks the
guidance arithmetic. The report schema is ``error-budget-1.0.json``.

The numbers are deterministic same-start-state divergences, not statistical
covariances -- the discipline mirrors :mod:`orbitopt.viz.envcompare.compare`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import jsonschema

from orbitopt.environment import (
    EnvironmentSample,
    ForceModelStack,
    SpacecraftProperties,
    SpaceEnvironmentError,
    default_registry,
)
from orbitopt.environment.constants import EARTH_EQUATORIAL_RADIUS_M, MU_EARTH_M3_S2
from orbitopt.environment.ephemerides import AnalyticalKeplerianEphemeris
from orbitopt.environment.gravity.coefficients import load_catalog_field
from orbitopt.environment.gravity.model import SphericalHarmonicGravityModel
from orbitopt.environment.registry import ForceModelRegistry
from orbitopt.environment.shadow import EclipseIllumination, ShadowBody
from orbitopt.environment.spaceweather import SpaceWeatherIndices
from orbitopt.environment.srp import SRPCannonballModel
from orbitopt.environment.third_body import third_body_models

BUDGET_SCHEMA_FILE = "error-budget-1.0.json"
BUDGET_SCHEMA_VERSION = "error-budget-1.0"

GRAVITY_CATALOG_ID = "EGM2008_70"
GRAVITY_REFERENCE_DEGREE = 10
GRAVITY_TRUNCATION_DEGREES = (2, 4, 8)

TOLERANCE_TIERS_M = (100000.0, 10000.0, 1000.0, 100.0, 10.0, 1.0)

CANONICAL_SPACECRAFT = SpacecraftProperties(mass_kg=1000.0, reference_area_m2=10.0,
                                            drag_cd=2.2, radiation_cr=1.3)

WEATHER_QUIET = SpaceWeatherIndices(f107_sfui=75.0, f107a_sfui=75.0, ap_index=4.0, kp_index=1.0)
WEATHER_REFERENCE = SpaceWeatherIndices(f107_sfui=150.0, f107a_sfui=150.0, ap_index=18.0, kp_index=3.0)
WEATHER_STORM = SpaceWeatherIndices(f107_sfui=210.0, f107a_sfui=200.0, ap_index=60.0, kp_index=7.0)
WEATHER_PRESETS = {"quiet": WEATHER_QUIET, "reference": WEATHER_REFERENCE, "storm": WEATHER_STORM}

_DRAG_MODELS = ("earth-drag-empirical-thermosphere", "earth-drag-exponential",
                "earth-drag-harris-priester", "earth-drag-usstd1976")

DAY_S = 86400.0


@dataclass(frozen=True)
class Regime:
    """A canonical orbit plus its reference stack and propagation settings."""

    regime_id: str
    label: str
    semi_major_axis_m: float
    eccentricity: float
    inclination_deg: float
    raan_deg: float
    argument_of_periapsis_deg: float
    epoch_mjd2000: float
    duration_days: int
    step_s: float
    model_ids: tuple
    weather: str = "reference"

    @property
    def drag_model(self):
        for model_id in self.model_ids:
            if model_id in _DRAG_MODELS:
                return model_id
        return None

    def to_dict(self) -> dict:
        return {"regime_id": self.regime_id, "label": self.label,
                "semi_major_axis_m": self.semi_major_axis_m, "eccentricity": self.eccentricity,
                "inclination_deg": self.inclination_deg, "raan_deg": self.raan_deg,
                "argument_of_periapsis_deg": self.argument_of_periapsis_deg,
                "epoch_mjd2000": self.epoch_mjd2000, "duration_days": self.duration_days,
                "step_s": self.step_s, "model_ids": list(self.model_ids), "weather": self.weather}


_FULL_STACK = ("earth-gravity-egm2008-10", "third-body-sun", "third-body-moon",
               "srp-cannonball-conical")
_LEO_STACK = _FULL_STACK[:1] + ("earth-drag-empirical-thermosphere",) + _FULL_STACK[1:]

REGIMES: tuple = (
    Regime("leo-400", "LEO, 400 km, 51.6 deg (ISS-like)", 6778000.0, 0.0005, 51.6, 0.0, 0.0,
           0.0, 7, 25.0, _LEO_STACK),
    Regime("leo-800", "LEO, 800 km, 98.6 deg (sun-synchronous)", 7178000.0, 0.0005, 98.6, 0.0, 0.0,
           0.0, 7, 25.0, _LEO_STACK),
    Regime("meo-gps", "MEO/GPS, 20,200 km, 55 deg", 26561750.0, 0.0, 55.0, 0.0, 0.0,
           0.0, 7, 120.0, _FULL_STACK),
    Regime("geo", "GEO, 35,786 km, equatorial", 42164000.0, 0.0, 0.0, 0.0, 0.0,
           0.0, 7, 300.0, _FULL_STACK),
    Regime("heo-molniya", "HEO Molniya, 529 x 26,049 km, 63.4 deg", 26566000.0, 0.74, 63.4,
           0.0, 270.0, 0.0, 7, 25.0, _FULL_STACK),
    Regime("cislunar", "cislunar transfer, ~563 x 119,982 km, 28.5 deg", 66678000.0, 0.895, 28.5,
           0.0, 0.0, 0.0, 7, 100.0, _FULL_STACK),
)
REGIMES_BY_ID = {r.regime_id: r for r in REGIMES}


@dataclass(frozen=True)
class Variant:
    """One single-cause change to a regime's reference run."""

    variant_id: str
    axis: str
    change: str
    disable: tuple = ()
    replace: tuple = ()
    weather: str | None = None
    step_scale: float = 1.0

    @property
    def replace_map(self) -> dict:
        return dict(self.replace)

    def applies_to(self, regime: Regime):
        for model_id in tuple(self.disable) + tuple(self.replace_map):
            if model_id not in regime.model_ids:
                return f"{model_id} is not in this regime's reference stack"
        if self.weather is not None and regime.drag_model is None:
            return "no drag model in this regime, so space weather cannot move it"
        return True

    def to_dict(self) -> dict:
        return {"variant_id": self.variant_id, "axis": self.axis, "change": self.change,
                "disable": list(self.disable), "replace": [list(p) for p in self.replace],
                "weather": self.weather, "step_scale": self.step_scale}


def _swap(old: str, new: str, change: str, variant_id: str, axis: str) -> Variant:
    return Variant(variant_id, axis, change, replace=((old, new),))


VARIANTS: tuple = (
    Variant("gravity-two-body", "gravity_truncation",
            "replace degree-10 EGM2008 with geocentric two-body (drop the whole field)",
            replace=(("earth-gravity-egm2008-10", "earth-two-body"),)),
    _swap("earth-gravity-egm2008-10", "earth-gravity-egm2008-2",
          "truncate EGM2008 at degree/order 2 (J2 only)", "gravity-degree-2", "gravity_truncation"),
    _swap("earth-gravity-egm2008-10", "earth-gravity-egm2008-4",
          "truncate EGM2008 at degree/order 4", "gravity-degree-4", "gravity_truncation"),
    _swap("earth-gravity-egm2008-10", "earth-gravity-egm2008-8",
          "truncate EGM2008 at degree/order 8", "gravity-degree-8", "gravity_truncation"),
    Variant("drag-removed", "drag_model", "drop atmospheric drag entirely",
            disable=("earth-drag-empirical-thermosphere",)),
    _swap("earth-drag-empirical-thermosphere", "earth-drag-usstd1976",
          "swap empirical-thermosphere drag for US Standard Atmosphere 1976",
          "drag-usstd1976", "drag_model"),
    _swap("earth-drag-empirical-thermosphere", "earth-drag-harris-priester",
          "swap empirical-thermosphere drag for Harris-Priester",
          "drag-harris-priester", "drag_model"),
    _swap("earth-drag-empirical-thermosphere", "earth-drag-exponential",
          "swap empirical-thermosphere drag for a static exponential atmosphere",
          "drag-exponential", "drag_model"),
    Variant("srp-removed", "radiation_pressure", "drop solar radiation pressure entirely",
            disable=("srp-cannonball-conical",)),
    _swap("srp-cannonball-conical", "srp-cannonball-full-sun",
          "keep SRP but never shadow it (no Earth eclipse)", "srp-full-sun", "radiation_pressure"),
    _swap("srp-cannonball-conical", "srp-cannonball-cylindrical",
          "shadow SRP with the cylindrical instead of the conical umbra model",
          "srp-cylindrical-shadow", "radiation_pressure"),
    Variant("third-body-sun-removed", "third_body", "drop the third-body solar perturbation",
            disable=("third-body-sun",)),
    Variant("third-body-moon-removed", "third_body", "drop the third-body lunar perturbation",
            disable=("third-body-moon",)),
    Variant("third-bodies-removed", "third_body", "drop both third-body perturbations",
            disable=("third-body-sun", "third-body-moon")),
    Variant("weather-quiet", "space_weather", "reference stack driven by quiet-time indices",
            weather="quiet"),
    Variant("weather-storm", "space_weather", "reference stack driven by storm-time indices",
            weather="storm"),
    Variant("step-halved", "numerics",
            "reference stack, identical models, half the integration step (numerical floor)",
            step_scale=0.5),
)
VARIANTS_BY_ID = {v.variant_id: v for v in VARIANTS}
class KeplerianSunProvider:
    """Geocentric-sun seam over an ephemeris provider, disclosure materialised.

    The SRP sun seam reads ``provenance`` as a *value*, while
    :class:`~orbitopt.environment.ephemerides.EphemerisProvider` declares it as
    a method; this adapter calls it once and holds the tuple, so the cannonball
    model copies the ephemeris provenance instead of choking on its bound
    method. Positions are delegated per sample -- nothing is frozen.
    """

    def __init__(self, ephemeris):
        if not callable(getattr(ephemeris, "position_m", None)) or not callable(
                getattr(ephemeris, "provenance", None)):
            raise SpaceEnvironmentError("KeplerianSunProvider: ephemeris lacks position_m/provenance")
        if getattr(ephemeris, "frame", None) != "GCRS":
            raise SpaceEnvironmentError("KeplerianSunProvider: the sun seam speaks GCRS only")
        self._ephemeris = ephemeris
        self.provider_id = f"{ephemeris.provider_id}:geocentric-sun"
        self.frame = "GCRS"
        self.fidelity = ephemeris.fidelity
        self.epoch_range_mjd2000 = tuple(ephemeris.epoch_range_mjd2000)
        self.accuracy_note = str(getattr(ephemeris, "accuracy_note", ""))
        self.provenance = tuple(ephemeris.provenance())

    def position_m(self, body: str, epoch_mjd2000: float) -> tuple:
        if str(body).strip().lower() != "sun":
            raise SpaceEnvironmentError(f"{self.provider_id}: only the sun here, asked for {body!r}")
        return self._ephemeris.position_m("sun", epoch_mjd2000)


def error_budget_registry(*, ephemeris=None) -> ForceModelRegistry:
    """Registry holding every model this budget can put in a stack.

    Adds the EGM2008 degree-2/4/8/10 truncations (catalogue-loaded, so the
    sidecar SHA-256 gate runs), the lunisolar pair on one analytical Keplerian
    ephemeris, and three shadow-disciplined cannonball SRP variants over the
    same ephemeris. Built stacks always name whole models -- never
    per-entry parameters -- so a model list fully rebuilds a variant stack.
    """
    reg = default_registry()
    field = load_catalog_field(GRAVITY_CATALOG_ID)
    for degree in sorted(set(GRAVITY_TRUNCATION_DEGREES + (GRAVITY_REFERENCE_DEGREE,))):
        reg.register(SphericalHarmonicGravityModel(field=field, n_max=degree, m_max=degree,
                                                  field_id=GRAVITY_CATALOG_ID,
                                                  model_id=f"earth-gravity-egm2008-{degree}"))
    eph = ephemeris if ephemeris is not None else AnalyticalKeplerianEphemeris()
    for model in third_body_models(eph):
        reg.register(model)
    sun = KeplerianSunProvider(eph)
    occulter = (ShadowBody("earth", EARTH_EQUATORIAL_RADIUS_M), lambda t: (0.0, 0.0, 0.0))
    reg.register(SRPCannonballModel(sun=sun, illumination=EclipseIllumination(
        source_position_m=lambda t: sun.position_m("sun", t), occulters=(occulter,),
        model="conical"), model_id="srp-cannonball-conical"))
    reg.register(SRPCannonballModel(sun=sun, illumination=EclipseIllumination(
        source_position_m=lambda t: sun.position_m("sun", t), occulters=(occulter,),
        model="cylindrical"), model_id="srp-cannonball-cylindrical"))
    reg.register(SRPCannonballModel(sun=sun, model_id="srp-cannonball-full-sun"))
    return reg


def reference_stack(regime: Regime, registry: ForceModelRegistry | None = None) -> ForceModelStack:
    reg = registry if registry is not None else error_budget_registry()
    return ForceModelStack.build(reg, "GCRS", [{"model": m} for m in regime.model_ids])


def variants_for(regime: Regime, variant_ids: Iterable[str] | None = None) -> tuple:
    if variant_ids is None:
        return tuple(VARIANTS)
    return tuple(VARIANTS_BY_ID[str(v)] for v in variant_ids)


class _Blowup(Exception):
    """A state that stopped being finite, or a frame that stopped existing."""


def _rotate_to_gcrs(vec: tuple, raan_deg: float, inc_deg: float, argp_deg: float) -> tuple:
    raan, inc, argp = (math.radians(a) for a in (raan_deg, inc_deg, argp_deg))
    co, so = math.cos(raan), math.sin(raan)
    ci, si = math.cos(inc), math.sin(inc)
    cw, sw = math.cos(argp), math.sin(argp)
    return ((co * cw - so * sw * ci) * vec[0] - (co * sw + so * cw * ci) * vec[1],
            (so * cw + co * sw * ci) * vec[0] + (-so * sw + co * cw * ci) * vec[1],
            (sw * si) * vec[0] + (cw * si) * vec[1])


def initial_state(regime: Regime) -> tuple:
    """Geocentric GCRS state at perigee for a regime's classical elements."""
    a, e = regime.semi_major_axis_m, regime.eccentricity
    r_p = a * (1.0 - e)
    v_p = math.sqrt(MU_EARTH_M3_S2 * (1.0 + e) / (a * (1.0 - e)))
    r = _rotate_to_gcrs((r_p, 0.0, 0.0), regime.raan_deg, regime.inclination_deg,
                        regime.argument_of_periapsis_deg)
    v = _rotate_to_gcrs((0.0, v_p, 0.0), regime.raan_deg, regime.inclination_deg,
                        regime.argument_of_periapsis_deg)
    return r + v


def _sample(y: tuple, t_s: float, epoch_mjd2000: float, weather: SpaceWeatherIndices):
    return EnvironmentSample(frame="GCRS", r_m=(y[0], y[1], y[2]), v_m_s=(y[3], y[4], y[5]),
                             t_mjd2000=epoch_mjd2000 + t_s / DAY_S,
                             spacecraft=CANONICAL_SPACECRAFT, space_weather=weather)


def _acceleration(stack: ForceModelStack, y: tuple, t_s: float, epoch_mjd2000: float,
                  weather: SpaceWeatherIndices) -> tuple:
    a = stack.acceleration(_sample(y, t_s, epoch_mjd2000, weather))
    return tuple(float(c) for c in a)


def _derivative(stack, y, t_s, epoch, weather):
    a = _acceleration(stack, y, t_s, epoch, weather)
    return (y[3], y[4], y[5], a[0], a[1], a[2])


def _rk4_step(stack, y, t_s, epoch, weather, h):
    k1 = _derivative(stack, y, t_s, epoch, weather)
    y2 = tuple(y[i] + 0.5 * h * k1[i] for i in range(6))
    k2 = _derivative(stack, y2, t_s + 0.5 * h, epoch, weather)
    y3 = tuple(y[i] + 0.5 * h * k2[i] for i in range(6))
    k3 = _derivative(stack, y3, t_s + 0.5 * h, epoch, weather)
    y4 = tuple(y[i] + h * k3[i] for i in range(6))
    k4 = _derivative(stack, y4, t_s + h, epoch, weather)
    return tuple(y[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(6))


def _norm(v: tuple) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _unit(v: tuple) -> tuple:
    return tuple(c / _norm(v) for c in v)


def _cross(a: tuple, b: tuple) -> tuple:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _ric_frame(y: tuple) -> tuple:
    r = y[:3]
    h = _cross(r, y[3:])
    if _norm(h) <= 0.0 or _norm(r) < EARTH_EQUATORIAL_RADIUS_M - 1000.0:
        raise _Blowup("degenerate RIC frame")
    radial = _unit(r)
    cross_ = _unit(h)
    return radial, _cross(cross_, radial), cross_


def _ric_project(v: tuple, frame: tuple) -> tuple:
    return tuple(sum(v[i] * frame[j][i] for i in range(3)) for j in range(3))


def _propagate(stack, y0, *, step_s: float, days: int, epoch_mjd2000: float, weather,
               probe_models: Mapping = {}):
    """Fixed-step RK4 over ``days`` days, the step snapped to divide one day.

    Returns ``(day_states, probes, status, h)``: the state at every day
    boundary from day 1 on (day 0 is shared and identical for every run),
    per-model acceleration records on an eight-samples-per-day grid,
    ``"complete"`` or ``"terminated"`` (a state that stopped being finite or
    physical, or a model that rejected the sample), and the effective step.
    """
    steps_per_day = max(1, round(DAY_S / step_s))
    h = DAY_S / steps_per_day
    total = days * steps_per_day
    probe_stride = max(1, steps_per_day // 8)
    y = tuple(float(c) for c in y0)
    day_states, probes = [], []
    status = "complete"
    for k in range(total + 1):
        t_s = k * h
        if probe_models and k % probe_stride == 0:
            try:
                frame = _ric_frame(y)
            except _Blowup:
                status = "terminated"
                break
            record = {}
            for model_id, probe in probe_models.items():
                try:
                    a = _acceleration(probe, y, t_s, epoch_mjd2000, weather)
                except SpaceEnvironmentError:
                    continue
                record[model_id] = (_norm(a), _ric_project(a, frame))
            probes.append(record)
        if k and k % steps_per_day == 0:
            day_states.append(tuple(y))
        if k == total:
            break
        try:
            y = _rk4_step(stack, y, t_s, epoch_mjd2000, weather, h)
        except SpaceEnvironmentError:
            status = "terminated"
            break
        if not all(math.isfinite(c) for c in y):
            status = "terminated"
            break
        if _norm(y[:3]) < EARTH_EQUATORIAL_RADIUS_M - 1000.0:
            status = "terminated"
            break
    return day_states, probes, status, h
class _Accumulator:
    def __init__(self):
        self.count = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.maximum = 0.0
        self.ric_sumsq = [0.0, 0.0, 0.0]

    def add(self, magnitude: float, ric: tuple):
        self.count += 1
        self.sum += magnitude
        self.sumsq += magnitude * magnitude
        self.maximum = max(self.maximum, magnitude)
        for i in range(3):
            self.ric_sumsq[i] += ric[i] * ric[i]

    def to_dict(self, model_id: str) -> dict:
        n = max(1, self.count)
        return {"model": model_id, "samples": self.count, "max_m_s2": self.maximum,
                "mean_m_s2": self.sum / n, "rms_m_s2": math.sqrt(self.sumsq / n),
                "ric_rms_m_s2": {"radial": math.sqrt(self.ric_sumsq[0] / n),
                                 "intrack": math.sqrt(self.ric_sumsq[1] / n),
                                 "cross": math.sqrt(self.ric_sumsq[2] / n)}}


GUIDANCE_RULE = ("a model is required at tolerance T when a variant that drops or replaces it "
                 "ends the horizon more than T away from the reference; a variant that terminated "
                 "before the horizon (model rejected the state or the state stopped being "
                 "physical) counts as failing every tolerance; gravity_min_degree is the lowest "
                 "tested truncation whose final error stays within T (0 = two-body suffices, "
                 "capped at the reference degree); a tier is certifiable only when T exceeds the "
                 "numerical floor (the step-halved variant's final error, the reference's own "
                 "integration error): at or below it no model choice can be told apart from "
                 "integration noise, so the tier names no required models and no minimum degree")


def _affected_models(spec: Mapping) -> list:
    return sorted(set(spec["disable"]) | {pair[0] for pair in spec["replace"]})


def _guidance(rows: list, *, gravity_truncated: bool) -> dict:
    tiers = []
    by_id = {row["variant_id"]: row for row in rows}

    def within(variant_id: str, tolerance: float) -> bool:
        row = by_id.get(variant_id)
        return (row is not None and row["status"] == "run"
                and row["final_dr_m"] is not None and row["final_dr_m"] <= tolerance)

    floor_row = by_id.get("step-halved")
    floor = (floor_row["final_dr_m"] if floor_row is not None and floor_row["status"] == "run"
             else None)
    for tolerance in TOLERANCE_TIERS_M:
        failing = sorted(row["variant_id"] for row in rows
                         if row["status"] == "terminated"
                         or (row["status"] == "run" and row["final_dr_m"] is not None
                             and row["final_dr_m"] > tolerance))
        certifiable = floor is not None and tolerance > floor
        required = sorted({m for row in rows if row["variant_id"] in failing
                           for m in _affected_models(row["spec"])}) if certifiable else []
        min_degree = None
        if gravity_truncated and certifiable:
            if within("gravity-two-body", tolerance):
                min_degree = 0
            else:
                min_degree = GRAVITY_REFERENCE_DEGREE
                for degree in GRAVITY_TRUNCATION_DEGREES:
                    if within(f"gravity-degree-{degree}", tolerance):
                        min_degree = degree
                        break
        tiers.append({"tolerance_m": float(tolerance), "certifiable": certifiable,
                      "failing_variants": failing, "required_models": required,
                      "gravity_min_degree": min_degree})
    return {"tiers": tiers, "numerical_floor_m": floor, "rule": GUIDANCE_RULE}


def _daily_errors(ref_states: list, var_states: list) -> list:
    rows = []
    for day, y_ref, y_var in zip(range(1, min(len(ref_states), len(var_states)) + 1),
                                 ref_states, var_states):
        frame = _ric_frame(y_ref)
        dr = tuple(y_var[i] - y_ref[i] for i in range(3))
        dv = tuple(y_var[3 + i] - y_ref[3 + i] for i in range(3))
        dr_ric = _ric_project(dr, frame)
        dv_ric = _ric_project(dv, frame)
        rows.append({"day": int(day),
                     "dr_m": {"radial": dr_ric[0], "intrack": dr_ric[1], "cross": dr_ric[2]},
                     "dr_norm_m": _norm(dr),
                     "dv_m_s": {"radial": dv_ric[0], "intrack": dv_ric[1], "cross": dv_ric[2]},
                     "dv_norm_m_s": _norm(dv)})
    return rows


def run_regime(regime_id: str, *, registry: ForceModelRegistry | None = None,
               days: int | None = None, step_s: float | None = None,
               variant_ids: Iterable[str] | None = None) -> dict:
    """Run one regime's reference stack and variant table, return its report block."""
    regime = REGIMES_BY_ID[str(regime_id)]
    reg = registry if registry is not None else error_budget_registry()
    duration = int(days) if days is not None else regime.duration_days
    step = float(step_s) if step_s is not None else regime.step_s
    y0 = initial_state(regime)
    weather = WEATHER_PRESETS[regime.weather]
    ref_stack = reference_stack(regime, reg)
    probes = {mid: ForceModelStack.build(reg, "GCRS", [{"model": mid}]) for mid in regime.model_ids}
    day_states, probe_records, status, eff_step = _propagate(
        ref_stack, y0, step_s=step, days=duration, epoch_mjd2000=regime.epoch_mjd2000,
        weather=weather, probe_models=probes)
    accumulators = {mid: _Accumulator() for mid in regime.model_ids}
    for record in probe_records:
        for model_id, (magnitude, ric) in record.items():
            accumulators[model_id].add(magnitude, ric)
    rows = []
    for variant in variants_for(regime, variant_ids):
        applicable = variant.applies_to(regime)
        spec = variant.to_dict()
        if applicable is not True:
            rows.append({"variant_id": variant.variant_id, "axis": variant.axis,
                         "change": variant.change, "status": "not_applicable",
                         "reason": applicable, "spec": spec, "models": None,
                         "stack_digest": None, "error_by_day": [],
                         "terminated_before_day": None,
                         "final_dr_m": None, "final_dv_m_s": None})
            continue
        model_ids = [variant.replace_map.get(mid, mid) for mid in regime.model_ids
                     if mid not in variant.disable]
        stack = ForceModelStack.build(reg, "GCRS", [{"model": m} for m in model_ids])
        variant_weather = WEATHER_PRESETS[variant.weather] if variant.weather else weather
        var_states, _, var_status, _ = _propagate(
            stack, y0, step_s=step * variant.step_scale, days=duration,
            epoch_mjd2000=regime.epoch_mjd2000, weather=variant_weather)
        errors = _daily_errors(day_states, var_states)
        rows.append({"variant_id": variant.variant_id, "axis": variant.axis,
                     "change": variant.change,
                     "status": "run" if var_status == "complete" else "terminated",
                     "reason": None, "spec": spec, "models": list(model_ids),
                     "stack_digest": stack.canonical_digest(), "error_by_day": errors,
                     "terminated_before_day": (None if var_status == "complete"
                                               else len(var_states) + 1),
                     "final_dr_m": errors[-1]["dr_norm_m"] if errors else None,
                     "final_dv_m_s": errors[-1]["dv_norm_m_s"] if errors else None})
    return {
        "regime_id": regime.regime_id, "label": regime.label, "orbit": regime.to_dict(),
        "effective_step_s": eff_step, "days_planned": duration, "days_recorded": len(day_states),
        "status": status, "space_weather": weather.to_dict(),
        "reference_stack": {"config": ref_stack.to_dict(), "digest": ref_stack.canonical_digest(),
                            "models": list(ref_stack.enabled_ids())},
        "acceleration_budget": [accumulators[m].to_dict(m) for m in regime.model_ids],
        "variants": rows,
        "guidance": _guidance(rows, gravity_truncated="earth-gravity-egm2008-10" in regime.model_ids),
    }


def _used_model_ids(blocks: list) -> list:
    used = set()
    for block in blocks:
        for entry in block["reference_stack"]["config"]["entries"]:
            used.add(entry["model"])
        for row in block["variants"]:
            if row["models"]:
                used.update(row["models"])
    return sorted(used)


def build_report(regime_ids: Iterable[str] | None = None, *,
                 registry: ForceModelRegistry | None = None, days: int | None = None,
                 step_s: float | None = None, variant_ids: Iterable[str] | None = None,
                 environment: Mapping | None = None) -> dict:
    """Run the selected regimes and assemble the strict-JSON error-budget report."""
    reg = registry if registry is not None else error_budget_registry()
    chosen = tuple(REGIMES_BY_ID[r] for r in (tuple(regime_ids) if regime_ids else REGIMES_BY_ID))
    blocks = [run_regime(r.regime_id, registry=reg, days=days, step_s=step_s,
                         variant_ids=variant_ids) for r in chosen]
    models = {mid: reg.metadata(mid).to_dict() for mid in _used_model_ids(blocks)}
    report = {
        "schema_version": BUDGET_SCHEMA_VERSION, "kind": "physical-model-error-budget",
        "generated": dict(environment or {"generated_by": "orbitopt.environment.error_budget"}),
        "protocol": {
            "integrator": "rk4-fixed-step-snapped-to-one-day", "frame": "GCRS",
            "ric_frame": "reference-state RIC at each day boundary",
            "same_start_state": True, "strict_json": True,
            "numerical_floor": "the step-halved variant bounds integration noise",
            "model_divergence": "deterministic same-start divergence, not a covariance",
        },
        "spacecraft": CANONICAL_SPACECRAFT.to_dict(),
        "space_weather": {name: preset.to_dict() for name, preset in sorted(WEATHER_PRESETS.items())},
        "regimes": blocks,
        "provenance": {
            "models": models,
            "gravity_catalog": {"field_id": GRAVITY_CATALOG_ID},
            "orbits": "derived canonical test orbits (not a mission design)",
            "spacecraft": "illustrative canonical 1000 kg / 10 m^2 vehicle",
            "weather_presets": [("illustrative quiet/reference/storm index scalars, held constant "
                                 "over each horizon")],
        },
    }
    jsonschema.validate(instance=report, schema=budget_schema())
    return report


def budget_schema() -> dict:
    return json.loads(resources.files("orbitopt").joinpath("schemas", BUDGET_SCHEMA_FILE)
                      .read_text(encoding="utf-8"))


def _strict_dump(payload) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      ensure_ascii=True)


def _strict_load(text: str):
    def reject(constant):
        raise ValueError(f"strict JSON: {constant} is not valid JSON")
    return json.loads(text, parse_constant=reject)


def save_report(report: Mapping, path: Path | str) -> Path:
    """Validate against the schema, then write strict JSON (sorted keys, no NaN)."""
    jsonschema.validate(instance=report, schema=budget_schema())
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_strict_dump(report) + "\n", encoding="utf-8")
    return target


def load_report(path: Path | str) -> dict:
    """Read a sealed report: strict JSON first, schema validation second."""
    report = _strict_load(Path(path).read_text(encoding="utf-8"))
    jsonschema.validate(instance=report, schema=budget_schema())
    return report


def verify_report(report: Mapping | str | Path, *,
                  registry: ForceModelRegistry | None = None) -> dict:
    """Re-audit a sealed report; returns ``{"ok", "checks"}``, never raises on bad data.

    Strict JSON round-trip; schema; every stored stack (reference configs and
    variant model lists) rebuilds from a fresh budget registry to the stored
    canonical digest; every model disclosure matches the live registry and
    covers every model used; guidance and per-row final errors recomputed from
    the stored day grids; day grids contiguous from day 1.
    """
    checks: list = []
    reg = registry if registry is not None else error_budget_registry()

    def note(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": str(detail)[:400]})

    if isinstance(report, (str, Path)):
        try:
            report = load_report(report)
        except Exception as exc:
            note("load", False, exc)
            return {"ok": False, "checks": checks}
    try:
        note("json", _strict_load(_strict_dump(report)) == report, "strict round-trip")
    except Exception as exc:
        note("json", False, exc)
        return {"ok": False, "checks": checks}
    try:
        jsonschema.validate(instance=report, schema=budget_schema())
        note("schema", True)
    except jsonschema.ValidationError as exc:
        note("schema", False, exc)
        return {"ok": False, "checks": checks}
    digests, guidance, days_grid = [], [], []
    for block in report["regimes"]:
        rid = block["regime_id"]
        try:
            rebuilt = ForceModelStack.from_dict(reg, block["reference_stack"]["config"])
            if rebuilt.canonical_digest() != block["reference_stack"]["digest"]:
                digests.append(f"{rid}: reference digest mismatch")
        except Exception as exc:
            digests.append(f"{rid}: reference stack does not rebuild ({exc})")
        for row in block["variants"]:
            if row["status"] == "not_applicable" or not row["models"]:
                continue
            try:
                rebuilt = ForceModelStack.build(reg, "GCRS",
                                               [{"model": m} for m in row["models"]])
                if rebuilt.canonical_digest() != row["stack_digest"]:
                    digests.append(f"{rid}/{row['variant_id']}: variant digest mismatch")
            except Exception as exc:
                digests.append(f"{rid}/{row['variant_id']}: variant stack does not rebuild ({exc})")
            errors = row["error_by_day"]
            if [r["day"] for r in errors] != list(range(1, len(errors) + 1)):
                days_grid.append(f"{rid}/{row['variant_id']}: day grid not contiguous")
            expected = errors[-1]["dr_norm_m"] if errors else None
            if (row["final_dr_m"] is None) != (expected is None) or \
                    (expected is not None and row["final_dr_m"] != expected):
                days_grid.append(f"{rid}/{row['variant_id']}: final_dr_m does not match day grid")
        stored = block["guidance"]
        recomputed = _guidance(block["variants"],
                               gravity_truncated="earth-gravity-egm2008-10" in
                                                 block["reference_stack"]["models"])
        if recomputed != stored:
            guidance.append(f"{rid}: stored guidance does not match its variant table")
    note("stack_digests", not digests, "; ".join(digests))
    used = _used_model_ids(report["regimes"])
    stored_models = report["provenance"]["models"]
    missing = sorted(set(used) - set(stored_models))
    mismatched = sorted(mid for mid in set(used) & set(stored_models)
                        if stored_models[mid] != reg.metadata(mid).to_dict())
    note("model_disclosures", not missing and not mismatched,
         "; ".join(filter(None, [f"missing: {missing}" if missing else "",
                                 f"mismatch: {mismatched}" if mismatched else ""])))
    note("guidance", not guidance, "; ".join(guidance))
    note("day_grids", not days_grid, "; ".join(days_grid))
    return {"ok": all(c["ok"] for c in checks), "checks": checks}


def format_budget(report: Mapping) -> str:
    """Human-readable digest of a report: budgets, worst variants, guidance."""
    lines = [f"physical model error budget ({report['schema_version']})"]
    for block in report["regimes"]:
        lines.append("")
        lines.append(f"{block['regime_id']} -- {block['label']} "
                     f"[{block['days_recorded']}/{block['days_planned']} d, "
                     f"h={block['effective_step_s']:g}s, {block['status']}]")
        for entry in sorted(block["acceleration_budget"], key=lambda e: -e["rms_m_s2"]):
            lines.append(f"  a_rms {entry['rms_m_s2']:.3e}  a_max {entry['max_m_s2']:.3e}  "
                         f"m/s^2  {entry['model']}")
        rows = [r for r in block["variants"] if r["status"] in ("run", "terminated")]
        for row in sorted(rows, key=lambda r: -(r["final_dr_m"] or 0.0))[:8]:
            final = row["final_dr_m"]
            lines.append(f"  dr_final {final:12.1f} m  {row['variant_id']}"
                         + ("  (terminated)" if row["status"] == "terminated" else ""))
        floor = block["guidance"]["numerical_floor_m"]
        for tier in block["guidance"]["tiers"]:
            if not tier["certifiable"]:
                limit = "unmeasured" if floor is None else f"{floor:.3g} m"
                lines.append(f"  tol {tier['tolerance_m']:>10g} m: not certifiable, numerical floor "
                             f"{limit}")
                continue
            req = ", ".join(tier["required_models"]) or "-"
            lines.append(f"  tol {tier['tolerance_m']:>10g} m: gravity>={tier['gravity_min_degree']} "
                         f"deg, needs [{req}], fails {len(tier['failing_variants'])} variant(s)")
    return "\n".join(lines)
