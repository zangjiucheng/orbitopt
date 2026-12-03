"""E20-04 tiered atmospheric density and drag models.

The acceptance criteria drive the shapes of these tests: the density
profiles are pinned against published checkpoints the module did not
invent (COESA-76 values verified via the COESA.jl test suite; HP table
nodes with the bulge factor hand-evaluated), the diurnal and solar-flux
sensitivities are measured as ratios between the models' own columns
(direction and order, against the tabulated night/noon pair), the
space-weather hook is exercised through the contract's fail-closed paths
(missing record refuses to evaluate, not quiet-sun default), and the
swap-without-propagator-changes AC is proven by building force stacks
from JSON documents only and digesting them back.
"""

from __future__ import annotations

import json
import math

import pytest

from orbitopt.environment import (
    EARTH_OMEGA_RAD_S, EmpiricalThermosphereDragModel, EnvironmentSample,
    HarrisPriesterDragModel, SpaceWeatherIndices, SpaceEnvironmentError,
    STACK_SCHEMA_VERSION, USStdAtmosphere1976DragModel,
    SpacecraftProperties, ContractRegistrationError, ForceModelStack,
    REQUIRED_INPUT_VOCABULARY, ValidityViolationError, default_registry,
    harris_priester_density_kg_m3, solar_unit_vector_eci,
    empirical_density_kg_m3, us76_density_kg_m3, us76_state)
from orbitopt.environment.atmosphere import (
    _HP_TABLE, _hp_geometric_height, _R0_GEO_M)
from orbitopt.environment.constants import EARTH_EQUATORIAL_RADIUS_M

RE_E = EARTH_EQUATORIAL_RADIUS_M
CRAFT = SpacecraftProperties(mass_kg=500.0, reference_area_m2=10.0, drag_cd=2.2)
WEATHER = SpaceWeatherIndices(f107_sfui=150.0, f107a_sfui=150.0, ap_index=3.0)


def sample(alt_m=400.0e3, t=9000.0, craft=CRAFT, weather=WEATHER,
           r=None, v=(0.0, 7672.0, 0.0)):
    if r is None:
        r = (RE_E + alt_m, 0.0, 0.0)
    return EnvironmentSample("GCRS", r, v, t, craft, weather)


# ---------------------------------------------------------------------------
# registry integration (the swap AC, part 1: one registry, four drag tiers)
# ---------------------------------------------------------------------------


def test_default_registry_carries_all_four_drag_tiers():
    reg = default_registry()
    for model_id in ("earth-drag-exponential", "earth-drag-usstd1976",
                     "earth-drag-harris-priester", "earth-drag-empirical-thermosphere"):
        assert model_id in reg
        meta = reg.metadata(model_id)
        assert meta.provenance and meta.accuracy and meta.reference
        assert meta.frame == "GCRS"
        assert "spacecraft" in meta.required_inputs
    us76, hp, emp = (reg.metadata("earth-drag-usstd1976"),
                     reg.metadata("earth-drag-harris-priester"),
                     reg.metadata("earth-drag-empirical-thermosphere"))
    assert "space_weather" not in us76.required_inputs
    assert "space_weather" not in hp.required_inputs
    assert "space_weather" in emp.required_inputs  # the E20-07 hook


def test_space_weather_is_declared_vocabulary():
    assert "space_weather" in REQUIRED_INPUT_VOCABULARY
    with pytest.raises(ContractRegistrationError):
        EmpiricalThermosphereDragModel().metadata.__class__(
            model_id="bogus", frame="GCRS",
            validity=EmpiricalThermosphereDragModel().metadata.validity,
            fidelity="analytic", accuracy="x", reference="x",
            provenance=EmpiricalThermosphereDragModel().metadata.provenance,
            required_inputs=("magnetic_umbrella",))


def test_model_metadata_round_trips_and_swaps_by_config_alone():
    reg = default_registry()
    for model_id in ("earth-drag-usstd1976", "earth-drag-harris-priester",
                     "earth-drag-empirical-thermosphere"):
        meta = reg.metadata(model_id)
        assert meta == type(meta).from_dict(json.loads(json.dumps(meta.to_dict())))
    config = {"schema_version": STACK_SCHEMA_VERSION, "kind": "force-model-stack",
              "frame": "GCRS",
              "entries": [{"model": "earth-two-body", "enabled": True, "parameters": {}},
                          {"model": "earth-drag-harris-priester", "enabled": True,
                           "parameters": {"bulge_exponent_n": 3.0}}]}
    stack = ForceModelStack.from_dict(reg, config)
    assert stack.canonical_digest() == ForceModelStack.from_json(reg, stack.to_json()).canonical_digest()
    a_hp = stack.acceleration(sample(t=12000.0))
    swapped = ForceModelStack.from_dict(reg, {**config, "entries": [
        config["entries"][0],
        {"model": "earth-drag-empirical-thermosphere", "enabled": True, "parameters": {}}]})
    a_emp = swapped.acceleration(sample(t=12000.0))
    assert a_hp != a_emp  # same propagator-facing object, different physics
    assert math.sqrt(sum(c * c for c in a_hp)) > 0.0
    assert math.sqrt(sum(c * c for c in a_emp)) > 0.0


# ---------------------------------------------------------------------------
# US Standard Atmosphere 1976
# ---------------------------------------------------------------------------

# Published COESA-76 checkpoints (the values the COESA.jl suite pins, which
# it in turn took from the standard's printed tables).
_US76_CHECKPOINTS = (
    (0.0, 1.2250), (50000.0, 1.0269e-3), (60000.0, 3.0968e-4),
    (200000.0, 2.541e-10), (750000.0, 1.788e-14), (985000.0, 3.797e-15),
    (1000000.0, 3.561e-15))


@pytest.mark.parametrize("z,rho", _US76_CHECKPOINTS)
def test_us76_matches_published_checkpoints(z, rho):
    assert us76_density_kg_m3(z) == pytest.approx(rho, rel=0.005)


def test_us76_thermosphere_state_matches_standard():
    t, p, m = us76_state(200000.0)
    assert t == pytest.approx(854.56, abs=0.01)
    assert p == pytest.approx(8.4736e-5, rel=1e-4)
    assert m == pytest.approx(21.30, abs=0.01)
    t_hi, _, _ = us76_state(1000000.0)
    assert t_hi == pytest.approx(1000.0, abs=0.01)


def test_us76_monotone_across_the_leo_band():
    zs = [150e3, 200e3, 250e3, 300e3, 400e3, 500e3, 600e3, 700e3, 850e3, 1000e3]
    rhos = [us76_density_kg_m3(z) for z in zs]
    assert all(a > b for a, b in zip(rhos, rhos[1:]))


@pytest.mark.parametrize("z", (-6000.0, 1000000.5, float("nan")))
def test_us76_fails_closed_outside_the_standard(z):
    with pytest.raises(ValidityViolationError):
        us76_density_kg_m3(z)


def test_us76_stack_refuses_above_1000km():
    stack = ForceModelStack.build(default_registry(), "GCRS", ["earth-drag-usstd1976"])
    with pytest.raises(ValidityViolationError):
        stack.acceleration(sample(alt_m=1100.0e3))


def test_us76_drag_is_cannonball_on_mean_state():
    model = USStdAtmosphere1976DragModel()
    s = sample(alt_m=400.0e3)
    rho = us76_density_kg_m3(math.hypot(*s.r_m) - _R0_GEO_M)
    wind = (-EARTH_OMEGA_RAD_S * s.r_m[1], EARTH_OMEGA_RAD_S * s.r_m[0], 0.0)
    u = tuple(s.v_m_s[i] - wind[i] for i in range(3))
    un = math.sqrt(sum(c * c for c in u))
    k = 0.5 * rho * CRAFT.drag_cd * CRAFT.reference_area_m2 / CRAFT.mass_kg * un
    a = model.acceleration(s)
    assert all(abs(a[i] + k * u[i]) < 1e-18 for i in range(3))
    assert a[1] < 0.0  # prograde +y over the equator: drag pushes -y


# ---------------------------------------------------------------------------
# Harris-Priester
# ---------------------------------------------------------------------------


def _pos_at_geodetic(alt_m, direction=(1.0, 0.0, 0.0)):
    """Radius vector whose Orekit-style height is exactly ``alt_m`` at 0 lat."""
    e2 = 1.0 / 298.257223563 * (2.0 - 1.0 / 298.257223563)
    coef = math.sqrt((1.0 - e2) / (1.0 - e2 * 1.0))  # cl2 = 1 at the equator
    r = alt_m + EARTH_EQUATORIAL_RADIUS_M * coef
    n = math.sqrt(sum(c * c for c in direction))
    return tuple(r * c / n for c in direction)


def test_harris_priester_night_noon_table_nodes():
    sun_z = (0.0, 0.0, 1.0)  # cos(Psi) = 0 at the equator, pole sun
    for alt, rho_min, rho_max in _HP_TABLE:
        got = harris_priester_density_kg_m3(_pos_at_geodetic(alt), sun_z)
        expect = rho_min + (rho_max - rho_min) * 0.25  # cosPow = cos^4(45 deg)
        assert got == pytest.approx(expect, rel=1e-9)


def test_harris_priester_log_linear_interpolation():
    r = _pos_at_geodetic(310000.0)
    got = harris_priester_density_kg_m3(r, (0.0, 0.0, 1.0))
    d_h = (300000.0 - 310000.0) / (300000.0 - 320000.0)
    rho_min = 1.708e-11 * (1.099e-11 / 1.708e-11) ** d_h
    rho_max = 3.526e-11 * (2.511e-11 / 3.526e-11) ** d_h
    assert got == pytest.approx(rho_min + 0.25 * (rho_max - rho_min), rel=1e-9)


def test_harris_priester_bulge_apex_is_30_deg_east_of_subsolar():
    sun = (1.0, 0.0, 0.0)
    lag = math.radians(30.0)
    bulge = (math.cos(lag), math.sin(lag), 0.0)
    at_apex = harris_priester_density_kg_m3(_pos_at_geodetic(400e3, bulge), sun)
    assert at_apex == pytest.approx(7.492e-12, rel=1e-9)  # rho_max, cosPow = 1
    subsolar = harris_priester_density_kg_m3(_pos_at_geodetic(400e3), sun)
    c2 = (1.0 + math.cos(lag)) / 2.0
    assert subsolar == pytest.approx(2.249e-12 + (7.492e-12 - 2.249e-12) * c2 * c2, rel=1e-9)
    assert at_apex > subsolar


def test_harris_priester_day_night_sensitivity():
    day = harris_priester_density_kg_m3(_pos_at_geodetic(400e3), (1.0, 0.0, 0.0))
    night = harris_priester_density_kg_m3(_pos_at_geodetic(400e3), (-1.0, 0.0, 0.0))
    assert day > 2.5 * night  # tabulated noon/night pair is ~3.3
    assert night == pytest.approx(2.249e-12, rel=0.05)  # ~ rho_min under the anti-bulge


def test_harris_priester_fail_closed_and_zero_above_table():
    deep = harris_priester_density_kg_m3(_pos_at_geodetic(1100e3), (1.0, 0.0, 0.0))
    assert deep == 0.0
    with pytest.raises(ValidityViolationError):
        harris_priester_density_kg_m3(_pos_at_geodetic(90e3), (1.0, 0.0, 0.0))
    stack = ForceModelStack.build(default_registry(), "GCRS", ["earth-drag-harris-priester"])
    with pytest.raises(ValidityViolationError):  # validity domain, not silent zero
        stack.acceleration(sample(alt_m=1100.0e3))


def test_harris_priester_relative_velocity_uses_co_rotation():
    model = HarrisPriesterDragModel()
    s = sample(r=_pos_at_geodetic(400e3), v=(0.0, 7672.0, 0.0))
    rho = harris_priester_density_kg_m3(s.r_m, solar_unit_vector_eci(s.t_mjd2000))
    wind = (-EARTH_OMEGA_RAD_S * s.r_m[1], EARTH_OMEGA_RAD_S * s.r_m[0], 0.0)
    u = tuple(s.v_m_s[i] - wind[i] for i in range(3))
    un = math.sqrt(sum(c * c for c in u))
    a = model.acceleration(s)
    k = 0.5 * rho * CRAFT.drag_cd * CRAFT.reference_area_m2 / CRAFT.mass_kg * un
    assert all(abs(a[i] + k * u[i]) < 1e-18 for i in range(3))
    assert un < abs(7672.0)  # co-rotation shrinks the relative speed


def test_bulge_exponent_is_configurable():
    reg = default_registry()
    base = reg.get("earth-drag-harris-priester")
    flatter = base.with_parameters({"bulge_exponent_n": 2.0})
    sun = (1.0, 0.0, 0.0)
    d_base = base.density_kg_m3(_pos_at_geodetic(400e3), sun)
    d_flat = flatter.density_kg_m3(_pos_at_geodetic(400e3), sun)
    assert d_flat > d_base  # n=2 flattens the cos^4 profile: more density off the apex
    with pytest.raises(ContractRegistrationError):
        base.with_parameters({"bulge_exponent_n": 9.0})  # outside 2-6


# ---------------------------------------------------------------------------
# empirical thermosphere (space-weather tier)
# ---------------------------------------------------------------------------


def test_empirical_mean_activity_is_the_hp_baseline():
    emp = EmpiricalThermosphereDragModel()
    t_ref = emp.reference_temperature_k()
    for h in (150e3, 300e3, 400e3, 600e3, 900e3):
        rho = emp.density_kg_m3(h, SpaceWeatherIndices(f107a_sfui=150.0, ap_index=3.0))
        assert rho == pytest.approx(empirical_density_kg_m3(h, t_ref, t_ref), rel=1e-12)


def test_empirical_solar_flux_sensitivity_direction_and_magnitude():
    quiet = SpaceWeatherIndices(f107a_sfui=70.0, ap_index=2.0)
    mean = SpaceWeatherIndices(f107a_sfui=150.0, ap_index=2.0)
    high = SpaceWeatherIndices(f107a_sfui=250.0, ap_index=2.0)
    emp = EmpiricalThermosphereDragModel()
    for h in (250e3, 400e3, 600e3):
        r_q = emp.density_kg_m3(h, quiet)
        r_m = emp.density_kg_m3(h, mean)
        r_h = emp.density_kg_m3(h, high)
        assert r_q < r_m < r_h
    # sensitivity grows with altitude (scale-height swing integrates up from the
    # anchor): a decade of density at 400 km, a milder factor at 250 km
    assert emp.density_kg_m3(400e3, high) / emp.density_kg_m3(400e3, quiet) > 5.0
    assert emp.density_kg_m3(250e3, high) / emp.density_kg_m3(250e3, quiet) > 1.5
    # high/mean at 400 km lands in the factor-2 claim band (<= ~6 with clamp slack)
    assert emp.density_kg_m3(400e3, high) / emp.density_kg_m3(400e3, mean) < 6.0


def test_empirical_storm_enhancement_via_ap_and_kp():
    emp = EmpiricalThermosphereDragModel()
    quiet = SpaceWeatherIndices(f107a_sfui=150.0, ap_index=2.0)
    storm = SpaceWeatherIndices(f107a_sfui=150.0, ap_index=100.0)
    kp_only = SpaceWeatherIndices(f107a_sfui=150.0, kp_index=9.0)
    ap_equiv = SpaceWeatherIndices(f107a_sfui=150.0, ap_index=9.0 * 3.2)
    rho_q = emp.density_kg_m3(400e3, quiet)
    rho_s = emp.density_kg_m3(400e3, storm)
    rho_k = emp.density_kg_m3(400e3, kp_only)
    assert rho_s > 1.5 * rho_q           # storm-time enhancement at 400 km
    assert rho_k > rho_q                 # Kp-only feed still drives the storm term
    assert rho_k == pytest.approx(emp.density_kg_m3(400e3, ap_equiv), rel=1e-12)


def test_empirical_no_activity_response_below_the_anchor():
    emp = EmpiricalThermosphereDragModel()
    quiet = SpaceWeatherIndices(f107a_sfui=70.0, ap_index=100.0)
    mean = SpaceWeatherIndices(f107a_sfui=250.0, ap_index=100.0)
    assert emp.density_kg_m3(150e3, quiet) == pytest.approx(emp.density_kg_m3(150e3, mean))


def test_empirical_monotone_in_altitude():
    emp = EmpiricalThermosphereDragModel()
    idx = SpaceWeatherIndices(f107a_sfui=250.0, ap_index=150.0)
    rhos = [emp.density_kg_m3(h, idx) for h in (120e3, 200e3, 300e3, 400e3, 550e3, 700e3, 900e3, 1000e3)]
    assert all(a > b for a, b in zip(rhos, rhos[1:]))


def test_empirical_requires_the_space_weather_record():
    emp = EmpiricalThermosphereDragModel()
    bare = EnvironmentSample("GCRS", (RE_E + 400e3, 0.0, 0.0), (0.0, 7672.0, 0.0), 9000.0, CRAFT, None)
    with pytest.raises(SpaceEnvironmentError):
        emp.acceleration(bare)
    stack = ForceModelStack.build(default_registry(), "GCRS",
                                  ["earth-two-body", "earth-drag-empirical-thermosphere"])
    with pytest.raises(SpaceEnvironmentError):
        stack.acceleration(bare)
    report = default_registry().compare(bare, ["earth-drag-empirical-thermosphere"])
    assert "space" in report["models"][0]["error"].lower()
    cfg = {"schema_version": STACK_SCHEMA_VERSION, "kind": "force-model-stack", "frame": "GCRS"}
    hotter = ForceModelStack.from_dict(default_registry(), {**cfg, "entries": [
        {"model": "earth-drag-empirical-thermosphere", "enabled": True,
         "parameters": {"t_floor_k": 700.0}}]})  # floor clamps the thermosphere hotter
    shifted = ForceModelStack.from_dict(default_registry(), {**cfg, "entries": [
        {"model": "earth-drag-empirical-thermosphere", "enabled": True,
         "parameters": {"t_inf_offset_k": 473.0}}]})  # re-intercept the law
    a1, a2, b1 = (hotter.acceleration(sample()), emp.acceleration(sample()),
                  shifted.acceleration(sample()))
    assert all(math.isfinite(c) for c in a1)
    assert math.hypot(*a1) > math.hypot(*a2)   # floor 700 K > anchor: hotter thermosphere, denser 400 km
    assert math.hypot(*b1) == pytest.approx(math.hypot(*a2))  # offset cancels, per the class doc


# ---------------------------------------------------------------------------
# space-weather record itself
# ---------------------------------------------------------------------------


def test_space_weather_record_validation_is_fail_closed():
    with pytest.raises(SpaceEnvironmentError):
        SpaceWeatherIndices()                       # empty != quiet
    with pytest.raises(SpaceEnvironmentError):
        SpaceWeatherIndices(f107_sfui=5000.0)       # outside plausible envelope
    with pytest.raises(SpaceEnvironmentError):
        SpaceWeatherIndices(ap_index=-1.0)
    with pytest.raises(SpaceEnvironmentError):
        SpaceWeatherIndices(kp_index=float("nan"))
    rec = SpaceWeatherIndices(f107_sfui=200.0)
    assert rec.mean_flux_sfui("x") == 200.0          # documented daily fallback
    rec2 = SpaceWeatherIndices(f107_sfui=200.0, f107a_sfui=180.0)
    assert rec2.mean_flux_sfui("x") == 180.0         # 81-day mean wins
    assert SpaceWeatherIndices.from_dict(rec2.to_dict()) == rec2
    with pytest.raises(SpaceEnvironmentError):
        SpaceWeatherIndices(ap_index=3.0).mean_flux_sfui("x")  # no flux in record


def test_environment_sample_space_weather_round_trip_and_backward_compat():
    s = sample()
    assert EnvironmentSample.from_dict(s.to_dict()) == s
    legacy = {"frame": "GCRS", "r_m": [1.0, 2.0, 3.0], "v_m_s": [4.0, 5.0, 6.0],
              "t_mjd2000": 0.0}
    assert EnvironmentSample.from_dict(legacy).space_weather is None


# ---------------------------------------------------------------------------
# solar geometry
# ---------------------------------------------------------------------------


def test_solar_direction_at_j2000_matches_classical_ephemeris():
    # Vallado Alg. 15 at n = 0: L = 280.46 deg, g = 356.47 deg ->
    # lambda = 280.36 deg, eps = 23.439 deg -> unit vector (hand-computed).
    s = solar_unit_vector_eci(0.0)
    lam = math.radians(280.460 + 1.915 * math.sin(math.radians(356.470))
                       + 0.020 * math.sin(math.radians(712.940)))
    eps = math.radians(23.439)
    expect = (math.cos(lam), math.sin(lam) * math.cos(eps), math.sin(lam) * math.sin(eps))
    assert all(abs(a - b) < 5e-4 for a, b in zip(s, expect))
    assert abs(math.hypot(*s) - 1.0) < 1e-12


def test_solar_direction_advances_about_one_degree_per_day():
    a = solar_unit_vector_eci(1000.0)
    b = solar_unit_vector_eci(1090.0)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, sum(a[i] * b[i] for i in range(3))))))
    assert 86.0 < ang < 92.0  # ~0.9856 deg/day over 90 days
