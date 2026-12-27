"""Tests for expanded real-world datasets across launch, space environment,
deep-space targets, multi-system CR3BP catalogs, and empirical validation."""
from __future__ import annotations

import math
from datetime import date

import pytest

from orbitopt.astro.small_bodies import (
    get_small_body,
    load_small_bodies,
    plan_small_body_transfer,
    search_small_body_window,
    small_body_state,
)
from orbitopt.environment import EnvironmentSample, SphericalHarmonicGravityModel, catalog_field_ids, load_catalog_field
from orbitopt.environment import space_weather as sw
from orbitopt.environment.planetary_bodies import get_planetary_body, load_planetary_bodies
from orbitopt.environment.wind_profiles import WindLevel, WindProfile, get_wind_profile, interpolate_wind, load_wind_profiles
from orbitopt.launch.ground_stations import (
    free_space_path_loss_db,
    get_ground_station,
    load_ground_stations,
    look_angles_eci,
)
from orbitopt.launch.ground_track import ecef_to_eci
from orbitopt.launch.launch_sites import get_launch_site, load_launch_sites
from orbitopt.launch.launch_vehicles import get_launch_vehicle, known_vehicles
from orbitopt.launch.spacecraft_engines import (
    get_spacecraft_engine,
    known_spacecraft_engines,
    load_spacecraft_engines,
)
from orbitopt.solve.arrival import ArrivalRequest
from orbitopt.solve.ascent import ASCENT_MODELS
from orbitopt.solve.tour import PLANETS, TourQuestion
from orbitopt.verify.real_world import (
    celestrak_orbital_summary,
    compare_ascent_checkpoints,
    load_celestrak_reference,
    load_falcon9_ascent_reference,
    propagate_celestrak_egm2008,
    validate_all_historical_missions,
)


# --- 1. Launch sites, launch vehicles and FlightLab ascent models ---------------

def test_expanded_global_launch_sites_and_corridors():
    db = load_launch_sites()
    expected = {
        "tanegashima", "satish-dhawan", "mahia", "wallops",
        "taiyuan", "xichang", "vostochny", "plesetsk", "kodiak", "andoya",
    }
    assert expected <= set(db.names())
    assert len(db) >= 17
    assert get_launch_site("TNSC").can_reach_inclination(51.6)
    assert get_launch_site("TNSC").can_reach_inclination(98.0)
    assert get_launch_site("Mahia").can_reach_inclination(98.0)
    assert get_launch_site("Wallops").can_reach_inclination(51.6)
    assert get_launch_site("Taiyuan").can_reach_inclination(97.5)
    assert get_launch_site("Xichang").can_reach_inclination(55.0)
    assert get_launch_site("Plesetsk").can_reach_inclination(63.4)
    assert get_launch_site("Andoya").can_reach_inclination(98.0)


def test_expanded_launch_vehicles_and_ascent_models():
    keys = set(known_vehicles())
    expected = {
        "falcon-9-reusable", "starship", "ariane-62", "ariane-64",
        "new-glenn", "electron", "h3-22s", "h3-24l", "lvm3",
        "soyuz-2-1b-fregat", "long-march-7",
    }
    assert expected <= keys
    assert len(keys) >= 18
    # Reusable Falcon 9 must have strictly lower LEO/GTO capability than expendable.
    assert get_launch_vehicle("falcon-9-reusable").payload_to("LEO").payload_kg < get_launch_vehicle("falcon-9").payload_to("LEO").payload_kg
    assert get_launch_vehicle("falcon-9-reusable").payload_to("GTO").payload_kg < get_launch_vehicle("falcon-9").payload_to("GTO").payload_kg
    # Expanded flyable ascent models all resolve to valid vehicle files.
    assert {"falcon-9", "falcon-9-reusable", "starship", "ariane-64", "vulcan-vc6", "new-glenn", "electron"} <= set(ASCENT_MODELS)


# --- 2. Space weather 2.0 + NOAA forecast + planetary gravity fields ------------

def test_extended_space_weather_and_noaa_forecast():
    table, rec = sw.load_extended_space_weather_cache()
    assert table.version == sw.EXTENDED_TABLE_VERSION
    assert rec.row_count >= 5000
    days = {r.day for r in table.rows}
    # Covers historical storms plus continuous Solar Cycle 25 maximum (2024-2026).
    for d in (date(1989, 3, 13), date(2003, 10, 29), date(2015, 6, 1), date(2024, 5, 10), date(2025, 6, 1), date(2026, 12, 1)):
        assert d in days

    rows, manifest = sw.load_solar_cycle_forecast()
    assert len(rows) >= 48
    assert manifest["table_version"] == sw.FORECAST_VERSION
    assert rows[0]["time-tag"] <= "2026-12"
    assert rows[-1]["time-tag"] >= "2030-01"
    assert all(50.0 <= float(r["predicted_f10.7"]) <= 350.0 for r in rows)


@pytest.mark.parametrize("field_id,body,min_deg,j2_expected", [
    ("GRGM660PRIM_70", "moon", 70, 2.032e-4),
    ("JGM85F01_70", "mars", 70, 1.959e-3),
    ("SHGJ180U_70", "venus", 70, 4.404e-6),
    ("HGM008_50", "mercury", 50, 5.029e-5),
])
def test_new_planetary_gravity_fields_load_and_evaluate(field_id, body, min_deg, j2_expected):
    assert field_id in catalog_field_ids()
    field = load_catalog_field(field_id)
    assert field.body == body and field.n_max >= min_deg
    assert field.j2_unnormalized == pytest.approx(j2_expected, rel=1e-2)
    model = SphericalHarmonicGravityModel(field=field, field_id=field_id, model_id=f"test-{field_id}")
    r = (field.radius_m + 300e3, 100e3, 150e3)
    acc = model.acceleration(EnvironmentSample(frame="GCRS", r_m=r, v_m_s=(0.0, 0.0, 0.0), t_mjd2000=9500.0))
    assert all(math.isfinite(c) for c in acc)
    assert math.sqrt(sum(c * c for c in acc)) > 0.5


# --- 3. Uranus & Neptune + JPL SBDB small bodies + extended CR3BP ---------------

def test_uranus_and_neptune_in_tour_questions():
    assert "uranus" in PLANETS and "neptune" in PLANETS
    q_u = TourQuestion.from_dict({"planets": ["earth", "jupiter", "uranus"], "launch_from": "2031-01-01", "launch_to": "2033-12-31"})
    q_n = TourQuestion.from_dict({"planets": ["earth", "jupiter", "neptune"], "launch_from": "2031-01-01", "launch_to": "2033-12-31", "max_total_days": 6000})
    assert q_u.planets == ("earth", "jupiter", "uranus")
    assert q_n.planets == ("earth", "jupiter", "neptune")


def test_jpl_sbdb_small_body_catalog_and_propagation():
    cat = load_small_bodies()
    assert len(cat) == 10
    assert {"apophis", "bennu", "psyche", "ceres", "vesta", "ryugu", "didymos", "eros", "itokawa", "67p"} == set(cat.ids())
    apophis = get_small_body("99942")
    assert apophis.neo and apophis.pha
    r, v = small_body_state(apophis, 9855.0)
    r_au = math.sqrt(sum(c * c for c in r)) / 149597870.7
    assert apophis.orbit.q_au - 1e-3 <= r_au <= apophis.orbit.a_au * (1.0 + apophis.orbit.e) + 1e-3
    assert 15.0 < math.sqrt(sum(c * c for c in v)) < 50.0


def test_extended_jpl_cr3bp_catalog_closures():
    pytest.importorskip("scipy")
    from orbitopt.astro.external_cr3bp import load_extended_jpl_catalog, verify_extended_entry

    entries, meta = load_extended_jpl_catalog()
    assert len(entries) == 15
    assert set(meta["systems"]) == {"earth-moon", "sun-earth", "sun-mars", "jupiter-europa"}
    nrho = next(e for e in entries if e.entry_id == "earth-moon-L2-nrho-S")
    period_days = nrho.period_tu * nrho.tunit_s / 86400.0
    assert 6.3 < period_days < 6.8  # Gateway 9:2 lunar synodic resonant NRHO (~6.56 days)
    for entry in entries:
        res = verify_extended_entry(entry)
        assert res["passed"], res


# --- 4. Real-world ground-truth validation benchmarks ---------------------------

def test_historical_interplanetary_missions_match_published_c3():
    results = validate_all_historical_missions()
    assert len(results) == 9
    by_id = {r["id"]: r for r in results}
    assert "voyager-2-1977" in by_id  # exercises Earth -> Jupiter -> Saturn -> Uranus -> Neptune
    for row in results:
        assert row["passed"], f"{row['id']}: computed C3={row['computed_c3_km2_s2']:.2f} vs published {row['published_c3_km2_s2']:.2f}"


def test_celestrak_real_satellites_physics_and_sso_precession():
    doc = load_celestrak_reference()
    summaries = {s["id"]: celestrak_orbital_summary(s) for s in doc["satellites"]}
    assert set(summaries) == {"iss", "lageos1", "grace_fo_1", "sentinel_3a", "jason_3", "goes_16"}
    # ISS ~400-440 km LEO, 51.6 deg
    assert 380.0 < summaries["iss"]["perigee_alt_km"] < 460.0
    assert summaries["iss"]["inclination_deg"] == pytest.approx(51.6, abs=0.5)
    # LAGEOS-1 ~5,800-6,000 km MEO
    assert 5700.0 < summaries["lageos1"]["perigee_alt_km"] < 6100.0
    # Sentinel-3A is sun-synchronous: J2 nodal precession must match Earth's solar rate (+0.9856 deg/day).
    assert summaries["sentinel_3a"]["j2_raan_rate_deg_day"] == pytest.approx(0.9856, abs=0.05)
    # GOES-16 is geostationary (~35,786 km altitude).
    assert summaries["goes_16"]["perigee_alt_km"] == pytest.approx(35786.0, abs=150.0)


def test_falcon9_ascent_checkpoint_comparison():
    doc = load_falcon9_ascent_reference()
    assert len(doc["flights"]) == 2
    flight = doc["flights"][0]
    ts = [cp["t_s"] for cp in flight["checkpoints"]]
    alts = [cp["altitude_km"] for cp in flight["checkpoints"]]
    spds = [cp["speed_rel_m_s"] for cp in flight["checkpoints"]]
    report = compare_ascent_checkpoints(ts, alts, spds, flight["id"])
    assert report["all_within_tolerance"]
    assert all(r["altitude_residual_km"] == 0.0 for r in report["checkpoints"])


# --- 5. Upper-air wind climatology ----------------------------------------------

def test_launch_site_wind_climatology_and_vector_interpolation():
    cat = load_wind_profiles()
    assert {"cape-canaveral", "vandenberg", "starbase", "kourou", "tanegashima", "mahia", "jiuquan", "wenchang"} <= set(cat)
    ksc_winter = get_wind_profile("cape-canaveral", "winter_mean")
    ksc_p95 = get_wind_profile("cape-canaveral", "winter_p95")
    tane_winter = get_wind_profile("tanegashima", "winter_mean")
    kourou = get_wind_profile("kourou")  # falls back to annual_mean
    assert ksc_p95.peak_wind().speed_mps > ksc_winter.peak_wind().speed_mps > 35.0
    assert tane_winter.peak_wind().speed_mps > 50.0
    assert kourou.peak_wind().speed_mps < ksc_winter.peak_wind().speed_mps
    # OpenTsiolkovsky wind export matches [[alt_m, speed_mps, dir_deg], ...]
    ot_wind = ksc_winter.to_opentsiolkovsky_wind()
    assert "profile" in ot_wind and len(ot_wind["profile"]) == len(ksc_winter.levels)
    assert all(len(row) == 3 for row in ot_wind["profile"])
    # Vector interpolation across north (350 deg <-> 10 deg -> 0 deg, never 180 deg)
    wrap = WindProfile(
        "test", "Test", "test", "", "illustrative", "test", "", "2026",
        (WindLevel(0.0, 10.0, 350.0), WindLevel(1000.0, 10.0, 10.0)),
    )
    spd, direction, _, _ = interpolate_wind(wrap, 500.0)
    assert spd == pytest.approx(10.0 * math.cos(math.radians(10.0)), rel=1e-6)
    assert direction < 1.0 or direction > 359.0


# --- 6. Deep-space & polar ground station network (rotating Earth) --------------

def test_ground_station_network_and_rotating_earth_geo_visibility():
    import numpy as np

    db = load_ground_stations()
    assert len(db) >= 15
    assert len(db.by_network("NASA DSN")) == 3
    assert len(db.by_network("ESA ESTRACK")) >= 3
    assert len(db.by_network("CNSA CDSN")) == 3
    assert get_ground_station("DSS-14").aperture_m == 70.0
    assert get_ground_station("SvalSat").latitude_deg > 78.0

    # Geostationary satellite fixed at -75.2 deg W (GOES-16 slot) must stay at
    # constant elevation and 100% visibility from Wallops across a full 24h day.
    r_geo_m = 42_164_000.0
    lon_rad = math.radians(-75.2)
    r_ecef = np.array([[r_geo_m * math.cos(lon_rad), r_geo_m * math.sin(lon_rad), 0.0]])
    elevations = []
    for hour in range(24):
        t = 9855.0 + hour / 24.0
        r_eci = ecef_to_eci(r_ecef, t)[0]
        look = look_angles_eci("wallops-gs", r_eci, t)
        assert look.visible
        elevations.append(look.elevation_deg)
    assert max(elevations) - min(elevations) < 1e-4
    assert 40.0 < elevations[0] < 50.0

    # X-band (8.4 GHz) free-space path loss at 1 AU (~274.4 dB).
    assert free_space_path_loss_db(1.495978707e11, 8.4) == pytest.approx(274.4, abs=0.2)


# --- 7. Spacecraft propulsion catalog & arrival sizing --------------------------

def test_spacecraft_engines_catalog_and_arrival_integration():
    engines = load_spacecraft_engines()
    assert len(engines) >= 15
    assert {"r-4d-11", "leros-1b", "s400-12", "mr-107n", "aj10-190", "rl10c-1-1", "vinci", "next-c", "spt-140"} <= set(known_spacecraft_engines())
    # MRO 6x MR-107N maps directly to a valid ArrivalRequest.
    mr = get_spacecraft_engine("mr-107n")
    req = ArrivalRequest(mass_kg=2180.0, **mr.to_arrival_kwargs(count=6))
    assert req.thrust_n == pytest.approx(1020.0) and req.isp_s == pytest.approx(232.0)
    # Gridded ion thruster uses far less propellant than chemical bipropellant for 5 km/s.
    chem = get_spacecraft_engine("r-4d-11")
    ion = get_spacecraft_engine("next-c")
    assert ion.propellant_required_kg(1000.0, 5000.0) < 0.2 * chem.propellant_required_kg(1000.0, 5000.0)
    assert chem.burn_duration_s(2000.0, 1000.0) > 0.0


# --- 8. Small-body Earth-to-asteroid Lambert transfer planner -------------------

def test_small_body_transfer_planner_on_real_jpl_sbdb_targets():
    # Earth -> Apophis (2028 launch toward 2029 close-approach window)
    best_apophis = search_small_body_window(
        "apophis", launch_start_mjd2000=10227.0, launch_end_mjd2000=10592.0,
        tof_min_days=120.0, tof_max_days=420.0, launch_steps=16, tof_steps=16, objective="flyby",
    )
    assert best_apophis.body_id == "apophis"
    assert 0.0 < best_apophis.c3_km2_s2 < 15.0

    # Earth -> Bennu direct transfer check
    best_bennu = search_small_body_window(
        "bennu", launch_start_mjd2000=9862.0, launch_end_mjd2000=10592.0,
        tof_min_days=150.0, tof_max_days=450.0, launch_steps=16, tof_steps=16, objective="rendezvous",
    )
    assert best_bennu.body_id == "bennu"
    assert best_bennu.total_v_inf_km_s < 10.0
    # Single-point transfer call agrees with search winner.
    direct = plan_small_body_transfer("bennu", best_bennu.launch_mjd2000, best_bennu.tof_days)
    assert direct.c3_km2_s2 == pytest.approx(best_bennu.c3_km2_s2, abs=1e-12)


# --- 9. Wind wiring into OpenTsiolkovsky & engine wiring into solve arrival -----

def test_opentsiolkovsky_build_config_accepts_wind_profile():
    from orbitopt.flightlab.adapters.opentsiolkovsky import Vehicle, build_config
    from orbitopt.flightlab.target_export import build_target
    from orbitopt.flightlab.vehicle_source import data_root

    target = build_target("cape-canaveral", 200e3, 200e3, 51.6, date_utc="2027-01-25T00:00:00Z")
    vehicle = Vehicle.load(data_root() / "vehicles" / "f9_class_public_estimate.yaml")
    wind = get_wind_profile("cape-canaveral", "winter_p95")
    cfg = build_config(target, vehicle, wind=wind)
    assert "wind" in cfg and len(cfg["wind"]["profile"]) == len(wind.levels)


def test_arrival_request_from_engine_and_cli_flags():
    from orbitopt.cli import build_parser

    req = ArrivalRequest.from_engine("mr-107n", 2180.0, count=6)
    assert req.thrust_n == pytest.approx(1020.0) and req.isp_s == pytest.approx(232.0)
    parsed = build_parser().parse_args(["solve", "arrival", "runs/demo", "--engine", "r-4d-11", "--engine-count", "2"])
    assert parsed.engine == "r-4d-11" and parsed.engine_count == 2


# --- 10. Planetary bodies, moons, rings, radiation hazards ----------------------

def test_planetary_bodies_catalog_and_flyby_hazard_checks():
    bodies = load_planetary_bodies()
    assert set(bodies) == {"mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune"}
    saturn = get_planetary_body("saturn")
    assert {m.id for m in saturn.moons} >= {"enceladus", "titan"}
    # 50,000 km alt at Saturn -> radius 110,268 km crosses F-ring (140,220 km) & radiation belt
    hazards_low = saturn.check_flyby_hazards(50_000.0)
    assert any("ring" in h.lower() for h in hazards_low)
    # 400,000 km alt at Saturn is outside F-ring and inner radiation belt
    assert saturn.check_flyby_hazards(400_000.0) == []
    # Mars atmospheric entry (< 125 km) flagged
    assert any("atmosphere" in h.lower() for h in get_planetary_body("mars").check_flyby_hazards(80.0))
    # Jupiter radiation belt (< 10 R_J) flagged at 200,000 km alt (~3.8 R_J)
    assert any("radiation" in h.lower() for h in get_planetary_body("jupiter").check_flyby_hazards(200_000.0))


# --- 11. Full 3D EGM2008 numerical propagation on live CelesTrak satellites -----

def test_3d_egm2008_numerical_propagation_matches_real_sso_precession():
    pytest.importorskip("scipy")
    doc = load_celestrak_reference()
    by_id = {s["id"]: s for s in doc["satellites"]}
    # Sentinel-3A (SSO): 6-hour full 3D EGM2008 degree-8 numerical integration reproduces ~+0.9856 deg/day
    s3 = propagate_celestrak_egm2008(by_id["sentinel_3a"], duration_s=21600.0, degree=8)
    assert s3["propagated_raan_rate_deg_day"] == pytest.approx(0.9856, abs=0.12)
    assert abs(s3["rate_diff_deg_day"]) < 0.12
    # LAGEOS-1 (5,900 km retrograde geodetic satellite): prograde RAAN precession ~+0.34 deg/day
    lag = propagate_celestrak_egm2008(by_id["lageos1"], duration_s=43200.0, degree=8)
    assert lag["propagated_raan_rate_deg_day"] == pytest.approx(lag["analytic_raan_rate_deg_day"], abs=0.05)
