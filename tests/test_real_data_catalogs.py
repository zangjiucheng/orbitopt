"""Tests for expanded real-world datasets across launch, space environment,
deep-space targets, multi-system CR3BP catalogs, and empirical validation."""
from __future__ import annotations

import math
from datetime import date

import pytest

from orbitopt.astro.small_bodies import get_small_body, load_small_bodies, small_body_state
from orbitopt.environment import EnvironmentSample, SphericalHarmonicGravityModel, catalog_field_ids, load_catalog_field
from orbitopt.environment import space_weather as sw
from orbitopt.launch.launch_sites import get_launch_site, load_launch_sites
from orbitopt.launch.launch_vehicles import get_launch_vehicle, known_vehicles
from orbitopt.solve.ascent import ASCENT_MODELS
from orbitopt.solve.tour import PLANETS, TourQuestion
from orbitopt.verify.real_world import (
    celestrak_orbital_summary,
    compare_ascent_checkpoints,
    load_celestrak_reference,
    load_falcon9_ascent_reference,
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
