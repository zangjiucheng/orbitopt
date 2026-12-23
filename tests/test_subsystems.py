"""E22-01: subsystem ports and reference models, Qt-free.

Behavior under test: the ports fail closed (metadata, inputs, series
shape), the named consumers produce one-orbit histories with eclipse, the
three analytic models produce physically sensible typed series, and the
budget report round-trips through JSON.
"""
from __future__ import annotations

import json
import math

import pytest

from orbitopt.data_provenance import DataSource
from orbitopt.environment.spacecraft import SpacecraftProperties
from orbitopt.subsystems import (BudgetSeries, SubsystemContractError, SubsystemContext,
                                 SubsystemMetadata, budget_report, default_registry,
                                 get_consumer, orbit_history)
from orbitopt.subsystems.reference import (CONSUMERS, LumpedSolarPower, LumpedNodeThermal,
                                           FreeSpaceLinkBudget)


def _lit_context(**overrides):
    base = dict(r_m=(6778137.0, 0.0, 0.0), v_m_s=(0.0, 7660.0, 0.0), sun_direction=(1.0, 0.0, 0.0),
                spacecraft=SpacecraftProperties(mass_kg=1000.0, reference_area_m2=10.0),
                ground_station_m=(6378137.0, 0.0, 0.0))
    base.update(overrides)
    return SubsystemContext(**base)


def _meta(**overrides):
    base = dict(model_id="test-model", kind="power", fidelity="analytic", accuracy="test",
                reference="test", provenance=(DataSource("x", "illustrative", "test"),),
                assumptions=("test assumption",))
    base.update(overrides)
    return SubsystemMetadata(**base)


def test_metadata_is_fail_closed():
    with pytest.raises(SubsystemContractError):
        _meta(assumptions=())
    with pytest.raises(SubsystemContractError):
        _meta(kind="propulsion")
    with pytest.raises(SubsystemContractError):
        _meta(required_inputs=("weather",))
    with pytest.raises(SubsystemContractError):
        _meta(provenance=())


def test_context_validates_illumination_and_normalises_sun():
    ctx = _lit_context(sun_direction=(2.0, 0.0, 0.0))
    assert ctx.sun_direction == pytest.approx((1.0, 0.0, 0.0))
    with pytest.raises(SubsystemContractError):
        _lit_context(illumination_fraction=1.5)


def test_registry_refuses_missing_required_inputs():
    registry = default_registry()
    bare = SubsystemContext(r_m=(6778137.0, 0.0, 0.0), v_m_s=(0.0, 7660.0, 0.0))
    with pytest.raises(SubsystemContractError, match="spacecraft"):
        registry.evaluate("lumped-solar-power", bare)
    with pytest.raises(SubsystemContractError, match="ground_station"):
        registry.evaluate("free-space-link-budget", bare)
    with pytest.raises(SubsystemContractError):
        registry.get("no-such-model")
    with pytest.raises(SubsystemContractError):
        registry.register(LumpedSolarPower())  # duplicate


def test_every_reference_model_discloses_assumptions_and_provenance():
    registry = default_registry()
    assert registry.ids() == ("free-space-link-budget", "lumped-node-thermal", "lumped-solar-power")
    for model_id in registry.ids():
        meta = registry.metadata(model_id)
        assert meta.assumptions and meta.provenance and meta.accuracy and meta.reference
        assert meta.required_inputs


def test_named_consumers_and_history():
    assert [c.consumer_id for c in CONSUMERS] == ["leo-reference-bus", "geo-reference-bus"]
    with pytest.raises(SubsystemContractError):
        get_consumer("unknown-bus")
    contexts = orbit_history(get_consumer("leo-reference-bus"), samples=36)
    assert len(contexts) == 36
    assert contexts[0].t_s == 0.0 and contexts[-1].t_s > contexts[-2].t_s
    assert all(math.isfinite(c) for ctx in contexts for c in ctx.r_m)
    # Earth eclipse occurs somewhere in a 400 km equatorial orbit (sun +x).
    assert any(ctx.illumination_fraction == 0.0 for ctx in contexts)
    assert any(ctx.illumination_fraction == 1.0 for ctx in contexts)


def test_power_eclipse_kills_generation_and_soc_is_bounded():
    model = LumpedSolarPower()
    lit = model.evaluate(_lit_context(illumination_fraction=1.0))
    dark = model.evaluate(_lit_context(illumination_fraction=0.0))
    assert lit.values["generated_w"] > 0.0
    assert dark.values["generated_w"] == 0.0
    assert dark.values["net_w"] == -model.bus_load_w
    # Sun along -r (behind the zenith-face array, normal +r) -> no generation.
    assert model.evaluate(_lit_context(sun_direction=(-1.0, 0.0, 0.0))).values["generated_w"] == 0.0
    series = model.simulate(orbit_history(get_consumer("leo-reference-bus"), samples=36),
                            consumer_id="leo-reference-bus")
    assert 0.0 <= min(series.channel("battery_soc_fraction").values)
    assert max(series.channel("battery_soc_fraction").values) <= 1.0
    assert series.stats("generated_w")[0] == 0.0


def test_thermal_node_warms_in_sun_and_cools_in_eclipse():
    model = LumpedNodeThermal()
    lit = model.evaluate(_lit_context(illumination_fraction=1.0))
    dark = model.evaluate(_lit_context(illumination_fraction=0.0))
    assert lit.values["net_w"] > dark.values["net_w"]
    assert dark.values["absorbed_w"] == 0.0
    series = model.simulate(orbit_history(get_consumer("leo-reference-bus"), samples=36),
                            consumer_id="leo-reference-bus")
    temps = series.channel("temperature_k").values
    assert temps[-1] != temps[0] and all(math.isfinite(t) for t in temps)


def test_link_budget_uses_free_space_loss_and_elevation_visibility():
    model = FreeSpaceLinkBudget()
    # Spacecraft directly above the ground station: elevation 90 deg.
    above = model.evaluate(_lit_context(r_m=(6778137.0, 0.0, 0.0)))
    assert above.values["elevation_deg"] == pytest.approx(90.0)
    assert above.values["visible"] == 1.0
    # Independently: FSPL at range 400,000 m (altitude above the station), 2.2 GHz.
    expected = 20.0 * math.log10(4.0 * math.pi * 400_000.0 * 2.2e9 / 299792458.0)
    assert above.values["path_loss_db"] == pytest.approx(expected, rel=1e-9)
    below_horizon = model.evaluate(_lit_context(r_m=(-6778137.0, 0.0, 0.0)))
    assert below_horizon.values["visible"] == 0.0
    series = model.simulate(orbit_history(get_consumer("leo-reference-bus"), samples=36),
                            consumer_id="leo-reference-bus")
    assert 0.0 < sum(series.channel("visible").values) < 36.0


def test_geostationary_satellite_over_the_station_is_always_visible():
    series = FreeSpaceLinkBudget().simulate(
        orbit_history(get_consumer("geo-reference-bus"), samples=96), consumer_id="geo-reference-bus")
    assert set(series.channel("visible").values) == {1.0}
    assert min(series.channel("elevation_deg").values) > 89.9
    assert series.channel("range_m").values == pytest.approx([35_786_000.0] * 96, rel=1e-6)


def test_leo_pass_ends_when_the_orbit_has_outrun_the_turning_station():
    # Equatorial 400 km orbit, 10 deg elevation cut: visible within
    # acos(Re cos(el) / r) - el = 12.08 deg of the station. The satellite
    # gains on the station at (orbital rate - Earth rate).
    contexts = orbit_history(get_consumer("leo-reference-bus"), samples=3600)
    series = FreeSpaceLinkBudget().simulate(contexts, consumer_id="leo-reference-bus")
    half_angle = math.acos(6378137.0 * math.cos(math.radians(10.0)) / 6778137.0) - math.radians(10.0)
    rate = math.sqrt(3.986004418e14 / 6778137.0 ** 3) - 2.0 * math.pi / 86164.0905
    visible_times = [t for t, v in zip(series.t_s, series.channel("visible").values) if v]
    step = series.t_s[1]
    # One orbit is not enough to catch up with the station again.
    assert max(visible_times) == pytest.approx(half_angle / rate, abs=step)
    assert len(visible_times) == pytest.approx(half_angle / rate / step, abs=1.0)


def test_with_parameters_revalidates_and_rejects_unknown():
    model = LumpedSolarPower()
    assert model.with_parameters({"bus_load_w": 100.0}).bus_load_w == 100.0
    with pytest.raises(SubsystemContractError):
        model.with_parameters({"panel_efficiency": 2.0})
    with pytest.raises(SubsystemContractError):
        model.with_parameters({"nonsense": 1.0})


def test_series_round_trip_and_digest_are_stable():
    series = default_registry().simulate(
        "free-space-link-budget", orbit_history(get_consumer("geo-reference-bus"), samples=12),
        consumer_id="geo-reference-bus")
    restored = BudgetSeries.from_dict(json.loads(json.dumps(series.to_dict())))
    assert restored == series
    assert restored.digest() == series.digest()
    with pytest.raises(SubsystemContractError):
        BudgetSeries.from_dict({"schema_version": "nope"})


def test_budget_report_is_json_ready_and_covers_all_models():
    report = budget_report(default_registry(), "leo-reference-bus", samples=24)
    assert report["consumer"]["consumer_id"] == "leo-reference-bus"
    assert [m["model_id"] for m in report["models"]] == sorted(default_registry().ids())
    for entry in report["models"]:
        assert entry["metadata"]["assumptions"]
        assert entry["series_digest"]
        assert len(entry["series"]["t_s"]) == 24
    json.dumps(report, allow_nan=False)
