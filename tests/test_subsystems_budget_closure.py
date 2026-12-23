"""E22-02: subsystem budget closure.

Conservation, steady-state fixtures and independently computed totals for
the E22-01 reference models. The verification module restates the physics
from first principles; these tests additionally recompute totals by hand
in the test body, so a shared slip between model and verifier cannot pass.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import pytest

from orbitopt.data_provenance import DataSource
from orbitopt.subsystems import (BudgetSample, BudgetSeries, Channel,
                                 SubsystemContractError, SubsystemMetadata, SubsystemRegistry,
                                 budget_totals, default_registry, get_consumer, orbit_history)
from orbitopt.subsystems.ports import assemble_series
from orbitopt.subsystems.reference import (FreeSpaceLinkBudget, LumpedNodeThermal,
                                           LumpedSolarPower)
from orbitopt.subsystems.verification import (verify_budget_closure, verify_link_closure,
                                              verify_link_steady_state, verify_power_closure,
                                              verify_power_steady_state, verify_thermal_closure,
                                              verify_thermal_steady_state)

CONSUMER_IDS = ("leo-reference-bus", "geo-reference-bus")
SIGMA = 5.670374419e-8


def _history(consumer_id, samples=36):
    return orbit_history(get_consumer(consumer_id), samples=samples)


def _lit_context(consumer_id="leo-reference-bus"):
    first = _history(consumer_id, samples=4)[0]
    return replace(first, illumination_fraction=1.0, sun_direction=(1.0, 0.0, 0.0))


def _tamper(series: BudgetSeries, channel_name: str, index: int, delta: float) -> BudgetSeries:
    channels = []
    for channel in series.channels:
        values = list(channel.values)
        if channel.name == channel_name:
            values[index] += delta
        channels.append(Channel(channel.name, channel.unit, tuple(values)))
    return replace(series, channels=tuple(channels))


def _trapezoid(t_s, values):
    return sum((values[i] + values[i + 1]) / 2.0 * (t_s[i + 1] - t_s[i])
               for i in range(len(values) - 1))


@pytest.mark.parametrize("consumer_id", CONSUMER_IDS)
def test_power_closure_for_both_consumers(consumer_id):
    contexts = _history(consumer_id)
    model = LumpedSolarPower()
    series = model.simulate(contexts, consumer_id=consumer_id)
    report = verify_power_closure(model, contexts, series, consumer_id=consumer_id)
    assert report.passed, [c.detail for c in report.failed]
    assert {c.name for c in report.checks} == {
        "lumped-solar-power.channel-identities", "lumped-solar-power.initial-soc",
        "lumped-solar-power.trapezoid-clamp-steps", "lumped-solar-power.energy-accounting",
        "lumped-solar-power.evaluate-consistency"}


@pytest.mark.parametrize("consumer_id", CONSUMER_IDS)
def test_thermal_closure_for_both_consumers(consumer_id):
    contexts = _history(consumer_id)
    model = LumpedNodeThermal()
    series = model.simulate(contexts, consumer_id=consumer_id)
    report = verify_thermal_closure(model, contexts, series, consumer_id=consumer_id)
    assert report.passed, [c.detail for c in report.failed]
    assert "lumped-node-thermal.euler-steps" in {c.name for c in report.checks}
    assert "lumped-node-thermal.euler-energy-total" in {c.name for c in report.checks}


@pytest.mark.parametrize("consumer_id", CONSUMER_IDS)
def test_link_closure_for_both_consumers(consumer_id):
    contexts = _history(consumer_id)
    model = FreeSpaceLinkBudget()
    series = model.simulate(contexts, consumer_id=consumer_id)
    report = verify_link_closure(model, contexts, series, consumer_id=consumer_id)
    assert report.passed, [c.detail for c in report.failed]


@pytest.mark.parametrize("consumer_id", CONSUMER_IDS)
def test_verify_budget_closure_covers_everything(consumer_id):
    report = verify_budget_closure(default_registry(), consumer_id)
    assert report.passed, [(c.name, c.detail) for c in report.failed]
    names = {c.name for c in report.checks}
    assert len(report.checks) == 24
    assert {"shared-axes", "budget-report-digests",
            "lumped-solar-power.orbit-average-generation",
            "lumped-solar-power.integral-identity",
            "lumped-solar-power.steady-state-balanced-load",
            "lumped-node-thermal.steady-state-lit",
            "lumped-node-thermal.steady-state-dark",
            "free-space-link-budget.steady-state-constant-context"} <= names
    import json
    json.dumps(report.to_dict(), allow_nan=False)


def test_unclamped_power_integral_closes_exactly():
    # A battery that never clamps: stored-energy delta is the trapezoid
    # integral of net power, recomputed here by hand from the channels.
    model = LumpedSolarPower(battery_capacity_wh=10_000.0, initial_soc=0.5, bus_load_w=100.0)
    contexts = _history("leo-reference-bus")
    series = model.simulate(contexts, consumer_id="leo-reference-bus")
    net_wh = _trapezoid(series.t_s, series.channel("net_w").values) / 3600.0
    energies = series.channel("battery_energy_wh").values
    assert energies[-1] - energies[0] == pytest.approx(net_wh, rel=1e-12, abs=1e-9)
    assert verify_power_closure(model, contexts, series).passed


def test_default_battery_clamps_and_verifier_quantifies_it():
    # The default LEO battery floors at 0 Wh on this history, so the raw
    # integral does NOT close -- the verifier must close it only via the
    # explicit clamp correction, and energy must stay inside the bounds.
    series = LumpedSolarPower().simulate(_history("leo-reference-bus"),
                                         consumer_id="leo-reference-bus")
    energies = series.channel("battery_energy_wh").values
    assert min(energies) == 0.0 and max(energies) <= 100.0
    net_wh = _trapezoid(series.t_s, series.channel("net_w").values) / 3600.0
    assert energies[-1] - energies[0] != pytest.approx(net_wh, abs=1e-6)
    assert verify_power_closure(LumpedSolarPower(), _history("leo-reference-bus"), series).passed


def test_thermal_energy_total_left_rectangle():
    # capacity * dT equals the left-rectangle sum of net * dt, computed
    # here from the series channels alone (not from the verifier).
    model = LumpedNodeThermal()
    contexts = _history("geo-reference-bus")
    series = model.simulate(contexts, consumer_id="geo-reference-bus")
    capacity = (model.thermal_mass_fraction * contexts[0].spacecraft.mass_kg
                * model.specific_heat_j_kg_k)
    left = sum(series.channel("net_w").values[i] * (series.t_s[i + 1] - series.t_s[i])
               for i in range(len(series.t_s) - 1))
    temps = series.channel("temperature_k").values
    assert left == pytest.approx(capacity * (temps[-1] - temps[0]), rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("consumer_id", CONSUMER_IDS)
def test_budget_totals_match_series_stats_and_power_integrals(consumer_id):
    registry = default_registry()
    contexts = _history(consumer_id)
    for model_id in registry.ids():
        series = registry.simulate(model_id, contexts, consumer_id=consumer_id)
        totals = budget_totals(series)
        for row in series.summary_rows():
            total = totals["channels"][row["channel"]]
            assert row["min"] == total["min"] and row["max"] == total["max"]
            assert row["mean"] == pytest.approx(total["mean"], rel=1e-12)
            assert total["integral"] == pytest.approx(
                _trapezoid(series.t_s, series.channel(row["channel"]).values), rel=1e-12)
        if model_id == "lumped-solar-power":
            ch = totals["channels"]
            assert ch["net_w"]["integral"] == pytest.approx(
                ch["generated_w"]["integral"] - ch["bus_load_w"]["integral"], abs=1e-6)


def test_power_steady_state_balanced_and_eclipse_idle():
    context = _lit_context()
    # Independently: zenith-face array, sub-solar point (sun along +r), full illumination.
    generated = 1361.0 * 1.0 * context.spacecraft.reference_area_m2 * 0.5 * 0.30 * 1.0
    balanced = LumpedSolarPower(bus_load_w=generated)
    assert balanced.evaluate(context).values["net_w"] == 0.0
    report = verify_power_steady_state(LumpedSolarPower(), context)
    assert report.passed, [c.detail for c in report.failed]
    assert "lumped-solar-power.steady-state-balanced-load" in {c.name for c in report.checks}
    assert "lumped-solar-power.steady-state-eclipse-idle" in {c.name for c in report.checks}


def test_thermal_steady_state_lit_and_dark_equilibria():
    model = LumpedNodeThermal()
    context = _lit_context()
    area = context.spacecraft.reference_area_m2
    t_lit = ((0.85 * 1361.0 * 1.0 * area + 200.0) / (0.85 * SIGMA * area)) ** 0.25
    t_dark = ((200.0) / (0.85 * SIGMA * area)) ** 0.25
    assert t_lit > t_dark > 0.0
    assert model.with_parameters({"initial_temperature_k": t_lit}).evaluate(context).values["net_w"] \
        == pytest.approx(0.0, abs=1e-6)
    dark = replace(context, illumination_fraction=0.0)
    assert model.with_parameters({"initial_temperature_k": t_dark}).evaluate(dark).values["net_w"] \
        == pytest.approx(0.0, abs=1e-6)
    report = verify_thermal_steady_state(model, context)
    assert report.passed, [c.detail for c in report.failed]
    assert "lumped-node-thermal.steady-state-lit" in {c.name for c in report.checks}
    assert "lumped-node-thermal.steady-state-dark" in {c.name for c in report.checks}


def test_link_steady_state_on_a_co_rotating_satellite():
    report = verify_link_steady_state(FreeSpaceLinkBudget(), _lit_context())
    assert report.passed, [c.detail for c in report.failed]


class _StationAtRest(FreeSpaceLinkBudget):
    """The old defect: the station never leaves its t = 0 inertial position."""

    def evaluate(self, context):
        sample = super().evaluate(replace(context, t_s=0.0))
        return replace(sample, t_s=context.t_s)


class _StationTurnsWestward(FreeSpaceLinkBudget):
    def evaluate(self, context):
        sample = super().evaluate(replace(context, t_s=-context.t_s))
        return replace(sample, t_s=context.t_s)


@pytest.mark.parametrize("consumer_id", CONSUMER_IDS)
@pytest.mark.parametrize("model", [_StationAtRest(), _StationTurnsWestward()],
                         ids=["at-rest", "westward"])
def test_verifier_rejects_a_wrongly_turning_station(model, consumer_id):
    contexts = _history(consumer_id)
    series = model.simulate(contexts, consumer_id=consumer_id)
    report = verify_link_closure(model, contexts, series, consumer_id=consumer_id)
    assert [c.name for c in report.failed] == ["free-space-link-budget.channel-identities"]
    assert not verify_link_steady_state(model, _lit_context(consumer_id)).passed


@pytest.mark.parametrize("model_id,channel", [
    ("lumped-solar-power", "generated_w"),
    ("lumped-solar-power", "battery_energy_wh"),
    ("lumped-node-thermal", "temperature_k"),
    ("free-space-link-budget", "link_margin_db"),
])
def test_tampered_series_fails_closure(model_id, channel):
    registry = default_registry()
    contexts = _history("leo-reference-bus")
    series = registry.simulate(model_id, contexts, consumer_id="leo-reference-bus")
    verifier = {"lumped-solar-power": verify_power_closure,
                "lumped-node-thermal": verify_thermal_closure,
                "free-space-link-budget": verify_link_closure}[model_id]
    assert verifier(registry.get(model_id), contexts, series).passed
    bad = _tamper(series, channel, 3, 1.0 if channel != "temperature_k" else 5.0)
    report = verifier(registry.get(model_id), contexts, bad)
    assert not report.passed
    assert any(c.name.endswith(".channel-identities") or c.name.endswith(".trapezoid-clamp-steps")
               or c.name.endswith(".euler-steps") for c in report.failed)


def test_verification_rejects_mismatched_contexts():
    contexts = _history("leo-reference-bus", samples=36)
    series = LumpedSolarPower().simulate(contexts, consumer_id="leo-reference-bus")
    with pytest.raises(SubsystemContractError):
        verify_power_closure(LumpedSolarPower(), _history("leo-reference-bus", samples=24), series)


@dataclass(frozen=True)
class _UnverifiedModel:
    model_id: str = "mystery-model"

    @property
    def metadata(self):
        return SubsystemMetadata(model_id=self.model_id, kind="power", fidelity="analytic",
                                 accuracy="test", reference="test",
                                 provenance=(DataSource("x", "illustrative", "test"),),
                                 assumptions=("test assumption",), required_inputs=("spacecraft",))

    def evaluate(self, context):
        return BudgetSample(t_s=context.t_s, t_mjd2000=context.t_mjd2000, values={"x": 1.0})

    def simulate(self, contexts, *, consumer_id=""):
        return assemble_series(self.model_id, consumer_id, list(contexts),
                               [{"x": 1.0} for _ in contexts], (("x", "1"),))

    def parameters(self):
        return {}

    def with_parameters(self, theta):
        return self


def test_unknown_model_fails_closed_instead_of_being_skipped():
    registry = SubsystemRegistry([LumpedSolarPower(), _UnverifiedModel()])
    report = verify_budget_closure(registry, "leo-reference-bus")
    assert not report.passed
    assert "mystery-model.unknown-model" in {c.name for c in report.failed}


# ---------------------------------------------------------------- acceptance regressions
@pytest.mark.parametrize("consumer_id", CONSUMER_IDS)
def test_zenith_array_generates_on_the_day_side(consumer_id):
    # Sun on +x: the array must produce at the sub-solar sample and nothing
    # on the night side -- not the reverse (a nadir-facing array).
    contexts = _history(consumer_id)
    series = LumpedSolarPower().simulate(contexts, consumer_id=consumer_id)
    generated = series.channel("generated_w").values
    peak = 1361.0 * contexts[0].spacecraft.reference_area_m2 * 0.5 * 0.30
    assert generated[0] == pytest.approx(peak, rel=1e-12)
    assert generated[len(contexts) // 2] == 0.0
    assert sum(1 for g in generated if g > 0.0) >= len(contexts) // 2 - 1
    assert sum(generated) / len(generated) == pytest.approx(peak / math.pi, rel=0.01)


def test_orbit_average_check_catches_a_nadir_facing_array():
    from orbitopt.subsystems import SubsystemRegistry
    from orbitopt.subsystems.reference import LumpedNodeThermal, FreeSpaceLinkBudget

    class NadirArray(LumpedSolarPower):
        def _generated(self, context):
            cos_incidence = max(0.0, -sum(r * s for r, s in zip(context.r_m, context.sun_direction))
                                / math.sqrt(sum(r * r for r in context.r_m)))
            return (1361.0 * context.illumination_fraction * context.spacecraft.reference_area_m2
                    * self.panel_fraction * self.panel_efficiency * cos_incidence), cos_incidence

    registry = SubsystemRegistry((NadirArray(), LumpedNodeThermal(), FreeSpaceLinkBudget()))
    report = verify_budget_closure(registry, "leo-reference-bus")
    assert not report.passed
    assert "lumped-solar-power.orbit-average-generation" in {c.name for c in report.failed}


def test_simulate_requires_a_named_consumer():
    contexts = _history("leo-reference-bus", samples=4)
    with pytest.raises(TypeError):
        LumpedSolarPower().simulate(contexts)
    with pytest.raises(TypeError):
        default_registry().simulate("lumped-solar-power", contexts)
