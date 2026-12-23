"""Budget-closure verification for the E22 reference subsystem models.

E22-02. The checks in this module are deliberately written from first
principles: constants are restated here as literals and every channel is
recomputed from the raw :class:`~orbitopt.subsystems.ports.SubsystemContext`
geometry, using only the model's declared parameters. No private helper of
:mod:`orbitopt.subsystems.reference` is called, so a physics slip in a
reference model cannot hide behind a shared formula.

Three families of checks:

* **Conservation.** Power: ``net = generated - load``, ``SOC = E / capacity``
  and the trapezoid-plus-clamp battery step, with the clamp's energy
  correction quantified so the stored-energy delta closes against the
  integrated net power. Thermal: the explicit-Euler temperature step
  driven by the independently recomputed net heat. Link: the
  received-power / noise / margin identities.
* **Steady-state fixtures.** A power model whose load is set to the
  independently computed generation holds its charge; a thermal model
  started at the analytic equilibrium temperature holds it; a link model
  on a satellite that co-rotates with the Earth returns constant channels.
* **Physical sanity.** Over the equatorial reference orbit with the Sun in
  the orbit plane, the zenith-face array's orbit-average generation must
  match the analytic ``P_peak / pi`` -- a check that does not share the
  incidence formula, so a sign slip in it cannot pass by copying.
* **Independent totals.** Trapezoid integrals and min/max/mean summaries
  recomputed from the series channels, the Euler energy total for the
  thermal node, shared time axes, and ``budget_report`` digests against
  fresh simulations.

A verification result is a :class:`ClosureReport` of named
:class:`BudgetCheck` records. Shape mismatches (wrong number of contexts,
missing spacecraft / ground station) fail closed with
:class:`SubsystemContractError`; value mismatches are reported as failed
checks, never raised, so one bad channel cannot mask the rest.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Mapping

from .ports import (BudgetSeries, SubsystemContractError, SubsystemContext,
                    SubsystemRegistry)
from .reference import budget_report, orbit_history

# Independent restatements of the constants the reference models use.
# Duplicated on purpose: importing them would couple this check to the code
# it checks.
SOLAR_CONSTANT_W_M2 = 1361.0
STEFAN_BOLTZMANN_W_M2_K4 = 5.670374419e-8
BOLTZMANN_J_K = 1.380649e-23
SPEED_OF_LIGHT_M_S = 299792458.0
EARTH_RATE_RAD_S = 7.2921159e-5

SCHEMA_VERSION = "subsystem-budget-closure-1.0"
_RTOL = 1e-9
_ATOL = 1e-9


@dataclass(frozen=True)
class BudgetCheck:
    """One named closure check: passed, with evidence in ``detail``."""

    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict:
        return {"name": self.name, "passed": bool(self.passed), "detail": self.detail}


@dataclass(frozen=True)
class ClosureReport:
    """The checks for one model, fixture or whole consumer budget."""

    checks: tuple[BudgetCheck, ...] = ()
    consumer_id: str = ""

    def __post_init__(self):
        object.__setattr__(self, "checks", tuple(self.checks))

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    @property
    def failed(self) -> tuple[BudgetCheck, ...]:
        return tuple(c for c in self.checks if not c.passed)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "consumer_id": self.consumer_id,
                "passed": self.passed,
                "checks": [c.to_dict() for c in self.checks]}


def _within(value: float, expected: float, *, rtol: float = _RTOL, atol: float = _ATOL) -> bool:
    return abs(value - expected) <= atol + rtol * max(1.0, abs(expected))


def _worst(pairs) -> float:
    """Worst relative error over ``(value, expected)`` pairs (0 when empty)."""
    return max((abs(v - e) / max(1.0, abs(e)) for v, e in pairs), default=0.0)


def _require_aligned(series: BudgetSeries, contexts) -> list:
    contexts = list(contexts)
    if len(contexts) != len(series.t_s) or not contexts:
        raise SubsystemContractError(
            f"{series.model_id}: {len(contexts)} contexts for a {len(series.t_s)}-sample series")
    if any(not _within(t, ctx.t_s, rtol=1e-12, atol=1e-12) for t, ctx in zip(series.t_s, contexts)):
        raise SubsystemContractError(f"{series.model_id}: series t_s does not match the contexts")
    return contexts


def _unit(vec) -> tuple[float, float, float]:
    norm = math.sqrt(sum(c * c for c in vec))
    if norm <= 0.0:
        raise SubsystemContractError("vector must be non-zero")
    return tuple(c / norm for c in vec)


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def _trapezoid(t_s, values) -> float:
    return math.fsum((values[i] + values[i + 1]) / 2.0 * (t_s[i + 1] - t_s[i])
                     for i in range(len(values) - 1))


def _values(series: BudgetSeries, name: str) -> tuple[float, ...]:
    return series.channel(name).values


# -- Independent first-principles channel recomputation ---------------------

def _power_channels(params: Mapping, context: SubsystemContext) -> tuple[float, float]:
    """(generated_w, incidence_cos) from geometry and declared parameters."""
    if context.spacecraft is None:
        raise SubsystemContractError("power verification needs a spacecraft in the context")
    # Zenith-face array: normal +unit(r); sun_direction points Earth -> Sun.
    cos_incidence = max(0.0, _dot(_unit(context.r_m), _unit(context.sun_direction)))
    generated = (SOLAR_CONSTANT_W_M2 * context.illumination_fraction
                 * context.spacecraft.reference_area_m2 * params["panel_fraction"]
                 * params["panel_efficiency"] * cos_incidence)
    return generated, cos_incidence


def _thermal_channels(params: Mapping, context: SubsystemContext, temperature_k: float):
    """(absorbed_w, radiated_w, net_w) at a given node temperature."""
    if context.spacecraft is None:
        raise SubsystemContractError("thermal verification needs a spacecraft in the context")
    area = context.spacecraft.reference_area_m2
    absorbed = params["absorptivity"] * SOLAR_CONSTANT_W_M2 * context.illumination_fraction * area
    radiated = (params["emissivity"] * STEFAN_BOLTZMANN_W_M2_K4
                * temperature_k ** 4 * area)
    return absorbed, radiated, absorbed + params["internal_dissipation_w"] - radiated


def _spin_z(vec, angle_rad: float) -> tuple[float, float, float]:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return (c * vec[0] - s * vec[1], s * vec[0] + c * vec[1], vec[2])


def _link_channels(params: Mapping, context: SubsystemContext) -> dict:
    """All link channels from the context geometry and declared parameters."""
    if context.ground_station_m is None:
        raise SubsystemContractError("link verification needs a ground_station_m in the context")
    # The model turns the station into the inertial frame. Here the satellite
    # goes into the Earth-fixed frame instead, so a missing or reversed
    # rotation in the model does not repeat here.
    r_fixed = _spin_z(context.r_m, -EARTH_RATE_RAD_S * context.t_s)
    los = tuple(r_fixed[i] - context.ground_station_m[i] for i in range(3))
    range_m = math.sqrt(sum(c * c for c in los))
    if range_m <= 0.0:
        raise SubsystemContractError("spacecraft is at the ground station")
    path_loss = 20.0 * math.log10(4.0 * math.pi * range_m * params["carrier_hz"] / SPEED_OF_LIGHT_M_S)
    received = (10.0 * math.log10(params["tx_power_w"] * 1000.0)
                + params["tx_gain_dbi"] + params["rx_gain_dbi"] - path_loss)
    noise = 10.0 * math.log10(BOLTZMANN_J_K * params["system_noise_temp_k"]
                              * params["bandwidth_hz"] * 1000.0)
    across = _cross(los, context.ground_station_m)
    elevation = math.degrees(math.atan2(_dot(los, context.ground_station_m),
                                        math.sqrt(_dot(across, across))))
    return {"range_m": range_m, "path_loss_db": path_loss,
            "received_power_dbm": received, "noise_power_dbm": noise,
            "link_margin_db": received - noise - params["required_snr_db"],
            "elevation_deg": elevation,
            "visible": 1.0 if elevation >= params["min_elevation_deg"] else 0.0}


# -- Per-model conservation --------------------------------------------------

def verify_power_closure(model, contexts, series: BudgetSeries, *, consumer_id: str = "") -> ClosureReport:
    params = model.parameters()
    contexts = _require_aligned(series, contexts)
    prefix = model.model_id
    generated, load, net = (_values(series, n) for n in ("generated_w", "bus_load_w", "net_w"))
    energy, soc = _values(series, "battery_energy_wh"), _values(series, "battery_soc_fraction")
    capacity = float(params["battery_capacity_wh"])

    bounds_ok = all(0.0 <= en <= capacity for en in energy)
    pairs = []
    for i, ctx in enumerate(contexts):
        exp_gen, exp_cos = _power_channels(params, ctx)
        pairs += [(generated[i], exp_gen), (load[i], float(params["bus_load_w"])),
                  (net[i], generated[i] - load[i]), (soc[i], energy[i] / capacity),
                  (_values(series, "illumination_fraction")[i], ctx.illumination_fraction),
                  (_values(series, "incidence_cos")[i], exp_cos)]
    identity_ok = _worst(pairs) <= _RTOL and bounds_ok
    checks = [BudgetCheck(f"{prefix}.channel-identities", identity_ok,
                          f"worst relative error {_worst(pairs):.3e}; "
                          f"energy within [0, {capacity}] Wh: {bounds_ok}")]

    initial = float(params["initial_soc"]) * capacity
    checks.append(BudgetCheck(f"{prefix}.initial-soc", _within(energy[0], initial)
                              and _within(soc[0], float(params["initial_soc"])),
                              f"first energy {energy[0]} Wh vs initial_soc*capacity {initial} Wh"))

    # Trapezoid step from the *reported* previous energy, so a single bad
    # sample is localised. The clamp correction is accumulated explicitly:
    # stored-energy delta = integrated net + clamp correction, exactly.
    integral_wh = 0.0
    correction_wh = 0.0
    step_ok = True
    worst_step = 0.0
    for i in range(1, len(contexts)):
        gen_prev, _ = _power_channels(params, contexts[i - 1])
        gen_cur, _ = _power_channels(params, contexts[i])
        net_prev = gen_prev - float(params["bus_load_w"])
        net_cur = gen_cur - float(params["bus_load_w"])
        increment_wh = (net_prev + net_cur) / 2.0 * (contexts[i].t_s - contexts[i - 1].t_s) / 3600.0
        integral_wh += increment_wh
        raw = energy[i - 1] + increment_wh
        clamped = min(max(raw, 0.0), capacity)
        correction_wh += clamped - raw
        worst_step = max(worst_step, abs(energy[i] - clamped) / max(1.0, abs(clamped)))
        step_ok &= _within(energy[i], clamped)
    checks.append(BudgetCheck(f"{prefix}.trapezoid-clamp-steps", step_ok,
                              f"worst step relative error {worst_step:.3e} "
                              f"(clamp correction {correction_wh:.6e} Wh over the history)"))

    delta = energy[-1] - energy[0]
    checks.append(BudgetCheck(f"{prefix}.energy-accounting",
                              _within(delta, integral_wh + correction_wh, atol=1e-6),
                              f"stored-energy delta {delta:.6e} Wh = integrated net "
                              f"{integral_wh:.6e} Wh + clamp correction {correction_wh:.6e} Wh"))

    eval_ok, worst_eval = True, 0.0
    for ctx, gen, ld, nt in zip(contexts, generated, load, net):
        sample = model.evaluate(ctx).values
        for name, value in (("generated_w", gen), ("bus_load_w", ld), ("net_w", nt)):
            worst_eval = max(worst_eval, abs(sample[name] - value) / max(1.0, abs(value)))
            eval_ok &= _within(sample[name], value)
    checks.append(BudgetCheck(f"{prefix}.evaluate-consistency", eval_ok,
                              f"evaluate() vs simulate() rows, worst relative error {worst_eval:.3e}"))
    return ClosureReport(tuple(checks), consumer_id=consumer_id)


def verify_thermal_closure(model, contexts, series: BudgetSeries, *, consumer_id: str = "") -> ClosureReport:
    params = model.parameters()
    contexts = _require_aligned(series, contexts)
    if contexts[0].spacecraft is None:
        raise SubsystemContractError("thermal verification needs a spacecraft in the contexts")
    prefix = model.model_id
    temps, absorbed, radiated, net = (_values(series, n)
                                      for n in ("temperature_k", "absorbed_w", "radiated_w", "net_w"))

    pairs = []
    for i, ctx in enumerate(contexts):
        exp_abs, exp_rad, exp_net = _thermal_channels(params, ctx, temps[i])
        pairs += [(absorbed[i], exp_abs), (radiated[i], exp_rad), (net[i], exp_net),
                  (net[i], absorbed[i] + float(params["internal_dissipation_w"]) - radiated[i])]
    checks = [BudgetCheck(f"{prefix}.channel-identities", _worst(pairs) <= _RTOL,
                          f"worst relative error {_worst(pairs):.3e} against temperatures in the series")]

    checks.append(BudgetCheck(f"{prefix}.initial-temperature",
                              _within(temps[0], float(params["initial_temperature_k"])),
                              f"first temperature {temps[0]} K vs initial {params['initial_temperature_k']} K"))

    capacity = (float(params["thermal_mass_fraction"]) * contexts[0].spacecraft.mass_kg
                * float(params["specific_heat_j_kg_k"]))
    if capacity <= 0.0:
        raise SubsystemContractError(f"{prefix}: thermal mass capacity must be positive")
    step_ok, worst_step = True, 0.0
    for i in range(len(contexts) - 1):
        _, _, net_i = _thermal_channels(params, contexts[i], temps[i])
        expected = temps[i] + net_i * (contexts[i + 1].t_s - contexts[i].t_s) / capacity
        worst_step = max(worst_step, abs(temps[i + 1] - expected) / max(1.0, abs(expected)))
        step_ok &= _within(temps[i + 1], expected, rtol=1e-9, atol=1e-9)
    checks.append(BudgetCheck(f"{prefix}.euler-steps", step_ok,
                              f"worst Euler-step relative error {worst_step:.3e} "
                              f"at thermal capacity {capacity} J/K"))

    # Left-rectangle energy total: capacity * dT == sum(net_i * dt_i).
    left_sum = math.fsum(_thermal_channels(params, ctx, temps[i])[2]
                         * (contexts[i + 1].t_s - ctx.t_s)
                         for i, ctx in enumerate(contexts[:-1]))
    checks.append(BudgetCheck(f"{prefix}.euler-energy-total",
                              _within(left_sum, capacity * (temps[-1] - temps[0]), atol=1e-6),
                              f"sum(net*dt) {left_sum:.6e} J vs capacity*dT "
                              f"{capacity * (temps[-1] - temps[0]):.6e} J"))

    sample = model.evaluate(contexts[0]).values
    eval_ok = (_within(sample["temperature_k"], temps[0])
               and _within(sample["absorbed_w"], absorbed[0])
               and _within(sample["radiated_w"], radiated[0])
               and _within(sample["net_w"], net[0]))
    checks.append(BudgetCheck(f"{prefix}.evaluate-consistency", eval_ok,
                              "evaluate() at initial temperature vs first simulate() row"))
    return ClosureReport(tuple(checks), consumer_id=consumer_id)


def verify_link_closure(model, contexts, series: BudgetSeries, *, consumer_id: str = "") -> ClosureReport:
    params = model.parameters()
    contexts = _require_aligned(series, contexts)
    prefix = model.model_id
    pairs = []
    for i, ctx in enumerate(contexts):
        expected = _link_channels(params, ctx)
        pairs += [(_values(series, name)[i], value) for name, value in expected.items()]
    checks = [BudgetCheck(f"{prefix}.channel-identities", _worst(pairs) <= _RTOL,
                          f"worst relative error {_worst(pairs):.3e} from context geometry")]

    eval_ok, worst_eval = True, 0.0
    for i, ctx in enumerate(contexts):
        sample = model.evaluate(ctx).values
        for name in _link_channels(params, ctx):
            worst_eval = max(worst_eval, abs(sample[name] - _values(series, name)[i])
                             / max(1.0, abs(_values(series, name)[i])))
            eval_ok &= _within(sample[name], _values(series, name)[i])
    checks.append(BudgetCheck(f"{prefix}.evaluate-consistency", eval_ok,
                              f"evaluate() vs simulate() rows, worst relative error {worst_eval:.3e}"))
    return ClosureReport(tuple(checks), consumer_id=consumer_id)


# -- Totals -------------------------------------------------------------------

def budget_totals(series: BudgetSeries) -> dict:
    """Min/max/mean and trapezoid integral of every channel, recomputed
    from the raw channel values (mean with ``math.fsum``)."""
    channels = {}
    for channel in series.channels:
        values = channel.values
        channels[channel.name] = {
            "unit": channel.unit,
            "min": min(values),
            "max": max(values),
            "mean": math.fsum(values) / len(values),
            "integral": _trapezoid(series.t_s, values),
            "integral_unit": f"{channel.unit}*s",
        }
    return {"model_id": series.model_id, "consumer_id": series.consumer_id,
            "channels": channels}


def _verify_totals(series_by_model: Mapping[str, BudgetSeries]) -> tuple[BudgetCheck, ...]:
    checks = []
    for model_id, series in sorted(series_by_model.items()):
        totals = budget_totals(series)
        summary_ok = True
        for row in series.summary_rows():
            total = totals["channels"][row["channel"]]
            summary_ok &= (_within(row["min"], total["min"], rtol=0.0, atol=0.0)
                           and _within(row["max"], total["max"], rtol=0.0, atol=0.0)
                           and _within(row["mean"], total["mean"], rtol=1e-12, atol=1e-12))
        checks.append(BudgetCheck(f"{model_id}.summary-rows", summary_ok,
                                  "summary_rows() min/max/mean vs independently recomputed totals"))
        if model_id == "lumped-solar-power":
            net, gen, load = (totals["channels"][n]["integral"]
                              for n in ("net_w", "generated_w", "bus_load_w"))
            checks.append(BudgetCheck(
                f"{model_id}.integral-identity", _within(net, gen - load, atol=1e-6),
                f"trapezoid integral of net {net:.6e} W*s = generated {gen:.6e} - "
                f"load {load:.6e} W*s (clamping does not enter the channel integrals)"))
    return tuple(checks)


def _verify_shared_axes(series_by_model: Mapping[str, BudgetSeries]) -> BudgetCheck:
    series = list(series_by_model.values())
    ok = (len(series) > 1
          and all(s.t_s == series[0].t_s and s.t_mjd2000 == series[0].t_mjd2000 for s in series))
    return BudgetCheck("shared-axes", ok,
                       f"{len(series)} series share t_s/t_mjd2000: {ok}")


def _verify_power_orbit_average(model, contexts, series: BudgetSeries) -> BudgetCheck:
    """Orbit-average generation vs the analytic ``P_peak / pi``.

    For a circular orbit with the Sun in the orbit plane, a zenith-face
    array sees ``max(0, cos(theta))`` of peak; Earth's shadow falls only
    where ``cos(theta) < 0``, so the continuous orbit average is exactly
    ``P_peak / pi``. Evenly spaced samples land within 1%.
    """
    params = model.parameters()
    in_plane = all(abs(_dot(_unit(ctx.sun_direction), _unit(_cross(ctx.r_m, ctx.v_m_s)))) <= 1e-9
                   for ctx in contexts)
    if not in_plane or contexts[0].spacecraft is None:
        return BudgetCheck(f"{model.model_id}.orbit-average-generation", False,
                           "fixture needs the Sun in the orbit plane and a spacecraft")
    peak = (SOLAR_CONSTANT_W_M2 * contexts[0].spacecraft.reference_area_m2
            * params["panel_fraction"] * params["panel_efficiency"])
    generated = _values(series, "generated_w")
    mean = math.fsum(generated) / len(generated)
    expected = peak / math.pi
    ok = abs(mean - expected) <= 0.01 * expected
    return BudgetCheck(f"{model.model_id}.orbit-average-generation", ok,
                       f"sample-mean generation {mean:.3f} W vs analytic P_peak/pi {expected:.3f} W")


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


# -- Steady-state fixtures -----------------------------------------------------

def _repeated(context: SubsystemContext, steps: int, dt_s: float = 3600.0):
    return tuple(replace(context, t_s=i * dt_s,
                         t_mjd2000=context.t_mjd2000 + i * dt_s / 86400.0)
                 for i in range(steps))


def verify_power_steady_state(model, context: SubsystemContext, *, steps: int = 8) -> ClosureReport:
    params = model.parameters()
    generated, _ = _power_channels(params, context)
    checks = []
    balanced = model.with_parameters({"bus_load_w": generated})
    series = balanced.simulate(_repeated(context, steps), consumer_id="steady-state")
    nets = _values(series, "net_w")
    energies = _values(series, "battery_energy_wh")
    checks.append(BudgetCheck(
        f"{model.model_id}.steady-state-balanced-load",
        all(abs(n) <= 1e-9 * max(1.0, generated) for n in nets)
        and all(_within(e, energies[0], atol=1e-6) for e in energies),
        f"load set to independently computed generation {generated:.6f} W; "
        f"net range [{min(nets)}, {max(nets)}] W, energy stays {energies[0]} Wh"))

    eclipse = replace(context, illumination_fraction=0.0)
    idle = model.with_parameters({"bus_load_w": 0.0})
    idle_series = idle.simulate(_repeated(eclipse, steps), consumer_id="steady-state")
    idle_nets = _values(idle_series, "net_w")
    checks.append(BudgetCheck(
        f"{model.model_id}.steady-state-eclipse-idle",
        all(n == 0.0 for n in idle_nets)
        and all(_within(e, _values(idle_series, "battery_energy_wh")[0], atol=1e-9)
                for e in _values(idle_series, "battery_energy_wh")),
        "eclipse (generation 0) with zero load: net is exactly 0 W and charge is constant"))
    return ClosureReport(tuple(checks), consumer_id="steady-state")


def _thermal_equilibrium_k(params: Mapping, context: SubsystemContext) -> float:
    if context.spacecraft is None:
        raise SubsystemContractError("thermal steady state needs a spacecraft in the context")
    area = context.spacecraft.reference_area_m2
    absorbed = (params["absorptivity"] * SOLAR_CONSTANT_W_M2
                * context.illumination_fraction * area)
    return ((absorbed + float(params["internal_dissipation_w"]))
            / (float(params["emissivity"]) * STEFAN_BOLTZMANN_W_M2_K4 * area)) ** 0.25


def verify_thermal_steady_state(model, context: SubsystemContext, *, steps: int = 8) -> ClosureReport:
    params = model.parameters()
    checks = []
    for label, fixture in (("lit", context), ("dark", replace(context, illumination_fraction=0.0))):
        t_star = _thermal_equilibrium_k(params, fixture)
        balanced = model.with_parameters({"initial_temperature_k": t_star})
        net = balanced.evaluate(fixture).values["net_w"]
        series = balanced.simulate(_repeated(fixture, steps), consumer_id="steady-state")
        temps = _values(series, "temperature_k")
        checks.append(BudgetCheck(
            f"{model.model_id}.steady-state-{label}",
            abs(net) <= 1e-6 and all(_within(t, t_star, atol=1e-6) for t in temps),
            f"analytic equilibrium {t_star:.6f} K gives evaluate() net {net:.3e} W "
            f"and simulated temperatures stay within 1e-6 K"))
    return ClosureReport(tuple(checks), consumer_id="steady-state")


def verify_link_steady_state(model, context: SubsystemContext, *, steps: int = 4) -> ClosureReport:
    """A satellite that turns with the Earth keeps its range and elevation."""
    contexts = [replace(ctx, r_m=_spin_z(ctx.r_m, EARTH_RATE_RAD_S * ctx.t_s),
                        v_m_s=_spin_z(ctx.v_m_s, EARTH_RATE_RAD_S * ctx.t_s))
                for ctx in _repeated(context, steps)]
    series = model.simulate(contexts, consumer_id="steady-state")
    sample = model.evaluate(contexts[0]).values
    ok = all(_within(v, value) for name, value in sample.items() for v in _values(series, name))
    return ClosureReport((BudgetCheck(
        f"{model.model_id}.steady-state-constant-context", ok,
        "co-rotating satellite returns constant channels equal to evaluate()"),),
        consumer_id="steady-state")


# -- Whole-consumer aggregation -------------------------------------------------

_DISPATCH = {
    "lumped-solar-power": verify_power_closure,
    "lumped-node-thermal": verify_thermal_closure,
    "free-space-link-budget": verify_link_closure,
}


def verify_budget_closure(registry: SubsystemRegistry, consumer_id: str, *,
                          samples: int = 36) -> ClosureReport:
    """Verify every registered model over one orbit history for a consumer.

    Simulates each model, runs its conservation checks, then shared-axis,
    independent-totals, report-digest and steady-state checks. An unregistered
    model id has no verifier and fails closed instead of being skipped.
    """
    from .reference import get_consumer

    consumer = get_consumer(consumer_id)
    contexts = orbit_history(consumer, samples=samples)
    series_by_model: dict[str, BudgetSeries] = {}
    reports = []
    for model_id in registry.ids():
        series = registry.simulate(model_id, contexts, consumer_id=consumer_id)
        series_by_model[model_id] = series
        verifier = _DISPATCH.get(model_id)
        if verifier is None:
            reports.append(ClosureReport((BudgetCheck(
                f"{model_id}.unknown-model", False,
                "no independent verifier registered for this model_id; "
                "verification fails closed rather than skipping it"),),
                consumer_id=consumer_id))
            continue
        reports.append(verifier(registry.get(model_id), contexts, series,
                                consumer_id=consumer_id))

    checks = [c for report in reports for c in report.checks]
    checks.append(_verify_shared_axes(series_by_model))
    checks.extend(_verify_totals(series_by_model))

    report = budget_report(registry, consumer_id, samples=samples)
    digest_ok = (report["consumer"]["consumer_id"] == consumer_id
                 and report["samples"] == samples)
    for entry in report["models"]:
        digest_ok &= entry["series_digest"] == series_by_model[entry["model_id"]].digest()
    checks.append(BudgetCheck("budget-report-digests", digest_ok,
                              "budget_report() digests match fresh simulations for "
                              f"{len(report['models'])} models"))

    if "lumped-solar-power" in registry:
        checks.append(_verify_power_orbit_average(
            registry.get("lumped-solar-power"), contexts, series_by_model["lumped-solar-power"]))

    # contexts[0] sits on +x; with the Sun on +x it is the sub-solar, fully lit point.
    lit_context = replace(contexts[0], illumination_fraction=1.0, sun_direction=(1.0, 0.0, 0.0))
    if "lumped-solar-power" in registry:
        checks.extend(verify_power_steady_state(
            registry.get("lumped-solar-power"), lit_context).checks)
    if "lumped-node-thermal" in registry:
        checks.extend(verify_thermal_steady_state(
            registry.get("lumped-node-thermal"), lit_context).checks)
    if "free-space-link-budget" in registry:
        checks.extend(verify_link_steady_state(
            registry.get("free-space-link-budget"), lit_context).checks)
    return ClosureReport(tuple(checks), consumer_id=consumer_id)


__all__ = ["BudgetCheck", "ClosureReport", "SCHEMA_VERSION", "budget_totals",
           "verify_budget_closure", "verify_link_closure", "verify_link_steady_state",
           "verify_power_closure", "verify_power_steady_state", "verify_thermal_closure",
           "verify_thermal_steady_state"]
