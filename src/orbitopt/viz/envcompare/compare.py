"""Qt-free core of the environment comparison workspace (E20-09).

One experiment propagates the same circular orbit and spacecraft under two
or more force-model stacks -- each a ``force-stack-1.0`` configuration
built from :func:`orbitopt.environment.default_registry` -- with a fixed-step
RK4 integrator (stdlib only, mirroring the E20-01 contract's dependency
floor), and records at every sample:

* the altitude and total-acceleration profile of each stack, plus the
  per-model magnitudes that make them up (the perturbation waterfall);
* the atmospheric density read of each stack's drag model, and geometric
  cylindrical-shadow eclipse flags and intervals per stack (a visualization
  read, computed here rather than as a force model, so the timeline exists
  even for stacks that carry no eclipse-aware model);
* the RIC-frame divergence of every other stack against the first
  (the reference) -- Δr and Δv projected onto the reference's radial,
  in-track and cross-track axes at the same sample time.

A space-weather *scenario* (quiet / moderate / storm) reaches the models
two ways, never both for one model. A model that declares the
``space_weather`` input reads the scenario's :class:`SpaceWeatherIndices`
(the shared presets of :mod:`orbitopt.environment.spaceweather`), which
every sample of the stack carries and
the record seals per stack. A model that does not, but carries
density-like parameters (``rho*`` and ``scale_height*``, the exponential
atmosphere), gets them scaled as entry parameter overrides inside the
stack document. Both travel with the record and replay like any other
input.

The experiment seals to ``<root>/<folder>/comparison.json`` (validated
against ``env-comparison-1.1.json``; ``1.0`` records, sealed before the
weather record existed, still load and replay) plus ``series.json``
(``env-comparison-series-1.0.json``). Determinism is the point of sealing:
:func:`replay_experiment` rebuilds every stack from the record, re-propagates
and re-derives the series, and the stored answers must agree within a tight
tolerance -- the same promise the Robust Studio's replay makes, over force
models instead of solver runs.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any, Iterable, Mapping

import jsonschema

from orbitopt.environment import (EnvironmentSample, ForceModelStack, SpacecraftProperties,
                                  SpaceEnvironmentError, SpaceWeatherIndices, default_registry)
from orbitopt.environment.constants import EARTH_EQUATORIAL_RADIUS_M, MU_EARTH_M3_S2
from orbitopt.environment.spaceweather import WEATHER_QUIET, WEATHER_REFERENCE, WEATHER_STORM

COMPARISON_SCHEMA_FILE = "env-comparison-1.1.json"
COMPARISON_SCHEMA_VERSION = "env-comparison-1.1"
#: Every record version this module reads, by its ``schema_version``.
_COMPARISON_SCHEMAS = {"env-comparison-1.0": "env-comparison-1.0.json",
                       COMPARISON_SCHEMA_VERSION: COMPARISON_SCHEMA_FILE}
SERIES_SCHEMA_FILE = "env-comparison-series-1.0.json"
SERIES_SCHEMA_VERSION = "env-comparison-series-1.0"
RECORD_FILE = "comparison.json"
SERIES_FILE = "series.json"

#: Maximum relative deviation a replay may show and still be called
#: consistent: the integrator is deterministic float arithmetic, so any
#: real drift shows up as reordering or a changed model, not rounding.
REPLAY_TOLERANCE = 1e-9

#: Space-weather scenarios. ``weather`` is the indices record every sample
#: carries, read by the models that declare the ``space_weather`` input.
#: The density scalings stand in for activity in models that read no
#: indices: the exponential model's accuracy note says unmodelled
#: solar/geomagnetic activity dominates its error (factor ~2-5).
SCENARIOS: dict[str, dict[str, Any]] = {
    "quiet": {"weather": WEATHER_QUIET, "density_scale": 0.5, "height_scale": 0.90,
              "note": "low solar activity: quiet-time density, contracted profile"},
    "moderate": {"weather": WEATHER_REFERENCE, "density_scale": 1.0, "height_scale": 1.0,
                 "note": "mean activity: the registered model defaults, unscaled"},
    "storm": {"weather": WEATHER_STORM, "density_scale": 4.0, "height_scale": 1.15,
              "note": "geomagnetic storm: ~4x density, inflated profile"},
}

#: The sample inputs a comparison run supplies to every stack.
RUN_PROVIDES = ("spacecraft", "space_weather")

_DEFAULT_SUN_DIRECTION = (1.0, 0.0, 0.0)


# --------------------------------------------------------------------- config
def scenario_parameters(registry, model_id: str, scenario: str) -> dict:
    """The parameter overrides the scenario applies to one registered model:
    density-like keys (``rho*``) scaled by its density factor, scale-height
    keys by its height factor. A model with neither keeps its defaults --
    the scenario is a statement about the atmosphere, not about gravity.
    A model that reads the space-weather indices gets the scenario through
    them alone, so its parameters are never scaled on top."""
    info = SCENARIOS[scenario]
    model = registry.get(model_id)
    if "space_weather" in model.metadata.required_inputs:
        return {}
    overrides: dict[str, float] = {}
    for key, value in model.parameters().items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        if "rho" in key:
            overrides[key] = float(value) * info["density_scale"]
        elif "scale_height" in key:
            overrides[key] = float(value) * info["height_scale"]
    return overrides


def stack_document(registry, enabled: Iterable[str], scenario: str = "moderate") -> dict:
    """The canonical ``force-stack-1.0`` document for one stack: every
    registered model as an entry, ticked or not, in registry order, the
    scenario's overrides carried on the enabled atmospheric entries. Built
    through :meth:`ForceModelStack.from_dict`, so the returned document is
    schema-validated and round-trip stable before any propagation starts."""
    enabled = set(enabled)
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown space-weather scenario {scenario!r}; expected one of {sorted(SCENARIOS)}")
    if not enabled:
        raise ValueError("a stack needs at least one enabled force model")
    unknown = enabled - set(registry.ids())
    if unknown:
        raise ValueError(f"models not in the registry: {sorted(unknown)}")
    entries = []
    for model_id in registry.ids():
        entry: dict[str, Any] = {"model": model_id, "enabled": model_id in enabled, "parameters": {}}
        if model_id in enabled and scenario != "moderate":
            entry["parameters"] = scenario_parameters(registry, model_id, scenario)
        entries.append(entry)
    doc = {"schema_version": "force-stack-1.0", "kind": "force-model-stack", "frame": "GCRS",
           "entries": entries}
    ForceModelStack.from_dict(registry, doc)      # fail closed before anything is sealed
    return doc


def orbit_state(orbit: Mapping) -> tuple[dict, float]:
    """The circular-orbit initial state (GCRS, at the ascending node) and
    its period, from altitude / inclination / RAAN degrees. Starting on the
    node keeps the record small: the geometry the eclipse and RIC panels
    show follows from these three numbers alone."""
    altitude_m = float(orbit["altitude_km"]) * 1e3
    if altitude_m <= 0.0:
        raise ValueError("orbit altitude must be positive")
    a = EARTH_EQUATORIAL_RADIUS_M + altitude_m
    speed = math.sqrt(MU_EARTH_M3_S2 / a)
    incl, raan = math.radians(float(orbit["inclination_deg"])), math.radians(float(orbit["raan_deg"]))
    node = (math.cos(raan), math.sin(raan), 0.0)
    normal = (math.sin(incl) * math.sin(raan), -math.sin(incl) * math.cos(raan), math.cos(incl))
    velocity = tuple(speed * c for c in _cross(normal, node))
    state = {"frame": "GCRS", "r_m": [a * c for c in node], "v_m_s": list(velocity), "t_mjd2000": 0.0}
    return state, 2.0 * math.pi * math.sqrt(a ** 3 / MU_EARTH_M3_S2)


# ------------------------------------------------------------------- propagator
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(v) -> float:
    return math.sqrt(sum(c * c for c in v))


def _unit(v):
    n = _norm(v)
    return tuple(c / n for c in v)


def _sample(frame: str, y, t_mjd2000: float, craft: SpacecraftProperties,
            weather: SpaceWeatherIndices | None) -> EnvironmentSample:
    return EnvironmentSample(frame=frame, r_m=(y[0], y[1], y[2]), v_m_s=(y[3], y[4], y[5]),
                             t_mjd2000=t_mjd2000, spacecraft=craft, space_weather=weather)


def _acceleration(stack: ForceModelStack, craft, weather, y, t_s: float, t0_mjd2000: float):
    sample = _sample(stack.frame, y, t0_mjd2000 + t_s / 86400.0, craft, weather)
    return stack.acceleration(sample)


def _rk4_step(stack: ForceModelStack, craft, weather, y, t_s: float, t0_mjd2000: float, h: float):
    def f(offset, state):
        a = _acceleration(stack, craft, weather, state, t_s + offset, t0_mjd2000)
        return (state[3], state[4], state[5], a[0], a[1], a[2])

    k1 = f(0.0, y)
    k2 = f(h / 2.0, tuple(y[i] + h / 2.0 * k1[i] for i in range(6)))
    k3 = f(h / 2.0, tuple(y[i] + h / 2.0 * k2[i] for i in range(6)))
    k4 = f(h, tuple(y[i] + h * k3[i] for i in range(6)))
    return tuple(y[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(6))


def _exponential_density(params: Mapping, altitude_m: float) -> float | None:
    """The density a model's parameters describe, when they describe an
    exponential profile (``rho0*`` at ``h0*`` over a ``scale_height*``) --
    the read behind the density trace, duck-typed so any model that carries
    that parameter family shows up in the trace without registering to."""
    rho0 = next((params[k] for k in params if "rho" in k and isinstance(params[k], (int, float))), None)
    h0 = next((params[k] for k in params if k.startswith("h0") or k == "h_ref_m"), None)
    height = next((params[k] for k in params if "scale_height" in k), None)
    if rho0 is None or h0 is None or height is None:
        return None
    if not (0.0 < float(height) and altitude_m > -float(h0)):
        return None
    return float(rho0) * math.exp(-(altitude_m - float(h0)) / float(height))


def _single_model(registry, entry: Mapping) -> ForceModelStack:
    """A one-member stack over one config entry: the per-model magnitude
    probe, evaluated with the same frame and validity discipline as the
    full stack rather than by touching model internals."""
    return ForceModelStack.build(registry, "GCRS", [dict(entry)])


def _eclipse_flag(r, sun) -> int:
    """Cylindrical-shadow eclipse: behind the body's plane (r·s < 0) and
    within one body radius of the sun line. A visualization read, not a
    force model -- the cannonball SRP models no shadow by contract."""
    along = sum(r[i] * sun[i] for i in range(3))
    if along >= 0.0:
        return 0
    perp = tuple(r[i] - along * sun[i] for i in range(3))
    return 1 if _norm(perp) < EARTH_EQUATORIAL_RADIUS_M else 0


def _ric_project(delta, frame) -> tuple[float, float, float]:
    return tuple(sum(delta[i] * frame[axis][i] for i in range(3)) for axis in range(3))


def _compute_series(registry, stacks: list[tuple[str, ForceModelStack, SpaceWeatherIndices | None]],
                    state: Mapping, duration_s: float, step_s: float, samples: int,
                    craft: SpacecraftProperties) -> dict:
    """Propagate every stack, each under its own space weather, from the
    same initial state, and assemble the series artifact: per-stack traces
    and the RIC divergence of each stack against the first. Same knobs,
    same order, same floats -- this function is what replay calls again."""
    steps = max(int(round(duration_s / step_s)), samples)
    h = duration_s / steps
    t0_mjd2000 = float(state["t_mjd2000"])
    wanted = {int(round(k * steps / samples)): k for k in range(samples + 1)}
    times: list[float] = [0.0]
    y0 = tuple(state["r_m"]) + tuple(state["v_m_s"])
    states: list[list[tuple]] = [[y0] for _ in stacks]
    ys = [list(y0) for _ in stacks]
    step = 0
    while step < steps:
        ys = [list(_rk4_step(stack, craft, weather, y, step * h, t0_mjd2000, h))
              for (_, stack, weather), y in zip(stacks, ys)]
        step += 1
        if step in wanted:
            times.append(wanted[step] * duration_s / samples)
            for s, y in enumerate(ys):
                states[s].append(tuple(y))

    sun = _sun_direction(stacks)
    out_stacks = []
    for s, (label, stack, weather) in enumerate(stacks):
        config = stack.to_dict()
        probes = {entry["model"]: _single_model(registry, entry) for entry in config["entries"]
                  if entry["enabled"]}
        # the density trace reads each probe's EFFECTIVE parameters (defaults
        # plus the scenario's overrides), not the config entry's sparse ones
        effective = {model_id: probe.to_dict()["entries"][0]["parameters"]
                     for model_id, probe in probes.items()}
        altitudes, totals, density = [], [], []
        model_traces = {model_id: [] for model_id in probes}
        flags = []
        for k in range(len(times)):
            y = states[s][k]
            r = y[:3]
            altitude_m = _norm(r) - EARTH_EQUATORIAL_RADIUS_M
            altitudes.append(altitude_m / 1e3)
            totals.append(_norm(_acceleration(stack, craft, weather, y, times[k], t0_mjd2000)))
            for model_id, probe in probes.items():
                try:
                    model_traces[model_id].append(
                        _norm(_acceleration(probe, craft, weather, y, times[k], t0_mjd2000)))
                except SpaceEnvironmentError:
                    model_traces[model_id].append(None)   # the model declined this sample (validity)
            density.append(None)
            for model_id in probes:
                rho = _exponential_density(effective[model_id], altitude_m)
                if rho is not None:
                    density[k] = rho
                    break
            flags.append(_eclipse_flag(r, sun))
        out_stacks.append({"label": label, "digest": stack.canonical_digest(),
                           "altitude_km": altitudes, "total_a_m_s2": totals,
                           "models": [{"model": model_id, "a_m_s2": model_traces[model_id]}
                                      for model_id in probes],
                           "density_kg_m3": density, "eclipse": flags})

    pairs = []
    for other in range(1, len(stacks)):
        pairs.append(_divergence(stacks[0][0], stacks[other][0], states[0], states[other]))
    intervals = []
    for entry in out_stacks:
        flags = entry["eclipse"]
        start = None
        for k, flag in enumerate(flags):
            if flag and start is None:
                start = times[k]
            if not flag and start is not None:
                intervals.append({"label": entry["label"], "start_s": start, "end_s": times[k]})
                start = None
        if start is not None:
            intervals.append({"label": entry["label"], "start_s": start, "end_s": times[-1]})
    return {"schema_version": SERIES_SCHEMA_VERSION, "kind": "environment-comparison-series",
            "t_s": times, "sun_direction": list(sun), "stacks": out_stacks, "pairs": pairs,
            "eclipse_intervals": intervals}


def _sun_direction(stacks) -> tuple:
    for _, stack, _ in stacks:
        for entry in stack.to_dict()["entries"]:
            if "srp" in entry["model"] and "sun_direction" in entry["parameters"]:
                return _unit(tuple(float(c) for c in entry["parameters"]["sun_direction"]))
    return _DEFAULT_SUN_DIRECTION


def _divergence(reference_label: str, other_label: str, ref_states, other_states) -> dict:
    """Δr and Δv of one stack against the reference, in the reference's RIC
    frame at each sample: what "how does the environment choice bend the
    trajectory" means when the two trajectories leave the same state."""
    dr, dv = {"radial": [], "intrack": [], "cross": []}, {"radial": [], "intrack": [], "cross": []}
    for y_ref, y_oth in zip(ref_states, other_states):
        r = y_ref[:3]
        radial = _unit(r)
        cross = _unit(_cross(r, y_ref[3:]))
        intrack = tuple(cross[(i + 1) % 3] * radial[(i + 2) % 3] - cross[(i + 2) % 3] * radial[(i + 1) % 3]
                        for i in range(3))
        delta_r = tuple(y_oth[i] - y_ref[i] for i in range(3))
        delta_v = tuple(y_oth[3 + i] - y_ref[3 + i] for i in range(3))
        for component, values in ((dr, _ric_project(delta_r, (radial, intrack, cross))),
                                  (dv, _ric_project(delta_v, (radial, intrack, cross)))):
            component["radial"].append(values[0])
            component["intrack"].append(values[1])
            component["cross"].append(values[2])
    return {"reference": reference_label, "other": other_label, "ric_dr_m": dr, "ric_dv_m_s": dv}


# ------------------------------------------------------------------- store I/O
def _strict_load(path: Path):
    def reject(constant):
        raise ValueError(f"strict JSON: {constant} literals are not valid JSON")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _dump(payload) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)


def _schema(path_name: str) -> dict:
    return json.loads(resources.files("orbitopt").joinpath("schemas", path_name).read_text(encoding="utf-8"))


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "experiment"


def experiment_dirs(root: Path | str) -> list[Path]:
    """Every sealed comparison experiment under ``root``, name-sorted."""
    root = Path(root)
    if not root.exists():
        return []
    return sorted(d for d in root.iterdir() if (d / RECORD_FILE).exists())


def run_experiment(root: Path | str, name: str, *, orbit: Mapping, spacecraft: Mapping,
                   stacks: list[Mapping], samples: int = 240,
                   revolutions: float = 2.0, steps_per_rev: int = 720) -> dict:
    """Propagate, compare and seal one experiment.

    ``stacks`` is one mapping per stack: ``{"label", "enabled", "scenario"}``
    -- labels become the series' pair references, ``enabled`` the registry
    ids to tick, ``scenario`` the space-weather preset (SCENARIOS). Two
    stacks minimum: a comparison of one is a run, and the workspace exists
    for the comparison.
    """
    if len(stacks) < 2:
        raise ValueError("a comparison needs at least two stacks")
    registry = default_registry()
    built: list[tuple[str, ForceModelStack, SpaceWeatherIndices]] = []
    record_stacks = []
    labels = []
    for spec in stacks:
        label = str(spec["label"])
        scenario = str(spec.get("scenario", "moderate"))
        doc = stack_document(registry, spec.get("enabled", ()), scenario)
        stack = ForceModelStack.from_dict(registry, doc)
        weather = SCENARIOS[scenario]["weather"]
        built.append((label, stack, weather))
        labels.append(label)
        record_stacks.append({"label": label, "scenario": scenario, "space_weather": weather.to_dict(),
                              "digest": stack.canonical_digest(), "config": stack.to_dict()})
    state, period = orbit_state(orbit)
    duration = float(revolutions) * period
    craft = SpacecraftProperties.from_dict(dict(spacecraft))
    series = _compute_series(registry, built, state, duration, period / steps_per_rev,
                             int(samples), craft)
    record = {"schema_version": COMPARISON_SCHEMA_VERSION, "kind": "environment-comparison",
              "name": name.strip() or "environment comparison",
              "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "orbit": {"altitude_km": float(orbit["altitude_km"]),
                        "inclination_deg": float(orbit["inclination_deg"]),
                        "raan_deg": float(orbit.get("raan_deg", 0.0))},
              "initial_state": state, "spacecraft": craft.to_dict(),
              "propagation": {"duration_s": duration, "step_s": period / steps_per_rev,
                              "samples": int(samples)},
              "registry_digest": registry.canonical_digest(), "stacks": record_stacks}
    jsonschema.validate(instance=record, schema=_schema(COMPARISON_SCHEMA_FILE))
    jsonschema.validate(instance=series, schema=_schema(SERIES_SCHEMA_FILE))

    directory = _free_folder(Path(root), _slug(name))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / RECORD_FILE).write_text(_dump(record), encoding="utf-8")
    (directory / SERIES_FILE).write_text(_dump(series), encoding="utf-8")
    return {"directory": str(directory), "name": record["name"], "labels": labels,
            "digests": {s["label"]: s["digest"] for s in record_stacks},
            "period_s": period, "duration_s": duration}


def _free_folder(root: Path, slug: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    candidate = root / f"{slug}-{stamp}"
    suffix = 2
    while candidate.exists():
        candidate = root / f"{slug}-{stamp}-{suffix}"
        suffix += 1
    return candidate


def load_experiment(directory: Path | str) -> dict:
    """Open a sealed experiment: record and series schema-validated, every
    stack re-parsed against the live registry, stored digests checked
    against the rebuilt stacks' own digests. ``digests_match`` says whether
    this folder still means what it said when it sealed."""
    directory = Path(directory)
    record = _strict_load(directory / RECORD_FILE)
    schema_file = _COMPARISON_SCHEMAS.get(record.get("schema_version"), COMPARISON_SCHEMA_FILE)
    jsonschema.validate(instance=record, schema=_schema(schema_file))
    series = _strict_load(directory / SERIES_FILE)
    jsonschema.validate(instance=series, schema=_schema(SERIES_SCHEMA_FILE))
    registry = default_registry()
    match = True
    for entry in record["stacks"]:
        try:
            stack = ForceModelStack.from_dict(registry, entry["config"])
        except Exception:
            match = False
            continue
        match = match and stack.canonical_digest() == entry["digest"]
    return {"directory": str(directory), "record": record, "series": series, "digests_match": match}


def record_context(record: Mapping):
    """The :class:`~orbitopt.environment.selection.SelectionContext` a
    sealed record was run under: GCRS, the recorded orbit altitude and the
    recorded epoch, providing the spacecraft the record carries and, when
    every stack sealed one, the space weather. Replaying a sealed plan
    means disclosing it against this context (E20-13)."""
    from orbitopt.environment.selection import SelectionContext

    provides = ["spacecraft"]
    if all("space_weather" in stack for stack in record["stacks"]):
        provides.append("space_weather")
    return SelectionContext(frame=record["initial_state"]["frame"],
                            altitude_km=float(record["orbit"]["altitude_km"]),
                            epoch_mjd2000=float(record["initial_state"]["t_mjd2000"]),
                            provides=tuple(provides))


def replay_selection(record: Mapping, registry) -> dict:
    """E20-13's replay disclosure: re-check every model a sealed record
    enabled against the live registry at the record's own context --
    registered, frame-compatible, inputs provided, in validity. Costs are
    not re-measured here (replay grades consistency, not speed); the
    Workbench shows the measured costs on its selection panel."""
    from orbitopt.environment.selection import selection_report

    context = record_context(record)
    stacks = []
    supported = True
    for entry in record["stacks"]:
        enabled = [e["model"] for e in entry["config"]["entries"] if e["enabled"]]
        rows = selection_report(registry, context, model_ids=enabled, measure=False)["models"]
        stack_ok = all(row["applicable"] for row in rows)
        supported = supported and stack_ok
        stacks.append({"label": entry["label"], "supported": stack_ok,
                       "models": [{"model_id": row["model_id"], "applicable": row["applicable"],
                                   "reasons": row["reasons"]} for row in rows]})
    return {"supported": supported, "context": context.to_dict(), "stacks": stacks}


def replay_experiment(directory: Path | str) -> dict:
    """Re-derive a sealed experiment's series from its record and grade the
    match: rebuild the stacks, propagate again under the recorded knobs,
    and every numeric trace must land inside :data:`REPLAY_TOLERANCE`
    relative of the stored one. A mismatch names the first series that
    moved -- a changed registry, a re-ordered stack, anything that would
    make the stored answer untrustworthy.

    The report also carries a ``selection`` section (E20-13): the models
    the sealed plan enabled, disclosed against the live registry at the
    record's own context -- replaying a sealed plan shows that its model
    choices still hold."""
    view = load_experiment(directory)
    record = view["record"]
    registry = default_registry()
    craft = SpacecraftProperties.from_dict(record["spacecraft"])
    built = []
    digest_report = []
    for entry in record["stacks"]:
        stack = ForceModelStack.from_dict(registry, entry["config"])
        digest = stack.canonical_digest()
        digest_report.append({"label": entry["label"], "stored": entry["digest"],
                              "rebuilt": digest, "match": digest == entry["digest"]})
        # a 1.0 record sealed no weather: its stacks ran without, and replay does too
        weather = (SpaceWeatherIndices.from_dict(entry["space_weather"])
                   if "space_weather" in entry else None)
        built.append((entry["label"], stack, weather))
    prop = record["propagation"]
    fresh = _compute_series(registry, built, record["initial_state"], prop["duration_s"],
                            prop["step_s"], prop["samples"], craft)
    worst = _max_rel_deviation(record, view["series"], fresh)
    report = {"directory": view["directory"], "consistent": worst["max"] <= REPLAY_TOLERANCE
              and not worst["structural"]
              and all(d["match"] for d in digest_report) and view["digests_match"],
              "max_rel_deviation": worst["max"], "worst_series": worst["structural"] or worst["path"],
              "digests": digest_report}
    report["selection"] = replay_selection(record, registry)
    return report


def _max_rel_deviation(record, stored, fresh) -> dict:
    """The largest relative deviation between stored and re-derived series,
    and which named series showed it. Nulls must stay nulls: a changed
    length, a null that moved, or a series or stack that appeared or
    vanished is recorded as ``structural`` (the first such path), which no
    tolerance absorbs."""
    worst = {"max": 0.0, "path": "", "structural": ""}

    def compare(path: str, a, b):
        if isinstance(a, list):
            if len(a) != len(b):
                _mark(f"{path} (length {len(a)} vs {len(b)})")
                return
            for i, (x, y) in enumerate(zip(a, b)):
                compare(f"{path}[{i}]", x, y)
            return
        if a is None or b is None:
            if a is not b and not (a is None and b is None):
                _mark(f"{path} (declined sample changed)")
            return
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            scale = max(abs(a), abs(b), 1e-300)
            rel = abs(a - b) / scale
            if rel > worst["max"]:
                _mark(path, rel)

    def compare_maps(path, a: Mapping, b: Mapping):
        for key in a.keys() | b.keys():
            if key not in a or key not in b:
                _mark(f"{path}.{key} (series {sorted(a.keys() | b.keys())} changed)")
            else:
                compare(f"{path}.{key}", a[key], b[key])

    def _mark(path: str, rel: float | None = None):
        if rel is None:
            worst["structural"] = worst["structural"] or path
        elif rel > worst["max"]:
            worst["max"] = rel
            worst["path"] = path

    stored_stacks = {s["label"]: s for s in stored["stacks"]}
    fresh_stacks = {s["label"]: s for s in fresh["stacks"]}
    for label, s_stored in stored_stacks.items():
        s_fresh = fresh_stacks.get(label)
        if s_fresh is None:
            _mark(f"stack {label} (missing from replay)")
            continue
        for field in ("altitude_km", "total_a_m_s2", "density_kg_m3", "eclipse"):
            compare(f"{label}.{field}", s_stored[field], s_fresh[field])
        m_stored = {m["model"]: m["a_m_s2"] for m in s_stored["models"]}
        m_fresh = {m["model"]: m["a_m_s2"] for m in s_fresh["models"]}
        compare_maps(f"{label}.models", m_stored, m_fresh)
    p_stored = {(p["reference"], p["other"]): p for p in stored["pairs"]}
    p_fresh = {(p["reference"], p["other"]): p for p in fresh["pairs"]}
    for key, q_stored in p_stored.items():
        q_fresh = p_fresh.get(key)
        if q_fresh is None:
            _mark(f"pair {key} (missing from replay)")
            continue
        for field in ("ric_dr_m", "ric_dv_m_s"):
            compare_maps(f"{key[0]}->{key[1]}.{field}", q_stored[field], q_fresh[field])
    return worst
