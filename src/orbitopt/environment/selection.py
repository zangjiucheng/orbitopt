"""Model selection: the registry seen from the choosing side (E20-13).

The registry (:mod:`.registry`) answers "what is registered"; this module
answers "which of them applies here, what does each one cost, and what are
its limits" -- the disclosure a Workbench page or a planner needs *before*
it puts a model into a propagation stack:

* **applicability** for a :class:`SelectionContext` (frame, altitude,
  epoch, inputs the run will provide, partials demand): frame contract,
  required inputs, partials, validity domain and a trial evaluation, each
  refusal named in plain words;
* **provenance**: the model's full ``metadata`` disclosure -- reference,
  accuracy sentence, fidelity, and one ``DataSource`` record per baked-in
  number -- copied into the report, so a selection can be audited without
  a second registry call;
* **cost**: an in-process microbenchmark (µs/eval on the context's
  representative sample, plus the measured median bucketed into the same
  cost-class vocabulary the agent tool contracts use: ``trivial`` …
  ``expensive``). The number is *measured on this machine*, not declared;
  the report says so, and the digest excludes the whole measurement --
  microseconds and class -- so two runs of the same registry agree even
  when a model times on either side of a class boundary;
* **limits**: the validity domain (altitude and epoch bands, breach
  policy, note) and the declared input requirements -- what the model
  refuses to be used for.

Standard library only, mirroring the E20-01 contract's dependency floor.
:func:`selection_report` never raises for an out-of-regime or inapplicable
model -- refusal is data. It raises only for an unknown model id or a
malformed context.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from .constants import EARTH_EQUATORIAL_RADIUS_M, MU_EARTH_M3_S2
from .contract import EnvironmentSample, REQUIRED_INPUT_VOCABULARY
from .errors import SpaceEnvironmentError
from .frames import require_inertial_frame
from .registry import ForceModelRegistry
from .spacecraft import SpacecraftProperties
from .spaceweather import WEATHER_REFERENCE
from .validity import check_domain

SELECTION_SCHEMA_VERSION = "model-selection-1.0"

#: Same cost-class vocabulary as the agent tool contracts
#: (:mod:`orbitopt.agent.tools.spec`), so "cost" means one thing across the
#: product; here the class is *measured*, not declared.
COST_CLASSES = ("trivial", "cheap", "moderate", "expensive")
COST_CLASS_UPPER_US = {"trivial": 10.0, "cheap": 100.0, "moderate": 1000.0}

#: Repeated timings per model: enough to take a stable median, small enough
#: that a whole default registry costs well under a second.
COST_REPEATS = 5
COST_WARMUP = 2

#: The spacecraft a cost probe flies when the caller does not care which:
#: a 1000 kg / 10 m² cannonball, the regime the LEO-oriented catalogue
#: targets. Fixed so measured costs are comparable across machines' runs.
COST_PROBE_SPACECRAFT = SpacecraftProperties(mass_kg=1000.0, reference_area_m2=10.0,
                                             drag_cd=2.2, radiation_cr=1.5)


@dataclass(frozen=True)
class SelectionContext:
    """The job a model is being chosen for: an inertial frame, a circular
    orbit altitude, an epoch (MJD2000), the optional inputs the run will
    provide and whether it demands analytical partials. Altitude and epoch
    are where the validity domain is probed; the frame and ``provides``
    mirror :meth:`ForceModelRegistry.suitable_for`."""

    frame: str = "GCRS"
    altitude_km: float = 400.0
    epoch_mjd2000: float = 0.0
    provides: tuple[str, ...] = ("spacecraft",)
    needs_partials: bool = False

    def __post_init__(self):
        require_inertial_frame(self.frame, "selection context frame")
        for name in ("altitude_km", "epoch_mjd2000"):
            value = getattr(self, name)
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise SpaceEnvironmentError(f"selection context {name}={value!r} is not a number") from None
            if not math.isfinite(value):
                raise SpaceEnvironmentError(f"selection context {name}={value!r} is not finite")
            object.__setattr__(self, name, value)
        if self.altitude_km <= 0.0:
            raise SpaceEnvironmentError(f"selection context altitude_km={self.altitude_km} must be positive")
        provides = tuple(sorted(str(p) for p in self.provides))
        unknown = [p for p in provides if p not in REQUIRED_INPUT_VOCABULARY]
        if unknown:
            raise SpaceEnvironmentError(f"selection context provides {unknown} outside the input "
                                        f"vocabulary {list(REQUIRED_INPUT_VOCABULARY)}")
        object.__setattr__(self, "provides", provides)
        object.__setattr__(self, "needs_partials", bool(self.needs_partials))

    def to_dict(self) -> dict:
        return {"frame": self.frame, "altitude_km": self.altitude_km,
                "epoch_mjd2000": self.epoch_mjd2000, "provides": list(self.provides),
                "needs_partials": self.needs_partials}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "SelectionContext":
        return cls(frame=str(doc["frame"]), altitude_km=doc["altitude_km"],
                   epoch_mjd2000=doc["epoch_mjd2000"], provides=tuple(doc.get("provides", ())),
                   needs_partials=bool(doc.get("needs_partials", False)))

    def sample(self, spacecraft: SpacecraftProperties | None = None) -> EnvironmentSample:
        """The representative evaluation: circular equatorial prograde at
        ``altitude_km`` on the +x axis, epoch ``epoch_mjd2000`` -- enough
        geometry for every built-in model and the adapters to evaluate
        without favouring one of them. A context that provides space
        weather carries the reference activity record on the sample."""
        r = EARTH_EQUATORIAL_RADIUS_M + self.altitude_km * 1e3
        v = math.sqrt(MU_EARTH_M3_S2 / r)
        return EnvironmentSample(frame=self.frame, r_m=(r, 0.0, 0.0), v_m_s=(0.0, v, 0.0),
                                 t_mjd2000=self.epoch_mjd2000,
                                 spacecraft=spacecraft if spacecraft is not None
                                 else COST_PROBE_SPACECRAFT,
                                 space_weather=WEATHER_REFERENCE if "space_weather" in self.provides
                                 else None)


def cost_class(us_per_eval: float) -> str:
    """The declared-vocabulary class a measured cost falls into."""
    for name, upper in (("trivial", COST_CLASS_UPPER_US["trivial"]),
                        ("cheap", COST_CLASS_UPPER_US["cheap"]),
                        ("moderate", COST_CLASS_UPPER_US["moderate"])):
        if us_per_eval < upper:
            return name
    return "expensive"


#: A single evaluation slower than this is timed once and reported as-is:
#: repeating it five times would stall a UI refresh for no extra insight.
COST_SINGLE_EVAL_S = 0.02


def measure_model_cost(model, sample: EnvironmentSample) -> dict:
    """Time ``model.acceleration`` on one sample: ``COST_REPEATS`` timed
    calls after ``COST_WARMUP``, median microseconds -- or a single timed
    call when the first evaluation already exceeds
    :data:`COST_SINGLE_EVAL_S`, so one heavy model cannot stall a refresh.
    A model that refuses the probe reports why instead of a number."""
    try:
        for _ in range(COST_WARMUP):
            model.acceleration(sample)
        timings = []
        for _ in range(COST_REPEATS):
            start = time.perf_counter()
            model.acceleration(sample)
            elapsed = time.perf_counter() - start
            timings.append(elapsed)
            if elapsed > COST_SINGLE_EVAL_S:
                break
    except Exception as exc:                      # refusal is data, like the report rows
        return {"us_per_eval": None, "cost_class": None, "repeats": 0,
                "note": f"unmeasurable: {type(exc).__name__}: {exc}"}
    medians = sorted(timings)
    median_us = medians[len(medians) // 2] * 1e6
    note = ("median of timed evaluations on this machine" if len(timings) == COST_REPEATS
            else "single timed evaluation: one call already exceeded 20 ms")
    return {"us_per_eval": round(median_us, 3), "cost_class": cost_class(median_us),
            "repeats": len(timings), "note": note}


def _row(registry: ForceModelRegistry, model_id: str, context: SelectionContext,
         sample: EnvironmentSample, measure: bool) -> dict:
    model = registry.get(model_id)                   # fail closed on unknown ids
    meta = model.metadata
    reasons: list[str] = []
    warnings: list[str] = []
    if meta.frame != context.frame:
        reasons.append(f"frame: model evaluates {meta.frame}, context is {context.frame}")
    missing = sorted(set(meta.required_inputs) - set(context.provides))
    if missing:
        reasons.append(f"required input not provided: {missing}")
    if context.needs_partials and not meta.supports_partials:
        reasons.append("partials demanded: model declares supports_partials=False")
    altitude_m = context.altitude_km * 1e3
    findings = check_domain(meta.validity, model_id, altitude_m=altitude_m,
                            epoch_mjd2000=context.epoch_mjd2000)
    for finding in findings:
        line = finding.message
        (reasons if finding.severity == "error" else warnings).append(line)
    trial_error = None
    if not reasons:
        try:
            a = tuple(float(c) for c in model.acceleration(sample))
            if not all(math.isfinite(c) for c in a):
                trial_error = f"model returned a non-finite acceleration: {a}"
        except Exception as exc:
            trial_error = f"{type(exc).__name__}: {exc}"
        if trial_error:
            reasons.append(f"evaluation refused the context sample: {trial_error}")
    cost = measure_model_cost(model, sample) if measure \
        else {"us_per_eval": None, "cost_class": None, "repeats": 0, "note": "not measured"}
    return {"model_id": model_id, "applicable": not reasons,
            "reasons": reasons, "warnings": warnings,
            "frame": meta.frame, "fidelity": meta.fidelity, "accuracy": meta.accuracy,
            "reference": meta.reference, "summary": meta.summary,
            "provenance": [ds.to_dict() for ds in meta.provenance],
            "required_inputs": list(meta.required_inputs),
            "supports_partials": meta.supports_partials,
            "limits": meta.validity.to_dict(), "cost": cost}


def _selection_digest(rows: Sequence[Mapping]) -> str:
    """SHA-256 over the rows with the measured cost stripped: what replay
    compares across runs and machines is the applicability and the
    disclosures. The cost class is a bucket of this box's stopwatch, so a
    model timed at 9 us here and 11 us there must not change the digest."""
    stripped = [{k: v for k, v in row.items() if k not in ("summary", "cost")} for row in rows]
    payload = json.dumps(stripped, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def selection_report(registry: ForceModelRegistry, context: SelectionContext | None = None,
                     *, model_ids: Iterable[str] | None = None, measure: bool = True) -> dict:
    """The selection disclosure for a registry and context, JSON-ready.

    ``model_ids=None`` reports every registered model; pass the ids of a
    stack document's enabled entries to replay what *that* configuration
    selects. ``measure=False`` keeps the disclosures and the cost classes
    *None* -- the fast path for UI refresh and replay checks. Refusals are
    reported, never raised; only unknown ids and bad contexts raise."""
    context = context if context is not None else SelectionContext()
    ids = [str(m) for m in model_ids] if model_ids is not None else list(registry.ids())
    sample = context.sample()
    rows = [_row(registry, model_id, context, sample, measure) for model_id in ids]
    return {"schema_version": SELECTION_SCHEMA_VERSION, "kind": "force-model-selection",
            "context": context.to_dict(), "registry_digest": registry.canonical_digest(),
            "registry_count": len(registry), "models": rows,
            "selection_digest": _selection_digest(rows)}


def selection_report_json(report: Mapping, indent: int | None = None) -> str:
    """Strict canonical JSON of a :func:`selection_report` (no NaN/Infinity,
    sorted keys -- the same discipline the sealed records keep)."""
    if indent is None:
        return json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(report, sort_keys=True, indent=indent, allow_nan=False)


def limits_summary(limits: Mapping) -> str:
    """One human line for a validity domain: the bounds a picker reads
    before the tooltip."""
    def band(lo, hi, unit: str, scale: float = 1.0) -> str:
        lo = None if lo is None else lo / scale
        hi = None if hi is None else hi / scale
        if lo is None and hi is None:
            return f"{unit} open"
        if lo is None:
            return f"{unit} ≤ {hi:g}"
        if hi is None:
            return f"{unit} ≥ {lo:g}"
        return f"{unit} {lo:g}…{hi:g}"
    altitude = band(limits["min_altitude_m"], limits["max_altitude_m"], "alt km", 1e3)
    epoch = band(limits["min_epoch_mjd2000"], limits["max_epoch_mjd2000"], "epoch")
    return f"{altitude}; {epoch}; breach={limits['on_breach']}"
