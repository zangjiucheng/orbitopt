"""Subsystem ports: typed contracts for power, thermal and communications models (E22-01).

A subsystem model is the unit of the E22 contract, mirroring the E20
force-model contract (:mod:`orbitopt.environment.contract`): given a
:class:`SubsystemContext` (orbit state, eclipse illumination, spacecraft
record, optional ground station) it returns a typed :class:`BudgetSample`,
and :meth:`SubsystemModel.simulate` folds a history of contexts into a
:class:`BudgetSeries`. Every registered model carries a fail-closed
:class:`SubsystemMetadata` disclosure -- fidelity, accuracy, reference, one
:class:`~orbitopt.data_provenance.DataSource` per baked-in number, its
required inputs from a closed vocabulary, and its assumptions spelled out --
so a budget can be audited without re-deriving any of it.

Standard library only. The Workbench panel and any planner consume these
types; nothing here imports Qt.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Mapping, Protocol, runtime_checkable

from orbitopt.data_provenance import PROVENANCES, DataSource
from orbitopt.environment.spacecraft import SpacecraftProperties
from orbitopt.model_fidelity import FIDELITIES

#: The subsystem kinds a port may serve; the epic composes these three.
KINDS = ("power", "thermal", "communications")

#: Inputs a model may declare beyond the orbit state; the registry refuses a
#: context that cannot supply one, so the vocabulary is closed on purpose.
REQUIRED_INPUT_VOCABULARY = ("spacecraft", "ground_station")

SERIES_SCHEMA_VERSION = "subsystem-budget-series-1.0"


class SubsystemContractError(ValueError):
    """A subsystem port, metadata record, context or series failed validation."""


def _vec3(value, name: str) -> tuple[float, float, float]:
    try:
        vec = tuple(float(c) for c in value)
    except (TypeError, ValueError):
        raise SubsystemContractError(f"{name}={value!r} is not a 3-component vector") from None
    if len(vec) != 3 or not all(math.isfinite(c) for c in vec):
        raise SubsystemContractError(f"{name}={value!r} must have 3 finite components")
    return vec


@dataclass(frozen=True)
class SubsystemMetadata:
    """The disclosure record every registered subsystem model must carry.

    Every field is mandatory without physical default (fail-closed, as in
    :class:`~orbitopt.environment.contract.ForceModelMetadata`): a model that
    omits its reference, provenance or assumptions does not register.
    ``assumptions`` is non-empty because a budget whose simplifications are
    unstated cannot be audited -- that is the E22-01 acceptance point.
    """

    model_id: str
    kind: str
    fidelity: str
    accuracy: str
    reference: str
    provenance: tuple[DataSource, ...]
    assumptions: tuple[str, ...]
    required_inputs: tuple[str, ...] = ()
    summary: str = ""

    def __post_init__(self):
        if not isinstance(self.model_id, str) or not self.model_id or self.model_id != self.model_id.strip():
            raise SubsystemContractError(f"model_id {self.model_id!r} is blank")
        if self.kind not in KINDS:
            raise SubsystemContractError(f"{self.model_id}: kind {self.kind!r} not in {KINDS}")
        if self.fidelity not in FIDELITIES:
            raise SubsystemContractError(f"{self.model_id}: fidelity {self.fidelity!r} not on the ladder {FIDELITIES}")
        for name in ("accuracy", "reference"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise SubsystemContractError(f"{self.model_id}: {name} is required and must be non-blank")
        prov = tuple(self.provenance)
        if not prov:
            raise SubsystemContractError(f"{self.model_id}: provenance is required")
        for source in prov:
            if not isinstance(source, DataSource) or source.provenance not in PROVENANCES:
                raise SubsystemContractError(f"{self.model_id}: bad provenance record {source!r}")
        assumptions = tuple(str(a) for a in self.assumptions)
        if not assumptions or not all(a.strip() for a in assumptions):
            raise SubsystemContractError(f"{self.model_id}: assumptions must be a non-empty list of statements")
        inputs = tuple(self.required_inputs)
        for name in inputs:
            if name not in REQUIRED_INPUT_VOCABULARY:
                raise SubsystemContractError(f"{self.model_id}: required input {name!r} not in "
                                             f"{REQUIRED_INPUT_VOCABULARY}")
        object.__setattr__(self, "provenance", prov)
        object.__setattr__(self, "assumptions", assumptions)
        object.__setattr__(self, "required_inputs", tuple(dict.fromkeys(inputs)))

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "kind": self.kind, "fidelity": self.fidelity,
                "accuracy": self.accuracy, "reference": self.reference,
                "provenance": [p.to_dict() for p in self.provenance],
                "assumptions": list(self.assumptions),
                "required_inputs": list(self.required_inputs), "summary": self.summary}


@dataclass(frozen=True)
class SubsystemContext:
    """One evaluation point: state ``(r, v)`` in an inertial frame at epoch
    ``t_mjd2000`` (``t_s`` seconds after the history's first sample), the
    eclipse illumination fraction from E20, the sun direction, and the
    optional spacecraft / ground-station records. SI throughout; ``r`` and
    ``v`` in metres and m/s. ``ground_station_m`` is Earth-fixed: it is the
    station's inertial position at ``t_s = 0``, and turns about +z after that."""

    frame: str = "GCRS"
    r_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    v_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    t_mjd2000: float = 0.0
    t_s: float = 0.0
    illumination_fraction: float = 1.0
    sun_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    spacecraft: SpacecraftProperties | None = None
    ground_station_m: tuple[float, float, float] | None = None

    def __post_init__(self):
        if not self.frame or self.frame != self.frame.strip():
            raise SubsystemContractError(f"context frame {self.frame!r} is blank")
        object.__setattr__(self, "r_m", _vec3(self.r_m, "r_m"))
        object.__setattr__(self, "v_m_s", _vec3(self.v_m_s, "v_m_s"))
        if self.ground_station_m is not None:
            object.__setattr__(self, "ground_station_m", _vec3(self.ground_station_m, "ground_station_m"))
        sun = _vec3(self.sun_direction, "sun_direction")
        norm = math.sqrt(sum(c * c for c in sun))
        if norm <= 0.0:
            raise SubsystemContractError("context sun_direction must be non-zero")
        object.__setattr__(self, "sun_direction", tuple(c / norm for c in sun))
        for name in ("t_mjd2000", "t_s", "illumination_fraction"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise SubsystemContractError(f"context {name} must be finite")
            object.__setattr__(self, name, value)
        if not 0.0 <= self.illumination_fraction <= 1.0:
            raise SubsystemContractError(
                f"context illumination_fraction={self.illumination_fraction} must be in [0, 1]")

    def to_dict(self) -> dict:
        return {"frame": self.frame, "r_m": list(self.r_m), "v_m_s": list(self.v_m_s),
                "t_mjd2000": self.t_mjd2000, "t_s": self.t_s,
                "illumination_fraction": self.illumination_fraction,
                "sun_direction": list(self.sun_direction),
                "spacecraft": None if self.spacecraft is None else self.spacecraft.to_dict(),
                "ground_station_m": None if self.ground_station_m is None else list(self.ground_station_m)}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "SubsystemContext":
        sc = doc.get("spacecraft")
        gs = doc.get("ground_station_m")
        return cls(frame=str(doc["frame"]), r_m=tuple(doc["r_m"]), v_m_s=tuple(doc["v_m_s"]),
                   t_mjd2000=doc["t_mjd2000"], t_s=doc.get("t_s", 0.0),
                   illumination_fraction=doc.get("illumination_fraction", 1.0),
                   sun_direction=tuple(doc.get("sun_direction", (1.0, 0.0, 0.0))),
                   spacecraft=None if sc is None else SpacecraftProperties.from_dict(dict(sc)),
                   ground_station_m=None if gs is None else tuple(gs))


@dataclass(frozen=True)
class BudgetSample:
    """One model's instantaneous budget at one context: named channels with
    finite values. Units live on the :class:`BudgetSeries` channel header,
    not here, so a sample cannot claim a unit its series disowns."""

    t_s: float
    t_mjd2000: float
    values: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        values = {str(k): float(v) for k, v in self.values.items()}
        if not values:
            raise SubsystemContractError("BudgetSample needs at least one channel value")
        if not all(math.isfinite(v) for v in values.values()):
            raise SubsystemContractError(f"BudgetSample values must be finite, got {values}")
        if not math.isfinite(self.t_s) or not math.isfinite(self.t_mjd2000):
            raise SubsystemContractError("BudgetSample times must be finite")
        object.__setattr__(self, "values", values)

    def to_dict(self) -> dict:
        return {"t_s": self.t_s, "t_mjd2000": self.t_mjd2000, "values": dict(self.values)}


@dataclass(frozen=True)
class Channel:
    """One named, unit-carrying time series within a :class:`BudgetSeries`."""

    name: str
    unit: str
    values: tuple[float, ...] = ()

    def __post_init__(self):
        if not self.name or not self.unit:
            raise SubsystemContractError("Channel needs a name and a unit")
        values = tuple(float(v) for v in self.values)
        if not all(math.isfinite(v) for v in values):
            raise SubsystemContractError(f"channel {self.name!r} contains a non-finite value")
        object.__setattr__(self, "values", values)

    def stats(self) -> tuple[float, float, float]:
        """``(min, max, mean)``; raises on an empty channel."""
        if not self.values:
            raise SubsystemContractError(f"channel {self.name!r} is empty")
        return (min(self.values), max(self.values), sum(self.values) / len(self.values))

    def to_dict(self) -> dict:
        return {"name": self.name, "unit": self.unit, "values": list(self.values)}


@dataclass(frozen=True)
class BudgetSeries:
    """A model's typed time-series budget over a history of contexts:
    shared ``t_s`` / ``t_mjd2000`` axes and one :class:`Channel` per
    quantity, all the same length, times non-decreasing."""

    model_id: str
    consumer_id: str
    t_s: tuple[float, ...] = ()
    t_mjd2000: tuple[float, ...] = ()
    channels: tuple[Channel, ...] = ()

    def __post_init__(self):
        if not self.model_id or not self.consumer_id:
            raise SubsystemContractError("BudgetSeries needs a model_id and a consumer_id")
        t_s, t_mjd = tuple(float(x) for x in self.t_s), tuple(float(x) for x in self.t_mjd2000)
        if not t_s or len(t_s) != len(t_mjd):
            raise SubsystemContractError("BudgetSeries needs equal, non-empty time axes")
        if any(not math.isfinite(x) for x in (*t_s, *t_mjd)) or any(b < a for a, b in zip(t_s, t_s[1:])):
            raise SubsystemContractError("BudgetSeries t_s must be finite and non-decreasing")
        channels = tuple(self.channels)
        names = [c.name for c in channels]
        if not channels or len(set(names)) != len(names):
            raise SubsystemContractError("BudgetSeries needs unique, non-empty channel names")
        for channel in channels:
            if len(channel.values) != len(t_s):
                raise SubsystemContractError(
                    f"channel {channel.name!r} has {len(channel.values)} values for {len(t_s)} samples")
        object.__setattr__(self, "t_s", t_s)
        object.__setattr__(self, "t_mjd2000", t_mjd)
        object.__setattr__(self, "channels", channels)

    def channel(self, name: str) -> Channel:
        for channel in self.channels:
            if channel.name == name:
                return channel
        raise SubsystemContractError(f"{self.model_id}: no channel {name!r} (have {[c.name for c in self.channels]})")

    def stats(self, name: str) -> tuple[float, float, float]:
        return self.channel(name).stats()

    def summary_rows(self) -> list[dict]:
        """One ``{channel, unit, min, max, mean}`` row per channel, for tables."""
        rows = []
        for channel in self.channels:
            lo, hi, mean = channel.stats()
            rows.append({"channel": channel.name, "unit": channel.unit,
                         "min": lo, "max": hi, "mean": mean})
        return rows

    def to_dict(self) -> dict:
        return {"schema_version": SERIES_SCHEMA_VERSION, "model_id": self.model_id,
                "consumer_id": self.consumer_id, "t_s": list(self.t_s),
                "t_mjd2000": list(self.t_mjd2000),
                "channels": [c.to_dict() for c in self.channels]}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "BudgetSeries":
        if doc.get("schema_version") != SERIES_SCHEMA_VERSION:
            raise SubsystemContractError(f"unsupported BudgetSeries schema {doc.get('schema_version')!r}")
        return cls(model_id=str(doc["model_id"]), consumer_id=str(doc["consumer_id"]),
                   t_s=tuple(doc["t_s"]), t_mjd2000=tuple(doc["t_mjd2000"]),
                   channels=tuple(Channel(**c) for c in doc["channels"]))

    def digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def assemble_series(model_id: str, consumer_id: str, contexts, rows, specs) -> BudgetSeries:
    """Build a :class:`BudgetSeries` from per-context value dicts ``rows``
    and ``(name, unit)`` ``specs`` in channel order. The one construction
    path reference models use, so length/unit discipline lives here."""
    contexts = list(contexts)
    rows = list(rows)
    if len(rows) != len(contexts):
        raise SubsystemContractError(f"{model_id}: {len(rows)} value rows for {len(contexts)} contexts")
    channels = tuple(Channel(name, unit, tuple(row[name] for row in rows)) for name, unit in specs)
    return BudgetSeries(model_id=model_id, consumer_id=consumer_id,
                        t_s=tuple(c.t_s for c in contexts),
                        t_mjd2000=tuple(c.t_mjd2000 for c in contexts), channels=channels)


@runtime_checkable
class SubsystemModel(Protocol):
    """Structural contract every subsystem model implements (see module docstring)."""

    model_id: str
    metadata: SubsystemMetadata

    def evaluate(self, context: SubsystemContext) -> BudgetSample: ...

    def simulate(self, contexts, *, consumer_id: str) -> BudgetSeries: ...

    def parameters(self) -> Mapping: ...

    def with_parameters(self, theta: Mapping) -> "SubsystemModel": ...


class SubsystemRegistry:
    """The subsystem-model catalogue: registration is fail-closed and
    evaluation checks declared required inputs before calling the model."""

    def __init__(self, models=()):
        self._models: dict[str, SubsystemModel] = {}
        for model in models:
            self.register(model)

    def register(self, model: SubsystemModel) -> SubsystemModel:
        metadata = getattr(model, "metadata", None)
        if not isinstance(metadata, SubsystemMetadata):
            raise SubsystemContractError(f"{getattr(model, 'model_id', model)!r}: metadata must be SubsystemMetadata")
        if metadata.model_id != getattr(model, "model_id", None):
            raise SubsystemContractError(f"model_id {model.model_id!r} disagrees with metadata {metadata.model_id!r}")
        if metadata.model_id in self._models:
            raise SubsystemContractError(f"subsystem model {metadata.model_id!r} is already registered")
        self._models[metadata.model_id] = model
        return model

    def get(self, model_id: str) -> SubsystemModel:
        try:
            return self._models[model_id]
        except KeyError:
            raise SubsystemContractError(
                f"unknown subsystem model {model_id!r}; registered: {sorted(self._models)}") from None

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._models))

    def metadata(self, model_id: str) -> SubsystemMetadata:
        return self.get(model_id).metadata

    def __contains__(self, model_id: object) -> bool:
        return model_id in self._models

    def __len__(self) -> int:
        return len(self._models)

    def _check_inputs(self, model: SubsystemModel, context: SubsystemContext) -> None:
        required = set(model.metadata.required_inputs)
        if "spacecraft" in required and context.spacecraft is None:
            raise SubsystemContractError(
                f"{model.model_id}: context carries no spacecraft; the model requires 'spacecraft'")
        if "ground_station" in required and context.ground_station_m is None:
            raise SubsystemContractError(
                f"{model.model_id}: context carries no ground_station_m; the model requires 'ground_station'")

    def evaluate(self, model_id: str, context: SubsystemContext) -> BudgetSample:
        model = self.get(model_id)
        self._check_inputs(model, context)
        return model.evaluate(context)

    def simulate(self, model_id: str, contexts, *, consumer_id: str) -> BudgetSeries:
        model = self.get(model_id)
        contexts = list(contexts)
        for context in contexts:
            self._check_inputs(model, context)
        return model.simulate(contexts, consumer_id=consumer_id)
