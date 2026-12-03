"""The composable force-model stack: order, toggles, strict-JSON config (E20-01).

A :class:`ForceModelStack` is the object a propagator would consume: an
ordered selection of registered models plus one enabled flag per slot,
whose total acceleration is the sum over enabled members at a sample the
stack has vetted (frame contract first, validity per member next, required
inputs before any physics). Nothing below is a propagator: the stack knows
no integration, only the ForceModel protocol -- which is exactly why the
registry's acceptance criterion holds, plug/toggle/swap happens in the
stack's configuration, never in propagator internals.

The stack *is* its configuration: ``to_json`` emits the strict-JSON
document below (schema ``orbitopt/schemas/force-stack-1.0.json``),
``from_json`` parses it against that schema and revalidates everything the
schema cannot express (ids known to the target registry, frame agreement,
model parameters), and the round-trip is value-preserving -- a frozen
stack, a serialized stack and a re-parsed one agree by ``canonical_digest``.

Frame discipline: all members state their accelerations in ONE frame (the
stack's), and ``acceleration(sample)`` refuses a sample in any other frame.
Summing accelerations across frames would be silently wrong, so the
contract makes it loudly wrong instead.

Validity discipline: every enabled member checks the sample against its
own :class:`~orbitopt.environment.validity.ValidityDomain` before being
evaluated; ``on_breach="error"`` raises :class:`ValidityViolationError`,
``"warn"`` emits a UserWarning and proceeds. A disabled member is not
checked at all -- toggling it off must not leave a dead model's envelope
rejecting live samples.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any, Iterable, Mapping

import jsonschema

from .contract import EnvironmentSample, check_supports_partials
from .errors import (ConfigSerializationError, ContractRegistrationError,
                     FrameContractError, SpacecraftContractError, SpaceEnvironmentError)
from .frames import require_inertial_frame
from .registry import ForceModelRegistry
from .validity import check_domain, enforce_findings

STACK_SCHEMA_FILE = "force-stack-1.0.json"
STACK_SCHEMA_VERSION = "force-stack-1.0"


@lru_cache(maxsize=None)
def _schema() -> dict:
    traversable = resources.files("orbitopt").joinpath("schemas", STACK_SCHEMA_FILE)
    try:
        text = traversable.read_text(encoding="utf-8")
    except FileNotFoundError as exc:  # pragma: no cover -- packaging bug
        raise ConfigSerializationError(f"No packaged schema orbitopt/schemas/{STACK_SCHEMA_FILE}") from exc
    return json.loads(text)


@dataclass(frozen=True)
class _Member:
    """One stack slot: a model instance and its enabled flag. Entries in a
    serialized stack, members in a built one."""

    model: Any
    enabled: bool


def _parse_numbered(text: str) -> float:
    raise ConfigSerializationError("strict JSON: NaN/Infinity literals are not valid JSON")


class ForceModelStack:
    """An ordered, toggled selection of registered force models."""

    def __init__(self, registry: ForceModelRegistry, frame: str, members: Iterable[_Member] = ()):
        members = tuple(members)
        frame = require_inertial_frame(frame, "stack frame")
        for member in members:
            meta = member.model.metadata
            if meta.frame != frame:
                raise FrameContractError(
                    f"stack frame is {frame!r} but model {member.model.model_id!r} is stated in "
                    f"{meta.frame!r}; convert via orbitopt.flightlab.frames or don't mix them")
            check_supports_partials(member.model)
        seen: set[str] = set()
        for member in members:
            model_id = member.model.model_id
            if model_id in seen:
                raise ContractRegistrationError(
                    f"model {model_id!r} appears twice in one stack; a duplicate would double-count "
                    "its acceleration -- use one slot with the right parameters")
            seen.add(model_id)
        self._registry = registry
        self.frame = frame
        self._members = members

    # -- construction ------------------------------------------------------
    @classmethod
    def build(cls, registry: ForceModelRegistry, frame: str, specs: Iterable) -> "ForceModelStack":
        """Assemble from specs: bare model ids, or documents
        ``{"model": id, "enabled": bool?, "parameters": {...}?}`` (defaults:
        enabled, no overrides). Parameters are applied through
        ``with_parameters`` on the registered model, so building a stack is
        pure configuration."""
        members = []
        for spec in specs:
            doc = {"model": spec} if isinstance(spec, str) else dict(spec)
            if "model" not in doc:
                raise ConfigSerializationError(f"stack entry {doc!r} has no 'model' key")
            model = registry.get(str(doc["model"]))
            params = doc.get("parameters")
            if params:
                model = model.with_parameters(dict(params))
            members.append(_Member(model, bool(doc.get("enabled", True))))
        return cls(registry, frame, members)

    # -- inspection --------------------------------------------------------
    def model_ids(self) -> tuple[str, ...]:
        return tuple(m.model.model_id for m in self._members)

    def enabled_ids(self) -> tuple[str, ...]:
        return tuple(m.model.model_id for m in self._members if m.enabled)

    def is_enabled(self, model_id: str) -> bool:
        for member in self._members:
            if member.model.model_id == model_id:
                return member.enabled
        raise ContractRegistrationError(f"model {model_id!r} is not a member of this stack")

    def with_enabled(self, model_id: str, enabled: bool) -> "ForceModelStack":
        """A copy with one member's toggle changed -- the toggle operation
        an experiment loops over, without mutating the original."""
        if all(m.model.model_id != model_id for m in self._members):
            raise ContractRegistrationError(f"model {model_id!r} is not a member of this stack")
        members = tuple(_Member(m.model, enabled) if m.model.model_id == model_id else m
                        for m in self._members)
        return ForceModelStack(self._registry, self.frame, members)

    def required_inputs(self) -> tuple[str, ...]:
        """Union of the enabled members' required inputs -- what a sample
        must carry for this stack to evaluate at all."""
        return tuple(sorted({name for m in self._members if m.enabled
                             for name in m.model.metadata.required_inputs}))

    # -- evaluation --------------------------------------------------------
    def acceleration(self, sample: EnvironmentSample) -> tuple[float, float, float]:
        """Sum of enabled members' accelerations at ``sample``, each member
        validity-checked against its own domain first. Frame mismatch and
        missing required inputs raise before any model runs (fail-closed:
        no silently-ignored model)."""
        if sample.frame != self.frame:
            raise FrameContractError(
                f"stack frame is {self.frame!r}, sample frame is {sample.frame!r}; convert first via "
                "orbitopt.flightlab.frames")
        needed = self.required_inputs()
        if "spacecraft" in needed and sample.spacecraft is None:
            raise SpacecraftContractError(
                f"this stack's enabled models require a spacecraft record (needs {needed}); "
                "pass EnvironmentSample(spacecraft=SpacecraftProperties(...))")
        if "space_weather" in needed and sample.space_weather is None:
            raise SpaceEnvironmentError(
                f"this stack's enabled models require a space-weather record (needs {needed}); "
                "pass EnvironmentSample(space_weather=SpaceWeatherIndices(...))")
        total = [0.0, 0.0, 0.0]
        for member in self._members:
            if not member.enabled:
                continue
            findings = check_domain(member.model.metadata.validity, member.model.model_id,
                                    altitude_m=self._altitude_m(sample), epoch_mjd2000=sample.t_mjd2000)
            enforce_findings(findings)
            accel = member.model.acceleration(sample)
            total = [total[i] + float(accel[i]) for i in range(3)]
        for component in total:
            if not math.isfinite(component):
                raise ContractRegistrationError(f"stack acceleration diverged to {total!r}")
        return tuple(total)

    def partials(self, sample: EnvironmentSample):
        """Summed (J_r, J_v) of the enabled members; raises
        :class:`ContractRegistrationError` naming the first member without
        analytical partials -- the propagator then decides its own fallback
        instead of receiving a silently partial answer."""
        lacking = [m.model.model_id for m in self._members
                   if m.enabled and not m.model.metadata.supports_partials]
        if lacking:
            raise ContractRegistrationError(
                f"stack partials unavailable: enabled models {lacking} declare no analytical "
                "partials (the propagator must fall back to its own scheme)")
        j_r = [[0.0] * 3 for _ in range(3)]
        j_v = [[0.0] * 3 for _ in range(3)]
        for member in self._members:
            if not member.enabled:
                continue
            pr, pv = member.model.partials(sample)
            for i in range(3):
                for j in range(3):
                    j_r[i][j] += float(pr[i][j])
                    j_v[i][j] += float(pv[i][j])
        return tuple(tuple(row) for row in j_r), tuple(tuple(row) for row in j_v)

    # -- configuration round-trip -------------------------------------------
    def to_dict(self) -> dict:
        return {"schema_version": STACK_SCHEMA_VERSION, "kind": "force-model-stack",
                "frame": self.frame,
                "entries": [{"model": m.model.model_id, "enabled": m.enabled,
                             "parameters": _json_safe(m.model.parameters())}
                            for m in self._members]}

    def to_json(self, indent: int | None = None) -> str:
        payload = self.to_dict()
        if indent is None:
            return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
                              ensure_ascii=True)
        return json.dumps(payload, sort_keys=True, indent=indent, allow_nan=False)

    @classmethod
    def from_dict(cls, registry: ForceModelRegistry, doc: Mapping) -> "ForceModelStack":
        """Parse a stack document: strict JSON Schema validation first, then
        the rules the schema cannot express (frame agreement is enforced by
        the constructor; ids must exist in ``registry``; parameters must be
        acceptable to the model)."""
        if not isinstance(doc, Mapping):
            raise ConfigSerializationError(
                f"stack document must be a mapping, got {type(doc).__name__}")
        version = doc.get("schema_version")
        if version != STACK_SCHEMA_VERSION:
            raise ConfigSerializationError(
                f"no force-stack schema for version {version!r} (this orbitopt implements "
                f"{STACK_SCHEMA_VERSION!r}; see orbitopt/schemas/{STACK_SCHEMA_FILE})")
        try:
            jsonschema.validate(instance=dict(doc), schema=_schema())
        except jsonschema.ValidationError as exc:
            raise ConfigSerializationError(f"stack document violates {STACK_SCHEMA_FILE}: "
                                           f"{exc.message}") from exc
        return cls.build(registry, str(doc["frame"]), doc["entries"])

    @classmethod
    def from_json(cls, registry: ForceModelRegistry, text: str) -> "ForceModelStack":
        """Parse text written by :meth:`to_json` -- strictly: NaN/Infinity
        literals are rejected, not accepted as floats."""
        try:
            doc = json.loads(text, parse_constant=_parse_numbered)
        except ConfigSerializationError:
            raise
        except json.JSONDecodeError as exc:
            raise ConfigSerializationError(f"stack config is not valid JSON: {exc}") from exc
        return cls.from_dict(registry, doc)

    def canonical_digest(self) -> str:
        """SHA-256 of the canonical strict-JSON config: two stacks that
        mean the same thing agree by digest."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def __len__(self) -> int:
        return len(self._members)

    @staticmethod
    def _altitude_m(sample: EnvironmentSample) -> float:
        from .constants import EARTH_EQUATORIAL_RADIUS_M
        return math.sqrt(sum(c * c for c in sample.r_m)) - EARTH_EQUATORIAL_RADIUS_M


def _json_safe(parameters: Mapping) -> dict:
    """Model parameters as pure JSON types: tuples become lists, ints
    become floats, nothing else survives -- a model theta that cannot be
    expressed this way is not a configuration."""
    out = {}
    for key, value in parameters.items():
        if isinstance(value, bool) or value is None or isinstance(value, str):
            out[key] = value
        elif isinstance(value, (int, float)):
            out[key] = float(value)
        elif isinstance(value, (tuple, list)):
            out[key] = [_json_number(c, key) for c in value]
        else:
            raise ConfigSerializationError(
                f"parameter {key!r} of type {type(value).__name__} is not JSON-serializable")
    return out


def _json_number(component, key: str) -> float:
    if isinstance(component, bool) or not isinstance(component, (int, float)):
        raise ConfigSerializationError(f"parameter {key!r} is not a JSON array of numbers")
    return float(component)
