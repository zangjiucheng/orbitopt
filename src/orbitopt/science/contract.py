"""The scientific experiment contract (E15-01): what a simulation model promises before it may be experimented on.

A ``SimulationModel`` names the model, its fidelity ladder, its inputs and
outputs with units, the expected cost of one evaluation and an independent
reference solution at fixed canonical inputs. The contract is the boundary:
an evaluation that violates it (wrong units, undeclared fidelity, outputs the
contract never promised) raises here rather than producing a record a later
campaign would trust.

Units reuse the optimization IR's grammar (``orbitopt.optimization.parse_unit``):
a declared unit must parse, and a given unit must carry the same dimensions.
Fidelity levels are free-form names validated against a pattern; the ladder is
ordered low to high, and only levels listed in ``checkable`` may be checked
against the reference. Structure is checked against
``schemas/scientific-model-1.0.json``; every cross-field rule lives in
``validate_contract`` so a Python-built model and a JSON document report the
same errors. Construction never validates; ``parse_model`` is the boundary for
untrusted dicts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from orbitopt.optimization import UnitError, canonical_digest, parse_unit, schema_errors

from .cost import CostEstimate
from .errors import ContractError, UnitMismatchError

MODEL_SCHEMA_VERSION = "1.0"
MODEL_SCHEMA = "scientific-model-1.0.json"
MODEL_SCHEMAS = {MODEL_SCHEMA_VERSION: MODEL_SCHEMA}
"""The model schema for each ``schemaVersion`` that still parses; ``to_dict`` writes the newest."""
MODEL_FORMAT = "orbitopt.science.model"

INPUT_KINDS = ("continuous", "integer")
"""What an input field may hold: a real value, or an integer count."""


def model_schema_for(document: Any) -> str:
    """The model schema a document's ``schemaVersion`` names, or the newest when it names no known version."""
    version = document.get("schemaVersion") if isinstance(document, Mapping) else None
    return MODEL_SCHEMAS.get(version, MODEL_SCHEMA)


@dataclass(frozen=True)
class IOField:
    """One input or output of a simulation model: a name, a unit, a numeric kind and optional bounds.

    ``lower``/``upper`` are expressed in the field's declared ``unit`` (the
    boundary sees them in SI). An ``integer`` field accepts a value within
    1e-9 of the nearest integer.
    """

    name: str
    unit: str = ""
    kind: str = "continuous"
    lower: float | None = None
    upper: float | None = None
    description: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "unit": self.unit, "kind": self.kind, "lower": self.lower, "upper": self.upper,
                "description": self.description}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "IOField":
        """One schema-valid field dict; no re-validation (the contract's schema pass covered it)."""
        return cls(name=data["name"], unit=data.get("unit", ""), kind=data["kind"], lower=data.get("lower"),
                   upper=data.get("upper"), description=data.get("description", ""))

    @property
    def si_scale(self) -> float:
        """The SI scale of this field's declared unit; the contract's schema pass parsed it."""
        return parse_unit(self.unit).scale


@dataclass(frozen=True)
class Tolerance:
    """A check passes on an output when ``|model - reference| <= absolute + relative * max(|reference|, 1)``."""

    absolute: float
    relative: float

    def bound(self, reference: float) -> float:
        return self.absolute + self.relative * (abs(reference) or 1.0)

    def to_dict(self) -> dict:
        return {"absolute": self.absolute, "relative": self.relative}


@dataclass(frozen=True)
class ReferenceSolution:
    """The answer a model contract promises, computed by a method independent of the model itself.

    ``inputs`` are the canonical inputs the values stand at (every contract
    input named, in the field's declared unit), ``values`` the expected values
    of a non-empty subset of the outputs in their declared units, ``method``
    what computed them and ``reproduce`` how to recompute them independently.
    """

    method: str
    inputs: Mapping[str, Mapping[str, Any]]
    values: Mapping[str, float]
    tolerance: Tolerance
    reproduce: str

    def to_dict(self) -> dict:
        return {"method": self.method, "inputs": {k: dict(v) for k, v in self.inputs.items()},
                "values": dict(self.values), "tolerance": self.tolerance.to_dict(), "reproduce": self.reproduce}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReferenceSolution":
        """One schema-valid reference dict."""
        return cls(method=data["method"], inputs={k: dict(v) for k, v in data["inputs"].items()},
                   values=dict(data["values"]),
                   tolerance=Tolerance(data["tolerance"]["absolute"], data["tolerance"]["relative"]),
                   reproduce=data["reproduce"])

    def digest(self) -> str:
        """``sha256:`` digest of the reference's content at the IR's 12 significant digits."""
        return "sha256:" + canonical_digest({"method": self.method, "inputs": dict(self.inputs),
                                             "values": dict(self.values), "tolerance": self.tolerance.to_dict()})


@dataclass(frozen=True)
class SimulationModel:
    """The contract of one scientific simulation model; the module docstring explains each field."""

    model_id: str
    title: str
    fidelities: tuple[str, ...]
    reference_fidelity: str
    checkable: tuple[str, ...]
    inputs: tuple[IOField, ...]
    outputs: tuple[IOField, ...]
    cost: CostEstimate
    reference: ReferenceSolution
    description: str = ""

    def to_dict(self) -> dict:
        return {"schemaVersion": MODEL_SCHEMA_VERSION, "format": MODEL_FORMAT, "model_id": self.model_id,
                "title": self.title, "description": self.description, "fidelities": list(self.fidelities),
                "reference_fidelity": self.reference_fidelity, "checkable": list(self.checkable),
                "inputs": [f.to_dict() for f in self.inputs], "outputs": [f.to_dict() for f in self.outputs],
                "cost": self.cost.to_dict(), "reference": self.reference.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SimulationModel":
        """Parse a schema-valid dict into a model; hand-built junk raises ``KeyError``/``TypeError``."""
        return cls(model_id=data["model_id"], title=data["title"], description=data.get("description", ""),
                   fidelities=tuple(data["fidelities"]), reference_fidelity=data["reference_fidelity"],
                   checkable=tuple(data["checkable"]),
                   inputs=tuple(IOField.from_dict(f) for f in data["inputs"]),
                   outputs=tuple(IOField.from_dict(f) for f in data["outputs"]),
                   cost=CostEstimate.from_dict(data["cost"]), reference=ReferenceSolution.from_dict(data["reference"]))

    @property
    def digest(self) -> str:
        """``sha256:`` digest of the whole contract at the IR's 12 significant digits."""
        return "sha256:" + canonical_digest(self.to_dict())

    def field(self, name: str) -> IOField:
        """The input or output named ``name``; ``KeyError`` when the contract has no such name."""
        for io in (*self.inputs, *self.outputs):
            if io.name == name:
                return io
        raise KeyError(f"{self.model_id} has no field {name!r}")

    def validate(self) -> list[str]:
        """Cross-field problems, one line each; empty when the contract holds together."""
        return validate_contract(self)


def validate_contract(model: SimulationModel) -> list[str]:
    """Every cross-field rule of one model, collected: units, names, ladder, bounds, reference coverage."""
    problems: list[str] = []
    for io in (*model.inputs, *model.outputs):
        try:
            parse_unit(io.unit)
        except (UnitError, TypeError) as exc:
            problems.append(f"{io.name}: unit {io.unit!r}: {exc}")
        if io.kind not in INPUT_KINDS:
            problems.append(f"{io.name}: kind {io.kind!r} is not one of {INPUT_KINDS}")
        if io.lower is not None and io.upper is not None and io.lower >= io.upper:
            problems.append(f"{io.name}: lower >= upper")
    names = [io.name for io in (*model.inputs, *model.outputs)]
    for dup in sorted({n for n in names if names.count(n) > 1}):
        problems.append(f"duplicate field name {dup!r}")
    if len(set(model.fidelities)) != len(model.fidelities):
        problems.append("fidelities must be distinct")
    for level in model.checkable:
        if level not in model.fidelities:
            problems.append(f"checkable level {level!r} is not on the fidelity ladder")
    ref = model.reference
    ins = {f.name for f in model.inputs}
    outs = {f.name for f in model.outputs}
    if missing := sorted(ins - set(ref.inputs)):
        problems.append(f"reference inputs omit {', '.join(missing)}")
    if extra := sorted(set(ref.inputs) - ins):
        problems.append(f"reference inputs name unknown inputs {', '.join(extra)}")
    if unknown := sorted(set(ref.values) - outs):
        problems.append(f"reference values name unknown outputs {', '.join(unknown)}")
    if not ref.values:
        problems.append("reference values are empty")
    for name in sorted(ref.inputs):
        if name not in ins:
            continue
        given = ref.inputs[name]
        if _dims_ok(model.field(name).unit, str(given.get("unit", "")), problems, f"reference input {name}"):
            value = given.get("value")
            if not (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)):
                problems.append(f"reference input {name} is not finite")
    for name in sorted(ref.values):
        if not math.isfinite(ref.values[name]):
            problems.append(f"reference value {name} is not finite")
    if ref.tolerance.absolute == 0 and ref.tolerance.relative == 0:
        problems.append("reference tolerance is zero on both terms")
    return problems


def _dims_ok(field_unit: str, given_unit: str, problems: list[str], where: str) -> bool:
    """Whether ``given_unit`` parses and matches ``field_unit``; the reason goes into ``problems``."""
    try:
        given = parse_unit(given_unit)
        want = parse_unit(field_unit)
    except (UnitError, TypeError) as exc:
        problems.append(f"{where}: unit {given_unit!r}: {exc}")
        return False
    if given.dims != want.dims:
        problems.append(f"{where}: unit {given_unit!r} has different dimensions than the contract's "
                        f"{field_unit!r}")
        return False
    return True


def to_si(io_field: IOField, value: float, unit: str) -> float:
    """``value`` in ``unit`` in the field's SI scale; ``UnitMismatchError`` when the dimensions differ.

    The same dimension in a different scale (``mm`` for a field declared in
    ``m``) is accepted and converted.
    """
    try:
        given = parse_unit(unit)
        want = parse_unit(io_field.unit)
    except (UnitError, TypeError) as exc:
        raise UnitMismatchError(f"input {io_field.name}: unit {unit!r}: {exc}") from None
    if given.dims != want.dims:
        raise UnitMismatchError(f"input {io_field.name}: unit {unit!r} carries dimensions this field (declared "
                                f"{io_field.unit!r}) does not accept")
    return value * given.scale


def coerce_input(io_field: IOField, si_value: float) -> float:
    """The SI value an ``integer`` field accepts as the nearest integer; ``ContractError`` when it is not integral."""
    if io_field.kind != "integer":
        return si_value
    nearest = round(si_value)
    if abs(si_value - nearest) > 1e-9:
        raise ContractError(f"input {io_field.name}: {si_value!r} is not an integer")
    return float(nearest)


def check_domain(io_field: IOField, si_value: float) -> None:
    """``ContractError`` when an SI value lies outside the field's SI-scaled bounds."""
    scale = parse_unit(io_field.unit).scale
    if io_field.lower is not None and si_value < io_field.lower * scale:
        raise ContractError(f"input {io_field.name}: {si_value} is below its lower bound {io_field.lower}"
                            f" {io_field.unit!r}")
    if io_field.upper is not None and si_value > io_field.upper * scale:
        raise ContractError(f"input {io_field.name}: {si_value} is above its upper bound {io_field.upper}"
                            f" {io_field.unit!r}")


def parse_model(data: Mapping[str, Any]) -> SimulationModel:
    """Parse an untrusted dict: schema, ``from_dict``, ``validate_contract``; one ``ContractError`` carries all."""
    problems = [f"{e.path}: {e.message}" for e in schema_errors(data, model_schema_for(data))]
    if problems:
        raise ContractError(f"document does not match {model_schema_for(data)}", problems)
    model = SimulationModel.from_dict(data)
    problems = validate_contract(model)
    if problems:
        raise ContractError(f"contract {model.model_id} does not hold together", problems)
    return model
