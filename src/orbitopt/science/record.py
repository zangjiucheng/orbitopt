"""Experiment records: one evaluation, its measured cost, its provenance, its reference check (E15-01).

``run_experiment`` is the boundary: it converts given inputs against the
contract's units, checks the fidelity, evaluates the model once while timing
it, verifies the evaluator kept its promise, optionally checks the result
against the contract's independent reference, and stores the record as a
content-addressed JSON blob in the E14 experiment store (``ArtifactStore``) —
the run id is the digest of the record's bytes, so a stored record is exactly
as trustworthy as the store's digest check, and re-running an identical
experiment converges on one blob (up to the provenance timestamps).

Nothing here validates twice what the contract already promised, and nothing
silently accepts what it did not: a wrong unit, an undeclared fidelity or an
unpromised output raises before any bytes are written.
"""

from __future__ import annotations

import json
import math
import platform
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Mapping

from orbitopt.agent.experiments import ArtifactStore
from orbitopt.agent.runtime import orbitopt_version
from orbitopt.optimization import schema_errors

from .contract import SimulationModel, check_domain, coerce_input, to_si
from .errors import ContractError, FidelityMismatchError, MalformedRecordError, ReferenceDisagreementError
from .cost import Cost, timed
from .registry import ExperimentCase

RUN_SCHEMA_VERSION = "1.0"
RUN_SCHEMA = "scientific-run-1.0.json"
RUN_SCHEMAS = {RUN_SCHEMA_VERSION: RUN_SCHEMA}
"""The run schema for each ``schemaVersion`` that still parses; ``to_dict`` writes the newest."""
RUN_FORMAT = "orbitopt.science.run"


def run_schema_for(document: Any) -> str:
    """The run schema a document's ``schemaVersion`` names, or the newest when it names no known version."""
    version = document.get("schemaVersion") if isinstance(document, Mapping) else None
    return RUN_SCHEMAS.get(version, RUN_SCHEMA)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def provenance() -> dict:
    """Who made this record: this package version, the interpreter, the machine, the UTC time."""
    return {"orbitopt_version": orbitopt_version(), "python_version": platform.python_version(),
            "platform": platform.machine() or platform.system(), "created_at": _now()}


@dataclass(frozen=True)
class GivenInput:
    """One recorded input: the value as given, the unit it was given in, and its SI value."""

    name: str
    value: float
    unit: str
    si_value: float

    def to_dict(self) -> dict:
        return {"value": self.value, "unit": self.unit, "si_value": self.si_value}


@dataclass(frozen=True)
class OutputValue:
    """One recorded output: its value in the contract's declared unit."""

    name: str
    value: float
    unit: str

    def to_dict(self) -> dict:
        return {"value": self.value, "unit": self.unit}


@dataclass(frozen=True)
class Agreement:
    """One output's side of a reference check: how far apart, how much was allowed, did it pass."""

    name: str
    difference: float
    tolerance: float
    passed: bool


@dataclass(frozen=True)
class ReferenceCheck:
    """The outcome of checking a record against its contract's reference solution."""

    method: str
    fidelity: str
    passed: bool
    agreement: tuple[Agreement, ...]

    def to_dict(self) -> dict:
        return {"method": self.method, "fidelity": self.fidelity, "passed": self.passed,
                "agreement": {a.name: {"difference": a.difference, "tolerance": a.tolerance, "passed": a.passed}
                              for a in self.agreement}}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReferenceCheck":
        """One schema-valid reference-check dict."""
        return cls(method=data["method"], fidelity=data["fidelity"], passed=data["passed"],
                   agreement=tuple(Agreement(name, row["difference"], row["tolerance"], row["passed"])
                                   for name, row in sorted(data["agreement"].items())))


@dataclass(frozen=True)
class SimulationRun:
    """One recorded evaluation of a registered model. ``run_id`` is the store digest of its bytes.

    ``to_dict`` validates against ``scientific-run-1.0.json`` and leaves
    ``run_id`` out (it is the digest of those exact bytes); ``from_dict`` +
    ``load_run`` put it back.
    """

    model_id: str
    contract_digest: str
    fidelity: str
    seed: int
    inputs: tuple[GivenInput, ...]
    outputs: tuple[OutputValue, ...]
    cost: Cost
    provenance: Mapping[str, str]
    reference_check: ReferenceCheck | None
    run_id: str | None = None

    def to_dict(self) -> dict:
        data = {"schemaVersion": RUN_SCHEMA_VERSION, "format": RUN_FORMAT, "model_id": self.model_id,
                "contract_digest": self.contract_digest, "fidelity": self.fidelity, "seed": self.seed,
                "inputs": {i.name: i.to_dict() for i in self.inputs},
                "outputs": {o.name: o.to_dict() for o in self.outputs}, "cost": self.cost.to_dict(),
                "provenance": dict(self.provenance),
                "reference_check": None if self.reference_check is None else self.reference_check.to_dict()}
        errors = schema_errors(data, run_schema_for(data))
        if errors:
            raise MalformedRecordError("record does not match " + RUN_SCHEMA + ": "
                                       + "; ".join(f"{e.path}: {e.message}" for e in errors[:5]))
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], run_id: str | None = None) -> "SimulationRun":
        """Parse a stored record; ``MalformedRecordError`` when it does not match the schema."""
        errors = schema_errors(data, run_schema_for(data))
        if errors:
            raise MalformedRecordError("record does not match " + RUN_SCHEMA + ": "
                                       + "; ".join(f"{e.path}: {e.message}" for e in errors[:5]))
        return cls(model_id=data["model_id"], contract_digest=data["contract_digest"], fidelity=data["fidelity"],
                   seed=data["seed"],
                   inputs=tuple(GivenInput(name, row["value"], row["unit"], row["si_value"])
                                for name, row in sorted(data["inputs"].items())),
                   outputs=tuple(OutputValue(name, row["value"], row["unit"])
                                 for name, row in sorted(data["outputs"].items())),
                   cost=Cost.from_dict(data["cost"]), provenance=dict(data["provenance"]),
                   reference_check=None if data["reference_check"] is None else ReferenceCheck.from_dict(
                       data["reference_check"]), run_id=run_id)


def _given(name: str, value: Any, model: SimulationModel) -> tuple[float, str]:
    """``(value, unit)`` from a caller-supplied input: a bare number (declared unit) or ``{value, unit}``."""
    if isinstance(value, Mapping):
        return float(value["value"]), str(value.get("unit", model.field(name).unit))
    return float(value), model.field(name).unit


def check_reference(experiment: ExperimentCase, model_inputs_si: Mapping[str, float], outputs: Mapping[str, float],
                     fidelity: str) -> ReferenceCheck:
    """Compare ``outputs`` (declared units) against the contract's reference; the check inside a record.

    Raises ``FidelityMismatchError`` when the contract does not allow checking
    this fidelity against the reference, and ``ReferenceDisagreementError``
    when the evaluation was not made at the reference's canonical inputs (the
    reference answers only that question). A failing tolerance is not an
    error: it is recorded as ``passed=False``.
    """
    model = experiment.contract
    if fidelity not in model.checkable:
        raise FidelityMismatchError(f"{model.model_id}: fidelity {fidelity!r} may not be checked against the "
                                    f"reference (checkable: {', '.join(model.checkable) or 'none'})")
    ref = model.reference
    for io in model.inputs:
        scale = to_si(io, 1.0, str(ref.inputs[io.name].get("unit", io.unit)))
        canonical = float(ref.inputs[io.name]["value"]) * scale
        if abs(model_inputs_si[io.name] - canonical) > 1e-9 * max(1.0, abs(canonical)):
            raise ReferenceDisagreementError(f"{model.model_id}: record inputs differ from the reference's "
                                             f"canonical inputs ({io.name}); the reference is not comparable")
    rows = tuple(Agreement(name, abs(outputs[name] - ref.values[name]), ref.tolerance.bound(ref.values[name]),
                           abs(outputs[name] - ref.values[name]) <= ref.tolerance.bound(ref.values[name]))
                 for name in sorted(ref.values))
    return ReferenceCheck(ref.method, model.reference_fidelity, all(r.passed for r in rows), rows)


def run_experiment(experiment: ExperimentCase, store: ArtifactStore, inputs: Mapping[str, Any] | None = None,
                   fidelity: str | None = None, seed: int = 0, verify: bool = True) -> SimulationRun:
    """Evaluate ``experiment`` once against its contract, check it, store it; the record comes back with its id.

    ``inputs`` default to the reference's canonical inputs (so a plain run is
    directly comparable with the reference); values may be bare numbers in the
    declared unit or ``{value, unit}`` in any dimensionally equal unit.
    ``fidelity`` defaults to the lowest level on the contract's ladder. With
    ``verify`` the result is checked against the reference before storing.
    """
    model = experiment.contract
    if fidelity is None:
        fidelity = model.fidelities[0]
    if fidelity not in model.fidelities:
        raise FidelityMismatchError(f"{model.model_id} declares no fidelity {fidelity!r}; ladder: "
                                    f"{', '.join(model.fidelities)}")
    given_map = dict(inputs) if inputs is not None else {name: dict(spec) for name, spec in
                                                         model.reference.inputs.items()}
    if unknown := sorted(set(given_map) - {f.name for f in model.inputs}):
        raise ContractError(f"{model.model_id}: inputs name unknown fields {', '.join(unknown)}")
    if missing := sorted({f.name for f in model.inputs} - set(given_map)):
        raise ContractError(f"{model.model_id}: inputs omit {', '.join(missing)}")
    recorded: list[GivenInput] = []
    si: dict[str, float] = {}
    for io in model.inputs:
        value, unit = _given(io.name, given_map[io.name], model)
        si_value = coerce_input(io, to_si(io, value, unit))
        check_domain(io, si_value)
        recorded.append(GivenInput(io.name, value, unit, si_value))
        si[io.name] = si_value
    evaluation, wall_s = timed(lambda: experiment.evaluate(dict(si), fidelity))
    promised = {f.name for f in model.outputs}
    if set(evaluation.outputs) != promised:
        raise ContractError(f"{model.model_id}: evaluator returned outputs {sorted(evaluation.outputs)}, not the "
                            f"contract's {sorted(promised)}")
    for name, value in evaluation.outputs.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            raise ContractError(f"{model.model_id}: evaluator returned a non-finite value for {name}")
    outputs = tuple(OutputValue(f.name, float(evaluation.outputs[f.name]), f.unit) for f in model.outputs)
    cost = Cost(wall_s, evaluation.compute)
    check = check_reference(experiment, si, {o.name: o.value for o in outputs}, fidelity) if verify else None
    run = SimulationRun(model_id=model.model_id, contract_digest=model.digest, fidelity=fidelity, seed=int(seed),
                        inputs=tuple(recorded), outputs=outputs, cost=cost, provenance=provenance(),
                        reference_check=check)
    blob = json.dumps(run.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return replace(run, run_id=store.put(blob))


def load_run(store: ArtifactStore, run_id: str) -> SimulationRun:
    """Read ``run_id`` back from the store (digest verified) and parse it; ``MalformedRecordError`` when broken."""
    return SimulationRun.from_dict(store.get_json(run_id), run_id=run_id)
