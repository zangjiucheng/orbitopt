"""The frozen E18-01 cislunar reference case.

One Earth--Moon CR3BP system, one interval, one pinned initial state and a
closed set of observables with tolerances -- the acceptance anchor every
later E18 stage (deterministic execution, Workbench composition, independent
verification) must consume instead of inventing its own constants.

The case lives as a JSON document
(``orbitopt/data/cislunar/e18-01-reference-case.json``) validated against
``orbitopt/schemas/cislunar-reference-1.0.json`` and then re-checked here:
``mu``, DU/TU/VU, the L4 position and the Jacobi constant are recomputed
from the pinned primary inputs, the epoch must lie inside the declared
ephemeris coverage, and the initial state must be in the contract synodic
frame. A document that is schema-valid but contract-invalid (the shipped
``invalid_frame`` and ``out_of_coverage`` fixtures) is refused, never
coerced.

Base-dependency only (stdlib + jsonschema, via the E17 contract modules):
the freeze must be loadable on any machine that can run the tests.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from numbers import Real
from pathlib import Path
from typing import Any, Mapping, Sequence

import jsonschema

from orbitopt.astro.cr3bp import INTEGRATION_METHODS, jacobi_constant
from orbitopt.astro.multibody import (
    DERIVED_MATCH_RTOL,
    FRAME_SYNODIC,
    JACOBI_MATCH_ATOL,
    JACOBI_MATCH_RTOL,
    MultiBodyContractError,
    system_from_preset,
)

#: Schema file implementing this contract.
SCHEMA_FILE = "cislunar-reference-1.0.json"
#: ``schema_version`` every document carries.
SCHEMA_VERSION = "1.0"
#: Identity of the frozen case.
REFERENCE_CASE_ID = "e18-01-earth-moon-cr3bp-v1"
#: Packaged location of the frozen case, relative to the package root.
REFERENCE_CASE_FILE = "data/cislunar/e18-01-reference-case.json"

#: Declared coverage of the tudatpy standard-kernel ephemeris pool used for
#: the free-return leg, MJD2000: 1950-01-01 through 2050-01-01. Mirrors
#: ``orbitopt.environment.adapters.SPICE_STANDARD_KERNELS_COVERAGE_MJD2000``.
COVERAGE_MJD2000 = (-18262.0, 18263.0)

#: DOP853 floor from ``orbitopt.astro.cr3bp`` (100 * float64 epsilon).
_RTOL_FLOOR = 100.0 * 2.220446049250313e-16


#: The observables every frozen case preregisters; executor and verifier compute exactly these.
FROZEN_OBSERVABLES = ("final_state", "jacobi_constant", "perilune_altitude_km", "entry_fpa_deg")


class CislunarReferenceError(ValueError):
    """A cislunar reference-case document is malformed or violates the
    freeze (derived quantity, frame, coverage or tolerance)."""


class InvalidFrameError(CislunarReferenceError):
    """A state or request names a frame other than the contract synodic
    frame ``CR3BP_SYNODIC``."""


class OutOfCoverageError(CislunarReferenceError):
    """An epoch lies outside the declared ephemeris coverage."""


# ---------------------------------------------------------------------------
# coercion / comparison helpers (same discipline as astro.multibody)
# ---------------------------------------------------------------------------


def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise CislunarReferenceError(f"{where}: expected a real number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise CislunarReferenceError(f"{where}: expected a finite number, got {value!r}")
    return v


def _positive(value: Any, where: str) -> float:
    v = _finite(value, where)
    if v <= 0.0:
        raise CislunarReferenceError(f"{where}: must be > 0, got {v}")
    return v


def _nonempty_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise CislunarReferenceError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _matches(stored: float, recomputed: float, where: str,
             rtol: float = DERIVED_MATCH_RTOL, atol: float = 0.0) -> None:
    if abs(stored - recomputed) > max(atol, rtol * abs(recomputed)):
        raise CislunarReferenceError(
            f"{where}: stored {stored!r} disagrees with the recomputed {recomputed!r} "
            f"(rtol={rtol:g}, atol={atol:g})")


@lru_cache(maxsize=None)
def _schema() -> dict:
    traversable = resources.files("orbitopt").joinpath("schemas", SCHEMA_FILE)
    try:
        return json.loads(traversable.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:  # pragma: no cover -- packaging bug
        raise CislunarReferenceError(f"No packaged schema orbitopt/schemas/{SCHEMA_FILE}") from exc


def _validate_schema(doc: Any) -> Mapping[str, Any]:
    if not isinstance(doc, Mapping):
        raise CislunarReferenceError(
            f"cislunar reference document must be a mapping, got {type(doc).__name__}")
    if doc.get("schema_version") != SCHEMA_VERSION or doc.get("artifact_kind") != "cislunar_reference_case":
        raise CislunarReferenceError(
            f"cislunar reference document has schema_version={doc.get('schema_version')!r} "
            f"artifact_kind={doc.get('artifact_kind')!r}; expected {SCHEMA_VERSION!r} / "
            "'cislunar_reference_case'")
    try:
        jsonschema.validate(instance=dict(doc), schema=_schema())
    except jsonschema.ValidationError as exc:
        raise CislunarReferenceError(
            f"cislunar reference document violates {SCHEMA_FILE}: {exc.message}") from exc
    return doc


# ---------------------------------------------------------------------------
# typed pins
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrimaryPin:
    name: str
    gm_km3_s2: float

    def __post_init__(self):
        object.__setattr__(self, "name", _nonempty_str(self.name, "primary.name"))
        object.__setattr__(self, "gm_km3_s2", _positive(self.gm_km3_s2, "primary.gm_km3_s2"))


@dataclass(frozen=True)
class SystemPin:
    preset_id: str
    primary_1: PrimaryPin
    primary_2: PrimaryPin
    distance_km: float
    mu: float
    du_km: float
    tu_s: float
    vu_km_s: float

    def __post_init__(self):
        object.__setattr__(self, "preset_id", _nonempty_str(self.preset_id, "system.preset_id"))
        object.__setattr__(self, "distance_km", _positive(self.distance_km, "system.distance_km"))
        object.__setattr__(self, "mu", _positive(self.mu, "system.mu"))
        object.__setattr__(self, "du_km", _positive(self.du_km, "system.units.du_km"))
        object.__setattr__(self, "tu_s", _positive(self.tu_s, "system.units.tu_s"))
        object.__setattr__(self, "vu_km_s", _positive(self.vu_km_s, "system.units.vu_km_s"))

    def to_document(self) -> dict:
        return {
            "preset_id": self.preset_id,
            "primaries": {
                "primary_1": {"name": self.primary_1.name, "gm_km3_s2": self.primary_1.gm_km3_s2},
                "primary_2": {"name": self.primary_2.name, "gm_km3_s2": self.primary_2.gm_km3_s2},
            },
            "distance_km": self.distance_km,
            "mu": self.mu,
            "units": {"du_km": self.du_km, "tu_s": self.tu_s, "vu_km_s": self.vu_km_s},
        }


@dataclass(frozen=True)
class IntervalPin:
    epoch_mjd2000: float
    t_start_tu: float
    t_end_tu: float
    duration_tu: float

    def __post_init__(self):
        object.__setattr__(self, "epoch_mjd2000", _finite(self.epoch_mjd2000, "interval.epoch_mjd2000"))
        object.__setattr__(self, "t_start_tu", _finite(self.t_start_tu, "interval.t_start_tu"))
        object.__setattr__(self, "t_end_tu", _finite(self.t_end_tu, "interval.t_end_tu"))
        object.__setattr__(self, "duration_tu", _positive(self.duration_tu, "interval.duration_tu"))
        if not self.t_end_tu > self.t_start_tu:
            raise CislunarReferenceError(
                f"interval.t_end_tu {self.t_end_tu} must exceed t_start_tu {self.t_start_tu}")
        _matches(self.duration_tu, self.t_end_tu - self.t_start_tu,
                 "interval.duration_tu", rtol=1e-12, atol=1e-12)
        if not COVERAGE_MJD2000[0] <= self.epoch_mjd2000 <= COVERAGE_MJD2000[1]:
            raise OutOfCoverageError(
                f"interval.epoch_mjd2000 {self.epoch_mjd2000} is outside the declared "
                f"ephemeris coverage {COVERAGE_MJD2000} (MJD2000)")

    def to_document(self) -> dict:
        return {
            "epoch_mjd2000": self.epoch_mjd2000,
            "t_start_tu": self.t_start_tu,
            "t_end_tu": self.t_end_tu,
            "duration_tu": self.duration_tu,
        }


@dataclass(frozen=True)
class InitialStatePin:
    frame: str
    representation: str
    state: tuple
    t_tu: float
    jacobi_c: float

    def __post_init__(self):
        object.__setattr__(self, "frame", _nonempty_str(self.frame, "initial_state.frame"))
        if isinstance(self.state, (str, bytes)) or not isinstance(self.state, Sequence) \
                or len(self.state) != 6:
            raise CislunarReferenceError(
                f"initial_state.state: expected a 6-vector, got {self.state!r}")
        object.__setattr__(self, "state",
                           tuple(_finite(v, f"initial_state.state[{i}]")
                                 for i, v in enumerate(self.state)))
        object.__setattr__(self, "t_tu", _finite(self.t_tu, "initial_state.t_tu"))
        object.__setattr__(self, "jacobi_c", _finite(self.jacobi_c, "initial_state.jacobi_c"))
        if self.frame != FRAME_SYNODIC:
            raise InvalidFrameError(
                f"initial_state.frame {self.frame!r}: the frozen case is defined only "
                f"in {FRAME_SYNODIC!r}")
        if self.representation != "canonical_cartesian":
            raise CislunarReferenceError(
                f"initial_state.representation {self.representation!r}: the frozen case "
                "is defined in canonical DU/VU units")
        if self.t_tu != 0.0:
            raise CislunarReferenceError(
                f"initial_state.t_tu {self.t_tu}: the frozen initial state is at t_tu = 0.0")

    def to_document(self) -> dict:
        return {
            "frame": self.frame,
            "representation": self.representation,
            "state": list(self.state),
            "t_tu": self.t_tu,
            "jacobi_c": self.jacobi_c,
        }


@dataclass(frozen=True)
class ObservablePin:
    name: str
    unit: str
    tolerance: float

    def __post_init__(self):
        object.__setattr__(self, "name", _nonempty_str(self.name, "observable.name"))
        object.__setattr__(self, "unit", _nonempty_str(self.unit, "observable.unit"))
        object.__setattr__(self, "tolerance", _positive(self.tolerance, f"observable {self.name!r}.tolerance"))

    def to_document(self) -> dict:
        return {"name": self.name, "unit": self.unit, "tolerance": self.tolerance}


@dataclass(frozen=True)
class TolerancesPin:
    integrator_rtol: float
    integrator_atol: float
    integrator_method: str
    jacobi_drift: float
    frame_round_trip: float

    def __post_init__(self):
        object.__setattr__(self, "integrator_rtol",
                           _positive(self.integrator_rtol, "tolerances.integrator_rtol"))
        object.__setattr__(self, "integrator_atol",
                           _positive(self.integrator_atol, "tolerances.integrator_atol"))
        object.__setattr__(self, "jacobi_drift", _positive(self.jacobi_drift, "tolerances.jacobi_drift"))
        object.__setattr__(self, "frame_round_trip",
                           _positive(self.frame_round_trip, "tolerances.frame_round_trip"))
        if self.integrator_method not in INTEGRATION_METHODS:
            raise CislunarReferenceError(
                f"tolerances.integrator_method {self.integrator_method!r} not in "
                f"{list(INTEGRATION_METHODS)}")
        if self.integrator_rtol < _RTOL_FLOOR:
            raise CislunarReferenceError(
                f"tolerances.integrator_rtol {self.integrator_rtol} is below the "
                f"integrator floor 100*eps ({_RTOL_FLOOR:g})")

    def to_document(self) -> dict:
        return {
            "integrator_rtol": self.integrator_rtol,
            "integrator_atol": self.integrator_atol,
            "integrator_method": self.integrator_method,
            "jacobi_drift": self.jacobi_drift,
            "frame_round_trip": self.frame_round_trip,
        }


@dataclass(frozen=True)
class CislunarReferenceCase:
    """The frozen E18-01 case, typed. Build with :meth:`from_document` /
    :func:`load_reference_case`; :meth:`to_document` round-trips."""

    case_id: str
    fixture_kind: str
    system: SystemPin
    interval: IntervalPin
    initial_state: InitialStatePin
    observables: tuple
    tolerances: TolerancesPin

    def __post_init__(self):
        object.__setattr__(self, "case_id", _nonempty_str(self.case_id, "case_id"))
        object.__setattr__(self, "fixture_kind", _nonempty_str(self.fixture_kind, "fixture_kind"))
        if not self.observables:
            raise CislunarReferenceError("cislunar reference case declares no observables")
        object.__setattr__(self, "observables", tuple(self.observables))
        names = [o.name for o in self.observables]
        if len(set(names)) != len(names):
            raise CislunarReferenceError(
                f"cislunar reference case has duplicate observable names: {names}")
        if set(names) != set(FROZEN_OBSERVABLES):
            # Preregistration: a case may not drop an observable (verification
            # grades only what the case lists) nor name one nothing computes.
            raise CislunarReferenceError(
                f"cislunar reference case must preregister exactly {list(FROZEN_OBSERVABLES)}, "
                f"got {names}")

    # -- construction / serialisation -------------------------------------

    @classmethod
    def from_document(cls, doc: Any) -> "CislunarReferenceCase":
        gated = _validate_schema(doc)
        system = gated["system"]
        case = cls(
            case_id=gated["case_id"],
            fixture_kind=gated["fixture_kind"],
            system=SystemPin(
                preset_id=system["preset_id"],
                primary_1=PrimaryPin(**system["primaries"]["primary_1"]),
                primary_2=PrimaryPin(**system["primaries"]["primary_2"]),
                distance_km=system["distance_km"],
                mu=system["mu"],
                du_km=system["units"]["du_km"],
                tu_s=system["units"]["tu_s"],
                vu_km_s=system["units"]["vu_km_s"],
            ),
            interval=IntervalPin(**gated["interval"]),
            initial_state=InitialStatePin(**gated["initial_state"]),
            observables=tuple(ObservablePin(**o) for o in gated["observables"]),
            tolerances=TolerancesPin(**gated["tolerances"]),
        )
        case.validate()
        if case.fixture_kind != "reference":
            raise CislunarReferenceError(
                f"fixture_kind {case.fixture_kind!r} is a negative fixture, not the "
                "frozen reference case")
        return case

    def to_document(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": "cislunar_reference_case",
            "case_id": self.case_id,
            "fixture_kind": self.fixture_kind,
            "system": self.system.to_document(),
            "interval": self.interval.to_document(),
            "initial_state": self.initial_state.to_document(),
            "observables": [o.to_document() for o in self.observables],
            "tolerances": self.tolerances.to_document(),
        }

    # -- cross-field validation -------------------------------------------

    def validate(self) -> None:
        """Re-derive every stored derived quantity from the pinned inputs
        and refuse disagreement. Idempotent; ``from_document`` runs it."""
        sys = self.system
        gm_total = sys.primary_1.gm_km3_s2 + sys.primary_2.gm_km3_s2
        _matches(sys.mu, sys.primary_2.gm_km3_s2 / gm_total, "system.mu")
        _matches(sys.du_km, sys.distance_km, "system.units.du_km")
        _matches(sys.tu_s, math.sqrt(sys.du_km ** 3 / gm_total), "system.units.tu_s")
        _matches(sys.vu_km_s, sys.du_km / sys.tu_s, "system.units.vu_km_s")
        try:
            preset = system_from_preset(sys.preset_id)
        except MultiBodyContractError as exc:
            raise CislunarReferenceError(f"system.preset_id: {exc}") from exc
        _matches(sys.primary_1.gm_km3_s2, preset.primary_1.gm_km3_s2,
                 "system.primaries.primary_1.gm_km3_s2", rtol=1e-12)
        _matches(sys.primary_2.gm_km3_s2, preset.primary_2.gm_km3_s2,
                 "system.primaries.primary_2.gm_km3_s2", rtol=1e-12)
        _matches(sys.distance_km, preset.distance_km, "system.distance_km", rtol=1e-12)
        _matches(sys.mu, preset.mu, "system.mu (preset)")
        _matches(sys.du_km, preset.du_km, "system.units.du_km (preset)")
        _matches(sys.tu_s, preset.tu_s, "system.units.tu_s (preset)")
        _matches(sys.vu_km_s, preset.vu_km_s, "system.units.vu_km_s (preset)")
        # The frozen initial state is the L4 rest point: position pinned by
        # mu alone, velocity zero, Jacobi constant exactly 3.
        x, y, z, vx, vy, vz = self.initial_state.state
        _matches(x, (1.0 - 2.0 * sys.mu) / 2.0, "initial_state.state[0] (L4 x)",
                 rtol=0.0, atol=1e-12)
        _matches(y, math.sqrt(3.0) / 2.0, "initial_state.state[1] (L4 y)",
                 rtol=0.0, atol=1e-12)
        for i, v in enumerate((z, vx, vy, vz)):
            if v != 0.0:
                raise CislunarReferenceError(
                    f"initial_state.state[{i + 2}] {v}: L4 is a rest point at z = v = 0")
        _matches(self.initial_state.jacobi_c,
                 jacobi_constant(self.initial_state.state, sys.mu),
                 "initial_state.jacobi_c", rtol=JACOBI_MATCH_RTOL, atol=JACOBI_MATCH_ATOL)

    # -- runtime guards for downstream stages ------------------------------

    def require_epoch(self, epoch_mjd2000: Any) -> float:
        """The epoch (MJD2000) if it is inside the declared coverage."""
        epoch = _finite(epoch_mjd2000, "epoch_mjd2000")
        if not COVERAGE_MJD2000[0] <= epoch <= COVERAGE_MJD2000[1]:
            raise OutOfCoverageError(
                f"epoch_mjd2000 {epoch} is outside the declared ephemeris coverage "
                f"{COVERAGE_MJD2000} (MJD2000)")
        return epoch

    @staticmethod
    def require_frame(frame: Any) -> str:
        """The contract frame kind if ``frame`` is the synodic frame.

        Accepts a frame-kind string or an ``orbitopt.astro.frames.Frame``.
        Anything else is an invalid frame, refused rather than coerced."""
        kind = getattr(frame, "kind", frame)
        if kind != FRAME_SYNODIC:
            raise InvalidFrameError(
                f"frame {frame!r}: the frozen cislunar case is defined only in "
                f"{FRAME_SYNODIC!r}")
        return FRAME_SYNODIC

    def observable(self, name: str) -> ObservablePin:
        for obs in self.observables:
            if obs.name == name:
                return obs
        raise CislunarReferenceError(
            f"observable {name!r} is not in the frozen set "
            f"{[o.name for o in self.observables]}")


def load_reference_case(path: "str | Path | None" = None) -> CislunarReferenceCase:
    """Load the frozen case: the packaged document when ``path`` is None,
    else the document at ``path``. Schema-valid but contract-invalid
    documents (invalid frame, out of coverage) are refused."""
    if path is None:
        traversable = resources.files("orbitopt").joinpath(*REFERENCE_CASE_FILE.split("/"))
        try:
            text = traversable.read_text(encoding="utf-8")
        except FileNotFoundError as exc:  # pragma: no cover -- packaging bug
            raise CislunarReferenceError(
                f"No packaged reference case orbitopt/{REFERENCE_CASE_FILE}") from exc
    else:
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            raise CislunarReferenceError(f"cannot read reference case {path}: {exc}") from exc
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CislunarReferenceError(f"reference case is not valid JSON: {exc}") from exc
    return CislunarReferenceCase.from_document(doc)


def reference_case() -> CislunarReferenceCase:
    """The bundled frozen case (``load_reference_case()``)."""
    return load_reference_case()


__all__ = [
    "SCHEMA_FILE",
    "SCHEMA_VERSION",
    "REFERENCE_CASE_ID",
    "REFERENCE_CASE_FILE",
    "COVERAGE_MJD2000",
    "CislunarReferenceError",
    "InvalidFrameError",
    "OutOfCoverageError",
    "PrimaryPin",
    "SystemPin",
    "IntervalPin",
    "InitialStatePin",
    "ObservablePin",
    "TolerancesPin",
    "CislunarReferenceCase",
    "load_reference_case",
    "reference_case",
]
