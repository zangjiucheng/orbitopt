"""The canonical Interplanetary Transfer Contract (E19-01, task #558).

This module is the seam every E19 transfer component is built against:
a typed request (departure/arrival windows, constraints, reference
frames, epoch conventions) and a typed candidate (one screened arc with
derived quantities recomputed at parse time). It defines the contract
only -- screening, promotion, window search and independent arrival
verification are E19-02/03/05, which must produce/consume these
artifacts, not bespoke dictionaries.

Conventions (normative -- the contract IS the convention)
---------------------------------------------------------
* **Epochs.** The one epoch axis for windows and requests is MJD2000
  UTC days (days since 2000-01-01 00:00:00 UTC, every day exactly
  86400 s; leap seconds are *not* inside the day number -- see
  :mod:`orbitopt.timescales`). Ephemeris/propagation evaluation uses
  TDB seconds since J2000.0 (2000-01-01 12:00:00 TDB), reached only
  through :class:`Epoch.to_tdb_seconds`. A bare number is never a
  "time": seconds-since-J2000 handed to an MJD2000 argument is a
  ~2500-year error, so :class:`Epoch` rejects values outside the
  leap-second table range.
* **Frames.** Heliocentric transfer arcs are expressed in
  ``ECLIPJ2000`` (ecliptic inertial, J2000.0 equinox), Sun-centred.
  Departure/arrival states are body-centred with axes *parallel* to
  the inertial frame, origin riding the body -- exactly how
  ``orbitopt.scenes.builders.mars_transfer`` converts planet-centred legs to
  heliocentric ones by vector addition. ``IAU_BODY_FIXED`` is rotating
  and is never valid for a transfer state. Frame mismatch fails
  closed; there is no silent frame conversion in this module.
* **Windows.** Departure and arrival windows are inclusive
  ``[start, end]`` epoch intervals (``end > start``). A candidate's
  arrival epoch is ``departure + tof`` and is recomputed, never
  trusted. Time-of-flight bounds live in the transfer constraints.
* **Constraints.** Upper bounds only, in physical units (km, km/s,
  km^2/s^2, deg, d). An omitted bound is unconstrained; a present
  bound is binding in :func:`assess_candidate`. ``C3`` is always
  ``v_inf**2`` -- derived, never an independent input.
* **Bodies and qualification.** v1.0 carries cited constants only for
  the Sun (central body), Earth and Mars, and qualifies only the
  ``earth -> mars`` pair. Other pairs raise
  :class:`TransferContractError` until a later task qualifies them.
* **Observables.** A candidate reports observables only from
  :data:`OBSERVABLES`, with the registry unit (and stage, when
  present). Unknown names, wrong units or wrong stages are rejected.

Everything round-trips through
``orbitopt/schemas/interplanetary-transfer-1.0.json`` (one versioned
bundle, same policy as :mod:`orbitopt.astro.multibody`). Documents are
produced by ``to_document()`` and parsed by the module-level
``*_from_document`` functions; :func:`document_to_json_text` refuses
non-finite numbers.

    from orbitopt.astro.transfer import preset_request
    req = preset_request("earth-mars")
    req.departure_window.contains(req.departure_window.start)  # True
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Any, Iterable, Mapping

import jsonschema

from orbitopt.data_provenance import PROVENANCES, DataSource
from orbitopt.timescales import (
    MJD2000_MAX_UTC_DAYS,
    MJD2000_MIN_UTC_DAYS,
    mjd2000_to_utc_datetime,
    tdb_seconds_to_utc_mjd2000,
    utc_datetime_to_mjd2000,
    utc_mjd2000_to_tdb_seconds,
)

#: Schema file implementing this contract (one versioned bundle).
CONTRACT_SCHEMA_FILE = "interplanetary-transfer-1.0.json"
#: ``schema_version`` every document in the bundle carries.
CONTRACT_SCHEMA_VERSION = "1.0"

#: The document kinds in the bundle.
ARTIFACT_KINDS = ("transfer_request", "transfer_candidate")

#: Frame kinds recognised by the contract.
FRAME_ECLIPJ2000 = "ECLIPJ2000"
FRAME_GCRS = "GCRS"
FRAME_IAU_BODY_FIXED = "IAU_BODY_FIXED"
FRAME_KINDS = (FRAME_ECLIPJ2000, FRAME_GCRS, FRAME_IAU_BODY_FIXED)
#: Inertial kinds; the only kinds a transfer state may be expressed in.
INERTIAL_FRAME_KINDS = (FRAME_ECLIPJ2000, FRAME_GCRS)

#: Bodies v1.0 carries constants for (lowercase ids).
BODY_NAMES = ("sun", "earth", "mars")
#: (origin, destination) pairs qualified in v1.0. Expand only by
#: qualification task, never by editing this tuple in passing.
QUALIFIED_PAIRS = (("earth", "mars"),)

#: Stages an observable can belong to.
OBSERVABLE_STAGES = ("departure", "cruise", "arrival", "transfer")

#: Agreement demanded between a stored derived quantity (arrival epoch,
#: C3) and the value recomputed from its inputs (relative).
DERIVED_MATCH_RTOL = 1.0e-9
DERIVED_MATCH_ATOL = 1.0e-12

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class TransferContractError(ValueError):
    """A transfer request/candidate document is malformed, of the wrong
    kind or version, uses an unqualified pair/frame/observable, or
    violates a cross-field algebraic rule the JSON Schema cannot
    express."""


# ---------------------------------------------------------------------------
# schema loading and value coercion (same discipline as astro.multibody)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _bundle() -> dict:
    traversable = resources.files("orbitopt").joinpath("schemas", CONTRACT_SCHEMA_FILE)
    try:
        text = traversable.read_text(encoding="utf-8")
    except FileNotFoundError as exc:  # pragma: no cover -- packaging bug
        raise TransferContractError(
            f"No packaged schema orbitopt/schemas/{CONTRACT_SCHEMA_FILE}") from exc
    return json.loads(text)


def _def_schema(name: str) -> dict:
    bundle = _bundle()
    return {"$schema": bundle["$schema"], "$id": bundle["$id"],
            "$defs": bundle["$defs"], "$ref": f"#/$defs/{name}"}


def _version_gate(doc: Any, def_name: str, label: str) -> Mapping[str, Any]:
    if not isinstance(doc, Mapping):
        raise TransferContractError(
            f"{label} document must be a mapping, got {type(doc).__name__}")
    version = doc.get("schema_version")
    if version != CONTRACT_SCHEMA_VERSION:
        raise TransferContractError(
            f"no {label} schema for version {version!r} (this orbitopt implements "
            f"{CONTRACT_SCHEMA_VERSION!r}; see orbitopt/schemas/{CONTRACT_SCHEMA_FILE})")
    if doc.get("artifact_kind") != def_name:
        raise TransferContractError(
            f"{label} document has artifact_kind {doc.get('artifact_kind')!r}, "
            f"expected {def_name!r}")
    try:
        jsonschema.validate(instance=dict(doc), schema=_def_schema(def_name))
    except jsonschema.ValidationError as exc:
        raise TransferContractError(f"{label} document violates {CONTRACT_SCHEMA_FILE}: "
                                     f"{exc.message}") from exc
    return doc


def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TransferContractError(f"{where}: {value!r} is not a number")
    t = float(value)
    if not math.isfinite(t):
        raise TransferContractError(f"{where}: {value!r} is not finite")
    return t


def _pos(value: Any, where: str) -> float:
    t = _finite(value, where)
    if t <= 0.0:
        raise TransferContractError(f"{where}: must be > 0, got {t}")
    return t


def _nonneg(value: Any, where: str) -> float:
    t = _finite(value, where)
    if t < 0.0:
        raise TransferContractError(f"{where}: must be >= 0, got {t}")
    return t


def _bounded(value: Any, lo: float, hi: float, where: str) -> float:
    t = _finite(value, where)
    if not lo <= t <= hi:
        raise TransferContractError(f"{where}: must lie in [{lo}, {hi}], got {t}")
    return t


def _nonempty_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise TransferContractError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _id(value: Any, where: str) -> str:
    name = _nonempty_str(value, where)
    if not _ID_RE.match(name):
        raise TransferContractError(
            f"{where} {name!r}: expected a lowercase identifier matching ^[a-z0-9][a-z0-9._-]*$")
    return name


def _optional(value: Any, where: str, convert):
    return None if value is None else convert(value, where)


def _matches(stored: float, recomputed: float, where: str) -> None:
    if abs(stored - recomputed) > max(DERIVED_MATCH_ATOL, DERIVED_MATCH_RTOL * abs(recomputed)):
        raise TransferContractError(
            f"{where}: stored {stored!r} disagrees with the recomputed {recomputed!r} "
            f"by more than {DERIVED_MATCH_RTOL:g} relative -- derived quantities are "
            "recomputed, not carried")


def _body_name(value: Any, where: str) -> str:
    name = _nonempty_str(value, where)
    if name not in BODY_NAMES:
        raise TransferContractError(
            f"{where} {name!r}: v1.0 carries constants only for {list(BODY_NAMES)}")
    return name


def document_to_json_text(doc: Mapping[str, Any]) -> str:
    """Serialize a contract document as strict JSON: ``allow_nan=False``
    makes a stray ``nan``/``inf`` an error at the boundary, not a
    document no reader downstream can parse."""
    return json.dumps(dict(doc), allow_nan=False)


# ---------------------------------------------------------------------------
# provenance and cited bodies
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Provenance:
    """Who produced an artifact, from which run and upstream artifact."""

    generated_by: str
    run_id: str = ""
    source_artifact_id: str = ""
    notes: str = ""

    def __post_init__(self):
        object.__setattr__(self, "generated_by",
                           _nonempty_str(self.generated_by, "Provenance.generated_by"))
        for name in ("run_id", "source_artifact_id", "notes"):
            if not isinstance(getattr(self, name), str):
                raise TransferContractError(
                    f"Provenance.{name}: expected str, got {getattr(self, name)!r}")

    def to_document(self) -> dict:
        return asdict(self)

    @classmethod
    def from_document(cls, doc: Any, where: str) -> "Provenance":
        if not isinstance(doc, Mapping):
            raise TransferContractError(f"{where}: expected a mapping, got {type(doc).__name__}")
        for key in ("run_id", "source_artifact_id", "notes"):
            if key in doc and not isinstance(doc[key], str):
                raise TransferContractError(f"{where}.{key}: expected str, got {doc[key]!r}")
        return cls(generated_by=_nonempty_str(doc.get("generated_by"), f"{where}.generated_by"),
                   run_id=doc.get("run_id", ""), source_artifact_id=doc.get("source_artifact_id", ""),
                   notes=doc.get("notes", ""))


@dataclass(frozen=True)
class TransferBody:
    """One body by its gravitational parameter and mean radius -- the
    directly measured quantities. Mass alone is never carried."""

    name: str
    gm_km3_s2: float
    radius_km: float

    def __post_init__(self):
        object.__setattr__(self, "name", _body_name(self.name, "TransferBody.name"))
        object.__setattr__(self, "gm_km3_s2", _pos(self.gm_km3_s2, "TransferBody.gm_km3_s2"))
        object.__setattr__(self, "radius_km", _pos(self.radius_km, "TransferBody.radius_km"))

    def to_document(self) -> dict:
        return {"name": self.name, "gm_km3_s2": self.gm_km3_s2, "radius_km": self.radius_km}

    @classmethod
    def from_document(cls, doc: Any, where: str) -> "TransferBody":
        if not isinstance(doc, Mapping):
            raise TransferContractError(f"{where}: expected a mapping, got {type(doc).__name__}")
        return cls(name=_body_name(doc.get("name"), f"{where}.name"),
                   gm_km3_s2=_pos(doc.get("gm_km3_s2"), f"{where}.gm_km3_s2"),
                   radius_km=_pos(doc.get("radius_km"), f"{where}.radius_km"))


def _citation(item: str, provenance: str, source: str, accuracy: str = "",
              as_of: str = "") -> DataSource:
    return DataSource(item=item, provenance=provenance, source=source,
                      accuracy=accuracy, as_of=as_of)


_DE431 = "JPL DE431 masses, NAIF generic kernel gm_de431.tpc"
#: Cited constants, checked against the same kernel as the multibody
#: presets. Mars GM is the DE431 BODY499 value, truncated to 6 decimals.
BODIES: Mapping[str, TransferBody] = {
    "sun": TransferBody("sun", 132712440041.93936, 695700.0),
    "earth": TransferBody("earth", 398600.435513, 6378.137),
    "mars": TransferBody("mars", 42828.3757, 3389.5),
}
BODY_CITATIONS: Mapping[str, tuple] = {
    "sun": (_citation("gm_km3_s2[sun]", "official", f"{_DE431}, BODY10_GM",
                      "GM_Sun 1.3271244004193938e11 km^3/s^2", "2014"),
            _citation("radius_km[sun]", "public_estimate",
                      "NASA fact sheet, mean radius 695700 km", "", "")),
    "earth": (_citation("gm_km3_s2[earth]", "official", f"{_DE431}, BODY399_GM",
                        "GM_Earth 398600.435513 km^3/s^2 (see astro.multibody note "
                        "on its 1.9e-10 relative offset from the DE431 value)", "2014"),
              _citation("radius_km[earth]", "official", "WGS84 equatorial radius",
                        "6378.137 km exact by definition", "")),
    "mars": (_citation("gm_km3_s2[mars]", "official", f"{_DE431}, BODY499_GM",
                       "GM_Mars 42828.3757 km^3/s^2 (6 decimals)", "2014"),
             _citation("radius_km[mars]", "public_estimate",
                       "orbitopt.scenes.builders.mars_transfer / viz.solar_system mean radius",
                       "3389.5 km mean radius", "")),
}


def _citation_tuple(value: Any, where: str = "value_citations") -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TransferContractError(f"{where}: expected a sequence of DataSource, got {value!r}")
    out = []
    for c in value:
        if not isinstance(c, DataSource):
            raise TransferContractError(f"{where}: expected DataSource, got {c!r}")
        if c.provenance not in PROVENANCES:
            raise TransferContractError(f"{where}: provenance {c.provenance!r} not in {PROVENANCES}")
        out.append(c)
    return tuple(out)


# ---------------------------------------------------------------------------
# epochs: MJD2000 UTC is the contract axis; TDB seconds only at the edge
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Epoch:
    """An epoch on the contract axis: MJD2000 UTC days. The value is
    validated against the leap-second table range, so ephemeris
    (TDB) seconds -- of order 1e9 -- are rejected here instead of
    silently moving a mission by millennia."""

    mjd2000_utc: float

    def __post_init__(self):
        t = _finite(self.mjd2000_utc, "Epoch.mjd2000_utc")
        if t < MJD2000_MIN_UTC_DAYS or t > MJD2000_MAX_UTC_DAYS:
            raise TransferContractError(
                f"Epoch.mjd2000_utc {t!r}: outside the supported MJD2000 UTC range "
                f"({MJD2000_MIN_UTC_DAYS}..{MJD2000_MAX_UTC_DAYS}); a value of order 1e9 "
                "is TDB seconds since J2000 -- use Epoch.from_tdb_seconds()")
        object.__setattr__(self, "mjd2000_utc", t)

    @classmethod
    def from_iso_utc(cls, text: Any) -> "Epoch":
        """Parse an ISO-8601 UTC instant (``Z`` or ``+00:00``; a bare
        date means 00:00 UTC). A non-UTC offset is rejected -- the
        contract axis is UTC, and silently converting a local label
        is how epochs drift."""
        from datetime import datetime
        if not isinstance(text, str) or not text.strip():
            raise TransferContractError(f"Epoch.from_iso_utc: expected ISO-8601 string, got {text!r}")
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise TransferContractError(f"Epoch.from_iso_utc: {text!r} is not ISO-8601") from exc
        if dt.tzinfo is not None and dt.utcoffset().total_seconds() != 0.0:
            raise TransferContractError(
                f"Epoch.from_iso_utc: {text!r} is not UTC; the contract epoch axis is UTC")
        return cls(utc_datetime_to_mjd2000(dt))

    @classmethod
    def from_tdb_seconds(cls, tdb_seconds: Any) -> "Epoch":
        """TDB seconds since J2000.0 (the SPICE/tudatpy ephemeris
        argument) -> contract epoch."""
        et = _finite(tdb_seconds, "Epoch.from_tdb_seconds")
        try:
            mjd = tdb_seconds_to_utc_mjd2000(et)
        except ValueError as exc:
            raise TransferContractError(f"Epoch.from_tdb_seconds: {exc}") from exc
        return cls(mjd)

    def to_tdb_seconds(self) -> float:
        """This epoch as TDB seconds since J2000.0 (leap-second aware)."""
        return utc_mjd2000_to_tdb_seconds(self.mjd2000_utc)

    def to_iso_utc(self) -> str:
        """ISO-8601 UTC instant of this epoch (millisecond resolution)."""
        return mjd2000_to_utc_datetime(self.mjd2000_utc).isoformat().replace("+00:00", "Z")

    def plus_days(self, days: Any) -> "Epoch":
        """This epoch shifted by ``days`` (any real; may be negative)."""
        return Epoch(self.mjd2000_utc + _finite(days, "Epoch.plus_days: days"))

    def to_document(self) -> float:
        """The bare MJD2000 UTC number a window/epoch field carries."""
        return self.mjd2000_utc


# ---------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransferFrame:
    """A typed frame contract: inertial kind plus the body the origin
    rides. ``origin == "sun"`` is heliocentric; a planet origin is
    body-centred with axes parallel to the inertial frame."""

    kind: str
    origin: str

    def __post_init__(self):
        if self.kind not in FRAME_KINDS:
            raise TransferContractError(
                f"TransferFrame.kind {self.kind!r}: expected one of {list(FRAME_KINDS)}")
        object.__setattr__(self, "origin", _body_name(self.origin, "TransferFrame.origin"))
        if self.kind == FRAME_IAU_BODY_FIXED and self.origin == "sun":
            raise TransferContractError(
                "TransferFrame: IAU_BODY_FIXED is a planet/moon frame; the Sun has no "
                "IAU frame in the standard PCK kernels used by orbitopt")

    @classmethod
    def heliocentric_eclipj2000(cls) -> "TransferFrame":
        """The contract heliocentric propagation frame."""
        return cls(FRAME_ECLIPJ2000, "sun")

    @classmethod
    def body_centred(cls, body: Any, kind: str = FRAME_ECLIPJ2000) -> "TransferFrame":
        """A body-centred inertial frame (axes parallel to ``kind``)."""
        return cls(kind, _body_name(body, "TransferFrame.body_centred: body"))

    @property
    def inertial(self) -> bool:
        return self.kind in INERTIAL_FRAME_KINDS

    @property
    def heliocentric(self) -> bool:
        return self.origin == "sun"

    def to_document(self) -> dict:
        return {"kind": self.kind, "origin": self.origin}

    @classmethod
    def from_document(cls, doc: Any, where: str) -> "TransferFrame":
        if not isinstance(doc, Mapping):
            raise TransferContractError(f"{where}: expected a mapping, got {type(doc).__name__}")
        return cls(kind=_nonempty_str(doc.get("kind"), f"{where}.kind"),
                   origin=_body_name(doc.get("origin"), f"{where}.origin"))


# ---------------------------------------------------------------------------
# windows
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpochWindow:
    """An inclusive ``[start, end]`` epoch interval. ``kind`` only
    labels it (``"departure"`` / ``"arrival"``) for error messages;
    the algebra is shared."""

    start: Epoch
    end: Epoch
    grid_step_days: "float | None" = None
    kind: str = "window"

    def __post_init__(self):
        if not isinstance(self.start, Epoch) or not isinstance(self.end, Epoch):
            raise TransferContractError(f"{self.kind} window: start/end must be Epoch")
        if not self.end.mjd2000_utc > self.start.mjd2000_utc:
            raise TransferContractError(
                f"{self.kind} window: end {self.end.mjd2000_utc!r} must be > start "
                f"{self.start.mjd2000_utc!r} (windows are inclusive, non-degenerate)")
        if self.grid_step_days is not None:
            step = _pos(self.grid_step_days, f"{self.kind} window grid_step_days")
            if step > self.duration_days:
                raise TransferContractError(
                    f"{self.kind} window: grid_step_days {step} exceeds window duration "
                    f"{self.duration_days} days")
            object.__setattr__(self, "grid_step_days", step)

    @property
    def duration_days(self) -> float:
        return self.end.mjd2000_utc - self.start.mjd2000_utc

    def contains(self, epoch: Epoch) -> bool:
        """Inclusive membership: both endpoints count as inside."""
        if not isinstance(epoch, Epoch):
            raise TransferContractError(f"{self.kind} window.contains: expected Epoch, got {epoch!r}")
        return self.start.mjd2000_utc <= epoch.mjd2000_utc <= self.end.mjd2000_utc

    def grid_epochs(self) -> tuple:
        """The screening grid: start, start+step, ..., last epoch <= end.
        Requires ``grid_step_days``; a grid is a search choice, never
        implied by the window alone."""
        if self.grid_step_days is None:
            raise TransferContractError(
                f"{self.kind} window: no grid_step_days -- call grid_epochs() only on a gridded window")
        n = int(math.floor(self.duration_days / self.grid_step_days + 1e-12))
        end_mjd = self.end.mjd2000_utc
        out = []
        for i in range(n + 1):
            mjd = self.start.mjd2000_utc + i * self.grid_step_days
            if i == n and mjd > end_mjd:
                mjd = end_mjd
            out.append(Epoch(mjd))
        return tuple(out)

    def to_document(self) -> dict:
        doc = {"start_mjd2000_utc": self.start.mjd2000_utc,
               "end_mjd2000_utc": self.end.mjd2000_utc}
        if self.grid_step_days is not None:
            doc["grid_step_days"] = self.grid_step_days
        return doc

    @classmethod
    def from_document(cls, doc: Any, where: str, kind: str) -> "EpochWindow":
        if not isinstance(doc, Mapping):
            raise TransferContractError(f"{where}: expected a mapping, got {type(doc).__name__}")
        return cls(start=Epoch(_finite(doc.get("start_mjd2000_utc"), f"{where}.start_mjd2000_utc")),
                   end=Epoch(_finite(doc.get("end_mjd2000_utc"), f"{where}.end_mjd2000_utc")),
                   grid_step_days=_optional(doc.get("grid_step_days"), f"{where}.grid_step_days", _pos),
                   kind=kind)


# ---------------------------------------------------------------------------
# constraints
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DepartureConstraints:
    """Upper bounds on the departure asymptote. Omitted = unconstrained."""

    max_c3_km2_s2: "float | None" = None
    max_vinf_km_s: "float | None" = None
    max_dla_deg: "float | None" = None

    def __post_init__(self):
        for name in ("max_c3_km2_s2", "max_vinf_km_s"):
            v = getattr(self, name)
            if v is not None:
                object.__setattr__(self, name, _pos(v, f"DepartureConstraints.{name}"))
        if self.max_dla_deg is not None:
            object.__setattr__(self, "max_dla_deg",
                               _bounded(self.max_dla_deg, 0.0, 90.0, "DepartureConstraints.max_dla_deg"))

    def to_document(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_document(cls, doc: Any, where: str) -> "DepartureConstraints":
        if not isinstance(doc, Mapping):
            raise TransferContractError(f"{where}: expected a mapping, got {type(doc).__name__}")
        return cls(max_c3_km2_s2=_optional(doc.get("max_c3_km2_s2"), f"{where}.max_c3_km2_s2", _pos),
                   max_vinf_km_s=_optional(doc.get("max_vinf_km_s"), f"{where}.max_vinf_km_s", _pos),
                   max_dla_deg=_optional(doc.get("max_dla_deg"), f"{where}.max_dla_deg",
                                        lambda v, w: _bounded(v, 0.0, 90.0, w)))


@dataclass(frozen=True)
class ArrivalConstraints:
    """Bounds on the arrival asymptote and capture periapsis."""

    max_vinf_km_s: "float | None" = None
    min_periapsis_altitude_km: "float | None" = None
    target_periapsis_radius_km: "float | None" = None

    def __post_init__(self):
        for name, conv in (("max_vinf_km_s", _pos),
                           ("min_periapsis_altitude_km", _nonneg),
                           ("target_periapsis_radius_km", _pos)):
            v = getattr(self, name)
            if v is not None:
                object.__setattr__(self, name, conv(v, f"ArrivalConstraints.{name}"))

    def to_document(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_document(cls, doc: Any, where: str) -> "ArrivalConstraints":
        if not isinstance(doc, Mapping):
            raise TransferContractError(f"{where}: expected a mapping, got {type(doc).__name__}")
        return cls(max_vinf_km_s=_optional(doc.get("max_vinf_km_s"), f"{where}.max_vinf_km_s", _pos),
                   min_periapsis_altitude_km=_optional(
                       doc.get("min_periapsis_altitude_km"), f"{where}.min_periapsis_altitude_km", _nonneg),
                   target_periapsis_radius_km=_optional(
                       doc.get("target_periapsis_radius_km"), f"{where}.target_periapsis_radius_km", _pos))


@dataclass(frozen=True)
class TransferConstraints:
    """Bounds on the cruise itself. ``min_tof_days < max_tof_days``
    when both are present -- an empty TOF interval is a bug, not an
    infeasible search."""

    min_tof_days: "float | None" = None
    max_tof_days: "float | None" = None
    max_delta_v_km_s: "float | None" = None
    max_inclination_deg: "float | None" = None

    def __post_init__(self):
        for name, conv in (("min_tof_days", _pos), ("max_tof_days", _pos),
                           ("max_delta_v_km_s", _nonneg)):
            v = getattr(self, name)
            if v is not None:
                object.__setattr__(self, name, conv(v, f"TransferConstraints.{name}"))
        if self.max_inclination_deg is not None:
            object.__setattr__(self, "max_inclination_deg",
                               _bounded(self.max_inclination_deg, 0.0, 180.0,
                                        "TransferConstraints.max_inclination_deg"))
        if (self.min_tof_days is not None and self.max_tof_days is not None
                and not self.min_tof_days < self.max_tof_days):
            raise TransferContractError(
                f"TransferConstraints: min_tof_days {self.min_tof_days} must be < "
                f"max_tof_days {self.max_tof_days}")

    def to_document(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_document(cls, doc: Any, where: str) -> "TransferConstraints":
        if not isinstance(doc, Mapping):
            raise TransferContractError(f"{where}: expected a mapping, got {type(doc).__name__}")
        return cls(min_tof_days=_optional(doc.get("min_tof_days"), f"{where}.min_tof_days", _pos),
                   max_tof_days=_optional(doc.get("max_tof_days"), f"{where}.max_tof_days", _pos),
                   max_delta_v_km_s=_optional(doc.get("max_delta_v_km_s"),
                                              f"{where}.max_delta_v_km_s", _nonneg),
                   max_inclination_deg=_optional(
                       doc.get("max_inclination_deg"), f"{where}.max_inclination_deg",
                       lambda v, w: _bounded(v, 0.0, 180.0, w)))


@dataclass(frozen=True)
class Constraints:
    """The three constraint groups of a request. Empty groups are
    allowed (a pure window scan); the document omits empty groups."""

    departure: DepartureConstraints = field(default_factory=DepartureConstraints)
    arrival: ArrivalConstraints = field(default_factory=ArrivalConstraints)
    transfer: TransferConstraints = field(default_factory=TransferConstraints)

    def __post_init__(self):
        for name, cls in (("departure", DepartureConstraints),
                          ("arrival", ArrivalConstraints),
                          ("transfer", TransferConstraints)):
            if not isinstance(getattr(self, name), cls):
                raise TransferContractError(f"Constraints.{name} must be a {cls.__name__}")

    def to_document(self) -> dict:
        doc = {}
        for name in ("departure", "arrival", "transfer"):
            fragment = getattr(self, name).to_document()
            if fragment:
                doc[name] = fragment
        return doc

    @classmethod
    def from_document(cls, doc: Any, where: str) -> "Constraints":
        if not isinstance(doc, Mapping):
            raise TransferContractError(f"{where}: expected a mapping, got {type(doc).__name__}")
        return cls(departure=DepartureConstraints.from_document(doc.get("departure", {}),
                                                                f"{where}.departure"),
                   arrival=ArrivalConstraints.from_document(doc.get("arrival", {}),
                                                            f"{where}.arrival"),
                   transfer=TransferConstraints.from_document(doc.get("transfer", {}),
                                                              f"{where}.transfer"))


# ---------------------------------------------------------------------------
# observables
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservableSpec:
    """One registry entry: the only name/unit/stage a candidate may
    report for this quantity."""

    name: str
    unit: str
    stage: str
    description: str

    def __post_init__(self):
        _nonempty_str(self.name, "ObservableSpec.name")
        _nonempty_str(self.unit, "ObservableSpec.unit")
        if self.stage not in OBSERVABLE_STAGES:
            raise TransferContractError(
                f"ObservableSpec {self.name!r}: stage {self.stage!r} not in {OBSERVABLE_STAGES}")


OBSERVABLES: Mapping[str, ObservableSpec] = {
    spec.name: spec for spec in (
        ObservableSpec("departure_vinf_km_s", "km/s", "departure",
                       "Departure excess velocity magnitude, heliocentric."),
        ObservableSpec("departure_c3_km2_s2", "km^2/s^2", "departure",
                       "Departure C3; derived as departure_vinf_km_s^2."),
        ObservableSpec("departure_dla_deg", "deg", "departure",
                       "Departure asymptote declination (launch asymptote)."),
        ObservableSpec("time_of_flight_days", "d", "transfer",
                       "Departure-to-arrival duration."),
        ObservableSpec("delta_v_km_s", "km/s", "transfer",
                       "Total impulsive manoeuvre budget claimed for the arc."),
        ObservableSpec("arrival_vinf_km_s", "km/s", "arrival",
                       "Arrival excess velocity magnitude, destination-centred."),
        ObservableSpec("arrival_periapsis_km", "km", "arrival",
                       "Radius from destination centre at arrival periapsis."),
    )
}


def observable_spec(name: Any) -> ObservableSpec:
    """The registry entry for ``name``, or TransferContractError."""
    if not isinstance(name, str) or name not in OBSERVABLES:
        raise TransferContractError(
            f"observable {name!r}: not in the registry {sorted(OBSERVABLES)}")
    return OBSERVABLES[name]


def observable_applicable(name: Any, stage: Any) -> bool:
    """True iff ``name`` is a registry observable for ``stage``."""
    try:
        return observable_spec(name).stage == stage
    except TransferContractError:
        return False


@dataclass(frozen=True)
class Observable:
    """One reported observable value, checked against the registry
    on construction: known name, registry unit, registry stage."""

    name: str
    value: float
    unit: str
    stage: "str | None" = None

    def __post_init__(self):
        spec = observable_spec(self.name)
        object.__setattr__(self, "value", _finite(self.value, f"Observable {self.name}.value"))
        if self.unit != spec.unit:
            raise TransferContractError(
                f"Observable {self.name!r}: unit {self.unit!r} != registry unit {spec.unit!r}")
        if self.stage is not None and self.stage != spec.stage:
            raise TransferContractError(
                f"Observable {self.name!r}: stage {self.stage!r} != registry stage {spec.stage!r}")

    @property
    def registry_stage(self) -> str:
        return OBSERVABLES[self.name].stage

    def to_document(self) -> dict:
        doc = {"name": self.name, "value": self.value, "unit": self.unit}
        if self.stage is not None:
            doc["stage"] = self.stage
        return doc

    @classmethod
    def from_document(cls, doc: Any, where: str) -> "Observable":
        if not isinstance(doc, Mapping):
            raise TransferContractError(f"{where}: expected a mapping, got {type(doc).__name__}")
        return cls(name=_nonempty_str(doc.get("name"), f"{where}.name"),
                   value=_finite(doc.get("value"), f"{where}.value"),
                   unit=_nonempty_str(doc.get("unit"), f"{where}.unit"),
                   stage=doc.get("stage"))


# ---------------------------------------------------------------------------
# the request
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransferRequest:
    """A typed transfer question: qualified pair, windows, frames,
    constraints. The bodies are the contract's cited constants
    (looked up by name -- a request never carries its own GM)."""

    request_id: str
    origin: str
    destination: str
    departure_window: EpochWindow
    arrival_window: EpochWindow
    heliocentric_frame: TransferFrame
    departure_frame: TransferFrame
    arrival_frame: TransferFrame
    constraints: Constraints = field(default_factory=Constraints)
    value_citations: tuple = field(default_factory=tuple)
    provenance: Provenance = field(
        default_factory=lambda: Provenance("orbitopt.astro.transfer"))

    def __post_init__(self):
        object.__setattr__(self, "request_id", _id(self.request_id, "TransferRequest.request_id"))
        object.__setattr__(self, "origin", _body_name(self.origin, "TransferRequest.origin"))
        object.__setattr__(self, "destination",
                           _body_name(self.destination, "TransferRequest.destination"))
        if self.origin == self.destination:
            raise TransferContractError(
                f"TransferRequest {self.request_id}: origin and destination are both "
                f"{self.origin!r} -- a transfer needs two distinct bodies")
        if (self.origin, self.destination) not in QUALIFIED_PAIRS:
            raise TransferContractError(
                f"TransferRequest {self.request_id}: {self.origin} -> {self.destination} is "
                f"not qualified in v1.0 (qualified: {list(QUALIFIED_PAIRS)}); expand "
                "destinations only by a qualification task")
        for name in ("departure_window", "arrival_window"):
            if not isinstance(getattr(self, name), EpochWindow):
                raise TransferContractError(f"TransferRequest.{name} must be an EpochWindow")
        # Frame discipline: heliocentric propagation is ECLIPJ2000/Sun;
        # endpoint states are inertial, body-centred on their own body.
        hf = self.heliocentric_frame
        if not isinstance(hf, TransferFrame) or not hf.heliocentric or hf.kind != FRAME_ECLIPJ2000:
            raise TransferContractError(
                f"TransferRequest.heliocentric_frame {hf!r}: must be ECLIPJ2000, Sun-centred")
        for name, body in (("departure_frame", self.origin), ("arrival_frame", self.destination)):
            fr = getattr(self, name)
            if not isinstance(fr, TransferFrame) or not fr.inertial or fr.origin != body:
                raise TransferContractError(
                    f"TransferRequest.{name} {fr!r}: must be an inertial frame centred on "
                    f"{body!r} (IAU_BODY_FIXED is rotating and never valid for transfer states)")
        if not isinstance(self.constraints, Constraints):
            raise TransferContractError("TransferRequest.constraints must be a Constraints")
        object.__setattr__(self, "value_citations",
                           _citation_tuple(self.value_citations))
        if not isinstance(self.provenance, Provenance):
            raise TransferContractError("TransferRequest.provenance must be a Provenance")

    # -- cited constants ----------------------------------------------------

    @property
    def origin_body(self) -> TransferBody:
        return BODIES[self.origin]

    @property
    def destination_body(self) -> TransferBody:
        return BODIES[self.destination]

    # -- documents ----------------------------------------------------------

    def to_document(self) -> dict:
        doc = {
            "schema_version": CONTRACT_SCHEMA_VERSION,
            "artifact_kind": "transfer_request",
            "request_id": self.request_id,
            "origin": self.origin_body.to_document(),
            "destination": self.destination_body.to_document(),
            "departure_window": self.departure_window.to_document(),
            "arrival_window": self.arrival_window.to_document(),
            "heliocentric_frame": self.heliocentric_frame.to_document(),
            "departure_frame": self.departure_frame.to_document(),
            "arrival_frame": self.arrival_frame.to_document(),
            "constraints": self.constraints.to_document(),
            "provenance": self.provenance.to_document(),
        }
        if self.value_citations:
            doc["value_citations"] = [asdict(c) for c in self.value_citations]
        return doc

    @classmethod
    def from_document(cls, doc: Any) -> "TransferRequest":
        """Parse/validate a request: schema first, then the algebra the
        schema cannot state -- qualified pair, frame discipline, and
        cited body constants recomputed from the BODIES registry (a
        document carrying a different Earth GM is rejected)."""
        gated = _version_gate(doc, "transfer_request", "transfer_request")
        origin = TransferBody.from_document(gated["origin"], "transfer_request.origin")
        destination = TransferBody.from_document(gated["destination"],
                                                 "transfer_request.destination")
        for parsed, registry_name in ((origin, origin.name), (destination, destination.name)):
            expected = BODIES[registry_name]
            if parsed != expected:
                raise TransferContractError(
                    f"transfer_request: {registry_name} constants {parsed!r} disagree with "
                    f"the cited BODIES registry {expected!r} -- body constants are cited, "
                    "not carried")
        return cls(
            request_id=_id(gated["request_id"], "transfer_request.request_id"),
            origin=origin.name,
            destination=destination.name,
            departure_window=EpochWindow.from_document(
                gated["departure_window"], "transfer_request.departure_window", "departure"),
            arrival_window=EpochWindow.from_document(
                gated["arrival_window"], "transfer_request.arrival_window", "arrival"),
            heliocentric_frame=TransferFrame.from_document(
                gated["heliocentric_frame"], "transfer_request.heliocentric_frame"),
            departure_frame=TransferFrame.from_document(
                gated["departure_frame"], "transfer_request.departure_frame"),
            arrival_frame=TransferFrame.from_document(
                gated["arrival_frame"], "transfer_request.arrival_frame"),
            constraints=Constraints.from_document(gated["constraints"],
                                                  "transfer_request.constraints"),
            value_citations=_citation_tuple([
                DataSource(item=c["item"], provenance=c["provenance"], source=c["source"],
                           accuracy=str(c.get("accuracy", "")), as_of=str(c.get("as_of", "")))
                for c in gated.get("value_citations", [])]),
            provenance=Provenance.from_document(gated["provenance"],
                                                "transfer_request.provenance"),
        )


def preset_request(request_id: str = "earth-mars") -> TransferRequest:
    """The built-in Earth->Mars screening request: the Hohmann-class
    window and TOF range of ``orbitopt.scenes.builders.mars_transfer`` (2026-09-01
    to 2027-02-01, 130-320 days), Mars capture periapsis aim point
    500 km altitude, and a 100 km minimum periapsis altitude. The
    returned request cites the BODIES constants; nothing here is a
    search result."""
    return TransferRequest(
        request_id=request_id,
        origin="earth",
        destination="mars",
        departure_window=EpochWindow(Epoch.from_iso_utc("2026-09-01"),
                                     Epoch.from_iso_utc("2027-02-01"), kind="departure"),
        arrival_window=EpochWindow(Epoch.from_iso_utc("2026-12-01"),
                                   Epoch.from_iso_utc("2028-02-01"), kind="arrival"),
        heliocentric_frame=TransferFrame.heliocentric_eclipj2000(),
        departure_frame=TransferFrame.body_centred("earth"),
        arrival_frame=TransferFrame.body_centred("mars"),
        constraints=Constraints(
            departure=DepartureConstraints(max_c3_km2_s2=36.0, max_vinf_km_s=6.0),
            arrival=ArrivalConstraints(
                max_vinf_km_s=6.0, min_periapsis_altitude_km=100.0,
                target_periapsis_radius_km=BODIES["mars"].radius_km + 500.0),
            transfer=TransferConstraints(min_tof_days=130.0, max_tof_days=320.0)),
        value_citations=BODY_CITATIONS["earth"] + BODY_CITATIONS["mars"],
        provenance=Provenance("orbitopt.astro.transfer.preset_request"))


# ---------------------------------------------------------------------------
# the candidate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransferCandidate:
    """One screened arc against a request. Derived quantities
    (``arrival_epoch``, ``c3_km2_s2``) are properties, never inputs."""

    candidate_id: str
    request_id: str
    departure_epoch: Epoch
    tof_days: float
    departure_vinf_km_s: float
    arrival_vinf_km_s: float
    delta_v_km_s: float
    arrival_periapsis_km: float
    frame: TransferFrame = field(default_factory=TransferFrame.heliocentric_eclipj2000)
    departure_dla_deg: "float | None" = None
    observables: tuple = ()
    provenance: Provenance = field(
        default_factory=lambda: Provenance("orbitopt.astro.transfer"))

    def __post_init__(self):
        object.__setattr__(self, "candidate_id", _id(self.candidate_id, "TransferCandidate.candidate_id"))
        object.__setattr__(self, "request_id", _id(self.request_id, "TransferCandidate.request_id"))
        if not isinstance(self.departure_epoch, Epoch):
            raise TransferContractError("TransferCandidate.departure_epoch must be an Epoch")
        object.__setattr__(self, "tof_days", _pos(self.tof_days, "TransferCandidate.tof_days"))
        object.__setattr__(self, "departure_vinf_km_s",
                           _pos(self.departure_vinf_km_s, "TransferCandidate.departure_vinf_km_s"))
        object.__setattr__(self, "arrival_vinf_km_s",
                           _pos(self.arrival_vinf_km_s, "TransferCandidate.arrival_vinf_km_s"))
        object.__setattr__(self, "delta_v_km_s",
                           _nonneg(self.delta_v_km_s, "TransferCandidate.delta_v_km_s"))
        object.__setattr__(self, "arrival_periapsis_km",
                           _pos(self.arrival_periapsis_km, "TransferCandidate.arrival_periapsis_km"))
        if not isinstance(self.frame, TransferFrame) or not self.frame.heliocentric \
                or self.frame.kind != FRAME_ECLIPJ2000:
            raise TransferContractError(
                f"TransferCandidate.frame {self.frame!r}: must be ECLIPJ2000, Sun-centred")
        if self.departure_dla_deg is not None:
            object.__setattr__(self, "departure_dla_deg",
                               _bounded(self.departure_dla_deg, -90.0, 90.0,
                                        "TransferCandidate.departure_dla_deg"))
        obs = tuple(self.observables)
        for o in obs:
            if not isinstance(o, Observable):
                raise TransferContractError(f"TransferCandidate.observables: expected Observable, got {o!r}")
        names = [o.name for o in obs]
        if len(set(names)) != len(names):
            raise TransferContractError(
                f"TransferCandidate.observables: duplicate observable names {names}")
        # An observable that duplicates a candidate field must agree
        # with it; an observable is a report, not a second source.
        field_for = {"departure_vinf_km_s": self.departure_vinf_km_s,
                     "departure_c3_km2_s2": self.c3_km2_s2,
                     "departure_dla_deg": self.departure_dla_deg,
                     "time_of_flight_days": self.tof_days,
                     "delta_v_km_s": self.delta_v_km_s,
                     "arrival_vinf_km_s": self.arrival_vinf_km_s,
                     "arrival_periapsis_km": self.arrival_periapsis_km}
        for o in obs:
            expected = field_for[o.name]
            if expected is None:
                raise TransferContractError(
                    f"TransferCandidate.observables[{o.name}]: reported without the "
                    f"corresponding candidate field set")
            _matches(o.value, expected, f"TransferCandidate.observables[{o.name}]")
        object.__setattr__(self, "observables", obs)
        if not isinstance(self.provenance, Provenance):
            raise TransferContractError("TransferCandidate.provenance must be a Provenance")
        # Validate that derived arrival_epoch lies within the supported MJD2000 UTC range.
        _ = self.arrival_epoch

    # -- derived quantities: the single source of truth ---------------------

    @property
    def arrival_epoch(self) -> Epoch:
        """Derived arrival epoch: departure + time of flight."""
        return self.departure_epoch.plus_days(self.tof_days)

    @property
    def c3_km2_s2(self) -> float:
        """Derived departure C3: ``v_inf**2``."""
        return self.departure_vinf_km_s ** 2

    def to_document(self) -> dict:
        doc = {
            "schema_version": CONTRACT_SCHEMA_VERSION,
            "artifact_kind": "transfer_candidate",
            "candidate_id": self.candidate_id,
            "request_id": self.request_id,
            "departure_epoch_mjd2000_utc": self.departure_epoch.mjd2000_utc,
            "tof_days": self.tof_days,
            "arrival_epoch_mjd2000_utc": self.arrival_epoch.mjd2000_utc,
            "departure_vinf_km_s": self.departure_vinf_km_s,
            "arrival_vinf_km_s": self.arrival_vinf_km_s,
            "c3_km2_s2": self.c3_km2_s2,
            "delta_v_km_s": self.delta_v_km_s,
            "arrival_periapsis_km": self.arrival_periapsis_km,
            "frame": self.frame.to_document(),
            "provenance": self.provenance.to_document(),
        }
        if self.departure_dla_deg is not None:
            doc["departure_dla_deg"] = self.departure_dla_deg
        if self.observables:
            doc["observables"] = [o.to_document() for o in self.observables]
        return doc

    @classmethod
    def from_document(cls, doc: Any) -> "TransferCandidate":
        """Parse/validate a candidate: schema first, then recompute
        the derived arrival epoch and C3 (a lying document is
        rejected)."""
        gated = _version_gate(doc, "transfer_candidate", "transfer_candidate")
        departure = Epoch(_finite(gated["departure_epoch_mjd2000_utc"],
                                  "transfer_candidate.departure_epoch_mjd2000_utc"))
        candidate = cls(
            candidate_id=_id(gated["candidate_id"], "transfer_candidate.candidate_id"),
            request_id=_id(gated["request_id"], "transfer_candidate.request_id"),
            departure_epoch=departure,
            tof_days=_pos(gated["tof_days"], "transfer_candidate.tof_days"),
            departure_vinf_km_s=_pos(gated["departure_vinf_km_s"],
                                     "transfer_candidate.departure_vinf_km_s"),
            arrival_vinf_km_s=_pos(gated["arrival_vinf_km_s"],
                                   "transfer_candidate.arrival_vinf_km_s"),
            delta_v_km_s=_nonneg(gated["delta_v_km_s"], "transfer_candidate.delta_v_km_s"),
            arrival_periapsis_km=_pos(gated["arrival_periapsis_km"],
                                      "transfer_candidate.arrival_periapsis_km"),
            frame=TransferFrame.from_document(gated["frame"], "transfer_candidate.frame"),
            departure_dla_deg=_optional(gated.get("departure_dla_deg"),
                                        "transfer_candidate.departure_dla_deg",
                                        lambda v, w: _bounded(v, -90.0, 90.0, w)),
            observables=tuple(Observable.from_document(o, f"transfer_candidate.observables[{i}]")
                              for i, o in enumerate(gated.get("observables", []))),
            provenance=Provenance.from_document(gated["provenance"],
                                                "transfer_candidate.provenance"),
        )
        _matches(_finite(gated["arrival_epoch_mjd2000_utc"],
                         "transfer_candidate.arrival_epoch_mjd2000_utc"),
                 candidate.arrival_epoch.mjd2000_utc, "transfer_candidate.arrival_epoch")
        _matches(_finite(gated["c3_km2_s2"], "transfer_candidate.c3_km2_s2"),
                 candidate.c3_km2_s2, "transfer_candidate.c3_km2_s2")
        return candidate


# ---------------------------------------------------------------------------
# assessment: a candidate against its request
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConstraintViolation:
    """One binding constraint a candidate breaks. ``constraint`` is a
    dotted path (e.g. ``"departure.max_vinf_km_s"``); ``limit`` and
    ``actual`` are in the constraint's own units."""

    constraint: str
    limit: float
    actual: float
    detail: str = ""

    def __post_init__(self):
        _nonempty_str(self.constraint, "ConstraintViolation.constraint")
        object.__setattr__(self, "limit", _finite(self.limit, "ConstraintViolation.limit"))
        object.__setattr__(self, "actual", _finite(self.actual, "ConstraintViolation.actual"))

    def to_document(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CandidateAssessment:
    """The result of :func:`assess_candidate`: feasible iff there are
    no violations. Violations are ordered departure, cruise, arrival
    so a screen can report the first failure deterministically."""

    candidate_id: str
    request_id: str
    violations: tuple = ()

    def __post_init__(self):
        if not isinstance(self.violations, tuple):
            object.__setattr__(self, "violations", tuple(self.violations))
        for v in self.violations:
            if not isinstance(v, ConstraintViolation):
                raise TransferContractError(f"CandidateAssessment.violations: expected ConstraintViolation, got {v!r}")

    @property
    def feasible(self) -> bool:
        return not self.violations

    def to_document(self) -> dict:
        return {"candidate_id": self.candidate_id, "request_id": self.request_id,
                "feasible": self.feasible,
                "violations": [v.to_document() for v in self.violations]}


def _check_bound(violations: list, name: str, limit, actual: float) -> None:
    if limit is not None and actual > limit:
        violations.append(ConstraintViolation(name, limit, actual,
                                              f"{actual} exceeds limit {limit}"))


def assess_candidate(candidate: TransferCandidate, request: TransferRequest) -> CandidateAssessment:
    """Check ``candidate`` against ``request``: window membership,
    TOF bounds, departure/arrival/cruise bounds, and the periapsis
    floor above the destination radius. Pure: returns violations,
    never raises for an infeasible candidate -- only for a
    mismatched ``request_id`` or wrong-typed operands."""
    if not isinstance(candidate, TransferCandidate) or not isinstance(request, TransferRequest):
        raise TransferContractError("assess_candidate: expected a TransferCandidate and a TransferRequest")
    if candidate.request_id != request.request_id:
        raise TransferContractError(
            f"assess_candidate: candidate {candidate.candidate_id} is for request "
            f"{candidate.request_id!r}, not {request.request_id!r}")
    violations: list = []
    dep, arr, tr = request.constraints.departure, request.constraints.arrival, request.constraints.transfer
    # departure: window, then asymptote bounds
    if not request.departure_window.contains(candidate.departure_epoch):
        dep_limit = (request.departure_window.start.mjd2000_utc
                     if candidate.departure_epoch.mjd2000_utc < request.departure_window.start.mjd2000_utc
                     else request.departure_window.end.mjd2000_utc)
        violations.append(ConstraintViolation(
            "departure_window", dep_limit,
            candidate.departure_epoch.mjd2000_utc,
            f"departure {candidate.departure_epoch.to_iso_utc()} outside "
            f"[{request.departure_window.start.to_iso_utc()}, "
            f"{request.departure_window.end.to_iso_utc()}] (inclusive)"))
    _check_bound(violations, "departure.max_c3_km2_s2", dep.max_c3_km2_s2, candidate.c3_km2_s2)
    _check_bound(violations, "departure.max_vinf_km_s", dep.max_vinf_km_s, candidate.departure_vinf_km_s)
    if dep.max_dla_deg is not None:
        if candidate.departure_dla_deg is None:
            raise TransferContractError(
                f"assess_candidate: request binds departure.max_dla_deg={dep.max_dla_deg} deg "
                f"but candidate {candidate.candidate_id} omits departure_dla_deg")
        if abs(candidate.departure_dla_deg) > dep.max_dla_deg:
            violations.append(ConstraintViolation("departure.max_dla_deg", dep.max_dla_deg,
                                                  abs(candidate.departure_dla_deg),
                                                  f"|DLA| {abs(candidate.departure_dla_deg)} deg exceeds "
                                                  f"{dep.max_dla_deg} deg"))
    # cruise: TOF bounds, delta-v budget
    if tr.max_inclination_deg is not None:
        raise TransferContractError(
            f"assess_candidate: request binds transfer.max_inclination_deg={tr.max_inclination_deg} deg "
            "but v1.0 TransferCandidate carries no transfer inclination to assess it")
    _check_bound(violations, "transfer.max_tof_days", tr.max_tof_days, candidate.tof_days)
    if tr.min_tof_days is not None and candidate.tof_days < tr.min_tof_days:
        violations.append(ConstraintViolation("transfer.min_tof_days", tr.min_tof_days,
                                              candidate.tof_days,
                                              f"tof {candidate.tof_days} d below minimum {tr.min_tof_days} d"))
    _check_bound(violations, "transfer.max_delta_v_km_s", tr.max_delta_v_km_s, candidate.delta_v_km_s)
    # arrival: window, then asymptote / periapsis bounds
    if not request.arrival_window.contains(candidate.arrival_epoch):
        arr_limit = (request.arrival_window.start.mjd2000_utc
                     if candidate.arrival_epoch.mjd2000_utc < request.arrival_window.start.mjd2000_utc
                     else request.arrival_window.end.mjd2000_utc)
        violations.append(ConstraintViolation(
            "arrival_window", arr_limit,
            candidate.arrival_epoch.mjd2000_utc,
            f"arrival {candidate.arrival_epoch.to_iso_utc()} outside "
            f"[{request.arrival_window.start.to_iso_utc()}, "
            f"{request.arrival_window.end.to_iso_utc()}] (inclusive)"))
    _check_bound(violations, "arrival.max_vinf_km_s", arr.max_vinf_km_s, candidate.arrival_vinf_km_s)
    if arr.min_periapsis_altitude_km is not None:
        altitude = candidate.arrival_periapsis_km - request.destination_body.radius_km
        if altitude < arr.min_periapsis_altitude_km:
            violations.append(ConstraintViolation(
                "arrival.min_periapsis_altitude_km", arr.min_periapsis_altitude_km, altitude,
                f"periapsis altitude {altitude} km below minimum "
                f"{arr.min_periapsis_altitude_km} km (radius {request.destination_body.radius_km} km)"))
    return CandidateAssessment(candidate.candidate_id, request.request_id, tuple(violations))


__all__ = [
    "ARTIFACT_KINDS", "BODY_CITATIONS", "BODIES", "BODY_NAMES", "CONTRACT_SCHEMA_FILE",
    "CONTRACT_SCHEMA_VERSION", "DERIVED_MATCH_ATOL", "DERIVED_MATCH_RTOL",
    "FRAME_ECLIPJ2000", "FRAME_GCRS", "FRAME_IAU_BODY_FIXED", "FRAME_KINDS",
    "INERTIAL_FRAME_KINDS", "OBSERVABLE_STAGES", "OBSERVABLES", "QUALIFIED_PAIRS",
    "ArrivalConstraints", "CandidateAssessment", "Constraints", "ConstraintViolation",
    "DepartureConstraints", "Epoch", "EpochWindow", "Observable", "ObservableSpec",
    "Provenance", "TransferBody", "TransferCandidate", "TransferConstraints",
    "TransferContractError", "TransferFrame", "TransferRequest",
    "assess_candidate", "document_to_json_text", "observable_applicable",
    "observable_spec", "preset_request",
]
