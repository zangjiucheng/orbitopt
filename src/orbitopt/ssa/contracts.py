"""Typed civil conjunction-screening contracts (E25-01, epic #543).

The registration layer of the space-situational-awareness epic: one typed
vocabulary for what a civil catalog declares about itself (provider, quality,
completeness, staleness limit), what a catalog object carries (state,
covariance kind, hard-body radius), when a covariance may be used for a
collision probability at a time of closest approach, and the encounter
evidence a screening run publishes.

Covariance applicability is a verdict, not a flag on the data. A
:class:`CatalogObject` may carry a catalog-wide *nominal* covariance or no
covariance at all; :func:`assess_covariance_applicability` decides, at the
encounter's time of closest approach, whether a probability may be computed
from it. An object-specific covariance is applicable only inside its
declared validity window around its state epoch. Screening publishes the
geometric evidence (miss distance, miss vector) regardless and withholds
the probability -- with the reason recorded -- when applicability fails.

Propagation is linear (constant velocity) and covariances are used exactly
as stated at their epochs: no dynamics model and no covariance propagation
are invented here, so every artifact discloses :data:`NOT_MODELLED`.
State/covariance validation reuses :mod:`orbitopt.od.contracts` (the E24
layer this epic builds on); frames are the package's one vocabulary and
state frames are inertial only, as in E24. Stdlib only (plus jsonschema),
like the contract layers: importing this package never drags in numpy or Qt.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Mapping

from orbitopt.flightlab.contract import FRAMES
from orbitopt.mission.contract import EPOCH_TIMESCALES
from orbitopt.od.contracts import INERTIAL_FRAMES, STATE_COMPONENTS, validate_covariance as _od_validate_covariance
from orbitopt.od.contracts import ODContractError as _ODContractError

SCHEMA_VERSION = "conjunction-screening-1.0"
SCHEMA_FILE = "conjunction-screening-1.0.json"

MISSION_FRAMES = FRAMES
"""The package's one frame vocabulary, re-exported (no second dialect)."""

#: Effects no E25-01 screening models; disclosed on every report/encounter.
NOT_MODELLED = ("dynamics_model", "covariance_propagation", "maneuver_prediction",
                "atmospheric_drag", "radiation_pressure")

#: Catalog quality, best to least certain. ``unknown`` is a declaration, not
#: a default: a source that does not know its quality must say so.
CATALOG_QUALITIES = ("high", "medium", "low", "unknown")

#: Civil sources only. A non-civil (classified / restricted) source is
#: refused at construction -- civil screening must not silently ingest it.
CATALOG_SOURCE_KINDS = ("public_catalog", "public_ephemeris", "civil_sensor_network")

OBJECT_CLASSES = ("spacecraft", "debris", "rocket_body", "unknown")

#: What the covariance attached to an object *is*. ``covariance`` is an
#: object-specific estimate; ``nominal`` is a catalog-wide placeholder that
#: travels with the object but must never be read as its own uncertainty;
#: ``none`` means no covariance was declared.
COVARIANCE_KINDS = ("covariance", "nominal", "none")

#: Verdicts of :func:`assess_covariance_applicability` at a time of closest
#: approach. Only ``applicable`` licenses a collision probability.
COVARIANCE_APPLICABILITY = ("applicable", "nominal_only", "unavailable", "expired")

EXCLUSION_REASONS = ("stale_catalog",)


class SSAContractError(ValueError):
    """A catalog declaration, state, request or encounter violates the contract."""


def _finite(value, where: str) -> float:
    if isinstance(value, bool):
        raise SSAContractError(f"{where}: {value!r} is not a number")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise SSAContractError(f"{where}: {value!r} is not a number") from exc
    if not math.isfinite(out):
        raise SSAContractError(f"{where}: {value!r} is not finite")
    return out


def _require_kind(doc: Mapping, expected: str, where: str) -> None:
    if not isinstance(doc, Mapping):
        raise SSAContractError(f"{where}: expected a mapping, got {type(doc).__name__}")
    validate_document(doc, where=where)
    actual = doc.get("kind")
    if actual != expected:
        raise SSAContractError(f"{where}: document kind {actual!r} != {expected!r}")


def _nonempty(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SSAContractError(f"{where} must be a non-blank string, got {value!r}")
    return value


def _vec6(value, where: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)):
        raise SSAContractError(f"{where}: expected a 6-vector, got {value!r}")
    try:
        parts = tuple(value)
    except TypeError as exc:
        raise SSAContractError(f"{where}: expected a 6-vector, got {value!r}") from exc
    if len(parts) != 6:
        raise SSAContractError(f"{where}: expected 6 components, got {len(parts)}")
    return tuple(_finite(c, f"{where}[{i}]") for i, c in enumerate(parts))


def validate_covariance(flat, dim: int, where: str) -> tuple[float, ...]:
    """Validate a symmetric positive-definite covariance, via E24's validator."""
    if isinstance(flat, (str, bytes)):
        raise SSAContractError(f"{where}: expected {dim * dim} numbers, got {flat!r}")
    try:
        parts = tuple(flat)
    except TypeError as exc:
        raise SSAContractError(f"{where}: expected {dim * dim} numbers, got {flat!r}") from exc
    for i, v in enumerate(parts):
        if isinstance(v, bool):
            raise SSAContractError(f"{where}[{i}]: {v!r} is not a number")
    try:
        return _od_validate_covariance(parts, dim, where)
    except _ODContractError as exc:
        raise SSAContractError(str(exc)) from exc


@dataclass(frozen=True)
class CatalogSource:
    """A civil catalog's self-declaration: who published it, how good it
    claims to be, and how old its data may get before screening refuses it.

    ``completeness`` is the fraction of the catalogued population the
    provider asserts it covers (0..1); ``max_age_s`` bounds the age of the
    catalog epoch at the screening window start. ``is_civil`` is required
    ``True`` -- see :data:`CATALOG_SOURCE_KINDS`.
    """

    source_id: str
    provider: str
    source_kind: str
    quality: str
    completeness: float
    epoch_s: float
    max_age_s: float
    is_civil: bool = True
    terms: str = ""

    def __post_init__(self):
        _nonempty(self.source_id, "CatalogSource.source_id")
        _nonempty(self.provider, "CatalogSource.provider")
        if self.source_kind not in CATALOG_SOURCE_KINDS:
            raise SSAContractError(f"source kind {self.source_kind!r} not in {CATALOG_SOURCE_KINDS} "
                                   "(civil screening ingests civil sources only)")
        if self.is_civil is not True:
            raise SSAContractError(f"catalog source {self.source_id!r} is not civil; civil screening refuses it")
        if self.quality not in CATALOG_QUALITIES:
            raise SSAContractError(f"catalog quality {self.quality!r} not in {CATALOG_QUALITIES}")
        completeness = _finite(self.completeness, "CatalogSource.completeness")
        if not 0.0 <= completeness <= 1.0:
            raise SSAContractError(f"CatalogSource.completeness must be in [0, 1], got {completeness}")
        object.__setattr__(self, "completeness", completeness)
        object.__setattr__(self, "epoch_s", _finite(self.epoch_s, "CatalogSource.epoch_s"))
        max_age = _finite(self.max_age_s, "CatalogSource.max_age_s")
        if max_age <= 0.0:
            raise SSAContractError("CatalogSource.max_age_s must be positive")
        object.__setattr__(self, "max_age_s", max_age)
        if not isinstance(self.terms, str):
            raise SSAContractError(f"CatalogSource.terms must be a string, got {self.terms!r}")

    @property
    def stale_at(self) -> float:
        """Elapsed time from which this catalog is stale (epoch + max_age)."""
        return self.epoch_s + self.max_age_s

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "catalog-source",
                "source_id": self.source_id, "provider": self.provider,
                "source_kind": self.source_kind, "quality": self.quality,
                "completeness": self.completeness, "epoch_s": self.epoch_s,
                "max_age_s": self.max_age_s, "is_civil": self.is_civil, "terms": self.terms}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "CatalogSource":
        _require_kind(doc, "catalog-source",
                      f"catalog source {doc.get('source_id', '?') if isinstance(doc, Mapping) else '?'}")
        return cls(source_id=str(doc["source_id"]), provider=str(doc["provider"]),
                   source_kind=str(doc["source_kind"]), quality=str(doc["quality"]),
                   completeness=doc["completeness"], epoch_s=doc["epoch_s"],
                   max_age_s=doc["max_age_s"], is_civil=doc.get("is_civil", True),
                   terms=str(doc.get("terms", "")))


@dataclass(frozen=True)
class CatalogObject:
    """One catalogued secondary: a 6-component state (position, then
    velocity, in ``frame``) at ``epoch_s``, an optional 6x6 covariance, and
    its hard-body radius. The covariance's *kind* is declared separately
    from its presence: a nominal covariance is data, but it is not this
    object's uncertainty (see :func:`assess_covariance_applicability`)."""

    object_id: str
    label: str
    object_class: str
    source: CatalogSource
    state: tuple[float, ...]
    epoch_s: float
    hard_body_radius_m: float
    covariance: tuple[float, ...] | None = None
    covariance_kind: str = "none"
    frame: str = "GCRS"
    timescale: str = "TDB"
    covariance_validity_s: float | None = None

    def __post_init__(self):
        _nonempty(self.object_id, "CatalogObject.object_id")
        _nonempty(self.label, "CatalogObject.label")
        if self.object_class not in OBJECT_CLASSES:
            raise SSAContractError(f"object class {self.object_class!r} not in {OBJECT_CLASSES}")
        if not isinstance(self.source, CatalogSource):
            raise SSAContractError(f"CatalogObject.source must be a CatalogSource, got {self.source!r}")
        object.__setattr__(self, "state", _vec6(self.state, "CatalogObject.state"))
        object.__setattr__(self, "epoch_s", _finite(self.epoch_s, "CatalogObject.epoch_s"))
        radius = _finite(self.hard_body_radius_m, "CatalogObject.hard_body_radius_m")
        if radius <= 0.0:
            raise SSAContractError("hard_body_radius_m must be positive")
        object.__setattr__(self, "hard_body_radius_m", radius)
        if self.frame not in INERTIAL_FRAMES:
            raise SSAContractError(f"state frame {self.frame!r} is not inertial; state frames are "
                                   f"{INERTIAL_FRAMES} (the vocabulary is {MISSION_FRAMES})")
        if self.timescale not in EPOCH_TIMESCALES:
            raise SSAContractError(f"timescale {self.timescale!r} not in {EPOCH_TIMESCALES}")
        if self.covariance_kind not in COVARIANCE_KINDS:
            raise SSAContractError(f"covariance kind {self.covariance_kind!r} not in {COVARIANCE_KINDS}")
        if self.covariance_kind == "none" and self.covariance is not None:
            raise SSAContractError(f"object {self.object_id!r}: covariance_kind 'none' must carry no covariance")
        if self.covariance_kind in ("covariance", "nominal") and self.covariance is None:
            raise SSAContractError(f"object {self.object_id!r}: covariance_kind "
                                   f"{self.covariance_kind!r} requires a covariance")
        if self.covariance is not None:
            object.__setattr__(self, "covariance",
                                validate_covariance(self.covariance, 6, f"covariance of {self.object_id}"))
        if self.covariance_kind == "covariance":
            if self.covariance_validity_s is None:
                raise SSAContractError(
                    f"object {self.object_id!r}: an object-specific covariance requires "
                    "covariance_validity_s (its applicability window)")
            validity = _finite(self.covariance_validity_s, "CatalogObject.covariance_validity_s")
            if validity <= 0.0:
                raise SSAContractError("covariance_validity_s must be positive")
            object.__setattr__(self, "covariance_validity_s", validity)
        elif self.covariance_kind == "none":
            if self.covariance_validity_s is not None:
                raise SSAContractError(
                    f"object {self.object_id!r}: covariance_kind 'none' must not declare covariance_validity_s")
        elif self.covariance_validity_s is not None:
            validity = _finite(self.covariance_validity_s, "CatalogObject.covariance_validity_s")
            if validity <= 0.0:
                raise SSAContractError("covariance_validity_s must be positive")
            object.__setattr__(self, "covariance_validity_s", validity)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "catalog-object",
                "object_id": self.object_id, "label": self.label,
                "object_class": self.object_class, "source": self.source.to_dict(),
                "state": list(self.state), "epoch_s": self.epoch_s,
                "hard_body_radius_m": self.hard_body_radius_m,
                "covariance": list(self.covariance) if self.covariance is not None else None,
                "covariance_kind": self.covariance_kind, "frame": self.frame,
                "timescale": self.timescale, "covariance_validity_s": self.covariance_validity_s}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "CatalogObject":
        _require_kind(doc, "catalog-object",
                      f"catalog object {doc.get('object_id', '?') if isinstance(doc, Mapping) else '?'}")
        return cls(object_id=str(doc["object_id"]), label=str(doc["label"]),
                   object_class=str(doc["object_class"]),
                   source=CatalogSource.from_dict(doc["source"]),
                   state=tuple(doc["state"]), epoch_s=doc["epoch_s"],
                   hard_body_radius_m=doc["hard_body_radius_m"],
                   covariance=tuple(doc["covariance"]) if doc.get("covariance") is not None else None,
                   covariance_kind=str(doc.get("covariance_kind", "none")),
                   frame=str(doc.get("frame", "GCRS")), timescale=str(doc.get("timescale", "TDB")),
                   covariance_validity_s=doc.get("covariance_validity_s"))


@dataclass(frozen=True)
class PrimaryState:
    """The screened object: a 6-component state at ``epoch_s`` with an
    optional object-specific covariance and hard-body radius. Built by hand
    or composed from an E24 estimate via
    :meth:`from_estimation_artifact`; either way the covariance kind is
    derived from presence, never asserted separately."""

    primary_id: str
    label: str
    state: tuple[float, ...]
    epoch_s: float
    hard_body_radius_m: float
    covariance: tuple[float, ...] | None = None
    frame: str = "GCRS"
    timescale: str = "TDB"
    covariance_validity_s: float | None = None

    def __post_init__(self):
        _nonempty(self.primary_id, "PrimaryState.primary_id")
        _nonempty(self.label, "PrimaryState.label")
        object.__setattr__(self, "state", _vec6(self.state, "PrimaryState.state"))
        object.__setattr__(self, "epoch_s", _finite(self.epoch_s, "PrimaryState.epoch_s"))
        radius = _finite(self.hard_body_radius_m, "PrimaryState.hard_body_radius_m")
        if radius <= 0.0:
            raise SSAContractError("hard_body_radius_m must be positive")
        object.__setattr__(self, "hard_body_radius_m", radius)
        if self.frame not in INERTIAL_FRAMES:
            raise SSAContractError(f"primary frame {self.frame!r} is not inertial; state frames are {INERTIAL_FRAMES}")
        if self.timescale not in EPOCH_TIMESCALES:
            raise SSAContractError(f"timescale {self.timescale!r} not in {EPOCH_TIMESCALES}")
        if self.covariance is None:
            if self.covariance_validity_s is not None:
                raise SSAContractError("a primary without covariance must not declare covariance_validity_s")
        else:
            object.__setattr__(self, "covariance",
                                validate_covariance(self.covariance, 6, f"covariance of {self.primary_id}"))
            if self.covariance_validity_s is None:
                raise SSAContractError(
                    f"primary {self.primary_id!r}: a covariance requires covariance_validity_s "
                    "(its applicability window)")
            validity = _finite(self.covariance_validity_s, "PrimaryState.covariance_validity_s")
            if validity <= 0.0:
                raise SSAContractError("covariance_validity_s must be positive")
            object.__setattr__(self, "covariance_validity_s", validity)

    @property
    def covariance_kind(self) -> str:
        return "covariance" if self.covariance is not None else "none"

    @classmethod
    def from_estimation_artifact(cls, artifact, *, primary_id: str, label: str,
                                 hard_body_radius_m: float,
                                 covariance_validity_s: float) -> "PrimaryState":
        """Compose a primary from an E24 :class:`~orbitopt.od.EstimationArtifact`.

        The artifact's stage frame/timescale and its state/covariance are
        carried over unchanged; the artifact's epoch is the stage start
        (the fit's single state). The caller declares the hard-body radius
        and how long the posterior covariance may be used -- the artifact
        itself declares neither. Imported lazily so this module stays
        importable without the OD solver layer.
        """
        from orbitopt.od.contracts import EstimationArtifact

        if not isinstance(artifact, EstimationArtifact):
            raise SSAContractError(
                f"from_estimation_artifact needs an EstimationArtifact, got {artifact!r}")
        return cls(primary_id=primary_id, label=label, state=tuple(artifact.state),
                   epoch_s=float(artifact.stage.start_s),
                   hard_body_radius_m=hard_body_radius_m, covariance=tuple(artifact.covariance),
                   frame=artifact.stage.frame, timescale=artifact.stage.timescale,
                   covariance_validity_s=covariance_validity_s)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "primary-state",
                "primary_id": self.primary_id, "label": self.label, "state": list(self.state),
                "epoch_s": self.epoch_s, "hard_body_radius_m": self.hard_body_radius_m,
                "covariance": list(self.covariance) if self.covariance is not None else None,
                "covariance_kind": self.covariance_kind, "frame": self.frame,
                "timescale": self.timescale, "covariance_validity_s": self.covariance_validity_s}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "PrimaryState":
        _require_kind(doc, "primary-state",
                      f"primary state {doc.get('primary_id', '?') if isinstance(doc, Mapping) else '?'}")
        if doc.get("covariance_kind") != ("covariance" if doc.get("covariance") is not None else "none"):
            raise SSAContractError(
                f"primary {doc.get('primary_id')}: covariance_kind {doc.get('covariance_kind')!r} "
                "disagrees with covariance presence")
        return cls(primary_id=str(doc["primary_id"]), label=str(doc["label"]),
                   state=tuple(doc["state"]), epoch_s=doc["epoch_s"],
                   hard_body_radius_m=doc["hard_body_radius_m"],
                   covariance=tuple(doc["covariance"]) if doc.get("covariance") is not None else None,
                   frame=str(doc.get("frame", "GCRS")), timescale=str(doc.get("timescale", "TDB")),
                   covariance_validity_s=doc.get("covariance_validity_s"))


@dataclass(frozen=True)
class ScreeningConfig:
    """The screening window and thresholds. ``screening_radius_m`` is the
    pre-screen: only encounters whose miss distance is within it are
    published as evidence; the report still counts the in-window misses
    outside it. ``pc_threshold`` flags encounters whose collision
    probability reaches it (or whose miss is inside the combined hard-body
    radius, regardless of probability)."""

    start_s: float = 0.0
    end_s: float = 3600.0
    screening_radius_m: float = 1000.0
    pc_threshold: float = 1e-4

    def __post_init__(self):
        start = _finite(self.start_s, "ScreeningConfig.start_s")
        end = _finite(self.end_s, "ScreeningConfig.end_s")
        if end <= start:
            raise SSAContractError(f"screening window end_s {end} must exceed start_s {start}")
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)
        radius = _finite(self.screening_radius_m, "ScreeningConfig.screening_radius_m")
        if radius <= 0.0:
            raise SSAContractError("screening_radius_m must be positive")
        object.__setattr__(self, "screening_radius_m", radius)
        threshold = _finite(self.pc_threshold, "ScreeningConfig.pc_threshold")
        if not 0.0 < threshold <= 1.0:
            raise SSAContractError(f"pc_threshold must be in (0, 1], got {threshold}")
        object.__setattr__(self, "pc_threshold", threshold)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "screening-config",
                "start_s": self.start_s, "end_s": self.end_s,
                "screening_radius_m": self.screening_radius_m, "pc_threshold": self.pc_threshold}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "ScreeningConfig":
        _require_kind(doc, "screening-config", "screening config")
        return cls(start_s=doc["start_s"], end_s=doc["end_s"],
                   screening_radius_m=doc["screening_radius_m"], pc_threshold=doc["pc_threshold"])


def assess_covariance_applicability(*, covariance_kind: str, covariance, tca_s: float,
                                    epoch_s: float, covariance_validity_s) -> tuple[str, str]:
    """Verdict ``(applicability, reason)`` for a covariance at ``tca_s``.

    Only an object-specific covariance whose time of closest approach lies
    within ``covariance_validity_s`` of its state epoch is ``applicable``.
    A nominal covariance is ``nominal_only`` (declared, never used for a
    probability), a missing one ``unavailable``, and an object-specific one
    outside its window ``expired``. ``reason`` is empty when applicable.
    """
    if covariance_kind == "nominal":
        return "nominal_only", "catalog-wide nominal covariance is not object-specific uncertainty"
    if covariance_kind == "none" or covariance is None:
        return "unavailable", "no covariance declared"
    if covariance_kind != "covariance":
        raise SSAContractError(f"covariance kind {covariance_kind!r} not in {COVARIANCE_KINDS}")
    if covariance_validity_s is None:
        return "expired", "object-specific covariance declares no validity window"
    validity = _finite(covariance_validity_s, "covariance_validity_s")
    if validity <= 0.0:
        raise SSAContractError("covariance_validity_s must be positive")
    if abs(_finite(tca_s, "tca_s") - _finite(epoch_s, "epoch_s")) > validity:
        return "expired", "time of closest approach is outside the covariance validity window"
    return "applicable", ""


@dataclass(frozen=True)
class ExcludedEntry:
    """A catalog entry that did not enter screening, with the reason -- so
    a screening result can never be read as covering data that was refused."""

    object_id: str
    reason: str
    detail: str = ""

    def __post_init__(self):
        _nonempty(self.object_id, "ExcludedEntry.object_id")
        if self.reason not in EXCLUSION_REASONS:
            raise SSAContractError(f"exclusion reason {self.reason!r} not in {EXCLUSION_REASONS}")
        if not isinstance(self.detail, str):
            raise SSAContractError(f"ExcludedEntry.detail must be a string, got {self.detail!r}")

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "excluded-entry",
                "object_id": self.object_id, "reason": self.reason, "detail": self.detail}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "ExcludedEntry":
        _require_kind(doc, "excluded-entry",
                      f"excluded entry {doc.get('object_id', '?') if isinstance(doc, Mapping) else '?'}")
        return cls(object_id=str(doc["object_id"]), reason=str(doc["reason"]),
                   detail=str(doc.get("detail", "")))


@dataclass(frozen=True)
class EncounterEvidence:
    """Typed evidence for one screened encounter at its time of closest
    approach. Geometric fields are always present; ``collision_probability``
    is present only when both covariances were ``applicable`` at the TCA,
    and ``pc_reason`` records why not otherwise. ``flagged`` is derived
    (probability at/above ``pc_threshold`` or geometric overlap of the
    combined hard-body radius) and re-derived on construction, so a
    serialized encounter cannot disagree with its own numbers."""

    encounter_id: str
    primary_id: str
    secondary_id: str
    secondary_label: str
    object_class: str
    source_id: str
    catalog_quality: str
    catalog_completeness: float
    tca_s: float
    miss_distance_m: float
    miss_vector_m: tuple[float, float, float]
    miss_vector_ric_m: tuple[float, float, float]
    relative_velocity_m_s: tuple[float, float, float]
    relative_speed_m_s: float
    hard_body_radius_m: float
    primary_covariance_applicability: str
    secondary_covariance_applicability: str
    pc_applicable: bool
    collision_probability: float | None
    pc_reason: str
    encounter_plane_sigmas_m: tuple[float, float] | None
    pc_threshold: float
    flagged: bool
    not_modelled: tuple[str, ...] = NOT_MODELLED
    provenance: str = ""

    def __post_init__(self):
        _nonempty(self.encounter_id, "EncounterEvidence.encounter_id")
        _nonempty(self.primary_id, "EncounterEvidence.primary_id")
        _nonempty(self.secondary_id, "EncounterEvidence.secondary_id")
        _nonempty(self.secondary_label, "EncounterEvidence.secondary_label")
        if self.object_class not in OBJECT_CLASSES:
            raise SSAContractError(f"object class {self.object_class!r} not in {OBJECT_CLASSES}")
        _nonempty(self.source_id, "EncounterEvidence.source_id")
        if self.catalog_quality not in CATALOG_QUALITIES:
            raise SSAContractError(f"catalog quality {self.catalog_quality!r} not in {CATALOG_QUALITIES}")
        completeness = _finite(self.catalog_completeness, "EncounterEvidence.catalog_completeness")
        if not 0.0 <= completeness <= 1.0:
            raise SSAContractError("catalog_completeness must be in [0, 1]")
        object.__setattr__(self, "catalog_completeness", completeness)
        object.__setattr__(self, "tca_s", _finite(self.tca_s, "EncounterEvidence.tca_s"))
        miss = _finite(self.miss_distance_m, "EncounterEvidence.miss_distance_m")
        if miss < 0.0:
            raise SSAContractError("miss_distance_m must be >= 0")
        object.__setattr__(self, "miss_distance_m", miss)
        for name in ("miss_vector_m", "miss_vector_ric_m", "relative_velocity_m_s"):
            object.__setattr__(self, name,
                               _vec3(getattr(self, name), f"EncounterEvidence.{name}"))
        speed = _finite(self.relative_speed_m_s, "EncounterEvidence.relative_speed_m_s")
        if speed < 0.0:
            raise SSAContractError("relative_speed_m_s must be >= 0")
        object.__setattr__(self, "relative_speed_m_s", speed)
        if abs(math.sqrt(sum(c * c for c in self.relative_velocity_m_s)) - speed) > 1e-6 * max(1.0, speed):
            raise SSAContractError("relative_speed_m_s disagrees with relative_velocity_m_s")
        if abs(math.sqrt(sum(c * c for c in self.miss_vector_m)) - miss) > 1e-6 * max(1.0, miss):
            raise SSAContractError("miss_distance_m disagrees with miss_vector_m")
        if abs(math.sqrt(sum(c * c for c in self.miss_vector_ric_m)) - miss) > 1e-6 * max(1.0, miss):
            raise SSAContractError("miss_distance_m disagrees with miss_vector_ric_m")
        radius = _finite(self.hard_body_radius_m, "EncounterEvidence.hard_body_radius_m")
        if radius <= 0.0:
            raise SSAContractError("hard_body_radius_m must be positive")
        object.__setattr__(self, "hard_body_radius_m", radius)
        for name in ("primary_covariance_applicability", "secondary_covariance_applicability"):
            if getattr(self, name) not in COVARIANCE_APPLICABILITY:
                raise SSAContractError(f"{name} {getattr(self, name)!r} not in {COVARIANCE_APPLICABILITY}")
        if not isinstance(self.pc_applicable, bool):
            raise SSAContractError("pc_applicable must be a bool")
        if not isinstance(self.pc_reason, str):
            raise SSAContractError(f"EncounterEvidence.pc_reason must be a string, got {self.pc_reason!r}")
        # Pc also needs an encounter plane: zero relative speed (the
        # screening layer's _ZERO_SPEED threshold) withholds Pc even when
        # both covariances are applicable, with a reason recorded.
        both_applicable = (self.primary_covariance_applicability == "applicable"
                           and self.secondary_covariance_applicability == "applicable"
                           and speed > 1e-12)
        if self.pc_applicable != both_applicable:
            raise SSAContractError(
                f"pc_applicable={self.pc_applicable} but applicabilities are "
                f"{self.primary_covariance_applicability}/{self.secondary_covariance_applicability}")
        if self.pc_applicable:
            if self.collision_probability is None:
                raise SSAContractError("applicable Pc must carry a collision_probability")
            pc = _finite(self.collision_probability, "EncounterEvidence.collision_probability")
            if not 0.0 <= pc <= 1.0:
                raise SSAContractError(f"collision_probability must be in [0, 1], got {pc}")
            object.__setattr__(self, "collision_probability", pc)
            if self.pc_reason:
                raise SSAContractError("applicable Pc must carry an empty pc_reason")
            if self.encounter_plane_sigmas_m is None or isinstance(self.encounter_plane_sigmas_m, (str, bytes)):
                raise SSAContractError("applicable Pc requires two encounter-plane sigmas")
            try:
                sigmas_raw = tuple(self.encounter_plane_sigmas_m)
            except TypeError as exc:
                raise SSAContractError("applicable Pc requires two encounter-plane sigmas") from exc
            if len(sigmas_raw) != 2:
                raise SSAContractError("applicable Pc requires two encounter-plane sigmas")
            object.__setattr__(self, "encounter_plane_sigmas_m",
                               tuple(_finite(s, "encounter_plane_sigmas_m") for s in sigmas_raw))
            if any(s <= 0.0 for s in self.encounter_plane_sigmas_m):
                raise SSAContractError("encounter-plane sigmas must be positive")
        else:
            if self.collision_probability is not None:
                raise SSAContractError("non-applicable Pc must not carry a collision_probability")
            if not self.pc_reason.strip():
                raise SSAContractError("non-applicable Pc must record a pc_reason")
            if self.encounter_plane_sigmas_m is not None:
                raise SSAContractError("non-applicable Pc must not carry encounter-plane sigmas")
        threshold = _finite(self.pc_threshold, "EncounterEvidence.pc_threshold")
        if not 0.0 < threshold <= 1.0:
            raise SSAContractError("pc_threshold must be in (0, 1]")
        object.__setattr__(self, "pc_threshold", threshold)
        if not isinstance(self.flagged, bool):
            raise SSAContractError(f"EncounterEvidence.flagged must be a bool, got {self.flagged!r}")
        derived_flag = ((self.pc_applicable and self.collision_probability >= threshold)
                        or miss <= radius)
        if self.flagged != derived_flag:
            raise SSAContractError(f"flagged={self.flagged} but miss/Pc imply {derived_flag}")
        if isinstance(self.not_modelled, (str, bytes)):
            raise SSAContractError("EncounterEvidence.not_modelled must be a sequence of strings")
        not_modelled = tuple(str(x) for x in self.not_modelled)
        missing = [x for x in NOT_MODELLED if x not in not_modelled]
        if missing:
            raise SSAContractError(f"encounter not_modelled omits {missing}")
        object.__setattr__(self, "not_modelled", not_modelled)
        if not isinstance(self.provenance, str):
            raise SSAContractError(f"EncounterEvidence.provenance must be a string, got {self.provenance!r}")

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "encounter-evidence",
                "encounter_id": self.encounter_id, "primary_id": self.primary_id,
                "secondary_id": self.secondary_id, "secondary_label": self.secondary_label,
                "object_class": self.object_class, "source_id": self.source_id,
                "catalog_quality": self.catalog_quality,
                "catalog_completeness": self.catalog_completeness, "tca_s": self.tca_s,
                "miss_distance_m": self.miss_distance_m, "miss_vector_m": list(self.miss_vector_m),
                "miss_vector_ric_m": list(self.miss_vector_ric_m),
                "relative_velocity_m_s": list(self.relative_velocity_m_s),
                "relative_speed_m_s": self.relative_speed_m_s,
                "hard_body_radius_m": self.hard_body_radius_m,
                "primary_covariance_applicability": self.primary_covariance_applicability,
                "secondary_covariance_applicability": self.secondary_covariance_applicability,
                "pc_applicable": self.pc_applicable,
                "collision_probability": self.collision_probability, "pc_reason": self.pc_reason,
                "encounter_plane_sigmas_m": (list(self.encounter_plane_sigmas_m)
                                             if self.encounter_plane_sigmas_m is not None else None),
                "pc_threshold": self.pc_threshold, "flagged": self.flagged,
                "not_modelled": list(self.not_modelled), "provenance": self.provenance}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "EncounterEvidence":
        _require_kind(doc, "encounter-evidence",
                      f"encounter {doc.get('encounter_id', '?') if isinstance(doc, Mapping) else '?'}")
        return cls(encounter_id=str(doc["encounter_id"]), primary_id=str(doc["primary_id"]),
                   secondary_id=str(doc["secondary_id"]), secondary_label=str(doc["secondary_label"]),
                   object_class=str(doc["object_class"]), source_id=str(doc["source_id"]),
                   catalog_quality=str(doc["catalog_quality"]),
                   catalog_completeness=doc["catalog_completeness"], tca_s=doc["tca_s"],
                   miss_distance_m=doc["miss_distance_m"],
                   miss_vector_m=tuple(doc["miss_vector_m"]),
                   miss_vector_ric_m=tuple(doc["miss_vector_ric_m"]),
                   relative_velocity_m_s=tuple(doc["relative_velocity_m_s"]),
                   relative_speed_m_s=doc["relative_speed_m_s"],
                   hard_body_radius_m=doc["hard_body_radius_m"],
                   primary_covariance_applicability=str(doc["primary_covariance_applicability"]),
                   secondary_covariance_applicability=str(doc["secondary_covariance_applicability"]),
                   pc_applicable=bool(doc["pc_applicable"]),
                   collision_probability=doc.get("collision_probability"),
                   pc_reason=str(doc.get("pc_reason", "")),
                   encounter_plane_sigmas_m=(tuple(doc["encounter_plane_sigmas_m"])
                                             if doc.get("encounter_plane_sigmas_m") is not None else None),
                   pc_threshold=doc["pc_threshold"], flagged=bool(doc["flagged"]),
                   not_modelled=tuple(doc.get("not_modelled", NOT_MODELLED)),
                   provenance=str(doc.get("provenance", "")))


@dataclass(frozen=True)
class ScreeningRequest:
    """One screening run: a primary, a civil catalog snapshot, and the
    window/thresholds. Frames and timescales must match across every
    object -- this layer never converts frames or timescales, it refuses
    a mixed declaration."""

    request_id: str
    primary: PrimaryState
    catalog_entries: tuple[CatalogObject, ...] = ()
    config: ScreeningConfig = ScreeningConfig()

    def __post_init__(self):
        _nonempty(self.request_id, "ScreeningRequest.request_id")
        if not isinstance(self.primary, PrimaryState):
            raise SSAContractError(f"ScreeningRequest.primary must be a PrimaryState, got {self.primary!r}")
        if not isinstance(self.config, ScreeningConfig):
            raise SSAContractError(f"ScreeningRequest.config must be a ScreeningConfig, got {self.config!r}")
        entries = tuple(self.catalog_entries)
        for entry in entries:
            if not isinstance(entry, CatalogObject):
                raise SSAContractError(f"catalog entries must be CatalogObject, got {entry!r}")
            if entry.frame != self.primary.frame or entry.timescale != self.primary.timescale:
                raise SSAContractError(
                    f"catalog object {entry.object_id}: frame/timescale "
                    f"{entry.frame}/{entry.timescale} != primary {self.primary.frame}/"
                    f"{self.primary.timescale} (convert before screening; never mixed)")
            if entry.object_id == self.primary.primary_id:
                raise SSAContractError(f"catalog object id {entry.object_id!r} collides with the primary id")
        ids = [e.object_id for e in entries]
        if len(set(ids)) != len(ids):
            raise SSAContractError(f"duplicate catalog object ids: {sorted({i for i in ids if ids.count(i) > 1})}")
        object.__setattr__(self, "catalog_entries", entries)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "screening-request",
                "request_id": self.request_id, "primary": self.primary.to_dict(),
                "catalog_entries": [e.to_dict() for e in self.catalog_entries],
                "config": self.config.to_dict()}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "ScreeningRequest":
        _require_kind(doc, "screening-request",
                      f"screening request {doc.get('request_id', '?') if isinstance(doc, Mapping) else '?'}")
        return cls(request_id=str(doc["request_id"]),
                   primary=PrimaryState.from_dict(doc["primary"]),
                   catalog_entries=tuple(CatalogObject.from_dict(e) for e in doc.get("catalog_entries", ())),
                   config=ScreeningConfig.from_dict(doc["config"]))


@dataclass(frozen=True)
class ScreeningReport:
    """The published result of a screening run: encounters inside the
    screening radius, stale entries excluded with reasons, and the counts
    that make a *negative* result auditable (how many entries were seen,
    screened, and whose unclamped time of closest approach fell in the
    window, or whose clamped encounter was published at a window edge --
    including those outside the screening radius)."""

    request_id: str
    encounters: tuple[EncounterEvidence, ...] = ()
    excluded: tuple[ExcludedEntry, ...] = ()
    n_catalog_entries: int = 0
    n_screened: int = 0
    n_in_window: int = 0
    not_modelled: tuple[str, ...] = NOT_MODELLED
    provenance: str = ""

    def __post_init__(self):
        _nonempty(self.request_id, "ScreeningReport.request_id")
        encounters = tuple(self.encounters)
        for e in encounters:
            if not isinstance(e, EncounterEvidence):
                raise SSAContractError(f"report encounters must be EncounterEvidence, got {e!r}")
            if encounters and e.primary_id != encounters[0].primary_id:
                raise SSAContractError("report encounters must share one primary_id")
        enc_ids = [e.encounter_id for e in encounters]
        if len(set(enc_ids)) != len(enc_ids):
            raise SSAContractError("report encounters contain duplicate encounter_id values")
        sec_ids = [e.secondary_id for e in encounters]
        if len(set(sec_ids)) != len(sec_ids):
            raise SSAContractError("report encounters contain duplicate secondary_id values")
        object.__setattr__(self, "encounters", encounters)
        excluded = tuple(self.excluded)
        for x in excluded:
            if not isinstance(x, ExcludedEntry):
                raise SSAContractError(f"report excluded must be ExcludedEntry, got {x!r}")
        excl_ids = [x.object_id for x in excluded]
        if len(set(excl_ids)) != len(excl_ids):
            raise SSAContractError("report excluded entries contain duplicate object_id values")
        overlap = set(sec_ids) & set(excl_ids)
        if overlap:
            raise SSAContractError(f"object ids appear in both encounters and excluded: {sorted(overlap)}")
        object.__setattr__(self, "excluded", excluded)
        for name in ("n_catalog_entries", "n_screened", "n_in_window"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SSAContractError(f"{name} must be a non-negative int, got {value!r}")
        if self.n_screened != self.n_catalog_entries - len(excluded):
            raise SSAContractError(
                f"n_screened {self.n_screened} != n_catalog_entries {self.n_catalog_entries} "
                f"- {len(excluded)} excluded")
        if len(encounters) > self.n_in_window or self.n_in_window > self.n_screened:
            raise SSAContractError("report counts inconsistent: encounters <= n_in_window <= n_screened required")
        if isinstance(self.not_modelled, (str, bytes)):
            raise SSAContractError("ScreeningReport.not_modelled must be a sequence of strings")
        not_modelled = tuple(str(x) for x in self.not_modelled)
        missing = [x for x in NOT_MODELLED if x not in not_modelled]
        if missing:
            raise SSAContractError(f"report not_modelled omits {missing}")
        object.__setattr__(self, "not_modelled", not_modelled)
        if not isinstance(self.provenance, str):
            raise SSAContractError(f"ScreeningReport.provenance must be a string, got {self.provenance!r}")

    @property
    def flagged_encounters(self) -> tuple[EncounterEvidence, ...]:
        return tuple(e for e in self.encounters if e.flagged)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "screening-report",
                "request_id": self.request_id,
                "encounters": [e.to_dict() for e in self.encounters],
                "excluded": [x.to_dict() for x in self.excluded],
                "n_catalog_entries": self.n_catalog_entries, "n_screened": self.n_screened,
                "n_in_window": self.n_in_window, "not_modelled": list(self.not_modelled),
                "provenance": self.provenance}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "ScreeningReport":
        _require_kind(doc, "screening-report",
                      f"screening report {doc.get('request_id', '?') if isinstance(doc, Mapping) else '?'}")
        return cls(request_id=str(doc["request_id"]),
                   encounters=tuple(EncounterEvidence.from_dict(e) for e in doc.get("encounters", ())),
                   excluded=tuple(ExcludedEntry.from_dict(x) for x in doc.get("excluded", ())),
                   n_catalog_entries=doc["n_catalog_entries"], n_screened=doc["n_screened"],
                   n_in_window=doc["n_in_window"],
                   not_modelled=tuple(doc.get("not_modelled", NOT_MODELLED)),
                   provenance=str(doc.get("provenance", "")))


def _vec3(value, where: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)):
        raise SSAContractError(f"{where}: expected a 3-vector, got {value!r}")
    try:
        parts = tuple(value)
    except TypeError as exc:
        raise SSAContractError(f"{where}: expected a 3-vector, got {value!r}") from exc
    if len(parts) != 3:
        raise SSAContractError(f"{where}: expected 3 components, got {len(parts)}")
    return tuple(_finite(c, f"{where}[{i}]") for i, c in enumerate(parts))


@lru_cache(maxsize=None)
def _schema() -> dict:
    traversable = resources.files("orbitopt").joinpath("schemas", SCHEMA_FILE)
    try:
        return json.loads(traversable.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SSAContractError(f"No packaged schema file orbitopt/schemas/{SCHEMA_FILE}") from exc


def validate_document(doc: Mapping, *, where: str = "SSA document") -> None:
    """Validate a document against the packaged schema. Cross-field rules
    the schema cannot express are enforced by the dataclass constructors,
    which every ``from_dict`` calls."""
    import jsonschema

    if not isinstance(doc, Mapping):
        raise SSAContractError(f"{where} violates {SCHEMA_FILE}: expected an object mapping")
    try:
        jsonschema.validate(instance=dict(doc), schema=_schema())
    except jsonschema.ValidationError as exc:
        raise SSAContractError(f"{where} violates {SCHEMA_FILE}: {exc.message}") from exc
