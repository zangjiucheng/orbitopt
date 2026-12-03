"""The canonical Multi-body Dynamics Contract (E17-01, task #513).

This module is the seam every E17+ multi-body component is built against:
a system definition that declares *everything* a restricted-body model
needs (primaries by their gravitational parameters, the mean separation,
the canonical DU/TU/VU scale set derived from them, and per-value source
citations), the interfaces a dynamical model and an integrator implement,
and four strict-JSON evidence artifacts -- trajectory, equilibrium,
periodic orbit, stability certificate -- that downstream tasks
(E17-02..10, E18 cislunar, E19 interplanetary) produce and read instead
of bespoke dictionaries.

Conventions (normative -- the contract IS the convention)
---------------------------------------------------------
* **Model family.** v1.0 defines the circular restricted three-body
  family in the rotating synodic frame (``frame == "CR3BP_SYNODIC"``):
  primaries on circular orbits about their barycentre, third body
  massless.
* **Mass parameter.** :attr:`MultiBodySystem.mu` is always *derived* as
  ``gm2 / (gm1 + gm2)`` from the cited gravitational parameters -- never
  imported as an independent number (a tabled mu and a tabled GM that
  disagree silently shift every libration point). ``primary_1`` is the
  more massive primary, so ``mu <= 0.5``.
* **Canonical units.** DU = mean primary separation ``a`` (km), TU =
  ``sqrt(DU^3 / (gm1 + gm2))`` (s), VU = DU / TU (km/s). In canonical
  units the primaries sit at ``(-mu, 0, 0)`` and ``(1 - mu, 0, 0)``, the
  frame rotates with unit angular rate, and one revolution of the
  primaries takes ``2*pi`` TU.
* **Pseudo-potential and Jacobi constant.** With ``r1 = |P - (-mu,0,0)|``
  and ``r2 = |P - (1-mu,0,0)|``::

      Omega = (x^2 + y^2)/2 + mu*(1 - mu)/2 + (1 - mu)/r1 + mu/r2
      C_J   = 2*Omega - |v|^2

  the Koon-Marsden-Shankar convention: the constant makes ``C_J(L4) =
  C_J(L5) = 3`` exactly, the equations of motion read ``x'' - 2y' =
  dOmega/dx``, ``y'' + 2x' = dOmega/dy``, ``z'' = dOmega/dz``, and C_J is
  conserved along every trajectory -- so every artifact's ``jacobi_c``
  column is RECOMPUTED from the states it annotates at validation time,
  never trusted from the producer.
* **Time axis.** Trajectory / periodic-orbit time is canonical TU
  *always*, even for ``physical_cartesian`` payloads: canonical time is
  the contract time axis, and a state history whose clock unit depends on
  its length unit is one conversion bug away from a wrong period.

Everything round-trips through ``orbitopt/schemas/multibody-dynamics-1.0.json``
(one versioned bundle: the artifacts reference the system, so they version
together -- same policy as :mod:`orbitopt.gnc.contracts`). Documents are
produced by ``to_document()`` and parsed by the module-level
``*_from_document`` functions; construction validates, and
:func:`document_to_json_text` refuses non-finite numbers, so no document
ever leaves this module that ``json.loads`` could not read back exactly.

    from orbitopt.astro.multibody import system_from_preset
    em = system_from_preset("earth-moon")
    em.mu, em.tu_s / 86400.0  # 0.01215..., 4.342... days
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable

import jsonschema

from orbitopt.data_provenance import PROVENANCES, DataSource

#: Schema file implementing this contract (one versioned bundle).
CONTRACT_SCHEMA_FILE = "multibody-dynamics-1.0.json"
#: ``schema_version`` every document in the bundle carries.
CONTRACT_SCHEMA_VERSION = "1.0"

#: The document kinds in the bundle (system plus the four evidence artifacts).
ARTIFACT_KINDS = ("system", "trajectory", "equilibrium", "periodic_orbit",
                  "stability_certificate")

#: The one frame v1.0 defines: the rotating synodic frame of the CR3BP.
FRAME_SYNODIC = "CR3BP_SYNODIC"

#: How a state payload is expressed: canonical (DU, VU) or physical (km,
#: km/s). The time axis is canonical TU either way.
STATE_REPRESENTATIONS = ("canonical_cartesian", "physical_cartesian")

#: Components of a contract state: (x, y, z, vx, vy, vz).
STATE_DIM = 6
#: Components of a flattened row-major 6x6 variational (STM) Jacobian block.
STM_FLAT_DIM = STATE_DIM * STATE_DIM

#: The five libration points of the CR3BP.
LIBRATION_POINTS = ("L1", "L2", "L3", "L4", "L5")

#: Equilibrium search/verification methods the contract recognises.
EQUILIBRIUM_METHODS = ("analytic", "newton", "bisect", "continuation", "other")

#: Monodromy classifications produced by :func:`classify_monodromy`.
STABILITY_CLASSES = ("linearly_stable", "marginally_stable", "unstable")

#: Stability certificate methods the contract recognises.
STABILITY_METHODS = ("monodromy", "variational", "floquet", "analytic", "other")

#: Default classification tolerance for :func:`classify_monodromy`.
DEFAULT_STABILITY_TOL = 1.0e-8

#: Agreement demanded between a stored derived quantity (mu, a unit) and
#: the value recomputed from the primary cited inputs (relative).
DERIVED_MATCH_RTOL = 1.0e-9

#: Agreement demanded between a stored Jacobi constant and the value
#: recomputed from the state it annotates (relative, plus absolute floor).
JACOBI_MATCH_RTOL = 1.0e-9
JACOBI_MATCH_ATOL = 1.0e-12

_SYSTEM_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class MultiBodyContractError(ValueError):
    """A multi-body system/artifact document is malformed, of the wrong
    kind or version, or violates a cross-field algebraic rule the JSON
    Schema cannot express."""


# ---------------------------------------------------------------------------
# schema loading and value coercion (same discipline as gnc.contracts)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _bundle() -> dict:
    traversable = resources.files("orbitopt").joinpath("schemas", CONTRACT_SCHEMA_FILE)
    try:
        text = traversable.read_text(encoding="utf-8")
    except FileNotFoundError as exc:  # pragma: no cover -- packaging bug
        raise MultiBodyContractError(
            f"No packaged schema orbitopt/schemas/{CONTRACT_SCHEMA_FILE}") from exc
    return json.loads(text)


def _def_schema(name: str) -> dict:
    """Draft-2020-12 schema for one bundle member: the bundle's $defs with
    ``$defs/<name>`` as the root reference."""
    bundle = _bundle()
    return {"$schema": bundle["$schema"], "$id": bundle["$id"],
            "$defs": bundle["$defs"], "$ref": f"#/$defs/{name}"}


def _version_gate(doc: Any, def_name: str, label: str) -> Mapping[str, Any]:
    if not isinstance(doc, Mapping):
        raise MultiBodyContractError(
            f"{label} document must be a mapping, got {type(doc).__name__}")
    version = doc.get("schema_version")
    if version != CONTRACT_SCHEMA_VERSION:
        raise MultiBodyContractError(
            f"no {label} schema for version {version!r} (this orbitopt implements "
            f"{CONTRACT_SCHEMA_VERSION!r}; see orbitopt/schemas/{CONTRACT_SCHEMA_FILE})")
    if doc.get("artifact_kind") != def_name:
        raise MultiBodyContractError(
            f"{label} document has artifact_kind {doc.get('artifact_kind')!r}, "
            f"expected {def_name!r}")
    try:
        jsonschema.validate(instance=dict(doc), schema=_def_schema(def_name))
    except jsonschema.ValidationError as exc:
        raise MultiBodyContractError(f"{label} document violates {CONTRACT_SCHEMA_FILE}: "
                                     f"{exc.message}") from exc
    return doc


def _finite(value: Any, where: str) -> float:
    try:
        t = float(value)
    except (TypeError, ValueError) as exc:
        raise MultiBodyContractError(f"{where}: {value!r} is not a number") from exc
    if not math.isfinite(t):
        raise MultiBodyContractError(f"{where}: {value!r} is not finite")
    return t


def _pos(value: Any, where: str) -> float:
    t = _finite(value, where)
    if t <= 0.0:
        raise MultiBodyContractError(f"{where}: must be > 0, got {t}")
    return t


def _nonneg(value: Any, where: str) -> float:
    t = _finite(value, where)
    if t < 0.0:
        raise MultiBodyContractError(f"{where}: must be >= 0, got {t}")
    return t


def _vec(value: Any, n: int, where: str) -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise MultiBodyContractError(f"{where}: expected {n} numbers, got {value!r}")
    parts = tuple(value)
    if len(parts) != n:
        raise MultiBodyContractError(f"{where}: expected {n} components, got {len(parts)}")
    return tuple(_finite(c, f"{where}[{i}]") for i, c in enumerate(parts))  # type: ignore[return-value]


def _state(value: Any, where: str) -> tuple:
    return _vec(value, STATE_DIM, where)


def _nonempty_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise MultiBodyContractError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _matches(stored: float, recomputed: float, where: str,
             rtol: float = DERIVED_MATCH_RTOL, atol: float = 0.0) -> None:
    """A stored derived quantity must agree with the value recomputed from
    the primary cited inputs -- the contract keeps one source of truth."""
    if abs(stored - recomputed) > max(atol, rtol * abs(recomputed)):
        raise MultiBodyContractError(
            f"{where}: stored {stored!r} disagrees with the recomputed {recomputed!r} "
            f"by more than {rtol:g} relative -- derived quantities are recomputed, "
            "not carried")


def _jacobi_match(stored: float, recomputed: float, where: str) -> None:
    _matches(stored, recomputed, where, rtol=JACOBI_MATCH_RTOL, atol=JACOBI_MATCH_ATOL)


# ---------------------------------------------------------------------------
# the CR3BP conventions, implemented once
# ---------------------------------------------------------------------------


def _hypot3(x: float, y: float, z: float) -> float:
    return math.sqrt(x * x + y * y + z * z)


def _jacobi_r(x: float, y: float, z: float, mu: float) -> tuple:
    r1 = _hypot3(x + mu, y, z)
    r2 = _hypot3(x - 1.0 + mu, y, z)
    if r1 == 0.0 or r2 == 0.0:
        raise MultiBodyContractError(
            f"pseudo-potential singular at ({x}, {y}, {z}): a primary is occupied")
    return r1, r2


def _check_mu(mu: Any) -> float:
    m = _finite(mu, "mu")
    if not 0.0 < m <= 0.5:
        raise MultiBodyContractError(f"mu: must lie in (0, 0.5], got {m}")
    return m


def cr3bp_pseudo_potential(x: float, y: float, z: float, mu: float) -> float:
    """The contract pseudo-potential ``Omega`` (canonical units) at
    ``(x, y, z)``: ``(x^2 + y^2)/2 + mu*(1 - mu)/2 + (1 - mu)/r1 + mu/r2``.
    The constant is the Koon-Marsden-Shankar choice that makes
    ``Omega(L4) = Omega(L5) = 3/2`` (so ``C_J = 3`` there, exactly)."""
    x, y, z = (_finite(v, f"coords[{n}]") for n, v in zip("xyz", (x, y, z)))
    mu = _check_mu(mu)
    r1, r2 = _jacobi_r(x, y, z, mu)
    return 0.5 * (x * x + y * y) + 0.5 * mu * (1.0 - mu) + (1.0 - mu) / r1 + mu / r2


def cr3bp_jacobi_constant(state: Sequence[float], mu: float) -> float:
    """The conserved Jacobi constant ``C_J = 2*Omega - |v|^2`` (canonical
    units) of a 6-component state ``(x, y, z, vx, vy, vz)``. The contract's
    ONLY Jacobi convention: every ``jacobi_c`` in every artifact means this
    function of the state it annotates."""
    x, y, z, vx, vy, vz = _vec(state, STATE_DIM, "jacobi state")
    omega = cr3bp_pseudo_potential(x, y, z, mu)
    return 2.0 * omega - (vx * vx + vy * vy + vz * vz)


def cr3bp_pseudo_potential_gradient(x: float, y: float, z: float, mu: float) -> tuple:
    """``(dOmega/dx, dOmega/dy, dOmega/dz)`` -- the analytic gradient the
    contract prescribes for residual evaluation (a finite-difference
    gradient is a producer-private detail; the reported residual is of
    this gradient)."""
    r1, r2 = _jacobi_r(x, y, z, mu)
    r1c, r2c = r1 * r1 * r1, r2 * r2 * r2
    gx = x - (1.0 - mu) * (x + mu) / r1c - mu * (x - 1.0 + mu) / r2c
    gy = y - (1.0 - mu) * y / r1c - mu * y / r2c
    gz = -(1.0 - mu) * z / r1c - mu * z / r2c
    return (gx, gy, gz)


def cr3bp_equilibrium_residual(x: float, y: float, z: float, mu: float) -> float:
    """Norm of the pseudo-potential gradient -- the residual an equilibrium
    artifact reports (canonical units)."""
    gx, gy, gz = cr3bp_pseudo_potential_gradient(x, y, z, mu)
    return _hypot3(gx, gy, gz)


def cr3bp_equations_of_motion(state: Sequence[float], mu: float) -> tuple:
    """The contract equations of motion in the rotating frame, canonical
    units: ``x'' - 2y' = dOmega/dx``, ``y'' + 2x' = dOmega/dy``, ``z'' =
    dOmega/dz``. Returns the 6-derivative ``(vx, vy, vz, ax, ay, az)``;
    the system is autonomous, so no time argument."""
    x, y, z, vx, vy, vz = _vec(state, STATE_DIM, "eom state")
    gx, gy, gz = cr3bp_pseudo_potential_gradient(x, y, z, mu)
    return (vx, vy, vz, gx + 2.0 * vy, gy - 2.0 * vx, gz)


def classify_monodromy(eigenvalues: Iterable[Sequence[float]],
                       tol: float = DEFAULT_STABILITY_TOL) -> str:
    """Classify a monodromy (or equilibrium linearisation) from its
    eigenvalues, given as ``[re, im]`` pairs:

    * ``"unstable"`` -- any ``|lambda|`` leaves the unit circle by more
      than ``tol`` (a symplectic map pairs ``lambda`` with ``1/lambda``,
      so decay is growth seen from the other side).
    * ``"marginally_stable"`` -- everything else on the unit circle with
      at least one eigenvalue at ``+1`` or ``-1`` within ``tol`` (the
      identity pair a CR3BP period map always carries, or a resonance).
    * ``"linearly_stable"`` -- everything else on the unit circle.
    """
    tol = _nonneg(tol, "classify_monodromy.tol")
    mags, pairs = [], []
    for i, pair in enumerate(eigenvalues):
        re, im = _vec(pair, 2, f"eigenvalues[{i}]")
        mags.append(math.hypot(re, im))
        pairs.append((re, im))
    if not mags:
        raise MultiBodyContractError("classify_monodromy: no eigenvalues given")
    if any(abs(m - 1.0) > tol for m in mags):
        return "unstable"
    for (re, im) in pairs:
        if abs(im) <= tol and min(abs(re - 1.0), abs(re + 1.0)) <= tol:
            return "marginally_stable"
    return "linearly_stable"


def document_to_json_text(doc: Mapping[str, Any]) -> str:
    """Serialize a contract document as strict JSON: ``allow_nan=False``
    makes a stray ``nan``/``inf`` an error at the boundary, not a document
    no reader downstream can parse."""
    return json.dumps(dict(doc), allow_nan=False)


# ---------------------------------------------------------------------------
# the system definition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Primary:
    """One primary, named and carried by its gravitational parameter --
    the directly measured quantity. Mass alone is never carried (m and G
    are not separately known to the precision this contract needs)."""

    name: str
    gm_km3_s2: float

    def __post_init__(self):
        object.__setattr__(self, "name", _nonempty_str(self.name, "Primary.name"))
        object.__setattr__(self, "gm_km3_s2", _pos(self.gm_km3_s2, "Primary.gm_km3_s2"))

    def to_document(self) -> dict:
        """Strict-JSON fragment for this primary."""
        return {"name": self.name, "gm_km3_s2": self.gm_km3_s2}


@dataclass(frozen=True)
class Provenance:
    """Who produced an artifact, from which run and upstream artifact.
    A document whose provenance cannot be named is an anecdote, so
    ``generated_by`` is required everywhere."""

    generated_by: str
    run_id: str = ""
    source_artifact_id: str = ""
    notes: str = ""

    def __post_init__(self):
        object.__setattr__(self, "generated_by",
                           _nonempty_str(self.generated_by, "Provenance.generated_by"))
        for name in ("run_id", "source_artifact_id", "notes"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise MultiBodyContractError(f"Provenance.{name}: expected str, got {value!r}")

    def to_document(self) -> dict:
        """Strict-JSON fragment for this provenance block."""
        return asdict(self)

    @classmethod
    def from_document(cls, doc: Any, where: str) -> "Provenance":
        """Parse/validate a provenance fragment."""
        if not isinstance(doc, Mapping):
            raise MultiBodyContractError(f"{where}: expected a mapping, got {type(doc).__name__}")
        for key in ("run_id", "source_artifact_id", "notes"):
            if key in doc and not isinstance(doc[key], str):
                raise MultiBodyContractError(f"{where}.{key}: expected str, got {doc[key]!r}")
        return cls(generated_by=_nonempty_str(doc.get("generated_by"), f"{where}.generated_by"),
                   run_id=str(doc.get("run_id", "")),
                   source_artifact_id=str(doc.get("source_artifact_id", "")),
                   notes=str(doc.get("notes", "")))


_CITATION_ITEMS = ("gm_km3_s2[primary_1]", "gm_km3_s2[primary_2]", "distance_km")


def _citation_tuple(value: Any) -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise MultiBodyContractError(
            f"MultiBodySystem.value_citations: expected an iterable of DataSource, got {value!r}")
    citations = tuple(value)
    if not citations:
        raise MultiBodyContractError("MultiBodySystem.value_citations: empty -- every "
                                     f"authority-bearing input {list(_CITATION_ITEMS)} "
                                     "carries its source")
    items = []
    for i, c in enumerate(citations):
        if not isinstance(c, DataSource):
            raise MultiBodyContractError(
                f"MultiBodySystem.value_citations[{i}] must be an "
                "orbitopt.data_provenance.DataSource")
        if c.provenance not in PROVENANCES:
            raise MultiBodyContractError(
                f"value_citations[{i}].provenance {c.provenance!r} not in {PROVENANCES}")
        _nonempty_str(c.item, f"value_citations[{i}].item")
        _nonempty_str(c.source, f"value_citations[{i}].source")
        items.append(c.item)
    for required in _CITATION_ITEMS:
        if required not in items:
            raise MultiBodyContractError(
                f"value_citations: {required!r} is not cited -- both gravitational "
                "parameters and the mean distance are authority-bearing inputs")
    return citations


@dataclass(frozen=True)
class MultiBodySystem:
    """The declared multi-body system: primaries (by cited GM), the mean
    primary separation, and the canonical DU/TU/VU scale set *derived*
    from them. ``mu`` and the units are properties, never inputs -- see
    the module docstring for why. Physical states are km / km/s / s;
    canonical states are DU / VU / TU on the synodic frame."""

    system_id: str
    primary_1: Primary
    primary_2: Primary
    distance_km: float
    value_citations: tuple
    provenance: Provenance = Provenance("orbitopt.astro.multibody")
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        sid = self.system_id
        if not isinstance(sid, str) or not _SYSTEM_ID_RE.match(sid):
            raise MultiBodyContractError(
                f"MultiBodySystem.system_id {sid!r}: expected a lowercase identifier "
                "matching ^[a-z0-9][a-z0-9._-]*$")
        for name in ("primary_1", "primary_2"):
            if not isinstance(getattr(self, name), Primary):
                raise MultiBodyContractError(f"MultiBodySystem.{name} must be a Primary")
        if self.primary_1.gm_km3_s2 < self.primary_2.gm_km3_s2:
            raise MultiBodyContractError(
                f"MultiBodySystem {sid}: primary_1 ({self.primary_1.name}, "
                f"gm={self.primary_1.gm_km3_s2}) is lighter than primary_2 "
                f"({self.primary_2.name}, gm={self.primary_2.gm_km3_s2}) -- the mu <= 0.5 "
                "convention orders the primaries by GM")
        object.__setattr__(self, "distance_km",
                           _pos(self.distance_km, "MultiBodySystem.distance_km"))
        object.__setattr__(self, "value_citations", _citation_tuple(self.value_citations))
        if not isinstance(self.provenance, Provenance):
            raise MultiBodyContractError("MultiBodySystem.provenance must be a Provenance")
        if not isinstance(self.metadata, Mapping):
            raise MultiBodyContractError("MultiBodySystem.metadata must be a mapping")

    # -- derived quantities: the single source of truth ---------------------

    @property
    def gm_total_km3_s2(self) -> float:
        """gm1 + gm2 (km^3/s^2)."""
        return self.primary_1.gm_km3_s2 + self.primary_2.gm_km3_s2

    @property
    def mu(self) -> float:
        """Mass parameter m2/(m1+m2), derived from the cited GMs."""
        return self.primary_2.gm_km3_s2 / self.gm_total_km3_s2

    @property
    def du_km(self) -> float:
        """Canonical length unit DU: the mean primary separation (km)."""
        return self.distance_km

    @property
    def tu_s(self) -> float:
        """Canonical time unit TU: ``sqrt(DU^3 / (gm1 + gm2))`` (s)."""
        return math.sqrt(self.distance_km ** 3 / self.gm_total_km3_s2)

    @property
    def vu_km_s(self) -> float:
        """Canonical velocity unit VU: ``DU / TU`` (km/s)."""
        return self.distance_km / self.tu_s

    def period_of_revolution_s(self) -> float:
        """Primary mutual orbital period: ``2*pi`` TU (s)."""
        return 2.0 * math.pi * self.tu_s

    # -- unit conversion (physical <-> canonical) ----------------------------

    def to_canonical_length(self, km: Any) -> float:
        """Physical length (km) -> canonical (DU)."""
        return _finite(km, "length_km") / self.du_km

    def to_physical_length(self, du: Any) -> float:
        """Canonical length (DU) -> physical (km)."""
        return _finite(du, "length_du") * self.du_km

    def to_canonical_velocity(self, km_s: Any) -> float:
        """Physical speed (km/s) -> canonical (VU)."""
        return _finite(km_s, "velocity_km_s") / self.vu_km_s

    def to_physical_velocity(self, vu: Any) -> float:
        """Canonical velocity (VU) -> physical (km/s)."""
        return _finite(vu, "velocity_vu") * self.vu_km_s

    def to_canonical_time(self, s: Any) -> float:
        """Physical duration (s) -> canonical (TU)."""
        return _finite(s, "time_s") / self.tu_s

    def to_physical_time(self, tu: Any) -> float:
        """Canonical time (TU) -> physical (s)."""
        return _finite(tu, "time_tu") * self.tu_s

    def to_canonical_state(self, r_km: Sequence[float], v_km_s: Sequence[float],
                           t_s: float) -> tuple:
        """Physical Cartesian state (km, km/s, s) -> canonical 7-tuple
        ``(x, y, z, vx, vy, vz, t_tu)``."""
        r = _vec(r_km, 3, "r_km")
        v = _vec(v_km_s, 3, "v_km_s")
        du, vu, tu = self.du_km, self.vu_km_s, self.tu_s
        return (r[0] / du, r[1] / du, r[2] / du,
                v[0] / vu, v[1] / vu, v[2] / vu,
                _finite(t_s, "t_s") / tu)

    def to_physical_state(self, state: Sequence[float]) -> tuple:
        """Canonical 7-tuple ``(x, y, z, vx, vy, vz, t_tu)`` -> physical
        7-tuple (km, km/s, s); the exact inverse of
        :meth:`to_canonical_state`."""
        s = _vec(state, 7, "canonical state")
        du, vu, tu = self.du_km, self.vu_km_s, self.tu_s
        return (s[0] * du, s[1] * du, s[2] * du,
                s[3] * vu, s[4] * vu, s[5] * vu,
                s[6] * tu)

    # -- documents -----------------------------------------------------------

    def to_document(self) -> dict:
        """Strict-JSON system document: all derived quantities written out
        so readers never re-derive them differently (and
        :func:`system_from_document` recomputes them to check)."""
        prov = dict(self.provenance.to_document())
        prov["value_citations"] = [asdict(c) for c in self.value_citations]
        doc = {
            "schema_version": CONTRACT_SCHEMA_VERSION,
            "artifact_kind": "system",
            "system_id": self.system_id,
            "frame": FRAME_SYNODIC,
            "primaries": {"primary_1": self.primary_1.to_document(),
                          "primary_2": self.primary_2.to_document()},
            "distance_km": self.distance_km,
            "mu": self.mu,
            "units": {"du_km": self.du_km, "tu_s": self.tu_s,
                      "vu_km_s": self.vu_km_s, "gm_total_km3_s2": self.gm_total_km3_s2},
            "provenance": prov,
        }
        if self.metadata:
            doc["metadata"] = dict(self.metadata)
        return doc


def system_from_document(doc: Any) -> MultiBodySystem:
    """Parse/validate a system document: schema first, then the algebra
    the schema cannot state -- ``mu`` and every unit recomputed from the
    cited primaries, citation coverage, the frame declaration."""
    gated = _version_gate(doc, "system", "system")
    primaries = gated["primaries"]
    system = MultiBodySystem(
        system_id=_nonempty_str(gated["system_id"], "system.system_id"),
        primary_1=Primary(name=_nonempty_str(primaries["primary_1"]["name"], "primary_1.name"),
                          gm_km3_s2=_pos(primaries["primary_1"]["gm_km3_s2"],
                                         "primary_1.gm_km3_s2")),
        primary_2=Primary(name=_nonempty_str(primaries["primary_2"]["name"], "primary_2.name"),
                          gm_km3_s2=_pos(primaries["primary_2"]["gm_km3_s2"],
                                         "primary_2.gm_km3_s2")),
        distance_km=_pos(gated["distance_km"], "system.distance_km"),
        value_citations=_citation_tuple([
            DataSource(item=c["item"], provenance=c["provenance"], source=c["source"],
                       accuracy=str(c.get("accuracy", "")), as_of=str(c.get("as_of", "")))
            for c in gated["provenance"]["value_citations"]
        ]),
        provenance=Provenance.from_document(
            {k: v for k, v in gated["provenance"].items() if k != "value_citations"},
            "system.provenance"),
        metadata=dict(gated.get("metadata", {})),
    )
    if gated["frame"] != FRAME_SYNODIC:
        raise MultiBodyContractError(
            f"system {system.system_id}: frame {gated['frame']!r} -- v1.0 defines only "
            f"{FRAME_SYNODIC!r}")
    _matches(_finite(gated["mu"], "system.mu"), system.mu, "system.mu")
    units = gated["units"]
    _matches(_pos(units["du_km"], "units.du_km"), system.du_km, "units.du_km")
    _matches(_pos(units["tu_s"], "units.tu_s"), system.tu_s, "units.tu_s")
    _matches(_pos(units["vu_km_s"], "units.vu_km_s"), system.vu_km_s, "units.vu_km_s")
    _matches(_pos(units["gm_total_km3_s2"], "units.gm_total_km3_s2"),
             system.gm_total_km3_s2, "units.gm_total_km3_s2")
    return system


# ---------------------------------------------------------------------------
# dynamical model + integrator interfaces
# ---------------------------------------------------------------------------


@runtime_checkable
class MultiBodyModel(Protocol):
    """The interface every E17 dynamical model implements. Canonical
    units and the synodic frame throughout: a model that thinks in km
    converts against its own :attr:`system`, not against the interface."""

    @property
    def system(self) -> MultiBodySystem:
        """The system this model propagates on."""
        ...

    def equations_of_motion(self, t_tu: float, state_canonical: Sequence[float]) -> tuple:
        """6-derivative ``(vx, vy, vz, ax, ay, az)`` of the canonical
        state at canonical time ``t_tu`` (a CR3BP model ignores the time;
        perturbed models do not)."""
        ...

    def variational_equations(self, t_tu: float,
                              state_canonical: Sequence[float]) -> tuple:
        """The variational (state-transition-matrix) right-hand side: the
        6x6 Jacobian of :meth:`equations_of_motion` with respect to the
        state, flattened row-major -- :data:`STM_FLAT_DIM` numbers.
        Integrators feed it to the STM ODE ``F' = J(state) F``."""
        ...

    def pseudo_potential(self, coords: Sequence[float]) -> float:
        """``Omega`` at canonical coordinates ``(x, y, z)``."""
        ...

    def jacobi_constant(self, state_canonical: Sequence[float]) -> float:
        """The conserved ``C_J`` of a canonical state. Any model claiming
        the contract must agree with :func:`cr3bp_jacobi_constant` at its
        own ``system.mu`` (the artifacts validate that way)."""
        ...


@runtime_checkable
class MultiBodyIntegrator(Protocol):
    """The interface every E17 propagator implements: integrate a model
    from one canonical state to a canonical terminal time and return the
    raw samples. What makes it a *contract* integrator is the return type:
    samples on the declared canonical time axis, sealable as evidence via
    :meth:`IntegratedTrajectory.to_artifact`."""

    def propagate(self, model: MultiBodyModel, initial_state: Sequence[float],
                  t0_tu: float, t1_tu: float) -> "IntegratedTrajectory":
        """Propagate ``initial_state`` from ``t0_tu`` to ``t1_tu``."""
        ...


@dataclass(frozen=True)
class IntegratedTrajectory:
    """Raw output of one integration: canonical-time nodes, canonical
    states, and the integrator's method name. Not yet evidence --
    :meth:`to_artifact` seals it (system id, mu, recomputed Jacobi
    ledger, provenance) into a contract document."""

    times_tu: tuple
    states: tuple
    method: str

    def __post_init__(self):
        times = _float_tuple(self.times_tu, "times_tu")
        states = _state_history(self.states, "states")
        if len(times) != len(states):
            raise MultiBodyContractError(
                f"IntegratedTrajectory: {len(times)} times vs {len(states)} states")
        for i in range(1, len(times)):
            if times[i] < times[i - 1]:
                raise MultiBodyContractError(
                    f"IntegratedTrajectory: times_tu decreases at index {i} "
                    f"({times[i - 1]} -> {times[i]})")
        object.__setattr__(self, "times_tu", times)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "method", _nonempty_str(self.method, "method"))

    def to_artifact(self, artifact_id: str, model: MultiBodyModel,
                    provenance: Provenance,
                    integrator: "IntegratorSpec | None" = None) -> "TrajectoryArtifact":
        """Seal this integration as a contract artifact against the model
        that produced it. The Jacobi ledger is recomputed here from the
        stored states -- an integrator's own conservation claim never
        enters the document."""
        mu = model.system.mu
        jacobi = tuple(cr3bp_jacobi_constant(s, mu) for s in self.states)
        drift = max(abs(c - jacobi[0]) for c in jacobi)
        return TrajectoryArtifact(
            artifact_id=artifact_id,
            system_id=model.system.system_id,
            mu=mu,
            state_representation="canonical_cartesian",
            times_tu=self.times_tu,
            states=self.states,
            jacobi_c=jacobi,
            jacobi_drift=drift,
            integrator=integrator or IntegratorSpec(self.method),
            provenance=provenance,
        )


# ---------------------------------------------------------------------------
# evidence artifacts
# ---------------------------------------------------------------------------


def _float_tuple(value: Any, where: str) -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise MultiBodyContractError(f"{where}: expected a list of numbers, got {value!r}")
    return tuple(_finite(v, f"{where}[{i}]") for i, v in enumerate(value))


def _state_history(value: Any, where: str) -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise MultiBodyContractError(f"{where}: expected a list of states, got {value!r}")
    states = tuple(_state(s, f"{where}[{i}]") for i, s in enumerate(value))
    if len(states) < 2:
        raise MultiBodyContractError(f"{where}: at least two samples required")
    return states


@dataclass(frozen=True)
class IntegratorSpec:
    """How a trajectory was produced: method name plus the tolerances
    actually requested of the integrator (evidence, not aspiration).
    Zero-valued tolerances mean "not declared", never "exact"."""

    method: str
    tolerance_rel: float = 0.0
    tolerance_abs: float = 0.0
    steps: int = 0

    def __post_init__(self):
        object.__setattr__(self, "method",
                           _nonempty_str(self.method, "IntegratorSpec.method"))
        object.__setattr__(self, "tolerance_rel",
                           _nonneg(self.tolerance_rel, "IntegratorSpec.tolerance_rel"))
        object.__setattr__(self, "tolerance_abs",
                           _nonneg(self.tolerance_abs, "IntegratorSpec.tolerance_abs"))
        steps = int(self.steps)
        if steps < 0:
            raise MultiBodyContractError(f"IntegratorSpec.steps: {self.steps} < 0")
        object.__setattr__(self, "steps", steps)

    def to_document(self) -> dict:
        """Strict-JSON fragment (declared values only)."""
        doc: dict = {"method": self.method}
        if self.tolerance_rel > 0.0:
            doc["tolerance_rel"] = self.tolerance_rel
        if self.tolerance_abs > 0.0:
            doc["tolerance_abs"] = self.tolerance_abs
        if self.steps > 0:
            doc["steps"] = self.steps
        return doc

    @classmethod
    def from_document(cls, doc: Any, where: str) -> "IntegratorSpec":
        """Parse/validate an integrator fragment."""
        if not isinstance(doc, Mapping):
            raise MultiBodyContractError(f"{where}: expected a mapping, got {type(doc).__name__}")
        return cls(method=_nonempty_str(doc.get("method"), f"{where}.method"),
                   tolerance_rel=_nonneg(doc.get("tolerance_rel", 0.0),
                                         f"{where}.tolerance_rel"),
                   tolerance_abs=_nonneg(doc.get("tolerance_abs", 0.0),
                                         f"{where}.tolerance_abs"),
                   steps=int(doc.get("steps", 0)))


@dataclass(frozen=True)
class TrajectoryArtifact:
    """One integrated trajectory as evidence: nodes, states, and the
    Jacobi ledger the contract RECOMPUTES from the states -- a
    ``jacobi_c`` column that does not match its own states is rejected at
    construction (canonical payloads), so conservation quality is a fact
    about the stored ledger (``jacobi_drift``), never a self-report."""

    artifact_id: str
    system_id: str
    mu: float
    state_representation: str
    times_tu: tuple
    states: tuple
    jacobi_c: tuple
    jacobi_drift: "float | None" = None
    integrator: IntegratorSpec = IntegratorSpec("unspecified")
    provenance: Provenance = Provenance("orbitopt.astro.multibody")
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "artifact_id",
                           _nonempty_str(self.artifact_id, "TrajectoryArtifact.artifact_id"))
        object.__setattr__(self, "system_id",
                           _nonempty_str(self.system_id, "TrajectoryArtifact.system_id"))
        object.__setattr__(self, "mu", _check_mu(self.mu))
        if self.state_representation not in STATE_REPRESENTATIONS:
            raise MultiBodyContractError(
                f"TrajectoryArtifact.state_representation {self.state_representation!r} "
                f"not in {STATE_REPRESENTATIONS}")
        times = _float_tuple(self.times_tu, "times_tu")
        if len(times) < 2:
            raise MultiBodyContractError("TrajectoryArtifact: at least two samples required")
        for i in range(1, len(times)):
            if times[i] < times[i - 1]:
                raise MultiBodyContractError(
                    f"TrajectoryArtifact: times_tu decreases at index {i}")
        states = _state_history(self.states, "states")
        if len(states) != len(times):
            raise MultiBodyContractError(
                f"TrajectoryArtifact: {len(times)} times vs {len(states)} states")
        jacobi = _float_tuple(self.jacobi_c, "jacobi_c")
        if len(jacobi) != len(times):
            raise MultiBodyContractError(
                f"TrajectoryArtifact: {len(times)} times vs {len(jacobi)} jacobi_c")
        if self.state_representation == "canonical_cartesian":
            for i, (s, c) in enumerate(zip(states, jacobi)):
                _jacobi_match(c, cr3bp_jacobi_constant(s, self.mu), f"jacobi_c[{i}]")
        recomputed = max(abs(c - jacobi[0]) for c in jacobi)
        if self.jacobi_drift is not None:
            _matches(_nonneg(self.jacobi_drift, "TrajectoryArtifact.jacobi_drift"),
                     recomputed, "TrajectoryArtifact.jacobi_drift",
                     rtol=1.0e-6, atol=1.0e-9)
        if not isinstance(self.integrator, IntegratorSpec):
            raise MultiBodyContractError("TrajectoryArtifact.integrator must be an "
                                         "IntegratorSpec")
        if not isinstance(self.provenance, Provenance):
            raise MultiBodyContractError("TrajectoryArtifact.provenance must be a Provenance")
        if not isinstance(self.metadata, Mapping):
            raise MultiBodyContractError("TrajectoryArtifact.metadata must be a mapping")
        object.__setattr__(self, "times_tu", times)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "jacobi_c", jacobi)
        object.__setattr__(self, "jacobi_drift", recomputed)

    def jacobi_conservation(self) -> float:
        """max |C_j - C_0| over the stored ledger -- the integrator's
        own books, recomputed from the artifact."""
        return max(abs(c - self.jacobi_c[0]) for c in self.jacobi_c)

    def to_document(self) -> dict:
        """Strict-JSON trajectory document."""
        doc = {
            "schema_version": CONTRACT_SCHEMA_VERSION,
            "artifact_kind": "trajectory",
            "artifact_id": self.artifact_id,
            "system_id": self.system_id,
            "mu": self.mu,
            "state_representation": self.state_representation,
            "times_tu": list(self.times_tu),
            "states": [list(s) for s in self.states],
            "jacobi_c": list(self.jacobi_c),
            "jacobi_drift": self.jacobi_drift,
            "integrator": self.integrator.to_document(),
            "provenance": self.provenance.to_document(),
        }
        if self.metadata:
            doc["metadata"] = dict(self.metadata)
        return doc


def trajectory_from_document(doc: Any,
                             system: "MultiBodySystem | None" = None) -> TrajectoryArtifact:
    """Parse/validate a trajectory document. With the ``system`` it
    claims, the check tightens: the declared mu must be that system's,
    and a ``physical_cartesian`` payload gets its Jacobi ledger
    recomputed in canonical units too (impossible without the system --
    which is exactly why the reference exists)."""
    gated = _version_gate(doc, "trajectory", "trajectory")
    if system is not None:
        if gated["system_id"] != system.system_id:
            raise MultiBodyContractError(
                f"trajectory declares system_id {gated['system_id']!r} but is validated "
                f"against {system.system_id!r}")
        _matches(_finite(gated["mu"], "trajectory.mu"), system.mu, "trajectory.mu")
    artifact = TrajectoryArtifact(
        artifact_id=gated["artifact_id"],
        system_id=gated["system_id"],
        mu=gated["mu"],
        state_representation=gated["state_representation"],
        times_tu=gated["times_tu"],
        states=gated["states"],
        jacobi_c=gated["jacobi_c"],
        jacobi_drift=(None if "jacobi_drift" not in gated
                      else _nonneg(gated["jacobi_drift"], "trajectory.jacobi_drift")),
        integrator=IntegratorSpec.from_document(
            gated.get("integrator", {"method": "unspecified"}), "trajectory.integrator"),
        provenance=Provenance.from_document(gated["provenance"], "trajectory.provenance"),
        metadata=dict(gated.get("metadata", {})),
    )
    if system is not None and artifact.state_representation == "physical_cartesian":
        du, vu = system.du_km, system.vu_km_s
        for i, (s, c) in enumerate(zip(artifact.states, artifact.jacobi_c)):
            canonical = (s[0] / du, s[1] / du, s[2] / du,
                         s[3] / vu, s[4] / vu, s[5] / vu)
            _jacobi_match(c, cr3bp_jacobi_constant(canonical, system.mu),
                          f"trajectory.jacobi_c[{i}] (physical)")
    return artifact


@dataclass(frozen=True)
class EquilibriumArtifact:
    """A libration point as evidence: coordinates plus Jacobi constant
    and gradient residual, both RECOMPUTED from the coordinates at the
    artifact's mu -- an equilibrium cannot cite a convention it does not
    satisfy, and L4/L5 cannot disagree with the equilateral triangle."""

    artifact_id: str
    system_id: str
    mu: float
    point: str
    coordinates_canonical: tuple
    jacobi_c: float
    residual_norm: float
    method: str = "analytic"
    tolerance: float = 1.0e-9
    provenance: Provenance = Provenance("orbitopt.astro.multibody")
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "artifact_id",
                           _nonempty_str(self.artifact_id, "EquilibriumArtifact.artifact_id"))
        object.__setattr__(self, "system_id",
                           _nonempty_str(self.system_id, "EquilibriumArtifact.system_id"))
        mu = _check_mu(self.mu)
        object.__setattr__(self, "mu", mu)
        if self.point not in LIBRATION_POINTS:
            raise MultiBodyContractError(
                f"EquilibriumArtifact.point {self.point!r} not in {LIBRATION_POINTS}")
        if self.method not in EQUILIBRIUM_METHODS:
            raise MultiBodyContractError(
                f"EquilibriumArtifact.method {self.method!r} not in {EQUILIBRIUM_METHODS}")
        coords = _vec(self.coordinates_canonical, 3, "coordinates_canonical")
        object.__setattr__(self, "coordinates_canonical", coords)
        x, y, z = coords
        if self.point in ("L1", "L2", "L3") and (abs(y) > 1.0e-12 or abs(z) > 1.0e-12):
            raise MultiBodyContractError(
                f"equilibrium {self.point}: collinear points sit on the x axis "
                f"(|y|={abs(y):g}, |z|={abs(z):g} must be <= 1e-12)")
        if self.point in ("L4", "L5"):
            expected_x = 0.5 - mu
            expected_y = math.sqrt(3.0) / 2.0 * (1.0 if self.point == "L4" else -1.0)
            if max(abs(x - expected_x), abs(y - expected_y), abs(z)) > 1.0e-12:
                raise MultiBodyContractError(
                    f"equilibrium {self.point}: coordinates {coords} are not the "
                    f"equilateral triangle ({expected_x}, {expected_y}, 0) to 1e-12 -- "
                    "the CR3BP has no free parameter here")
        if self.point == "L1" and not -mu < x < 1.0 - mu:
            raise MultiBodyContractError(f"equilibrium L1: x={x} not between the primaries")
        if self.point == "L2" and not x > 1.0 - mu:
            raise MultiBodyContractError(f"equilibrium L2: x={x} not beyond the secondary")
        if self.point == "L3" and not x < -mu:
            raise MultiBodyContractError(f"equilibrium L3: x={x} not beyond the primary")
        jacobi = _finite(self.jacobi_c, "EquilibriumArtifact.jacobi_c")
        _jacobi_match(jacobi, 2.0 * cr3bp_pseudo_potential(x, y, z, mu),
                      "EquilibriumArtifact.jacobi_c")
        residual = _nonneg(self.residual_norm, "EquilibriumArtifact.residual_norm")
        _matches(residual, cr3bp_equilibrium_residual(x, y, z, mu),
                 "EquilibriumArtifact.residual_norm", rtol=1.0e-6, atol=1.0e-15)
        tol = _pos(self.tolerance, "EquilibriumArtifact.tolerance")
        if residual > tol:
            raise MultiBodyContractError(
                f"equilibrium {self.point}: residual {residual:g} exceeds declared "
                f"tolerance {tol:g}")
        object.__setattr__(self, "jacobi_c", jacobi)
        object.__setattr__(self, "residual_norm", residual)
        object.__setattr__(self, "tolerance", tol)
        if not isinstance(self.provenance, Provenance):
            raise MultiBodyContractError("EquilibriumArtifact.provenance must be a Provenance")
        if not isinstance(self.metadata, Mapping):
            raise MultiBodyContractError("EquilibriumArtifact.metadata must be a mapping")

    def to_document(self) -> dict:
        """Strict-JSON equilibrium document."""
        doc = {
            "schema_version": CONTRACT_SCHEMA_VERSION,
            "artifact_kind": "equilibrium",
            "artifact_id": self.artifact_id,
            "system_id": self.system_id,
            "mu": self.mu,
            "point": self.point,
            "coordinates_canonical": list(self.coordinates_canonical),
            "jacobi_c": self.jacobi_c,
            "residual_norm": self.residual_norm,
            "method": self.method,
            "tolerance": self.tolerance,
            "provenance": self.provenance.to_document(),
        }
        if self.metadata:
            doc["metadata"] = dict(self.metadata)
        return doc


def equilibrium_from_document(doc: Any,
                              system: "MultiBodySystem | None" = None) -> EquilibriumArtifact:
    """Parse/validate an equilibrium document (and, with its system, that
    the mu really is that system's)."""
    gated = _version_gate(doc, "equilibrium", "equilibrium")
    if system is not None:
        if gated["system_id"] != system.system_id:
            raise MultiBodyContractError(
                f"equilibrium declares system_id {gated['system_id']!r} but is validated "
                f"against {system.system_id!r}")
        _matches(_finite(gated["mu"], "equilibrium.mu"), system.mu, "equilibrium.mu")
    return EquilibriumArtifact(
        artifact_id=gated["artifact_id"],
        system_id=gated["system_id"],
        mu=gated["mu"],
        point=gated["point"],
        coordinates_canonical=gated["coordinates_canonical"],
        jacobi_c=gated["jacobi_c"],
        residual_norm=gated["residual_norm"],
        method=gated["method"],
        tolerance=_pos(gated.get("tolerance", 1.0e-9), "equilibrium.tolerance"),
        provenance=Provenance.from_document(gated["provenance"], "equilibrium.provenance"),
        metadata=dict(gated.get("metadata", {})),
    )


@dataclass(frozen=True)
class PeriodicOrbitArtifact:
    """A periodic orbit as evidence: one full period of states on the
    canonical time axis, the period itself, the closure gap (the state
    discrepancy after one period, in the payload's own units), and the
    planar/member flags downstream continuation and manifold work reads.
    The gap is recomputed from the stored samples at construction -- a
    "periodic" orbit that does not close to its own reported gap is
    rejected."""

    artifact_id: str
    system_id: str
    mu: float
    state_representation: str
    times_tu: tuple
    states: tuple
    period_tu: float
    closed_gap: float = 0.0
    planar: bool = False
    member_of: str = ""
    integrator: IntegratorSpec = IntegratorSpec("unspecified")
    provenance: Provenance = Provenance("orbitopt.astro.multibody")
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "artifact_id",
                           _nonempty_str(self.artifact_id, "PeriodicOrbitArtifact.artifact_id"))
        object.__setattr__(self, "system_id",
                           _nonempty_str(self.system_id, "PeriodicOrbitArtifact.system_id"))
        object.__setattr__(self, "mu", _check_mu(self.mu))
        if self.state_representation not in STATE_REPRESENTATIONS:
            raise MultiBodyContractError(
                f"PeriodicOrbitArtifact.state_representation "
                f"{self.state_representation!r} not in {STATE_REPRESENTATIONS}")
        times = _float_tuple(self.times_tu, "times_tu")
        if len(times) < 2:
            raise MultiBodyContractError("PeriodicOrbitArtifact: at least two samples")
        for i in range(1, len(times)):
            if times[i] < times[i - 1]:
                raise MultiBodyContractError(
                    f"PeriodicOrbitArtifact: times_tu decreases at index {i}")
        states = _state_history(self.states, "states")
        if len(states) != len(times):
            raise MultiBodyContractError(
                f"PeriodicOrbitArtifact: {len(times)} times vs {len(states)} states")
        if abs((times[-1] - times[0]) - self.period_tu) > 1.0e-9 * max(1.0, self.period_tu):
            raise MultiBodyContractError(
                f"PeriodicOrbitArtifact: period_tu {self.period_tu} does not match the "
                f"span of times_tu ({times[-1] - times[0]}) -- one period = one span")
        gap = _nonneg(self.closed_gap, "PeriodicOrbitArtifact.closed_gap")
        recomputed = math.sqrt(sum((states[0][i] - states[-1][i]) ** 2
                                   for i in range(STATE_DIM)))
        if recomputed > max(gap, 1.0e-12) * 2.0 + 1.0e-12:
            raise MultiBodyContractError(
                f"PeriodicOrbitArtifact: stored closed_gap {gap:g} understates the "
                f"recomputed closure error {recomputed:g}")
        if not isinstance(self.integrator, IntegratorSpec):
            raise MultiBodyContractError("PeriodicOrbitArtifact.integrator must be an "
                                         "IntegratorSpec")
        if not isinstance(self.provenance, Provenance):
            raise MultiBodyContractError("PeriodicOrbitArtifact.provenance must be a Provenance")
        if not isinstance(self.metadata, Mapping):
            raise MultiBodyContractError("PeriodicOrbitArtifact.metadata must be a mapping")
        object.__setattr__(self, "times_tu", times)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "closed_gap", recomputed)
        object.__setattr__(self, "period_tu", _pos(self.period_tu, "period_tu"))

    def to_document(self) -> dict:
        """Strict-JSON periodic-orbit document."""
        doc = {
            "schema_version": CONTRACT_SCHEMA_VERSION,
            "artifact_kind": "periodic_orbit",
            "artifact_id": self.artifact_id,
            "system_id": self.system_id,
            "mu": self.mu,
            "state_representation": self.state_representation,
            "times_tu": list(self.times_tu),
            "states": [list(s) for s in self.states],
            "period_tu": self.period_tu,
            "closed_gap": self.closed_gap,
            "planar": bool(self.planar),
            "integrator": self.integrator.to_document(),
            "provenance": self.provenance.to_document(),
        }
        if self.member_of:
            doc["member_of"] = self.member_of
        if self.metadata:
            doc["metadata"] = dict(self.metadata)
        return doc


def periodic_orbit_from_document(doc: Any, system: "MultiBodySystem | None" = None
                                 ) -> PeriodicOrbitArtifact:
    """Parse/validate a periodic-orbit document: states, canonical time
    axis, period/span agreement and closure gap are all recomputed from
    the stored samples; with the ``system`` it claims given, the mu must
    really be that system's."""
    gated = _version_gate(doc, "periodic_orbit", "periodic_orbit")
    if system is not None:
        if gated["system_id"] != system.system_id:
            raise MultiBodyContractError(
                f"periodic orbit declares system_id {gated['system_id']!r} but is "
                f"validated against {system.system_id!r}")
        _matches(_finite(gated["mu"], "periodic_orbit.mu"), system.mu, "periodic_orbit.mu")
    artifact = PeriodicOrbitArtifact(
        artifact_id=gated["artifact_id"],
        system_id=gated["system_id"],
        mu=gated["mu"],
        state_representation=gated["state_representation"],
        times_tu=gated["times_tu"],
        states=gated["states"],
        period_tu=gated["period_tu"],
        closed_gap=_nonneg(gated.get("closed_gap", 0.0), "periodic_orbit.closed_gap"),
        planar=bool(gated.get("planar", False)),
        member_of=str(gated.get("member_of", "")),
        integrator=IntegratorSpec.from_document(
            gated.get("integrator", {"method": "unspecified"}), "periodic_orbit.integrator"),
        provenance=Provenance.from_document(gated["provenance"], "periodic_orbit.provenance"),
        metadata=dict(gated.get("metadata", {})),
    )
    return artifact


@dataclass(frozen=True)
class StabilityCertificate:
    """A stability verdict as evidence: the eigenvalue list is the data,
    the classification is DERIVED (and re-derived at construction from
    the stored eigenvalues and tolerance), and the Lyapunov exponent and
    trace carry what a reader needs without redoing the algebra. A
    certificate whose classification does not follow from its own
    eigenvalues is not a certificate."""

    artifact_id: str
    system_id: str
    mu: float
    target_kind: str
    target_artifact_id: str
    eigenvalues: tuple
    classification: str
    method: str = "monodromy"
    tolerance: float = DEFAULT_STABILITY_TOL
    provenance: Provenance = Provenance("orbitopt.astro.multibody")
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "artifact_id",
                           _nonempty_str(self.artifact_id, "StabilityCertificate.artifact_id"))
        object.__setattr__(self, "system_id",
                           _nonempty_str(self.system_id, "StabilityCertificate.system_id"))
        object.__setattr__(self, "mu", _check_mu(self.mu))
        if self.target_kind not in ("periodic_orbit", "equilibrium"):
            raise MultiBodyContractError(
                f"StabilityCertificate.target_kind {self.target_kind!r}")
        object.__setattr__(self, "target_artifact_id",
                           _nonempty_str(self.target_artifact_id,
                                         "StabilityCertificate.target_artifact_id"))
        if self.method not in STABILITY_METHODS:
            raise MultiBodyContractError(
                f"StabilityCertificate.method {self.method!r} not in {STABILITY_METHODS}")
        tol = _pos(self.tolerance, "StabilityCertificate.tolerance")
        if isinstance(self.eigenvalues, (str, bytes)) or not isinstance(
                self.eigenvalues, Iterable):
            raise MultiBodyContractError(
                "StabilityCertificate.eigenvalues: expected a list of [re, im] pairs")
        eigenvalues = tuple(_vec(p, 2, f"eigenvalues[{i}]")
                            for i, p in enumerate(self.eigenvalues))
        if len(eigenvalues) < 2:
            raise MultiBodyContractError("StabilityCertificate: at least 2 eigenvalues")
        derived = classify_monodromy(eigenvalues, tol)
        if self.classification != derived:
            raise MultiBodyContractError(
                f"StabilityCertificate.classification {self.classification!r} does not "
                f"follow from the stored eigenvalues at tolerance {tol:g} -- the derived "
                f"value is {derived!r}")
        if not isinstance(self.provenance, Provenance):
            raise MultiBodyContractError("StabilityCertificate.provenance must be a Provenance")
        if not isinstance(self.metadata, Mapping):
            raise MultiBodyContractError("StabilityCertificate.metadata must be a mapping")
        object.__setattr__(self, "eigenvalues", eigenvalues)
        object.__setattr__(self, "tolerance", tol)
        object.__setattr__(self, "classification", derived)

    @property
    def lyapunov_index(self) -> float:
        """max(0, max_j ln|lambda_j|) over the stored eigenvalues, per
        period -- derived, never carried."""
        nu = max(math.log(math.hypot(re, im)) for (re, im) in self.eigenvalues)
        return max(nu, 0.0)

    @property
    def monodromy_trace(self) -> float:
        """Sum of the stored eigenvalue real parts -- derived."""
        return sum(re for (re, _) in self.eigenvalues)

    @property
    def unstable(self) -> bool:
        """Convenience: the stored classification is ``"unstable"``."""
        return self.classification == "unstable"

    def to_document(self) -> dict:
        """Strict-JSON stability certificate."""
        doc = {
            "schema_version": CONTRACT_SCHEMA_VERSION,
            "artifact_kind": "stability_certificate",
            "artifact_id": self.artifact_id,
            "system_id": self.system_id,
            "mu": self.mu,
            "target_kind": self.target_kind,
            "target_artifact_id": self.target_artifact_id,
            "eigenvalues": [[re, im] for (re, im) in self.eigenvalues],
            "classification": self.classification,
            "lyapunov_index": self.lyapunov_index,
            "monodromy_trace": self.monodromy_trace,
            "method": self.method,
            "tolerance": self.tolerance,
            "provenance": self.provenance.to_document(),
        }
        if self.metadata:
            doc["metadata"] = dict(self.metadata)
        return doc


def stability_certificate_from_document(doc: Any,
                                        system: "MultiBodySystem | None" = None
                                        ) -> StabilityCertificate:
    """Parse/validate a stability certificate (and, with its system, that
    the mu really is that system's)."""
    gated = _version_gate(doc, "stability_certificate", "stability certificate")
    if system is not None:
        if gated["system_id"] != system.system_id:
            raise MultiBodyContractError(
                f"certificate declares system_id {gated['system_id']!r} but is validated "
                f"against {system.system_id!r}")
        _matches(_finite(gated["mu"], "certificate.mu"), system.mu, "certificate.mu")
    cert = StabilityCertificate(
        artifact_id=gated["artifact_id"],
        system_id=gated["system_id"],
        mu=gated["mu"],
        target_kind=gated["target_kind"],
        target_artifact_id=gated["target_artifact_id"],
        eigenvalues=gated["eigenvalues"],
        classification=gated["classification"],
        method=gated.get("method", "monodromy"),
        tolerance=_pos(gated.get("tolerance", DEFAULT_STABILITY_TOL), "certificate.tolerance"),
        provenance=Provenance.from_document(gated["provenance"], "certificate.provenance"),
        metadata=dict(gated.get("metadata", {})),
        )
    if "lyapunov_index" in gated:
        _matches(_nonneg(gated["lyapunov_index"], "certificate.lyapunov_index"),
                 cert.lyapunov_index, "certificate.lyapunov_index",
                 rtol=1.0e-9, atol=1.0e-15)
    if "monodromy_trace" in gated:
        _matches(_finite(gated["monodromy_trace"], "certificate.monodromy_trace"),
                 cert.monodromy_trace, "certificate.monodromy_trace",
                 rtol=1.0e-9, atol=1.0e-12)
    return cert


# ---------------------------------------------------------------------------
# built-in verified parameter presets
# ---------------------------------------------------------------------------


def _citation(item: str, provenance: str, source: str, accuracy: str = "",
              as_of: str = "") -> DataSource:
    return DataSource(item=item, provenance=provenance, source=source,
                      accuracy=accuracy, as_of=as_of)


# The GM sources below were checked against the NAIF generic text kernel
# gm_de431.tpc (JPL DE431 masses). GM_Earth is the one preset value that
# does not match it; its origin is unverified and the citation says so.
_DE431 = "JPL DE431 masses, NAIF generic kernel gm_de431.tpc"
_GM_EARTH = ("GM_Earth 398600.435513 km^3/s^2; origin unverified: it is "
             "7.7e-5 km^3/s^2 (1.9e-10 relative) above the DE431 value "
             "BODY399_GM = 398600.435436 (gm_de431.tpc)")
_E1 = _citation("gm_km3_s2[primary_1]", "official", _DE431, _GM_EARTH, "2014")
_E2 = _citation("gm_km3_s2[primary_2]", "official", f"{_DE431}, BODY301_GM",
                "GM_Moon 4902.800066 km^3/s^2 (BODY301_GM = 4902.8000661638 "
                "rounded to 6 decimals)", "2014")
_D_MOON = _citation("distance_km", "official",
                    "NASA GSFC Moon Fact Sheet, semimajor axis 0.3844e6 km; the "
                    "conventional CR3BP length unit, not an ephemeris fit",
                    "384400.0 km mean orbital radius", "")
_J1 = _citation("gm_km3_s2[primary_1]", "official", f"{_DE431}, BODY10_GM",
                "GM_Sun 132712440041.93936 km^3/s^2 (BODY10_GM = "
                "1.3271244004193938e11)", "2014")
_E_GM = _citation("gm_km3_s2[primary_2]", "official", _DE431, _GM_EARTH, "2014")
_D_AU = _citation("distance_km", "official",
                  "IAU 2012 Resolution B2, nominal astronomical unit "
                  "149597870700 m (exact)", "149597870.7 km (nominal)", "2012")
_J_GM = _citation("gm_km3_s2[primary_2]", "official", f"{_DE431}, BODY599_GM",
                  "GM_Jupiter 126686534.0 km^3/s^2 (BODY599_GM = "
                  "126686534.9218 truncated, 7e-9 relative)", "2014")
_D_JUP = _citation("distance_km", "official",
                   "NASA GSFC Jupiter Fact Sheet, semimajor axis 778.479e6 km",
                   "778479800.0 km (mean)", "")


PRESET_SYSTEMS: Mapping[str, MultiBodySystem] = {
    "earth-moon": MultiBodySystem(
        system_id="earth-moon",
        primary_1=Primary(name="Earth", gm_km3_s2=398600.435513),
        primary_2=Primary(name="Moon", gm_km3_s2=4902.800066),
        distance_km=384400.0,
        value_citations=(_E1, _E2, _D_MOON),
        metadata={"label": "Earth-Moon CR3BP",
                  "note": "GM_Moon is the DE431 value; GM_Earth is within "
                          "2e-10 of DE431 (origin unverified); distance is "
                          "the conventional mean orbital radius"}),
    "sun-earth": MultiBodySystem(
        system_id="sun-earth",
        primary_1=Primary(name="Sun", gm_km3_s2=132712440041.93936),
        primary_2=Primary(name="Earth", gm_km3_s2=398600.435513),
        distance_km=149597870.7,
        value_citations=(_J1, _E_GM, _D_AU),
        metadata={"label": "Sun-Earth CR3BP (Earth-only GM, Moon excluded)",
                  "note": "the second primary is the Earth alone (GM_Earth), "
                          "not the Earth-Moon barycentre: mu = 3.0035e-6, "
                          "against 3.0404e-6 for a Sun-(Earth+Moon) model; "
                          "GM_Sun is the DE431 value; distance is the "
                          "nominal AU (exact by definition)"}),
    "sun-jupiter": MultiBodySystem(
        system_id="sun-jupiter",
        primary_1=Primary(name="Sun", gm_km3_s2=132712440041.93936),
        primary_2=Primary(name="Jupiter", gm_km3_s2=126686534.0),
        distance_km=778479800.0,
        value_citations=(_J1, _J_GM, _D_JUP),
        metadata={"label": "Sun-Jupiter CR3BP",
                  "note": "GM_Jupiter is the DE431 planet value, truncated; "
                          "distance is Jupiter's semimajor axis"}),
}


def system_from_preset(system_id: str) -> MultiBodySystem:
    """The built-in verified preset for ``system_id`` (one of
    :func:`preset_system_ids`). The returned system cites its constants;
    nothing here is fitted or rounded for convenience."""
    try:
        return PRESET_SYSTEMS[system_id]
    except KeyError:
        raise MultiBodyContractError(
            f"unknown preset {system_id!r}; built-in presets: "
            f"{sorted(PRESET_SYSTEMS)}") from None


def preset_system_ids() -> tuple:
    """The preset system ids shipped with the contract."""
    return tuple(sorted(PRESET_SYSTEMS))
