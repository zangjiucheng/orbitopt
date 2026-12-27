"""External CR3BP reference comparison against the JPL periodic-orbit catalog
(R02-03, task #618).

The in-house periodic-orbit machinery (:mod:`orbitopt.astro.periodic_orbits`)
is not its own evidence. This module compares it against an external,
pinned catalog: the NASA/JPL Three-Body Periodic Orbits API, version 1.0
(2020 June), vendored by :mod:`scripts.fetch_jpl_cr3bp_reference` as
``orbitopt/data/jpl_cr3bp_reference.json``. The vendored file records the
API version, the retrieval date and the SHA-256 of every raw API response;
:func:`load_jpl_catalog` refuses a file whose own SHA-256 differs from
:data:`CATALOG_SHA256`, so a changed upstream cannot silently re-baseline
the comparison.

Coverage: one Earth-Moon member per required family/branch -- L1 and L2
halo, northern and southern; L1 and L2 planar Lyapunov; and the distant
retrograde orbit family. :func:`compare_catalog` reports coverage against
:data:`REQUIRED_COVERAGE` explicitly.

Each orbit is judged on two independent legs, and both must pass:

1. **Independent propagation.** The published state is propagated for one
   published period with a right-hand side and a Jacobi-constant formula
   written in this module -- not :mod:`orbitopt.astro.cr3bp` -- at
   ``rtol 2.3e-14 / atol 3e-15``. Closure and the recomputed Jacobi
   constant must match the publication.
2. **In-house correction.** The published state, projected onto its
   symmetry crossing form (the components the crossing corrector holds at
   zero), is corrected by the in-house symmetric corrector at the JPL mass
   ratio. The corrected state, period and Jacobi constant must agree with
   the publication, and the corrected orbit must itself close to the
   contract gate.

The mass ratio is taken from the catalog, not from the ``earth-moon``
preset: the preset's ``mu`` (from DE431 GMs) differs from JPL's by
``1.3e-9`` absolute, which would otherwise show up as a spurious
state/period disagreement. :func:`jpl_system` rebuilds a
:class:`~orbitopt.astro.multibody.MultiBodySystem` whose GMs reproduce
JPL's ``mass_ratio`` and whose DU/TU reproduce JPL's ``lunit``/``tunit``
(``GM_total = DU**3 / TU**2``), so canonical dynamics depend only on the
catalog's ``mu``.

Tolerances are frozen in :data:`TOLERANCES` below, before comparison: they
sit one to three orders of magnitude above the integration and Newton
floors (``rtol 1e-13`` correctors, ``2.3e-14`` independent propagation,
Newton residual ``1e-13``) and well below any physically meaningful
canonical displacement (``1e-9`` DU is ``0.39`` m on JPL's length unit).
A failed orbit is reported as ``passed: false`` with the measured values
and the failing check named -- never raised away.

    from orbitopt.astro.external_cr3bp import compare_catalog
    report = compare_catalog()
    report.all_passed, report.to_document()["entries"][0]["checks"]
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from importlib import resources
from typing import Any, Mapping, Sequence

from orbitopt.astro.cr3bp import CR3BPModel
from orbitopt.astro.multibody import MultiBodySystem, Primary
from orbitopt.astro.periodic_orbits import (
    CLOSURE_CONTRACT,
    correct_planar,
    correct_xz,
)
from orbitopt.data_provenance import DataSource

#: SHA-256 of ``src/orbitopt/data/jpl_cr3bp_reference.json`` as vendored by
#: ``scripts/fetch_jpl_cr3bp_reference.py`` (retrieved 2026-12-20). Changing
#: the catalog means re-running that script and re-pinning this digest in
#: the same commit, deliberately.
CATALOG_SHA256 = "3bfe50b3831a92b33c6af4820541a5d5ea704c52ad051ed9e6191c8644cc6f4d"
CATALOG_RESOURCE = "data/jpl_cr3bp_reference.json"

#: SHA-256 of ``src/orbitopt/data/jpl_cr3bp_extended.json`` covering 15 real
#: JPL periodic-orbit families across Earth-Moon (incl. Gateway 9:2 NRHO),
#: Sun-Earth (L1/L2 Halo, Lyapunov, DRO), Sun-Mars and Jupiter-Europa.
EXTENDED_CATALOG_SHA256 = "9992055bb195cc038a29a6329865d07c26981559f7cf93ee41a4b4c6e9e13a98"
EXTENDED_CATALOG_RESOURCE = "data/jpl_cr3bp_extended.json"

#: Integration tolerances of the independent leg (same notch as the
#: E17-06 benchmark's independent check, one above the DOP853 floor).
INDEPENDENT_RTOL = 2.3e-14
INDEPENDENT_ATOL = 3.0e-15

#: Family/branch coverage the task requires. Keys are
#: ``(family, libration_point, branch)`` with ``None`` where the family has
#: neither (DRO) or no branch (Lyapunov).
REQUIRED_COVERAGE = frozenset({
    ("halo", 1, "N"), ("halo", 1, "S"), ("halo", 2, "N"), ("halo", 2, "S"),
    ("lyapunov", 1, None), ("lyapunov", 2, None),
    ("dro", None, None),
})

_FAMILIES = ("halo", "lyapunov", "dro")
_BRANCHES = ("N", "S", None)


class ExternalReferenceError(ValueError):
    """The vendored catalog is corrupt, mismatched or tampered with, or an
    entry cannot be compared (unknown family, bad crossing form)."""


@dataclass(frozen=True)
class Tolerances:
    """Frozen comparison gates, stated before any comparison is run.

    ``state_inf``/``period``/``jacobi`` bound the agreement between the
    in-house corrected orbit and the published entry. ``nonfree`` bounds
    the published entry's components that the crossing symmetry holds at
    zero (they are solver noise in the publication, not data).
    ``independent_closure`` bounds the one-period closure of the published
    state under the independent propagation; ``corrected_closure`` is the
    existing contract gate (:data:`orbitopt.astro.periodic_orbits.CLOSURE_CONTRACT`).
    ``mu_rel`` bounds the derived ``mu`` of :func:`jpl_system` against the
    catalog's ``mass_ratio``.
    """

    state_inf: float = 1.0e-9
    period: float = 1.0e-9
    jacobi: float = 1.0e-10
    nonfree: float = 1.0e-9
    independent_closure: float = 1.0e-10
    corrected_closure: float = CLOSURE_CONTRACT
    mu_rel: float = 1.0e-12


TOLERANCES = Tolerances()


def _finite(value: Any, where: str) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ExternalReferenceError(f"{where}: expected a finite number, got {value!r}")
    return v


def _six(value: Any, where: str = "state") -> tuple:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 6:
        raise ExternalReferenceError(f"{where}: expected 6 numbers, got {value!r}")
    return tuple(_finite(c, f"{where}[{i}]") for i, c in enumerate(value))


@dataclass(frozen=True)
class ExternalEntry:
    """One published periodic orbit, canonical synodic state, exactly as
    vendored. ``state`` is *not* projected onto a crossing form here; the
    projection is a comparison step, recorded as the ``nonfree`` check."""

    entry_id: str
    family: str
    libration_point: int | None
    branch: str | None
    state: tuple
    jacobi_c: float
    period_tu: float
    stability_index: float
    mass_ratio: float
    lunit_km: float
    tunit_s: float
    target_period_tu: float = 0.0

    def __post_init__(self):
        if not self.entry_id:
            raise ExternalReferenceError("ExternalEntry.entry_id: expected a non-empty string")
        if self.family not in _FAMILIES:
            raise ExternalReferenceError(
                f"ExternalEntry.family {self.family!r}: expected one of {_FAMILIES}")
        if self.family == "dro":
            if self.libration_point is not None or self.branch is not None:
                raise ExternalReferenceError("DRO entries carry no libration point or branch")
        else:
            if self.libration_point not in (1, 2, 3):
                raise ExternalReferenceError(
                    f"{self.family}: libration_point must be 1, 2 or 3, got "
                    f"{self.libration_point!r}")
            if self.family == "halo" and self.branch not in ("N", "S"):
                raise ExternalReferenceError(f"halo branch must be 'N' or 'S', got {self.branch!r}")
            if self.family == "lyapunov" and self.branch is not None:
                raise ExternalReferenceError("Lyapunov entries carry no branch")
        object.__setattr__(self, "state", _six(self.state, "ExternalEntry.state"))
        for name in ("jacobi_c", "period_tu", "stability_index", "mass_ratio",
                     "lunit_km", "tunit_s", "target_period_tu"):
            object.__setattr__(self, name, _finite(getattr(self, name), f"ExternalEntry.{name}"))
        if self.period_tu <= 0.0:
            raise ExternalReferenceError(f"ExternalEntry.period_tu must be > 0, got {self.period_tu}")
        if self.lunit_km <= 0.0:
            raise ExternalReferenceError(f"ExternalEntry.lunit_km must be > 0, got {self.lunit_km}")
        if self.tunit_s <= 0.0:
            raise ExternalReferenceError(f"ExternalEntry.tunit_s must be > 0, got {self.tunit_s}")
        if not 0.0 < self.mass_ratio <= 0.5:
            raise ExternalReferenceError(
                f"ExternalEntry.mass_ratio must lie in (0, 0.5], got {self.mass_ratio}")

    @property
    def coverage_key(self) -> tuple:
        """The :data:`REQUIRED_COVERAGE` key this entry covers."""
        return (self.family, self.libration_point, self.branch)

    def to_document(self) -> dict:
        return {
            "id": self.entry_id, "family": self.family,
            "libration_point": self.libration_point, "branch": self.branch,
            "state": list(self.state), "jacobi_c": self.jacobi_c,
            "period_tu": self.period_tu, "stability_index": self.stability_index,
            "mass_ratio": self.mass_ratio, "lunit_km": self.lunit_km,
            "tunit_s": self.tunit_s, "target_period_tu": self.target_period_tu,
        }


@dataclass(frozen=True)
class ExternalCatalog:
    """The pinned vendored catalog: provenance, system constants and entries."""

    source: str
    api_version: str
    retrieved_on: str
    mass_ratio: float
    lunit_km: float
    tunit_s: float
    entries: tuple
    raw_responses: tuple = ()
    sha256: str = ""

    def __post_init__(self):
        if self.api_version != "1.0":
            raise ExternalReferenceError(
                f"ExternalCatalog.api_version {self.api_version!r}: pinned version is '1.0'")
        if not self.entries:
            raise ExternalReferenceError("ExternalCatalog: no entries")
        ids = [e.entry_id for e in self.entries]
        if len(set(ids)) != len(ids):
            raise ExternalReferenceError(f"ExternalCatalog: duplicate entry ids {ids}")
        for entry in self.entries:
            if entry.mass_ratio != self.mass_ratio or entry.lunit_km != self.lunit_km \
                    or entry.tunit_s != self.tunit_s:
                raise ExternalReferenceError(
                    f"entry {entry.entry_id} carries system constants different from the "
                    "catalog header; the API returned inconsistent systems")

    def entry(self, entry_id: str) -> ExternalEntry:
        for entry in self.entries:
            if entry.entry_id == entry_id:
                return entry
        raise ExternalReferenceError(f"unknown entry {entry_id!r}")


def catalog_from_document(doc: Any, *, sha256: str = "") -> ExternalCatalog:
    """Parse and validate a vendored catalog document (the JSON the fetch
    script writes). No network: the file on disk is the authority."""
    if not isinstance(doc, Mapping):
        raise ExternalReferenceError(f"catalog document: expected an object, got {doc!r}")
    if doc.get("schema_version") != "1.0":
        raise ExternalReferenceError(
            f"catalog schema_version {doc.get('schema_version')!r}: expected '1.0'")
    entries = []
    for i, raw in enumerate(doc.get("entries", [])):
        if not isinstance(raw, Mapping):
            raise ExternalReferenceError(f"entries[{i}]: expected an object")
        entries.append(ExternalEntry(
            entry_id=str(raw["id"]), family=str(raw["family"]),
            libration_point=raw.get("libration_point"), branch=raw.get("branch"),
            state=tuple(raw["state"]), jacobi_c=_finite(raw["jacobi_c"], "jacobi_c"),
            period_tu=_finite(raw["period_tu"], "period_tu"),
            stability_index=_finite(raw["stability_index"], "stability_index"),
            mass_ratio=_finite(raw["mass_ratio"], "mass_ratio"),
            lunit_km=_finite(raw["lunit_km"], "lunit_km"),
            tunit_s=_finite(raw["tunit_s"], "tunit_s"),
            target_period_tu=_finite(raw.get("target_period_tu", 0.0), "target_period_tu")))
    return ExternalCatalog(
        source=str(doc["source"]), api_version=str(doc["api_version"]),
        retrieved_on=str(doc["retrieved_on"]),
        mass_ratio=_finite(doc["mass_ratio"], "mass_ratio"),
        lunit_km=_finite(doc["lunit_km"], "lunit_km"),
        tunit_s=_finite(doc["tunit_s"], "tunit_s"),
        entries=tuple(entries),
        raw_responses=tuple(doc.get("raw_responses", ())),
        sha256=sha256)


def load_jpl_catalog(expected_sha256: str = CATALOG_SHA256) -> ExternalCatalog:
    """Load the vendored JPL catalog, verifying its SHA-256 against
    :data:`CATALOG_SHA256` first. A mismatch means the file was changed
    without re-pinning -- fail closed, do not compare against it."""
    raw = resources.files("orbitopt").joinpath(CATALOG_RESOURCE).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ExternalReferenceError(
            f"{CATALOG_RESOURCE} SHA-256 {digest} != pinned {expected_sha256}: "
            "the vendored catalog changed; re-run scripts/fetch_jpl_cr3bp_reference.py "
            "and re-pin CATALOG_SHA256 in the same commit")
    return catalog_from_document(json.loads(raw), sha256=digest)


# ---------------------------------------------------------------------------
# independent leg: field and Jacobi constant written here, not imported
# ---------------------------------------------------------------------------


def independent_rhs(mu: float):
    """The CR3BP equations of motion as a fresh right-hand side for
    ``scipy.integrate.solve_ivp``: ``x'' - 2y' = dOmega/dx`` etc., expanded
    from the pseudo-potential rather than calling
    :mod:`orbitopt.astro.cr3bp`'s field. Deliberately a second
    implementation -- agreement between the two is the point."""
    def rhs(_t, s):
        x, y, z, vx, vy, vz = s
        r1 = ((x + mu) ** 2 + y * y + z * z) ** 1.5
        r2 = ((x - 1.0 + mu) ** 2 + y * y + z * z) ** 1.5
        a, b = (1.0 - mu) / r1, mu / r2
        return [vx, vy, vz,
                2.0 * vy + x - a * (x + mu) - b * (x - 1.0 + mu),
                -2.0 * vx + y - (a + b) * y,
                -(a + b) * z]
    return rhs


def independent_jacobi(state: Sequence[float], mu: float) -> float:
    """``C_J = 2*Omega - |v|^2`` from this module's own pseudo-potential,
    in the contract's convention (including the ``0.5*mu*(1-mu)`` constant
    term). The JPL catalog publishes the other common convention, which
    drops that constant: ``C_JPL = C_J - mu*(1-mu)``. :func:`compare_entry`
    applies that offset explicitly (recorded as
    ``jacobi_convention_offset``) instead of treating the constant
    difference as a dynamics error."""
    x, y, z, vx, vy, vz = _six(state, "jacobi state")
    r1 = math.sqrt((x + mu) ** 2 + y * y + z * z)
    r2 = math.sqrt((x - 1.0 + mu) ** 2 + y * y + z * z)
    return (x * x + y * y + mu * (1.0 - mu)
            + 2.0 * (1.0 - mu) / r1 + 2.0 * mu / r2
            - (vx * vx + vy * vy + vz * vz))


def independent_closure(mu: float, state: Sequence[float], period_tu: float,
                        *, rtol: float = INDEPENDENT_RTOL,
                        atol: float = INDEPENDENT_ATOL) -> float:
    """``||x(T) - x(0)||_inf`` propagating the published state one period
    with :func:`independent_rhs` at DOP853. Raises
    :class:`ExternalReferenceError` if the integrator does not complete."""
    try:
        from scipy.integrate import solve_ivp
    except ImportError as exc:  # pragma: no cover -- environment defect
        raise ExternalReferenceError("independent_closure needs scipy "
                                     "(install orbitopt[solvers])") from exc
    sol = solve_ivp(independent_rhs(mu), (0.0, float(period_tu)),
                    [float(v) for v in state], method="DOP853", rtol=rtol, atol=atol)
    if sol.status != 0:
        raise ExternalReferenceError(
            f"independent propagation did not complete: {sol.message}")
    end = sol.y[:, -1]
    return max(abs(float(end[i]) - float(state[i])) for i in range(6))


# ---------------------------------------------------------------------------
# in-house leg: a model at the catalog's mass ratio
# ---------------------------------------------------------------------------


def jpl_system(entry: ExternalEntry) -> MultiBodySystem:
    """A :class:`MultiBodySystem` at the entry's catalog constants: ``mu``
    from ``mass_ratio``, DU/TU from ``lunit_km``/``tunit_s`` via
    ``GM_total = DU**3 / TU**2`` split by ``mu``. The GMs are derived
    quantities of the catalog constants, cited as such."""
    gm_total = entry.lunit_km ** 3 / entry.tunit_s ** 2
    source = ("NASA/JPL Three-Body Periodic Orbits API v1.0 "
              "(retrieved 2026-12-20): mass_ratio/lunit/tunit")
    citations = (
        DataSource("gm_km3_s2[primary_1]", "official", source),
        DataSource("gm_km3_s2[primary_2]", "official", source),
        DataSource("distance_km", "official", source),
    )
    return MultiBodySystem(
        system_id="jpl-earth-moon",
        primary_1=Primary(name="Earth", gm_km3_s2=(1.0 - entry.mass_ratio) * gm_total),
        primary_2=Primary(name="Moon", gm_km3_s2=entry.mass_ratio * gm_total),
        distance_km=entry.lunit_km, value_citations=citations,
        metadata={"label": "Earth-Moon CR3BP at the JPL catalog mass ratio",
                  "note": "GMs are (1-mu)*DU^3/TU^2 and mu*DU^3/TU^2 from the "
                          "catalog's lunit/tunit; only mu enters the canonical dynamics"})


def crossing_kind(entry: ExternalEntry) -> str:
    """The symmetric corrector class for the family: halo orbits cross the
    ``z = 0`` plane orthogonally (``"xz"``); Lyapunov and DRO are planar
    (``"planar"``)."""
    if entry.family == "halo":
        return "xz"
    if entry.family in ("lyapunov", "dro"):
        return "planar"
    raise ExternalReferenceError(f"no crossing class for family {entry.family!r}")


def crossing_seed(entry: ExternalEntry) -> tuple:
    """The published state projected onto its crossing form: components the
    symmetry holds at zero are set to exactly zero, free components are
    kept as published. The discarded components are bounded by the
    ``nonfree`` check, so the projection is measured, not silent."""
    free = (0, 2, 4) if crossing_kind(entry) == "xz" else (0, 4)
    return tuple(float(entry.state[i]) if i in free else 0.0 for i in range(6))


def nonfree_max(entry: ExternalEntry) -> float:
    """Largest published component the crossing symmetry holds at zero."""
    free = (0, 2, 4) if crossing_kind(entry) == "xz" else (0, 4)
    return max(abs(entry.state[i]) for i in range(6) if i not in free)


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrbitComparison:
    """Per-orbit pass/fail record. ``checks`` maps check name to bool;
    ``measured`` carries every measured number behind them. A corrector or
    propagation failure is a failed orbit with ``error`` set, not an
    exception escaping :func:`compare_entry`."""

    entry_id: str
    family: str
    libration_point: int | None
    branch: str | None
    checks: tuple = ()          # (name, passed) pairs, in evaluation order
    measured: tuple = ()        # (name, value) pairs
    corrected_state: tuple | None = None
    corrected_period_tu: float | None = None
    corrected_jacobi_c: float | None = None
    corrected_closure_inf: float | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and bool(self.checks) and all(p for _, p in self.checks)

    def check(self, name: str) -> bool:
        return dict(self.checks).get(name, False)

    def to_document(self) -> dict:
        return {
            "id": self.entry_id, "family": self.family,
            "libration_point": self.libration_point, "branch": self.branch,
            "passed": self.passed,
            "checks": dict(self.checks),
            "measured": dict(self.measured),
            "corrected_state": list(self.corrected_state) if self.corrected_state else None,
            "corrected_period_tu": self.corrected_period_tu,
            "corrected_jacobi_c": self.corrected_jacobi_c,
            "corrected_closure_inf": self.corrected_closure_inf,
            "error": self.error,
        }


def compare_entry(entry: ExternalEntry, *,
                  tolerances: Tolerances = TOLERANCES) -> OrbitComparison:
    """Compare one published entry on both legs. See the module docstring
    for what each check means and why the two legs are independent."""
    checks: list[tuple[str, bool]] = []
    measured: list[tuple[str, float]] = []
    system = jpl_system(entry)
    model = CR3BPModel(system)
    mu_rel = abs(model.mu - entry.mass_ratio) / entry.mass_ratio
    measured.append(("mu_rel_error", mu_rel))
    checks.append(("mu", mu_rel <= tolerances.mu_rel))

    nonfree = nonfree_max(entry)
    measured.append(("nonfree_max", nonfree))
    checks.append(("nonfree", nonfree <= tolerances.nonfree))

    jacobi_offset = entry.mass_ratio * (1.0 - entry.mass_ratio)
    jacobi_recomputed = independent_jacobi(entry.state, entry.mass_ratio)
    jacobi_diff = abs((jacobi_recomputed - jacobi_offset) - entry.jacobi_c)
    measured.append(("jacobi_convention_offset", jacobi_offset))
    measured.append(("independent_jacobi_c", jacobi_recomputed))
    measured.append(("independent_jacobi_diff", jacobi_diff))
    checks.append(("independent_jacobi", jacobi_diff <= tolerances.jacobi))

    error = None
    corrected = None
    try:
        closure = independent_closure(entry.mass_ratio, entry.state, entry.period_tu)
        measured.append(("independent_closure_inf", closure))
        checks.append(("independent_closure", closure <= tolerances.independent_closure))
    except Exception as exc:  # a propagation that cannot complete fails the orbit
        error = f"independent propagation failed: {exc}"
    try:
        correct = correct_xz if crossing_kind(entry) == "xz" else correct_planar
        corrected = correct(model, crossing_seed(entry), entry.period_tu)
    except Exception as exc:  # non-convergence fails the orbit, reported not raised
        if error is None:
            error = f"in-house correction failed: {exc}"
    if corrected is not None:
        state_diff = max(abs(a - b) for a, b in zip(corrected.state, entry.state))
        period_diff = abs(corrected.period_tu - entry.period_tu)
        jacobi_diff_corr = abs((corrected.jacobi_c - jacobi_offset) - entry.jacobi_c)
        measured.extend((("corrected_state_inf_diff", state_diff),
                         ("corrected_period_diff", period_diff),
                         ("corrected_jacobi_diff", jacobi_diff_corr),
                         ("corrected_closure_inf", corrected.closure_inf)))
        checks.extend((("corrected_state", state_diff <= tolerances.state_inf),
                       ("corrected_period", period_diff <= tolerances.period),
                       ("corrected_jacobi", jacobi_diff_corr <= tolerances.jacobi),
                       ("corrected_closure", corrected.closure_inf <= tolerances.corrected_closure)))
    return OrbitComparison(
        entry_id=entry.entry_id, family=entry.family,
        libration_point=entry.libration_point, branch=entry.branch,
        checks=tuple(checks), measured=tuple(measured),
        corrected_state=corrected.state if corrected is not None else None,
        corrected_period_tu=corrected.period_tu if corrected is not None else None,
        corrected_jacobi_c=corrected.jacobi_c if corrected is not None else None,
        corrected_closure_inf=corrected.closure_inf if corrected is not None else None,
        error=error)


@dataclass(frozen=True)
class CatalogComparison:
    """Whole-catalog result: one :class:`OrbitComparison` per entry plus
    coverage against :data:`REQUIRED_COVERAGE`."""

    catalog: ExternalCatalog
    tolerances: Tolerances
    entries: tuple
    missing_coverage: tuple = field(default_factory=tuple)

    @property
    def all_passed(self) -> bool:
        return bool(self.entries) and not self.missing_coverage \
            and all(e.passed for e in self.entries)

    @property
    def passed_count(self) -> int:
        return sum(1 for e in self.entries if e.passed)

    def to_document(self) -> dict:
        return {
            "source": self.catalog.source,
            "api_version": self.catalog.api_version,
            "retrieved_on": self.catalog.retrieved_on,
            "catalog_sha256": self.catalog.sha256,
            "mass_ratio": self.catalog.mass_ratio,
            "tolerances": {
                "state_inf": self.tolerances.state_inf,
                "period": self.tolerances.period,
                "jacobi": self.tolerances.jacobi,
                "nonfree": self.tolerances.nonfree,
                "independent_closure": self.tolerances.independent_closure,
                "corrected_closure": self.tolerances.corrected_closure,
                "mu_rel": self.tolerances.mu_rel,
                "independent_rtol": INDEPENDENT_RTOL,
                "independent_atol": INDEPENDENT_ATOL,
            },
            "required_coverage": sorted(
                [list(k) for k in REQUIRED_COVERAGE], key=lambda k: (str(k[0]), str(k[1]), str(k[2]))),
            "missing_coverage": [list(k) for k in self.missing_coverage],
            "all_passed": self.all_passed,
            "passed": self.passed_count,
            "total": len(self.entries),
            "entries": [e.to_document() for e in self.entries],
        }


def compare_catalog(catalog: ExternalCatalog | None = None, *,
                    tolerances: Tolerances = TOLERANCES) -> CatalogComparison:
    """Compare every vendored entry (offline, against
    :func:`load_jpl_catalog` by default) and report coverage. Per-orbit
    failures are entries in the report, never exceptions."""
    catalog = load_jpl_catalog() if catalog is None else catalog
    results = tuple(compare_entry(entry, tolerances=tolerances)
                    for entry in catalog.entries)
    present = {entry.coverage_key for entry in catalog.entries}
    missing = tuple(sorted(REQUIRED_COVERAGE - present,
                           key=lambda k: (str(k[0]), str(k[1]), str(k[2]))))
    return CatalogComparison(catalog=catalog, tolerances=tolerances,
                             entries=results, missing_coverage=missing)


@dataclass(frozen=True)
class ExtendedEntry:
    """One published periodic orbit from the multi-system extended JPL catalog."""

    entry_id: str
    system: str
    system_name: str
    family: str
    libration_point: int | None
    branch: str | None
    description: str
    state: tuple
    jacobi_c: float
    period_tu: float
    stability_index: float
    mass_ratio: float
    lunit_km: float
    tunit_s: float


def load_extended_jpl_catalog(expected_sha256: str | None = EXTENDED_CATALOG_SHA256) -> tuple[tuple[ExtendedEntry, ...], dict]:
    """Load the extended multi-system JPL CR3BP periodic-orbit catalog with
    SHA-256 verification. Returns ``(entries, metadata_dict)``."""
    raw = resources.files("orbitopt").joinpath(EXTENDED_CATALOG_RESOURCE).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ExternalReferenceError(
            f"extended JPL CR3BP catalog SHA-256 {digest} does not match pinned {expected_sha256}")
    doc = json.loads(raw.decode("utf-8"))
    entries = tuple(
        ExtendedEntry(
            entry_id=str(e["id"]),
            system=str(e["system"]),
            system_name=str(e["system_name"]),
            family=str(e["family"]),
            libration_point=int(e["libration_point"]) if e.get("libration_point") is not None else None,
            branch=str(e["branch"]) if e.get("branch") is not None else None,
            description=str(e.get("description", "")),
            state=_six(e["state"], f"{e['id']}.state"),
            jacobi_c=_finite(e["jacobi_c"], f"{e['id']}.jacobi_c"),
            period_tu=_finite(e["period_tu"], f"{e['id']}.period_tu"),
            stability_index=_finite(e["stability_index"], f"{e['id']}.stability_index"),
            mass_ratio=_finite(e["mass_ratio"], f"{e['id']}.mass_ratio"),
            lunit_km=_finite(e["lunit_km"], f"{e['id']}.lunit_km"),
            tunit_s=_finite(e["tunit_s"], f"{e['id']}.tunit_s"),
        )
        for e in doc["entries"]
    )
    meta = {
        "source": doc["source"],
        "api_version": doc["api_version"],
        "retrieved_on": doc["retrieved_on"],
        "systems": tuple(doc["systems"]),
        "sha256": digest,
        "raw_responses": tuple(doc["raw_responses"]),
    }
    return entries, meta


def verify_extended_entry(entry: ExtendedEntry, *,
                          closure_tol: float = 1.0e-8,
                          jacobi_tol: float = 1.0e-9) -> dict:
    """Independently propagate one extended JPL periodic orbit for one published
    period and verify one-period closure and Jacobi constant agreement."""
    closure = independent_closure(entry.mass_ratio, entry.state, entry.period_tu)
    offset = entry.mass_ratio * (1.0 - entry.mass_ratio)
    jacobi_diff = abs((independent_jacobi(entry.state, entry.mass_ratio) - offset) - entry.jacobi_c)
    return {
        "entry_id": entry.entry_id,
        "system": entry.system,
        "family": entry.family,
        "closure_inf": closure,
        "jacobi_diff": jacobi_diff,
        "passed": closure <= closure_tol and jacobi_diff <= jacobi_tol,
    }


__all__ = [
    "CATALOG_RESOURCE", "CATALOG_SHA256", "EXTENDED_CATALOG_RESOURCE", "EXTENDED_CATALOG_SHA256",
    "INDEPENDENT_ATOL", "INDEPENDENT_RTOL", "REQUIRED_COVERAGE", "TOLERANCES",
    "ExternalCatalog", "ExternalEntry", "ExtendedEntry", "ExternalReferenceError", "OrbitComparison",
    "CatalogComparison", "Tolerances",
    "catalog_from_document", "compare_catalog", "compare_entry",
    "crossing_kind", "crossing_seed", "independent_closure", "independent_jacobi",
    "independent_rhs", "jpl_system", "load_extended_jpl_catalog", "load_jpl_catalog",
    "nonfree_max", "verify_extended_entry",
]
