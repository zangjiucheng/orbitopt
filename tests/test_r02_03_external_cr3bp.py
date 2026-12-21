"""R02-03 (task #618): external CR3BP reference comparison.

The comparison itself is offline: it reads only the vendored catalog
(``orbitopt/data/jpl_cr3bp_reference.json``), whose SHA-256 is pinned in
``orbitopt.astro.external_cr3bp.CATALOG_SHA256`` and whose raw-response
digests are recorded in the file. Tests pin the catalog, the frozen
tolerances and the coverage requirement, and run the real per-orbit
comparison (independent propagation + in-house correction) for every
entry. A perturbed entry must fail, so the pass/fail verdict is measured,
not assumed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from importlib import resources
from pathlib import Path

import pytest

from orbitopt.astro import (
    CATALOG_RESOURCE,
    CATALOG_SHA256,
    REQUIRED_COVERAGE,
    TOLERANCES,
    ExternalReferenceError,
    compare_entry,
    independent_jacobi,
    jpl_system,
    load_jpl_catalog,
)
from orbitopt.astro.external_cr3bp import catalog_from_document, compare_catalog


@pytest.fixture(scope="module")
def catalog():
    return load_jpl_catalog()


def test_vendored_catalog_digest_is_pinned(catalog):
    raw = resources.files("orbitopt").joinpath(CATALOG_RESOURCE).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == CATALOG_SHA256 == catalog.sha256
    assert catalog.api_version == "1.0"
    assert catalog.retrieved_on == "2026-12-20"
    assert len(catalog.raw_responses) == len(catalog.entries) == 7
    for response in catalog.raw_responses:
        assert len(response["sha256"]) == 64 and response["bytes"] > 0


def test_load_refuses_a_changed_catalog():
    with pytest.raises(ExternalReferenceError, match="SHA-256"):
        load_jpl_catalog(expected_sha256="0" * 64)


def test_catalog_covers_required_families(catalog):
    present = {entry.coverage_key for entry in catalog.entries}
    assert REQUIRED_COVERAGE <= present
    # L1/L2 halo both branches, L1/L2 Lyapunov, DRO -- nothing extra claimed.
    assert present == REQUIRED_COVERAGE


def test_tolerances_are_frozen():
    assert TOLERANCES.state_inf == 1.0e-9
    assert TOLERANCES.period == 1.0e-9
    assert TOLERANCES.jacobi == 1.0e-10
    assert TOLERANCES.nonfree == 1.0e-9
    assert TOLERANCES.independent_closure == 1.0e-10
    assert TOLERANCES.corrected_closure == 1.0e-11
    assert TOLERANCES.mu_rel == 1.0e-12


def test_jpl_system_reproduces_catalog_constants(catalog):
    for entry in catalog.entries:
        system = jpl_system(entry)
        assert abs(system.mu - entry.mass_ratio) / entry.mass_ratio <= TOLERANCES.mu_rel
        assert system.distance_km == entry.lunit_km
        assert abs(system.tu_s - entry.tunit_s) / entry.tunit_s < 1.0e-12


def test_independent_jacobi_uses_contract_convention(catalog):
    """JPL publishes C_JPL = C_J - mu(1-mu); the independent formula keeps
    the contract's constant term, so the difference is exactly mu(1-mu)."""
    entry = catalog.entries[0]
    offset = entry.mass_ratio * (1.0 - entry.mass_ratio)
    assert abs((independent_jacobi(entry.state, entry.mass_ratio) - offset)
               - entry.jacobi_c) <= TOLERANCES.jacobi


def test_catalog_document_roundtrip(catalog):
    doc = json.loads(Path(__file__).resolve().parents[1].joinpath(
        "src/orbitopt/data/jpl_cr3bp_reference.json").read_text())
    parsed = catalog_from_document(doc)
    assert [e.entry_id for e in parsed.entries] == [e.entry_id for e in catalog.entries]


@pytest.mark.parametrize("entry_id", [
    "earth-moon-L1-lyapunov", "earth-moon-L2-lyapunov",
    "earth-moon-L1-halo-N", "earth-moon-L1-halo-S",
    "earth-moon-L2-halo-N", "earth-moon-L2-halo-S", "earth-moon-dro",
])
def test_per_orbit_passes_both_legs(catalog, entry_id):
    result = compare_entry(catalog.entry(entry_id))
    assert result.error is None, result.error
    assert result.passed, dict(result.checks)
    assert result.corrected_state is not None
    assert result.check("independent_closure") and result.check("corrected_closure")


def test_perturbed_entry_fails(catalog):
    entry = catalog.entry("earth-moon-L2-lyapunov")
    bad = dataclasses.replace(entry, state=tuple(
        entry.state[0] + 1.0e-6 if i == 0 else v for i, v in enumerate(entry.state)))
    result = compare_entry(bad)
    assert not result.passed
    assert not result.check("corrected_state")


def test_compare_catalog_reports_all_passed(catalog):
    report = compare_catalog(catalog)
    assert report.all_passed
    assert report.passed_count == len(catalog.entries)
    assert report.missing_coverage == ()
    doc = report.to_document()
    assert doc["all_passed"] and doc["catalog_sha256"] == CATALOG_SHA256
    assert doc["tolerances"]["state_inf"] == TOLERANCES.state_inf


def test_entry_rejects_nonpositive_scale_units(catalog):
    entry = catalog.entry("earth-moon-dro")
    with pytest.raises(ExternalReferenceError, match="lunit_km"):
        dataclasses.replace(entry, lunit_km=0.0)
    with pytest.raises(ExternalReferenceError, match="tunit_s"):
        dataclasses.replace(entry, tunit_s=-1.0)
