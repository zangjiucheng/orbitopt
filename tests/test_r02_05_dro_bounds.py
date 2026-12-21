"""R02-05 (task #620): independent DRO bounds, on top of R02-03.

The frozen criteria are :data:`orbitopt.astro.dro_bounds.DRO_BOUNDS`,
stated before any candidate runs. A candidate passes only when every
independent check holds *and* its period/Jacobi match the pinned JPL
DRO anchor; a refuted check fails it; everything else -- a DRO-shaped
orbit with no anchor counterpart, a missing reported Jacobi constant, a
mass ratio the anchor does not cover -- is ``inconclusive``, never a
pass by default.
"""

from __future__ import annotations

import dataclasses

import pytest

from orbitopt.astro import CR3BPModel, correct_planar, system_from_preset
from orbitopt.astro.dro_bounds import (
    DRO_BOUNDS,
    DroBoundsError,
    DroCandidate,
    verify_dro_candidate,
    verify_dro_family,
)
from orbitopt.astro.external_cr3bp import independent_jacobi, jpl_system, load_jpl_catalog


def contract_jacobi(entry):
    """The published Jacobi constant in the contract convention."""
    return entry.jacobi_c + entry.mass_ratio * (1.0 - entry.mass_ratio)


def dro_candidate(entry, **overrides):
    fields = {"state": entry.state, "period_tu": entry.period_tu,
              "jacobi_c": contract_jacobi(entry), "mu": entry.mass_ratio,
              "label": entry.entry_id}
    fields.update(overrides)
    return DroCandidate(**fields)


@pytest.fixture(scope="module")
def catalog():
    return load_jpl_catalog()


@pytest.fixture(scope="module")
def dro_entry(catalog):
    return catalog.entry("earth-moon-dro")


def test_bounds_are_frozen_at_the_r02_03_notch():
    assert DRO_BOUNDS.independent_closure == 1.0e-10
    assert DRO_BOUNDS.jacobi == 1.0e-10
    assert DRO_BOUNDS.nonfree == 1.0e-9
    assert DRO_BOUNDS.period == 1.0e-9
    assert DRO_BOUNDS.mu_rel == 1.0e-12
    assert (DRO_BOUNDS.r_moon_min, DRO_BOUNDS.r_moon_max) == (0.18, 0.85)
    assert (DRO_BOUNDS.r_earth_min, DRO_BOUNDS.r_earth_max) == (0.08, 2.2)
    assert DRO_BOUNDS.winding_abs == 1


def test_malformed_candidate_is_refused(catalog, dro_entry):
    with pytest.raises(DroBoundsError, match="state"):
        DroCandidate(state=(1.0, 2.0), period_tu=1.0, mu=dro_entry.mass_ratio)
    with pytest.raises(DroBoundsError, match="state"):
        DroCandidate(state=None, period_tu=1.0, mu=dro_entry.mass_ratio)
    with pytest.raises(DroBoundsError, match="period_tu"):
        DroCandidate(state=dro_entry.state, period_tu=0.0, mu=dro_entry.mass_ratio)


def test_published_dro_passes_every_independent_check(catalog, dro_entry):
    result = verify_dro_candidate(dro_candidate(dro_entry), catalog=catalog)
    assert result.status == "pass" and result.passed
    assert result.anchor_entry_id == "earth-moon-dro"
    assert all(c.status == "ok" for c in result.checks), [
        (c.name, c.status, c.detail) for c in result.checks]
    assert result.check("independent_closure").measured <= DRO_BOUNDS.independent_closure
    assert result.check("winding").measured == pytest.approx(-1.0)


def test_in_house_correction_passes_without_using_its_producer(catalog, dro_entry):
    """The R02-03 in-house correction, re-judged independently: the
    corrector's own closure/Jacobi numbers play no part in the verdict."""
    model = CR3BPModel(jpl_system(dro_entry))
    corrected = correct_planar(
        model, tuple(v if i in (0, 4) else 0.0 for i, v in enumerate(dro_entry.state)),
        dro_entry.period_tu)
    result = verify_dro_candidate(DroCandidate(
        state=corrected.state, period_tu=corrected.period_tu,
        jacobi_c=corrected.jacobi_c, mu=model.mu, label="in-house-corrected"), catalog=catalog)
    assert result.status == "pass", [(c.name, c.status, c.detail) for c in result.checks]


def test_perturbed_state_fails_not_inconclusive(catalog, dro_entry):
    bad = dro_candidate(dro_entry, state=tuple(
        dro_entry.state[0] + 1.0e-6 if i == 0 else v for i, v in enumerate(dro_entry.state)))
    result = verify_dro_candidate(bad, catalog=catalog)
    assert result.status == "fail"
    assert result.check("independent_closure").status == "fail"


def test_non_dro_orbit_fails_physical_bounds(catalog):
    """A Lyapunov orbit closes and is planar, but does not encircle the
    Moon inside the DRO annulus: refuted as a DRO, not merely unmatched."""
    entry = catalog.entry("earth-moon-L2-lyapunov")
    result = verify_dro_candidate(dro_candidate(entry), catalog=catalog)
    assert result.status == "fail"
    assert result.check("winding").status == "fail"
    assert result.check("physical_bounds").status == "fail"


def test_missing_reported_jacobi_is_inconclusive_not_pass(catalog, dro_entry):
    result = verify_dro_candidate(dro_candidate(dro_entry, jacobi_c=None), catalog=catalog)
    assert result.status == "inconclusive"
    assert result.check("reported_jacobi").status == "inconclusive"
    assert result.check("anchor").status == "inconclusive"
    assert all(c.status in ("ok", "inconclusive") for c in result.checks)


def test_orbit_at_preset_mu_is_inconclusive_on_the_anchor_leg(catalog, dro_entry):
    """A genuine DRO corrected at the earth-moon preset mu (which differs
    from JPL's by ~1e-9 absolute) closes at its own mu, but the anchor
    does not cover that system: inconclusive, never a pass."""
    model = CR3BPModel(system_from_preset("earth-moon"))
    corrected = correct_planar(
        model, tuple(v if i in (0, 4) else 0.0 for i, v in enumerate(dro_entry.state)),
        dro_entry.period_tu)
    result = verify_dro_candidate(DroCandidate(
        state=corrected.state, period_tu=corrected.period_tu,
        jacobi_c=corrected.jacobi_c, mu=model.mu, label="preset-mu"), catalog=catalog)
    assert result.status == "inconclusive", [(c.name, c.status, c.detail) for c in result.checks]
    assert result.check("mu").status == "inconclusive"
    assert result.check("independent_closure").status == "ok"


def test_family_passes_only_with_an_anchor_verified_member(catalog, dro_entry):
    good = dro_candidate(dro_entry)
    unanchored = dro_candidate(dro_entry, jacobi_c=None, label="unanchored")
    family = verify_dro_family((good, unanchored), catalog=catalog)
    assert family.status == "pass"
    assert family.to_document()["counts"] == {"pass": 1, "fail": 0, "inconclusive": 1}


def test_family_of_only_unanchored_members_is_inconclusive(catalog, dro_entry):
    family = verify_dro_family((dro_candidate(dro_entry, jacobi_c=None),), catalog=catalog)
    assert family.status == "inconclusive"


def test_family_with_a_refuted_member_fails(catalog, dro_entry):
    bad = dro_candidate(dro_entry, state=tuple(
        dro_entry.state[0] + 1.0e-6 if i == 0 else v for i, v in enumerate(dro_entry.state)))
    family = verify_dro_family((dro_candidate(dro_entry), bad), catalog=catalog)
    assert family.status == "fail"


def test_document_roundtrip_carries_the_verdict(catalog, dro_entry):
    document = verify_dro_candidate(dro_candidate(dro_entry), catalog=catalog).to_document()
    assert document["status"] == "pass" and document["anchor_entry_id"] == "earth-moon-dro"
    assert {c["name"]: c["status"] for c in document["checks"]}["anchor"] == "ok"
