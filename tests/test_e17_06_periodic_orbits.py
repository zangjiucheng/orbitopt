"""E17-06 (task #518): CR3BP periodic-orbit correctors, continuation,
characterization and strict-JSON family catalogs.

Tests stay cheap -- single orbits and four-step continuation walks. The
full Earth-Moon family catalogs (every acceptance number) are the job of
``benchmarks/bench_e17_06_periodic_families.py``; here we pin the contract:
the E17-02 reference orbit reproduced to its printed digits, closure below
the gate everywhere, the family document round-tripping through its own
schema, and the continuation ledger's event taxonomy.
"""

from __future__ import annotations

import json
import math

import pytest

import orbitopt.astro.periodic_orbits as po
from orbitopt.astro import (
    CR3BPModel,
    PeriodicOrbitFamily,
    PeriodicOrbitFamilyError,
    collinear_x,
    continue_symmetric,
    correct_general_single_shooting,
    correct_planar,
    linear_modes,
    planar_lyapunov_seed,
    system_from_preset,
    validate_family_document,
)
from orbitopt.astro.multibody import Provenance

REF_STATE = (1.155582160281891, 0.0, 0.0, 0.0, 0.000542318275776, 0.0)
REF_T = 3.373258537923


@pytest.fixture(scope="module")
def cr() -> CR3BPModel:
    return CR3BPModel(system_from_preset("earth-moon"))


@pytest.fixture(scope="module")
def ref_orbit(cr):
    state, T = planar_lyapunov_seed(cr, "L2", 1.0e-4, branch=-1)
    return correct_planar(cr, state, T, family="L2-planar-Lyapunov",
                          label="ref", planar=True, wind_about=(REF_STATE[0], 0.0))


def test_e17_02_reference_reproduced(ref_orbit):
    for k in range(6):
        assert abs(ref_orbit.state[k] - REF_STATE[k]) < 2.0e-9, k
    assert abs(ref_orbit.period_tu - REF_T) < 2.0e-8
    assert ref_orbit.closure_inf < 1.0e-11
    assert ref_orbit.planar and abs(ref_orbit.state[2]) < 1.0e-14


def test_closure_recomputed_under_full_residual(cr, ref_orbit):
    o2 = correct_general_single_shooting(cr, ref_orbit.state, ref_orbit.period_tu,
                                         family="L2-planar-Lyapunov", label="gen")
    assert o2.closure_inf < 1.0e-11
    assert abs(o2.period_tu - ref_orbit.period_tu) < 1.0e-9


def _perturbed(orbit, eps):
    seed = list(orbit.state)
    seed[0] += eps
    seed[4] += eps
    return tuple(seed), orbit.period_tu * (1.0 + eps)


#: A linearly stable planar orbit of the L2 region (see the last test below):
#: well conditioned, so single shooting has a wide basin around it.
STABLE_STATE = (1.2207109940345926, 0.0, 0.0, 0.0, -0.5393542722328135, 0.0)
STABLE_T = 3.914461155001731


@pytest.fixture(scope="module")
def stable_orbit(cr):
    return correct_planar(cr, STABLE_STATE, STABLE_T, planar=True)


def _assert_on_seed_energy(cr, o, seed):
    assert o.closure_inf < 1.0e-11
    assert abs(o.jacobi_c - po.jacobi_constant(seed, cr.mu)) < 1.0e-12


@pytest.mark.parametrize("eps", [1.0e-4, 1.0e-3])
def test_general_single_shooting_converges_on_a_stable_orbit(cr, stable_orbit, eps):
    """The corrector lands on the periodic orbit through the seed's section
    at the seed's energy (closed, on the seed's Jacobi constant), on the
    stable orbit's family (period within the energy shift's change), and
    multiple shooting agrees with it."""
    seed, period = _perturbed(stable_orbit, eps)
    o = correct_general_single_shooting(cr, seed, period)
    _assert_on_seed_energy(cr, o, seed)
    assert abs(o.period_tu - stable_orbit.period_tu) < 100.0 * eps
    multi = po.correct_general_multiple_shooting(cr, seed, period, segments=4)
    assert abs(multi.period_tu - o.period_tu) < 1.0e-9


def test_general_shooting_on_an_unstable_orbit(cr, ref_orbit):
    """On the E17-02 L2 Lyapunov orbit (|lambda| ~ 1.5e3 per period) single
    shooting converges from a 1e-6 perturbation; multiple shooting reaches
    the same orbit from it and converges from 1e-5, where one full-period
    arc no longer does -- and never to the zero-period solution a collapsed
    interface seed admits."""
    seed, period = _perturbed(ref_orbit, 1.0e-6)
    single = correct_general_single_shooting(cr, seed, period)
    _assert_on_seed_energy(cr, single, seed)
    multi = po.correct_general_multiple_shooting(cr, seed, period, segments=4)
    _assert_on_seed_energy(cr, multi, seed)
    assert abs(multi.period_tu - single.period_tu) < 1.0e-9
    assert max(abs(a - b) for a, b in zip(multi.state, single.state)) < 1.0e-9
    seed, period = _perturbed(ref_orbit, 1.0e-5)
    multi = po.correct_general_multiple_shooting(cr, seed, period, segments=8)
    _assert_on_seed_energy(cr, multi, seed)
    assert abs(multi.period_tu - ref_orbit.period_tu) < 1.0e-6


def _fd_jacobian(res, u, h):
    import numpy as np
    u = np.array(u, dtype=float)
    cols = []
    for k in range(len(u)):
        up, um = u.copy(), u.copy()
        step = h * max(1.0, abs(u[k]))
        up[k] += step
        um[k] -= step
        cols.append((res(up)[0] - res(um)[0]) / (2.0 * step))
    return np.array(cols).T


def test_general_shooting_jacobians_match_finite_differences(cr, ref_orbit):
    """Each analytic Jacobian is the derivative of its own residual, row by
    row (the old single-shooting Jacobian left its phase row unset and
    replaced a closure row the residual still carried). Central differences
    at h = 1e-6 on short arcs: truncation ~h^2 and integration noise
    ~1e-13/h both sit below 1e-5 of the entry."""
    import numpy as np
    seed, period = _perturbed(ref_orbit, 1.0e-5)
    i = po._phase_row(cr, seed)
    res = po._single_shooting_residual(cr, seed, i)
    u = np.array(list(seed) + [period / 4.0])
    _, jac = res(u)
    fd = _fd_jacobian(res, u, 1.0e-6)
    assert jac.shape == fd.shape == (8, 7)
    assert np.all(np.abs(jac - fd) <= 1.0e-5 * np.maximum(1.0, np.abs(jac)))
    n = 3
    res_m = po._multiple_shooting_residual(cr, seed, n, i)
    traj = po.CR3BPIntegrator(nodes=n + 1).propagate(cr, seed, 0.0, period)
    u = np.array([v for s in traj.states[:n] for v in s] + [period * 1.001])
    _, jac = res_m(u)
    fd = _fd_jacobian(res_m, u, 1.0e-6)
    assert jac.shape == fd.shape == (6 * n + 2, 6 * n + 1)
    assert np.all(np.abs(jac - fd) <= 1.0e-5 * np.maximum(1.0, np.abs(jac)))


@pytest.fixture(scope="module")
def l2_planar(cr):
    """The L2 planar Lyapunov family out to 0.06 DU: past the halo branch
    point (x0 - x_L ~ 0.025)."""
    return po.build_planar_lyapunov(cr, "L2", amplitude_max=0.06)


def test_planar_family_stays_on_its_branch(cr, l2_planar):
    """Along the L2 Lyapunov family the Jacobi constant falls and the period
    grows monotonically, and each orbit is listed once (one crossing side):
    the old continuation jumped branches (|du|/ds up to 8.5, a C_J 'fold'
    that is not on the family) and listed every orbit at both crossings."""
    ms = l2_planar.members
    x_l = linear_modes(cr.mu, "L2")["x"]
    assert len(ms) >= 6 and all(m.state[0] > x_l for m in ms)
    assert all(b.jacobi_c < a.jacobi_c for a, b in zip(ms, ms[1:]))
    assert all(b.period_tu > a.period_tu for a, b in zip(ms, ms[1:]))
    assert len({m.label for m in ms}) == len(ms)
    assert not [e for e in l2_planar.events if e.kind in ("fold", "non_convergent")]
    for a, b in zip(ms, ms[1:]):
        du = math.dist((a.state[0], a.state[4], a.period_tu / 2),
                       (b.state[0], b.state[4], b.period_tu / 2))
        assert du <= po.STEP_DEVIATION_MAX * po.MAX_ARC_STEP + 1e-12
    for m in ms:
        assert m.closure_inf < po.CLOSURE_CONTRACT
        assert m.rtol == po.CATALOG_RTOL and m.to_document()["integrator"]["max_step_tu"] == 0.0


def test_halo_family_leaves_the_planar_branch(cr, l2_planar):
    """The halo branch starts at the vertical-critical planar orbit (k_v = 2)
    and every member is spatial: |z0| >= 1e-3 DU, growing along the family,
    and the orbit's own z excursion matches. (The old builder slid back onto
    the planar family: 27 of 28 L1 'halo' members had |z0| < 1e-6.)"""
    crit = po.locate_vertical_critical(cr, l2_planar)
    assert abs(crit.vertical_index - 2.0) < 1.0e-9
    fam = po.build_halo(cr, "L2", l2_planar, n_steps=6)
    ms = fam.members
    assert len(ms) >= 5 and len({m.label for m in ms}) == len(ms)
    assert all(m.state[2] >= 1.0e-3 for m in ms)
    assert all(b.state[2] > a.state[2] for a, b in zip(ms, ms[1:]))
    assert all(m.closure_inf < po.CLOSURE_CONTRACT for m in ms)
    assert fam.events[0].kind == "bifurcation" and crit.label == fam.events[0].label
    south = po.build_halo(cr, "L2", l2_planar, n_steps=6, north=False)
    assert [m.state[2] for m in south.members] == [-m.state[2] for m in ms]
    assert all(m.label.startswith("L2-halo-S:") for m in south.members)


def test_vertical_family_has_no_equilibrium_members_or_duplicates(cr):
    """Every vertical member is a genuine orbit away from the equilibrium
    (|z0| >= 5e-3) and appears once; the C_J ledger carries no noise folds.
    (The old builder continued through the equilibrium, where every period
    solves the residual: 18 of 57 L1 members sat on L1, with 12 'folds' of
    1e-16 in C_J, and its labels repeated.)"""
    fam = po.build_vertical(cr, "L1", n_steps=6)
    ms = fam.members
    x_l = linear_modes(cr.mu, "L1")["x"]
    assert len(ms) >= 5 and len({m.label for m in ms}) == len(ms)
    assert all(abs(m.state[2]) >= 5.0e-3 for m in ms)
    assert all(max(abs(m.state[0] - x_l), abs(m.state[2])) > 1.0e-3 for m in ms)
    periods = sorted(m.period_tu for m in ms)
    assert all(b - a > 1.0e-6 for a, b in zip(periods, periods[1:]))
    assert not [e for e in fam.events if e.kind == "fold"]


def test_linear_modes_convention(cr):
    lm = linear_modes(cr.mu, "L2")
    assert abs(lm["omega"] - 1.8626458693) < 1e-9
    assert abs(lm["nu"] - 1.7861762) < 1e-6
    assert lm["s"] > 1.0
    assert lm["x"] == pytest.approx(REF_STATE[0] + 1e-4, abs=3e-4)


def test_palc_walk_closes_and_advances(cr, ref_orbit):
    lm = linear_modes(cr.mu, "L2")
    seed_state, seed_T = planar_lyapunov_seed(cr, "L2", 1.0e-4, branch=1)
    start = correct_planar(cr, seed_state, seed_T, family="d", label="s",
                           planar=True, wind_about=(lm["x"], 0.0))
    got = continue_symmetric(cr, "planar", start,
                             direction=(1.0, start.state[4] / 1.0e-4, 0.0),
                             ds=2.0e-3, n_steps=4, family="d", planar=True,
                             wind_about=(lm["x"], 0.0))
    assert len(got) == 4
    arcs = [g.arc_s for g in got]
    assert all(b > a for a, b in zip([start.arc_s] + arcs[:-1], arcs))
    for g in got:
        assert g.closure_inf < 1.0e-11
        assert g.period_tu > start.period_tu


def test_natural_parameter_traces_planar(cr, ref_orbit):
    lm = linear_modes(cr.mu, "L2")
    xs = [lm["x"] - 1.5e-4, lm["x"] - 2.0e-4]
    warm = po.correct_with_natural_parameter(cr, "planar", ref_orbit, "x0", xs,
                                             family="L2-planar-Lyapunov",
                                             planar=True, wind_about=(lm["x"], 0.0))
    assert len(warm) == 2
    for o in warm:
        assert o.closure_inf < 1.0e-11
    assert warm[1].period_tu > warm[0].period_tu > ref_orbit.period_tu


def test_family_document_roundtrip(cr, ref_orbit):
    fam = PeriodicOrbitFamily(family="L2-planar-Lyapunov",
                              family_kind="planar_lyapunov", point="L2",
                              members=(ref_orbit,), events=(),
                              method=po._METHOD, notes="test")
    prov = Provenance(generated_by="test_e17_06", run_id="unit")
    doc = fam.to_document(prov)
    validate_family_document(doc)
    text = fam.to_json_text(prov)
    again = json.loads(text)
    assert math.isclose(again["summary"]["closure_inf_max"],
                        doc["summary"]["closure_inf_max"], rel_tol=0.0, abs_tol=0.0)
    validate_family_document(again)
    assert "NaN" not in text and "Infinity" not in text
    assert fam.max_closure_inf < 1.0e-11


def test_schema_rejects_tampered_document(cr, ref_orbit):
    fam = PeriodicOrbitFamily(family="f", family_kind="planar_lyapunov",
                              point="L2", members=(ref_orbit,), events=(),
                              method=po._METHOD, notes="")
    doc = fam.to_document(Provenance(generated_by="test_e17_06"))
    doc["members"][0].pop("closure_inf")
    with pytest.raises(PeriodicOrbitFamilyError):
        validate_family_document(doc)


def test_package_collinear_x_is_the_lagrange_signature(cr):
    """orbitopt.astro exports one collinear_x, with lagrange's (point, mu)
    order, and it agrees with the periodic-orbit module's own solver."""
    for point in ("L1", "L2", "L3"):
        assert collinear_x(point, cr.mu) == pytest.approx(po.collinear_x(cr.mu, point), abs=1e-14)


def test_grid_seed_without_filter_finds_equilibrium_and_filter_rejects(cr):
    x_l2 = collinear_x("L2", cr.mu)
    found = po._scan_planar_seed(cr, (x_l2 + 0.3, ), (-0.55,), (0.52,), "dro-probe")
    assert abs(found.state[0] - x_l2) < 1e-6
    assert found.winding == 0
    lm = linear_modes(cr.mu, "L2")
    assert abs(lm["x"] - x_l2) < 1e-9


def test_artifact_revalidates_its_own_closure(cr, ref_orbit):
    prov = Provenance(generated_by="test_e17_06", run_id="unit")
    art = ref_orbit.to_artifact("po-e17-06-ref", prov, nodes=101)
    doc = art.to_document()
    assert doc["member_of"] == "L2-planar-Lyapunov"
    assert doc["closed_gap"] < 1.0e-11
    assert len(doc["states"]) == 101


def test_stability_certificate_agrees(cr, ref_orbit):
    prov = Provenance(generated_by="test_e17_06")
    cert = ref_orbit.to_stability_certificate("cert-1", prov, "po-e17-06-ref")
    assert cert.classification == ref_orbit.classification
    assert cert.lyapunov_index == pytest.approx(ref_orbit.lyapunov_index, abs=1e-15)


def test_stable_orbit_label_does_not_depend_on_the_trivial_pair_split(cr, ref_orbit):
    """A periodic orbit's monodromy always carries the multiplier 1 twice
    (flow direction and the Jacobi integral). Numerically that defective pair
    splits by ~1e-6, real or complex at random, which decided the label of a
    stable orbit. The large-amplitude L2 planar Lyapunov orbit below has its
    four non-trivial multipliers on the unit circle, so per the contract it is
    marginally stable, and a hyperbolic orbit stays unstable."""
    stable = po.correct_planar(cr, (1.2207109940345926, 0.0, 0.0, 0.0, -0.5393542722328135, 0.0),
                               3.914461155001731, planar=True)
    assert [p for p in stable.eigenvalues if p == (1.0, 0.0)] == [(1.0, 0.0)] * 2
    others = [complex(*p) for p in stable.eigenvalues if p != (1.0, 0.0)]
    assert len(others) == 4 and all(abs(abs(z) - 1.0) < 1e-9 for z in others)
    assert stable.classification == "marginally_stable"
    assert ref_orbit.classification == "unstable"
    assert [p for p in ref_orbit.eigenvalues if p == (1.0, 0.0)] == [(1.0, 0.0)] * 2
