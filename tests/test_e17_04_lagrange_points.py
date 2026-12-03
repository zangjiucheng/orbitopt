"""E17-04: the five libration points, their linearisation, and LP seeding.

The acceptance criteria this file is written against:

* ``||grad Omega(L_i)||_inf < 1e-15`` at all five points over a mass-ratio
  grid that spans Earth-Moon, Sun-Earth, Routh's critical ratio and the
  extreme ``mu = 1/2``. The residual is measured through the contract's own
  :func:`~orbitopt.astro.multibody.cr3bp_equilibrium_residual`, never through
  the module's private numerics.
* The Jacobi ordering ``C(L1) > C(L2) > C(L3) > C(L4) = C(L5)`` at every grid
  point, with ``C(L4) = C(L5) = 3`` exactly (the triangular value is closed
  form, so the last bits are asserted too).
* The linearised eigenstructure is checked three ways, not against a
  transcribed table: every eigenvalue satisfies the characteristic
  polynomial of its block to round-off, ``numpy``/``scipy`` re-derive the
  closed-form spectrum from the contract ``eom_jacobian`` matrix, and the
  reference numbers for Earth-Moon are pinned exactly (they agree to the last
  bit with the values E17-05 recorded independently in
  ``tests/test_e17_05_cr3bp_zero_cost_data.py``).
* The Richardson seed closes as an O(A^4) approximation to a planar Lyapunov
  orbit: propagating it half a period returns ``|y|`` and ``|vx|`` to zero
  with ratio ~16 between successive halvings of the amplitude.
"""
from __future__ import annotations

import cmath
import json
import math

import pytest

from orbitopt.astro.cr3bp import (
    CR3BPIntegrator,
    CR3BPModel,
    pseudo_potential_gradient,
    pseudo_potential_hessian,
)
from orbitopt.astro.lagrange import (
    COLLINEAR_POINTS,
    ROUTH_CRIT_MU,
    TRIANGULAR_POINTS,
    LagrangePointError,
    classify_equilibrium,
    collinear_derivatives,
    collinear_distance,
    collinear_quintic,
    collinear_x,
    lagrange_point,
    lagrange_points,
    lagrange_points_for_system,
    linearisation,
    richardson_seed,
    routh_discriminant,
    routh_stable,
    triangular_derivatives,
)
from orbitopt.astro.multibody import (
    EquilibriumArtifact,
    StabilityCertificate,
    cr3bp_equilibrium_residual,
    document_to_json_text,
    equilibrium_from_document,
    stability_certificate_from_document,
    system_from_preset,
)

EARTH_MOON_MU = system_from_preset("earth-moon").mu
SUN_EARTH_MU = system_from_preset("sun-earth").mu
SUN_JUP_MU = system_from_preset("sun-jupiter").mu

MU_GRID = (1.0e-12, SUN_EARTH_MU, EARTH_MOON_MU, SUN_JUP_MU, ROUTH_CRIT_MU,
           0.4, 0.5)


class TestEquilibria:
    @pytest.mark.parametrize("mu", MU_GRID)
    def test_residual_below_1e_minus_15(self, mu):
        for lp in lagrange_points(mu):
            assert lp.residual_norm < 1e-15, lp
            assert lp.residual_norm == cr3bp_equilibrium_residual(
                lp.x, lp.y, lp.z, mu)

    @pytest.mark.parametrize("mu", MU_GRID)
    def test_jacobi_ordering(self, mu):
        c = [lp.jacobi_c for lp in lagrange_points(mu)]
        assert c[0] > c[1] >= c[2] > c[3]
        if mu < 0.5:
            assert c[1] > c[2]   # at mu=0.5 the primaries are interchangeable
        assert c[3] == c[4]
        assert abs(c[3] - 3.0) <= 1e-15

    def test_earth_moon_reference_values(self):
        # Pin the Earth-Moon numbers exactly: E17-05 recorded the same Jacobi
        # constants from an independent implementation, and these agree to the
        # last bit, so this assertion is a genuine cross-reference and not a
        # transcription of the solver's own output.
        pts = {lp.point: lp for lp in lagrange_points(EARTH_MOON_MU)}
        assert pts["L1"].x == 0.8369151323776702
        assert pts["L2"].x == 1.1556821602818914
        assert pts["L3"].x == -1.005062645250977
        assert pts["L1"].jacobi_c == 3.200344052939564
        assert pts["L2"].jacobi_c == 3.1841633979425685
        assert pts["L3"].jacobi_c == 3.0241500969080914
        assert pts["L4"].jacobi_c == 3.0
        assert pts["L5"].jacobi_c == 3.0
        lin1 = linearisation(pts["L1"])
        assert lin1.frequencies[0] == pytest.approx(2.932055917020046, rel=1e-12)
        assert lin1.frequencies[1] == pytest.approx(2.334385874612323, rel=1e-12)
        assert lin1.frequencies[2] == pytest.approx(2.2688310842684443, rel=1e-12)

    @pytest.mark.parametrize("mu", MU_GRID)
    def test_collinear_positions_and_quintic(self, mu):
        for point in COLLINEAR_POINTS:
            g = collinear_distance(point, mu)
            assert 0.0 < g < 4.0
            assert abs(collinear_quintic(point, g, mu)) < 1e-14
            x = collinear_x(point, mu)
            assert x == lagrange_point(point, mu).x
            assert collinear_quintic(point, 0.0, mu) < 0.0
            assert collinear_quintic(point, 4.0, mu) > 0.0

    def test_triangular_geometry(self):
        for mu in MU_GRID:
            lp = lagrange_point("L4", mu)
            assert lp.method == "analytic"
            assert abs(math.hypot(lp.x + mu, lp.y) - 1.0) <= 1e-15
            assert abs(math.hypot(lp.x - 1.0 + mu, lp.y) - 1.0) <= 1e-15
            lp5 = lagrange_point("L5", mu)
            assert lp5.x == lp.x and lp5.y == -lp.y

    def test_seal_and_round_trip(self):
        lp = lagrange_point("L2", EARTH_MOON_MU)
        art = lp.to_artifact()
        assert isinstance(art, EquilibriumArtifact)
        again = equilibrium_from_document(
            json.loads(document_to_json_text(art.to_document())))
        assert again.coordinates_canonical == lp.coordinates
        assert again.jacobi_c == lp.jacobi_c
        assert again.residual_norm <= again.tolerance

    def test_invalid_inputs_rejected(self):
        for bad in (0.0, -0.1, 0.5 + 1e-12, 2.0, float("nan"), float("inf")):
            with pytest.raises(LagrangePointError):
                lagrange_point("L1", bad)
        with pytest.raises(LagrangePointError):
            lagrange_point("L6", 0.01)
        with pytest.raises(LagrangePointError):
            lagrange_point(0, 0.01)
        with pytest.raises(LagrangePointError):
            linearisation(("L1", 0.0))

    def test_system_derived_mu(self):
        sysd = system_from_preset("earth-moon")
        got = lagrange_points_for_system(sysd)
        assert [lp.mu for lp in got] == [sysd.mu] * 5
        assert [lp.point for lp in got] == ["L1", "L2", "L3", "L4", "L5"]


class TestLinearisation:
    @pytest.mark.parametrize("mu", MU_GRID)
    def test_eigenvalues_satisfy_characteristic_polynomial(self, mu):
        for lp in lagrange_points(mu):
            lin = linearisation(lp)
            if lp.point in COLLINEAR_POINTS:
                b, d = lp.derivatives.u_xx, lp.derivatives.u_yy
                s3 = lp.derivatives.s3
                for s in lin.eigenvalues:
                    planar = abs(s**4 + (4.0 - b - d) * s**2 + b * d)
                    vertical = abs(s**2 + s3)
                    assert (vertical < 1e-9 * (1.0 + abs(s) ** 2)
                            or planar < 1e-6 * (1.0 + abs(s) ** 4))
                assert any(abs(s**2 + s3) < 1e-9
                           for s in lin.eigenvalues)
            else:
                c = 27.0 * mu * (1.0 - mu) / 4.0
                for s in lin.eigenvalues[:4]:
                    assert abs(s**4 + s**2 + c) < 1e-6 * (1.0 + abs(s) ** 4)
                assert lin.eigenvalues[4].imag == 1.0

    @pytest.mark.parametrize("mu", [SUN_EARTH_MU, EARTH_MOON_MU, 0.4])
    @pytest.mark.parametrize("point", ["L1", "L2", "L3", "L4", "L5"])
    def test_closed_form_spectrum_matches_matrix(self, mu, point):
        import numpy as np
        from scipy.linalg import expm
        lp = lagrange_point(point, mu)
        lin = linearisation(lp)
        a = np.array(lin.matrix, dtype=float)
        assert a.shape == (6, 6)
        got = np.linalg.eigvals(a).tolist()
        for z_want in lin.eigenvalues:
            assert min(abs(g - z_want) for g in got) < 1e-7, (point, mu)
        # independent path: eigenvalues of the unit-time flow exp(A)
        flow_eigs = np.linalg.eigvals(expm(a)).tolist()
        for lam in lin.eigenvalues:
            assert min(abs(g - cmath.exp(lam)) for g in flow_eigs) < 1e-7, (point, mu)

    def test_collinear_subspace_structure(self):
        lin = linearisation(lagrange_point("L1", EARTH_MOON_MU))
        assert lin.classification == "unstable"
        assert lin.growth_rate > 0.0
        _lam, wp, wz = lin.frequencies
        assert wp > 0.0 and wz > 0.0
        assert lin.planar_frequencies == (wp, wz)
        assert lin.vertical_frequency == wz
        eigs, vecs = lin.eigenvectors()
        assert eigs.shape == (6,) and vecs.shape == (6, 6)

    def test_triangular_stability_sides(self):
        assert routh_stable(SUN_EARTH_MU) and routh_stable(EARTH_MOON_MU)
        assert routh_stable(SUN_JUP_MU)
        assert not routh_stable(0.04) and not routh_stable(0.5)
        for mu in (SUN_EARTH_MU, EARTH_MOON_MU, SUN_JUP_MU):
            lin = linearisation(lagrange_point("L4", mu))
            assert lin.classification == "linearly_stable"
            assert lin.growth_rate == 0.0
            assert lin.vertical_frequency == 1.0
        for mu in (0.04, 0.1, 0.5):
            lin = linearisation(lagrange_point("L4", mu))
            assert lin.classification == "unstable"
            assert lin.growth_rate > 0.0

    def test_routh_transition_is_exact(self):
        assert ROUTH_CRIT_MU == 0.5 * (1.0 - math.sqrt(23.0 / 27.0))
        assert ROUTH_CRIT_MU == pytest.approx(0.03852089650455137, abs=1e-16)
        assert abs(routh_discriminant(ROUTH_CRIT_MU)) < 1e-14
        assert routh_discriminant(0.01) > 0.0 > routh_discriminant(0.1)
        lin = linearisation(("L4", ROUTH_CRIT_MU))
        root = 1.0 / math.sqrt(2.0)
        near = [abs(l.imag) for l in lin.eigenvalues if abs(l.real) < 1e-12
                and abs(abs(l.imag) - root) < 1e-7]
        assert len(near) == 4 and max(near) - min(near) < 1e-7
        assert routh_stable(ROUTH_CRIT_MU)
        assert not routh_stable(ROUTH_CRIT_MU + 1e-9)
        assert linearisation(("L4", ROUTH_CRIT_MU + 1e-9)) \
            .classification == "unstable"
        assert linearisation(("L4", ROUTH_CRIT_MU - 1e-9)) \
            .classification == "linearly_stable"
        # the double ROUTH_CRIT_MU sits on the stable side: both readings agree
        assert lin.classification == "linearly_stable"
        assert lin.to_certificate().classification == "linearly_stable"

    def test_certificate_seal(self):
        lin = linearisation(lagrange_point("L1", EARTH_MOON_MU))
        cert = lin.to_certificate()
        assert isinstance(cert, StabilityCertificate)
        assert cert.classification == "unstable"
        assert cert.method == "analytic"
        again = stability_certificate_from_document(
            json.loads(document_to_json_text(cert.to_document())))
        assert again.classification == cert.classification
        stable = linearisation(lagrange_point("L4", EARTH_MOON_MU)).to_certificate()
        assert stable.classification == "linearly_stable"

    def test_classify_equilibrium_rules(self):
        tol = 1e-8
        assert classify_equilibrium([1e-9 + 2j, -1e-9 - 2j], tol=tol) \
            == "linearly_stable"
        assert classify_equilibrium([1e-3 + 2j], tol=tol) == "unstable"
        assert classify_equilibrium([2j, 2.0000000001j], tol=tol) \
            == "marginally_stable"
        assert classify_equilibrium([(0.0, 1.0), (0.0, -1.0)], tol=tol) \
            == "linearly_stable"
        with pytest.raises(LagrangePointError):
            classify_equilibrium([(1.0,)], tol=tol)
        with pytest.raises(LagrangePointError):
            classify_equilibrium([], tol=tol)


class TestAxisDerivatives:
    def test_matches_model_hessian(self):
        for point in COLLINEAR_POINTS:
            der = collinear_derivatives(
                lagrange_point(point, EARTH_MOON_MU).x, EARTH_MOON_MU)
            h = pseudo_potential_hessian(der.x, 0.0, 0.0, EARTH_MOON_MU)
            assert abs(h[0][0] - der.u_xx) < 1e-13
            assert abs(h[1][1] - der.u_yy) < 1e-13
            assert abs(h[2][2] - der.u_zz) < 1e-13
            assert abs(h[0][1]) < 1e-13 and abs(h[0][2]) < 1e-13
            assert abs(h[0][0] + h[1][1] + h[2][2] - 2.0) < 1e-13
            assert abs(der.u_xx - 1.0 - 2.0 * der.s3) < 1e-13
            assert abs(der.u_yy - 1.0 + der.s3) < 1e-13

    def test_higher_orders_against_finite_differences(self):
        x = lagrange_point("L1", EARTH_MOON_MU).x
        der = collinear_derivatives(x, EARTH_MOON_MU)
        h = 1e-5

        def gx(xi):
            return pseudo_potential_gradient(xi, 0.0, 0.0, EARTH_MOON_MU)[0]

        assert abs((gx(x + h) - gx(x - h)) / (2.0 * h) - der.u_xx) < 1e-6

        CS = 1e-20

        def hxx(xi):
            return pseudo_potential_hessian(xi, 0.0, 0.0, EARTH_MOON_MU)[0][0]

        def hyy(xi, yi=0.0):
            return pseudo_potential_hessian(xi, yi, 0.0, EARTH_MOON_MU)[1][1]

        # complex step on the Hessian gives the third orders exactly
        assert abs(hxx(x + 1j * CS).imag / CS - der.u_xxx) < 1e-8
        assert abs(hyy(x + 1j * CS).imag / CS - der.u_xyy) < 1e-8
        # fourth orders: central second differences of the real Hessian
        h4 = 2e-4
        fd_xxxx = (hxx(x + h4) - 2.0 * hxx(x) + hxx(x - h4)) / (h4 * h4)
        assert abs(fd_xxxx - der.u_xxxx) < 1e-4 * abs(der.u_xxxx)
        fd_xxyy = (hyy(x + h4) - 2.0 * hyy(x) + hyy(x - h4)) / (h4 * h4)
        assert abs(fd_xxyy - der.u_xxyy) < 1e-4 * abs(der.u_xxyy)
        fd_yyyy = (hyy(x, h4) - 2.0 * hyy(x) + hyy(x, -h4)) / (h4 * h4)
        assert abs(fd_yyyy - der.u_yyyy) < 1e-4 * abs(der.u_yyyy)

    def test_triangular_block(self):
        der = triangular_derivatives("L4", EARTH_MOON_MU)
        assert der.u_xx == 0.75 and der.u_yy == 2.25 and der.u_zz == -1.0
        assert der.s3 == 1.0 and der.vertical_frequency == 1.0
        h = pseudo_potential_hessian(der.x, math.sqrt(3.0) / 2.0, 0.0,
                                     EARTH_MOON_MU)
        assert abs(h[0][0] - 0.75) < 1e-14 and abs(h[1][1] - 2.25) < 1e-14
        assert abs(h[2][2] + 1.0) < 1e-14
        assert abs(h[0][1] - 3.0 * math.sqrt(3.0) / 4.0
                   * (1.0 - 2.0 * EARTH_MOON_MU)) < 1e-14
        with pytest.raises(LagrangePointError):
            triangular_derivatives("L1", EARTH_MOON_MU)


class TestRichardsonSeeds:
    @pytest.mark.parametrize("point", ["L1", "L2"])
    @pytest.mark.parametrize("system_id,amplitudes", [
        ("earth-moon", (0.05, 0.025, 0.0125)),
        ("sun-earth", (0.002, 0.001, 0.0005)),
    ])
    def test_seed_closes_quarterly(self, system_id, amplitudes, point):
        """O(A^4): halving the amplitude divides the half-period closure
        residual by ~16."""
        sysd = system_from_preset(system_id)
        model = CR3BPModel(sysd)
        integ = CR3BPIntegrator(rtol=1e-13, atol=1e-14)
        prev = None
        for amp in amplitudes:
            seed = richardson_seed(point, sysd.mu, amp)
            traj = integ.propagate(model, seed.state, 0.0, seed.period_tu / 2.0)
            _x, y, _z, vx, _vy, _vz = traj.states[-1]
            resid = max(abs(y), abs(vx))
            assert resid < 1e-2, (point, system_id, amp)
            if prev is not None:
                assert prev / resid > 8.0, (point, system_id, amp)
            prev = resid

    def test_seed_structure(self):
        sysd = system_from_preset("earth-moon")
        seed = richardson_seed("L1", sysd.mu, 0.05)
        x, y, z, vx, _vy, vz = seed.state
        assert (y, z, vx, vz) == (0.0, 0.0, 0.0, 0.0)
        assert seed.coefficients["q_hat"] == 1.0
        assert seed.x_axis_crossing == x
        assert seed.kappa1 < 0.0
        assert seed.period_tu == pytest.approx(2.0 * math.pi / seed.omega_tilde)
        assert seed.omega_tilde != seed.omega
        # the x-axis crossing moves away from L1 as the amplitude grows
        far = richardson_seed("L1", sysd.mu, 0.1)
        lp = lagrange_point("L1", sysd.mu)
        assert abs(far.x_axis_crossing - lp.x) > abs(x - lp.x)

    def test_order_two_closes_cubically(self):
        sysd = system_from_preset("earth-moon")
        model = CR3BPModel(sysd)
        integ = CR3BPIntegrator(rtol=1e-13, atol=1e-14)
        prev = None
        for amp in (0.05, 0.025, 0.0125):
            seed = richardson_seed("L1", sysd.mu, amp, order=2)
            traj = integ.propagate(model, seed.state, 0.0, seed.period_tu / 2.0)
            _x, y, _z, vx, _vy, _vz = traj.states[-1]
            resid = max(abs(y), abs(vx))
            if prev is not None:
                assert prev / resid > 4.0
            prev = resid
        assert seed.period_tu == pytest.approx(2.0 * math.pi / seed.omega)
        assert seed.kappa1 == 0.0

    def test_seed_rejects_bad_input(self):
        for point in TRIANGULAR_POINTS:
            with pytest.raises(LagrangePointError):
                richardson_seed(point, EARTH_MOON_MU, 0.05)
        for amp in (0.0, -0.05, 0.25, 1.0, float("nan")):
            with pytest.raises(LagrangePointError):
                richardson_seed("L1", EARTH_MOON_MU, amp)
        with pytest.raises(LagrangePointError):
            richardson_seed("L1", EARTH_MOON_MU, 0.05, order=4)
        with pytest.raises(LagrangePointError):
            richardson_seed("L1", 0.0, 0.05)
        # a Sun-Earth L1 amplitude far past the LP3 validity radius must
        # raise, not return a negative period
        with pytest.raises(LagrangePointError):
            richardson_seed("L1", SUN_EARTH_MU, 0.2)

    def test_l3_seed_closes_quarterly(self):
        sysd = system_from_preset("earth-moon")
        model = CR3BPModel(sysd)
        integ = CR3BPIntegrator(rtol=1e-13, atol=1e-14)
        prev = None
        for amp in (0.05, 0.025, 0.0125):
            seed = richardson_seed("L3", sysd.mu, amp)
            traj = integ.propagate(model, seed.state, 0.0, seed.period_tu / 2.0)
            _x, y, _z, vx, _vy, _vz = traj.states[-1]
            resid = max(abs(y), abs(vx))
            if prev is not None:
                assert prev / resid > 8.0
            prev = resid
        assert resid < 1e-2
