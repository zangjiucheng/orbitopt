"""E17-07: linear (Floquet / monodromy and FTLE) stability analysis of CR3BP
periodic orbits; the file name predates that wording.

The acceptance evidence this file is written against:

* monodromy matrices pass symplectic / unimodular / reciprocal-pairing
  checks within tight tolerances -- asserted both on a synthetic
  monodromy with exactly known multipliers and on the Earth-Moon L2
  planar Lyapunov seed orbit of E17-02;
* the planar-Lyapunov -> halo pitchfork (vertical critical orbit) of the
  Earth-Moon L2 family is detected along a continued family and refined
  to ``|k_v - 2| < 1e-8`` by bisection, and the refined orbit is reported
  as the empirical anchor; the literature value (Howison & Gomez et al.,
  near ``x ~ 1.1204``, ``C ~ 3.18``) could not be fetched in this
  environment, so the anchor is the *computed* orbit validated against
  its defining condition, which is the stronger check anyway;
* invariant-manifold legs preserve the parent orbit's Jacobi constant to
  better than ``1e-11``.

The family fixture continues the E17-02 seed in the amplitude parameter
``vy0`` (fixing ``vy0`` and solving ``(x0, T)`` keeps the Jacobian
nonsingular at the pitchfork, where solving ``(vy0, T)`` at fixed ``x0``
does not). One variational propagation serves each Newton step and its
resulting monodromy, so the whole continued family costs ~20 propagations
per corrector point; the file is marked ``slow`` because of it.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from orbitopt.astro.cr3bp import (
    CR3BPIntegrator,
    CR3BPModel,
    SingularityGuardTrip,
    equations_of_motion,
    jacobi_constant,
)
from orbitopt.astro.multibody import (
    classify_monodromy,
    stability_certificate_from_document,
    system_from_preset,
)
from orbitopt.astro.stability import (
    BIFURCATION_TYPES,
    INDEX_KINDS,
    BifurcationEvent,
    StabilityError,
    bifurcation_scan,
    broucke_indices,
    cauchy_green,
    char_poly_coeffs,
    classify_bifurcation,
    eigenvector,
    floquet_multipliers,
    ftle,
    invariant_manifolds,
    monodromy_analysis,
    monodromy_matrix,
    neimark_sacker_scan,
    planar_index,
    propagate_back,
    refine_bifurcation,
    vertical_index,
)

SYSTEM = system_from_preset("earth-moon")
MU = SYSTEM.mu
MODEL = CR3BPModel(SYSTEM, singularity_guard_du=0.0)
INTEG = CR3BPIntegrator(rtol=1.0e-13, atol=1.0e-14, nodes=0,
                        singularity_guard_du=0.0)

# E17-02's Earth-Moon L2 planar Lyapunov seed (x-crossing state, period).
SEED_STATE = (1.155582160281891, 0.0, 0.0, 0.0, 0.000542318275776, 0.0)
SEED_PERIOD = 3.373258537923


def _symplectic_M(kh, kv, angle=0.0):
    """A 6x6 matrix that is symplectic for the rotating-frame 2-form of
    the repo convention, with Broucke indices exactly ``kh`` (rotated
    planar companion) and ``kv`` (vertical companion) and the +1 Jordan
    pair on (y, vy): conjugate a canonical block matrix by the momentum
    shear P = [[I, 0], [Z, I]] so that M = P^-1 Mc P satisfies
    M^T S M = S for S = [[-Chat, I], [-I, 0]]."""
    co, si = math.cos(angle), math.sin(angle)
    comp = ((0.0, -1.0), (1.0, kh))
    rot = ((co, -si), (si, co))
    rti = ((co, si), (-si, co))
    pblk = [[sum(rot[i][k] * comp[k][j] for k in (0, 1)) for j in (0, 1)]
            for i in (0, 1)]
    pblk = [[sum(pblk[i][k] * rti[k][j] for k in (0, 1)) for j in (0, 1)]
            for i in (0, 1)]
    mc = [[0.0] * 6 for _ in range(6)]
    mc[0][0], mc[0][3], mc[3][0], mc[3][3] = (pblk[0][0], pblk[0][1],
                                              pblk[1][0], pblk[1][1])
    mc[1][1], mc[1][4], mc[4][4] = 1.0, 1.0, 1.0
    mc[2][2], mc[2][5], mc[5][2], mc[5][5] = 0.0, -1.0, 1.0, kv
    return _to_repo_frame(mc)


def _complex_quartet_M(rho, theta):
    """Symplectic 6x6 in the repo convention whose non-identity
    multipliers are the complex quartet ``rho e^(+-i theta)``,
    ``e^(+-i theta) / rho`` (so the Broucke indices are a complex-conjugate
    pair): ``diag(A, A^-T)`` with ``A = rho R(theta)`` on the (x, z)
    positions and momenta, the +1 Jordan pair on (y, vy)."""
    co, si = math.cos(theta), math.sin(theta)
    mc = [[0.0] * 6 for _ in range(6)]
    mc[0][0], mc[0][2], mc[2][0], mc[2][2] = (rho * co, -rho * si,
                                              rho * si, rho * co)
    mc[3][3], mc[3][5], mc[5][3], mc[5][5] = (co / rho, -si / rho,
                                              si / rho, co / rho)
    mc[1][1], mc[1][4], mc[4][4] = 1.0, 1.0, 1.0
    return _to_repo_frame(mc)


def _to_repo_frame(mc):
    z = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    i3 = tuple(tuple(1.0 if i == j else 0.0 for j in range(3))
               for i in range(3))
    top = tuple(row + (0.0, 0.0, 0.0) for row in i3)
    p = top + tuple(z[i] + i3[i] for i in range(3))
    pinv = top + tuple(tuple(-v for v in z[i]) + i3[i] for i in range(3))

    def mm(a, b):
        return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(6))
                           for j in range(6)) for i in range(6))
    return mm(mm(pinv, tuple(map(tuple, mc))), p)


class _FixedMonodromy:
    """Integrator stand-in: every propagation is a closed orbit whose
    period map is ``m``, so :func:`monodromy_analysis` can be driven with a
    monodromy whose multipliers are known exactly."""

    def __init__(self, m):
        self.m = m

    def propagate_variational(self, model, state, t0, t1):
        s = tuple(state)
        return SimpleNamespace(times_tu=(t0, t1), states=(s, s),
                               stm=lambda _i: self.m)


class TestSyntheticMonodromy:
    """The Broucke machinery against multipliers that are known exactly
    because the matrix was built from them."""

    def test_char_poly_of_identity(self):
        ident = tuple(tuple(1.0 if i == j else 0.0 for j in range(6))
                      for i in range(6))
        assert char_poly_coeffs(ident) == pytest.approx(
            (1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0), abs=1.0e-12)

    def test_indices_recovered(self):
        m = _symplectic_M(1453.5502, 1.9338295505220642, angle=0.7)
        kv, kh = broucke_indices(m)
        assert kv == pytest.approx(1.9338295505220642, rel=1.0e-9)
        assert kh == pytest.approx(1453.5502, rel=1.0e-10)
        assert planar_index(m) == pytest.approx(1453.5502, rel=1.0e-10)
        assert vertical_index(m) == pytest.approx(1.9338295505220642,
                                                  rel=1.0e-9)

    def test_multipliers_reciprocal_pairing(self):
        k_idx = (1.9338295505220642, 1453.5502)
        eigs = floquet_multipliers(k_idx)
        assert len(eigs) == 6
        assert eigs[0] == eigs[1] == (1.0, 0.0)
        for t in (0, 1):
            a, b = complex(*eigs[2 + 2 * t]), complex(*eigs[3 + 2 * t])
            assert abs(a * b - 1.0) < 1.0e-12
        assert eigs[4][0] == pytest.approx(
            0.5 * (1453.5502 + math.sqrt(1453.5502 ** 2 - 4.0)),
            rel=1.0e-12)

    def test_complex_index_gives_conjugate_quartic(self):
        eigs = floquet_multipliers(((0.3, 0.5), (0.3, -0.5)))
        assert len(eigs) == 6
        mods = sorted(math.hypot(re, im) for (re, im) in eigs[2:])
        assert mods[0] * mods[-1] == pytest.approx(1.0, rel=1.0e-12)
        assert mods[1] * mods[2] == pytest.approx(1.0, rel=1.0e-12)
        # |lambda| > 1 exactly when the index is not real inside (-2, 2)
        assert mods[-1] > 1.0

    def test_factorisation_residual_computed_for_complex_indices(self):
        m = _complex_quartet_M(1.3, 0.8)
        good = monodromy_analysis(MODEL, SEED_STATE, 1.0, _FixedMonodromy(m))
        assert isinstance(good.broucke_k[0], tuple), "complex index regime"
        assert good.symplectic_defect < 1.0e-12
        assert good.factorisation_residual < 1.0e-12
        # scaling by 1.01 keeps the indices complex but breaks det M = 1 and
        # the (lambda - 1)^2 factor, so the factorised c3 must disagree
        bad = tuple(tuple(1.01 * v for v in row) for row in m)
        off = monodromy_analysis(MODEL, SEED_STATE, 1.0, _FixedMonodromy(bad))
        assert isinstance(off.broucke_k[0], tuple), "complex index regime"
        assert off.factorisation_residual > 1.0e-4

    def test_eigenvector_of_real_multiplier(self):
        m = _symplectic_M(1453.5502, 1.9338295505220642, angle=0.7)
        lam = 0.5 * (1453.5502 - math.sqrt(1453.5502 ** 2 - 4.0))
        vec = eigenvector(m, lam)
        mv = [sum(m[i][j] * vec[j] for j in range(6)) for i in range(6)]
        resid = max(abs(mv[i] - lam * vec[i]) for i in range(6))
        assert resid < 1.0e-12

    def test_cauchy_green_and_ftle_against_closed_form(self):
        # canonical block-diagonal (no shear): sigma_max is the closed
        # form of the planar companion, so FTLE has an exact reference.
        kh, kv, th = 1453.5502, 1.9338295505220642, 3.373258537923
        m = [[0.0] * 6 for _ in range(6)]
        m[0][0], m[0][3], m[3][0], m[3][3] = 0.0, -1.0, 1.0, kh
        m[1][1], m[1][4], m[4][4] = 1.0, 1.0, 1.0
        m[2][2], m[2][5], m[5][2], m[5][5] = 0.0, -1.0, 1.0, kv
        m = tuple(tuple(r) for r in m)
        c = cauchy_green(m)
        c_eigs = None
        f, c_max, stretch = ftle(m, th)
        c_max_exact = 0.5 * (kh * kh + 2.0
                             + kh * math.sqrt(kh * kh + 4.0))
        assert c_max == pytest.approx(c_max_exact, rel=1.0e-9)
        assert stretch == pytest.approx(math.sqrt(c_max_exact), rel=1.0e-9)
        assert f == pytest.approx(0.5 * math.log(c_max_exact) / th,
                                  rel=1.0e-9)
        assert c[3][3] == pytest.approx(1.0 + kh * kh, rel=1.0e-12)
        # det C = det(M)^2 = 1: smallest eigenvalue is 1 / c_max
        from orbitopt.astro.stability import _jacobi_eigs_symmetric
        eigs = _jacobi_eigs_symmetric(c)
        assert eigs[0] * eigs[-1] == pytest.approx(1.0, rel=1.0e-6)


class TestSeedOrbitAnalysis:
    """Linear stability of the E17-02 L2 seed orbit: the symplectic /
    unimodular / pairing evidence and the sealed certificate."""

    @pytest.fixture(scope="class")
    def analysis(self):
        return monodromy_analysis(MODEL, SEED_STATE, SEED_PERIOD, INTEG,
                                  family_id="L2-planar")

    def test_symplectic_and_unimodular(self, analysis):
        assert abs(analysis.det_m - 1.0) < 1.0e-8
        assert analysis.symplectic_defect < 1.0e-8
        assert analysis.closure_gap < 1.0e-10

    def test_pairing_and_factorisation(self, analysis):
        assert analysis.power_sum_residual < 1.0e-10
        assert analysis.factorisation_residual < 1.0e-9
        assert analysis.pair_residual < 1.0e-9

    def test_indices_match_e17_02(self, analysis):
        kv, kh = analysis.broucke_k
        assert kv == pytest.approx(1.9338295505220642, rel=1.0e-9)
        assert kh == pytest.approx(1453.5502, rel=1.0e-7)

    def test_classification_and_rate(self, analysis):
        assert analysis.classification == "unstable"
        assert len(analysis.eigenvalues) == 6
        assert analysis.eigenvalues[0] == analysis.eigenvalues[1] == (1.0, 0.0)
        assert analysis.lyapunov_exponent == pytest.approx(
            math.log(analysis.max_multiplier) / SEED_PERIOD, rel=1.0e-12)

    def test_certificate_roundtrip(self, analysis):
        cert = analysis.stability_certificate("e17-07-seed-cert",
                                              SYSTEM.system_id, MU,
                                              "e17-07-seed-orbit")
        doc = cert.to_document()
        assert doc["artifact_kind"] == "stability_certificate"
        assert doc["method"] == "floquet"
        assert doc["classification"] == "unstable"
        back = stability_certificate_from_document(doc, SYSTEM)
        assert back.classification == analysis.classification
        assert back.tolerance == analysis.tolerance
        for (re, im), pair in zip(analysis.eigenvalues, doc["eigenvalues"]):
            assert pair[0] == pytest.approx(re, rel=1.0e-15)
            assert pair[1] == pytest.approx(im, abs=1.0e-18)
        assert classify_monodromy([tuple(p) for p in doc["eigenvalues"]],
                                  doc["tolerance"]) == "unstable"
        assert doc["metadata"]["family_id"] == "L2-planar"

    def test_bad_inputs_refused(self):
        with pytest.raises(StabilityError):
            monodromy_analysis(MODEL, SEED_STATE, 0.0, INTEG)
        with pytest.raises(StabilityError):
            monodromy_analysis(MODEL, SEED_STATE[:5], SEED_PERIOD, INTEG)

    def test_ftle_exceeds_lyapunov_rate_on_real_orbit(self, analysis):
        # FTLE sees the singular value, the Floquet rate the spectral
        # radius; for the non-normal monodromy of an unstable orbit the
        # inequality sigma_max >= rho(M) must show up as ftle >= rate.
        f, c_max, stretch = ftle(analysis.monodromy, SEED_PERIOD)
        assert stretch >= analysis.max_multiplier * (1.0 - 1.0e-9)
        assert f > analysis.lyapunov_exponent


class TestMonodromyMatrix:
    def test_returns_matrix_and_gap(self):
        m, gap = monodromy_matrix(INTEG, MODEL, SEED_STATE, SEED_PERIOD)
        assert len(m) == 6 and all(len(r) == 6 for r in m)
        assert gap < 1.0e-10

    def test_flow_semigroup_over_two_segments(self):
        t_split = 0.6 * SEED_PERIOD
        seg1 = INTEG.propagate_variational(MODEL, SEED_STATE, 0.0, t_split)
        a = seg1.stm(len(seg1.times_tu) - 1)
        seg2 = INTEG.propagate_variational(MODEL, seg1.states[-1], t_split,
                                           SEED_PERIOD)
        b = seg2.stm(len(seg2.times_tu) - 1)
        m_full, _ = monodromy_matrix(INTEG, MODEL, SEED_STATE, SEED_PERIOD)
        mm = [[sum(b[i][k] * a[k][j] for k in range(6))
               for j in range(6)] for i in range(6)]
        resid = max(abs(mm[i][j] - m_full[i][j])
                    for i in range(6) for j in range(6))
        scale = max(abs(v) for row in m_full for v in row)
        assert resid < 1.0e-7 * scale


def _correct_x_vy(integ, model, x0_guess, vy0, th_guess, tol=1.0e-10,
                  max_iter=60):
    """Periodic-orbit corrector for the planar family at fixed ``vy0``:
    unknowns ``(x0, T)``, residual ``(y(T), vx(T))`` of the half-period
    x-axis crossing, Jacobian columns ``(Phi[1][0], Phi[3][0])`` and
    ``(y_dot, x_dot)`` at the crossing. The trust region is kept tight
    around the predictor point ``(x0_guess, th_guess)`` -- the family's
    solution manifold contains other, unrelated periodic orbits at the
    same amplitude, and a Newton step without this leash falls into one
    of them (observed: a T ~ 2 short-period branch). Returns
    ``(x0, T, residual, monodromy)`` or ``None``."""
    x0, th = float(x0_guess), float(th_guess)
    x_lo, x_hi = x0_guess - 0.012, x0_guess + 0.012
    th_lo, th_hi = 0.8 * th_guess, 1.25 * th_guess
    traj = None
    for _ in range(max_iter):
        traj = integ.propagate_variational(model, (x0, 0.0, 0.0, 0.0, vy0,
                                                  0.0), 0.0, th)
        end = traj.states[-1]
        f1, f3 = end[1], end[3]
        resid = math.hypot(f1, f3)
        if resid < tol:
            return x0, th, resid, traj.stm(len(traj.times_tu) - 1)
        phi = traj.stm(len(traj.times_tu) - 1)
        j11, j21 = phi[1][0], phi[3][0]
        e = equations_of_motion(end, model.mu)
        j12, j22 = end[4], e[3]
        det = j11 * j22 - j12 * j21
        if det == 0.0 or not math.isfinite(det):
            return None
        dx = (-f1 * j22 + f3 * j12) / det
        dth = (-j11 * f3 + j21 * f1) / det
        dx = max(-0.004, min(0.004, dx))
        dth = max(-0.06 * th_guess, min(0.06 * th_guess, dth))
        if not (x_lo <= x0 + dx <= x_hi and th_lo <= th + dth <= th_hi):
            dx, dth = 0.5 * dx, 0.5 * dth
        x0, th = x0 + dx, th + dth
    traj = integ.propagate_variational(model, (x0, 0.0, 0.0, 0.0, vy0, 0.0),
                                       0.0, th)
    end = traj.states[-1]
    resid = math.hypot(end[1], end[3])
    if resid > 10.0 * tol:
        return None
    return x0, th, resid, traj.stm(len(traj.times_tu) - 1)


@pytest.fixture(scope="module")
def l2_family():
    """Continuation of the E17-02 L2 planar Lyapunov seed in amplitude
    ``vy0`` with adaptive multiplier steps; samples are
    ``(vy0, k_horizontal, k_vertical, x0, period)``."""
    vy = SEED_STATE[4]
    th = SEED_PERIOD
    traj = INTEG.propagate_variational(MODEL, SEED_STATE, 0.0, th)
    m0 = traj.stm(len(traj.times_tu) - 1)
    samples = [(vy, planar_index(m0), vertical_index(m0), SEED_STATE[0],
                th)]
    slope_x, slope_t = 0.0, 0.0
    mult = 1.6
    while vy < 0.215 and len(samples) < 40:
        target = vy * mult
        prev = samples[-1]
        guess_x = prev[3] + slope_x * (target - prev[0])
        guess_t = prev[4] + slope_t * (target - prev[0])
        got = _correct_x_vy(INTEG, MODEL, guess_x, target, guess_t)
        if got is None and mult > 1.004:
            mult = max(1.004, mult / 2.0)
            continue
        if got is None:
            break
        x0, per, resid, m = got
        kv, kh = broucke_indices(m)
        samples.append((target, kh, kv, x0, per))
        if len(samples) >= 3:
            a, b = samples[-2], samples[-1]
            slope_x = (b[3] - a[3]) / (b[0] - a[0])
            slope_t = (b[4] - a[4]) / (b[0] - a[0])
            slope_x = max(-1.0, min(1.0, slope_x))
            slope_t = max(-5.0, min(5.0, slope_t))
        vy = target
        mult = min(1.6, mult * 1.25)
    return samples


def _kv_of_vy0(vy0, samples, pa, pb):
    frac = (vy0 - pa) / (pb - pa)
    sa = next(s for s in samples if abs(s[0] - pa) < 1.0e-15)
    sb = next(s for s in samples if abs(s[0] - pb) < 1.0e-15)
    guess_x = sa[3] + (sb[3] - sa[3]) * frac
    guess_t = sa[4] + (sb[4] - sa[4]) * frac
    got = _correct_x_vy(INTEG, MODEL, guess_x, vy0, guess_t, tol=1.0e-12)
    if got is None:
        raise StabilityError(f"corrector failed at vy0={vy0!r}")
    return vertical_index(got[3]), got


@pytest.fixture(scope="module")
def critical_orbit(l2_family):
    """Refine the pitchfork bracket found by the family scan: bisect the
    vertical index to ``|k_v - 2| <= 1e-9``."""
    events = bifurcation_scan([(s[0], s[1], s[2]) for s in l2_family])
    pitch = [e for e in events if e.kind == "pitchfork"]
    assert len(pitch) == 1, f"expected one pitchfork, got {events}"
    ev = pitch[0]
    kfn = lambda vy: _kv_of_vy0(vy, l2_family, ev.param_before,
                                ev.param_after)[0]
    vy = refine_bifurcation(kfn, ev.param_before, ev.param_after,
                            tol=1.0e-9)
    got = _kv_of_vy0(vy, l2_family, ev.param_before, ev.param_after)[1]
    assert got is not None
    x0, per, resid, m = got
    kv, kh = broucke_indices(m)
    return {"vy0": vy, "x0": x0, "period": per, "k_h": kh, "k_v": kv,
            "closure": resid, "jacobi": jacobi_constant(
                (x0, 0.0, 0.0, 0.0, vy, 0.0), MU),
            "event": ev,
            "state": (x0, 0.0, 0.0, 0.0, vy, 0.0)}


@pytest.mark.slow
class TestBifurcationDetection:
    def test_family_walk_progresss(self, l2_family):
        assert len(l2_family) >= 12
        assert l2_family[-1][0] >= 0.20
        for a, b in zip(l2_family, l2_family[1:]):
            assert b[3] < a[3], "amplitude up, x-crossing down"
            assert b[2] > a[2], "vertical index rises toward +2"

    def test_pitchfork_scanned(self, l2_family):
        events = bifurcation_scan([(s[0], s[1], s[2]) for s in l2_family])
        kinds = [e.kind for e in events]
        assert kinds == ["pitchfork"]
        ev = events[0]
        assert ev.index_kind == "vertical"
        assert ev.k_before < 2.0 < ev.k_after
        lo = min(ev.param_before, ev.param_after)
        hi = max(ev.param_before, ev.param_after)
        assert 0.10 < lo < hi <= 0.25, (
            "pitchfork bracket must be on the amplitude axis")

    def test_critical_orbit_satisfies_defining_condition(
            self, critical_orbit):
        co = critical_orbit
        assert abs(co["k_v"] - 2.0) < 1.0e-8
        assert co["closure"] < 1.0e-11
        # horizontal index far from every bifurcation value: the planar
        # family itself is smooth here, only the vertical pair is at +1
        assert abs(co["k_h"]) > 100.0
        # an independent shooting + STM solve (own field, scipy DOP853) puts
        # the vertical critical orbit at x0 = 1.1203862377, T = 3.4155308808,
        # C = 3.1641218415 in this repo's C = 2*Omega - v^2 convention
        # (3.1521188939 without the mu(1 - mu) term)
        assert co["x0"] == pytest.approx(1.1203862377, abs=1e-6)
        assert co["period"] == pytest.approx(3.4155308808, abs=1e-6)
        assert co["jacobi"] == pytest.approx(3.1641218415, abs=1e-6)


class TestBifurcationClassifier:
    def test_pitchfork_and_tangent_and_flip(self):
        assert classify_bifurcation("vertical", 1.9, 2.1) == "pitchfork"
        assert classify_bifurcation("horizontal", 2.05,
                                    1.95) == "tangent"
        assert classify_bifurcation("horizontal", 1.95,
                                    2.05) == "tangent"
        assert classify_bifurcation("horizontal", 2.9, 2.4) is None
        assert classify_bifurcation("vertical", -1.9, -2.2,
                                    target=-2.0) == "period_doubling"
        assert classify_bifurcation("horizontal", -1.8, -2.4,
                                    target=-2.0) == "period_doubling"
        assert classify_bifurcation("vertical", 1.5,
                                    1.9) is None
        with pytest.raises(StabilityError):
            classify_bifurcation("diagonal", 1.9, 2.1)
        with pytest.raises(StabilityError):
            classify_bifurcation("vertical", 1.9, 2.1, target=0.0)

    def test_scan_finds_ordering(self):
        samples = [(0.0, 9.0, 3.0), (1.0, 9.0, 2.5), (2.0, 9.0, 1.5),
                   (3.0, 9.0, -1.5), (4.0, 9.0, -2.5), (5.0, 9.0, -3.0)]
        events = bifurcation_scan(samples)
        assert [e.kind for e in events] == ["pitchfork", "period_doubling"]
        assert events[0].param_before == 1.0
        assert events[1].param_after == 4.0
        assert isinstance(events[0], BifurcationEvent)
        assert bifurcation_scan(samples, index="horizontal") == ()

    def test_scan_rejects_bad_samples(self):
        with pytest.raises(StabilityError):
            bifurcation_scan([(1.0, 2.0)])
        with pytest.raises(StabilityError):
            bifurcation_scan([(1.0, 2.0, 3.0, 4.0)])
        with pytest.raises(StabilityError):
            bifurcation_scan([], index="sideways")

    def test_neimark_sacker_scan(self):
        def eig(theta, r):
            return ((1.0, 0.0), (1.0, 0.0), (r * math.cos(theta),
                                             r * math.sin(theta)),
                    (r * math.cos(theta), -r * math.sin(theta)), (2.0,
                                                                  0.0),
                    (0.5, 0.0))
        samples = [(0.0, eig(0.5, 0.5)), (1.0, eig(0.9, 0.9))]
        # both inside the unit circle: no modulus crossing, no event
        assert neimark_sacker_scan(samples) == ()
        events = neimark_sacker_scan(samples + [(2.0, eig(1.1, 1.02))])
        assert len(events) == 1
        assert events[0].kind == "neimark_sacker"
        assert events[0].param_after == 2.0

    def test_refine_bracket_required(self):
        with pytest.raises(StabilityError):
            refine_bifurcation(lambda p: p, -1.0, 1.0, target=5.0)

    def test_refine_converges_on_linear_function(self):
        root = refine_bifurcation(lambda p: 3.0 * p - 1.0, 0.0, 1.0,
                                  target=0.0, tol=1.0e-12)
        assert abs(3.0 * root - 1.0) <= 1.0e-12

    def test_constants(self):
        assert set(BIFURCATION_TYPES) == {"pitchfork", "period_doubling",
                                          "tangent", "neimark_sacker"}
        assert tuple(INDEX_KINDS) == ("horizontal", "vertical")


class TestInvariantManifolds:
    @pytest.fixture(scope="class")
    def legs(self):
        return invariant_manifolds(MODEL, SEED_STATE, SEED_PERIOD, INTEG,
                                   epsilon=1.0e-6,
                                   duration_tu=2.0 * SEED_PERIOD)

    def test_jacobi_preservation(self, legs):
        assert len(legs) == 2
        for leg in legs:
            assert leg.max_jacobi_drift < 1.0e-11
            assert leg.max_jacobi_deviation < 2.0e-11
            assert leg.parent_jacobi == pytest.approx(
                jacobi_constant(SEED_STATE, MU), rel=1.0e-14)

    def test_directions_and_times(self, legs):
        unstable = [g for g in legs if g.direction == "unstable"]
        stable = [g for g in legs if g.direction == "stable"]
        assert len(unstable) == len(stable) == 1
        assert unstable[0].times_tu[0] == pytest.approx(0.0)
        assert unstable[0].times_tu[-1] > 0.0
        assert stable[0].times_tu[-1] == pytest.approx(0.0)
        assert stable[0].times_tu[0] < 0.0
        assert unstable[0].multiplier > 1.0
        assert 0.0 < stable[0].multiplier < 1.0
        assert unstable[0].multiplier * stable[0].multiplier == \
            pytest.approx(1.0, rel=1.0e-9)

    def test_legs_depart_from_orbit(self, legs):
        for leg in legs:
            first, last = leg.states[0], leg.states[-1]
            dist = math.dist(first, last)
            assert dist > 10.0 * leg.epsilon

    def test_document_roundtrip_is_json_clean(self, legs):
        doc = legs[0].to_document()
        assert doc["kind"] == "invariant_manifold"
        assert len(doc["states"]) == len(doc["times_tu"])

    def test_validation(self):
        with pytest.raises(StabilityError):
            invariant_manifolds(MODEL, SEED_STATE, SEED_PERIOD, INTEG,
                                epsilon=0.0)
        with pytest.raises(StabilityError):
            invariant_manifolds(MODEL, SEED_STATE, SEED_PERIOD, INTEG,
                                directions=("sideways",))


class TestPropagateBack:
    def test_backward_arc_roundtrips_forward(self):
        times, states = propagate_back(MODEL, INTEG, SEED_STATE, 0.5)
        assert times[0] == pytest.approx(-0.5)
        assert times[-1] == pytest.approx(0.0)
        traj = INTEG.propagate(MODEL, states[0], times[0], times[-1])
        assert math.dist(traj.states[-1], SEED_STATE) < 1.0e-10

    def test_duration_validation(self):
        with pytest.raises(StabilityError):
            propagate_back(MODEL, INTEG, SEED_STATE, 0.0)

    def test_guard_refuses_start_inside(self):
        tight = CR3BPModel(SYSTEM, singularity_guard_du=0.2)
        guard_integ = CR3BPIntegrator(rtol=1.0e-13, atol=1.0e-14, nodes=0)
        near_p2 = (0.95, 0.0, 0.0, 0.0, 0.001, 0.0)
        with pytest.raises(SingularityGuardTrip):
            propagate_back(tight, guard_integ, near_p2, 0.1)
