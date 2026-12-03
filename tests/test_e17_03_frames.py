"""E17-03: exact rotating / inertial frame transformations, fail-closed.

The acceptance criteria this file is written against are the numerical
ones in the task: forward/inverse round-trips below ``1e-14`` across
arbitrary epochs and mass ratios; propagating one initial condition in
the rotating and the inertial CR3BP equations and agreeing after
transformation within the integration tolerance; and frame mismatches
refused at runtime through the typed contracts. The inertial-side
propagations here are deliberately *independent* of the module under
test (own right-hand sides built from Newtonian gravity and the
transport theorem), so agreement is evidence, not a tautology.

Two things worth knowing before reading the assertions:

* ``1e-14`` is the round-trip budget for canonical (DU/VU) states; the
  physical-payload (km, km/s) payload equivalence is asserted as a
  *relative* bound, because absolute nanometres at 1e8 km is a
  float64 artefact, not a transformation error.
* The rotating flow is symplectic only in the twisted form ``S`` (the
  E17-02 finding); the inertial flow is symplectic in the canonical
  ``J0``, which is exactly what the STM test below shows on the same
  arc -- a transformation bug would break one or the other.
"""
from __future__ import annotations

import math

import pytest

from orbitopt.astro.frames import (
    FRAME_BARYCENTRIC_INERTIAL,
    FRAME_KINDS,
    FRAME_PRIMARY_INERTIAL,
    FRAME_PRIMARY_SYNODIC,
    FRAME_SYNODIC,
    Frame,
    FrameCov,
    FrameMismatchError,
    FrameState,
    FrameStm,
    compose_stm,
    frame_equations_of_motion,
    rotation_angle,
    rotation_matrix,
    state_difference,
    transform_acceleration,
    transform_cov,
    transform_state,
    transform_stm,
)
from orbitopt.astro.cr3bp import CR3BPIntegrator, CR3BPModel, eom_jacobian
from orbitopt.astro.multibody import (
    MultiBodyContractError,
    MultiBodySystem,
    Primary,
    system_from_preset,
)
from orbitopt.data_provenance import DataSource

EARTH_MOON = system_from_preset("earth-moon")
SUN_EARTH = system_from_preset("sun-earth")

_CIT1 = DataSource(item="gm_km3_s2[primary_1]", provenance="illustrative",
                   source="synthetic E17-03 test system", accuracy="exact by construction")
_CIT2 = DataSource(item="gm_km3_s2[primary_2]", provenance="illustrative",
                   source="synthetic E17-03 test system", accuracy="exact by construction")
_CITD = DataSource(item="distance_km", provenance="illustrative",
                   source="synthetic E17-03 test system", accuracy="exact by construction")


def _synthetic(system_id: str, gm1: float, gm2: float, dist_km: float) -> MultiBodySystem:
    return MultiBodySystem(system_id=system_id,
                           primary_1=Primary(name="P1", gm_km3_s2=gm1),
                           primary_2=Primary(name="P2", gm_km3_s2=gm2),
                           distance_km=dist_km,
                           value_citations=(_CIT1, _CIT2, _CITD))


# Three mass ratios the presets do not cover: equal masses, an extreme
# ratio, and a heavy pair that also exercises a very different DU/TU.
EQUAL_MASS = _synthetic("e1703-equal", 500.0, 500.0, 100000.0)          # mu = 0.5
EXTREME = _synthetic("e1703-extreme", 999.999, 0.001, 100000.0)         # mu = 1e-6
HEAVY = _synthetic("e1703-heavy", 4.0e11, 2.0e10, 5.0e8)                # mu ~ 0.0476

SYSTEMS = (EARTH_MOON, SUN_EARTH, EQUAL_MASS, EXTREME, HEAVY)

FRAME_PAIRS = [
    Frame.synodic(), Frame.barycentric_inertial(),
    Frame.primary_synodic(1), Frame.primary_synodic(2),
    Frame.primary_inertial(1), Frame.primary_inertial(2),
]

EPOCHS = (0.0, 0.7, 12.3, 123.45, -40.0, 1234.5)

LIBRATION_STATE = (1.18, 0.0, 0.05, 0.0, 0.35, 0.0)


def _states(seed: int, n: int = 4):
    import random
    rnd = random.Random(seed)
    return [tuple(rnd.uniform(-1.4, 1.4) for _ in range(6)) for _ in range(n)]


def _psd6(seed: int):
    """A symmetric positive-definite 6x6 covariance, as rows of rows."""
    import random
    rnd = random.Random(seed)
    a = [[rnd.uniform(-1, 1) for _ in range(6)] for _ in range(6)]
    p = [[sum(a[i][k] * a[j][k] for k in range(6)) for j in range(6)] for i in range(6)]
    for i in range(6):
        p[i][i] += 1.0
    return tuple(tuple(row) for row in p)


# ---------------------------------------------------------------------------
# frame contracts: construction, validation, fail-closed operations
# ---------------------------------------------------------------------------


def test_frame_kinds_validate_pairings():
    assert Frame(FRAME_SYNODIC).rotating
    assert Frame(FRAME_SYNODIC).barycentric
    assert Frame(FRAME_BARYCENTRIC_INERTIAL).rotating is False
    f = Frame.primary_inertial(2)
    assert f.primary == 2 and f.kind == FRAME_PRIMARY_INERTIAL and not f.barycentric
    assert "PRIMARY_INERTIAL" in str(f)
    for bad in ("CR3BP_BOOSTED", "", None, 1):
        with pytest.raises(MultiBodyContractError):
            Frame(bad)
    with pytest.raises(MultiBodyContractError):
        Frame(FRAME_SYNODIC, primary=1)
    with pytest.raises(MultiBodyContractError):
        Frame(FRAME_PRIMARY_SYNODIC)
    with pytest.raises(MultiBodyContractError):
        Frame(FRAME_PRIMARY_INERTIAL, primary=3)


def test_frame_offsets_and_tags_cover_all_kinds():
    assert set(FRAME_KINDS) == {str(f).split("(")[0] for f in FRAME_PAIRS}
    mu = 0.3
    assert Frame.synodic().offset(mu) == (0.0, 0.0, 0.0)
    assert Frame.barycentric_inertial().offset(mu) == (0.0, 0.0, 0.0)
    assert Frame.primary_synodic(1).offset(mu) == (-mu, 0.0, 0.0)
    assert Frame.primary_inertial(2).offset(mu) == (1.0 - mu, 0.0, 0.0)


def test_frame_state_rejects_bad_payloads():
    st = {"frame": Frame.synodic(), "system": EARTH_MOON}
    with pytest.raises(MultiBodyContractError):
        FrameState(**st, state=(1.0, 2.0, 3.0), t_tu=0.0)
    with pytest.raises(MultiBodyContractError):
        FrameState(**st, state=(1.0, 2.0, 3.0, float("nan"), 0.0, 0.0), t_tu=0.0)
    with pytest.raises(MultiBodyContractError):
        FrameState(**st, state=(1.0, 2.0, 3.0, 0.0, 0.0, 0.0), t_tu=float("inf"))
    with pytest.raises(MultiBodyContractError):
        FrameState(**st, state=(1.0, 2.0, 3.0, 0.0, 0.0, 0.0), t_tu=0.0,
                   representation="spherical")
    with pytest.raises(MultiBodyContractError):
        FrameState(frame="CR3BP_SYNODIC", system=EARTH_MOON,
                   state=(1.0, 2.0, 3.0, 0.0, 0.0, 0.0), t_tu=0.0)
    with pytest.raises(MultiBodyContractError):
        FrameState(frame=Frame.synodic(), system="earth-moon",
                   state=(1.0, 2.0, 3.0, 0.0, 0.0, 0.0), t_tu=0.0)


def test_rotation_basics():
    assert rotation_angle(3.25) == 3.25
    for th in (0.0, 1.25, -4.5, 2.0 * math.pi):
        r = rotation_matrix(th)
        i3 = _m3(r, _m3T(r))
        assert max(abs(i3[i][j] - (1.0 if i == j else 0.0))
                   for i in range(3) for j in range(3)) < 1e-12
        assert abs(r[0][0] * r[1][1] - r[0][1] * r[1][0] - 1.0) < 1e-12
        assert r[2][2] == 1.0


def test_same_frame_transform_is_identity():
    s6 = (0.9, 0.1, -0.2, 0.05, 0.4, -0.1)
    for f in FRAME_PAIRS:
        st = FrameState(f, EARTH_MOON, s6, 3.3)
        assert st.transform(f) is st


def test_state_difference_requires_matching_contracts():
    s6 = (0.9, 0.1, -0.2, 0.05, 0.4, -0.1)
    t = (1.0, 0.5, 0.25, -0.05, -0.4, 0.1)
    a = FrameState(Frame.synodic(), EARTH_MOON, s6, 2.0)
    b = FrameState(Frame.synodic(), EARTH_MOON, t, 2.0)
    d = state_difference(a, b)
    assert all(abs(d[i] - (s6[i] - t[i])) < 1e-15 for i in range(6))
    with pytest.raises(FrameMismatchError):
        state_difference(a, b.transform(Frame.barycentric_inertial()))
    with pytest.raises(FrameMismatchError):
        state_difference(a, FrameState(Frame.synodic(), SUN_EARTH, t, 2.0))
    with pytest.raises(MultiBodyContractError):
        state_difference(a, FrameState(Frame.synodic(), EARTH_MOON, t, 2.0 + 1e-3))
    pa = FrameState(Frame.primary_synodic(1), EARTH_MOON,
                    tuple(c * EARTH_MOON.du_km for c in s6[:3])
                    + tuple(c * EARTH_MOON.vu_km_s for c in s6[3:]), 2.0,
                    representation="physical_cartesian")
    pb = FrameState(pa.frame, pa.system,
                    tuple(c * pa.system.du_km for c in t[:3])
                    + tuple(c * pa.system.vu_km_s for c in t[3:]), 2.0,
                    "physical_cartesian")
    da = state_difference(pa, pb)
    assert all(abs(da[i] - (s6[i] - t[i])) / max(abs(s6[i] - t[i]), 1e-3) < 1e-12
               for i in range(6))


def test_transform_rejects_non_frame_target():
    st = FrameState(Frame.synodic(), EARTH_MOON, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0)
    with pytest.raises(MultiBodyContractError):
        st.transform("CR3BP_SYNODIC")


# ---------------------------------------------------------------------------
# AC 1: round-trips below 1e-14 across epochs, mu and frame pairs
# ---------------------------------------------------------------------------


def test_state_round_trips_below_1e_14():
    worst = 0.0
    for si, system in enumerate(SYSTEMS):
        for ei, t in enumerate(EPOCHS):
            for fi, s6 in enumerate(_states(1000 * si + ei, 2)):
                for f in FRAME_PAIRS:
                    for g in FRAME_PAIRS:
                        back = FrameState(f, system, s6, t).transform(g).transform(f)
                        assert back.frame == f
                        worst = max(worst, max(abs(back.state[i] - s6[i])
                                              for i in range(6)))
    assert worst < 1.0e-14


def test_transform_consistent_across_frame_chain():
    # direct == chained through the barycentric inertial frame, all pairs.
    worst = 0.0
    for si, system in enumerate(SYSTEMS[:3]):
        for ei, t in enumerate(EPOCHS[:4]):
            s6 = _states(77 + si + ei, 1)[0]
            for f in FRAME_PAIRS:
                st = FrameState(f, system, s6, t)
                mid = st.transform(Frame.barycentric_inertial())
                for g in FRAME_PAIRS:
                    direct = st.transform(g)
                    chain = mid.transform(g)
                    worst = max(worst, max(abs(direct.state[i] - chain.state[i])
                                          for i in range(6)))
    assert worst < 1.0e-12


def test_rotation_periodicity_of_transform():
    # theta = t_tu, so a transform at t and t + 2*pi agree to float round-off.
    s6 = (0.9, 0.1, -0.2, 0.05, 0.4, -0.1)
    for f in FRAME_PAIRS:
        a = FrameState(f, EARTH_MOON, s6, 0.0).transform(Frame.barycentric_inertial())
        b = FrameState(f, EARTH_MOON, s6, 2.0 * math.pi) \
            .transform(Frame.barycentric_inertial())
        assert max(abs(a.state[i] - b.state[i]) for i in range(6)) < 1.0e-13


def test_physical_payload_matches_canonical_transform():
    for system in (EARTH_MOON, HEAVY):
        du, vu = system.du_km, system.vu_km_s
        s6 = (0.9, 0.1, -0.2, 0.05, 0.4, -0.1)
        phys = (s6[0] * du, s6[1] * du, s6[2] * du,
                s6[3] * vu, s6[4] * vu, s6[5] * vu)
        for f in FRAME_PAIRS:
            for g in FRAME_PAIRS:
                if f == g:
                    continue
                cp = FrameState(f, system, s6, 5.5).transform(g)
                pp = FrameState(f, system, phys, 5.5, "physical_cartesian").transform(g)
                assert pp.representation == "physical_cartesian"
                assert pp.frame == g
                scale = (du, du, du, vu, vu, vu)
                worst = max(abs(pp.state[i] - cp.state[i] * scale[i])
                            / (abs(cp.state[i] * scale[i]) + 1e-9) for i in range(6))
                assert worst < 1.0e-12, (f, g, worst)


def test_acceleration_round_trips_and_mismatch_fails():
    for system in (EARTH_MOON, EQUAL_MASS):
        a3 = (-0.31, 0.02, 0.11)
        for t in (0.0, 2.7, 60.0):
            for f in FRAME_PAIRS:
                st = FrameState(f, system, (0.9, 0.1, -0.2, 0.05, 0.4, -0.1), t)
                for g in FRAME_PAIRS:
                    back = transform_acceleration(
                        st.transform(g), transform_acceleration(st, a3, g), f)
                    assert max(abs(back[i] - a3[i]) for i in range(3)) < 1.0e-13
    with pytest.raises(MultiBodyContractError):
        transform_acceleration(FrameState(Frame.synodic(), EARTH_MOON,
                                          (1.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0),
                               (1.0, 0.0, 0.0), "PRIMARY_SYNODIC")


# ---------------------------------------------------------------------------
# equations of motion: reduction, transport and frame agreement
# ---------------------------------------------------------------------------


def test_synodic_eom_reduces_to_contract_model():
    from orbitopt.astro.cr3bp import equations_of_motion
    for system in SYSTEMS:
        for s6 in _states(9, 3):
            d = frame_equations_of_motion(FrameState(Frame.synodic(), system, s6, 1.1))
            c = equations_of_motion(s6, system.mu)
            assert d[:3] == s6[3:]
            assert max(abs(d[3 + i] - c[3 + i]) for i in range(3)) < 1.0e-14


def _rot3(theta: float):
    c, s = math.cos(theta), math.sin(theta)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def _w3():
    return ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def _spin_corr6():
    """Jdot J^-1 for J = [[R,0],[RW,R]]: diag(Omega, Omega) with Omega the
    inertial skew of the unit spin rate."""
    z = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return _assembled(_w3(), z, z, _w3())


def _m3(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
                 for i in range(3))


def _m3T(a):
    return tuple(tuple(a[j][i] for j in range(3)) for i in range(3))


def _mv3(a, v):
    return tuple(sum(a[i][k] * v[k] for k in range(3)) for i in range(3))


def _bary_inertial_rhs(mu: float):
    """Newtonian two-body-pair gravity evaluated in inertial axes --
    written from the physics, independent of orbitopt.astro.frames."""
    def rhs(t, y):
        c, s = math.cos(t), math.sin(t)
        r = (y[0], y[1], y[2])
        q = (c * r[0] + s * r[1], -s * r[0] + c * r[1], r[2])  # R^T r
        d1x, d2x = q[0] + mu, q[0] - 1.0 + mu
        q1 = (d1x * d1x + q[1] * q[1] + q[2] * q[2]) ** 1.5
        q2 = (d2x * d2x + q[1] * q[1] + q[2] * q[2]) ** 1.5
        gq = (-(1.0 - mu) * d1x / q1 - mu * d2x / q2,
              -(1.0 - mu) * q[1] / q1 - mu * q[1] / q2,
              -(1.0 - mu) * q[2] / q1 - mu * q[2] / q2)
        return (y[3], y[4], y[5],
                c * gq[0] - s * gq[1], s * gq[0] + c * gq[1], gq[2])
    return rhs


def test_frame_eom_agrees_with_acceleration_transport():
    # The acceleration a trajectory experiences is one physical vector: the
    # EOM evaluated in any frame must equal the transport theorem applied to
    # the EOM evaluated in another.
    for system in SYSTEMS[:3]:
        for t in (0.0, 0.7, 12.3, 123.45):
            s6 = _states(int(t * 1000) % 99991, 1)[0]
            base = FrameState(Frame.synodic(), system, s6, t)
            a_rot = frame_equations_of_motion(base)[3:]
            for f in FRAME_PAIRS:
                st = base.transform(f)
                a_here = frame_equations_of_motion(st)[3:]
                a_there = transform_acceleration(base, a_rot, f)
                assert max(abs(a_here[i] - a_there[i]) for i in range(3)) < 1.0e-12


def test_inertial_eom_against_independent_gravity():
    # frames' inertial EOM vs a from-physics RHS (test-local, no frames import).
    for system in SYSTEMS:
        mu = system.mu
        rhs = _bary_inertial_rhs(mu)
        for t in (0.0, 1.9, 88.25):
            s6 = _states(42 + int(t * 7) % 1000, 1)[0]
            d = frame_equations_of_motion(FrameState(Frame.barycentric_inertial(),
                                                     system, s6, t))
            ref = rhs(t, s6)
            assert max(abs(d[i] - ref[i]) for i in range(6)) < 1.0e-12


def test_physical_eom_scaling():
    system = HEAVY
    s6 = (0.9, 0.1, -0.2, 0.05, 0.4, -0.1)
    du, vu, tu = system.du_km, system.vu_km_s, system.tu_s
    phys = (s6[0] * du, s6[1] * du, s6[2] * du,
            s6[3] * vu, s6[4] * vu, s6[5] * vu)
    for f in FRAME_PAIRS:
        dc = frame_equations_of_motion(FrameState(f, system, s6, 2.0))
        dp = frame_equations_of_motion(FrameState(f, system, phys, 2.0,
                                                  "physical_cartesian"))
        scale = (du / tu, du / tu, du / tu, vu / tu, vu / tu, vu / tu)
        worst = max(abs(dp[i] - dc[i] * scale[i]) / (abs(dc[i] * scale[i]) + 1e-9)
                    for i in range(6))
        assert worst < 1.0e-12


# ---------------------------------------------------------------------------
# AC 2: rotating vs inertial propagation of one initial condition
# ---------------------------------------------------------------------------


def test_propagation_agreement_rotating_vs_inertial():
    from scipy.integrate import solve_ivp
    integrator = CR3BPIntegrator(rtol=1.0e-12, atol=1.0e-14)
    model = CR3BPModel(EARTH_MOON)
    mu = EARTH_MOON.mu
    t_end = 10.0
    traj = integrator.propagate(model, LIBRATION_STATE, 0.0, t_end)
    rot_final = traj.states[-1]
    # inertial propagation: test-local RHS, same tolerances, same DOP853.
    sol = solve_ivp(_bary_inertial_rhs(mu), (0.0, t_end),
                    transform_state(FrameState(Frame.synodic(), EARTH_MOON,
                                               LIBRATION_STATE, 0.0),
                                    Frame.barycentric_inertial()).state,
                    method="DOP853", rtol=1.0e-12, atol=1.0e-14, t_eval=[t_end])
    assert sol.success and sol.t[-1] == t_end
    inert_final = tuple(float(v) for v in sol.y[:6, 0])
    rot_final_inertial = transform_state(
        FrameState(Frame.synodic(), EARTH_MOON, rot_final, t_end),
        Frame.barycentric_inertial()).state
    err = max(abs(rot_final_inertial[i] - inert_final[i]) for i in range(6))
    assert err < 1.0e-7, err  # two independent DOP853 runs at 1e-12


def _frame_rhs(frame: Frame, system: MultiBodySystem):
    def rhs(t, y):
        return frame_equations_of_motion(
            FrameState(frame, system, tuple(y[:6]), t, "canonical_cartesian"))
    return rhs


def test_propagation_agreement_in_primary_frames():
    from scipy.integrate import solve_ivp
    t_end = 10.0
    for f in (Frame.primary_synodic(1), Frame.primary_synodic(2),
              Frame.primary_inertial(1)):
        st0 = FrameState(Frame.synodic(), EARTH_MOON, LIBRATION_STATE,
                         0.0).transform(f)
        sol = solve_ivp(_frame_rhs(f, EARTH_MOON), (0.0, t_end), st0.state,
                        method="DOP853", rtol=1.0e-12, atol=1.0e-14, t_eval=[t_end])
        assert sol.success and sol.t[-1] == t_end
        back = transform_state(FrameState(f, EARTH_MOON,
                                          tuple(float(v) for v in sol.y[:6, 0]),
                                          t_end), Frame.synodic()).state
        ref = CR3BPIntegrator(rtol=1.0e-12, atol=1.0e-14).propagate(
            CR3BPModel(EARTH_MOON), LIBRATION_STATE, 0.0, t_end).states[-1]
        err = max(abs(back[i] - ref[i]) for i in range(6))
        assert err < 1.0e-7, (f, err)


# ---------------------------------------------------------------------------
# AC 2/3 support: STM transformation, covariance, composition
# ---------------------------------------------------------------------------


def _m6(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(6)) for j in range(6))
                 for i in range(6))


def _m6T(a):
    return tuple(tuple(a[j][i] for j in range(6)) for i in range(6))


def _assembled(a, b, c, d):
    """[[a b],[c d]] as a 6x6 (a..d 3x3)."""
    return tuple(tuple(a[i][j] for j in range(3)) + tuple(b[i][j] for j in range(3))
                 for i in range(3)) + \
           tuple(tuple(c[i][j] for j in range(3)) + tuple(d[i][j] for j in range(3))
                 for i in range(3))


def _det6(m):
    m = [list(row) for row in m]
    det = 1.0
    for col in range(6):
        piv = max(range(col, 6), key=lambda r: abs(m[r][col]))
        if m[piv][col] == 0.0:
            return 0.0
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
            det = -det
        det *= m[col][col]
        inv = 1.0 / m[col][col]
        for r in range(col + 1, 6):
            f = m[r][col] * inv
            if f:
                for cc in range(col, 6):
                    m[r][cc] -= f * m[col][cc]
    return det


def _jrot2inert(theta: float):
    R = _rot3(theta)
    return _assembled(R, ((0., 0., 0.), (0., 0., 0.), (0., 0., 0.)),
                      _m3(R, _w3()), R)


def _inert2rot(theta: float):
    Rt = _rot3(theta)
    Rt = _m3T(Rt)
    neg = _m3(_w3(), Rt)
    return _assembled(Rt, ((0., 0., 0.), (0., 0., 0.), (0., 0., 0.)),
                      tuple(tuple(-v for v in row) for row in neg), Rt)


def test_inertial_variational_propagation_matches_transformed_stm():
    from scipy.integrate import solve_ivp
    mu = EARTH_MOON.mu
    t_end = 5.0
    vt = CR3BPIntegrator(rtol=1.0e-12, atol=1.0e-14).propagate_variational(
        CR3BPModel(EARTH_MOON), LIBRATION_STATE, 0.0, t_end)
    phi_syn = tuple(tuple(vt.stms[-1][6 * i:6 * i + 6]) for i in range(6))
    st0 = transform_state(FrameState(Frame.synodic(), EARTH_MOON, LIBRATION_STATE, 0.0),
                          Frame.barycentric_inertial()).state
    phi0 = tuple(tuple(1.0 if i == j else 0.0 for j in range(6)) for i in range(6))

    def rhs(t, y):
        s = tuple(y[:6])
        phi = tuple(tuple(y[6 + 6 * i:6 + 6 * (i + 1)]) for i in range(6))
        rts = _m3T(_rot3(t))
        a_syn = eom_jacobian(_mv3(rts, s[:3]) + _mv3(rts, s[3:]), mu)
        j = _jrot2inert(t)
        jin = _inert2rot(t)
        base = _m6(_m6(j, a_syn), jin)
        corr = _spin_corr6()
        a_in = tuple(tuple(base[i][j] + corr[i][j] for j in range(6))
                     for i in range(6))
        dphi = _m6(a_in, phi)
        base = _bary_inertial_rhs(mu)(t, s)
        return base + tuple(v for row in dphi for v in row)

    y0 = st0 + tuple(v for row in phi0 for v in row)
    sol = solve_ivp(rhs, (0.0, t_end), y0, method="DOP853",
                    rtol=1.0e-12, atol=1.0e-14, t_eval=[t_end])
    assert sol.success
    phi_in_ind = tuple(tuple(float(v) for v in sol.y[6 + 6 * i:6 + 6 * (i + 1), 0])
                       for i in range(6))
    phi_in_tr = transform_stm(FrameStm(phi_syn, Frame.synodic(), EARTH_MOON,
                                       0.0, t_end),
                              Frame.barycentric_inertial()).phi
    err = max(abs(phi_in_tr[i][j] - phi_in_ind[i][j]) for i in range(6) for j in range(6))
    assert err < 1.0e-6, err
    # The inertial flow is symplectic in the canonical J0 (the rotating flow
    # is symplectic only in the twisted S -- the E17-02 finding): a frame bug
    # would break exactly one of these two identities.
    j0 = _assembled(((0., 0., 0.), (0., 0., 0.), (0., 0., 0.)),
                    ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)),
                    ((-1., 0., 0.), (0., -1., 0.), (0., 0., -1.)),
                    ((0., 0., 0.), (0., 0., 0.), (0., 0., 0.)))
    d = _m6(_m6(_m6T(phi_in_ind), j0), phi_in_ind)
    defect = max(abs(d[i][j] - j0[i][j]) for i in range(6) for j in range(6))
    assert defect < 1.0e-6, defect
    assert abs(_det6(phi_in_ind) - 1.0) < 1.0e-6


def test_stm_same_frame_is_identity_transform_and_round_trips():
    for f in FRAME_PAIRS:
        for g in FRAME_PAIRS:
            phi = tuple(tuple(0.25 * i + 0.1 * j + (1.0 if i == j else 0.0)
                              for j in range(6)) for i in range(6))
            s = FrameStm(phi, f, EARTH_MOON, 1.0, 4.0)
            assert s.transform(f) is s
            back = s.transform(g).transform(f)
            assert back.frame == f and back.t0_tu == 1.0 and back.t1_tu == 4.0
            err = max(abs(back.phi[i][j] - phi[i][j]) for i in range(6) for j in range(6))
            assert err < 1.0e-10, (f, g, err)


def test_stm_and_cov_reject_bad_contracts():
    phi = tuple(tuple(1.0 if i == j else 0.0 for j in range(6)) for i in range(6))
    with pytest.raises(MultiBodyContractError):
        FrameStm(phi, Frame.synodic(), EARTH_MOON, 4.0, 1.0)   # t1 < t0
    with pytest.raises(MultiBodyContractError):
        FrameStm(phi[:5], Frame.synodic(), EARTH_MOON, 0.0, 1.0)
    with pytest.raises(MultiBodyContractError):
        FrameStm(phi, "CR3BP_SYNODIC", EARTH_MOON, 0.0, 1.0)
    p = _psd6(3)
    with pytest.raises(MultiBodyContractError):
        transform_cov(FrameCov(p, Frame.synodic(), EARTH_MOON, 1.0), "inertial")
    p_asym = tuple(tuple(p[i][j] + (0.01 if (i, j) == (0, 1) else 0.0)
                        for j in range(6)) for i in range(6))
    with pytest.raises(MultiBodyContractError):
        transform_cov(FrameCov(p_asym, Frame.synodic(), EARTH_MOON, 1.0),
                      Frame.barycentric_inertial())


def test_cov_transform_matches_explicit_jacobian():
    for si, system in enumerate(SYSTEMS[:3]):
        p = _psd6(si)
        for t in (0.0, 3.7):
            cov = FrameCov(p, Frame.synodic(), system, t)
            r = transform_cov(cov, Frame.barycentric_inertial())
            j = _jrot2inert(t)
            ref = _m6(_m6(j, p), _m6T(j))
            err = max(abs(r.cov[i][j_] - ref[i][j_])
                      for i in range(6) for j_ in range(6))
            scale = max(abs(v) for row in ref for v in row)
            assert err < 1.0e-11 * max(scale, 1.0)
            back = transform_cov(r, Frame.synodic())
            err2 = max(abs(back.cov[i][j_] - p[i][j_])
                       for i in range(6) for j_ in range(6))
            assert err2 < 1.0e-11 * max(abs(v) for row in p for v in row)


def test_compose_stm_matches_chain():
    vt1 = CR3BPIntegrator(rtol=1.0e-12, atol=1.0e-14).propagate_variational(
        CR3BPModel(EARTH_MOON), LIBRATION_STATE, 0.0, 5.0)
    s_mid = vt1.states[-1]
    vt2 = CR3BPIntegrator(rtol=1.0e-12, atol=1.0e-14).propagate_variational(
        CR3BPModel(EARTH_MOON), s_mid, 5.0, 10.0)
    vt = CR3BPIntegrator(rtol=1.0e-12, atol=1.0e-14).propagate_variational(
        CR3BPModel(EARTH_MOON), LIBRATION_STATE, 0.0, 10.0)
    rows = lambda tr: tuple(tuple(tr.stms[-1][6 * i:6 * i + 6]) for i in range(6))
    a = FrameStm(rows(vt1), Frame.synodic(), EARTH_MOON, 0.0, 5.0)
    b = FrameStm(rows(vt2), Frame.synodic(), EARTH_MOON, 5.0, 10.0)
    c = compose_stm(a, b)
    assert c.t0_tu == 0.0 and c.t1_tu == 10.0
    err = max(abs(c.phi[i][j] - rows(vt)[i][j]) for i in range(6) for j in range(6))
    assert err < 1.0e-8, err
    a1 = compose_stm(a, FrameStm(rows(vt2), b.frame, b.system, 5.0 + 1e-13, 10.0))
    assert abs(a1.t1_tu - 10.0) < 1e-12
    with pytest.raises(MultiBodyContractError):
        compose_stm(a, FrameStm(rows(vt2), b.frame, b.system, 5.01, 10.0))
    with pytest.raises(FrameMismatchError):
        compose_stm(a, FrameStm(rows(vt2), Frame.barycentric_inertial(),
                                b.system, 5.0, 10.0))
    with pytest.raises(FrameMismatchError):
        compose_stm(a, FrameStm(rows(vt2), b.frame, SUN_EARTH, 5.0, 10.0))


