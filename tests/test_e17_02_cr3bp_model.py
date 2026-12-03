"""E17-02: the CR3BP mathematical model, variational equations and propagation.

The acceptance criteria this file is written against are the numerical ones in
the task: analytic derivatives against finite differences *and* complex steps
to ``1e-12``, a state-transition matrix that keeps the symplectic identity and
``det = 1`` over a multi-revolution arc, and Jacobi drift inside ``1e-12``.
Everything else here is the contract's own discipline: the module must speak
:class:`orbitopt.astro.multibody.MultiBodyModel`, every diagnostic that reaches a
document must be recomputable from the states, and refusals must be explicit.

Two numbers worth knowing before reading the assertions:

* ``1e-12`` is reachable for second derivatives by complex step (exact to the
  last bit) and by a five-point stencil away from the primaries, but not by
  central differences close to one: there the round-off floor is set by
  ``eps / r**5``. Both checks are here, each in the regime where it is valid.
* ``Phi^T S Phi - S`` measures a relative error absolutely, so it grows like
  ``norm(Phi, inf)**2``. Every periodic orbit near a collinear libration point
  is unstable, so a long arc there has an enormous ``norm(Phi)`` (above 1e15
  over a ten-period arc started on the L2 Lyapunov orbit) and the absolute
  defect grows with it. The absolute identity is therefore asserted on the
  three-revolution arc where ``norm(Phi)`` is ~30, and the scaled identity on
  the ten-period arc, where it sits at 1e-17. That arc is a flow arc, not ten
  revolutions of the orbit: the seed's instability takes the trajectory off
  the orbit after about four periods (gap 5e-3 at 4T, order 1 from 5T on),
  which the test asserts rather than hides.
"""
from __future__ import annotations

import json
import math

import pytest

import orbitopt.astro.cr3bp as cr3bp
from orbitopt.astro.cr3bp import (
    DEFAULT_RTOL,
    DEFAULT_SINGULARITY_GUARD_DU,
    EVENT_NAMES,
    INTEGRATION_METHODS,
    VARIATIONAL_DIM,
    CR3BPIntegrator,
    CR3BPModel,
    CR3BPModelError,
    EventRecord,
    SingularityGuardTrip,
    VariationalTrajectory,
    eom_jacobian,
    equations_of_motion,
    event_function,
    jacobi_constant,
    jacobi_drift,
    primary_apse_rate,
    pseudo_potential,
    pseudo_potential_gradient,
    pseudo_potential_hessian,
    stm_determinant,
    symplectic_defect,
    symplectic_form,
    variational_rhs,
)
from orbitopt.astro.multibody import (
    IntegratedTrajectory,
    MultiBodyContractError,
    MultiBodyIntegrator,
    MultiBodyModel,
    Provenance,
    cr3bp_equations_of_motion,
    cr3bp_jacobi_constant,
    cr3bp_pseudo_potential,
    cr3bp_pseudo_potential_gradient,
    document_to_json_text,
    system_from_preset,
    trajectory_from_document,
)

EARTH_MOON = system_from_preset("earth-moon")
MODEL = CR3BPModel(EARTH_MOON)
MU = MODEL.mu

# About three libration revolutions of a bounded off-plane arc: the arc the
# absolute symplectic, unimodular and Jacobi bounds are asserted on. Closest
# approach 0.198 DU, so the guard never comes near firing.
LIBRATION_STATE = (1.18, 0.0, 0.05, 0.0, 0.35, 0.0)
LIBRATION_TU = 10.0

# A planar Lyapunov orbit about L2, amplitude 1e-4 DU, converged with the
# standard free-period Newton corrector driven by this module's own STM (the
# general periodic-orbit machinery is E17-06; the constants are recorded here
# because a reference trajectory is what the multi-revolution criteria need).
# It closes to 5.1e-13 and conserves C_J to 8.9e-16 over one period.
LYAPUNOV_STATE = (1.155582160281891, 0.0, 0.0, 0.0, 0.000542318275776, 0.0)
LYAPUNOV_PERIOD_TU = 3.373258537923

FAR = (2.7, -1.1, 0.4)
MID = (1.6, 0.7, -0.9)
FD_STEP = 1.0e-3
FD_TOL = 1.0e-12
CS_STEP = 1.0e-20

# A tangential flyby of the smaller primary at 2e-3 DU: legal at the start, and
# inside the 1e-3 DU guard after 8.2e-5 TU -- the arc used for an in-flight trip.
FLYBY_GUARD_TRIP = (-MU + 2.0e-3, 0.0, 0.0, 0.0, 0.5, 0.0)
# The same flyby off the symmetry planes and receding in z, so that no event
# surface contains the initial state and the guard is the first thing to fire.
FLYBY_OUTSIDE_AT_ENTRY = (-MU + 2.0e-3, 1.0e-4, 1.0e-4, 0.0, 0.5, 0.3)
# The same geometry at 8e-4 DU: already inside the default guard, so it is
# refused before a step is taken.
FLYBY_INSIDE_DEFAULT_GUARD = (-MU + 8.0e-4, 0.0, 0.0, 0.0, 0.6, 0.0)


def _identity6():
    return tuple(1.0 if i == j else 0.0 for i in range(6) for j in range(6))


def _blocks(flat):
    return [tuple(flat[6 * i:6 * i + 6]) for i in range(6)]


def _rows(matrix):
    """A nested 6x6 (as returned by eom_jacobian / symplectic_form) as rows."""
    return [tuple(row) for row in matrix]


def _transpose(rows):
    return [list(col) for col in zip(*rows)]


def _mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
            for i in range(len(a))]


def _skew_hamiltonian_residual(a, form):
    at_s = _mul(_transpose(a), form)
    sa = _mul(form, a)
    return max(abs(at_s[i][j] + sa[i][j]) for i in range(6) for j in range(6))


def _shift(values, index, delta):
    out = list(values)
    out[index] += delta
    return tuple(out)


def _central_5(f, point, index, step):
    """Five-point central difference of ``f`` along ``index``, O(step**4)."""
    return (-f(_shift(point, index, 2 * step)) + 8 * f(_shift(point, index, step))
            - 8 * f(_shift(point, index, -step)) + f(_shift(point, index, -2 * step))) \
        / (12 * step)


def _potential_at(coords):
    return pseudo_potential(coords[0], coords[1], coords[2], MU)


def _grad_at(coords):
    return pseudo_potential_gradient(coords[0], coords[1], coords[2], MU)


def _hessian_fd(coords, step=FD_STEP):
    rows = []
    for i in range(3):
        a = _grad_at(_shift(coords, i, 2 * step))
        b = _grad_at(_shift(coords, i, step))
        c = _grad_at(_shift(coords, i, -step))
        d = _grad_at(_shift(coords, i, -2 * step))
        rows.append([(-a[k] + 8 * b[k] - 8 * c[k] + d[k]) / (12 * step) for k in range(3)])
    return rows


def _jac_fd(state, step=FD_STEP):
    columns = []
    for i in range(6):
        a = equations_of_motion(_shift(state, i, 2 * step), MU)
        b = equations_of_motion(_shift(state, i, step), MU)
        c = equations_of_motion(_shift(state, i, -step), MU)
        d = equations_of_motion(_shift(state, i, -2 * step), MU)
        columns.append([(-a[k] + 8 * b[k] - 8 * c[k] + d[k]) / (12 * step) for k in range(6)])
    return _transpose(columns)


def _complex_step_gradient(coords):
    """dOmega/dq_j from the imaginary part of the complex-capable potential."""
    out = []
    for j in range(3):
        q = _shift(coords, j, 1j * CS_STEP)
        out.append(pseudo_potential(q[0], q[1], q[2], MU).imag / CS_STEP)
    return out


def _complex_step_hessian(coords):
    """d2Omega/dx_i dx_j from the imaginary part of the gradient. The step is
    1e-20, so neither cancellation nor truncation enters at all."""
    cols = []
    for j in range(3):
        q = _shift(coords, j, 1j * CS_STEP)
        cols.append([g.imag / CS_STEP for g in pseudo_potential_gradient(q[0], q[1], q[2], MU)])
    return cols


# --------------------------------------------------------------------------- #
# the field, and the contract it is written against
# --------------------------------------------------------------------------- #


def test_field_agrees_with_the_contract_to_machine_precision():
    for coords in (FAR, MID, (0.5, 0.25, 0.1), (-1.4, 0.3, -0.2), (1.0, 0.0, 0.35)):
        x, y, z = coords
        assert _potential_at(coords) == pytest.approx(cr3bp_pseudo_potential(x, y, z, MU),
                                                      rel=1e-15, abs=1e-15)
        assert _grad_at(coords) == pytest.approx(
            cr3bp_pseudo_potential_gradient(x, y, z, MU), rel=1e-15, abs=1e-15)
    for state in (LIBRATION_STATE, LYAPUNOV_STATE, (0.9, -0.4, 0.2, 0.1, -0.5, 0.3)):
        assert equations_of_motion(state, MU) == pytest.approx(
            cr3bp_equations_of_motion(state, MU), rel=1e-15, abs=1e-15)
        assert jacobi_constant(state, MU) == pytest.approx(cr3bp_jacobi_constant(state, MU),
                                                          rel=1e-15, abs=1e-15)


def test_model_is_a_multibody_model_and_mu_is_the_systems():
    assert isinstance(MODEL, MultiBodyModel)
    assert isinstance(CR3BPIntegrator(), MultiBodyIntegrator)
    assert MODEL.mu == EARTH_MOON.mu
    assert MODEL.pseudo_potential(FAR) == _potential_at(FAR)
    assert MODEL.pseudo_potential_gradient(FAR) == _grad_at(FAR)
    assert MODEL.pseudo_potential_hessian(FAR) == pseudo_potential_hessian(*FAR, MU)
    assert MODEL.equations_of_motion(0.0, LIBRATION_STATE) \
        == equations_of_motion(LIBRATION_STATE, MU)
    assert MODEL.variational_equations(0.0, LIBRATION_STATE) \
        == tuple(v for row in eom_jacobian(LIBRATION_STATE, MU) for v in row)
    r1, r2 = MODEL.primary_distances(FAR)
    assert r1 == pytest.approx(math.hypot(FAR[0] + MU, FAR[1], FAR[2]), rel=1e-15)
    assert r2 == pytest.approx(math.hypot(FAR[0] - 1 + MU, FAR[1], FAR[2]), rel=1e-15)
    # the pseudo-potential is singular at a primary and says so, rather than
    # returning a large number
    with pytest.raises(ZeroDivisionError):
        pseudo_potential(-MU, 0.0, 0.0, MU)
    with pytest.raises(CR3BPModelError, match="guard"):
        CR3BPModel(EARTH_MOON, singularity_guard_du=-1.0)
    with pytest.raises(CR3BPModelError, match="MultiBodySystem"):
        CR3BPModel("earth-moon")


def test_hessian_is_symmetric_and_the_potential_is_harmonic_off_the_primaries():
    # d2/dx2 + d2/dy2 + d2/dz2 of 1/r vanishes, so the trace of the Hessian is
    # exactly 2: a one-line structural check that no term of the field is missing
    # and none is duplicated.
    for coords in (FAR, MID, (0.5, 0.25, 0.1), (1.0, 0.0, 0.35)):
        h = pseudo_potential_hessian(*coords, MU)
        assert sum(h[i][i] for i in range(3)) == pytest.approx(2.0, abs=1e-13)
        for i in range(3):
            for j in range(3):
                assert h[i][j] == pytest.approx(h[j][i], abs=1e-15 * (1 + abs(h[i][j])))


def test_derivatives_match_complex_step_to_1e_12():
    cs_grad = _complex_step_gradient(FAR)
    assert max(abs(a - b) for a, b in zip(cs_grad, _grad_at(FAR))) < FD_TOL
    h = pseudo_potential_hessian(*FAR, MU)
    cs_hess = _complex_step_hessian(FAR)
    worst = max(abs(cs_hess[j][i] - h[i][j]) for i in range(3) for j in range(3))
    assert worst < FD_TOL
    # complex step is not merely adequate here, it is exact: the imaginary
    # channel carries the derivative with no cancellation at all
    assert worst < 1e-14
    # a propagated *state* is real: the boundary is asserted, not assumed
    with pytest.raises(CR3BPModelError, match="complex-step the field"):
        equations_of_motion(_shift(LIBRATION_STATE, 0, 1j * CS_STEP), MU)


def test_derivatives_match_five_point_differences_to_1e_12():
    for coords in (FAR, MID):
        g = _grad_at(coords)
        assert max(abs(_central_5(_potential_at, coords, i, FD_STEP) - g[i])
                   for i in range(3)) < FD_TOL
        h = pseudo_potential_hessian(*coords, MU)
        fd = _hessian_fd(coords)
        assert max(abs(fd[i][j] - h[i][j]) for i in range(3) for j in range(3)) < FD_TOL
    state = FAR + (0.13, 0.41, -0.22)
    a = eom_jacobian(state, MU)
    fd_a = _jac_fd(state)
    assert max(abs(fd_a[i][j] - a[i][j]) for i in range(6) for j in range(6)) < FD_TOL


def test_eom_jacobian_is_the_hessian_plus_the_coriolis_block():
    for state in (LIBRATION_STATE, FAR + (0.13, 0.41, -0.22)):
        a = _rows(eom_jacobian(state, MU))
        h = pseudo_potential_hessian(*state[:3], MU)
        for i in range(3):
            for j in range(3):
                assert a[i][j] == 0.0
                assert a[i][j + 3] == (1.0 if i == j else 0.0)
                assert a[i + 3][j] == pytest.approx(h[i][j], abs=1e-16)
        assert a[3][3:6] == (0.0, 2.0, 0.0)
        assert a[4][3:6] == (-2.0, 0.0, 0.0)
        assert a[5][3:6] == (0.0, 0.0, 0.0)


def test_variational_rhs_is_eom_then_a_phi_in_row_major_order():
    phi = tuple(((i * 7 + j * 3) % 11) * 0.2 - 0.5 for i in range(6) for j in range(6))
    rhs = variational_rhs(LIBRATION_STATE + phi, MU)
    assert len(rhs) == VARIATIONAL_DIM
    assert rhs[:6] == pytest.approx(equations_of_motion(LIBRATION_STATE, MU),
                                   rel=1e-15, abs=1e-15)
    expected = _mul(_rows(eom_jacobian(LIBRATION_STATE, MU)), _blocks(phi))
    got = [rhs[6 + 6 * i + j] for i in range(6) for j in range(6)]
    assert got == pytest.approx([expected[i][j] for i in range(6) for j in range(6)],
                                rel=1e-13, abs=1e-13)
    # Phi' = A Phi with Phi = I is A itself
    flat_a = tuple(v for row in eom_jacobian(LIBRATION_STATE, MU) for v in row)
    assert variational_rhs(LIBRATION_STATE + _identity6(), MU)[6:] == pytest.approx(
        flat_a, rel=1e-15, abs=1e-15)


def test_the_preserved_two_form_is_the_twisted_one_not_the_canonical():
    s = _rows(symplectic_form())
    for i in range(6):
        for j in range(6):
            assert s[i][j] == pytest.approx(-s[j][i])
    assert s[0][:3] == (0.0, -2.0, 0.0)
    assert s[0][3:6] == (1.0, 0.0, 0.0)
    assert s[3][:3] == (-1.0, 0.0, 0.0)
    assert symplectic_defect(_identity6()) == 0.0
    assert stm_determinant(_identity6()) == pytest.approx(1.0, abs=1e-15)
    # the infinitesimal statement: A is skew-hamiltonian with respect to S and
    # emphatically not with respect to the canonical J0. A model whose Coriolis
    # block had been dropped would fail the second assertion, and a check built
    # on J0 would pass it.
    canonical = [[0.0] * 3 + [1.0 if i == j else 0.0 for j in range(3)] for i in range(3)] \
        + [[-1.0 if i == j else 0.0 for j in range(3)] + [0.0] * 3 for i in range(3)]
    for state in (LIBRATION_STATE, MID + (0.2, -0.3, 0.4)):
        a = _rows(eom_jacobian(state, MU))
        assert _skew_hamiltonian_residual(a, s) < 1e-13
        assert _skew_hamiltonian_residual(a, canonical) > 1.0


# --------------------------------------------------------------------------- #
# the propagator and the variational equations
# --------------------------------------------------------------------------- #


def test_variational_propagation_starts_at_the_identity():
    traj = CR3BPIntegrator().propagate_variational(MODEL, LIBRATION_STATE, 0.0, 1.0)
    assert isinstance(traj, VariationalTrajectory)
    assert isinstance(traj, IntegratedTrajectory)
    assert traj.initial_identity is True
    assert traj.stms[0] == _identity6()
    assert traj.times_tu[0] == 0.0
    assert len(traj.stms) == len(traj.times_tu) == len(traj.states)
    assert traj.method == "DOP853"
    assert all(len(block) == 36 for block in traj.stms)


def test_multi_revolution_arc_keeps_the_symplectic_identity_and_det_one():
    traj = CR3BPIntegrator().propagate_variational(MODEL, LIBRATION_STATE, 0.0, LIBRATION_TU)
    assert traj.times_tu[-1] == pytest.approx(LIBRATION_TU, rel=1e-12)
    assert traj.max_symplectic_defect() < 1e-10
    assert traj.max_determinant_deviation() < 1e-10
    assert min(min(MODEL.primary_distances(s[:3])) for s in traj.states) > 0.1
    tight = CR3BPIntegrator(rtol=1e-13, atol=1e-15).propagate_variational(
        MODEL, LIBRATION_STATE, 0.0, LIBRATION_TU)
    assert tight.max_symplectic_defect() < 1e-11
    assert tight.max_determinant_deviation() < 1e-11
    # the stored blocks really are a state-transition matrix: the defect is
    # computed from the same blocks a consumer would read back
    assert all(math.isfinite(v) for block in traj.stms for v in block)


def test_jacobi_drift_stays_inside_1e_12_on_the_reference_arcs():
    traj = CR3BPIntegrator().propagate(MODEL, LIBRATION_STATE, 0.0, LIBRATION_TU)
    assert jacobi_drift(traj.states, MU) < 1.0e-12
    one = CR3BPIntegrator(rtol=1e-13, atol=1e-14).propagate_variational(
        MODEL, LYAPUNOV_STATE, 0.0, LYAPUNOV_PERIOD_TU)
    assert jacobi_drift(one.states, MU) < 1.0e-12
    # the recorded reference orbit is periodic to integration accuracy
    assert max(abs(a - b) for a, b in zip(one.states[0], one.states[-1])) < 1e-11
    with pytest.raises(CR3BPModelError, match="no states"):
        jacobi_drift((), MU)


def test_symplectic_identity_holds_in_the_scaled_sense_over_a_ten_period_flow_arc():
    # A ten-period arc of the flow from the L2 Lyapunov seed. The orbit is
    # unstable, as every collinear family is, so the trajectory leaves it after
    # about four periods and norm(Phi) passes 1e15: the absolute defect is
    # meaningless here and the scaled one is the statement that survives. It is
    # a property of the STM along any flow arc, so leaving the orbit is fine --
    # but the arc is not ten revolutions of the orbit, and the test says so.
    traj = CR3BPIntegrator(rtol=1e-13, atol=1e-14,
                           nodes=11).propagate_variational(
        MODEL, LYAPUNOV_STATE, 0.0, 10 * LYAPUNOV_PERIOD_TU)
    gaps = [max(abs(a - b) for a, b in zip(s, LYAPUNOV_STATE)) for s in traj.states]
    assert gaps[1] < 1e-9 and gaps[-1] > 1e-2
    norm = max(max(abs(v) for v in block) for block in traj.stms)
    assert norm > 1e15
    assert traj.max_symplectic_defect() / (norm * norm) < 1e-13
    assert jacobi_drift(traj.states, MU) < 1.0e-12


def test_stm_matches_an_independent_tight_integration_on_the_same_grid():
    mine = CR3BPIntegrator(nodes=41).propagate_variational(MODEL, LIBRATION_STATE, 0.0,
                                                          LIBRATION_TU)
    ref = CR3BPIntegrator(rtol=1e-13, atol=1e-15, nodes=41).propagate_variational(
        MODEL, LIBRATION_STATE, 0.0, LIBRATION_TU)
    assert mine.times_tu == ref.times_tu
    assert max(max(abs(a - b) for a, b in zip(s, r))
               for s, r in zip(mine.states, ref.states)) < 1e-9
    assert max(max(abs(a - b) for a, b in zip(p, q))
               for p, q in zip(mine.stms, ref.stms)) < 1e-9
    plain = CR3BPIntegrator(nodes=41).propagate(MODEL, LIBRATION_STATE, 0.0, LIBRATION_TU)
    assert type(plain) is IntegratedTrajectory
    assert max(max(abs(a - b) for a, b in zip(s, r))
               for s, r in zip(plain.states, ref.states)) < 1e-9


def test_a_second_order_method_reproduces_the_arc():
    hi = CR3BPIntegrator().propagate_variational(MODEL, LIBRATION_STATE, 0.0, LIBRATION_TU)
    lo = CR3BPIntegrator(method="RK45", rtol=1e-10, atol=1e-12).propagate_variational(
        MODEL, LIBRATION_STATE, 0.0, LIBRATION_TU)
    assert max(abs(a - b) for a, b in zip(hi.states[-1], lo.states[-1])) < 1e-8
    assert lo.max_symplectic_defect() < 1e-7


# --------------------------------------------------------------------------- #
# events and the singularity guard
# --------------------------------------------------------------------------- #


def test_plane_and_apse_events_are_located_in_the_state():
    hits = CR3BPIntegrator().detect_events(MODEL, LIBRATION_STATE, 0.0, LIBRATION_TU,
                                          events=EVENT_NAMES)
    times = [h.time_tu for h in hits]
    assert times == sorted(times)
    assert all(0.0 <= t <= LIBRATION_TU for t in times)
    for hit in hits:
        if hit.name == "xy_plane":
            assert abs(hit.state[2]) < 1e-9
        elif hit.name == "xz_plane":
            assert abs(hit.state[1]) < 1e-9
        elif hit.name == "yz_plane":
            assert abs(hit.state[0]) < 1e-9
        else:
            primary = 1 if hit.name == "primary1_apse" else 2
            assert abs(primary_apse_rate(primary, hit.state, MU)) < 1e-6
    names = {h.name for h in hits}
    assert {"xy_plane", "xz_plane", "yz_plane", "primary2_apse"} <= names
    xy = [h for h in hits if h.name == "xy_plane"]
    assert len(xy) == 1 and 1.4 < xy[0].time_tu < 1.6


def test_terminal_event_truncates_the_arc():
    hits = CR3BPIntegrator().detect_events(MODEL, LIBRATION_STATE, 0.0, LIBRATION_TU,
                                          events=("xy_plane",), terminal=True)
    assert len(hits) == 1 and hits[0].name == "xy_plane"
    assert 1.4 < hits[0].time_tu < 1.6
    full = CR3BPIntegrator().detect_events(MODEL, LIBRATION_STATE, 0.0, LIBRATION_TU,
                                          events=("xy_plane", "xz_plane"))
    assert [h.time_tu for h in full] == sorted(h.time_tu for h in full)
    assert sum(1 for h in full if h.name == "xz_plane") >= 2
    with pytest.raises(CR3BPModelError, match="unknown event"):
        CR3BPIntegrator().detect_events(MODEL, LIBRATION_STATE, 0.0, 1.0, events=("apsis",))


def test_event_records_are_strict_json():
    hits = CR3BPIntegrator().detect_events(MODEL, LIBRATION_STATE, 0.0, 4.0,
                                          events=("xy_plane", "yz_plane"))
    assert len(hits) >= 2
    doc = [h.to_document() for h in hits]
    text = json.dumps(doc)
    assert json.loads(text) == doc
    for record, hit in zip(json.loads(text), hits):
        assert record["name"] in EVENT_NAMES
        assert math.isfinite(record["time_tu"])
        assert all(math.isfinite(v) for v in record["state"])
        assert record["state"] == list(hit.state)
    with pytest.raises(CR3BPModelError, match="not in"):
        EventRecord("nope", 1.0, LIBRATION_STATE)


def test_guard_refuses_a_state_that_starts_too_close_and_stops_one_that_gets_too_close():
    with pytest.raises(SingularityGuardTrip) as caught:
        CR3BPIntegrator().propagate(MODEL, FLYBY_GUARD_TRIP, 0.0, 0.2)
    assert 0.0 < caught.value.time_tu < 0.2
    assert 0.0 < caught.value.r_min_du < DEFAULT_SINGULARITY_GUARD_DU
    assert caught.value.guard_du == DEFAULT_SINGULARITY_GUARD_DU
    assert isinstance(caught.value, CR3BPModelError)
    # a state that starts inside the guard is refused before a step is taken
    with pytest.raises(SingularityGuardTrip) as caught:
        CR3BPIntegrator().propagate(MODEL, FLYBY_INSIDE_DEFAULT_GUARD, 0.0, 5.0)
    assert caught.value.time_tu == 0.0
    assert caught.value.r_min_du < DEFAULT_SINGULARITY_GUARD_DU
    # the variational system is guarded identically: 42 states inherit the
    # singularity of the field, they are not exempt from it
    with pytest.raises(SingularityGuardTrip) as caught:
        CR3BPIntegrator().propagate_variational(MODEL, FLYBY_GUARD_TRIP, 0.0, 0.2)
    assert 0.0 < caught.value.time_tu < 0.2
    # the radius is a policy the integrator may set, and it is honoured at the
    # entry check too: wider than the model's guard, it refuses the very same
    # start -- and it still propagates an arc that stays 0.2 DU clear
    with pytest.raises(SingularityGuardTrip):
        CR3BPIntegrator(singularity_guard_du=3.0e-3).propagate(MODEL, FLYBY_GUARD_TRIP,
                                                              0.0, 0.2)
    wide = CR3BPIntegrator(singularity_guard_du=3.0e-3).propagate(MODEL, LIBRATION_STATE,
                                                                 0.0, 1.0)
    assert min(min(MODEL.primary_distances(s[:3])) for s in wide.states) > 3.0e-3
    # and the field itself is only guarded when a guard is armed
    assert CR3BPModel(EARTH_MOON, singularity_guard_du=0.0).check_singularity_guard(
        FLYBY_GUARD_TRIP[:3]) == pytest.approx(2.0e-3, rel=1e-9)
    assert MODEL.check_singularity_guard(FLYBY_GUARD_TRIP[:3]) == pytest.approx(2.0e-3,
                                                                               rel=1e-9)
    with pytest.raises(SingularityGuardTrip):
        CR3BPModel(EARTH_MOON, singularity_guard_du=3.0e-3).check_singularity_guard(
            FLYBY_GUARD_TRIP[:3])
    with pytest.raises(CR3BPModelError, match="guard"):
        CR3BPIntegrator(singularity_guard_du=-1.0)


def test_the_guard_outranks_a_terminal_event():
    # an arc that trips the guard is invalid whatever else it did, so the trip is
    # reported instead of the crossing that would have ended the arc: on this
    # state every event surface is reached later than the guard (8.2e-5 TU)
    for events in (("xz_plane",), ("xy_plane",), ("primary2_apse",)):
        with pytest.raises(SingularityGuardTrip):
            CR3BPIntegrator().detect_events(MODEL, FLYBY_OUTSIDE_AT_ENTRY, 0.0, 0.2,
                                           events=events, terminal=True)
    with pytest.raises(SingularityGuardTrip):
        CR3BPIntegrator().detect_events(MODEL, FLYBY_INSIDE_DEFAULT_GUARD, 0.0, 5.0,
                                       events=("xy_plane",), terminal=True)


# --------------------------------------------------------------------------- #
# refusals: what the module will not do
# --------------------------------------------------------------------------- #


def test_the_integrator_refuses_configurations_it_cannot_honour():
    with pytest.raises(CR3BPModelError, match="method"):
        CR3BPIntegrator(method="Radau")
    assert INTEGRATION_METHODS == ("DOP853", "RK45")
    with pytest.raises(CR3BPModelError, match="nodes"):
        CR3BPIntegrator(nodes=1)
    with pytest.raises(CR3BPModelError, match="nodes"):
        CR3BPIntegrator(nodes=-3)
    with pytest.raises(CR3BPModelError, match="rtol"):
        CR3BPIntegrator(rtol=1e-20)
    with pytest.raises(CR3BPModelError, match="rtol"):
        CR3BPIntegrator(rtol=float("nan"))
    with pytest.raises(CR3BPModelError, match="atol"):
        CR3BPIntegrator(atol=-1.0)
    with pytest.raises(CR3BPModelError, match="max_step"):
        CR3BPIntegrator(max_step_tu=-1.0)
    assert CR3BPIntegrator().rtol == DEFAULT_RTOL
    spec = CR3BPIntegrator(rtol=1e-9).integrator_spec
    assert spec.method == "DOP853" and spec.tolerance_rel == 1e-9


def test_the_integrator_refuses_bad_arcs_and_bad_states():
    ig = CR3BPIntegrator()
    with pytest.raises(CR3BPModelError, match="later"):
        ig.propagate(MODEL, LIBRATION_STATE, 1.0, 0.0)
    with pytest.raises(CR3BPModelError, match="later"):
        ig.propagate(MODEL, LIBRATION_STATE, 1.0, 1.0)
    with pytest.raises(CR3BPModelError, match="finite"):
        ig.propagate(MODEL, LIBRATION_STATE, 0.0, float("inf"))
    with pytest.raises(CR3BPModelError, match="expected 6 numbers"):
        ig.propagate(MODEL, (1.0, 0.0, 0.0), 0.0, 1.0)
    with pytest.raises(CR3BPModelError, match="expected 6 components"):
        ig.propagate_variational(MODEL, (1.0, 0.0, 0.0), 0.0, 1.0)
    with pytest.raises(CR3BPModelError, match="expected 6 components"):
        ig.propagate_variational(MODEL, LIBRATION_STATE + (0.0,), 0.0, 1.0)
    with pytest.raises(CR3BPModelError, match="expected 42 numbers"):
        variational_rhs(LIBRATION_STATE + (0.0,), MU)
    with pytest.raises(CR3BPModelError, match="expected 42 numbers"):
        variational_rhs(LIBRATION_STATE, MU)
    with pytest.raises(CR3BPModelError, match="complex"):
        ig.propagate(MODEL, _shift(LIBRATION_STATE, 3, 1e-20j), 0.0, 1.0)
    with pytest.raises(CR3BPModelError, match="finite"):
        ig.propagate(MODEL, (1.0, float("nan"), 0.0, 0.0, 0.0, 0.0), 0.0, 1.0)
    with pytest.raises(CR3BPModelError, match="CR3BPModel"):
        ig.propagate("not a model", LIBRATION_STATE, 0.0, 1.0)
    with pytest.raises(CR3BPModelError, match="t_tu"):
        MODEL.equations_of_motion(float("nan"), LIBRATION_STATE)
    with pytest.raises(CR3BPModelError, match="t_tu"):
        MODEL.variational_equations(float("inf"), LIBRATION_STATE)


def test_variational_trajectory_checks_its_own_contents():
    traj = CR3BPIntegrator().propagate_variational(MODEL, LIBRATION_STATE, 0.0, 1.0)
    with pytest.raises(MultiBodyContractError, match="times vs"):
        VariationalTrajectory(times_tu=traj.times_tu, states=traj.states[:-1],
                             stms=traj.stms, method="DOP853")
    with pytest.raises(CR3BPModelError, match="expected 36 numbers"):
        VariationalTrajectory(times_tu=traj.times_tu, states=traj.states,
                             stms=traj.stms[:-1] + ((1.0,) * 35,), method="DOP853")
    with pytest.raises(CR3BPModelError, match="stms"):
        VariationalTrajectory(times_tu=traj.times_tu, states=traj.states, stms="nope",
                             method="DOP853")
    with pytest.raises(CR3BPModelError, match="finite"):
        VariationalTrajectory(times_tu=traj.times_tu, states=traj.states,
                             stms=traj.stms[:-1] + (traj.stms[0][:35] + (float("nan"),),),
                             method="DOP853")
    with pytest.raises(MultiBodyContractError, match="decreases"):
        IntegratedTrajectory(times_tu=(1.0, 0.5), states=(LIBRATION_STATE, LIBRATION_STATE),
                             method="DOP853")


def test_the_trajectory_seals_as_a_contract_artifact():
    traj = CR3BPIntegrator().propagate_variational(MODEL, LIBRATION_STATE, 0.0, LIBRATION_TU)
    artifact = traj.to_artifact("traj-e17-02-libration", MODEL,
                               Provenance("tests.test_e17_02_cr3bp_model", run_id="pytest"),
                               CR3BPIntegrator().integrator_spec)
    assert artifact.system_id == MODEL.system.system_id
    assert artifact.mu == MU
    assert artifact.integrator.method == "DOP853"
    assert artifact.integrator.tolerance_rel == DEFAULT_RTOL
    # the ledger in the document is recomputed from the states, never asserted
    assert artifact.jacobi_drift == pytest.approx(jacobi_drift(traj.states, MU), rel=1e-12)
    assert artifact.jacobi_c[0] == pytest.approx(jacobi_constant(traj.states[0], MU), rel=1e-15)
    assert artifact.jacobi_drift < 1.0e-12
    restored = trajectory_from_document(json.loads(document_to_json_text(
        artifact.to_document())))
    assert restored.states == artifact.states
    assert restored.times_tu == artifact.times_tu
    assert restored.jacobi_drift == pytest.approx(artifact.jacobi_drift, rel=1e-12)


def test_event_function_dispatch():
    assert event_function("xy_plane")(LIBRATION_STATE) == LIBRATION_STATE[2]
    assert event_function("xz_plane", MU)(LIBRATION_STATE) == LIBRATION_STATE[1]
    assert event_function("yz_plane", MU)(LIBRATION_STATE) == LIBRATION_STATE[0]
    state = (0.5, 0.4, 0.1, -0.3, 0.2, 0.05)
    for name in ("primary1_apse", "primary2_apse"):
        primary = 1 if name == "primary1_apse" else 2
        assert event_function(name, MU)(state) == pytest.approx(
            primary_apse_rate(primary, state, MU), rel=1e-15)
    # an apse event is the distance rate: positive when receding, negative when
    # approaching, so its zeros are exactly the extrema
    receding = primary_apse_rate(1, (-MU + 0.3, 0.0, 0.0, 0.4, 0.0, 0.0), MU)
    approaching = primary_apse_rate(1, (-MU + 0.3, 0.0, 0.0, -0.4, 0.0, 0.0), MU)
    assert receding > 0.0 > approaching
    with pytest.raises(CR3BPModelError, match="unknown event"):
        event_function("sphere", MU)
    with pytest.raises(CR3BPModelError, match="1 or 2"):
        primary_apse_rate(3, LIBRATION_STATE, MU)
