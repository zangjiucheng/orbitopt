"""The CR3BP mathematical model, variational equations and propagation (E17-02, task #514).

:mod:`orbitopt.astro.multibody` fixes the *contract* (system definitions,
conventions, artifacts); this module is the first model built against it:
the exact Circular Restricted Three-Body Problem in canonical synodic
coordinates, with

* the pseudo-potential :math:`\\Omega`, its analytic gradient and Hessian,
  and the equations of motion, evaluated over the reals *or the complexes*
  (complex-step derivatives are a validation tool this model is required
  to support, so the field code never calls ``math.sqrt`` directly),
* the 42-state variational system -- the 6-state trajectory plus the
  ``6 x 6`` state-transition matrix ``Phi(t, t0)`` obeying ``Phi' = A(t) Phi``
  with ``A`` the analytic Jacobian of the equations of motion,
* :class:`CR3BPModel`, the :class:`~orbitopt.astro.multibody.MultiBodyModel`
  implementation of all of the above for one :class:`MultiBodySystem`,
* :class:`CR3BPIntegrator`, a high-order adaptive propagator (DOP853 by
  default, configurable tolerances) with a singularity proximity guard
  around each primary and pluggable event functions (plane crossings, apse
  events), and
* the diagnostics the acceptance criteria are stated in: the symplectic
  defect of a propagated STM and the Jacobi drift of a state history.

Conventions
-----------
Everything here is canonical (DU / VU / TU) on the synodic frame, and the
pseudo-potential, EOM and Jacobi constant are the contract's
(:func:`orbitopt.astro.multibody.cr3bp_pseudo_potential` and friends); the
functions below agree with them to the last bit on real inputs, which is
what :mod:`tests.test_e17_02_cr3bp_model` checks. ``mu`` is always the
system's derived mass parameter -- never a free argument to be fitted.

Symplecticity needs one word of warning, because it surprises people: the
CR3BP flow in ``(x, y, z, vx, vy, vz)`` is NOT symplectic with respect to
the plain canonical form ``J0 = [[0, I], [-I, 0]]``. The Coriolis term is a
velocity-linear (magnetic-type) term, so the canonical momenta of the
rotating frame are ``v + zhat x r``, not ``v``, and the 2-form the flow
actually preserves carries the corresponding curvature block::

    S = [[-Chat,  I], [-I, 0]],  Chat = [[0, 2, 0], [-2, 0, 0], [0, 0, 0]]

``Phi^T S Phi = S`` then holds to integration accuracy (:func:`symplectic_form`,
:func:`symplectic_defect`), while ``Phi^T J0 Phi - J0`` stays O(1) forever --
a test that checked ``J0`` here would fail by a factor of a thousand, and a
model whose ``A`` matrix had lost its Coriolis block would pass it. The
implementation of the check is therefore bound to :func:`symplectic_form`,
not to a locally invented matrix.

    from orbitopt.astro.multibody import system_from_preset
    from orbitopt.astro.cr3bp import CR3BPIntegrator, CR3BPModel
    model = CR3BPModel(system_from_preset("earth-moon"))
    traj = CR3BPIntegrator().propagate_variational(
        model, (1.18, 0.0, 0.05, 0.0, 0.35, 0.0), 0.0, 10.0)
    traj.max_symplectic_defect()   # ~1.3e-12 at the default tolerances

One more caveat the acceptance criteria imply: ``Phi^T S Phi - S`` is an
*absolute* measure of a relative error, so it scales like ``norm(Phi, inf)**2``
times the local error. Every multi-revolution arc around a collinear point has
a hyperbolic monodromy (the planar Lyapunov families bifurcate from a saddle),
so ``norm(Phi)`` grows exponentially with the arc and the absolute defect grows
with it -- ``tests/test_e17_02_cr3bp_model.py`` therefore checks the absolute
identity on an arc where ``norm(Phi)`` stays small, and the *scaled* identity
``defect / norm(Phi)**2`` on a ten-period flow arc from the L2 Lyapunov seed
(which leaves the orbit after about four periods), where it sits at machine
precision. ``det(Phi) = 1`` scales the same way (like ``norm(Phi)**5``).
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from orbitopt.astro.multibody import (
    STATE_DIM,
    STM_FLAT_DIM,
    IntegratedTrajectory,
    IntegratorSpec,
    MultiBodySystem,
)

#: State dimension of the variational integration: 6 (state) + 36 (STM).
VARIATIONAL_DIM = STATE_DIM + STM_FLAT_DIM

#: Integration methods :class:`CR3BPIntegrator` accepts (high-order explicit
#: Runge-Kutta, through ``scipy.integrate.solve_ivp``). ``DOP853`` is the
#: default and what the acceptance evidence is produced with; ``RK45`` is
#: kept so a cross-check at a different order is one field away.
INTEGRATION_METHODS = ("DOP853", "RK45")

#: Default relative / absolute integration tolerances. Canonical states are
#: O(1), so the absolute floor is what bounds the error near a turnaround.
DEFAULT_RTOL = 1.0e-12
DEFAULT_ATOL = 1.0e-14

#: Default singularity proximity guard (DU): propagation stops rather than
#: integrating through a primary, whose field is unbounded.
DEFAULT_SINGULARITY_GUARD_DU = 1.0e-3

#: The event names :func:`event_function` resolves. ``*_plane`` events are
#: crossings of a coordinate plane (the ``xy_plane`` is the primaries'
#: orbital plane, so its crossings are the Poincare-section returns E17-08
#: plots); ``*_apse`` events are extrema of the distance to a primary
#: (``d|r - r_primary|/dt = 0``).
EVENT_NAMES = ("xy_plane", "xz_plane", "yz_plane", "primary1_apse", "primary2_apse")


class CR3BPModelError(ValueError):
    """The CR3BP model or integrator was asked for something it cannot
    produce: a bad tolerance or method, an ill-formed variational state, a
    solver that gave up, or an integration that tripped the singularity
    guard (:class:`SingularityGuardTrip` refines this)."""


class SingularityGuardTrip(CR3BPModelError):
    """A propagation came within ``guard_du`` of a primary and was stopped.
    Carries the canonical epoch, the closest approach and the guard that
    fired, so the caller can decide whether the guard was too tight or the
    trajectory really is an impact."""

    def __init__(self, message: str, *, time_tu: float | None = None,
                 r_min_du: float | None = None, guard_du: float | None = None):
        super().__init__(message)
        self.time_tu = time_tu
        self.r_min_du = r_min_du
        self.guard_du = guard_du


# ---------------------------------------------------------------------------
# exact field quantities (real or complex coordinates)
# ---------------------------------------------------------------------------


def _sqrt(value: Any) -> Any:
    """Square root that keeps a complex argument complex. The field
    functions below must survive a complex step of the coordinates, which
    ``math.sqrt`` refuses to do."""
    return cmath.sqrt(value) if isinstance(value, complex) else math.sqrt(value)


def _primary_terms(x: Any, y: Any, z: Any, mu: float) -> tuple:
    """Shared field terms: ``(d1x, d2x, q1, q2, u1, w1, u2, w2)`` with
    ``d1x = x + mu``, ``d2x = x - 1 + mu``, ``q_i = r_i^2`` the squared
    distances to the primaries, ``u_i = c_i / r_i^3`` and ``w_i = c_i /
    r_i^5`` for ``c = (1 - mu, mu)``.

    Singular at ``q1 == 0`` or ``q2 == 0`` (``ZeroDivisionError``): the
    CR3BP field is unbounded at a primary, and no regularisation is
    invented here -- the integrator's proximity guard is what keeps
    trajectories out (:class:`SingularityGuardTrip`)."""
    d1x = x + mu
    d2x = x - 1.0 + mu
    q1 = d1x * d1x + y * y + z * z
    q2 = d2x * d2x + y * y + z * z
    if q1 == 0.0 or q2 == 0.0:
        raise ZeroDivisionError("CR3BP field is singular: the point coincides "
                                "with a primary")
    c1, c2 = 1.0 - mu, mu
    u1 = c1 / (_sqrt(q1) * q1)
    u2 = c2 / (_sqrt(q2) * q2)
    return (d1x, d2x, q1, q2, u1, u1 / q1, u2, u2 / q2)


def pseudo_potential(x: Any, y: Any, z: Any, mu: float) -> Any:
    """The contract pseudo-potential ``Omega`` at ``(x, y, z)`` -- the same
    value as :func:`orbitopt.astro.multibody.cr3bp_pseudo_potential`, but
    evaluated without a finiteness gate so it accepts a complex
    perturbation of the coordinates (complex-step derivative checks).

    Accepting a complex argument is not decoration: ``Omega`` is holomorphic
    off the primaries, so ``Im[Omega(x + i h)] / h`` gives the exact
    ``dOmega/dx`` with no subtractive cancellation, at any ``h`` down to
    round-off. That is the check the acceptance criteria demand."""
    d1x, d2x, q1, q2, _, _, _, _ = _primary_terms(x, y, z, mu)
    return (0.5 * (x * x + y * y) + 0.5 * mu * (1.0 - mu)
            + (1.0 - mu) / _sqrt(q1) + mu / _sqrt(q2))


def pseudo_potential_gradient(x: Any, y: Any, z: Any, mu: float) -> tuple:
    """``(dOmega/dx, dOmega/dy, dOmega/dz)``: the contract gradient
    :func:`orbitopt.astro.multibody.cr3bp_pseudo_potential_gradient`,
    complex-capable (see :func:`pseudo_potential`)."""
    d1x, d2x, _q1, _q2, u1, _w1, u2, _w2 = _primary_terms(x, y, z, mu)
    return (x - u1 * d1x - u2 * d2x,
            y - (u1 + u2) * y,
            -(u1 + u2) * z)


def pseudo_potential_hessian(x: Any, y: Any, z: Any, mu: float) -> tuple:
    """The symmetric ``3 x 3`` Hessian of ``Omega`` as a tuple of row tuples
    -- the ``(U_xx, U_xy, U_xz; ...)`` block the linearised equations are
    written with. The centrifugal part contributes ``+1`` to ``xx`` and
    ``yy`` only, so the trace is exactly ``2`` everywhere off the primaries
    (the gravity part is harmonic); that identity is what makes
    ``det(Phi) = 1`` for the variational flow."""
    d1x, d2x, _q1, _q2, u1, w1, u2, w2 = _primary_terms(x, y, z, mu)
    ut = u1 + u2
    wt = w1 + w2
    return ((1.0 + 3.0 * w1 * d1x * d1x - u1 + 3.0 * w2 * d2x * d2x - u2,
             3.0 * y * (w1 * d1x + w2 * d2x),
             3.0 * z * (w1 * d1x + w2 * d2x)),
            (3.0 * y * (w1 * d1x + w2 * d2x),
             1.0 + 3.0 * wt * y * y - ut,
             3.0 * y * z * wt),
            (3.0 * z * (w1 * d1x + w2 * d2x),
             3.0 * y * z * wt,
             3.0 * wt * z * z - ut))


def _real(value: Any, where: str) -> float:
    """A finite real component. A complex value here means the complex step
    was applied at the wrong level: the field functions accept complex
    coordinates (that is what makes complex-step derivatives work), but a
    state handed to an integrator -- and every number recorded as evidence --
    is real."""
    if isinstance(value, complex):
        raise CR3BPModelError(f"{where}: complex component {value!r}; complex-step the "
                              "field functions, not a state being propagated")
    v = float(value)
    if not math.isfinite(v):
        raise CR3BPModelError(f"{where}: expected a finite number, got {value!r}")
    return v


def _six(state: Sequence[float], where: str = "state") -> tuple:
    """Validate and return a 6-component state as a plain tuple, so the
    field layer never carries an ``ndarray`` or a wrong-length sequence."""
    if isinstance(state, (str, bytes)) or not hasattr(state, "__len__"):
        raise CR3BPModelError(f"{where}: expected {STATE_DIM} numbers, got {state!r}")
    if len(state) != STATE_DIM:
        raise CR3BPModelError(f"{where}: expected {STATE_DIM} components, got {len(state)}")
    return tuple(_real(c, f"{where}[{i}]") for i, c in enumerate(state))


def equations_of_motion(state: Sequence[float], mu: float) -> tuple:
    """The contract equations of motion ``x'' - 2y' = dOmega/dx``, ``y'' +
    2x' = dOmega/dy``, ``z'' = dOmega/dz`` as the 6-derivative ``(vx, vy,
    vz, ax, ay, az)`` -- identical to
    :func:`orbitopt.astro.multibody.cr3bp_equations_of_motion`, re-derived
    here so this module is self-contained on the variational side."""
    x, y, z, vx, vy, vz = _six(state, "eom state")
    gx, gy, gz = pseudo_potential_gradient(x, y, z, mu)
    return (vx, vy, vz, gx + 2.0 * vy, gy - 2.0 * vx, gz)


def eom_jacobian(state: Sequence[float], mu: float) -> tuple:
    """The ``6 x 6`` Jacobian ``A`` of :func:`equations_of_motion` with
    respect to the state, as a tuple of row tuples::

        A = [[ 0_3    I_3 ]
             [ Hess   C  ]]        C = [[0, 2, 0], [-2, 0, 0], [0, 0, 0]]

    ``A`` is exactly the variational matrix ``Phi' = A Phi`` in the
    ``(x, y, z, vx, vy, vz)`` ordering: the position block is the pseudo-
    potential Hessian, the velocity block is the (constant, skew) Coriolis
    matrix. Its trace is zero -- the Hessian sits off the diagonal and ``C``
    is skew -- which is Liouville's theorem for this system and the reason
    ``det(Phi)`` stays at 1."""
    x, y, z, _vx, _vy, _vz = _six(state, "jacobian state")
    h = pseudo_potential_hessian(x, y, z, mu)
    return ((0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            (h[0][0], h[0][1], h[0][2], 0.0, 2.0, 0.0),
            (h[1][0], h[1][1], h[1][2], -2.0, 0.0, 0.0),
            (h[2][0], h[2][1], h[2][2], 0.0, 0.0, 0.0))


def variational_rhs(variational_state: Sequence[float], mu: float) -> tuple:
    """The 42-state variational right-hand side, flat and row-major:
    ``y = (x, y, z, vx, vy, vz, Phi[0][0..5], Phi[1][0..5], ..., Phi[5][0..5])``
    -> ``(f(state), A(state) @ Phi)``. This is the single function an
    integrator is handed to get state and STM in one pass (what
    :meth:`CR3BPIntegrator.propagate_variational` integrates).

    ``Phi(t0) = I`` is the initial condition that makes ``Phi`` the
    state-transition matrix ``Phi(t, t0)``; with it, ``Phi`` is simultaneously
    symplectic in the form of :func:`symplectic_form` and unimodular."""
    y = tuple(_real(v, f"variational_state[{i}]") for i, v in enumerate(variational_state))
    if len(y) != VARIATIONAL_DIM:
        raise CR3BPModelError(f"variational state: expected {VARIATIONAL_DIM} numbers, "
                              f"got {len(y)}")
    state = y[:STATE_DIM]
    stm = y[STATE_DIM:]
    a = eom_jacobian(state, mu)
    phi = tuple(stm[i * STATE_DIM:(i + 1) * STATE_DIM] for i in range(STATE_DIM))
    dphi = _mat6(a, phi)
    return equations_of_motion(state, mu) + tuple(v for row in dphi for v in row)


# ---------------------------------------------------------------------------
# invariants and diagnostics
# ---------------------------------------------------------------------------


def symplectic_form() -> tuple:
    """The ``6 x 6`` skew matrix of the 2-form the CR3BP synodic flow
    preserves, in the ``(x, y, z, vx, vy, vz)`` ordering::

        S = [[-Chat,  I_3], [-I_3, 0_3]],  Chat = [[0, 2, 0], [-2, 0, 0], [0, 0, 0]]

    See the module docstring: this is NOT the plain canonical form, because
    the rotating frame's canonical momenta are ``v + zhat x r``. ``Chat`` is
    minus the Coriolis block of :func:`eom_jacobian`, so ``A^T S + S A = 0``
    holds identically for every state -- the statement that the variational
    flow is symplectic, independent of any integration."""
    return ((0.0, -2.0, 0.0, 1.0, 0.0, 0.0),
            (2.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (0.0, -1.0, 0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, -1.0, 0.0, 0.0, 0.0))


def _square(state: Any, where: str) -> tuple:
    """Validate a ``6 x 6`` nested sequence (or flat 36) as a row-tuple
    matrix of finite floats."""
    if isinstance(state, (str, bytes)):
        raise CR3BPModelError(f"{where}: expected a 6x6 matrix, got {state!r}")
    rows = tuple(state)
    if len(rows) == STM_FLAT_DIM and not hasattr(rows[0], "__len__"):
        rows = tuple(rows[i * STATE_DIM:(i + 1) * STATE_DIM] for i in range(STATE_DIM))
    if len(rows) != STATE_DIM:
        raise CR3BPModelError(f"{where}: expected 6 rows, got {len(rows)}")
    return tuple(_six(r, f"{where}[{i}]") for i, r in enumerate(rows))


def _transpose(a: tuple) -> tuple:
    """``6 x 6`` transpose, plain Python."""
    return tuple(tuple(a[k][i] for k in range(STATE_DIM)) for i in range(STATE_DIM))


def _mat6(a: tuple, b: tuple) -> tuple:
    """``6 x 6`` dense product, plain Python."""
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(STATE_DIM))
                       for j in range(STATE_DIM)) for i in range(STATE_DIM))


def symplectic_defect(stm: Any) -> float:
    """``|| Phi^T S Phi - S ||_inf`` (max absolute row sum) for a propagated
    STM ``Phi`` and :func:`symplectic_form` ``S``. Zero for the exact flow;
    for a numerical STM it is the integration error measured in the
    invariant the flow is supposed to preserve, which is what the E17-02
    acceptance criterion bounds at ``1e-10``."""
    phi = _square(stm, "stm")
    s = symplectic_form()
    m = _mat6(_transpose(phi), _mat6(s, phi))
    return max(sum(abs(m[i][j] - s[i][j]) for j in range(STATE_DIM))
               for i in range(STATE_DIM))


def stm_determinant(stm: Any) -> float:
    """``det(Phi)`` of a ``6 x 6`` STM by LU with partial pivoting. The exact
    variational flow has ``det(Phi) = 1`` (Liouville: ``tr A = 0``), so the
    deviation of this from 1 is another integration-error diagnostic, reported
    separately because a growing ``Phi`` amplifies error in ``det`` differently
    from the symplectic identity."""
    m = [list(r) for r in _square(stm, "stm")]
    det = 1.0
    for k in range(STATE_DIM):
        p = max(range(k, STATE_DIM), key=lambda i: abs(m[i][k]))
        if m[p][k] == 0.0:
            return 0.0
        if p != k:
            m[k], m[p] = m[p], m[k]
            det = -det
        det *= m[k][k]
        inv = 1.0 / m[k][k]
        for i in range(k + 1, STATE_DIM):
            f = m[i][k] * inv
            if f != 0.0:
                for j in range(k + 1, STATE_DIM):
                    m[i][j] -= f * m[k][j]
    return det


def jacobi_constant(state: Sequence[float], mu: float) -> float:
    """The Jacobi constant ``C_J = 2*Omega - |v|^2`` of a canonical state --
    the contract quantity, recomputed from this module's own field."""
    x, y, z, vx, vy, vz = _six(state, "jacobi state")
    return 2.0 * pseudo_potential(x, y, z, mu) - (vx * vx + vy * vy + vz * vz)


def jacobi_drift(states: Sequence[Sequence[float]], mu: float) -> float:
    """``max_j |C_j - C_0|`` over a state history: the Jacobi-integral
    conservation diagnostic the acceptance criteria bound at ``1e-12``.
    ``C_J`` is conserved by the exact flow for every trajectory, so this is
    pure integration error -- and because it is a scalar per sample it is the
    cheapest quality signal there is (the artifact seal
    :meth:`orbitopt.astro.multibody.IntegratedTrajectory.to_artifact` records
    the same ledger, recomputed, in the document)."""
    ledger = tuple(jacobi_constant(s, mu) for s in states)
    if not ledger:
        raise CR3BPModelError("jacobi_drift: no states given")
    return max(abs(c - ledger[0]) for c in ledger)


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------


def event_xy_plane(state: Sequence[float]) -> float:
    """``z``: zero on the primaries' orbital plane. Its zeros are the
    crossings used for planar Poincare sections."""
    x, y, z, _vx, _vy, _vz = _six(state, "event state")
    return z


def event_xz_plane(state: Sequence[float]) -> float:
    """``y``: zero on the plane through the primaries perpendicular to the
    direction of motion (the synodic ``xz`` plane)."""
    x, y, z, _vx, _vy, _vz = _six(state, "event state")
    return y


def event_yz_plane(state: Sequence[float]) -> float:
    """``x``: zero on the plane through the barycentre perpendicular to the
    primary axis (the synodic ``yz`` plane)."""
    x, y, z, _vx, _vy, _vz = _six(state, "event state")
    return x


def primary_apse_rate(primary: int, state: Sequence[float], mu: float) -> float:
    """``(r - r_primary) . v``, the unnormalised rate of change of the
    distance to ``primary`` (1 or 2). Its zeros are the apses -- the distance
    extrema -- and unnormalising it changes nothing about them, since the
    distance itself is positive: the sign of the rate is preserved and no
    singularity is introduced."""
    x, y, z, vx, vy, vz = _six(state, "event state")
    if primary == 1:
        dx, dy, dz = x + mu, y, z
    elif primary == 2:
        dx, dy, dz = x - 1.0 + mu, y, z
    else:
        raise CR3BPModelError(f"primary: expected 1 or 2, got {primary!r}")
    return dx * vx + dy * vy + dz * vz


_PLANE_EVENTS = {"xy_plane": event_xy_plane, "xz_plane": event_xz_plane,
                 "yz_plane": event_yz_plane}


def event_function(name: str, mu: float = 0.0) -> Callable[[Sequence[float]], float]:
    """The scalar event function behind one :data:`EVENT_NAMES` name, closed
    over ``mu`` where the geometry needs it (apse events do; plane crossings
    do not). The integrator hands the result to its event root finder, which
    locates sign changes of this function of the state -- so it is a
    continuous function of the state along any arc it is used on."""
    if name in _PLANE_EVENTS:
        return _PLANE_EVENTS[name]
    if name == "primary1_apse":
        return lambda state: primary_apse_rate(1, state, mu)
    if name == "primary2_apse":
        return lambda state: primary_apse_rate(2, state, mu)
    raise CR3BPModelError(f"unknown event {name!r}; EVENT_NAMES: {EVENT_NAMES}")


@dataclass(frozen=True)
class EventRecord:
    """One detected event: its name, the canonical epoch, and the full
    canonical state there (the Poincare-map builder E17-08 needs the crossing
    state, not just the time)."""

    name: str
    time_tu: float
    state: tuple

    def __post_init__(self):
        if self.name not in EVENT_NAMES:
            raise CR3BPModelError(f"EventRecord.name {self.name!r} not in {EVENT_NAMES}")
        object.__setattr__(self, "time_tu", float(self.time_tu))
        object.__setattr__(self, "state", _six(self.state, "EventRecord.state"))

    def to_document(self) -> dict:
        """Strict-JSON fragment (finite numbers only)."""
        return {"name": self.name, "time_tu": self.time_tu, "state": list(self.state)}


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CR3BPModel:
    """The CR3BP as a :class:`~orbitopt.astro.multibody.MultiBodyModel`:
    one system, its derived ``mu``, the exact field, and the proximity guard
    every propagation through this module respects.

    ``singularity_guard_du`` is a property of the model by default, because the
    singularity is: the field, not the solver, is what goes unbounded. An
    integrator may declare its own radius for the arcs it propagates (a wider
    keep-out for a manifold search, say); the model's value is what
    :meth:`check_singularity_guard` applies. Set either to ``0.0`` to disable
    the guard (only ever right for a trajectory whose closest approach you have
    already established)."""

    system: MultiBodySystem
    singularity_guard_du: float = DEFAULT_SINGULARITY_GUARD_DU

    def __post_init__(self):
        if not isinstance(self.system, MultiBodySystem):
            raise CR3BPModelError("CR3BPModel.system must be a "
                                  "orbitopt.astro.multibody.MultiBodySystem")
        guard = float(self.singularity_guard_du)
        if not math.isfinite(guard) or guard < 0.0:
            raise CR3BPModelError(f"singularity_guard_du: must be finite and >= 0, "
                                  f"got {self.singularity_guard_du!r}")
        object.__setattr__(self, "singularity_guard_du", guard)

    @property
    def mu(self) -> float:
        """The system's derived mass parameter -- the model's only dynamical
        input, and never an independent number."""
        return self.system.mu

    def pseudo_potential(self, coords: Sequence[float]) -> float:
        """``Omega`` at canonical coordinates ``(x, y, z)``."""
        x, y, z = _coords(coords)
        return pseudo_potential(x, y, z, self.mu)

    def pseudo_potential_gradient(self, coords: Sequence[float]) -> tuple:
        """``(dOmega/dx, dOmega/dy, dOmega/dz)`` at ``(x, y, z)``."""
        x, y, z = _coords(coords)
        return pseudo_potential_gradient(x, y, z, self.mu)

    def pseudo_potential_hessian(self, coords: Sequence[float]) -> tuple:
        """The ``3 x 3`` Hessian of ``Omega`` at ``(x, y, z)`` (see
        :func:`pseudo_potential_hessian`)."""
        x, y, z = _coords(coords)
        return pseudo_potential_hessian(x, y, z, self.mu)

    def jacobi_constant(self, state_canonical: Sequence[float]) -> float:
        """The conserved ``C_J`` of a canonical state."""
        return jacobi_constant(state_canonical, self.mu)

    def equations_of_motion(self, t_tu: float, state_canonical: Sequence[float]) -> tuple:
        """The contract 6-derivative. ``t_tu`` is accepted because the model
        protocol declares it: the CR3BP is autonomous, so it is ignored (and
        checked, so a ``nan`` epoch cannot hide inside a healthy arc)."""
        t = float(t_tu)
        if not math.isfinite(t):
            raise CR3BPModelError(f"t_tu: expected a finite canonical time, got {t_tu!r}")
        return equations_of_motion(state_canonical, self.mu)

    def variational_equations(self, t_tu: float, state_canonical: Sequence[float]) -> tuple:
        """The variational right-hand side the protocol asks for: the ``6 x
        6`` Jacobian of the EOM (:func:`eom_jacobian`), flattened row-major
        -- 36 numbers, ``Phi' = A Phi``."""
        t = float(t_tu)
        if not math.isfinite(t):
            raise CR3BPModelError(f"t_tu: expected a finite canonical time, got {t_tu!r}")
        a = eom_jacobian(state_canonical, self.mu)
        return tuple(v for row in a for v in row)

    def primary_distances(self, coords: Sequence[float]) -> tuple:
        """``(r1, r2)`` -- the distances (DU) to the two primaries."""
        x, y, z = _coords(coords)
        q1, q2 = _primary_terms(x, y, z, self.mu)[2:4]
        return (math.sqrt(q1), math.sqrt(q2))

    def check_singularity_guard(self, coords: Sequence[float]) -> float:
        """Raise :class:`SingularityGuardTrip` if the point is inside the
        model's guard radius of either primary; return the closest approach
        (DU) otherwise. Called at the start of every propagation, so a
        trajectory that starts already inside the guard never integrates. An
        integrator may declare its own guard (``CR3BPIntegrator
        singularity_guard_du``), which then applies to its arcs instead of this
        one -- the field, not the radius, is what the model fixes."""
        r1, r2 = self.primary_distances(coords)
        r_min = min(r1, r2)
        if self.singularity_guard_du > 0.0 and r_min < self.singularity_guard_du:
            raise SingularityGuardTrip(
                f"state is {r_min:.6g} DU from a primary, inside the "
                f"{self.singularity_guard_du:.6g} DU guard",
                r_min_du=r_min, guard_du=self.singularity_guard_du)
        return r_min


def _coords(coords: Sequence[float]) -> tuple:
    if isinstance(coords, (str, bytes)) or not hasattr(coords, "__len__") or len(coords) != 3:
        raise CR3BPModelError(f"coords: expected (x, y, z), got {coords!r}")
    return tuple(_real(c, f"coords[{i}]") for i, c in enumerate(coords))


# ---------------------------------------------------------------------------
# variational output and the integrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VariationalTrajectory(IntegratedTrajectory):
    """A propagation that also carried the STM: canonical times, canonical
    states, the method name (the contract's ``IntegratedTrajectory`` fields),
    plus ``stms`` -- one row-major flat ``6 x 6`` block per node.

    Inherits :meth:`~orbitopt.astro.multibody.IntegratedTrajectory.to_artifact`,
    so the state half seals as a contract ``trajectory`` artifact exactly
    like any other propagation; the STM blocks are this task's evidence for
    the symplectic and unimodular checks below and for E17-07 monodromy."""

    stms: tuple = ()

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.stms, (str, bytes)):
            raise CR3BPModelError(f"stms: expected one 6x6 block per node, got {self.stms!r}")
        stms = tuple(tuple(_real(v, f"stms[{i}][{j}]") for j, v in enumerate(block))
                     for i, block in enumerate(self.stms))
        if len(stms) != len(self.times_tu):
            raise CR3BPModelError(f"VariationalTrajectory: {len(self.times_tu)} times vs "
                                  f"{len(stms)} STM blocks")
        for i, block in enumerate(stms):
            if len(block) != STM_FLAT_DIM:
                raise CR3BPModelError(f"stms[{i}]: expected {STM_FLAT_DIM} numbers, "
                                      f"got {len(block)}")
        object.__setattr__(self, "stms", stms)

    @property
    def initial_identity(self) -> bool:
        """Whether ``Phi(t0) = I`` at the first node -- the condition that
        makes the stored blocks a state-transition matrix rather than an
        arbitrary fundamental matrix."""
        first = self.stms[0]
        return max(abs(first[i * STATE_DIM + j] - (1.0 if i == j else 0.0))
                   for i in range(STATE_DIM) for j in range(STATE_DIM)) < 1.0e-12

    def stm(self, index: int) -> tuple:
        """The STM at one node as a ``6 x 6`` row-tuple matrix."""
        return _square(self.stms[index], f"stms[{index}]")

    def symplectic_defects(self) -> tuple:
        """:func:`symplectic_defect` at every node -- a defect that grows
        monotonically is integration error accumulating, which is exactly
        what a tolerance study looks at."""
        return tuple(symplectic_defect(block) for block in self.stms)

    def determinants(self) -> tuple:
        """:func:`stm_determinant` at every node."""
        return tuple(stm_determinant(block) for block in self.stms)

    def max_symplectic_defect(self) -> float:
        """Worst symplectic defect over the arc."""
        return max(self.symplectic_defects())

    def max_determinant_deviation(self) -> float:
        """Worst ``|det(Phi) - 1|`` over the arc."""
        return max(abs(d - 1.0) for d in self.determinants())


class CR3BPIntegrator:
    """A :class:`~orbitopt.astro.multibody.MultiBodyIntegrator` for the
    CR3BP: adaptive high-order Runge-Kutta (``scipy.integrate.solve_ivp``)
    on the canonical time axis, with the state and the 42-state variational
    system as the two payloads, a proximity guard at each primary, and the
    :data:`EVENT_NAMES` events.

    Tolerances are per-call-declared and land in the evidence
    (:meth:`integrator_spec`), because "evidence, not aspiration" is the
    contract's rule. The absolute tolerance applies to the STM block too,
    which is conservative there (``|Phi|`` grows along unstable arcs); that
    is deliberate -- a tolerance the reader cannot interpret is not evidence.

    Backward propagation is refused: the contract's time axis is
    non-decreasing by construction, so integrate the reversed leg from the
    earlier epoch instead."""

    __slots__ = ("method", "rtol", "atol", "nodes", "max_step_tu", "singularity_guard_du")

    def __init__(self, method: str = "DOP853", rtol: float = DEFAULT_RTOL,
                 atol: float = DEFAULT_ATOL, nodes: int = 0, max_step_tu: float = 0.0,
                 singularity_guard_du: "float | None" = None):
        if method not in INTEGRATION_METHODS:
            raise CR3BPModelError(f"method {method!r} not in {INTEGRATION_METHODS}")
        rtol, atol = float(rtol), float(atol)
        if not (math.isfinite(rtol) and rtol > 0.0):
            raise CR3BPModelError(f"rtol: must be finite and > 0, got {rtol!r}")
        if rtol < 100.0 * 2.220446049250313e-16:
            raise CR3BPModelError("rtol: below the DOP853 floor (100*eps ~ 2.2e-14); "
                                  "no integrator can be asked for less")
        if not (math.isfinite(atol) and atol >= 0.0):
            raise CR3BPModelError(f"atol: must be finite and >= 0, got {atol!r}")
        nodes = int(nodes)
        if nodes != 0 and nodes < 2:
            raise CR3BPModelError(f"nodes: 0 (accepted steps) or >= 2, got {nodes}")
        max_step = float(max_step_tu)
        if not (math.isfinite(max_step) and max_step >= 0.0):
            raise CR3BPModelError(f"max_step_tu: must be finite and >= 0, got {max_step_tu!r}")
        if singularity_guard_du is not None:
            g = float(singularity_guard_du)
            if not (math.isfinite(g) and g >= 0.0):
                raise CR3BPModelError("singularity_guard_du: must be finite and >= 0, "
                                      f"got {singularity_guard_du!r}")
        else:
            g = None
        self.method = method
        self.rtol = rtol
        self.atol = atol
        self.nodes = nodes
        self.max_step_tu = max_step
        self.singularity_guard_du = g

    @property
    def integrator_spec(self) -> IntegratorSpec:
        """This configuration as a contract ``IntegratorSpec`` (declared
        tolerances; step counts are recorded where a producer wants them)."""
        return IntegratorSpec(method=self.method, tolerance_rel=self.rtol,
                              tolerance_abs=self.atol)

    def propagate(self, model: CR3BPModel, initial_state: Sequence[float],
                  t0_tu: float, t1_tu: float) -> IntegratedTrajectory:
        """Integrate the 6-state equations of motion (no STM). Returns the
        contract's :class:`~orbitopt.astro.multibody.IntegratedTrajectory` on
        the output grid, sealable straight away with ``to_artifact``."""
        times, states, _stms, _events = self._run(model, initial_state, t0_tu, t1_tu,
                                                  variational=False)
        return IntegratedTrajectory(times_tu=times, states=states, method=self.method)

    def propagate_variational(self, model: CR3BPModel, initial_state: Sequence[float],
                              t0_tu: float, t1_tu: float) -> VariationalTrajectory:
        """Integrate the 42-state variational system from ``Phi(t0) = I``, so
        the stored blocks are ``Phi(t, t0)``. ``Phi(t0) = I`` is not an
        arbitrary choice: it is the normalisation that makes the block a
        state-transition matrix, and the only one under which
        :func:`symplectic_defect` and ``det = 1`` are the statements the
        acceptance criteria make."""
        s0 = _six(initial_state, "initial_state")
        y0 = s0 + tuple(1.0 if i == j else 0.0
                        for i in range(STATE_DIM) for j in range(STATE_DIM))
        times, states, stms, _events = self._run(model, y0, t0_tu, t1_tu, variational=True)
        return VariationalTrajectory(times_tu=times, states=states, stms=stms,
                                     method=self.method)

    def detect_events(self, model: CR3BPModel, initial_state: Sequence[float],
                      t0_tu: float, t1_tu: float,
                      events: Sequence[str] = ("xy_plane",),
                      terminal: bool = False) -> tuple:
        """Propagate and return the events of ``events`` (names from
        :data:`EVENT_NAMES`) as :class:`EventRecord` objects in time order.
        With ``terminal=True`` the integration stops at the first one, which
        is what a manifold-leg propagation wants; otherwise the whole arc is
        integrated and every crossing is reported.

        The singularity guard outranks a terminal event: if the arc trips the
        guard first, this raises :class:`SingularityGuardTrip` rather than
        reporting a crossing that happened on an invalid arc. A state that
        already sits on an event surface at ``t0_tu`` is reported as a hit at
        that epoch -- the integrator's root finder counts it, and the state
        really is on the plane -- so a section builder that wants strictly
        later crossings filters on ``time_tu``."""
        for name in events:
            if name not in EVENT_NAMES:
                raise CR3BPModelError(f"unknown event {name!r}; EVENT_NAMES: {EVENT_NAMES}")
        times, states, _stms, hits = self._run(model, initial_state, t0_tu, t1_tu,
                                               variational=False, events=tuple(events),
                                               terminal_events=bool(terminal))
        del times, states
        return hits

    # -- internals ----------------------------------------------------------

    def _guard_for(self, model: CR3BPModel) -> float:
        return model.singularity_guard_du if self.singularity_guard_du is None \
            else self.singularity_guard_du

    def _run(self, model: CR3BPModel, y0: Sequence[float], t0_tu: float, t1_tu: float,
             variational: bool, events: tuple = (), terminal_events: bool = False):
        from scipy.integrate import solve_ivp  # optional dependency, lazily bound

        if not isinstance(model, CR3BPModel):
            raise CR3BPModelError("CR3BPIntegrator propagates a CR3BPModel, got "
                                  f"{type(model).__name__}")
        t0, t1 = float(t0_tu), float(t1_tu)
        if not (math.isfinite(t0) and math.isfinite(t1)):
            raise CR3BPModelError(f"t0_tu/t1_tu must be finite, got {t0_tu!r}/{t1_tu!r}")
        if t1 <= t0:
            raise CR3BPModelError(f"t1_tu={t1} must be later than t0_tu={t0}: the contract "
                                  "time axis is non-decreasing")
        y = tuple(_real(v, f"initial_state[{i}]") for i, v in enumerate(y0))
        want = VARIATIONAL_DIM if variational else STATE_DIM
        if len(y) != want:
            where = "initial variational state" if variational else "initial state"
            raise CR3BPModelError(f"{where}: expected {want} numbers, got {len(y)}")
        guard = self._guard_for(model)
        r_min = min(model.primary_distances(y[:3]))
        if guard > 0.0 and r_min < guard:
            raise SingularityGuardTrip(f"initial state is {r_min:.6g} DU from a primary, "
                                       f"inside the {guard:.6g} DU guard",
                                       time_tu=t0, r_min_du=r_min, guard_du=guard)

        def rhs(t, s):  # solve_ivp hands back its own dtype; keep it opaque
            return variational_rhs(s, model.mu) if variational \
                else equations_of_motion(s[:STATE_DIM], model.mu)

        def make_event(fn, is_guard):
            def event(t, s):
                value = fn(s[:STATE_DIM])
                return value - guard if is_guard else value
            event.terminal = bool(is_guard or terminal_events)
            event.direction = -1.0 if is_guard else 0.0
            return event

        # the guard, when armed, is always slot 0, so user events shift by one
        guard_slot = 0 if guard > 0.0 else None
        funs = []
        if guard_slot is not None:
            funs.append(make_event(lambda s: min(model.primary_distances(s[:3])), True))
        for name in events:
            funs.append(make_event(event_function(name, model.mu), False))
        offset = 1 if guard_slot is not None else 0

        kwargs = {"method": self.method, "rtol": self.rtol, "atol": self.atol,
                  "dense_output": False}
        if self.max_step_tu > 0.0:
            kwargs["max_step"] = self.max_step_tu
        if self.nodes:
            n = self.nodes - 1
            grid = [t0 + (t1 - t0) * i / n for i in range(self.nodes)]
            grid[0], grid[-1] = t0, t1  # rounding must not push a node outside t_span
            kwargs["t_eval"] = grid
        if funs:
            kwargs["events"] = funs
        sol = solve_ivp(rhs, (t0, t1), list(y), **kwargs)
        if sol.status == 1:
            self._raise_or_stop(sol, model, guard, guard_slot, events, offset,
                                terminal_events)
        elif sol.status != 0:
            raise CR3BPModelError(f"{self.method} could not integrate "
                                  f"[{t0}, {t1}] TU: {sol.message}")

        # reported in time order (name breaks an epoch tie), so a consumer can
        # walk one merged sequence instead of one per event
        hits = tuple(sorted((EventRecord(
                                name=name,
                                time_tu=float(sol.t_events[offset + k][j]),
                                state=tuple(float(v)
                                            for v in sol.y_events[offset + k][j][:STATE_DIM]))
                            for k, name in enumerate(events)
                            for j in range(len(sol.t_events[offset + k]))),
                            key=lambda h: (h.time_tu, h.name)))
        times = tuple(float(v) for v in sol.t)
        states = tuple(tuple(float(v) for v in sol.y[:STATE_DIM, i])
                       for i in range(sol.y.shape[1]))
        stms = tuple(tuple(float(v) for v in sol.y[STATE_DIM:, i])
                     for i in range(sol.y.shape[1])) if variational else ()
        return times, states, stms, hits

    def _raise_or_stop(self, sol, model, guard, guard_slot, events, offset, terminal_events):
        """A terminal event fired. The guard outranks everything: an arc that
        touched a primary is invalid whatever else it did. A user event only
        ends the arc when ``terminal`` was asked for; otherwise an early stop
        is a contradiction we refuse rather than a truncated trajectory."""
        if guard_slot is not None and len(sol.t_events[guard_slot]):
            t_hit = float(sol.t_events[guard_slot][0])
            s_hit = tuple(float(v) for v in sol.y_events[guard_slot][0][:STATE_DIM])
            r_min = min(model.primary_distances(s_hit[:3]))
            raise SingularityGuardTrip(
                f"propagation stopped at t={t_hit:.9g} TU: the trajectory came within "
                f"{r_min:.6g} DU of a primary, inside the {guard:.6g} DU guard",
                time_tu=t_hit, r_min_du=float(r_min), guard_du=float(guard))
        if not terminal_events:
            raise CR3BPModelError(f"{self.method} stopped early at "
                                  f"t={float(sol.t[-1]):.9g} TU: {sol.message}")
        return None


__all__ = [
    "VARIATIONAL_DIM", "INTEGRATION_METHODS", "DEFAULT_RTOL", "DEFAULT_ATOL",
    "DEFAULT_SINGULARITY_GUARD_DU", "EVENT_NAMES",
    "CR3BPModelError", "SingularityGuardTrip",
    "pseudo_potential", "pseudo_potential_gradient", "pseudo_potential_hessian",
    "equations_of_motion", "eom_jacobian", "variational_rhs",
    "symplectic_form", "symplectic_defect", "stm_determinant",
    "jacobi_constant", "jacobi_drift",
    "event_xy_plane", "event_xz_plane", "event_yz_plane", "primary_apse_rate",
    "event_function", "EventRecord",
    "CR3BPModel", "VariationalTrajectory", "CR3BPIntegrator",
]
