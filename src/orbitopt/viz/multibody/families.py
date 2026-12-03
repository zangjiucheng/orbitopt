"""Qt-free planar Lyapunov family continuation around a collinear point.

Nothing in ``orbitopt.astro`` computes orbit families yet, so the
workspace needs its own -- deliberately small and honest about its
range: symmetric planar Lyapunov orbits, which every planar family
member through a collinear point is. A member crosses the x-axis twice
per period with ``vy`` corrections handled by the symmetry, so the state
is fully described by ``(x0, vy0)`` and the half-period ``tau``:

* the orbit starts at ``(x0, 0, 0, 0, vy0, 0)``;
* by symmetry it returns to the axis at half period with ``vy`` back to
  its start value once ``y(tau) = 0`` and ``vx(tau) = 0`` hold;
* those two residuals are driven to zero by Newton in ``(x0, tau)``,
  with the partials taken from the variational STM (``Phi[1][0]``,
  ``Phi[3][0]``) and the EOM at the return point.

The linear seed is the centre-mode eigenvector of the collinear
equilibrium (the imaginary pair of the in-plane linearisation). Families
are then swept by continuing the amplitude knob ``vy0`` geometrically,
warm-starting Newton from the previous member -- the standard predictor
is unnecessary at these modest amplitudes. Monodromy (and the planar /
vertical stability indices the page plots) comes from one full-period
variational propagation of the corrected orbit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from orbitopt.astro.cr3bp import (
    STATE_DIM,
    CR3BPIntegrator,
    equations_of_motion,
    pseudo_potential_hessian,
)
from orbitopt.astro.hill_regions import HillRegionError, collinear_libration_x


class FamilyError(RuntimeError):
    """Newton refused to close an orbit member; the caller reports the
    amplitude at which the family stopped rather than a partial member."""


@dataclass(frozen=True)
class FamilyMember:
    """One corrected periodic orbit: enough numbers to redraw it, to
    classify it and to re-run the correction deterministically."""

    point: str
    amplitude_vy: float
    x0: float
    tau_tu: float
    period_tu: float
    closure: float
    excursion_du: float
    planar_index: float
    vertical_index: float
    eigenvalues: tuple
    times_tu: tuple
    states: tuple
    monodromy: tuple

    def to_document(self) -> dict:
        return {
            "point": self.point,
            "amplitude_vy": self.amplitude_vy,
            "x0": self.x0,
            "tau_tu": self.tau_tu,
            "period_tu": self.period_tu,
            "closure": self.closure,
            "excursion_du": self.excursion_du,
            "planar_index": self.planar_index,
            "vertical_index": self.vertical_index,
            "eigenvalues": [[v.real, v.imag] for v in self.eigenvalues],
        }


def _linear_centre_mode(model, x_l: float) -> tuple:
    """``(omega, kappa)`` of the in-plane centre mode: an axis-crossing
    state ``(x_l + dx, 0, 0, 0, vy0, 0)`` is in the linear centre family
    when ``dx = -2 vy0 / (omega^2 + Uxx)`` and the quarter-ish return time
    is pi / omega. ``Uxy = Uxz = 0`` on the axis, so the mode decouples."""
    hess = pseudo_potential_hessian(x_l, 0.0, 0.0, model.mu)
    u_xx = hess[0][0]
    u_zz = hess[2][2]
    b = 4.0 - u_xx - u_zz
    disc = b * b - 4.0 * u_xx * u_zz
    root = math.sqrt(disc)
    u_hi = 0.5 * (-b + root)
    u_lo = 0.5 * (-b - root)
    lam_sq, minus_omega_sq = (u_hi, u_lo) if u_hi >= u_lo else (u_lo, u_hi)
    if minus_omega_sq >= 0.0 or lam_sq <= 0.0:
        raise FamilyError("collinear point has no in-plane centre mode")
    omega = math.sqrt(-minus_omega_sq)
    kappa = 2.0 / (omega * omega + u_xx)
    return omega, kappa


def _correct(model, integrator, point, x_l, vy0, x0_guess, tau_guess, tol=1.0e-12):
    """Newton on ``(x0, tau)`` for residuals ``y(tau) = 0``, ``vx(tau) = 0``.

    Partials: d(residual)/d(x0) is column 0 of the STM at ``tau`` (rows
    ``y``, ``vx``), d(residual)/d(tau) is the EOM derivative there.
    """
    x0, tau = float(x0_guess), float(tau_guess)
    for _ in range(40):
        traj = integrator.propagate_variational(model, (x0, 0.0, 0.0, 0.0, vy0, 0.0),
                                                0.0, tau)
        stm = traj.stms[-1]
        end = traj.states[-1]
        g1, g2 = end[1], end[3]
        if abs(g1) < tol and abs(g2) < tol:
            return x0, tau, stm, traj
        j11, j21 = stm[1 * STATE_DIM + 0], stm[3 * STATE_DIM + 0]
        accel = equations_of_motion(end, model.mu)
        j12, j22 = accel[1], accel[3]
        det = j11 * j22 - j21 * j12
        if not math.isfinite(det) or abs(det) < 1.0e-300:
            raise FamilyError(f"Newton Jacobian singular near {point} at amplitude {vy0:g}")
        dx0 = -(g1 * j22 - g2 * j12) / det
        dtau = -(j11 * g2 - j21 * g1) / det
        dx0 = max(-0.5 * abs(x0) - 0.05, min(0.5 * abs(x0) + 0.05, dx0))
        dtau = max(-0.5 * tau, min(0.5 * tau, dtau))
        x0 += dx0
        tau += dtau
        if x0 <= -1.0 + 1.0e-6 or tau <= 0.0:
            raise FamilyError(f"Newton stepped off the model near {point}")
    raise FamilyError(f"Newton did not close the {point} orbit at amplitude {vy0:g}")


def _stability(integrator, model, state0, period):
    """Monodromy over one full period and the two stability indices.

    A planar orbit's monodromy is block diagonal: the 4x4 in-plane block
    carries ``{1, 1, lambda, 1/lambda}`` and the 2x2 vertical block
    ``{lambda_z, 1/lambda_z}``. Each index is ``trace/2 - 1`` of its
    block, so ``|index| < 1`` means the pair sits on the unit circle."""
    traj = integrator.propagate_variational(model, state0, 0.0, period)
    m = traj.stms[-1]
    planar = [m[r * STATE_DIM + c] for r in (0, 1, 3, 4) for c in (0, 1, 3, 4)]
    m_p = [[planar[r * 4 + c] for c in range(4)] for r in range(4)]
    tr_p = m_p[0][0] + m_p[1][1] + m_p[2][2] + m_p[3][3]
    m_z = (m[2 * STATE_DIM + 2], m[2 * STATE_DIM + 5],
           m[5 * STATE_DIM + 2], m[5 * STATE_DIM + 5])
    tr_z = m_z[0] + m_z[3]
    return m, 0.5 * tr_p - 1.0, 0.5 * tr_z - 1.0


def _eigenvalues(m):
    import numpy

    return tuple(numpy.linalg.eigvals([[m[r * STATE_DIM + c] for c in range(STATE_DIM)]
                                       for r in range(STATE_DIM)]))


def planar_lyapunov_family(model, point: str, amplitude0: float, factor: float,
                           count: int, *, rtol: float, atol: float,
                           sample_nodes: int = 97) -> tuple:
    """``count`` members of the planar Lyapunov family at ``point``,
    starting at axis-crossing ``vy0 = amplitude0`` and stepping by
    ``factor``. Raises :class:`FamilyError` if a member will not close."""
    if point not in ("L1", "L2", "L3"):
        raise FamilyError(f"planar_lyapunov_family: {point!r} is not collinear")
    integrator = CR3BPIntegrator(rtol=rtol, atol=atol)
    sample_integrator = CR3BPIntegrator(rtol=rtol, atol=atol, nodes=sample_nodes)
    try:
        x_l = collinear_libration_x(point, model.mu)
    except HillRegionError as exc:
        raise FamilyError(str(exc)) from exc
    omega, kappa = _linear_centre_mode(model, x_l)
    members = []
    vy0 = float(amplitude0)
    warm = None
    for _ in range(max(1, int(count))):
        seed_x = x_l - kappa * vy0
        seed_tau = math.pi / omega
        if warm is not None:
            seed_x, seed_tau = warm
        x0, tau, _stm, _traj = _correct(model, integrator, point, x_l, vy0, seed_x, seed_tau)
        state0 = (x0, 0.0, 0.0, 0.0, vy0, 0.0)
        period = 2.0 * tau
        m, s_planar, s_vertical = _stability(integrator, model, state0, period)
        closed = integrator.propagate(model, state0, 0.0, period)
        gap = max(abs(a - b) for a, b in zip(closed.states[0], closed.states[-1]))
        orbit = sample_integrator.propagate(model, state0, 0.0, period)
        xs = [s[0] for s in orbit.states]
        members.append(FamilyMember(
            point=point, amplitude_vy=vy0, x0=x0, tau_tu=tau, period_tu=period,
            closure=gap, excursion_du=max(xs) - min(xs),
            planar_index=s_planar, vertical_index=s_vertical,
            eigenvalues=_eigenvalues(m), times_tu=orbit.times_tu,
            states=orbit.states, monodromy=m))
        warm = (x0, tau)
        vy0 *= float(factor)
    return tuple(members)
