"""A straight fin radiating to deep space with temperature-dependent conductivity (E15C-06 case).

The fin is the task's non-analytical benchmark: ``d/dX[(1 + beta*theta) dtheta/dX] -
M^2 (theta + R theta^4) = 0`` on ``[0, 1]`` with ``theta(0) = 1`` and zero gradient at
the tip ``theta'(1) = 0``. Nothing here has a closed form: the conductivity varies
with the solution itself, the loss law is mixed linear-plus-radiative, and the tip
temperature is neither an elementary function of the inputs nor a perturbation of
one. That is the point — every other E15 case is a manufactured or quadrature
problem whose exact solution is known, which is exactly what made their feature
studies leak-capable (see :mod:`orbitopt.science.physics_features.leakage`).

The model is a conservative node-centred finite-volume solve with Newton iteration
on a banded Jacobian, second-order convergent on the grid (the canonical tip error
falls 4x per grid halving). The reference is independent of it in kind, not just in
parameters: a shooting integration of the same equation written in conservative
state ``(theta, q = k dtheta/dX)`` with DOP853, the base flux found by Brent
bracketing, and a ``theta = 0`` terminal event that rejects the non-physical cold
branch the shooting problem also possesses. The reference tolerance below carries
the coarsest checkable grid's discretisation error (measured: 1.6e-5 on the tip,
4.3e-4 relative on the base flux at the canonical inputs, against bounds of
2.7e-3 and 1.4e-2).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import brentq

from ..contract import IOField, ReferenceSolution, SimulationModel, Tolerance
from ..cost import ComputeMeasure, CostEstimate
from ..errors import ContractError
from ..registry import Evaluation, ExperimentCase, register

BETA_LO, BETA_HI = 0.05, 2.5
"""Declared range of the conductivity-temperature coefficient beta (dimensionless)."""
RADIATION_LO, RADIATION_HI = 0.1, 8.0
"""Declared range of the radiation parameter R = epsilon*sigma*T_base^3 / h_conv."""
FIN_PARAMETER_LO, FIN_PARAMETER_HI = 0.5, 40.0
"""Declared range of the squared fin parameter M^2 = 2hL^2/(tK_base)."""
CANONICAL_INPUTS = {"beta": 0.8, "radiation": 1.5, "fin_parameter": 6.0}
"""The canonical design the reference solution stands at."""
FIDELITY_NODES = {"fvm-2nd": 120, "fvm-fine": 480}
"""Grid nodes per fidelity level, node-centred cells from base to tip."""

_NEWTON_ITERATIONS = 60
_NEWTON_TOLERANCE = 1e-13
_RESIDUAL_CEILING = 1e-6


def _sech_guess(beta: float, radiation: float, m2: float, x: np.ndarray) -> np.ndarray:
    """Linear-fin profile with the loss law frozen at a mid-film temperature: the Newton start."""
    m_lin = math.sqrt(m2 * (1.0 + 4.0 * radiation) / (1.0 + 0.5 * beta))
    return np.cosh(m_lin * (1.0 - x)) / np.cosh(m_lin)


def _residual(t: np.ndarray, h: float, beta: float, m2: float, radiation: float) -> np.ndarray:
    """Cell-integrated residual; the boundary node carries a half cell of surface loss."""
    hh = 1.0 / (h * h)
    n = t.size - 1
    r = np.empty(n + 1)
    r[0] = t[0] - 1.0
    kf = 1.0 + beta * 0.5 * (t[:-1] + t[1:])
    r[1:n] = (kf[1:n] * (t[2:n + 1] - t[1:n]) - kf[0:n - 1] * (t[1:n] - t[0:n - 1])) * hh \
             - m2 * (t[1:n] + radiation * t[1:n] ** 4)
    r[n] = -kf[n - 1] * (t[n] - t[n - 1]) / h - m2 * (t[n] + radiation * t[n] ** 4) * (0.5 * h)
    return r


def _banded_jacobian(t: np.ndarray, h: float, beta: float, m2: float, radiation: float) -> np.ndarray:
    """Tridiagonal Jacobian of :func:`_residual` in LAPACK banded storage."""
    hh = 1.0 / (h * h)
    n = t.size - 1
    dkf = 0.5 * beta
    kf = 1.0 + beta * 0.5 * (t[:-1] + t[1:])
    dia = np.zeros(n + 1)
    low = np.zeros(n + 1)
    upp = np.zeros(n + 1)
    dia[0] = 1.0
    for j in range(1, n):
        low[j] = (kf[j - 1] - dkf * (t[j] - t[j - 1])) * hh
        dia[j] = (-(kf[j] + kf[j - 1]) + dkf * ((t[j + 1] - t[j]) - (t[j] - t[j - 1]))) * hh \
                 - m2 * (1.0 + 4.0 * radiation * t[j] ** 3)
        upp[j] = (kf[j] + dkf * (t[j + 1] - t[j])) * hh
    low[n] = (kf[n - 1] - dkf * (t[n] - t[n - 1])) / h
    dia[n] = -(kf[n - 1] + dkf * (t[n] - t[n - 1])) / h - m2 * (1.0 + 4.0 * radiation * t[n] ** 3) * (0.5 * h)
    ab = np.zeros((3, n + 1))
    ab[1] = dia
    ab[0, 1:] = upp[:-1]
    ab[2, :-1] = low[1:]
    return ab


def solve_fvm(inputs_si, n: int) -> tuple[float, float]:
    """The model's own solve: Newton on the banded FVM system at ``n`` cells, tip and base flux out."""
    beta = float(inputs_si["beta"])
    radiation = float(inputs_si["radiation"])
    m2 = float(inputs_si["fin_parameter"])
    if n < 4:
        raise ContractError(f"fin-radiative needs at least 4 cells, got {n}")
    h = 1.0 / n
    t = _sech_guess(beta, radiation, m2, np.linspace(0.0, 1.0, n + 1))
    for _ in range(_NEWTON_ITERATIONS):
        step = solve_banded((1, 1), _banded_jacobian(t, h, beta, m2, radiation),
                            -_residual(t, h, beta, m2, radiation))
        t = t + step
        if np.max(np.abs(step)) < _NEWTON_TOLERANCE:
            break
    if np.max(np.abs(_residual(t, h, beta, m2, radiation))) > _RESIDUAL_CEILING:
        raise ContractError("fin-radiative Newton solve did not converge to the residual ceiling")
    tip = float(t[-1])
    base_flux = float(-(1.0 + beta) * (-3.0 * t[0] + 4.0 * t[1] - t[2]) / (2.0 * h))
    return tip, base_flux


def solve_shooting(inputs_si, rtol: float = 1e-12) -> tuple[float, float]:
    """The reference solve: integrate the conservative state, shoot the base flux, reject cold branches."""
    beta = float(inputs_si["beta"])
    radiation = float(inputs_si["radiation"])
    m2 = float(inputs_si["fin_parameter"])

    def rhs(_x: float, y) -> list:
        theta, q = y
        return [q / (1.0 + beta * theta), m2 * (theta + radiation * theta ** 4)]

    def hits_zero(_x, y):
        return y[0]
    hits_zero.terminal = True
    hits_zero.direction = -1

    def tip_residual(s: float) -> float:
        sol = solve_ivp(rhs, [0.0, 1.0], [1.0, -s], method="DOP853", rtol=rtol, atol=1e-14,
                        events=hits_zero)
        return float(sol.y[1, -1])

    s_prev, g_prev = 0.0, tip_residual(0.0)
    bracket: float | None = None
    for s_try in (1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
        g_try = tip_residual(s_try)
        if g_prev * g_try < 0.0:
            bracket = brentq(tip_residual, s_prev, s_try, xtol=1e-14)
            break
        s_prev, g_prev = s_try, g_try
    if bracket is None:
        raise ContractError("fin-radiative shooting found no bracket for the base flux")
    sol = solve_ivp(rhs, [0.0, 1.0], [1.0, -bracket], method="DOP853", rtol=rtol, atol=1e-14,
                    events=hits_zero)
    return float(sol.y[0, -1]), float(bracket)


def evaluate(inputs: dict, fidelity: str) -> Evaluation:
    """FVM solve at the fidelity's grid; SI inputs, outputs as declared."""
    if fidelity not in FIDELITY_NODES:
        raise ContractError(f"fin-radiative solves at {', '.join(FIDELITY_NODES)} only, not {fidelity!r}")
    tip, base_flux = solve_fvm(inputs, FIDELITY_NODES[fidelity])
    cells = FIDELITY_NODES[fidelity] + 1
    return Evaluation({"tip_temperature": tip, "base_flux": base_flux},
                      ComputeMeasure("flop_estimate", 9.0 * cells + 400.0))


def compute_reference() -> ReferenceSolution:
    """The shooting-DOP853 tip and base flux at the canonical design, recomputed on demand."""
    tip, base_flux = solve_shooting(CANONICAL_INPUTS)
    return ReferenceSolution(
        method="shooting-dop853",
        inputs={name: {"value": value, "unit": "1"} for name, value in CANONICAL_INPUTS.items()},
        values={"tip_temperature": tip, "base_flux": base_flux},
        tolerance=Tolerance(absolute=2e-3, relative=3e-3),
        reproduce="integrate dtheta/dX = q/(1+beta*theta), dq/dX = M^2(theta + R*theta^4) with DOP853 at "
                  "rtol=1e-12 from theta(0)=1, q(0)=-s, with a terminal theta=0 event; bisect s so the "
                  "integration reaches X=1 with q=0 (the tip condition q = k*theta' = 0). Independent of the "
                  "model's FVM: a different discretisation of a different form of the same equation. "
                  "Tolerance carries the coarsest checkable grid: measured |tip diff| = 1.6e-5 at n=120 and "
                  "|flux diff| = 1.6e-3 (4.3e-4 relative), second-order convergent to the reference at 16x "
                  "that gap by n=480.")


CONTRACT = SimulationModel(
    model_id="e15.fin-radiative",
    title="Straight fin with temperature-dependent conductivity radiating to deep space",
    fidelities=tuple(FIDELITY_NODES), reference_fidelity="shooting-dop853", checkable=tuple(FIDELITY_NODES),
    inputs=(IOField("beta", "1", "continuous", BETA_LO, BETA_HI,
                    "conductivity-temperature coefficient: k = 1 + beta*theta"),
            IOField("radiation", "1", "continuous", RADIATION_LO, RADIATION_HI,
                    "radiation parameter R: surface loss per unit area is M^2*(theta + R*theta^4)"),
            IOField("fin_parameter", "1", "continuous", FIN_PARAMETER_LO, FIN_PARAMETER_HI,
                    "squared fin parameter M^2: surface loss at base temperature per unit conduction")),
    outputs=(IOField("tip_temperature", "1", "continuous", None, None, "dimensionless fin tip temperature"),
             IOField("base_flux", "1", "continuous", None, None,
                     "base heat input as -k dtheta/dX at the base, in units of M^2*(1+R)")),
    cost=CostEstimate(0.01, ComputeMeasure("flop_estimate", 9.0 * (FIDELITY_NODES["fvm-2nd"] + 1) + 400.0)),
    reference=compute_reference(),
    description="Node-centred conservative FVM, Newton with a banded Jacobian, mixed convective-radiative "
                "surface loss and a conductivity that is a linear function of the solution itself; no closed "
                "form exists for the response, which is why it is the generalization benchmark.")

CASE = register(ExperimentCase(CONTRACT, evaluate, compute_reference))
