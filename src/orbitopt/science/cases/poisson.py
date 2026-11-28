"""Poisson's equation on the unit square with a manufactured sinusoidal solution (E15-01 case 3).

The model solves ``u_xx + u_yy = f`` with ``u = 0`` on the boundary of
``[0, 1] m x [0, 1] m`` for the manufactured forcing
``f = -2 pi^2 sin(pi x) sin(pi y)``, using the five-point Laplacian and a
direct eigenfunction (discrete sine transform) solve, at ``n`` interior points
per side. The reference is the exact ``u = sin(pi x) sin(pi y)`` at the grid's
centre; the reference tolerance carries the ``O(h^2)`` discretisation error,
and the model additionally reports its discrete residual, which is not
comparable to the continuous reference and therefore not part of it.
"""

from __future__ import annotations

import math

from ..contract import IOField, ReferenceSolution, SimulationModel, Tolerance
from ..errors import ContractError
from ..cost import ComputeMeasure, CostEstimate
from ..registry import Evaluation, ExperimentCase, register

DOMAIN_SIDE_M = 1.0
"""The physical side length of the square, in metres: coordinates are fractions of it."""


def forcing(x: float, y: float) -> float:
    """The manufactured right-hand side, in ``1/m^2``."""
    return -2.0 * math.pi ** 2 * math.sin(math.pi * x) * math.sin(math.pi * y)


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    n = len(a)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        ai = a[i]
        outi = out[i]
        for k in range(n):
            aik = ai[k]
            if aik:
                bk = b[k]
                for j in range(n):
                    outi[j] += aik * bk[j]
    return out


def _transpose(a: list[list[float]]) -> list[list[float]]:
    return [list(row) for row in zip(*a)]


def evaluate(inputs: dict, fidelity: str) -> Evaluation:
    """Solve the discrete Poisson problem directly by sine transform; SI inputs, outputs as declared."""
    if fidelity != "dst-direct":
        raise ContractError(f"poisson-unit-square solves at dst-direct only, not {fidelity!r}")
    n = int(inputs["n"])
    h = DOMAIN_SIDE_M / (n + 1)
    s = math.pi / (n + 1)
    sine = [[math.sin((i + 1) * (j + 1) * s) for j in range(n)] for i in range(n)]
    coords = [((i + 1) * h) / DOMAIN_SIDE_M for i in range(n)]
    fmat = [[forcing(coords[i], coords[j]) for j in range(n)] for i in range(n)]
    lam = [4.0 / (h * h) * math.sin((j + 1) * s / 2.0) ** 2 for j in range(n)]
    f_hat = _matmul(_matmul(sine, fmat), _transpose(sine))
    u_hat = [[-f_hat[i][j] / (lam[i] + lam[j]) for j in range(n)] for i in range(n)]
    scale = (2.0 / (n + 1)) ** 2
    u = [[scale * v for v in row] for row in _matmul(_matmul(sine, u_hat), _transpose(sine))]
    residual = 0.0
    for i in range(n):
        for j in range(n):
            lap = ((u[i - 1][j] if i else 0.0) + (u[i + 1][j] if i < n - 1 else 0.0)
                   + (u[i][j - 1] if j else 0.0) + (u[i][j + 1] if j < n - 1 else 0.0) - 4.0 * u[i][j]) / (h * h)
            residual = max(residual, abs(lap - fmat[i][j]))
    c = (n - 1) // 2
    return Evaluation({"u_center": u[c][c], "residual_max": residual},
                      ComputeMeasure("flop_estimate", 4.0 * n ** 3 + 6.0 * n ** 2))


def compute_reference() -> ReferenceSolution:
    """The exact solution value at the grid centre for the canonical 31-point grid."""
    n = 31
    centre = ((n - 1) // 2 + 1) / (n + 1)
    exact = math.sin(math.pi * centre) ** 2
    return ReferenceSolution(
        method="analytical",
        inputs={"n": {"value": n, "unit": "1"}},
        values={"u_center": exact},
        tolerance=Tolerance(absolute=0.02, relative=0.02),
        reproduce="the manufactured forcing is built so u = sin(pi x) sin(pi y) solves the continuous problem "
                  "exactly; at the canonical 31-point grid its centre node sits at x = y = 0.5, where u = 1. "
                  "Tolerance carries the O(h^2) five-point discretisation error (relative eigenvalue error "
                  "pi^2 h^2 / 24 ~ 1e-3 at n = 31).")


CONTRACT = SimulationModel(
    model_id="e15.poisson-unit-square", title="Manufactured Poisson solve on the unit square, direct DST",
    fidelities=("dst-direct",), reference_fidelity="analytical", checkable=("dst-direct",),
    inputs=(IOField("n", "1", "integer", 5, 128, "interior grid points per side"),),
    outputs=(IOField("u_center", "1", "continuous", None, None, "the solved field at the grid centre"),
             IOField("residual_max", "1/m^2", "continuous", None, None, "max discrete residual of the solve")),
    cost=CostEstimate(0.05, ComputeMeasure("flop_estimate", 4.0 * 31 ** 3 + 6.0 * 31 ** 2)),
    reference=compute_reference(),
    description="Five-point Laplacian, direct sine-transform solve, manufactured sinusoidal solution; only "
                "u_center is checked (residual_max is a discrete quantity the continuous reference cannot speak to).")

CASE = register(ExperimentCase(CONTRACT, evaluate, compute_reference))
