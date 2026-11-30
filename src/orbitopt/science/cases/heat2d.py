"""Steady 2-D conduction with a heterogeneous conductivity on an FDM mesh ladder (E15C-03 case).

``-div(k grad T) = f`` on the unit square with ``T = T_wall`` on every wall,
where the conductivity field is

``k(x, y) = K0 (1 + b cos(2 pi x) sin(2 pi y))``

and the source ``f`` is *manufactured* from the closed-form field

``T*(x, y) = T_wall + A x(1-x) y(1-y) + B sin(pi x) sin(pi y)``

by ``f = -div(k grad T*)``, which is analytic. The continuum solution is ``T*``
whatever the inputs are, so the independent reference is the closed form itself
— obtained by direct integration of the declared field, a method with nothing
in common with the finite-difference rungs — and the fidelity ladder is the
mesh: each rung assembles the conservative five-point scheme with face
conductivities taken from the closed-form ``k`` at the cell faces and
factorises the matrix afresh per evaluation (``scipy.sparse.linalg.splu``), so
a rung's cost is the solve, not a declared constant. The heterogeneity ``b``
varies the coefficient contrast, and with it the fill-in of the factorisation:
a real cost knob that leaves the truth at the checked point untouched.

The point of this case is the cost regime E15-10 lacked: its top rung is a
fifty-thousand-unknown sparse factorisation measured in hundreds of
milliseconds, some seventy times the coarse rung, where the
``e15.heat-1d-phase`` ladder's whole run fit inside a millisecond and GP
fitting dominated the campaign wall clock. The tolerance on the checked outputs
is sized to the coarsest rung's ``O(h^2)`` error at the worst inputs of the
optimisation window, so every rung passes and the finer rungs pass by their own
measured margin; ``flux_left`` reports the wall gradient, whose one-sided
difference error the coarse rung cannot share a tolerance with (the
``e15.heat-1d-phase`` precedent), and is not part of the reference values.

``T_wall``, ``A`` and ``B`` move the closed-form mid value linearly
(``T*(0.5, 0.5) = T_wall + A/16 + B``); ``b`` leaves that truth untouched and
moves only the cost of the solve a little (coefficient contrast, hence
fill-in) — the input structure an expensive-simulation campaign really has.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ..contract import IOField, ReferenceSolution, SimulationModel, Tolerance
from ..cost import ComputeMeasure, CostEstimate
from ..errors import ContractError
from ..registry import Evaluation, ExperimentCase, register

K0_W_M_K = 5.0
"""Reference conductivity of the field, fixed: the ladder needs a fixed physics to refine."""

LADDER_NODES = {"fdm-coarse": 16, "fdm-mid": 64, "fdm-fine": 128}
"""Cells per side per rung: fidelity is the mesh; measured wall cost rises super-linearly with it."""

TOLERANCE_K = 4.0
"""Absolute tolerance on the checked outputs: ~1.5x the coarse (16-cell) rung's window-worst error, 2.75 K."""


def coefficient(x, y, b: float):
    """The closed-form conductivity ``k(x, y)`` in W/(m K) at points or arrays of points."""
    return K0_W_M_K * (1.0 + b * np.cos(2.0 * math.pi * x) * np.sin(2.0 * math.pi * y))


def analytic(inputs: dict) -> dict:
    """The manufactured solution itself, its area mean, and its wall gradient at ``(0, 0.5)``."""
    t_wall, a, b_amp, b_het = inputs["T_wall"], inputs["A"], inputs["B"], inputs["b"]
    return {
        "T_center": t_wall + a / 16.0 + b_amp,
        "T_mean": t_wall + a / 36.0 + b_amp * 4.0 / math.pi ** 2,
        # -k(0, 1/2) dT*/dx(0, 1/2); sin(2 pi * 1/2) = 0, so k(0, 1/2) = K0 exactly.
        "flux_left": -(K0_W_M_K * (a * (1.0 - 0.0) * 0.25 + b_amp * math.pi * 1.0)),
    }


def source_field(x, y, a: float, b_amp: float, b_het: float):
    """The manufactured source ``f = -div(k grad T*)`` at points or arrays of points."""
    lap = (-2.0 * a * (y * (1.0 - y) + x * (1.0 - x))
           - 2.0 * math.pi ** 2 * b_amp * np.sin(math.pi * x) * np.sin(math.pi * y))
    grad_x = a * (1.0 - 2.0 * x) * y * (1.0 - y) + b_amp * math.pi * np.cos(math.pi * x) * np.sin(math.pi * y)
    grad_y = a * x * (1.0 - x) * (1.0 - 2.0 * y) + b_amp * math.pi * np.sin(math.pi * x) * np.cos(math.pi * y)
    grad_k_x = -K0_W_M_K * b_het * 2.0 * math.pi * np.sin(2.0 * math.pi * x) * np.sin(2.0 * math.pi * y)
    grad_k_y = K0_W_M_K * b_het * 2.0 * math.pi * np.cos(2.0 * math.pi * x) * np.cos(2.0 * math.pi * y)
    return -(coefficient(x, y, b_het) * lap + grad_k_x * grad_x + grad_k_y * grad_y)


def _assemble(n: int, b_het: float) -> sparse.csc_matrix:
    """The conservative five-point matrix of the ``n x n`` mesh, unknowns ordered ``i * m + j``."""
    m = n - 1
    h = 1.0 / n
    x = np.arange(1, n) * h                                   # interior node centres
    w = coefficient((np.arange(1, n) - 0.5)[:, None] * h, x[None, :], b_het) / h ** 2
    e = coefficient((np.arange(1, n) + 0.5)[:, None] * h, x[None, :], b_het) / h ** 2
    s = coefficient(x[:, None], (np.arange(1, n) - 0.5)[None, :] * h, b_het) / h ** 2
    nn = coefficient(x[:, None], (np.arange(1, n) + 0.5)[None, :] * h, b_het) / h ** 2
    # The walls are grid lines (nodes at i*h, walls at 0 and 1), so the wall-adjacent faces carry
    # the conductance evaluated AT THE WALL, one full step from the node — not the half-step doubling.
    w[0, :] = coefficient(np.zeros(m), x, b_het) / h ** 2
    e[-1, :] = coefficient(np.ones(m), x, b_het) / h ** 2
    s[:, 0] = coefficient(x, np.zeros(m), b_het) / h ** 2
    nn[:, -1] = coefficient(x, np.ones(m), b_het) / h ** 2
    diag = w + e + s + nn
    idx = np.arange(m * m).reshape(m, m)

    rows, cols, data = [idx.ravel()], [idx.ravel()], [diag.ravel()]
    # One entry pair per interior face, at that face's conductance: w/e couple along x (idx +- m),
    # s/nn along y (idx +- 1). Wall-adjacent faces stay diagonal-only, matched by _boundary_terms.
    p = idx[:-1].ravel()                                      # nodes whose +x neighbour is interior
    rows += [p, p + m]
    cols += [p + m, p]
    data += [-e[:-1].ravel(), -e[:-1].ravel()]
    p = idx[:, :-1].ravel()                                   # nodes whose +y neighbour is interior
    rows += [p, p + 1]
    cols += [p + 1, p]
    data += [-nn[:, :-1].ravel(), -nn[:, :-1].ravel()]
    return sparse.coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(m * m, m * m)).tocsc()


def _boundary_terms(n: int, b_het: float, t_wall: float) -> np.ndarray:
    """The Dirichlet rhs contribution: the wall sits on the grid line, one step from its node."""
    m = n - 1
    h = 1.0 / n
    x = np.arange(1, n) * h
    rhs = np.zeros(m * m)
    west_east = t_wall * coefficient(np.zeros(m), x, b_het) / h ** 2   # k(1, y) = k(0, y) for this field
    south_north = t_wall * coefficient(x, np.zeros(m), b_het) / h ** 2  # sin(0) = sin(2 pi) = 0: both walls K0
    rhs[:m] += west_east
    rhs[-m:] += west_east
    rhs[::m] += south_north
    rhs[m - 1::m] += south_north
    return rhs


def evaluate(inputs: dict, fidelity: str) -> Evaluation:
    """Assemble and factorise the rung's solve; the contract's units are SI, so no conversion happens."""
    if fidelity not in LADDER_NODES:
        raise ContractError(f"heat-2d-steady evaluates on the ladder {sorted(LADDER_NODES)}, not {fidelity!r}")
    t_wall, a, b_amp, b_het = inputs["T_wall"], inputs["A"], inputs["B"], inputs["b"]
    n = LADDER_NODES[fidelity]
    m = n - 1
    h = 1.0 / n
    x = np.arange(1, n) * h
    rhs = source_field(x[:, None], x[None, :], a, b_amp, b_het).ravel() + _boundary_terms(n, b_het, t_wall)
    field = splu(_assemble(n, b_het)).solve(rhs).reshape(m, m)
    c = n // 2 - 1
    # The area mean needs the wall values too: composite trapezoid over the full grid,
    # boundary rows and columns carrying t_wall (the four corners contribute one t_wall*h^2 in total).
    edges = 0.5 * (field[0, :].sum() + field[-1, :].sum() + field[:, 0].sum() + field[:, -1].sum())
    t_mean = float((field.sum() + edges + t_wall) * h ** 2)
    flux_left = -float(coefficient(0.0, (c + 1) * h, b_het)) * (-3.0 * t_wall + 4.0 * field[0, c]
                                                                - field[1, c]) / (2.0 * h)
    return Evaluation({"T_center": float(field[c, c]), "T_mean": t_mean, "flux_left": flux_left},
                      ComputeMeasure("grid_points", float(m * m)))


CANONICAL = {"T_wall": 300.0, "A": 800.0, "B": 15.0, "b": 0.3}
"""The reference's canonical inputs."""


def compute_reference() -> ReferenceSolution:
    """Recompute the closed-form reference at the canonical inputs."""
    values = analytic(dict(CANONICAL))
    return ReferenceSolution(
        method="analytical",
        inputs={name: {"value": value, "unit": unit} for name, unit, value in (
            ("T_wall", "K", CANONICAL["T_wall"]), ("A", "K", CANONICAL["A"]),
            ("B", "K", CANONICAL["B"]), ("b", "1", CANONICAL["b"]))},
        values={"T_center": values["T_center"], "T_mean": values["T_mean"]},
        tolerance=Tolerance(absolute=TOLERANCE_K, relative=1e-8),
        reproduce="-div(k grad T*) = f holds by construction for the closed-form T*, so the reference is "
                  "T* itself: T_center = T_wall + A/16 + B and T_mean = T_wall + A/36 + 4 B/pi^2 by direct "
                  "integration, with no discretisation and nothing in common with the finite-difference "
                  "rungs. The tolerance is sized to the O(h^2) error of the 16-cell rung at the worst "
                  "inputs of the optimisation window, so every rung passes and the finer rungs pass by "
                  "their own measured margin; flux_left reports a one-sided wall-gradient estimate whose "
                  "coarse-rung error the checked outputs cannot share a tolerance with.")


CONTRACT = SimulationModel(
    model_id="e15c.heat-2d-steady", title="Steady 2-D conduction, heterogeneous conductivity, FDM mesh ladder",
    fidelities=("fdm-coarse", "fdm-mid", "fdm-fine"), reference_fidelity="analytical",
    checkable=("fdm-coarse", "fdm-mid", "fdm-fine"),
    inputs=(IOField("T_wall", "K", "continuous", 280.0, 320.0, "wall temperature on all four walls"),
            IOField("A", "K", "continuous", 0.0, 1600.0, "parabolic bulge amplitude of the manufactured field"),
            IOField("B", "K", "continuous", -30.0, 60.0, "fundamental-mode bump amplitude of the field"),
            IOField("b", "1", "continuous", 0.0, 0.9, "conductivity heterogeneity: costs the solve, not the truth")),
    outputs=(IOField("T_center", "K", "continuous", None, None, "temperature at the square's centre"),
             IOField("T_mean", "K", "continuous", None, None, "area-mean temperature"),
             IOField("flux_left", "W/m^2", "continuous", None, None, "wall heat flux at x = 0, y = 1/2 (second-order)")),
    cost=CostEstimate(0.015, ComputeMeasure("grid_points", float(LADDER_NODES["fdm-mid"] - 1) ** 2)),
    reference=compute_reference(),
    description="One conservative five-point scheme assembled and factorised afresh at 16, 64 and 128 cells per "
                "side: fidelity is the mesh, cost is the fresh factorisation (super-linear in the unknowns), "
                "error falls at O(h^2); closed-form reference on T_center and T_mean at a tolerance sized to "
                "the coarsest rung.")

CASE = register(ExperimentCase(CONTRACT, evaluate, compute_reference))
