r"""Steady non-linear 2-D conduction in a patterned composite panel, on an FDM mesh ladder (E15C-11 case).

``-div(k grad T) = f`` on the unit square with ``T = T_wall`` on every wall, and a conductivity that
is modulated in space *and* stiffened by its own temperature,

``k(x, y, T) = K0 (1 + gamma cos(2 pi x) cos(2 pi y)) (1 + beta (T - T_wall) / DELTA_K)``

against the two-mode source ``f = A sin(pi x) sin(pi y) + B sin(3 pi x) sin(pi y)``. The modulation is
a woven or ribbed panel: bands of higher conductivity along the lines where the cosine product is +1.

Nothing here is integrable, and the reason the modulation is in the case is that without it the problem
*is* closed-form: a conductivity that depends on temperature alone admits the Kirchhoff transform
``grad Phi = k(T) grad T``, which turns ``-div(k grad T) = f`` into the linear ``-laplacian(Phi) = f``
with homogeneous Dirichlet walls, and with a modal source that is a sum of sines whose eigen-divisors
are known, so ``T`` follows from ``Phi`` by a quadratic and every output is a hand calculation. A
spatial factor multiplies through that transform and destroys it, and the declared box keeps ``gamma``
at or above ``GAMMA_LO``, so no design in the box — and none in any study's window — sits where the
transform would apply. The linear limit ``beta = 0`` at declared ``gamma`` is not closed-form either: it
is a variable-coefficient Poisson problem. The one configuration with a known answer, ``gamma = 0``, is
deliberately outside the declared box and is used only to test the solver against the transform.

The model is a conservative node-centred finite-volume discretisation, Newton-iterated on its analytic
Jacobian, second-order convergent on the grid. The reference is independent of it in kind: Chebyshev
collocation of the same boundary-value problem in divergence form on Gauss-Lobatto nodes, damped Newton
on the assembled dense Jacobian. A global spectral method and a conservative second-order finite-volume
method share no discretisation error, no grid, no linearisation and no treatment of the pattern, and
they agree on the checked outputs to the tolerance below at every input of the optimisation window —
which is the statement that the variable-coefficient non-linear branch is verified, not a linear anchor.

``A`` and ``B`` move the mid value roughly linearly, and ``B`` moves it the *wrong* way (the third mode
is negative at the centre); ``gamma`` and ``beta`` are the physics knobs, and ``beta`` is the cost knob
too — a stiffer conductivity makes the Newton iteration work harder while changing the truth, which is
the input structure an expensive non-linear simulation really has.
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

K0_W_M_K = 2.0
"""Reference conductivity at the wall temperature, fixed: the ladder needs fixed physics to refine on."""

DELTA_K = 100.0
"""Temperature scale of the conductivity stiffening, so ``beta`` is dimensionless."""

PATTERN_WAVENUMBER = 2.0 * math.pi
"""One modulation period across the panel: the rib spacing is the panel width."""

LADDER_NODES = {"fdm-coarse": 32, "fdm-mid": 64, "fdm-fine": 128}
"""Cells per side per rung: fidelity is the mesh, and the wall cost rises super-linearly with it."""

SPECTRAL_NODES = 32
"""Gauss-Lobatto nodes per direction of the independent spectral reference."""

TOLERANCE_K = 0.08
"""Absolute tolerance on the checked outputs: 1.4x the coarse (32-cell) rung's worst-window spectral gap, 0.057 K."""

GAMMA_LO = 0.15
"""Lowest declared pattern amplitude: below it the Kirchhoff transform applies and the case would be closed-form."""

GAMMA_HI = 0.60
"""Highest declared pattern amplitude: above it the conductivity would go negative somewhere on the panel."""

A_LO, A_HI = 400.0, 3000.0
"""Declared range of the fundamental-mode source amplitude, in W/m^3."""

B_LO, B_HI = 100.0, 1400.0
"""Declared range of the third-mode source amplitude, in W/m^3."""

BETA_LO, BETA_HI = 0.02, 0.60
"""Declared range of the conductivity stiffening: it never changes sign, and it always costs Newton iterations."""

MODES = ((1, 1), (3, 1))
"""The two source modes, in ``A``, ``B`` order: (m, n) of ``sin(m pi x) sin(n pi y)``."""

CANONICAL_INPUTS = {"A": 1600.0, "B": 600.0, "gamma": 0.35, "beta": 0.35}
"""The canonical design the reference solution stands at."""

AMPLITUDE_UNITS = "W/m^3"


def pattern(x, y, gamma: float):
    """The dimensionless conductivity modulation ``1 + gamma cos(2 pi x) cos(2 pi y)``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return 1.0 + gamma * np.cos(PATTERN_WAVENUMBER * x) * np.cos(PATTERN_WAVENUMBER * y)


def pattern_dx(x, y, gamma: float):
    """``d(pattern)/dx``, the cross term the variable coefficient adds to the divergence."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return -gamma * PATTERN_WAVENUMBER * np.sin(PATTERN_WAVENUMBER * x) * np.cos(PATTERN_WAVENUMBER * y)


def pattern_dy(x, y, gamma: float):
    """``d(pattern)/dy``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return -gamma * PATTERN_WAVENUMBER * np.cos(PATTERN_WAVENUMBER * x) * np.sin(PATTERN_WAVENUMBER * y)


def conductivity(theta: np.ndarray, beta: float) -> np.ndarray:
    """The temperature factor of ``k`` at temperature rise ``theta`` in K; multiply by ``K0 * pattern`` for ``k``."""
    return 1.0 + beta * np.asarray(theta, dtype=float) / DELTA_K


def source_field(x, y, a: float, b: float):
    """The declared two-mode source ``f`` in W/m^3 at points or arrays of points."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return (a * np.sin(math.pi * x) * np.sin(math.pi * y)
            + b * np.sin(3.0 * math.pi * x) * np.sin(math.pi * y))


def _face_patterns(m: int, gamma: float):
    """Each node's four face weights ``K0 * pattern`` (h^2-scaled later), with the wall faces closing the box.

    An interior face is evaluated at its own mid-point, so the pattern enters exactly rather than as a
    node average; a wall face is the panel boundary itself.
    """
    h = 1.0 / (m + 1)
    x = np.arange(1, m + 1) * h
    east = np.empty((m, m))
    east[:-1, :] = pattern(x[:-1, None] + 0.5 * h, x[None, :], gamma)
    east[-1, :] = pattern(1.0, x, gamma)
    west = np.empty((m, m))
    west[1:, :] = east[:-1, :]
    west[0, :] = pattern(0.0, x, gamma)
    north = np.empty((m, m))
    north[:, :-1] = pattern(x[:, None], x[None, :-1] + 0.5 * h, gamma)
    north[:, -1] = pattern(x, 1.0, gamma)
    south = np.empty((m, m))
    south[:, 1:] = north[:, :-1]
    south[:, 0] = pattern(x, 0.0, gamma)
    return tuple(K0_W_M_K * face for face in (east, west, north, south))


def _neighbours(theta: np.ndarray):
    """The four neighbour fields, with 0 standing in for every wall value."""
    top = np.zeros((1, theta.shape[1]))
    side = np.zeros((theta.shape[0], 1))
    return (np.vstack([theta[1:], top]), np.vstack([top, theta[:-1]]),
            np.hstack([theta[:, 1:], side]), np.hstack([side, theta[:, :-1]]))


def assemble(m: int, gamma: float) -> sparse.csc_matrix:
    """The patterned ``beta = 0`` five-point operator scaled by ``h^2``: the Newton start and the Jacobian's spine."""
    east, west, north, south = _face_patterns(m, gamma)
    idx = np.arange(m * m).reshape(m, m)
    rows, cols, data = [idx.ravel()], [idx.ravel()], [(east + west + north + south).ravel()]
    p = idx[:-1, :].ravel()
    rows += [p, p + m]
    cols += [p + m, p]
    data += [-east[:-1, :].ravel(), -west[1:, :].ravel()]
    p = idx[:, :-1].ravel()
    rows += [p, p + 1]
    cols += [p + 1, p]
    data += [-north[:, :-1].ravel(), -south[:, 1:].ravel()]
    return sparse.coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(m * m, m * m)).tocsc()


def residual_field(theta: np.ndarray, faces, neighbours, load: np.ndarray, beta: float, scale: float):
    """``h^2 * scale`` times the discrete ``-div(k grad T) - f`` at every node."""
    east, west, north, south = faces
    east_t, west_t, north_t, south_t = neighbours
    half = 0.5 * beta / DELTA_K
    stiff_e, stiff_w = 1.0 + half * (theta + east_t), 1.0 + half * (theta + west_t)
    stiff_n, stiff_s = 1.0 + half * (theta + north_t), 1.0 + half * (theta + south_t)
    return ((east * stiff_e + west * stiff_w + north * stiff_n + south * stiff_s) * theta
            - east * stiff_e * east_t - west * stiff_w * west_t
            - north * stiff_n * north_t - south * stiff_s * south_t - load) * scale


def jacobian(operator: sparse.csr_matrix, theta: np.ndarray, beta: float, scale: float = 1.0) -> sparse.csr_matrix:
    """The Newton Jacobian of the scaled residual: the patterned linear operator, column-scaled and weighted.

    Each face carries ``k = K0 P_f (1 + beta (T_i + T_j) / 2 DELTA_K)`` between its two nodes, so the
    derivative of ``sum_f k_f (T_i - T_j)`` with respect to a node is that node's face sum times
    ``1 + beta T_i / DELTA_K`` on the diagonal and the face weight times the *neighbour's* factor off
    it — exactly a column scaling of the ``beta = 0`` operator, taken in the same scaled units the
    residual is reported in.
    """
    return operator.multiply(scale * (1.0 + beta / DELTA_K * theta.ravel()))


def solve_fvm(n: int, a: float, b: float, gamma: float, beta: float, tolerance: float = 1e-9,
              iterations: int = 20) -> tuple[np.ndarray, float, int]:
    """Newton-converged node-centred FVM field on an ``n x n`` mesh; ``(field, residual, iterations)``.

    The iteration starts at the exact ``beta = 0`` field of the same patterned panel — a linear
    variable-coefficient solve, not a guess — and factorises the analytic Jacobian afresh at every
    step, so the iteration count is a measured part of the evaluation's cost, not an assumption.
    """
    if n < 4:
        raise ContractError(f"the panel FVM needs at least 4 cells per side, got {n}")
    m = n - 1
    h = 1.0 / n
    x = np.arange(1, n) * h
    load = source_field(x[:, None], x[None, :], a, b) * h * h
    faces = _face_patterns(m, gamma)
    operator = assemble(m, gamma).tocsr()
    theta = splu(operator.tocsc()).solve(load.ravel()).reshape(m, m)
    scale = 1.0 / max(float(np.max(np.abs(load))), 1.0)
    residual = float(np.max(np.abs(residual_field(theta, faces, _neighbours(theta), load, beta, scale))))
    used = 0
    for step in range(iterations if beta != 0.0 else 0):
        theta = theta + splu(jacobian(operator, theta, beta, scale).tocsc()).solve(
            -residual_field(theta, faces, _neighbours(theta), load, beta, scale).ravel()).reshape(m, m)
        used = step + 1
        residual = float(np.max(np.abs(residual_field(theta, faces, _neighbours(theta), load, beta, scale))))
        if residual < tolerance:
            break
    return theta, residual, used


def outputs(field: np.ndarray, n: int, gamma: float) -> dict:
    """The contract's three outputs off an FVM field: centre rise, area-mean rise, west wall flux."""
    h = 1.0 / n
    c = n // 2 - 1
    # the trapezoid weights on the interior nodes are all 1 — the wall nodes carry weight 1/2 and value 0
    return {"theta_center": float(field[c, c]),
            "theta_mean": float(field.sum() * h ** 2),
            # the wall is held at T_wall, where the stiffening factor is 1: what is left is the pattern.
            "flux_west": float(-K0_W_M_K * pattern(0.0, 0.5, gamma) * (4.0 * field[0, c] - field[1, c]) / (2.0 * h))}


def evaluate(inputs: dict, fidelity: str) -> Evaluation:
    """Assemble, Newton-iterate and factorise the rung's solve; the contract's units are SI."""
    if fidelity not in LADDER_NODES:
        raise ContractError(f"panel-nonlinear evaluates on the ladder {sorted(LADDER_NODES)}, not {fidelity!r}")
    n = LADDER_NODES[fidelity]
    field, residual, used = solve_fvm(n, float(inputs["A"]), float(inputs["B"]), float(inputs["gamma"]),
                                      float(inputs["beta"]))
    if residual > 1e-6:
        raise ContractError(f"panel-nonlinear Newton stopped at residual {residual:.3e} on {fidelity}")
    return Evaluation(outputs(field, n, float(inputs["gamma"])),
                      ComputeMeasure("iterations", float(used)))


# --------------------------------------------------------------------------- independent spectral reference
def _chebyshev(n: int):
    """Chebyshev differentiation matrix on Gauss-Lobatto nodes already mapped onto ``[0, 1]``."""
    j = np.arange(n + 1)
    x = 0.5 * (1.0 + np.cos(np.pi * j / n))
    c = np.ones(n + 1)
    c[0] = 2.0
    c[n] = 2.0
    c = c * (-1.0) ** j
    grid = np.tile(x, (n + 1, 1)).T
    diff = grid - grid.T
    d = np.outer(c, 1.0 / c) / (diff + np.eye(n + 1))
    return d - np.diag(d.sum(axis=1)), x


def solve_spectral(a: float, b: float, gamma: float, beta: float, n: int = SPECTRAL_NODES,
                   tolerance: float = 1e-12, iterations: int = 12) -> np.ndarray:
    """The same boundary-value problem by Chebyshev collocation in divergence form; the reference's solver.

    Gauss-Lobatto nodes, global dense differentiation operators, the divergence expanded as
    ``k P laplacian T + k P' . grad T + k P (beta / DELTA_K) |grad T|^2``, Dirichlet walls imposed
    exactly at the boundary nodes, and damped Newton on the assembled dense Jacobian restricted to the
    interior nodes. Nodes are ordered from ``x = 1`` down to ``x = 0``, so the west wall is the last row.
    """
    shape = (n + 1, n + 1)
    dx, x = _chebyshev(n)
    d2 = dx @ dx
    eye = np.eye(n + 1)
    lap = np.kron(d2, eye) + np.kron(eye, d2)
    gx = np.kron(dx, eye)
    gy = np.kron(eye, dx)
    grid_x, grid_y = np.meshgrid(x, x, indexing="ij")
    load = source_field(grid_x, grid_y, a, b)
    p_x, p_y = pattern_dx(grid_x, grid_y, gamma), pattern_dy(grid_x, grid_y, gamma)
    p_xy = pattern(grid_x, grid_y, gamma)
    lb = beta / DELTA_K
    interior = np.zeros(shape, dtype=bool)
    interior[1:-1, 1:-1] = True
    keep = np.flatnonzero(interior.ravel())
    field = np.zeros(shape)
    linear = (np.diag(K0_W_M_K * p_xy.ravel()) @ lap
              + np.diag((K0_W_M_K * p_x).ravel()) @ gx + np.diag((K0_W_M_K * p_y).ravel()) @ gy)
    field[interior] = np.linalg.solve(linear[np.ix_(keep, keep)], -load[interior])
    for _ in range(iterations):
        wide = field.ravel()
        tx = (gx @ wide).reshape(shape)
        ty = (gy @ wide).reshape(shape)
        cond = conductivity(field, beta)
        stiff = K0_W_M_K * p_xy * cond
        lap_t = (lap @ wide).reshape(shape)
        cross = ((gx @ (p_xy * tx).ravel()).reshape(shape) + (gy @ (p_xy * ty).ravel()).reshape(shape))
        jac = (np.diag(stiff.ravel()) @ lap
               + np.diag((K0_W_M_K * (cond * p_x + p_xy * lb * tx)).ravel()) @ gx
               + np.diag((K0_W_M_K * (cond * p_y + p_xy * lb * ty)).ravel()) @ gy
               + np.diag((K0_W_M_K * p_xy * lb * lap_t + lb * cross).ravel()))
        residual = (stiff * lap_t + K0_W_M_K * cond * (p_x * tx + p_y * ty)
                    + K0_W_M_K * p_xy * lb * (tx * tx + ty * ty) + load)
        if float(np.max(np.abs(residual[interior]))) < tolerance:
            break
        correction = np.linalg.solve(jac[np.ix_(keep, keep)], -residual[interior])
        ceiling = 0.5 * DELTA_K / max(float(np.max(np.abs(correction))), 1e-300)
        field[interior] = field[interior] + min(1.0, ceiling) * correction
    return field


def _mean_vector(n: int):
    """Exact weights of the area-mean functional on the spectral field: the interpolant, tested against Gauss-Legendre.

    A trapezoid rule on the Gauss-Lobatto nodes would only be second-order and would leave a bias of
    hundredths of a kelvin against the mesh ladder's own quadrature, big enough to swamp what the
    tolerance is supposed to be measuring. The collocation field is a polynomial of degree ``n`` in each
    direction, so it is interpolated exactly — barycentrically — onto ``n + 1`` Gauss-Legendre nodes,
    whose rule is exact for the resulting degree, and the mean is the double contraction.
    """
    _, nodes = _chebyshev(n)
    bary = (-1.0) ** np.arange(n + 1)
    bary[0] *= 0.5
    bary[n] *= 0.5
    gl_x, gl_w = np.polynomial.legendre.leggauss(n + 1)
    goal = 0.5 * (1.0 + gl_x)  # the nodes are mapped onto [0, 1]
    diff = goal[:, None] - nodes[None, :]
    hit = np.isclose(diff, 0.0, atol=1e-14)
    ratio = np.where(hit, 0.0, bary[None, :] / np.where(hit, 1.0, diff))
    rows = hit.any(axis=1)
    ratio[rows] = 0.0
    ratio[hit] = 1.0
    interpolant = ratio / ratio.sum(axis=1, keepdims=True)
    return interpolant.T @ (gl_w * 0.5)


def spectral_outputs(field: np.ndarray, gamma: float) -> dict:
    """The contract's outputs off a spectral field: exact mean of the interpolant, wall flux by differentiation."""
    n = field.shape[0] - 1
    d, x = _chebyshev(n)
    weights = _mean_vector(n)
    mid = n // 2
    gradient_at_wall = float(d[n, :] @ field[:, mid])  # row n is x = 0: the nodes run from x = 1 downwards
    return {"theta_center": float(field[mid, mid]),
            "theta_mean": float(weights @ field @ weights),
            "flux_west": float(-K0_W_M_K * pattern(0.0, x[mid], gamma) * gradient_at_wall)}


def spectral_reference(a: float, b: float, gamma: float, beta: float, n: int = SPECTRAL_NODES) -> dict:
    """The independent reference values at one design: ``(theta_center, theta_mean, flux_west)`` in K, K, W/m^2."""
    return spectral_outputs(solve_spectral(a, b, gamma, beta, n=n), gamma)


def kirchhoff_field(x, y, a: float, b: float, beta: float) -> np.ndarray:
    """The *uniform-panel* answer ``gamma = 0``, in K, by the Kirchhoff transform: the solver's oracle.

    With no pattern the transform ``grad Phi = k(T) grad T`` makes ``Phi`` the linear solution and
    ``T`` the positive root of ``K0 (T + beta T^2 / 2 DELTA_K) = Phi``. Only valid at ``gamma = 0``, which
    the contract does not declare — this exists to test the solver against the one case that has an
    answer, not to compute one.
    """
    phi = sum(amp * np.sin(m * math.pi * np.asarray(x)) * np.sin(n * math.pi * np.asarray(y))
              / ((m * m + n * n) * math.pi ** 2) for amp, (m, n) in zip((a, b), MODES))
    if beta == 0.0:
        return np.asarray(phi, dtype=float) / K0_W_M_K
    return DELTA_K / beta * (np.sqrt(1.0 + 2.0 * beta * phi / (K0_W_M_K * DELTA_K)) - 1.0)


def compute_reference() -> ReferenceSolution:
    """Recompute the spectral reference at the canonical inputs."""
    values = spectral_reference(a=CANONICAL_INPUTS["A"], b=CANONICAL_INPUTS["B"],
                                gamma=CANONICAL_INPUTS["gamma"], beta=CANONICAL_INPUTS["beta"])
    return ReferenceSolution(
        method="numerical-spectral",
        inputs={name: {"value": value, "unit": unit} for name, unit, value in (
            ("A", AMPLITUDE_UNITS, CANONICAL_INPUTS["A"]), ("B", AMPLITUDE_UNITS, CANONICAL_INPUTS["B"]),
            ("gamma", "1", CANONICAL_INPUTS["gamma"]), ("beta", "1", CANONICAL_INPUTS["beta"]))},
        values={"theta_center": values["theta_center"], "theta_mean": values["theta_mean"]},
        tolerance=Tolerance(absolute=TOLERANCE_K, relative=1e-8),
        reproduce="-div(k grad T) = f with k = K0 (1 + gamma cos(2 pi x) cos(2 pi y)) (1 + beta (T - "
                  "T_wall)/100) has no closed form in the declared box, so the reference is computed by a "
                  "different method than the ladder and not a finer rung of it: Chebyshev collocation on 32 "
                  "Gauss-Lobatto nodes per direction, the divergence in expanded divergence form with the "
                  "pattern's own gradient carried as a cross term, Dirichlet walls at the boundary nodes, and "
                  "damped Newton on the assembled dense Jacobian from the linear variable-coefficient start "
                  "(orbitopt.science.cases.panel_nonlinear.spectral_reference). The tolerance is sized to the "
                  "O(h^2) error of the 32-cell rung at the worst inputs of the optimisation window, so every "
                  "rung passes and the finer rungs pass by their own measured margin; flux_west reports a "
                  "wall gradient whose spectral and finite-volume estimates need not share a tolerance, so it "
                  "is not a checked output.")


CONTRACT = SimulationModel(
    model_id="e15c.panel-nonlinear",
    title="Steady 2-D non-linear conduction in a patterned composite panel, FDM mesh ladder",
    fidelities=("fdm-coarse", "fdm-mid", "fdm-fine"), reference_fidelity="numerical-spectral",
    checkable=("fdm-coarse", "fdm-mid", "fdm-fine"),
    inputs=(IOField("A", AMPLITUDE_UNITS, "continuous", A_LO, A_HI,
                    "fundamental-mode source amplitude sin(pi x) sin(pi y)"),
            IOField("B", AMPLITUDE_UNITS, "continuous", B_LO, B_HI,
                    "third-mode source amplitude sin(3pi x) sin(pi y), which cools the centre"),
            IOField("gamma", "1", "continuous", GAMMA_LO, GAMMA_HI,
                    "conductivity pattern amplitude: removes every closed form, and the Kirchhoff transform with it"),
            IOField("beta", "1", "continuous", BETA_LO, BETA_HI,
                    "conductivity stiffening per DELTA_K of rise: costs the Newton solve and moves the truth")),
    outputs=(IOField("theta_center", "K", "continuous", None, None, "temperature rise above the wall at the panel centre"),
             IOField("theta_mean", "K", "continuous", None, None, "area-mean temperature rise above the wall"),
             IOField("flux_west", "W/m^2", "continuous", None, None,
                     "wall heat flux at x = 0, y = 1/2 (second-order one-sided, pattern-weighted)")),
    cost=CostEstimate(0.30, ComputeMeasure("iterations", 3.0)),
    reference=compute_reference(),
    description="One conservative five-point scheme assembled and Newton-iterated afresh at 32, 64 and 128 "
                "cells per side, its analytic Jacobian factorised once per iteration: fidelity is the mesh, "
                "cost is the factorisations (super-linear in the unknowns, and rising with beta), error falls "
                "at O(h^2); independent spectral reference on theta_center and theta_mean at a tolerance sized "
                "to the coarsest rung.")

CASE = register(ExperimentCase(CONTRACT, evaluate, compute_reference))
