"""Steady 1-D conduction with a phase-shifted sinusoidal source on a mesh-refinement ladder (E15-06 case).

The same physics as ``e15.heat-1d-steady`` — ``k T'' + q(x) = 0`` on ``[0, L]``
with ``T(0) = T0``, ``T(L) = T1`` — but with the source

``q(x) = q0 (1 + a sin(2 pi x / L + phi))``

so the discretisation error is real and shrinks under refinement: for a uniform
source the central-difference node values were exact, which makes that case a
poor subject for a fidelity ladder. Here the fidelity *is* the mesh: the three
ladder levels solve the same difference scheme with 16, 64 and 512 cells. The
reference is the closed form (two integrations of the source), checked on
``T_mid``; the tolerance is sized to the coarsest rung's ``O(h^2)`` error, so
every rung passes it and the finer rungs pass by their own measured margin,
which the E15-06 report records per level. ``flux_left`` is reported and
measured against the same closed form by the report, but carries the coarser
one-sided-difference error of the wall gradient and is not part of the
contract's reference values.

The source phase is a genuine input with an interior effect: ``T_mid`` depends
on it as ``-a q0 L^2 / k (cos phi / (4 pi) + sin phi / (2 pi^2))``, so a
minimisation over a phase window has an optimum inside the box.
"""

from __future__ import annotations

import math

from ..contract import IOField, ReferenceSolution, SimulationModel, Tolerance
from ..errors import ContractError
from ..cost import ComputeMeasure, CostEstimate
from ..registry import Evaluation, ExperimentCase, register

LENGTH_M = 1.0
"""Fixed rod length: the mesh ladder needs a fixed domain, so L is a constant, not an input."""

BOUNDARY_T0_K = 300.0
"""Fixed wall temperature at x = 0."""

BOUNDARY_T1_K = 350.0
"""Fixed wall temperature at x = L."""

LADDER_CELLS = {"fdm-coarse": 16, "fdm-mid": 64, "fdm-fine": 512}
"""Cells per rung: the fidelity ladder is a pure mesh refinement of one scheme."""

FLOPS_PER_CELL = 8.0
"""Thomas sweep cost per interior node, matching the heat-1d-steady accounting (plus 16)."""


def _thomas(sub: list[float], diag: list[float], sup: list[float], rhs: list[float]) -> list[float]:
    """Solve a tridiagonal system in place; the matrix is strictly diagonally dominant."""
    n = len(diag)
    c = [*sup, 0.0]
    d = list(rhs)
    for i in range(1, n):
        w = sub[i] / diag[i - 1]
        diag[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]
    out = [0.0] * n
    out[-1] = d[-1] / diag[-1]
    for i in range(n - 2, -1, -1):
        out[i] = (d[i] - c[i] * out[i + 1]) / diag[i]
    return out


def source(x: float, q0: float, a: float, phi: float) -> float:
    """The volumetric source ``q(x)`` in ``W/m^3``; mean ``q0`` whatever the phase does."""
    return q0 * (1.0 + a * math.sin(2.0 * math.pi * x / LENGTH_M + phi))


def evaluate(inputs: dict, fidelity: str) -> Evaluation:
    """Run the central-difference solve on the rung's mesh; SI inputs, outputs in the contract's units."""
    if fidelity not in LADDER_CELLS:
        raise ContractError(f"heat-1d-phase evaluates on the ladder {sorted(LADDER_CELLS)}, not {fidelity!r}")
    k, q0, a, phi = inputs["k"], inputs["q0"], inputs["a"], inputs["phi"]
    n = LADDER_CELLS[fidelity]
    h = LENGTH_M / n
    m = n - 1
    rhs = [-source((i + 1) * h, q0, a, phi) * h * h / k for i in range(m)]
    rhs[0] -= BOUNDARY_T0_K
    rhs[-1] -= BOUNDARY_T1_K
    inner = _thomas([0.0] + [1.0] * (m - 1), [-2.0] * m, [1.0] * (m - 1), rhs)
    t_mid = inner[n // 2 - 1]
    flux_left = -k * (-3.0 * BOUNDARY_T0_K + 4.0 * inner[0] - inner[1]) / (2.0 * h)
    return Evaluation({"T_mid": t_mid, "flux_left": flux_left},
                      ComputeMeasure("flop_estimate", FLOPS_PER_CELL * m + 16.0))


def analytic(inputs: dict) -> dict:
    """The closed form: ``T'' = -q(x)/k`` integrates twice; ``flux_left = -k T'(0)``.

    With ``B(x) = int_0^x int_0^t q(s) ds dt`` the mid value is
    ``T0 + (T1 - T0)/2 + (B(L)/2 - B(L/2)) / k``; for this source
    ``B(L) = q0 L^2 (1/2 + a cos(phi) / (2 pi))`` (phase shifts the source along
    the rod, never its total) and ``B(L/2)`` carries the extra phase terms.
    """
    k, q0, a, phi = inputs["k"], inputs["q0"], inputs["a"], inputs["phi"]
    two_pi = 2.0 * math.pi
    b_l = q0 * LENGTH_M ** 2 * (0.5 + a * math.cos(phi) / two_pi)
    b_mid = q0 * (LENGTH_M ** 2 / 8.0 + a * LENGTH_M ** 2 * math.cos(phi) / (2.0 * two_pi)
                  + a * LENGTH_M ** 2 * math.sin(phi) / (2.0 * math.pi ** 2))
    t_mid = BOUNDARY_T0_K + (BOUNDARY_T1_K - BOUNDARY_T0_K) / 2.0 + (b_l / 2.0 - b_mid) / k
    return {"T_mid": t_mid, "flux_left": -(k * (BOUNDARY_T1_K - BOUNDARY_T0_K) / LENGTH_M + b_l / LENGTH_M)}


CANONICAL = {"k": 10.0, "q0": 1000.0, "a": 0.5, "phi": 0.6}
"""The reference's canonical inputs, in SI (and in the declared units, which are SI here)."""


def compute_reference() -> ReferenceSolution:
    """Recompute the closed-form reference at the canonical inputs."""
    values = analytic(dict(CANONICAL))
    return ReferenceSolution(
        method="analytical",
        inputs={name: {"value": value, "unit": unit} for name, unit, value in (
            ("k", "W/(m*K)", CANONICAL["k"]), ("q0", "W/m^3", CANONICAL["q0"]),
            ("a", "1", CANONICAL["a"]), ("phi", "rad", CANONICAL["phi"]))},
        values={"T_mid": values["T_mid"]},
        tolerance=Tolerance(absolute=0.08, relative=1e-8),
        reproduce="k T'' + q(x) = 0 with q = q0(1 + a sin(2 pi x/L + phi)) integrates twice in closed form; "
                  "T_mid = T0 + (T1-T0)/2 + (B(L)/2 - B(L/2))/k for the second antiderivative B of q. "
                  "Only T_mid is checked: the tolerance 0.08 K is sized to the O(h^2) mid-point error of the "
                  "16-cell rung (worst case in the window), so every rung passes and the finer rungs pass by "
                  "their own measured margin; flux_left reports a one-sided wall-gradient estimate whose "
                  "error at the coarse rung is ~3 W/m^2, far outside a tolerance T_mid can share.")


CONTRACT = SimulationModel(
    model_id="e15.heat-1d-phase", title="Steady 1-D conduction, phase-shifted sinusoidal source, FDM mesh ladder",
    fidelities=("fdm-coarse", "fdm-mid", "fdm-fine"), reference_fidelity="analytical",
    checkable=("fdm-coarse", "fdm-mid", "fdm-fine"),
    inputs=(IOField("k", "W/(m*K)", "continuous", 1e-2, 1e3, "thermal conductivity"),
            IOField("q0", "W/m^3", "continuous", 1.0, 1e5, "mean volumetric heat source"),
            IOField("a", "1", "continuous", 0.0, 1.0, "source amplitude fraction"),
            IOField("phi", "rad", "continuous", -math.pi, math.pi, "source phase")),
    outputs=(IOField("T_mid", "K", "continuous", None, None, "temperature at the mid point (x = L/2)"),
             IOField("flux_left", "W/m^2", "continuous", None, None, "wall heat flux at x = 0 (second-order)")),
    cost=CostEstimate(5e-4, ComputeMeasure("flop_estimate", FLOPS_PER_CELL * (64 - 1) + 16.0)),
    reference=compute_reference(),
    description="Same central-difference scheme at 16, 64 and 512 cells: fidelity is the mesh, so cost scales "
                "with rung and error falls at O(h^2); closed-form reference on T_mid at a tolerance sized to "
                "the coarsest rung.")

CASE = register(ExperimentCase(CONTRACT, evaluate, compute_reference))
