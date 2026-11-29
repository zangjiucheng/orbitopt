"""Steady 1-D heat conduction in a rod with a uniform volumetric source (E15-01 case 1).

The model discretises ``k T'' + q = 0`` on ``[0, L]`` with ``T(0) = T0``,
``T(L) = T1`` on 65 nodes and solves the tridiagonal system (Thomas), then
reports the mid-point temperature and the wall heat flux at ``x = 0`` by a
second-order one-sided difference. The reference is the closed-form cubic
solution: for a uniform source the node values of the central-difference
scheme are exact, so the contract promises agreement at a tight tolerance and
a drifting discretisation would fail the check.
"""

from __future__ import annotations

from ..contract import IOField, ReferenceSolution, SimulationModel, Tolerance
from ..errors import ContractError
from ..cost import ComputeMeasure, CostEstimate
from ..registry import Evaluation, ExperimentCase, register

NODES = 65
"""Nodes of the 65-node central-difference grid every ``fdm-2nd`` evaluation uses."""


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


def evaluate(inputs: dict, fidelity: str) -> Evaluation:
    """Run the 65-node finite-difference solve; SI inputs, outputs in the contract's declared units."""
    if fidelity != "fdm-2nd":
        raise ContractError(f"heat-1d-steady evaluates at fdm-2nd only, not {fidelity!r}")
    length, k, q, t0, t1 = inputs["L"], inputs["k"], inputs["q"], inputs["T0"], inputs["T1"]
    n = NODES - 1
    dx = length / n
    diag = [-2.0] * (n - 1)
    sup = [1.0] * (n - 2)
    sub = [1.0] * (n - 2)
    rhs = [-q * dx * dx / k] * (n - 1)
    rhs[0] -= t0
    rhs[-1] -= t1
    inner = _thomas([0.0] + sub, diag, sup + [0.0], rhs)
    t_mid = inner[n // 2 - 1]
    t1n, t2n = inner[0], inner[1]
    flux_left = -k * (-3.0 * t0 + 4.0 * t1n - t2n) / (2.0 * dx)
    return Evaluation({"T_mid": t_mid, "flux_left": flux_left},
                      ComputeMeasure("flop_estimate", 8.0 * (n - 1) + 16.0))


def analytic(inputs: dict) -> dict:
    """The closed-form answer: ``T(x) = T0 + Cx - q x^2 / (2k)`` with ``C`` set by ``T(L) = T1``."""
    length, k, q, t0, t1 = inputs["L"], inputs["k"], inputs["q"], inputs["T0"], inputs["T1"]
    c = (t1 - t0) / length + q * length / (2.0 * k)
    t_mid = t0 + c * length / 2.0 - q * (length / 2.0) ** 2 / (2.0 * k)
    return {"T_mid": t_mid, "flux_left": -(k * c)}


CANONICAL = {"L": 1.0, "k": 10.0, "q": 1000.0, "T0": 300.0, "T1": 350.0}
"""The reference's canonical inputs, in SI (and in the declared units, which are SI here)."""


def compute_reference() -> ReferenceSolution:
    """Recompute the closed-form reference at the canonical inputs."""
    values = analytic(dict(CANONICAL))
    return ReferenceSolution(
        method="analytical",
        inputs={name: {"value": value, "unit": unit} for name, unit, value in (
            ("L", "m", CANONICAL["L"]), ("k", "W/(m*K)", CANONICAL["k"]), ("q", "W/m^3", CANONICAL["q"]),
            ("T0", "K", CANONICAL["T0"]), ("T1", "K", CANONICAL["T1"]))},
        values=values, tolerance=Tolerance(absolute=1e-6, relative=1e-8),
        reproduce="steady conduction k T'' + q = 0 on [0, L] with T(0)=T0, T(L)=T1 integrates to a cubic: "
                  "T(x) = T0 + Cx - qx^2/(2k) with C = (T1-T0)/L + qL/(2k); T_mid = T(L/2), "
                  "flux_left = -k T'(0) = -(k(T1-T0)/L + qL/2).")


CONTRACT = SimulationModel(
    model_id="e15.heat-1d-steady", title="Steady 1-D conduction, uniform source, 65-node FDM",
    fidelities=("fdm-2nd",), reference_fidelity="analytical", checkable=("fdm-2nd",),
    inputs=(IOField("L", "m", "continuous", 1e-3, 1e2, "rod length"),
            IOField("k", "W/(m*K)", "continuous", 1e-3, 1e5, "thermal conductivity"),
            IOField("q", "W/m^3", "continuous", -1e9, 1e9, "uniform volumetric heat source"),
            IOField("T0", "K", "continuous", -273.15, 1e4, "temperature held at x = 0"),
            IOField("T1", "K", "continuous", -273.15, 1e4, "temperature held at x = L")),
    outputs=(IOField("T_mid", "K", "continuous", None, None, "temperature at the mid point"),
             IOField("flux_left", "W/m^2", "continuous", None, None, "wall heat flux at x = 0 (second-order)")),
    cost=CostEstimate(1e-4, ComputeMeasure("flop_estimate", 8.0 * (NODES - 2) + 16.0)),
    reference=compute_reference(),
    description="Central-difference solve of k T'' + q = 0; reference closed form. Exact at nodes for a "
                "uniform source, so the tolerance is tight by design.")

CASE = register(ExperimentCase(CONTRACT, evaluate, compute_reference))
