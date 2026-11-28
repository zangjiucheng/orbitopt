"""Numerical quadrature of sin on [a, b] against its exact antiderivative (E15-01 case 2).

The model is a composite rule over ``n`` panels, at one of two fidelities:
``trapezoid`` (second order) or ``simpson`` (fourth order). The reference is
the exact value ``cos(a) - cos(b)``. The contract's single tolerance is set to
the composite trapezoid's discretisation error at the canonical grid, so both
fidelities pass while their recorded agreement differs — the record shows how
much fidelity bought, not just that the answer is inside a bound.
"""

from __future__ import annotations

import math

from ..contract import IOField, ReferenceSolution, SimulationModel, Tolerance
from ..errors import ContractError
from ..cost import ComputeMeasure, CostEstimate
from ..registry import Evaluation, ExperimentCase, register


def evaluate(inputs: dict, fidelity: str) -> Evaluation:
    """Integrate sin on [a, b] with the composite rule; SI inputs, output dimensionless."""
    a, b, n = inputs["a"], inputs["b"], int(inputs["n"])
    if n < 2:
        raise ContractError(f"quadrature needs at least 2 panels, got {n}")
    if fidelity not in ("trapezoid", "simpson"):
        raise ContractError(f"quadrature-sine runs at trapezoid or simpson, not {fidelity!r}")
    if fidelity == "simpson" and n % 2:
        raise ContractError(f"simpson needs an even panel count, got {n}")
    h = (b - a) / n
    nodes = [math.sin(a + i * h) for i in range(n + 1)]
    if fidelity == "trapezoid":
        integral = h * (nodes[0] / 2.0 + sum(nodes[1:-1]) + nodes[-1] / 2.0)
    else:
        integral = h / 3.0 * (nodes[0] + nodes[-1] + 4.0 * sum(nodes[1:-1:2]) + 2.0 * sum(nodes[2:-1:2]))
    return Evaluation({"integral": integral}, ComputeMeasure("function_evaluations", float(n + 1)))


def compute_reference() -> ReferenceSolution:
    """The exact value of the integral at the canonical inputs, from the antiderivative of sin."""
    a, b, n = 0.0, math.pi, 64
    return ReferenceSolution(
        method="analytical",
        inputs={"a": {"value": a, "unit": "1"}, "b": {"value": b, "unit": "1"},
                "n": {"value": n, "unit": "1"}},
        values={"integral": math.cos(a) - math.cos(b)},
        tolerance=Tolerance(absolute=2.5e-3, relative=1e-6),
        reproduce="the exact antiderivative: the integral of sin on [a, b] is cos(a) - cos(b); at the "
                  "canonical inputs 0 and pi that is 2. Tolerance 2.5e-3 covers the composite trapezoid error "
                  "(b-a)/12 * h^2 * max|f''| with the canonical 64 panels.")


CONTRACT = SimulationModel(
    model_id="e15.quadrature-sine", title="Composite quadrature of sin against the exact integral",
    fidelities=("trapezoid", "simpson"), reference_fidelity="analytical", checkable=("trapezoid", "simpson"),
    inputs=(IOField("a", "1", "continuous", -5.0, 5.0, "lower limit (radians, dimensionless)"),
            IOField("b", "1", "continuous", -5.0, 5.0, "upper limit (radians, dimensionless)"),
            IOField("n", "1", "integer", 2, 100000, "panel count")),
    outputs=(IOField("integral", "1", "continuous", None, None, "the integral of sin on [a, b]"),),
    cost=CostEstimate(1e-5, ComputeMeasure("function_evaluations", 65.0)),
    reference=compute_reference(),
    description="Composite trapezoid and Simpson rules over n panels; reference is the exact antiderivative.")

CASE = register(ExperimentCase(CONTRACT, evaluate, compute_reference))
