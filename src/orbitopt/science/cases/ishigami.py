"""The Ishigami function with its closed-form variance decomposition (E15-07 sensitivity reference).

``f = sin x1 + a sin^2 x2 + b x3^4 sin x1`` on ``[-pi, pi]^3`` with ``a = 7``,
``b = 0.1``. The function is the standard test for variance-based sensitivity
analysis precisely because its Sobol indices are known in closed form from the
variance decomposition, independently of any estimator: the ``x1``/``x3`` term
``(1 + b x3^4) sin x1`` carries all the variance except ``a^2/8`` from the
``x2`` term, and ``x3`` enters only through that product — alone it explains
nothing (first-order index zero) but it is jointly as important as ``x1``.
That ranking is what E15-07 cross-checks its sensitivity estimator against.

The variance components follow by direct integration over the uniform inputs:
``E[x3^4] = pi^4/5``, ``E[x3^8] = pi^8/9``, ``E[sin x1] = 0``,
``E[sin^2 x1] = 1/2``, ``E[sin^2 x2] = 1/2``, ``E[sin^4 x2] = 3/8``, giving
``V = 1/2 + a^2/8 + b pi^4/5 + b^2 pi^8/18``, ``V1 = (1 + b pi^4/5)^2 / 2``,
``V2 = a^2/8``, ``V3 = 0``, and totals ``ST1 = ST3 = 1 - V2/V``,
``ST2 = V2/V`` (see ``benchmarks/bench_e15_07_uncertainty_quantification.py``,
which re-derives the table and re-checks it against Monte Carlo).

Like the other E15 cases this module registers itself on import: the case sits
behind the same contract as the conduction or quadrature models, so a UQ study
runs over it through exactly the code path it uses everywhere else.
"""

from __future__ import annotations

import math

from ..contract import IOField, ReferenceSolution, SimulationModel, Tolerance
from ..errors import ContractError
from ..cost import ComputeMeasure, CostEstimate
from ..registry import Evaluation, ExperimentCase, register

A = 7.0
"""The Ishigami ``a`` coefficient, fixed in the model itself."""

B = 0.1
"""The Ishigami ``b`` coefficient, fixed in the model itself."""

DOMAIN = math.pi
"""The inputs are uniform on ``[-pi, pi]``; the contract's declared bounds."""

CANONICAL = {"x1": 1.0, "x2": 0.5, "x3": -0.25}
"""The reference's canonical inputs, in radians."""


def evaluate(inputs: dict, fidelity: str) -> Evaluation:
    """The Ishigami function itself; SI (radian) inputs, dimensionless output."""
    if fidelity != "closed-form":
        raise ContractError(f"ishigami is evaluated in closed form only, not {fidelity!r}")
    x1, x2, x3 = inputs["x1"], inputs["x2"], inputs["x3"]
    y = math.sin(x1) + A * math.sin(x2) ** 2 + B * x3 ** 4 * math.sin(x1)
    return Evaluation({"y": y}, ComputeMeasure("flop_estimate", 12.0))


def analytic_sobol(a: float = A, b: float = B) -> dict:
    """The closed-form Sobol indices of the Ishigami function on ``[-pi, pi]^3``.

    Derived by integrating the conditional variances of the three terms over the
    uniform inputs; independent of any sampling scheme, which is what makes it
    usable as the cross-check E15-07 demands.
    """
    var = 0.5 + a * a / 8.0 + b * math.pi ** 4 / 5.0 + b * b * math.pi ** 8 / 18.0
    v1 = (1.0 + b * math.pi ** 4 / 5.0) ** 2 / 2.0
    v2 = a * a / 8.0
    # Total indices by the ANOVA decomposition: only the x1-x3 interaction is nonzero, so
    # T1 = V1 + V13, T2 = V2 (no interactions), T3 = V13 = Var - V1 - V2.
    return {"variance": var,
            "first": {"x1": v1 / var, "x2": v2 / var, "x3": 0.0},
            "total": {"x1": 1.0 - v2 / var, "x2": v2 / var, "x3": (var - v1 - v2) / var}}


def compute_reference() -> ReferenceSolution:
    """The closed-form function value at the canonical inputs."""
    x1, x2, x3 = CANONICAL["x1"], CANONICAL["x2"], CANONICAL["x3"]
    value = math.sin(x1) + A * math.sin(x2) ** 2 + B * x3 ** 4 * math.sin(x1)
    return ReferenceSolution(
        method="analytical",
        inputs={name: {"value": value_in, "unit": "1"} for name, value_in in CANONICAL.items()},
        values={"y": value}, tolerance=Tolerance(absolute=1e-12, relative=1e-12),
        reproduce="the model is the closed form itself: sin(x1) + 7 sin^2(x2) + 0.1 x3^4 sin(x1) at "
                  "(1.0, 0.5, -0.25) rad. The tolerance is the evaluator's own round-off, since model and "
                  "reference share the formula; the independent content of this case is its analytic Sobol "
                  "indices (analytic_sobol), not this point value.")


CONTRACT = SimulationModel(
    model_id="e15.ishigami", title="Ishigami function with closed-form Sobol indices",
    fidelities=("closed-form",), reference_fidelity="analytical", checkable=("closed-form",),
    inputs=(IOField("x1", "1", "continuous", -DOMAIN, DOMAIN, "first input (radians, dimensionless)"),
            IOField("x2", "1", "continuous", -DOMAIN, DOMAIN, "second input (radians, dimensionless)"),
            IOField("x3", "1", "continuous", -DOMAIN, DOMAIN, "third input (radians, dimensionless)")),
    outputs=(IOField("y", "1", "continuous", None, None, "the Ishigami function value"),),
    cost=CostEstimate(1e-6, ComputeMeasure("flop_estimate", 12.0)),
    reference=compute_reference(),
    description="sin x1 + 7 sin^2 x2 + 0.1 x3^4 sin x1 on [-pi, pi]^3: the standard variance-based "
                "sensitivity test, its Sobol indices known in closed form.")

CASE = register(ExperimentCase(CONTRACT, evaluate, compute_reference))
