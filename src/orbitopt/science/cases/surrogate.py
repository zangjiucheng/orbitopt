"""An engineering surrogate for Hohmann-transfer delta-v, checked against the exact formula (E15-01 case 4).

The model is a degree-5 polynomial fit of ``log10(delta-v)`` in
``log10(r2/r1)`` — the shape of a real engineering metamodel — evaluated with
Horner's rule. The reference is the exact two-impulse Hohmann solution from
vis-viva. This case is what E15's hypothesis test is for: the surrogate is
cheap (tens of flops), the reference costs nothing but is independent of it,
and the contract records both the model's fit error and the model's cost as
first-class data.

The coefficients are a fixed one-off least-squares fit, reproducible with the
command in ``compute_reference``'s note; the model itself is pure arithmetic.
"""

from __future__ import annotations

import math

from ..contract import IOField, ReferenceSolution, SimulationModel, Tolerance
from ..errors import ContractError
from ..cost import ComputeMeasure, CostEstimate
from ..registry import Evaluation, ExperimentCase, register

MU_EARTH = 3.986004418e14
"""Earth's gravitational parameter, in ``m^3/s^2``."""

FIT_COEFFS = (0.44108425016397074, -2.177707421034994, 4.458626043496489, -4.937158132048016,
              3.064559184380078, -1.1251461625049557)
"""Fit coefficients, highest power first, of log10(delta-v / v_circ(r1)) in log10(r2/r1)."""

FIT_RATIO_BOUNDS = (2.0, 20.0)
"""Radius ratios the fit was trained on; the evaluator refuses to leave them."""


def exact_hohmann(r1: float, r2: float) -> float:
    """The exact two-impulse Hohmann delta-v, SI in and m/s out: vis-viva on both circular orbits.

    Reproduction note: circular speed ``v1 = sqrt(mu/r1)``; transfer ellipse
    perigee speed ``vp = sqrt(2 r2 v1^2 / (r1 + r2))``; apogee speed
    ``vp r1 / r2``; circular at ``r2`` is ``sqrt(mu/r2)``. Total is
    ``|vp - v1| + |sqrt(mu/r2) - vp r1 / r2|``.
    """
    v1 = math.sqrt(MU_EARTH / r1)
    vp = math.sqrt(2.0 * r2 * v1 * v1 / (r1 + r2))
    return abs(vp - v1) + abs(math.sqrt(MU_EARTH / r2) - vp * r1 / r2)


def evaluate(inputs: dict, fidelity: str) -> Evaluation:
    """Evaluate the polynomial fit; SI inputs, dv_total in the contract's declared km/s."""
    if fidelity != "polyfit-5":
        raise ContractError(f"surrogate-hohmann-dv is a polyfit-5 model, not {fidelity!r}")
    r1, r2 = inputs["r1"], inputs["r2"]
    x = r2 / r1
    lo, hi = FIT_RATIO_BOUNDS
    if not lo <= x <= hi:
        raise ContractError(f"surrogate-hohmann-dv is fitted for r2/r1 in [{lo}, {hi}], got {x:.4g}")
    t = math.log10(x)
    dv_norm = 10.0 ** (((((FIT_COEFFS[0] * t + FIT_COEFFS[1]) * t + FIT_COEFFS[2]) * t + FIT_COEFFS[3]) * t
                        + FIT_COEFFS[4]) * t + FIT_COEFFS[5])
    dv = math.sqrt(MU_EARTH / r1) * dv_norm
    return Evaluation({"dv_total": dv / 1000.0}, ComputeMeasure("flop_estimate", 20.0))


def compute_reference() -> ReferenceSolution:
    """The exact Hohmann delta-v at the canonical parking-orbit-to-GEO transfer."""
    r1, r2 = 6678e3, 42164e3
    return ReferenceSolution(
        method="analytical",
        inputs={"r1": {"value": 6678.0, "unit": "km"}, "r2": {"value": 42164.0, "unit": "km"}},
        values={"dv_total": exact_hohmann(r1, r2) / 1000.0},
        tolerance=Tolerance(absolute=0.02, relative=0.01),
        reproduce="vis-viva: dv = |sqrt(2 r2 mu / (r1 (r1+r2))) - sqrt(mu/r1)| + "
                  "|sqrt(mu/r2) - sqrt(2 r1 mu / (r2 (r1+r2)))| at 6678 km to 42164 km, in km/s. The fit "
                  "coefficients come from a one-off degree-5 numpy.polyfit of log10(dv) against log10(r2/r1) "
                  "on 400 log-spaced ratios in [2, 20] at r1 = 6678 km.")


CONTRACT = SimulationModel(
    model_id="e15.surrogate-hohmann-dv", title="Degree-5 metamodel for Hohmann delta-v, exact reference",
    fidelities=("polyfit-5",), reference_fidelity="analytical", checkable=("polyfit-5",),
    inputs=(IOField("r1", "km", "continuous", 6678.0, 42164.0, "departure circular orbit radius"),
            IOField("r2", "km", "continuous", 13356.0, 843280.0, "arrival circular orbit radius")),
    outputs=(IOField("dv_total", "km/s", "continuous", None, None, "total two-impulse delta-v"),),
    cost=CostEstimate(1e-5, ComputeMeasure("flop_estimate", 20.0)),
    reference=compute_reference(),
    description="Cheap polynomial metamodel of the Hohmann budget; the exact vis-viva answer is the "
                "reference, so the record's agreement is the surrogate's real fit error at that point.")

CASE = register(ExperimentCase(CONTRACT, evaluate, compute_reference))
