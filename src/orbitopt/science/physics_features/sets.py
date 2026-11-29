"""The registered physics feature sets: one per E15-01 starter case (E15-04).

Each set below states, in its own registration, what the physics of that case
makes cheap for a metamodel, and what any model of it must not contradict. The
four are deliberately different kinds of argument — an exact superposition, a
known discrete limit with its error term, a manufactured solution sampled on a
grid whose symmetry changes with the node count, and a self-similar two-body
manoeuvre — so the registry is exercised by more than one shape of claim.

The window each set was derived over is recorded with it, and the bounds any of
them takes are the bounds of the box the raw window maps into, so widening the
window invalidates the feature's argument rather than silently widening it.
"""

from __future__ import annotations

import math

from ..cases.heat_phase import BOUNDARY_T0_K, BOUNDARY_T1_K, LENGTH_M
from ..cases.surrogate import MU_EARTH
from ..errors import PhysicsFeatureError
from .base import IDENTITY_RESPONSE, PhysicsFeature, PhysicsFeatureSet, ResponseTransform, register_feature_set
from .consistency import (AsymptoticConvergenceConstraint, BoundConstraint, ConservationBalanceConstraint,
                          MonotonicityConstraint, ScaleInvarianceConstraint)

_PI = math.pi
_KM_PER_S = 1000.0
"""``dv_total`` is declared in km/s while the gravitational parameter is SI, so the dimensionless group
divides by a circular speed expressed in the output's own unit."""


def _circular_speed_si(inputs: dict) -> float:
    return math.sqrt(MU_EARTH / float(inputs["r1"]))


# e15.heat-1d-steady: the steady wall flux is the exact superposition of a conduction term and a
# generation term, so two columns replace five and the response is linear in them.
_HEAT_CONDUCTION = PhysicsFeature(
    name="conduction_flux",
    kind="conservation",
    expression="k * (T0 - T1) / L",
    dimension="W/m^2",
    rationale="the conductive part of the steady one-dimensional balance: the flux the wall carries when "
              "the two faces are held at T0 and T1 and nothing is generated inside it",
    provenance="steady heat equation d/dx(k dT/dx) = -q integrated twice and superposed; verified against "
               "the contract's fdm-2nd fidelity to 1e-9 W/m^2 at the window's corners",
    apply=lambda inputs: float(inputs["k"]) * (float(inputs["T0"]) - float(inputs["T1"])) / float(inputs["L"]),
)
_HEAT_GENERATION = PhysicsFeature(
    name="generation_flux",
    kind="conservation",
    expression="q * L",
    dimension="W/m^2",
    rationale="the total heat generated per unit wall area, which the steady balance sends out through the "
              "two faces in proportions that depend only on the face temperatures; the flux is exactly half "
              "of it when the faces are equal",
    provenance="integral form of the same balance: flux_left + flux_right + q*L = 0; exact for every "
               "quadratic temperature profile the discretisation reproduces",
    apply=lambda inputs: float(inputs["q"]) * float(inputs["L"]),
)
_HEAT_BALANCE = ConservationBalanceConstraint(
    name="wall-balance",
    statement="at one design and the same design with T0 and T1 interchanged, the two left-wall fluxes sum "
              "to -q*L (W/m^2), because what leaves the left face of one is what enters the right face of the "
              "other, and the generation must leave somewhere",
    provenance="integral of the steady balance over the wall; measured on the contract's own simulator at "
               "the window's corners, residual 1.4e-10 W/m^2",
    tolerance_absolute=1e-6,
    tolerance_relative=0.01,
    mirror=lambda inputs, names: {**inputs, "T0": inputs["T1"], "T1": inputs["T0"]},
    balance=lambda a, b, mean_a, mean_b: mean_a + mean_b + a["q"] * a["L"],
    reference=lambda a, b: abs(a["q"] * a["L"]),
)
_HEAT_MONOTONICITY = MonotonicityConstraint(
    name="flux-falls-with-generation",
    statement="raising the volumetric source q at fixed L lowers the left-wall flux: more heat generated "
              "inside the wall leaves through the right face, so flux_left moves downwards",
    provenance="d flux_left / d q = -L/2 exactly; the window's smallest L is 0.75 m and a 5% step in q is "
               "25 W/m^3, so the physics guarantees a drop of at least 9.38 W/m^2, and the 2.5 W/m^2 "
               "tolerance below is a quarter of that guarantee",
    tolerance_absolute=2.5,
    column="q",
    direction=-1,
    delta_fraction=0.05,
)

# e15.quadrature-sine: the exact integral is the n -> infinity limit, and Euler-Maclaurin gives the
# leading correction in closed form, which makes the trapezoid value nearly linear in two columns.
_QUAD_EXACT = PhysicsFeature(
    name="exact_integral",
    kind="asymptotics",
    expression="cos(a) - cos(b)",
    dimension="1",
    rationale="the n -> infinity limit of the composite trapezoid rule, which the fitted response must "
              "approach as n grows; every panel-count response is a perturbation of it",
    provenance="antiderivative of sin over [a, b]; the contract's own analytical reference is the same "
               "expression at its canonical inputs",
    apply=lambda inputs: math.cos(float(inputs["a"])) - math.cos(float(inputs["b"])),
)
_QUAD_CORRECTION = PhysicsFeature(
    name="maclaurin_correction",
    kind="asymptotics",
    expression="(cos(a) - cos(b)) * (b - a)^2 / n^2",
    dimension="1",
    rationale="the leading discretisation error of the trapezoid rule is h^2/12 * (f'(b) - f'(a)), and for "
              "f = sin that is exactly -1/12 times this column, so the fitted response is the exact integral "
              "less this column over twelve plus O(n^-4)",
    provenance="Euler-Maclaurin summation formula, first correction term; residual against the contract's "
               "trapezoid fidelity is 1.2e-7 in absolute value over 40 random designs in the window",
    apply=lambda inputs: (math.cos(float(inputs["a"])) - math.cos(float(inputs["b"])))
    * (float(inputs["b"]) - float(inputs["a"])) ** 2 / float(inputs["n"]) ** 2,
)
_QUAD_BOUND = BoundConstraint(
    name="sine-amplitude-bound",
    statement="|integral| <= |b - a|: the trapezoid sum weights node values by positive panel widths that "
              "sum to less than |b - a|, and |sin| never exceeds one",
    provenance="|sin| <= 1 and the trapezoid weights h*(1, 2, ..., 2, 1)/2 with h = (b - a)/n",
    tolerance_absolute=0.0,
    tolerance_relative=0.0,
    lower=lambda inputs: -abs(float(inputs["b"]) - float(inputs["a"])),
    upper=lambda inputs: abs(float(inputs["b"]) - float(inputs["a"])),
)
_QUAD_MONOTONICITY = MonotonicityConstraint(
    name="integral-grows-with-upper-limit",
    statement="raising the upper limit b while a is held fixed raises the integral, for b up to pi where the "
              "integrand is still positive; past pi the accumulated area turns back, so probes that cross pi "
              "are not asked",
    provenance="d/da..db of the exact integral is -cos(b), which is at least +0.707 over the window's b "
               "range; a 5% step in b is 0.0785 rad, so the guarantee is a rise of at least 0.055 and the "
               "tolerance is a quarter of it",
    tolerance_absolute=0.015,
    column="b",
    direction=1,
    delta_fraction=0.05,
    domain=lambda inputs: float(inputs["b"]) <= _PI and float(inputs["a"]) <= _PI,
)
_QUAD_ASYMPTOTICS = AsymptoticConvergenceConstraint(
    name="converges-to-exact-integral",
    statement="with a and b held, taking 16 more panels must land the prediction closer to cos(a) - cos(b) "
              "than it already was, because the trapezoid error is O(n^-2) and its sign is fixed by the "
              "endpoint derivatives over this window",
    provenance="composite trapezoid error -h^2/12 * (f'(b) - f'(a)) with O(h^4) remainder; the step is a "
               "sixteenth of the window's n range so the pair spans a real refinement. The absolute floor is "
               "0.25% of the canonical integral: the relative tolerance alone is a fraction of how far the "
               "coarser prediction still sits from the limit, so it shrinks to nothing as a model gets "
               "accurate, and a residual of 5e-4 would be called a violation of a claim that is true to "
               "within rounding. Raw-arm residuals here run to 0.12, twenty times the floor",
    tolerance_absolute=0.005,
    tolerance_relative=0.05,
    column="n",
    limit=lambda inputs: math.cos(float(inputs["a"])) - math.cos(float(inputs["b"])),
    step=16.0,
)

# e15.poisson-unit-square: the output is one node of a manufactured solution, and which node depends on the
# parity of n. A raw metamodel sees a sawtooth in n; these two columns make it linear again.
_POISSON_NODE = PhysicsFeature(
    name="node_value",
    kind="symmetry",
    expression="1 if n is odd else cos(pi / (2 * (n + 1)))^2",
    dimension="1",
    rationale="what the exact solution sin(pi*x) sin(pi*y) is worth at the node the output samples. With an "
              "odd n the grid is reflection-symmetric about the centre and has a node exactly on the peak, "
              "so that node is worth 1; with an even n the nearest nodes straddle the peak and are worth "
              "cos^2(pi*h/2) each. The output's sawtooth in n is this symmetry change, and this column "
              "carries it",
    provenance="the contract's own reference solution evaluated at the sampled node x = y = 0.5 (odd n) or "
               "x = y = 0.5 -+ h/2 (even n), with h = 1 / (n + 1)",
    apply=lambda inputs: 1.0 if int(round(float(inputs["n"]))) % 2 else math.cos(
        _PI / (2.0 * (int(round(float(inputs["n"]))) + 1))) ** 2,
)
_POISSON_H2 = PhysicsFeature(
    name="h_squared",
    kind="asymptotics",
    expression="(1 / (n + 1))^2",
    dimension="1",
    rationale="the second-order discretisation's own small parameter: the discrete solution differs from the "
              "manufactured one by this times a bounded factor, so with node_value fixing where the node sits "
              "this column fixes the rest",
    provenance="the measured defect is 0.82 * h^2 across the whole window to two significant figures, at both "
               "parities: the coefficient is the discrete eigenvalue's own O(h^2) error",
    apply=lambda inputs: 1.0 / (int(round(float(inputs["n"]))) + 1) ** 2,
)
_POISSON_BOUND = BoundConstraint(
    name="discrete-maximum-principle",
    statement="0 < u_center <= 1.002: the forcing is non-positive with zero Dirichlet data, so the discrete "
              "solution is positive by the maximum principle, and the node it samples cannot exceed the "
              "continuous maximum of 1 by more than the discretisation's own eigenvalue defect",
    provenance="discrete maximum principle for an M-matrix; the margin is measured, not guessed - the "
               "simulator's own worst value over the window is 1.00122 at the coarsest odd grid, against a "
               "bound of 1.002",
    tolerance_absolute=0.0,
    tolerance_relative=0.0,
    lower=lambda inputs: 0.0,
    upper=lambda inputs: 1.002,
)
_POISSON_ASYMPTOTICS = AsymptoticConvergenceConstraint(
    name="converges-to-one",
    statement="adding two nodes must bring the centre value closer to 1 than it was. The step is two, not "
              "one, because one node changes which node is sampled and that is a different experiment; with "
              "the parity held the method is second-order and monotone",
    provenance="measured on the simulator over the window's grid levels: |u_center - 1| falls monotonically "
               "within each parity class, from 1.22e-3 at n = 25 to 5.14e-4 at n = 39 on the odd branch and "
               "from 2.63e-3 at n = 24 to 1.08e-3 at n = 38 on the even branch",
    tolerance_absolute=0.0,
    tolerance_relative=0.25,
    column="n",
    limit=lambda inputs: 1.0,
    step=2.0,
)

# e15.surrogate-hohmann-dv: two radii and a gravitational parameter carry no other length, so everything
# depends on the ratio, and the transfer speed scales with the circular speed at the initial radius.
_HOHMANN_RATIO = PhysicsFeature(
    name="log_ratio",
    kind="dimensionless-group",
    expression="log10(r2 / r1)",
    dimension="1",
    rationale="the transfer is a function of the two radii only through their ratio once the speed scale is "
              "taken out, so the ratio - in log, because the physics is a power law in it and the window "
              "spans a factor two - is the whole design space",
    provenance="the contract's metamodel is itself a degree-5 polynomial in log10(r2/r1), and the Hohmann "
               "formula it stands in for is homogeneous of degree -1/2 in length",
    apply=lambda inputs: math.log10(float(inputs["r2"]) / float(inputs["r1"])),
)
_HOHMANN_RESPONSE = ResponseTransform(
    name="dv_over_circular_speed",
    expression="dv_total / sqrt(mu / r1)",
    dimension="1",
    rationale="dividing the total delta-v by the circular speed at the initial radius strips the problem's "
              "only remaining velocity scale, which leaves a number that depends on nothing but the ratio; "
              "fitted raw, the same response still carries a sqrt(1/r1) the design matrix cannot express",
    provenance="vis-viva: every speed in a two-body transfer built on r1 is circular_speed(r1) times a "
               "function of r2/r1; measured drift of the dimensionless value under a 10% uniform scaling of "
               "both radii is 4.3e-16 relative on the contract's own fidelity",
    mode="ratio",
    scale=lambda inputs: _circular_speed_si(inputs) / _KM_PER_S,
)
_HOHMANN_SCALING = ScaleInvarianceConstraint(
    name="self-similar-scaling",
    statement="scaling both radii by f multiplies the total delta-v by f^-1/2, because gravity plus two radii "
              "has no length scale of its own",
    provenance="homogeneity of the Hohmann formula; the simulator's own dimensionless answer is invariant to "
               "4.3e-16 relative, so any drift a model reports here is the model's, not the problem's",
    tolerance_absolute=0.0,
    tolerance_relative=0.01,
    columns=("r1", "r2"),
    power=-0.5,
    min_factor_gain=0.02,
)
_HOHMANN_MONOTONICITY = MonotonicityConstraint(
    name="dv-grows-with-target-radius",
    statement="raising the target radius r2 at fixed r1 raises the total delta-v, up to r2/r1 = 11.5: the "
              "Hohmann cost peaks near a ratio of 11.94 and this window only reaches 7.89, but the probes "
              "check the ratio too so the claim is never tested past the peak",
    provenance="d dv_total / d r2 > 0 for r2/r1 below the maximum; a 5% step in r2 is 1054 km and the "
               "guaranteed rise over the window is 9.14e-3 km/s, of which the tolerance is a quarter",
    tolerance_absolute=0.0025,
    column="r2",
    direction=1,
    delta_fraction=0.05,
    domain=lambda inputs: float(inputs["r2"]) <= 11.5 * float(inputs["r1"]),
)

register_feature_set(PhysicsFeatureSet(
    model_id="e15.heat-1d-steady",
    output="flux_left",
    window_fraction=0.25,
    features=(_HEAT_CONDUCTION, _HEAT_GENERATION),
    constraints=(_HEAT_BALANCE, _HEAT_MONOTONICITY),
    notes="modelled on the left-wall flux rather than the contract's first output T_mid, because the flux is "
          "exactly linear in these two columns while the mid-plane temperature is not; the two features are "
          "the terms of one balance, so a violation of the balance shows up as a disagreement between them",
))

register_feature_set(PhysicsFeatureSet(
    model_id="e15.quadrature-sine",
    output="integral",
    window_fraction=0.25,
    features=(_QUAD_EXACT, _QUAD_CORRECTION),
    constraints=(_QUAD_BOUND, _QUAD_MONOTONICITY, _QUAD_ASYMPTOTICS),
    response=IDENTITY_RESPONSE,
    notes="the window's b range straddles pi, so the integral is not monotone in b across the whole box; the "
          "monotonicity constraint says so and restricts itself to b <= pi instead of reporting a false "
          "violation",
))

register_feature_set(PhysicsFeatureSet(
    model_id="e15.poisson-unit-square",
    output="u_center",
    window_fraction=0.25,
    features=(_POISSON_NODE, _POISSON_H2),
    constraints=(_POISSON_BOUND, _POISSON_ASYMPTOTICS),
    notes="the raw response is a sawtooth in n and no polynomial of it is honest; the parity of n is a "
          "symmetry property of the grid, which is why node_value is registered as a symmetry feature and the "
          "convergence constraint steps by two",
))

register_feature_set(PhysicsFeatureSet(
    model_id="e15.surrogate-hohmann-dv",
    output="dv_total",
    window_fraction=0.25,
    features=(_HOHMANN_RATIO,),
    response=_HOHMANN_RESPONSE,
    constraints=(_HOHMANN_SCALING, _HOHMANN_MONOTONICITY),
    notes="one feature and one response scaling, taken from the problem's homogeneity: the metamodel is a "
          "function of the ratio alone once the circular speed is divided out, so any second input column "
          "would only be variance",
))


# e15.heat-1d-phase: the sinusoidal source's phase drops out of the cos term and the exact mid-plane
# temperature splits into the uniform-source parabola plus a single sin(phi) correction; their sum is the
# reference itself to 6e-14, so a GP on these two columns only has the scheme's O(h^2) discretisation left.
_PHASE_UNIFORM = PhysicsFeature(
    name="uniform_source_mid_T",
    kind="conservation",
    expression="T0 + (T1 - T0) / 2 + q0 * L^2 / (8 * k)",
    dimension="K",
    rationale="the mid-plane temperature when the source is uniform (a = 0): the steady balance makes a "
              "parabola whose mid value is the boundary mean plus q0*L^2/8k, the limit every phase-shifted "
              "design perturbs",
    provenance="steady conduction with q = q0 integrates to a parabola; this is the a = 0 cut of the "
               "contract's own closed-form reference, exact at the window's interior",
    apply=lambda inputs: BOUNDARY_T0_K + (BOUNDARY_T1_K - BOUNDARY_T0_K) / 2.0
    + float(inputs["q0"]) * LENGTH_M ** 2 / (8.0 * float(inputs["k"])),
)
_PHASE_MODULATION = PhysicsFeature(
    name="phase_modulation",
    kind="asymptotics",
    expression="-q0 * a * L^2 * sin(phi) / (2 * pi^2 * k)",
    dimension="K",
    rationale="the shift the source's phase puts on the mid plane: the cos(phi) parts of the two "
              "antiderivative evaluations cancel exactly, leaving only this sin(phi) term, so the response "
              "is the uniform-source value plus this column and nothing else",
    provenance="double integral of q = q0(1 + a sin(2 pi x/L + phi)): the second antiderivative B gives "
               "T_mid = T0 + (T1-T0)/2 + (B(L)/2 - B(L/2))/k, whose cos(phi) pieces are equal and cancel; "
               "verified against the contract's analytic reference to 6e-14 K over 2000 random window designs",
    apply=lambda inputs: -float(inputs["q0"]) * float(inputs["a"]) * LENGTH_M ** 2
    * math.sin(float(inputs["phi"])) / (2.0 * math.pi ** 2 * float(inputs["k"])),
)

register_feature_set(PhysicsFeatureSet(
    model_id="e15.heat-1d-phase",
    output="T_mid",
    window_fraction=0.25,
    features=(_PHASE_UNIFORM, _PHASE_MODULATION),
    constraints=(),
    response=IDENTITY_RESPONSE,
    notes="an exact-solution split rather than a constraint argument: the reference T_mid is the sum of "
          "these two columns to machine precision, so a campaign fitted on them has only the finite-"
          "difference scheme's discretisation error left to model. No physical constraint is registered "
          "because the exact split already pins the surface; a bound or monotonicity claim would only "
          "restate the closed form",
))
