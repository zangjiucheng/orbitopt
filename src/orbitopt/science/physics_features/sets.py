"""The registered physics feature sets: one per case with a physics argument.

Each set below states, in its own registration, what the physics of that case
makes cheap for a metamodel, and what any model of it must not contradict. The
original four are deliberately different kinds of argument — an exact
superposition, a known discrete limit with its error term, a manufactured
solution sampled on a grid whose symmetry changes with the node count, and a
self-similar two-body manoeuvre — so the registry is exercised by more than one
shape of claim.

Every feature also declares a ``target_knowledge`` level (E15C-06): how much of
the target's closed form the expression itself contains. Quadrature, phase and
Poisson encode the analytical answer in their columns and heat encodes the
exact flux balance; only the Hohmann ratio and the fin's three groups are plain
physical quantities, and only those sets are admissible for a generalization
evaluation — see :mod:`orbitopt.science.physics_features.leakage`.

The window each set was derived over is recorded with it, and the bounds any of
them takes are the bounds of the box the raw window maps into, so widening the
window invalidates the feature's argument rather than silently widening it.
"""

from __future__ import annotations

import math

from ..cases.fin_radiative import BETA_HI, BETA_LO, FIN_PARAMETER_HI, FIN_PARAMETER_LO, RADIATION_HI, RADIATION_LO
from ..cases.panel_nonlinear import (A_HI, A_LO, BETA_HI as _PANEL_BETA_HI, BETA_LO as _PANEL_BETA_LO, B_HI, B_LO,
                                          GAMMA_HI, GAMMA_LO, K0_W_M_K)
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
    target_knowledge="affine-encoding",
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
    target_knowledge="affine-encoding",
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
    target_knowledge="analytical-target",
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
    target_knowledge="analytical-target",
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
    target_knowledge="analytical-target",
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
    target_knowledge="affine-encoding",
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
    target_knowledge="none",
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
    target_knowledge="analytical-target",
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
    target_knowledge="analytical-target",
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

# e15.fin-radiative (E15C-06): the generalization benchmark's feature set. No closed form exists for this
# response, so neither can any feature encode one: all three columns are physical quantities computable at any
# design from the inputs alone, and the affine-leakage audit measures the share of the target spread they
# leave unexplained (docs/benchmarks/e15c_06_generalization.json).
_FIN_EFFECTIVE_M = PhysicsFeature(
    name="effective_m",
    kind="scaling",
    expression="sqrt(fin_parameter * (1 + radiation))",
    dimension="1",
    rationale="the fin wavenumber with the surface loss law frozen at the base temperature: the loss per unit "
              "area is M^2*(theta + R*theta^4), which at theta = 1 is M^2*(1 + R) per unit theta, so the "
              "exponential decay length of a long fin is 1 / sqrt(M^2 (1 + R)) whatever the conductivity does",
    provenance="linearisation of the exact loss law at the Dirichlet temperature; the tip response over the "
               "window collapses to a single abscissa against this column more tightly than against any raw "
               "input, measured on 256 window designs at the contract's fvm-2nd fidelity",
    apply=lambda inputs: math.sqrt(float(inputs["fin_parameter"]) * (1.0 + float(inputs["radiation"]))),
    target_knowledge="none",
)
_FIN_RADIATION_SHARE = PhysicsFeature(
    name="radiation_share",
    kind="dimensionless-group",
    expression="radiation / (1 + radiation)",
    dimension="1",
    rationale="the fraction of the base-temperature surface loss carried by the radiation term: it is 0 when "
              "the fin convects alone (the textbook straight fin, where the response is exactly cosh-based) "
              "and tends to 1 as the loss turns radiative, so it separates the regimes the single decay "
              "length of effective_m averages over",
    provenance="share of the dominant term in M^2*(theta + R*theta^4) at theta = 1; measured as the second "
               "column needed to flatten the tip response family — with it, the residual spread across the "
               "window is a fraction of what either raw input alone leaves",
    apply=lambda inputs: float(inputs["radiation"]) / (1.0 + float(inputs["radiation"])),
    target_knowledge="none",
)
_FIN_FILM_M = PhysicsFeature(
    name="film_m",
    kind="scaling",
    expression="sqrt(fin_parameter * (1 + 0.5 * radiation) / (1 + 0.5 * beta))",
    dimension="1",
    rationale="the same decay wavenumber linearised at the mean film temperature theta = 1/2 instead of the "
              "base: the loss slope is 1 + 4*R*theta^3 = 1 + 0.5*R and the conductivity 1 + 0.5*beta there, "
              "so the gap to effective_m IS the nonlinearity — the two abscissae bracket the true decay "
              "length and the fit interpolates between the brackets rather than extrapolating past one",
    provenance="linearisation of the exact loss law and conductivity at the film temperature, a bijection of "
               "the raw inputs; 5-fold cross-validation on 128 window designs at fvm-2nd puts the three-column fit "
               "at or below the raw three inputs for every arm (GP rbf 1.5e-6 vs 1.6e-6, GP matern32 "
               "5.6e-5 vs 1.0e-4, poly-OLS 2.4e-4 vs 2.8e-4 out-of-fold RMSE)",
    apply=lambda inputs: math.sqrt(float(inputs["fin_parameter"]) * (1.0 + 0.5 * float(inputs["radiation"]))
                                   / (1.0 + 0.5 * float(inputs["beta"]))),
    target_knowledge="none",
)
_FIN_TIP_BOUND = BoundConstraint(
    name="tip-bounded-by-base",
    statement="0 < tip_temperature <= 1: the base is held at 1 and every point of the fin loses heat to a "
              "sink at 0, so the discrete maximum principle puts the maximum at the base; the lower bound is "
              "the discrete minimum principle",
    provenance="discrete maximum principle for the conservative FVM with a positive loss law (k = 1 + "
               "beta*theta > 0, theta + R*theta^4 strictly increasing in theta > 0); measured extremes over "
               "300 window designs at fvm-2nd: 0.0171 up to 0.9755",
    tolerance_absolute=0.0,
    tolerance_relative=0.0,
    lower=lambda inputs: 0.0,
    upper=lambda inputs: 1.0,
)
_FIN_TIP_MONOTONICITY = MonotonicityConstraint(
    name="tip-falls-with-fin-parameter",
    statement="raising M^2 at fixed beta and R lowers the tip temperature: more surface loss per unit "
              "conduction cools the tip further, for every conductivity and radiation level in the window",
    provenance="d tip / d M^2 < 0 by maximum-principle coupling (the larger-M^2 solution is a sub-solution); "
               "measured on the contract's own fvm-2nd fidelity over the full box, a 5% step in fin_parameter "
               "moves the tip down by at least 4.83e-4 at every design probed, and the 1.2e-4 tolerance below "
               "is a quarter of that guarantee",
    tolerance_absolute=1.2e-4,
    column="fin_parameter",
    direction=-1,
    delta_fraction=0.05,
)

register_feature_set(PhysicsFeatureSet(
    model_id="e15.fin-radiative",
    output="tip_temperature",
    window_fraction=0.25,
    features=(_FIN_EFFECTIVE_M, _FIN_RADIATION_SHARE, _FIN_FILM_M),
    constraints=(_FIN_TIP_BOUND, _FIN_TIP_MONOTONICITY),
    response=IDENTITY_RESPONSE,
    notes="the set built to be audited: no closed form exists for this response, so the target-knowledge "
          "declaration here is as close to vacuous as a physics feature can be, and the leakage gate it must "
          "pass is the mechanical one. The three columns are a bijection of the three inputs; the declared "
          "bounds are the declared window "
          f"({BETA_LO}-{BETA_HI}, {RADIATION_LO}-{RADIATION_HI}, {FIN_PARAMETER_LO}-{FIN_PARAMETER_HI})",
))

# e15c.panel-nonlinear (E15C-11): the closed-form-free case, so its feature set cannot encode an answer at
# all. The four columns are a bijection of the four declared inputs — dimensional-analysis groupings of the
# source, the share of the source in the mode that cools the centre, and the two physics knobs as declared —
# and the mechanical leakage audit is what licenses them for a generalization evaluation.
_PANEL_RISE_SCALE = PhysicsFeature(
    name="rise_scale",
    kind="scaling",
    expression="(A + B) / (2 pi^2 K0)",
    dimension="K",
    rationale="the temperature rise dimensional analysis assigns the panel: the source's total amplitude over "
              "the box's fundamental eigenvalue (2 pi^2) and the reference conductivity, which is the only rise "
              "scale the problem has before the pattern and the stiffening have been accounted for",
    provenance="the linear uniform-panel response to a modal source is the mode amplitude over K0 * lambda_1, "
               "and (A + B) bounds the two-mode source pointwise; measured on 48 window designs at fdm-mid, "
               "this single column leaves 11.9% of the centre-rise spread unexplained",
    apply=lambda inputs: (float(inputs["A"]) + float(inputs["B"])) / (2.0 * _PI ** 2 * K0_W_M_K),
    target_knowledge="none",
)
_PANEL_MODE_BALANCE = PhysicsFeature(
    name="mode_balance",
    kind="dimensionless-group",
    expression="B / (A + B)",
    dimension="1",
    rationale="the share of the source carried by the third mode, which is negative at the panel centre while "
              "the fundamental is positive there: it is 0 for a single-mode panel and rises as the centre "
              "cooling mode takes over, so it separates designs of the same total source amplitude",
    provenance="sign structure of sin(3 pi x) sin(pi y) against sin(pi x) sin(pi y) on the unit square; the "
               "two-mode source keeps its declared sign pattern for every design in the box, so the share is "
               "the whole statement about modal composition the inputs allow",
    apply=lambda inputs: float(inputs["B"]) / (float(inputs["A"]) + float(inputs["B"])),
    target_knowledge="none",
)
_PANEL_PATTERN = PhysicsFeature(
    name="pattern_amplitude",
    kind="dimensionless-group",
    expression="gamma",
    dimension="1",
    rationale="the modulation amplitude of the conductivity as declared: it is what makes the problem have no "
              "closed form, since the Kirchhoff transform needs a conductivity that depends on temperature "
              "alone, so this column is the distance from the solvable limit rather than a re-labelled input",
    provenance="declared input, kept raw because the physics it controls (the divergence cross term "
               "k grad(pattern) . grad T) has no dimensionless reduction that does not use the answer",
    apply=lambda inputs: float(inputs["gamma"]),
    target_knowledge="none",
)
_PANEL_STIFFENING = PhysicsFeature(
    name="stiffening",
    kind="dimensionless-group",
    expression="beta",
    dimension="1",
    rationale="the conductivity's own temperature sensitivity as declared: at beta = 0 the panel is a linear "
              "variable-coduction problem, and every non-zero value couples the field to itself, so this is the "
              "column that says how far from linear the response is allowed to be",
    provenance="declared input, kept raw: the natural group beta * rise / DELTA_K would need the rise, which is "
               "the target, and using the rise_scale stand-in instead measured a tighter affine fit (0.035 vs "
               "0.037 residual), i.e. it leaked slightly more rather than less",
    apply=lambda inputs: float(inputs["beta"]),
    target_knowledge="none",
)
_PANEL_RISE_ENVELOPE = BoundConstraint(
    name="rise-within-uniform-panel-envelope",
    statement="the centre rise sits inside [-B / (8 K_min), (A + B) / (8 K_min)] with K_min = K0 (1 - gamma): "
              "a panel whose conductivity were frozen at its lowest value everywhere and whose source were "
              "replaced by its pointwise bound (or its negative bound) can only be hotter (or colder) at the "
              "centre than the panel actually is",
    provenance="maximum principle: k >= K_min (1 + beta T / DELTA_K) >= K_min wherever T > 0 and the source is "
               "bounded by A + B and below by -B, so the solution is boxed by the uniform-panel torsion problems "
               "-K_min lap psi = (A + B) and -K_min lap psi = B, whose maxima on the unit square are (A + B) / (8 "
               "K_min) and B / (8 K_min) (the circumscribed-disk comparison); measured on 48 window designs at "
               "fdm-mid: zero violations, centre rises 27.1-47.7 K against envelopes 152.6-282.8 K, so the "
               "constraint is a sanity envelope and not a sharpening",
    tolerance_absolute=0.0,
    tolerance_relative=0.0,
    lower=lambda inputs: -float(inputs["B"]) / (8.0 * K0_W_M_K * (1.0 - float(inputs["gamma"]))),
    upper=lambda inputs: (float(inputs["A"]) + float(inputs["B"])) / (8.0 * K0_W_M_K * (1.0 - float(inputs["gamma"]))),
)
_PANEL_RISE_WITH_SOURCE = MonotonicityConstraint(
    name="rise-grows-with-source",
    statement="raising the fundamental-mode amplitude A at fixed everything else raises the centre rise, for "
              "every pattern and stiffening level in the box",
    provenance="maximum-principle coupling: the solution for the larger A is a super-solution of the smaller-A "
               "problem because the source enters monotonically and the conductivity does not depend on A, so the "
               "ordering is exact for the continuous problem and for the conservative scheme; measured over 48 "
               "window designs at fdm-coarse, a +5% step in A raised the centre by at least 0.891 K at every "
               "design probed, and the tolerance below is a quarter of that guarantee",
    tolerance_absolute=0.22,
    column="A",
    direction=1,
    delta_fraction=0.05,
)
_PANEL_RISE_WITH_STIFFENING = MonotonicityConstraint(
    name="rise-falls-as-conduction-stiffens",
    statement="raising the stiffening beta at fixed everything else lowers the centre rise: a conductivity that "
              "grows with temperature conducts the heat to the walls faster, and the walls are the only sink",
    provenance="k(T) is non-decreasing in T wherever T > 0 and the maximum principle localises the maximum where "
               "T > 0, so the beta-ordering of the solutions is a standard sub-solution argument; measured over "
               "48 window designs at fdm-coarse, a +5% step in beta lowered the centre by at least 0.029 K at "
               "every design probed, and the tolerance below is a quarter of that guarantee",
    tolerance_absolute=0.007,
    column="beta",
    direction=-1,
    delta_fraction=0.05,
)

register_feature_set(PhysicsFeatureSet(
    model_id="e15c.panel-nonlinear",
    output="theta_center",
    window_fraction=0.25,
    features=(_PANEL_RISE_SCALE, _PANEL_MODE_BALANCE, _PANEL_PATTERN, _PANEL_STIFFENING),
    constraints=(_PANEL_RISE_ENVELOPE, _PANEL_RISE_WITH_SOURCE, _PANEL_RISE_WITH_STIFFENING),
    response=IDENTITY_RESPONSE,
    notes="the set for a problem that has no closed form to encode: all four columns are declared-input "
          "groupings, the pair (gamma, beta) raw, and together a bijection of the four inputs, so the only "
          "admissibility argument available is the mechanical one — the measured affine residual on 48 window "
          f"designs at fdm-mid is 0.037 against the 0.02 gate. The declared box is ({A_LO}-{A_HI}, "
          f"{B_LO}-{B_HI}, {GAMMA_LO}-{GAMMA_HI}, {_PANEL_BETA_LO}-{_PANEL_BETA_HI})",
))
