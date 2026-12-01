# Uncertainty-aware IR

`orbitopt.optimization.uncertainty` adds one section to an Optimization IR
document: which parameters vary, how they vary, and how each objective and
constraint is scored under that variation. The deterministic problem stays
exactly where it was, so an uncertainty-aware problem is the deterministic
problem plus what a robust or stochastic solver needs to know. See
[ADR optimization-0002](../adr/optimization-0002-uncertainty-aware-ir.md) for
why it is layered this way.

```python
from orbitopt.optimization import parse_uncertain_problem

problem = parse_uncertain_problem(json.load(open("problem.json")))
problem.xi_names                       # ("rho", "cd")
problem.operator_for("objective", "q") # Operator(name='q', operator='expectation', ...)
problem.problem_digest()               # the unchanged deterministic digest
```

## The document

A wrapper document carries the deterministic problem under `problem` and the
new section under `uncertainty`. A document with no `problem` key is an
ordinary IR 1.0 or 1.1 document and parses unchanged, with an empty
uncertainty section.

```json
{
  "schemaVersion": "1.0",
  "problem": { "schemaVersion": "1.1", "id": "entry-door", "variables": [...], "parameters": [...],
               "objectives": [...], "constraints": [...] },
  "uncertainty": {
    "parameters": [{"name": "rho", "distribution": {"kind": "uniform", "lower": 1.0, "upper": 1.4}},
                   {"name": "cd", "distribution": {"kind": "empirical", "samples": [0.30, 0.33, 0.36]}}],
    "sets": [{"name": "gust", "kind": "interval", "names": ["rho", "cd"],
              "lower": [1.0, 0.30], "upper": [1.4, 0.40]}],
    "ambiguity_sets": [{"name": "moment", "kind": "moment", "names": ["rho"], "mean": [1.2],
                        "mean_radius": 0.1}],
    "objective_operators": [{"name": "q", "operator": "expectation"},
                            {"name": "mass", "operator": "worst_case", "set": "gust"}],
    "constraint_operators": [{"name": "heat", "operator": "chance", "epsilon": 0.05}]
  }
}
```

An uncertain parameter must be a `Parameter` of the embedded problem: that is
where its unit and its nominal value live, and the deterministic IR only
accepts an expression whose names are declared. So `rho` and `cd` appear twice,
once as parameters and once here as the quantities that vary. The embedded
problem on its own is the snapshot at nominal values, which is what a solver
linearises at and what the guard's fingerprint protects.

## Problem classes

Each objective and constraint that reads an uncertain parameter carries exactly
one operator. These are the six statements the IR can make; the first five are
the epic's target classes.

| Statement | `operator` | Fields | Where |
|---|---|---|---|
| `E_xi[f(x, xi)]` | `expectation` | | objective, constraint |
| `max_{xi in U} f(x, xi)` | `worst_case` | `set` | objective, constraint |
| `CVaR_alpha(f(x, xi))` | `cvar` | `alpha`, in (0, 1) | objective, constraint |
| `E[f] + lambda Var[f]` | `mean_variance` | `risk_aversion` > 0 | objective |
| `Pr(g(x, xi) <= 0) >= 1 - epsilon` | `chance` | `epsilon`, in (0, 1) | inequality constraint |
| `sup_{P in P} E_P[f(x, xi)]` | `dro_expectation` | `ambiguity` | objective, constraint |

`identity` is also accepted, and means the same thing as carrying no operator
at all: this item is scored as it stands. An item that reads an uncertain
parameter may not use it.

All five sampling-based operators need a distribution for every uncertain
parameter. A `worst_case` operator needs a set instead, and a parameter covered
by that set needs no law.

## How a parameter may vary

`distribution` states a law. `lower`, `upper`, `mean`, `sd`, `median` and
`samples` are in the unit the parameter declares, `rate` in the inverse of it,
and `sigma_log` and `weights` are pure numbers.

| `kind` | Fields | Bounded support |
|---|---|---|
| `uniform` | `lower`, `upper` | yes |
| `normal` | `mean`, `sd` | no |
| `truncated-normal` | `lower`, `upper`, `mean`, `sd` | yes |
| `lognormal` | `median`, `sigma_log` | no |
| `exponential` | `rate` | no |
| `empirical` | `samples`, optional `weights` | yes |

`Distribution.to_si(unit)` converts a law to SI and `Distribution.support_si(unit)`
gives its closed support, so a sampler and a robust solver read the same model
without each parsing units again. `lognormal` and `exponential` need a
dimensionless parameter, because their scale parameters are ratios.

`sets` describes where a `worst_case` operator ranges:

| `kind` | Fields | Shape |
|---|---|---|
| `interval` | `lower`, `upper`, optional `center` | a box |
| `ellipsoid` | `weights`, `radius`, optional `center` | `{xi : sum(((xi - c) / w)^2) <= r^2}` |
| `norm-budget` | `weights`, `radius`, `norm`, optional `gamma`, `center` | `{xi : ||(xi - c) / w|| <= r}`, with at most `gamma` coordinates moving |

`weights` and `radius` are per-axis scales and a dimensionless budget, so one
set may span axes of different dimensions. A `norm-budget` set with `norm: "l1"`
and `gamma: k` is the Bertsimas-Sim budgeted set.

`ambiguity_sets` describes what a `dro_expectation` operator ranges over:

| `kind` | Fields | Meaning |
|---|---|---|
| `moment` | `mean`, optional `sd`, `moments`, `mean_radius`, `cov_radius` | laws with the given moments within a radius |
| `wasserstein` | `reference`, `radius`, optional `support` | laws near the empirical reference |
| `total-variation` | `reference`, `radius` | laws within `radius` in total variation |

`moments` is `"first"` or `"second"` (`"second"` also bounds the covariance) and
defaults to `"first"`. A `wasserstein` radius is a distance, so an empirical
`reference` is in the parameter's unit and a `radius` of `2.0` on a `kg/m^3`
axis means 2 kg/m^3.

## What validation guarantees

`validate_uncertain_problem` returns typed `ProblemError` values with JSON
pointers into the wrapper document, and `parse_uncertain_problem` raises one
`InvalidProblemError` carrying all of them. Construction never validates, so a
half-written proposal can still be built and asked what is wrong with it.

- Every uncertain parameter names a parameter of the embedded problem, names are
  unique, and each carries a model: a distribution, or coverage by a set or an
  ambiguity set that some operator uses.
- Everything that reads an uncertain parameter and is scored carries a
  non-`identity` operator; an operator on an item that reads none is rejected.
- A set or ambiguity set no operator uses is rejected, because it would look
  like a requirement nothing enforces.
- A `chance` operator sits on an inequality constraint, `cvar` and `chance`
  parameters are in range, `mean_variance` is objective-only with a positive
  `risk_aversion`, and each kind carries only its own fields.
- Bounds and reference points are ordered and finite; weights, radii and
  standard deviations are positive.
- The embedded problem is checked against its own schema, at `/problem/...`.
  Its value rules stay `validate_problem`'s, so pass the pair to both: an
  uncertainty section cannot repair an invalid deterministic problem.

`validate_uncertain_problem(problem)` and `validate_problem(problem.problem)`
together are the full check, which is what `orbitopt optimization validate`
will do once it reads wrapper documents.

## Capability routing

`classify_uncertainty` derives what a solver must support from a model, without
validating it, and `UncertaintyCapability` states what one backend does.
`compatible_capabilities` returns the backends that can take the problem, in
the order given.

```python
from orbitopt.optimization import UncertaintyCapability, UncertaintyClass
from orbitopt.optimization import classify_uncertainty, compatible_capabilities

caps = (UncertaintyCapability("saa", classes=(UncertaintyClass.EXPECTATION, UncertaintyClass.CVAR,
                                             UncertaintyClass.MEAN_VARIANCE, UncertaintyClass.CHANCE),
                              max_axes=8),
        UncertaintyCapability("robust-mip", classes=(UncertaintyClass.WORST_CASE,), max_axes=4,
                              bounded_support_required=True))
structure = classify_uncertainty(problem)
structure.requires()          # 'expectation+worst_case+chance over 2 uncertain parameter(s)'
[c.id for c in compatible_capabilities(caps, structure)]     # []
caps[1].rejection(structure)  # 'robust-mip implements no chance and expectation'
```

A backend has to implement every class the problem states, so the example above
routes to neither of these two: `saa` does not do `worst_case` and `robust-mip`
does not do `expectation` or `chance`. That is the point of `requires` and
`rejection` naming the gap instead of returning an empty list. A `worst_case`
problem over a set whose axes carry no law has `bounded_support=True`, since a
set is bounded by construction. `max_axes` and `bounded_support_required` are
the two limits a robust or sampling solver usually has, and `rejection` names the
one that binds, which is what an agent fixes next. A problem with no uncertainty
in it asks nothing of a backend, so every capability accepts it and a
deterministic document routes through the same call.

E16-02 and the solver work that follows decide which real backends these ids
name; this layer only states the requirement.

## The worst-case backend: `robust-counterpart`

E16-04 implemented the `worst_case` class as the registry solver
`robust-counterpart` (`orbitopt.optimization.robust`). An attacked item affine
in `x` and multi-affine in the axes dualizes in closed form over the sets above
— interval and budgeted to LP rows, ellipsoidal to a second-order cone,
polyhedral (via `kernel_sets`, which the IR itself does not model) by LP
duality — so `solve_robust` minimizes the exact finite counterpart instead of
sampling. A worst-case item with no closed-form dual but convex in `x` goes to
an outer-approximation loop: the LP master carries the closed-form rows plus one
linear cut per scenario the oracle visited, and its optimum, with the true
worst case found, bounds the robust optimum from below and above, so the
reported gap is a certificate. Every answer exposes the worst-case realization
`xi*` of each attacked item in its solution and re-checks it adversarially
through `evaluate` alone before claiming `independently_verified`; the LP path
also reports the HiGHS marginals and a strong-duality gap, and the conic path
certifies the KKT system.

```python
from orbitopt.optimization import solve_robust

sol = solve_robust(up)              # up attacks every item worst_case
sol.x, sol.objective_values          # the robust optimum, at declared numerics
sol.scenarios["objective/cost"]      # xi*(x*) in each axis' declared unit
sol.certified, sol.independently_verified
```
