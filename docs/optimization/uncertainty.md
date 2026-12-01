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

The ids name real backends now. `orbitopt.saa` implements `expectation` and
`mean_variance`, nothing else; below is what it does with them.
`orbitopt.risk` implements `expectation`, `cvar` and `chance` — the tail
score and the violation probability — and nothing else. A `worst_case`
or `dro_expectation` problem routes past both with `rejection` naming the
class, and no solver yet implements those — E16-04's robust-MIP layer is where
`worst_case` lands.

## Sampling the mean: `orbitopt.saa`

Sample average approximation replaces `min_x E_xi[f(x, xi)]` with the mean over
`n` drawn scenarios, minimises that surrogate, and then measures the answer on
scenarios the fit never saw. `orbitopt.saa` is that loop over an E16-02 sample
space:

```python
from orbitopt.optimization import parse_uncertain_problem
from orbitopt.optimization.solvers import SaaSolver

result = SaaSolver().solve(parse_uncertain_problem(data), seed=7,
                           options={"samples": 1024, "method": "sobol", "adaptive": True})
print(result.x, result.expected_objective, result.optimality_gap)
```

`n` scenarios are drawn per batch, `batches` (default 4) times, from one law per
uncertain parameter. `method` picks the sampler: `monte-carlo`, `latin-hypercube`
or `sobol`, each inverted through the law's own quantile, so the draw is in the
parameter's declared unit; `antithetic` mirrors each row of a Monte Carlo cube
about its centre. The batches are what makes the reported numbers honest: the
in-sample objective is the mean of the batch optima and is optimistic, every
batch is re-evaluated on its own fresh validation sample, and the mean of those
out-of-sample values is `expected_objective`, with a Student-t interval at
`confidence`. `optimality_gap` is the validation mean plus its margin minus the
in-sample mean minus its margin: the classic two-sided SAA bound, wide when the
sample is small, and shrinkable.

With `adaptive` the sample grows by `growth` per round until the gap's upper
edge falls below `gap_target` times the magnitude of the value bounded, or
`max_samples` is reached. `crn`
(default on) makes each round the leading rows of the last one, which is exact
for Monte Carlo and Sobol and impossible for a stratified Latin-hypercube cube,
where growth therefore stops; with `crn` off each round draws a fresh cube.
Each round's bounds land in `rounds`.

`inner` picks the surrogate minimiser: SLSQP, or differential evolution for a
non-convex expectation. Both are seeded from the same `seed` as the cubes, so
one seed, one budget without a wall-clock limit, one answer, twice. `mean_variance`
replaces each batch's mean with `mean + risk_aversion * variance` of the same
draw; the objective's own `Operator` carries the trade-off weight.

Refusals come back as results, not exceptions: an objective no expectation
scores, a constraint scored by `chance`/`worst_case`/`cvar`/`dro_expectation`
instead of the average SAA takes, and a problem with no uncertainty at all are
each `Termination.ERROR` with the class named. A deterministic objective under
an uncertain constraint is not a refusal — there is nothing to average in it, so
its out-of-sample estimate is itself, with an interval of width zero.

## Tails and chances: `orbitopt.risk`

`min_x CVaR_alpha(f)` and `Pr(g(x, xi) <= 0) >= 1 - epsilon` ask for quantiles,
which no average computes. `orbitopt.risk` fits the Rockafellar-Uryasev
surrogate `eta + E[max(0, f - eta)] / (1 - alpha)` — convex in the decision
jointly with the auxiliary `eta` the solver appends to the search vector — over
a fixed E16-02 sample, reformulates each `chance` constraint, and then measures
everything that matters on a validation sample the fit never saw:

```python
from orbitopt.optimization import parse_uncertain_problem
from orbitopt.optimization.solvers import RiskSolver

result = RiskSolver().solve(parse_uncertain_problem(data), seed=7,
                            options={"samples": 1024, "reformulation": "auto"})
print(result.x, result.cvar, result.constraints[0].empirical_violation)
```

A `cvar`-scored objective, and each `chance` constraint the sample cannot
handle exactly, get the same surrogate treatment at the tail fraction the
operator states (`alpha` for `cvar`, `epsilon` for a chance constraint scored
by its inner approximation); the fitted surrogate is a convex upper bound on
the quantile, so enforcing it is conservative. `in_sample_values` and the
fitted `eta` in the evidence let a caller recompute the surrogate value itself.

A `chance` constraint linear in the uncertain parameters under normal laws
needs no surrogate at all: `Pr(a(x)·xi <= b(x)) >= 1 - epsilon` is the second-
order-cone cut `a(x)·mu + Phi^-1(1 - epsilon) * ||Lambda^(1/2) a(x)|| <= b(x)`
over the declared means and covariance, and `reformulation: "auto"` takes it
wherever it exists; the test suite checks it against the closed-form optimum.
`reformulation` forces a path instead: `"exact"` refuses (as an error result
naming the law or the nonlinearity that blocks it) where no Gaussian cut
exists, `"cvar"` always uses the auxiliary-`eta` inner bound, and `"scenario"`
enforces every drawn scenario.

What comes back is the empirical truth, not the fitted bound: each risk
constraint carries its out-of-sample violation rate and a Clopper-Pearson
interval at `confidence`, and `var`/`cvar` report the objective tail on the
validation sample at `report_alpha`, signed into the declared sense.
Refusals are results with the operator named: `worst_case`,
`dro_expectation`, a `cvar` on an equality, and a deterministic problem.
