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
score and the violation probability — and nothing else.
`orbitopt.robust-surrogate` implements `expectation`, `worst_case` and `cvar` on
a Gaussian process over design and uncertainty jointly, also below. A
`worst_case` or `dro_expectation` problem routes past SAA and `orbitopt.risk`
with `rejection` naming the class: `worst_case` lands in the robust counterpart
below — or on the surrogate solver when evaluations are expensive — and
`dro_expectation` lands in the DRO backend below, since it ranges over a set of
laws.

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


## Hedging the law: `orbitopt.dro`

E16-07 implemented the `dro_expectation` class as the registry solver
`orbitopt.dro` (`orbitopt.optimization.dro`). It minimises
`sup_{P in P} E_P[f(x, xi)]` over an atom grid: each axis is discretised at the
empirical samples, or at equal-weight quantile grids of `atoms_per_axis` points
for a parametric law, and the joint grid is thinned by mass-merging to at most
`max_atoms` points. Support declared as an `interval` clips the grid. Over that
grid every ambiguity family the IR models has a tractable convex dual, solved
exactly:

- a `wasserstein` ball is the Kantorovich transport LP over pair weights, and
  its dual value `radius * beta + E[max_a (f_a - beta * D(a, ref))]` is reported
  next to the LP marginals;
- a `total-variation` ball is an LP in the perturbed law and its positive and
  negative parts, certified by the same LP duality gap;
- a `moment` ball with `moments: "first"` is an LP over the law's weights, and
  with `moments: "second"` a simplex program solved by SLSQP — first-order
  only, so it is reported with `duality_gap: None` and never certified;
- a KL or chi-square divergence is not in the IR, and enters through
  `kernel_ambiguity`, the way a polyhedral set enters the robust counterpart:
  `solve_dro(up, kernel_ambiguity={"ball": FDivBall.kl(names, radius, (law,))})`
  replaces the set the operator names.

```python
from orbitopt.optimization import FDivBall, solve_dro

sol = solve_dro(up)                # every ambiguity set as declared
sol = solve_dro(up, kernel_ambiguity={"ball": FDivBall.kl(("d",), 0.2, (law,))})
sol.x, sol.worst_case_objective    # the minimised supremum, at declared numerics
sol.duality_gap, sol.optimality_certified
sol.items[0].divergence            # KL/TV/mean-deviation actually attained
```

Both are the dual
  `min_lambda lambda * radius + lambda * E[phi^*((f - eta)/lambda)] + eta`
  solved over its two variables — in closed form for KL, by L-BFGS for chi2 —
  and certified.

The outer problem minimises the worst-case value over `x` by SLSQP; the score
reported is always the worst-case value at the returned point, and the
empirical/mean objective under the plain law comes back separately. Radii must
be positive, and a `dro_expectation` equality constraint is refused — split it
into two inequalities.

The limits are the sanity checks: at `radius` 0 the worst case is the plain
expectation, and a radius large enough to move all mass onto one atom saturates
at `max_a f_a`, the worst-case-robust answer, so DRO interpolates between SAA
and robust optimisation as the radius grows.

`concentration_radius` turns a sample into radii a `confidence`-level guarantee
would cover — DKW for Wasserstein, Hoeffding over quantile bins for total
variation, Hoeffding plus a chi-square spread inflation for a moment set — and
refuses KL, whose ball around a continuous truth contains no finite sample.
`cross_validate_radius` is the empirical half: it refits at each candidate
radius on half the reference rows and scores the point on the other half, and
`best_radius` picks the smallest out-of-sample mean, or CVaR at `tail_level`
with `criterion="tail"`.

### What the answer is certified over

Every grid value above is a supremum over atoms, and only one of the four tags
below says anything about the laws in between. Each `DROSolution` carries
`scope`, `model_certified` and `continuous_support_certified`, and the
certificate's `items[name]` repeats the tag with the assumptions it rests on
(`support`, `support_bounded`, `support_carried`, `grid_cover`, `lipschitz`,
`lipschitz_measured`, `lipschitz_verified`, `convex_on_grid`, `convex_declared`,
`continuum_bound`, `continuum_slack`); an `interval` `support` on an ambiguity set is the model's
support, so it clips the grid rather than meeting the law halfway. A result with
several items reports the weakest tag, because that is the guarantee the whole
answer has.

| `DroScope` | what the reported number is |
|---|---|
| `moment_bound_exact` | the exact supremum over every law the set admits, continuum included: a single-axis first-moment set confined to a declared support whose ends the grid carries, whose attacked function the caller declared convex along that axis (`convex=`) and the atom values do not refute, and whose value equals the closed-form chord `((b - m) f(a) + (m - a) f(b)) / (b - a)` within 1e-6 |
| `empirical_ambiguity_exact` | exact over the attacked grid: every attacked law is empirical, kept whole (a reference `max_atoms` had to thin is a different law and earns no exact tag) and the grid reaches the ends of its support; nothing is claimed off the atoms, where a ball's radius or a declared interval support still admits mass, so the number is a lower bound on the declared set's supremum |
| `continuous_support_approximate` | a discretisation of a continuous law: the number is the grid's, and `continuum_bound` bounds the continuum's by at least `value + factor * L * grid_cover` (the chord, when one is computable, is taken instead if it is larger), with `continuum_slack` the gap stated; `factor` is 1 for a Wasserstein ball, 2 for a first-moment set, `1 + 2 * radius` for total variation |
| `continuous_support_unverified` | no claim: the support is unbounded, a declared support reaches past the atoms, no Lipschitz constant was declared or the measured grid slope refutes the one that was, or the family has no continuum bound (a second-moment set) |

`L` is declared per item, because it is a property of the attacked function and
its units, not something the solver may assume:
`solve_dro(up, lipschitz={"cost": 12.0})`. The constant is tested, not proven:
the largest slope over consecutive grid values on each axis is measured, and a
declared `L` below it refutes the declaration and fails closed to
`continuous_support_unverified`; a constant the grid does not refute is still
the caller's assumption between the atoms (`lipschitz_verified` means "not
refuted on the grid"). `require_continuous_support=True` refuses the
run (a `Termination.ERROR` result naming each item's gap) unless every attacked
item is `moment_bound_exact`.

Convexity is declared the same way, `solve_dro(up, convex=("cost",))`, because
the chord is the supremum only for a function convex on the whole support, and
values at the atoms cannot show that: two atoms always look convex, and a
function can bulge between atoms that pass the check. The grid check can refute
a declaration (the item then falls back to a weaker tag), never stand in for
one, and the verifier refuses a `moment_bound_exact` tag whose certificate does
not record `convex_declared`.

The verifier does not read any of this as true. `verify_solution` constructs
member laws of each ambiguity set and scores the design under each, including
the two-point law on the ends of a declared support, which no sample of the
reference law draws and no reference grid scores: a claimed value below it is
refuted by a number, not by an opinion. Its `dro_scope` check then re-derives
each declared tag from the IR and the certificate's own validity flags, and a
tag claiming more than the model allows — an exact continuum over an undeclared
support, an empirical boundary over a parametric law, a self-contradictory
certificate — is `falsified` with a `dro_scope_overclaim` finding. A result that
declares no tag at all is `not_run`: an undocumented boundary is a gap in the
evidence, not a false claim.

```python
sol = solve_dro(up, lipschitz={"cost": 12.0})
sol.scope.name                       # CONTINUOUS_SUPPORT_APPROXIMATE, say
sol.continuous_support_certified     # False: the bound is stated, not attained
sol.items[0].validity.continuum_bound            # the bound the continuum obeys
sol = solve_dro(up, require_continuous_support=True)   # refuses unless every item is exact
```

## Defending against the posterior: `orbitopt.robust-surrogate`

A problem whose every evaluation is a simulation cannot afford SAA's hundreds of
scenarios per step. `orbitopt.robust-surrogate` is the expensive-simulation
answer to the same operators: one Gaussian process fitted over the joint space
of `x` and `xi`, spending one true evaluation per step on the joint point the
posterior says is most useful, under the operator the objective declares.

```python
from orbitopt.optimization import parse_uncertain_problem
from orbitopt.optimization.solvers import RobustSurrogateSolver

result = RobustSurrogateSolver().solve(parse_uncertain_problem(data), seed=7,
                                       options={"xi_samples": 32, "beta": 2.0})
print(result.x, result.worst_case_objective, result.aleatoric_std, result.epistemic_std)
```

An `expectation` objective is scored by the expected improvement of the
node-mean posterior: the mean over `xi_samples` fixed nodes, with its variance
from `posterior_mean_variance_si`, so the correlation between the nodes is
accounted for rather than averaged away. A `worst_case` objective runs a minimax
search: the acquisition is the highest upper confidence bound (`mean + beta *
std`) the posterior reaches over `adversarial_samples` points of the named set —
interval corners first, ellipsoid and norm-budget points drawn uniformly on the
set — minimised over the design. The chosen design is evaluated at the set point
where that bound peaks, so each step shrinks the bound that ranked it, and the
reported design is the evaluated one whose bound is lowest. Under every operator
the report is chosen only among evaluated designs whose observed constraint
residuals, averaged over their evaluations, are within the allowance. When none
is, every design is a candidate and the run ends `INFEASIBLE`. A `cvar` objective
draws joint posterior samples over the nodes, scores the empirical tail average
of each draw, and subtracts `beta` times their spread, so the exploration bonus
sits on the risk measure.

The budget counts true evaluations like every other solver: the initial design,
one per acquisition step, and the `validation_samples` independent rows that
report the answer are all charged, so `max_evaluations` bounds the run exactly.
That parity is what makes a comparison against a deterministic twin at the same
cap a like-for-like one.

Two uncertainties, kept apart. The scatter of the true objective over the
validation rows is aleatoric — the problem's own, reported as `aleatoric_std`
with the risk estimate's interval; `expected_objective`, `worst_case_objective`
and `cvar_objective` carry all three views where the model gives a law or a set
to view them through. The width of the fitted posterior for the reported
statistic is epistemic — the model's, reported as `epistemic_std`, from the
corrected posterior covariance: the node-mean variance under `expectation`, the
spread of the posterior CVaR draws under `cvar`, the latent standard deviation
at the adversarial node under `worst_case`. Doubling the budget shrinks the
epistemic one and leaves the aleatoric one where the problem put it, and a run
never trusts the surrogate for a reported number: the statistics are validated
on rows the fit never steered toward.

Fits go through `fit_with_recovery` (E15C-04): the default `recovery_policy`
regularises a refused fit and records the event in `recovery_events`; `raise`
lets the refusal end the run as `Termination.ERROR`. Refusals of the wrapper
come back as results naming the gap: an objective scored by `mean_variance`,
`chance` or `dro_expectation`, an unbacked `worst_case` set, a law-less
`expectation` or `cvar`, any declared ambiguity set, or a constraint scored by
more than the average the solver takes of it.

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

## Solve with uncertainty in Optimize

In Mission Control, open **Advanced › Optimize** and click **Example: Two suppliers,
uncertain prices**. The **Uncertainty** node opens with the two prices, their ranges and the
criterion **Expectation**. Click **Confirm and solve**.

The workbench solves the problem twice. The deterministic plan uses the quoted prices and
buys 6 t spot and 4 t on contract. The robust plan reckons with the whole range and buys
2 t spot and 8 t on contract. Both plans are then priced on the same samples, where the
robust one has the lower mean cost and the lower 95% CVaR.

[![The Optimize workbench with the cost distributions and tail metrics of the two supplier plans](../assets/robust-studio-sourcing.png)](../assets/robust-studio-sourcing.png)

For a problem of your own:

1. Describe it, write it by hand, or open a file with **Load problem…**. A file may hold
   the problem alone or an uncertain IR 1.0 document.
2. Select **+ Add uncertainty** in the tree and click **Add uncertainty**. The problem needs
   at least one parameter.
3. Tick the uncertain parameters. Give each a law and its numbers, for example `lower` and
   `upper` for a uniform law, or `mean` and `sd` for a normal one.
4. Pick the criterion. **Level (alpha)** shows for CVaR and chance constraints, **Risk
   aversion** for Mean-variance.
5. Click **Confirm and solve**. While the form cannot run, the button is off and the form
   says why.

With an uncertainty the sequence has the stage **Solve (robust pair)** in place of the agent
solve, and a **Statistical audit** after **Verify**. The audit draws new samples and checks
the robust plan against its own uncertainty model. Its mark is what it found. For
Expectation, Mean-variance and CVaR it reads **not assessed**, because those solvers state no
claim that it could check. **Remove uncertainty** brings the ordinary sequence back.

The run appears under **RUNS** with its distributions, a nominal-versus-CVaR Pareto plot,
worst cases, sensitivity, verification, audit and replay. Each run has a folder of its own
in the project. **Export…** copies that folder. **Open run…** opens one again, with its
problem and its uncertainty ready to change, and grades it from its bytes.

Everything the UI offers is the same Python: `config.wrapped_document` folds a
UI spec into the IR 1.0 wrapper (and refuses what the IR would refuse),
`studio.run_experiment` writes an experiment directory (`robust.json` plus the
two sealed run folders and `validation.json`), `studio.replay_experiment`
re-solves both sides and compares them to the stored answers, and
`studio.export_experiment` / `import_experiment` / `import_sealed_run` move
experiments or bare sealed runs between machines, grading every import through
the same guard that wrote it. Tampering a sealed file flips its verdict, and a
run that did not converge, or whose design breaks a constraint no uncertain
parameter reaches, never reads passed.

`config.solver_choice` picks the robust solver from the registry: it asks
every solver that publishes an uncertainty capability whether it takes the
wrapper (its own `uncertainty_rejection`), strongest convergence claim first,
then the fewest uncertainty classes. Expectation and mean-variance go to
`orbitopt.saa`, CVaR and chance constraints to `orbitopt.risk`, worst case to
`robust-counterpart`, and DRO to `orbitopt.dro` over a first-moment set around
the laws' means. A problem no solver takes refuses with every solver's reason
before anything is written. A chance criterion bounds every constraint that
reads an uncertain parameter at reliability alpha (`epsilon = 1 - alpha`), and
refuses a problem with no such constraint.

The example is `src/orbitopt/data/robust/two-supplier-sourcing.json`, a wrapped IR 1.0
document. It buys at least 10 t from a spot supplier quoted at 3.0 per t whose price runs
from 2.5 to 4.5, and a contract supplier quoted at 3.2 whose price runs from 2.8 to 3.6.
**Expectation**, **Worst case**, **Mean-variance**, **CVaR** and **Distributionally robust**
all give the robust plan above. **Chance constraints** cannot run on it: its one constraint
reads no price. A run takes about a second. The solver budget is 200000 model evaluations,
and a sampling solver spends one per sample.

The [E16 qualification report](../benchmarks/e16_10_robust_qualification.md)
compares solver outcomes under nominal and shifted distributions using the
[independent statistical verifier](statistical-verification.md).
