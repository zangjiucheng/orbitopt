# Uncertainty quantification

`orbitopt.science.uq` answers what happens to a case's output when its inputs
are not single numbers but distributions, and what the inputs are worth. It is
E15-07: Monte Carlo propagation (direct and surrogate-accelerated), a variance
split that keeps the model's own uncertainty separate from the inputs',
confidence intervals whose coverage is *measured* rather than asserted, and a
variance-decomposition sensitivity ranking (Sobol) that an independent design
and a closed-form table get to disagree with.

Every function speaks the [experiment contract](experiment-contract.md): an
`InputUncertainty` is bound to a model id, sampled rows are conformed to the
contract before evaluation (integral inputs rounded, out-of-domain rows
rejected), and every reported number names its unit, seed and cost.

## The input, not a point

An `InputUncertainty` pairs a case's declared inputs with a distribution each:
`uniform` on an interval, or a `truncated-normal` centred in the window — the
two kinds whose quantiles cannot leave the declared bounds. The helpers
`uniform_window` and `truncated_normal_window` build the whole spec from a
[surrogate design window](surrogates.md), so the region propagated is the region
a metamodel was taught, and `uncertainty_for_case` does it at the default
fraction. Truncated normals are refused on integral inputs: rounding a quantile
would silently change the distribution.

```python
import orbitopt.science as sci
from orbitopt.science.uq import uniform_window, propagate_direct

heat = sci.case("e15.heat-1d-steady")
unc = uniform_window(sci.design_window(heat))
est = propagate_direct(heat, unc, 4096, seed=4)
est.mean, est.standard_error, est.mean_ci          # what the output is
est.quantiles, est.variance_ci                     # how it spreads, and how sure that is
```

`propagate_direct` draws i.i.d. rows from the spec, evaluates the *model* at
each, and returns mean, variance (with a bootstrap interval), quantiles and the
95% interval for the mean. Same seed, same answer.

## Direct, or taught a metamodel

`propagate_surrogate` evaluates a fitted metamodel instead, over many more
samples for the cost of none. Its report splits the output variance by the law
of total variance:

- **parameter variance** — the spread of the metamodel's mean over the input
  distribution: what the inputs are worth;
- **surrogate variance** — the mean square of the metamodel's own predictive
  standard deviation: what the *model's ignorance* is worth.

The two are reported separately, never merged. A metamodel is a fitted object,
not an oracle, so when a direct reference is passed the acceleration is scored:
`bias_in_reference_standard_errors` says in the reference's own units how far
the cheap mean landed from the expensive one.

## Coverage that was measured

`measure_coverage` does not claim its intervals are right: it takes many small
samples (each too small to propagate directly), builds the interval each
sample supports, and counts how often the interval catches the reference mean.
`UQStudy` runs the whole report for one case — design, both propagations, both
coverage scorings, both sensitivity tables — and `uq_study(...).markdown()`
renders it, pinned by a content digest that ignores wall-clock.

## Sensitivity, cross-checked

`sobol_sensitivity` estimates first-order and total Sobol indices from a
Saltelli design: two i.i.d. blocks `A` and `B` of the input distribution (a
scrambled low-discrepancy sequence *looks* independent row-by-row and is not,
which biases the estimators — the design here is uniform for that reason), and
one hybrid matrix per input swapping that column between the blocks. Bootstrap
resampling of the design rows gives each index an interval.

The ranking is only accepted when something independent repeats it: the same
design run through the fitted metamodel (`sensitivity_surrogate`), whose
agreement with the model's own table is reported as a Spearman rank correlation
and a worst-case index gap. For the Ishigami case there is a third check no
implementation of this estimator can fake — the closed-form Sobol table
(`orbitopt.science.cases.ishigami.analytic_sobol`), derived by hand from the
function's ANOVA decomposition; the total index of `x3` (0.2437, the
`x1`-`x3` interaction alone) is the trap a hand-rolled estimator falls into.

## Running the evidence

The benchmark propagates every registered case and runs the Ishigami
cross-check at reference size — a million-sample Monte Carlo against the
analytic moments and a 16k-point Saltelli design whose bootstrap intervals must
contain the closed-form indices:

```
PYTHONPATH=src python benchmarks/bench_e15_07_uncertainty_quantification.py \
    -o docs/benchmarks/e15_07_uncertainty_quantification.json
```

The current run, with per-case propagation tables and the measured coverage, is
in [docs/benchmarks/e15_07_uncertainty_quantification.md](../benchmarks/e15_07_uncertainty_quantification.md).

## What this does not claim

The truncated normal is truncated *at the bounds*, so a case whose declared
bounds are loose carries tails a Gaussian prior would not; the coverage is
measured against a Monte Carlo reference, so it inherits that reference's noise
(reported as a standard error, not hidden); a Sobol index ranks inputs over the
declared window only — a different window is a different experiment; and the
surrogate variance is only as honest as the metamodel's uncertainty estimate
that feeds it, which is why it is reported beside a measured bias and not on
its own.
