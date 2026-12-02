# Surrogate models

A metamodel stands in for a simulator while something searches: a Bayesian
optimiser (E15-05) needs one that tells it where it is unsure, a
multi-fidelity scheme (E15-06) needs one whose error it can price, and an
uncertainty study (E15-07) needs one whose stated uncertainty it can believe.
`orbitopt.science.surrogates` is the registry those tasks share: one fitting
and prediction interface, one scoring path for every model, and one report that
states each model's error and calibration on the same rows.

The package needs `numpy` and `scipy` (the `orbitopt[solvers]` extra). The
contract layer above it stays standard-library only; the names are re-exported
lazily, so `from orbitopt.science import surrogate_study` works and imports
`scipy` only when first touched.

## The interface

| Object | Role |
|---|---|
| `Surrogate` | Hyperparameters in, `fit(dataset)` out. Frozen dataclasses; `label` renders the model with the hyperparameters it was given. |
| `FittedSurrogate` | `predict(design)` and `predict_si(inputs_si)`, plus `hyperparameters()` — what the fit actually used, after fitting. |
| `Prediction` | `mean`, `std` (predictive) and, where the model distinguishes them, `latent_std` (response surface alone). `interval(level)` needs `std`. |
| `SURROGATES`, `surrogate(name, **hyper)`, `register_surrogate` | The registry, keyed by name: `surrogate("gp", kernel="matern32")`. |
| `regression_metrics`, `calibrate`, `cross_validate` | The scoring every model shares, in `base.py`. |

A model with no honest uncertainty claim sets `std=None`. Calibration then
reports *not measured* rather than inventing a width: a coverage column is only
worth reading when the intervals came from the model.

Cross-validation lives in `base.py` rather than on each model, so that no model
can quietly choose easier folds. Every model in a study is fitted on the same
rows, scored on the same held-out rows, and reported in the order it was passed.

## Where the data comes from

A surrogate means something only over the region it was taught, so the region is
data: `design_window(case, fraction)` builds a box around the contract's own
canonical inputs — half-width `fraction × |canonical|`, or `fraction` of the
declared range where the canonical value is zero, clamped to the declared
bounds. `sample_design` spends real evaluations of the registered case inside
that box (one `evaluate` per point, seeded Latin hypercube, wall clock and
compute measure recorded exactly as a run record does), and integer inputs are
rounded in their declared unit before the case is asked for anything, so no row
ever requests 47.3 panels.

```python
import orbitopt.science as sci
from orbitopt.science import cross_validate, design_window, sample_design, surrogate

window = design_window(sci.case("e15.heat-1d-steady"), 0.25)   # L in [0.75, 1.25] m, and so on
data = sample_design(sci.case("e15.heat-1d-steady"), window, n=40, seed=1)
scored = cross_validate(surrogate("gp"), data, folds=5)
scored.pooled.r2, scored.oof.coverage(0.95)
```

Fitting happens in normalised coordinates `[0,1]^d`, so a length scale or a
polynomial coefficient means the same thing for `q` in W/m³ as for `L` in m; the
public boundary is SI in both directions.

## Two separations, both recorded

`split_dataset` cuts the master sample into a training pool and a test set and
keeps each row's *master index*, so the report can state the separation and a
reviewer can check it: cross-validation happens inside the training pool only,
and the test set is used for nothing else — not for the fit, not for choosing
the model. Both are out-of-sample; only the test set was never touched.

One honest wrinkle the study counts: distinct rows can carry the same design
point, because an integer input sampled onto few levels repeats itself. The
indices stay disjoint and the split stays a split, but a test row that repeats
a trained point is not independent evidence. `SurrogateStudy.design_duplicates`
reports how many, and the report says so above the table — on the Poisson case,
whose only input is an integer grid size, all ten test rows repeated one and its
test columns say nothing.

## Calibration

`calibrate` scores a model's own normal intervals against held-out truth:
empirical coverage at each nominal level (68% and 95% by default), the mean and
standard deviation of the standardized residuals `(truth − mean) / std`, and the
mean interval width at the highest level. Coverage alone can be flattered by a
biased model with absurdly wide intervals; `z_std` near 1 with `z_mean` near 0 is
the reading that matters, and the width is what that coverage cost.

The study also lists what each model fitted, and flags the readings that need
care rather than hiding them: a length scale pinned to a bound (the model reads
that input as nearly linear, or rougher than the design resolves), a polynomial
with as many degrees of freedom as the folds have rows (its intervals are
optimistic because the fit interpolates), a lasso that kept no term.

## The models

| Name | What it is | Uncertainty |
|---|---|---|
| `gp` | A Gaussian process, `kernel="rbf"` or `"matern32"`, with `length_scale`, `signal_std` and `noise_std` fitted by L-BFGS-B maximisation of the marginal likelihood from random restarts; pass a number to pin it. Zero-mean on the centred, scaled target, so the trend is carried by the constant Kriging mean plus the covariance. | Predictive `std` and `latent_std` from the posterior; jitter is escalated until the Cholesky succeeds. |
| `poly-ols` | Least squares on the full total-degree monomial basis. | `s²(1 + leverage)`: a training point scores better than a held-out one, and the model says by how much. |
| `poly-ridge` | The same basis with an `L2` penalty; `dof` is the effective count, `trace((ZᵀZ/n + λI)⁻¹)`. | As above, with the shrunk residual scale. |
| `poly-lasso` | The same basis with an `L1` penalty, fitted by coordinate descent on the Gram matrix; `n_active` and `active_terms` record what survived. | As above; a lasso that keeps nothing reports the mean and says so. |

`default_models()` is the roster a study runs by default: `gp(rbf)`,
`gp(matern32)`, `poly-ols(degree=2)`, `poly-ridge(degree=3)`,
`poly-lasso(degree=3)`. Nothing is fixed in code — a new model is a frozen
dataclass with a `surrogate_name` and the `Surrogate` protocol, and
`@register_surrogate` puts it in the registry:

```python
from dataclasses import dataclass
from typing import ClassVar
from orbitopt.science.surrogates import Prediction, register_surrogate

@register_surrogate
@dataclass(frozen=True)
class MedianOfNearest:
    surrogate_name: ClassVar[str] = "median-knn"
    k: int = 5

    @property
    def label(self) -> str:
        return f"median-knn(k={self.k})"

    def fit(self, dataset):
        return _NearestFit(dataset, self.k)     # any FittedSurrogate
```

## When a GP fit refuses

`GaussianProcess.fit` raises `SurrogateFitError` when no restart reaches a finite
marginal likelihood. On a tightly clustered design the RBF likelihood has no
interior optimum to find, and a fit that quietly returned a flat model would be
worse than one that says it failed. `surrogates.recovery` is what the campaign
loops do with that failure. `fit_with_recovery(dataset, restarts=…, seed=…,
policy=…)` returns the plain GP fit, unchanged, whenever it succeeds — a healthy
campaign is not perturbed by the layer existing — and on refusal either
propagates the error (`RECOVERY_RAISE`) or substitutes `regularized_gp`
(`RECOVERY_FALLBACK`, the campaign default): a GP with every hyperparameter
pinned from the data — length scale from the design's own pairwise spread, unit
signal std on the standardized target, a 5% noise floor — and nothing searched,
which is why it cannot fail the way a fitted one can. Either way it returns the
fit plus a `SurrogateFitEvent` naming the stage, the requested restarts, the
design's conditioning, and what was substituted.

The fallback is deliberately dull and deliberately uncertain: away from the
fitted points its predictive std exceeds the spread of the data it was given, so
an acquisition keeps paying for a real observation there instead of trusting a
surface it never fitted. The event is what makes the substitution auditable
afterwards. An arm that finished on borrowed predictions is a different result
from one that fitted as asked, which is why `AutonomousCampaign.surrogate_events`
rides along into the campaign record and why the E15-10 report prints a
per-arm recovery count beside its completion rate.

## The study report

`surrogate_study(case)` runs the roster end to end and returns a `SurrogateStudy`
that serialises (`to_dict`, `json`, `digest`) and renders (`markdown`). It is a
document, deliberately not a schema-validated artefact: `schemaVersion` and
`format` travel with it, and `digest` is a canonical digest over its numbers, so
a report can be pinned by content.

Alongside accuracy and calibration, every model gets a reference comparison at
the contract's canonical inputs. The simulator's own gap to its reference is
reported first, because a metamodel cannot be judged against a target the model
itself misses — on the heat case the 65-node scheme matches the closed form to
3.1e-12 K, so the surrogate's 8.8e-3 K gap is entirely its own (0.0026% of the
answer, and outside the contract's code-verification tolerance of 4.4e-6 K,
which is a code check and not a metamodel budget). Relative error is reported
next to the absolute one, since a tolerance is meaningless without scale.

The numbers for all four E15-01 cases, on the default roster with 40 design
points each, are committed as
[`docs/benchmarks/e15_03_surrogate_registry.json`](../benchmarks/e15_03_surrogate_registry.json)
with the same report as
[markdown](../benchmarks/e15_03_surrogate_registry.md):

```
PYTHONPATH=src python benchmarks/bench_e15_03_surrogate_registry.py --n 40
```

On that run the heat case was reproduced to `R² = 0.9999` by the RBF process, and
its test-set coverage came out at 90% against a nominal 95% with `z_std = 0.96` —
an interval about the right size. The same
window made the Matern process over-dispersed (`z_std = 0.46`, mean width 11 K
against a 1.8 K test RMSE), which is the failure mode calibration is there to
expose rather than a bug to chase.

## Science studies in the Optimize workbench

**Library → Science studies** in the Optimize workbench shows the same report to a reader who
is not at a terminal: the four E15-01 cases in a picker, their scorecard and
reference comparison rendered verbatim from
`docs/benchmarks/e15_03_surrogate_registry.json`, and a Replay button that
re-runs the selected study with its recorded parameters and seed and compares
every reproduced number against the record — measured times excepted, because
those are what a replay cannot repeat. The badge reads *reproduced record* or
*record differs* and the digest line shows both hashes and what lies between
them, with every differing value in its tooltip, so "the display matches the
experiment record" is something the page demonstrates rather than asserts.

Two digests can differ by build noise alone. A replayed number within 1e-8
relative of the record's (`REPLAY_RTOL` in `orbitopt.viz.optimize.science`) is
the record's own value computed on another numpy/BLAS build. Replaying the
committed record on macOS arm64 (numpy 2.5.4) and in the locked CI env
(linux-64, numpy 1.26.4, OpenBLAS) moved every deterministic number, meaning
the simulator's evaluations and the three polynomial fits, by at most 6.3e-11.
When that is all that differs, the badge still reads *reproduced record* and
the line says the digests differ only by build noise. Anything beyond the
tolerance is a real difference, grouped by model. On both of those builds the
real differences sit in the two Gaussian processes. Their marginal-likelihood
optimiser lands on a different optimum from the same data (for
`e15.poisson-unit-square`'s RBF kernel, log marginal likelihood 80.8 in the
record against 105.5 on the Mac), so their scores, coverages and reference
values move by up to tens of percent. A coverage that moves is shown in whole
points, such as 1 of 30.

The plot keeps the record's two separations visible. Real evaluations are
drawn in blue — filled dots for the training design, hollow for the held-out
test rows, solid line for the simulator's own truth curve over the swept
input — and the surrogate prediction is a dashed green line with its own
shaded 95% interval, so a model's opinion can never be misread as a
measurement. The amber panel below plots expected improvement over the same
slice: what the fitted model would ask next, not an observation. (The active
learning loop that would act on it remains E15-05's job; the tab shows the
acquisition, it does not run one.)

## Limits, stated

* The Gaussian process is dense: `O(n³)` in Cholesky and `O(n²)` in memory. A
  few hundred design points is the working range; a campaign that wants more
  needs an inducing-point variant, which is not in this registry.
* The marginal likelihood of a noiseless deterministic simulator is flat in the
  noise term, so `noise_std` sits at its lower bound and the predictive interval
  is the response surface's own. The study says this in its notes.
* Fitting a length scale near its bound makes the GP behave like a linear model
  over the window; that is a property of the data, and the report flags it.
* No anisotropic mean function, no derivative observations, no batched
  multi-output model, no active learning loop — acquisition is E15-05's job.
* Polynomial degrees are total degree, and the basis grows combinatorially: 55
  terms at degree 3 in five inputs, so the penalties are not optional in practice
  and the study reports the effective degrees of freedom, not the term count.
