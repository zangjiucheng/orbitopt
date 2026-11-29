# Design of experiments

An optimization campaign spends its budget on the points it starts with: a
surrogate fitted to a clumped design is wrong where it matters, and a space-filling
design wastes evaluations where nothing is learned. E15-02 covers that first
move — sampling strategies, the criteria they are judged on, and the budget that
pays for them. Planning a design is not the same as running one: a design is
*planned, charged, stored*, and only afterwards swept.

`orbitopt.science.design` plans designs, `orbitopt.science.sampling` draws the
points and scores them, and every design is a schema-checked artifact
(`scientific-design-1.0.json`). Like the rest of `orbitopt.science`, both are
standard library plus `jsonschema`.

## Samplers

Every sampler is `f(n, dims, seed) -> tuple[Point, ...]` in the unit cube
`[0, 1) ** dims`, so a design is portable across models with different ranges.
All five are deterministic for a given seed.

| Name | Rule | What it guarantees |
|---|---|---|
| `uniform` | Independent uniform draws. | Nothing — it is the baseline the others must beat. |
| `lhs` | Latin hypercube: one point per level of every one-dimensional grid. | Stratification in each input alone; no clustering in one dimension. |
| `stratified` | `k ** dims` strata with one point per stratum (Latin hypercube for the remainder). | Uniform coverage at a resolution the design size sets. |
| `sobol` | Sobol' low-discrepancy sequence, digitally shifted by the seed. | Anchored-net coverage: the first `2 ** m` points put exactly one point in every box of every one-dimensional `2 ** m` grid. |
| `adaptive` | Greedy max-min over a seeded Sobol' pool, starting at the pooled centre. | The largest minimum separation the pool allows for its point count. |

`SAMPLERS` and `SPACE_FILLING_SAMPLERS` name them; `validate_sampler` rejects
anything else before a design is drawn, so a typo fails rather than silently
planning a different experiment. Sobol' is tabulated to 8 dimensions and its
digits reach past the 2048-point cap (`MAX_POINTS`), which every sampler shares
because the discrepancy is quadratic in `n`.

## The two criteria

`space_filling_metrics` scores a design with `min_distance` (the closest pair —
larger is better, zero for two coincident points) and `discrepancy`, the anchored
L2 star discrepancy (smaller is better). The discrepancy is evaluated in closed
form; the tests re-derive it two ways: exact piecewise integration of the
defining integral, and a comparison against
`scipy.stats.qmc.discrepancy(..., method="L2-star")`, which agrees to about
`1e-15`. Sobol' is likewise cross-checked against `scipy.stats.qmc.Sobol` and
matches point for point for 1–8 dimensions.

Averaged over four seeds (`D*` = discrepancy; mean of seeds 1–4):

| Shape | Criterion | `uniform` | `lhs` | `stratified` | `sobol` | `adaptive` |
|---|---|---|---|---|---|---|
| 16 × 1 | min distance | 0.0016 | 0.0200 | 0.0200 | 0.0625 | 0.0625 |
| 16 × 1 | `D*` | 0.0888 | 0.0263 | 0.0263 | 0.0361 | 0.0354 |
| 32 × 3 | min distance | 0.0504 | 0.0842 | 0.1024 | 0.1036 | 0.3228 |
| 32 × 3 | `D*` | 0.0480 | 0.0311 | 0.0326 | 0.0315 | 0.0518 |
| 32 × 5 | min distance | 0.2178 | 0.2131 | 0.2428 | 0.3604 | 0.6466 |
| 32 × 5 | `D*` | 0.0332 | 0.0239 | 0.0271 | 0.0201 | 0.0362 |

Two things the numbers say plainly. A Latin hypercube controls the one-dimensional
projections, not the distance between points: its minimum separation beats random
in 1 and 3 dimensions and loses in 5. And the greedy max-min design buys its
separation at a discrepancy price — it is the right tool when the surrogate's error
is set by the largest empty gap, and the wrong one when volume coverage is.

## The budget comes first

A design is drawn against a `SamplingBudget`: a maximum number of evaluations and
what has already been spent. `plan_initial_design` calls `reserve` *before* it
calls the sampler, so a design that does not fit is refused with
`SamplingBudgetExceededError` and nothing is spent — no partial designs, no
sampling on credit. The budget is not mutated by asking.

`SamplingBudget.from_meter` takes any E14C-05 evaluation meter, which is the
coupling point: the same counter that refuses an evaluation inside the runtime
also sizes the initial design, and a design records the budget it was drawn
against. `evaluate_design` then charges the meter one evaluation per point, stops
with `EvaluationBudgetExceeded` when the allowance is reached, and leaves points
the contract itself refuses — an out-of-range input, a fidelity mismatch, a
disagreeing reference — uncharged and reported in `refused`.

## The design record

`plan_initial_design(case, sampler, n=..., seed=..., budget=...)` returns an
`InitialDesign`. Its `points` carry both the unit-cube coordinates and the
contract inputs they map to: each coordinate stretches over the field's declared
bounds, an `integer` field takes the nearest integer inside them, and the value is
recorded in the field's own unit and in SI, exactly as a run record would. The
domain check runs at design time, so a mapping bug fails the plan instead of
surfacing inside an evaluator.

```python
import orbitopt.science as sci
from orbitopt.agent.experiments import ArtifactStore

store = ArtifactStore("runs")
budget = sci.SamplingBudget(64)
design = sci.plan_initial_design("e15.heat-1d-steady", "sobol", seed=7, budget=budget)
design.metrics.min_distance, design.metrics.discrepancy      # 0.2237, 0.0173
stored = sci.store_design(design, store)                     # writes the artifact
sweep = sci.evaluate_design(stored, store)                   # 40 runs, 40 evaluations
```

`store_design` refuses a design that breaks its schema or names an unknown
sampler. Its `design_id` is the store's content address; `digest()` is the
canonical digest of the design's *content* with provenance removed, so two
campaigns that planned the same design agree on that number even when they
planned it a millisecond apart. `load_design` re-validates on the way back.

## Recorded designs

`benchmarks/bench_e15_02_initial_designs.py` plans, stores and sweeps one design
per E15-01 case and records the result under `benchmarks/results/e15/`, with the
four design artifacts in `designs/`. Re-run it with
`python benchmarks/bench_e15_02_initial_designs.py`; the recorded seed is 7.

| Case | Sampler | `n` | min distance | `D*` | Charged | Refused |
|---|---|---|---|---|---|---|
| `e15.heat-1d-steady` | `sobol` | 40 | 0.2237 | 0.0173 | 40 | 0 |
| `e15.poisson-unit-square` | `lhs` | 16 | 0.0183 | 0.0245 | 16 | 0 |
| `e15.quadrature-sine` | `stratified` | 24 | 0.0980 | 0.0423 | 24 | 0 |
| `e15.surrogate-hohmann-dv` | `adaptive` | 16 | 0.2490 | 0.0829 | 16 | 9 |

The surrogate case is the interesting one: its contract declares a fitted range
that the input box does not encode, so nine of the sixteen points are refused by
the contract and not charged — the budget records seven evaluations for a
sixteen-point design. E15-03 onward picks up from these designs.
