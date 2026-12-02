# Physics-informed features

A surrogate is fitted on a choice of coordinates, and the contract's raw inputs
are only one of them. `orbitopt.science.physics_features` records a better choice
per case — a dimensionless group, a conserved balance, a symmetry, a known
asymptotic limit — together with the physical statement any model of that case
must not contradict, and then measures the two coordinate systems against each
other on the same rows. Every feature carries the argument for it and where that
argument came from, because a report table of engineered columns is meaningless
without them.

The package needs `numpy` and `scipy` (the `orbitopt[solvers]` extra) and is
re-exported lazily from `orbitopt.science`.

## The interface

| Object | Role |
|---|---|
| `PhysicsFeature` | One engineered column: `apply(inputs_si)`, plus `kind`, `expression`, `dimension`, `rationale`, `provenance`, and the `target_knowledge` it declares about its own leakage. |
| `ResponseTransform` | What the model is fitted to, as a per-row `scale`/`offset` of the contract's output. `mode="ratio"` or `"difference"`. |
| `PhysicsFeatureSet` | The features, the response transform and the constraints registered for one contract output, with the window fraction they were derived over. |
| `feature_set`, `list_feature_sets`, `register_feature_set`, `FEATURE_SETS` | The registry, keyed by model id; `UnknownFeatureSetError` names what exists. |
| `featurize`, `feature_window` | The same rows in feature coordinates, and the box those columns live in. |
| `PhysicalConstraint`, `ConstraintProbe`, `ConstraintCheck` | A claim, the pair of design points it is asked at, and the verdict on one fitted model. |
| `check_constraint`, `check_constraints` | Run constraints against a `predict(rows_si) -> Prediction`. |
| `feature_study`, `FeatureStudy` | The paired comparison described below. |
| `PhysicsFeature.target_knowledge` | Declared leakage level: `"none"`, `"affine-encoding"` or `"analytical-target"`. |
| `audit_feature_set`, `generalization_feature_set`, `affine_residual_relative` | The E15C-06 leakage gate: declared levels checked against a mechanical affine-residual measurement. |
| `extrapolation_study`, `GeneralizationStudy` | Fit inside the registered window, score across regimes that leave it — for leakage-free sets only. |
| `grouped_paired_test`, `GroupedPaired`, `holm_adjust` (in `orbitopt.science.stats`) | Grouped hypothesis tests whose unit of independence is the paired run, not its folds and points. |

Features are fitted on normalized design coordinates like any other input, and
`featurize` changes nothing else: same rows, same master indices, same
evaluation count and wall clock. That is what makes the comparison below a
comparison at the same sample size.

## What is registered

Five sets — one per E15-01 case, plus the E15C-06 fin — deliberately five
different kinds of argument.

=== e15.heat-1d-steady · `flux_left` (W/m²) =====================

| Feature | Kind | Expression | The argument |
|---|---|---|---|
| `conduction_flux` | conservation | `k * (T0 - T1) / L` | the conductive term of the steady one-dimensional balance |
| `generation_flux` | conservation | `q * L` | the heat generated per unit wall area, which the balance sends out through the two faces |

The contract's exact answer is `conduction_flux − generation_flux / 2`, so the
response is exactly linear in these two columns while it is not linear in the
five raw inputs — which is why this set is registered against `flux_left` rather
than the contract's first output `T_mid`. Constraints: `wall-balance` (the flux at
a design and at the same design with `T0`/`T1` interchanged sum to `-q·L`) and
`flux-falls-with-generation` (`d flux_left/dq = -L/2`, so a 5 % step in `q` must
move the flux down by at least 9.38 W/m² here).

=== e15.quadrature-sine · `integral` (dimensionless) ==============

| Feature | Kind | Expression | The argument |
|---|---|---|---|
| `exact_integral` | asymptotics | `cos(a) - cos(b)` | the `n → ∞` limit the panel count is converging to |
| `maclaurin_correction` | asymptotics | `(cos(a) - cos(b)) * (b - a)^2 / n^2` | Euler–Maclaurin's leading error term, which is what is left over |

Two columns carry the whole response to first order, so the fitted surface is
nearly a plane. Constraints: `sine-amplitude-bound`, `integral-grows-with-upper-limit`
(restricted to `b <= pi`, where the integrand is still positive — the window straddles
`pi`, and a constraint that ignored that would report false violations) and
`converges-to-exact-integral`, which steps `n` by 16 and asks the prediction to move
towards the closed form.

=== e15.poisson-unit-square · `u_center` (dimensionless) ===========

| Feature | Kind | Expression | The argument |
|---|---|---|---|
| `node_value` | symmetry | `1` if `n` odd, else `cos(pi / (2*(n+1)))^2` | the exact centre value of the discrete solution, which is 1 whenever a node sits on the centre line |
| `h_squared` | asymptotics | `(1 / (n + 1))^2` | the discretisation error is `O(h²)`, and measured here it is `0.82·h²` |

The raw response is a sawtooth in `n`: no polynomial of the raw input is honest
about it, while these two columns make it a straight line with a small residual.
Constraints: `discrete-maximum-principle` (`0 < u_center <= 1.002`) and
`converges-to-one`, which steps `n` by two because one node changes which node is
sampled and that, not the discretisation, dominates the difference.

=== e15.surrogate-hohmann-dv · `dv_total` (km/s) ===================

| Feature | Kind | Expression | The argument |
|---|---|---|---|
| `log_ratio` | dimensionless-group | `log10(r2 / r1)` | two radii and a gravitational parameter carry no other length, so the transfer depends on the ratio alone |

The response transform `dv_over_circular_speed` divides `dv_total` by
`sqrt(mu / r1)`, in the output's own unit, which strips the problem's only
remaining velocity scale; the dimensionless answer is invariant to a 10 % uniform
scaling of both radii to 4.3e-16 on the contract's own fidelity. Constraints:
`self-similar-scaling` (`f^-1/2`) and `dv-grows-with-target-radius`, whose domain
stops at `r2 = 11.5·r1` because the Hohmann cost peaks near a ratio of 11.94 and a
monotonicity claim past the peak would be false.

=== e15.fin-radiative · `tip_temperature` (dimensionless) ==============

| Feature | Kind | Expression | The argument |
|---|---|---|---|
| `effective_m` | scaling | `sqrt(M² (1 + R))` | the fin wavenumber with the loss law frozen at the base temperature |
| `radiation_share` | dimensionless-group | `R / (1 + R)` | the share of the base-temperature loss carried by the radiation term |
| `film_m` | scaling | `sqrt(M² (1 + 0.5 R) / (1 + 0.5 β))` | the same wavenumber linearised at the film temperature — the gap to `effective_m` is the nonlinearity |

This is the case for which **no closed form exists**: a conductivity- and
radiation-coupled fin solved by a conservative finite-volume scheme, with an
independent shooting-DOP853 reference at the canonical point. Its features are
declared `target_knowledge="none"` because there is no target to encode, and the
mechanical audit below measures rather than trusts that. Constraints: the discrete
maximum principle (`0 < tip ≤ 1`) and `tip-falls-with-fin-parameter`.

## Knowing what a feature knows

Every feature declares a `target_knowledge` level: `"analytical-target"` when the
expression *is* the closed form (the quadrature's `exact_integral`, the Poisson's
`node_value`, the heat phase curve), `"affine-encoding"` when it is still physical
but the response is exactly linear in it (the heat flux balances), `"none"`
otherwise. A set's level is the worst among its features, and a generalization
evaluation refuses any set that declares more than `"none"`.

The declaration is checked, not trusted: `audit_feature_set` fits a least-squares
affine map from a set's design matrix to its fitted target and reports the residual
as a share of the target's spread. If the columns encode the answer, the residual is
near zero. Measured on 96 designs per set (the E15C-06 audit table): heat-1d-phase
2.6e-14, heat-1d-steady 5.6e-14, quadrature 1.5e-8, Poisson 2.4e-4 — all refused
under a ceiling of 0.02 — against Hohmann 0.122 and the fin 0.080, admitted. A set
that *declares* `"none"` but affines to its target is caught by the same gate (there
is a test for exactly that fixture). `generalization_feature_set` returns a set only
when the gate admits it; `extrapolation_study` refuses anything else before fitting
a single model.

## How a constraint is asked of a model

Each constraint builds its own probes from the raw design rows (`mirror`, a
column step, a scaling, a grid refinement), asks `predict` for the rows it needs,
and returns a residual in the output's unit plus a tolerance
(`tolerance_absolute + tolerance_relative × the constraint's own yardstick`).
A monotonicity probe records which way its column moved, because the same signed
difference satisfies a step up and violates its mirror.

A violation is then split two ways, and the split is the point:

* **violations** — probes whose residual exceeded the tolerance;
* **unexplained** — those the model's own 95 % interval did not span.

A model that says it is unsure where the physics is broken is a different failure
from one that asserts it, and a report that counts only the first cannot tell them
apart. The registered constraints are claims about the case, not devices to
punish surrogates: `test_the_simulator_itself_breaks_none_of_the_registered_constraints`
runs the case's own simulator through the same checks and requires zero violations.

## The paired comparison

`feature_study(experiment, ...)` reads the window fraction from the registration
rather than taking it as an argument — a feature argued over a 25 % box around the
canonical point is not argued somewhere else — and then, per seed:

1. samples `n` points in the raw window and splits them once (75/25 by default);
2. fits both arms on the same training rows, the raw arm in the contract's inputs
   and the physics arm in the registered columns, with the fitted target inverted
   back to the contract's declared unit before anything is scored;
3. cross-validates both inside the same fold blocks, scores both on the same
   untouched test rows, and asks every constraint of both;
4. records the per-fold RMSE differences and the per-point out-of-fold
   absolute-error differences, always `physics − raw`, so a negative median
   favours the physics arm.

`aggregate()` pools those differences across models and seeds and reports violation
counts per arm plus two sets of tests. Since schema 1.1 the **headline** is grouped:
`fold_delta_grouped` and `pointwise_delta_grouped` take the mean difference per
*prior run* (one model, one seed — the unit of independence, stated verbatim in the
artifact as `unit_of_independence`) and test that with a two-sided sign-flip
permutation with a bootstrap interval over runs, because the folds and points inside
one run share a single fit and are not independent observations. The pooled Wilcoxon
is kept beside it, unchanged, as the descriptive and continuity statistic; its
report line now says so. A model that cannot be fitted on one arm
keeps its row with the reason, because failing in raw coordinates while succeeding
in feature coordinates is itself an answer.

## What it bought

From [`docs/benchmarks/e15_04_physics_features.md`](../benchmarks/e15_04_physics_features.md)
([JSON](../benchmarks/e15_04_physics_features.json)): 40 points per case per seed,
3 seeds, 5 folds, the default five-model roster, both arms on the same rows.

| Case | median CV RMSE Δ | Wilcoxon p | median \|err\| Δ (450 pts) | p | probes / arm | violations raw → physics | unexplained raw → physics |
|---|---|---|---|---|---|---|---|
| heat | −57.94 W/m² | 5.3e-14 | −38.18 | 4.7e-75 | 670 | 145 → 4 | 29 → 0 |
| quadrature | −0.1064 | 5.3e-14 | −0.0475 | 5.5e-75 | 925 | 133 → 0 | 0 → 0 |
| Poisson | −8.73e-4 | 2.7e-11 | −5.93e-4 | 5.3e-34 | 830 | 43 → 0 | 0 → 0 |
| Hohmann | −5.23e-4 km/s | 0.168 | −1.26e-4 | 1.9e-4 | 820 | 9 → 0 | 0 → 0 |

Read the two Wilcoxon p-values as the two powers of the same question: the per-fold
test is the conservative one (75 pairs), the per-point one the sensitive one (450
pairs) — but they pool correlated observations, so the grouped tests are the
defensible headline. Grouped (15 runs each): heat −72.7 W/m² [−83.0, −62.6], p =
1.0e-4 (the permutation floor at B = 20000); quadrature −0.115 [−0.155, −0.075],
p = 1.0e-4; Poisson −8.8e-4 [−1.2e-3, −5.8e-4], p = 6.0e-4 — all reject, all favour
the physics arm; Hohmann +0.009 [−0.001, 0.019], p = 0.247 — no difference at this
sample size, and the honest read (the per-fold pooled test also fails to reject) is
that the feature changed the error without winning.
On three cases both reject and the physics arm is better at every fold of every
model on heat and quadrature (15 of 15 model-seeds each), and on Poisson 12 of 15
improved with none worse. On Hohmann the per-fold test does
not reject: the raw inputs there are two radii that a degree-5 polynomial in
`log10(r2/r1)` already fits well, so the honest statement is that the feature
changed the error by −5.2e-4 km/s median and 12 of 15 model-seeds improved, not that
it won.

The constraint columns say the other half. The raw arm breaks the registered
physics; the feature arm does not, and where it still does — 4 heat probes, all of
them the `wall-balance` claim at one design near the window's edge, worst residual
31 W/m² on a rough Matérn kernel — the model's own interval covered every one. The
raw arm's 29 unexplained heat violations are the failure mode this task is about:
confident predictions that contradict the balance.

## Generalization and extrapolation (E15C-06)

`extrapolation_study(experiment, ...)` answers the question cross-validation inside
the derivation window cannot: fit inside the registered window, then score on regimes
that leave it — the training window itself (interpolation baseline), the full declared
box, and one shifted window per input touching that input's declared bound. Both arms
see the same rows; error is in the contract's unit, and both arms' predictions are
asked the registered constraints *on the regime rows*, where an extrapolating model
fails first. The unit of independence here is one regime scored by one model.

From [`docs/benchmarks/e15c_06_generalization.md`](../benchmarks/e15c_06_generalization.md)
([JSON](../benchmarks/e15c_06_generalization.json)), default roster, 64 training
designs, 48 per regime, 2 seeds:

| regime (mean over models and seeds, probes summed over seeds) | raw RMSE | physics RMSE | phys/raw | raw violations | physics violations |
|---|---|---|---|---|---|
| fin, train window | 0.0033 | 0.0033 | 1.00 | 0/960 | 0/960 |
| fin, full box | 3.53 | 1.41 | 0.40 | 442/960 | 388/960 |
| fin, one-axis shifts (6) | 0.0048–0.060 | 0.0042–0.043 | 0.43–1.75 | 0–74/960 | 0–6/960 |
| Hohmann, train window | 0.0065 | 0.017 | 2.56 | 9/885 | 0/885 |
| Hohmann, scorable shifts (2) | 0.037–0.078 | 0.033–0.034 | 0.44–0.88 | 201–343 | 0–11 |

Three readings. The fin set ties the raw arm in distribution (ratio 1.00 — a
bijection of the three raw inputs cannot beat the columns by much, and the point of
the feature set there is the constraints, not the interpolation) and is **two and a
half times better out of the box**, with a quarter of the bound violations there.
The Hohmann physics arm turns the raw arm's 201–343 extrapolation violations into
0–11 at matching error, and its in-window cost (a worse RMSE against the raw arm's
0.0065, both tiny) is visible rather than hidden. And the study records when the
*case* refuses a regime — the Hohmann surrogate is fitted for r2/r1 ∈ [2, 20]
inside a box that admits ratio 37 — as `failure`, never as a pass.

## Limits

* A feature set is argued over the window fraction it registers. `feature_window`
  derives the fitted bounds from a grid over that box, so widening the design
  invalidates the feature rather than silently widening it, and `feature_study`
  refuses a window derived at another fraction.
* Constraints are asked at probes the window allows; a probe that leaves the box or
  the constraint's declared domain is skipped, not counted as satisfied, and a
  constraint with no probe anywhere says so.
* Relative tolerances on asymptotic constraints are a fraction of how far the
  answer still has to travel, so `converges-to-exact-integral` also carries an
  absolute floor of 0.005: once a model is within 5e-4 of the closed form there is
  no direction of improvement left to detect, and flagging it would be reporting
  the tolerance rather than the physics. The raw arm's worst residual on the same
  probe is 0.12, so the floor costs the check nothing it is for.
* Feature values are exact closed forms; nothing here is fitted to the data it is
  scored on. Where the closed form is an approximation (`maclaurin_correction`,
  `node_value`) its error is stated in the registration's provenance — and where the
  target itself has no closed form (the fin), neither can the features, which is what
  makes that set the generalization benchmark.
* Pooled Wilcoxon p-values from before schema 1.1 count folds and points of one fit
  as independent; they remain in the artifact for continuity, and every reading of
  them should be paired with the grouped test beside it.
* The grouped permutation floor is 1/(B+1) with B = 20000 replicates: a perfect
  signal reports p ≈ 1.0e-4, not zero.

## From Python

```python
import orbitopt.science as sci
from orbitopt.science import feature_study

study = feature_study(sci.case("e15.quadrature-sine"), n=40, folds=5, seeds=(0, 1))
study.aggregate()["fold_delta"]["median"]        # physics - raw, in the output's unit
study.aggregate()["constraint_violations"]       # {'raw': ..., 'physics': ...}
print(study.markdown())                          # the physics, then the tables
```

Reproduce the report:

```
PYTHONPATH=src python benchmarks/bench_e15_04_physics_features.py \
    -o docs/benchmarks/e15_04_physics_features.json
PYTHONPATH=src python benchmarks/bench_e15c_06_generalization.py \
    -o docs/benchmarks/e15c_06_generalization.json
```

## End-to-end cost and out-of-distribution generalisation (E15C-11)

Everything above so far ran on cases whose truth is cheap. The E15C-11 benchmark
([report](../benchmarks/e15c_11_surrogate_cost_generalization.md),
JSON `benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json`) moves to
`e15c.panel-nonlinear` — patterned non-linear conduction on the unit square, where
the truth exists only as a Newton-converged FVM solve on a three-mesh ladder and the
leakage gate is the mechanical one: affine residual 0.0331 against the 0.02 floor,
so the physics arm carries no closed form by construction. Three arms (a fixed
DOE, single-fidelity GP-BO, multi-fidelity co-kriging BO) run on budgets billed in
fine-rung milliseconds, and every cell reports its cost split.

| arm @ 16/32 fine equivalents | median regret (K) | hit ≤ 0.5 K | sim s | fit s | decision s |
|---|---|---|---|---|---|
| fixed DOE @ 16 | +0.748 | 1/4 | 2.7 | 0.0 | 0.0 |
| fixed DOE @ 32 | +0.504 | 2/4 | 5.6 | 0.0 | 0.0 |
| single-fidelity BO @ 16 | +0.107 | 4/4 | 3.2 | 0.6 | 0.0 |
| single-fidelity BO @ 32 | +0.059 | 4/4 | 6.3 | 1.7 | 0.1 |
| multi-fidelity BO @ 16 | +0.171 | 4/4 | 3.2 | 10.2 | 0.4 |
| multi-fidelity BO @ 32 | +0.141 | 4/4 | 4.8 | 18.3 | 0.8 |

What the split says: counting high-fidelity evaluations would hide the dominant
line. The multi-fidelity campaign spends three to six times as much wall time
refitting the co-kriging chain as simulating, and its fit bill grows with the
budget; the single-fidelity GP pays only about a quarter of its simulation cost in
fitting, and wins the regret column at both budgets. The grouped paired tests
(Holm over the six-comparison family) do not separate the arms at four seeds per
cell. The regret baseline rebases to the best fine-rung observation anywhere in the
run — both BO arms beat the 192-row LHS plus pattern search, which moves the
optimum from 13.445 K to 13.273 K.

Out of distribution the result is mixed. Across three extrapolation studies
(three seeds, 64 training designs, nine extrapolation regimes plus the in-window
baseline, 48 scored designs each, 21,600 constraint probes per arm) the physics
arm cuts pooled violations from 397 to 351. Over the 27 extrapolation groups it
lowers regime RMSE by a grouped mean of −0.20 K (p 0.023, the one significant
test in the run), but it is better in only 13 groups and worse in 14. The mean
is carried by the large-error regimes: the A shifts (physics/raw RMSE 0.50 to
0.81) and the full box (0.81 to 1.00). Physics is worse on both B shifts in every
seed (RMSE ×1.5 to ×3.5) and on most gamma shifts. Its violations drop most on
the stiffening shifts (28→6, 36→25, 14→6) and rise on the low-A shift (31→77,
32→37, 27→61).

Reproduce it (the sections split so a host with a CPU-time rlimit can still
finish):

```
PYTHONPATH=src python benchmarks/bench_e15c_11_surrogate_cost_generalization.py \
    -o benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json --part campaign
PYTHONPATH=src python benchmarks/bench_e15c_11_surrogate_cost_generalization.py \
    -o benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json --part generalization
PYTHONPATH=src python benchmarks/bench_e15c_11_surrogate_cost_generalization.py \
    -o benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json --part assemble
```
