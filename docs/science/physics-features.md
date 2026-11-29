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
| `PhysicsFeature` | One engineered column: `apply(inputs_si)`, plus `kind`, `expression`, `dimension`, `rationale`, `provenance`. |
| `ResponseTransform` | What the model is fitted to, as a per-row `scale`/`offset` of the contract's output. `mode="ratio"` or `"difference"`. |
| `PhysicsFeatureSet` | The features, the response transform and the constraints registered for one contract output, with the window fraction they were derived over. |
| `feature_set`, `list_feature_sets`, `register_feature_set`, `FEATURE_SETS` | The registry, keyed by model id; `UnknownFeatureSetError` names what exists. |
| `featurize`, `feature_window` | The same rows in feature coordinates, and the box those columns live in. |
| `PhysicalConstraint`, `ConstraintProbe`, `ConstraintCheck` | A claim, the pair of design points it is asked at, and the verdict on one fitted model. |
| `check_constraint`, `check_constraints` | Run constraints against a `predict(rows_si) -> Prediction`. |
| `feature_study`, `FeatureStudy` | The paired comparison described below. |

Features are fitted on normalized design coordinates like any other input, and
`featurize` changes nothing else: same rows, same master indices, same
evaluation count and wall clock. That is what makes the comparison below a
comparison at the same sample size.

## What is registered

Four sets, one per E15-01 case, deliberately four different kinds of argument.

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

`aggregate()` pools those differences across models and seeds and reports a
two-sided Wilcoxon signed-rank p-value, plus violation counts per arm.
`verdict` reads the median and the p-value together: a small median behind an
unremarkable p-value is not a finding. A model that cannot be fitted on one arm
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

Read the two p-values as the two powers of the same question: the per-fold test is
the conservative one (75 pairs), the per-point one the sensitive one (450 pairs).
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
  `node_value`) its error is stated in the registration's provenance.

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
```
