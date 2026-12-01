# E15C-05 acquisition ablation: why better prediction did not buy faster optimisation

E15-10 left a gap its own account cannot explain: at 30 real evaluations on `e15.heat-1d-phase`, Pure BO reached 0.449 K mean regret and hit the 0.5 K target in 80% of seeds, Active Learning reached 1.214 K and never hit, and Active Learning in physics coordinates reached 2.514 K and never hit. This study asks where the gap comes from and which physics-informed acquisitions close it.

## Protocol

Shared with E15-10 by reading its frozen protocol `e15-10/v1` (`sha256:3fca4ed9a6f2228f`) rather than restating it: output `T_mid`, window fraction `0.25`, single rung `fdm-fine` at 4104 `flop_estimate` per evaluation, budgets [10, 15, 30] top-rung equivalents, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], target regret 0.5 K, analytic optimum 331.2050 K, shared controls GP restarts 1, 32 pool rows per step, 96 probe rows, cost power 0.5. Regret is the analytic truth at each arm's best top-rung observation, never a surrogate mean.

Statistics follow E14C-08 v4 — exact signed-rank test on paired differences, Holm within (budget, metric), paired-bootstrap median CI (10000 resamples), no pooling across budgets, alpha 0.05 — with one deviation, declared in the script: the test is two-sided, because the question is which arms match, beat and lose to Pure BO. Practical equivalence is a mean paired difference within 0.05 K, 10% of the target regret.

Reproduction control: 119 E15-10 cells re-run through this harness, largest regret gap 0.000 K, none mismatched.

## Regret by arm and budget

Diffs are Pure BO minus arm, so positive means the arm is better. `spend` is the fraction of the budget the arm actually used; `near` counts purchases within a quarter window span of the analytic optimum (post-hoc, never a metric).

| arm | factor | E10 mean K | E10 diff | E15 mean K | E15 diff | E30 mean K | E30 diff | E30 hit | E30 spend | E30 evals | E30 near | verdict E30 | p Holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `fixed-doe` | no loop at all | 1.697 | -0.927 | 1.478 | -0.904 | 1.021 | -0.571 | 10% | 100% | 30.0 |  |  |  |
| `pure-bo` | the E15-10 baseline: EI on the raw GP | 0.769 | 0.000 | 0.574 | 0.000 | 0.449 | 0.000 | 80% | 100% | 30.0 |  |  |  |
| `ei-raw` | EI through the campaign loop | 0.710 | 0.059 | 0.574 | 0.000 | 0.492 | -0.043 | 70% | 69% | 20.7 | 1.1 | matches | 1.000 |
| `ei-phys` | EI, physics coordinates | 1.818 | -1.048 | 1.705 | -1.131 | 1.645 | -1.195 | 0% | 50% | 15.1 | 0.0 | worse | 0.027 |
| `ucb-raw` | UCB instead of EI | 0.742 | 0.028 | 0.574 | 0.000 | 0.517 | -0.067 | 60% | 74% | 22.2 | 1.1 | drifts | 1.000 |
| `ucb-anneal` | UCB, annealed beta | 0.766 | 0.004 | 0.591 | -0.017 | 0.517 | -0.067 | 60% | 74% | 22.2 | 1.1 | drifts | 1.000 |
| `ucb-phys` | UCB, physics coordinates | 1.818 | -1.048 | 1.705 | -1.131 | 1.645 | -1.195 | 0% | 50% | 15.1 | 0.0 | worse | 0.027 |
| `kg-raw` | knowledge gradient | 0.769 | 0.000 | 0.574 | 0.000 | 0.492 | -0.043 | 70% | 69% | 20.7 | 1.1 | matches | 1.000 |
| `kg-phys` | knowledge gradient, physics coordinates | 1.818 | -1.048 | 1.705 | -1.131 | 1.645 | -1.195 | 0% | 50% | 15.1 | 0.0 | worse | 0.027 |
| `hyb-const` | EI + constant information term | 0.707 | 0.063 | 0.574 | 0.000 | 0.492 | -0.043 | 70% | 68% | 20.3 | 0.9 | matches | 1.000 |
| `hyb-anneal` | EI + annealed information term | 0.707 | 0.063 | 0.574 | 0.000 | 0.492 | -0.043 | 70% | 68% | 20.3 | 0.8 | matches | 1.000 |
| `hyb-phys-anneal` | annealed hybrid, physics coordinates | 2.120 | -1.351 | 2.116 | -1.534 | 2.514 | -2.065 | 0% | 48% | 14.3 | 0.0 | worse | 0.027 |
| `al` | information only (E15-10) | 1.011 | -0.242 | 0.966 | -0.392 | 1.214 | -0.765 | 0% | 56% | 16.9 | 0.3 | worse | 0.027 |
| `al-physics` | information only, physics coordinates (E15-10) | 2.289 | -1.519 | 2.116 | -1.534 | 2.514 | -2.065 | 0% | 48% | 14.3 | 0.0 | worse | 0.027 |
| `al-nostop` | information only, budget-only stop | 1.011 | -0.242 | 0.966 | -0.392 | 0.784 | -0.335 | 10% | 100% | 30.0 | 0.3 | worse | 0.027 |
| `al-phys-nostop` | information only, physics coordinates, budget-only stop | 2.289 | -1.519 | 2.176 | -1.583 | 2.070 | -1.621 | 0% | 100% | 30.0 | 0.0 | worse | 0.027 |

## Reading the table

**Worse**: `al` at E=30; `al-nostop` at E=30; `al-phys-nostop` at E=30; `al-physics` at E=30; `ei-phys` at E=30; `hyb-phys-anneal` at E=30; `kg-phys` at E=30; `ucb-phys` at E=30 loses to Pure BO beyond the equivalence margin after Holm.

**Matches**: `kg-raw` at E=10; `ucb-anneal` at E=10; `ucb-raw` at E=10; `ei-raw` at E=15; `hyb-anneal` at E=15; `hyb-const` at E=15; `kg-raw` at E=15; `ucb-anneal` at E=15; `ucb-raw` at E=15; `ei-raw` at E=30; `hyb-anneal` at E=30; `hyb-const` at E=30; `kg-raw` at E=30 shows no detectable difference and sits within the equivalence margin.

**Drifts**: `al` at E=10; `al-nostop` at E=10; `al-phys-nostop` at E=10; `al-physics` at E=10; `ei-phys` at E=10; `ei-raw` at E=10; `hyb-anneal` at E=10; `hyb-const` at E=10; `hyb-phys-anneal` at E=10; `kg-phys` at E=10; `ucb-phys` at E=10; `al` at E=15; `al-nostop` at E=15; `al-phys-nostop` at E=15; `al-physics` at E=15; `ei-phys` at E=15; `hyb-phys-anneal` at E=15; `kg-phys` at E=15; `ucb-phys` at E=15; `ucb-anneal` at E=30; `ucb-raw` at E=30 sits outside the equivalence margin without a detectable difference.

The largest losses at E=30 are `al-physics` (-1.960 K), `hyb-phys-anneal` (-1.960 K), `al-phys-nostop` (-1.743 K).

The strongest arms at E=30 by median paired difference are `ei-raw` (+0.000 K), `hyb-anneal` (+0.000 K), `hyb-const` (+0.000 K).


## Why the gap is what it is

- **Prediction is not the problem.** Out-of-fold RMSE is 0.004 K in the physics features against 0.281 K raw, and 95% coverage is 1.000 against 0.917: the physics GP is the more accurate model.
- **The features flatten the information term.** Median EIG separation over a fresh pool is 9.92e-14 K in physics coordinates against 1.61e-05 K raw, a factor of 10^8: in a space where every candidate sits within that of every other, the information term cannot rank anything.
- **What EI does decide, it decides alone.** It is *identically zero across the whole pool* in 6 of 30 physics probes, and its median score over the pool is 0.00e+00 K physics, 7.94e-140 K raw, so in either space the criterion is one spike in a field of zeros. Rank agreement between the spike and EIG falls from rho 0.39 raw to 0.21 physics. The spike is not misplaced — the physics EI argmax sits 0.10 window spans from the true optimum against 0.63 raw — but with a posterior this flat there is nothing left to tell the next candidate from the last, and the three improvement-credited physics arms (`ei-phys`, `ucb-phys`, `kg-phys`) end on the same mean regret at every budget, which no difference between their formulas explains on its own.
- **The over-confident posterior then stops the campaign early.** Physics `z_std` is 0.550 — residuals 1.8x smaller than the GP claims it is wrong by, at full coverage — and `al-physics` stops on *converged* after 14.3 of 30 evaluations while still 2.514 K out.
- **The stop rule is a second, independent leak.** With the two early-stop criteria removed, `al` recovers from 1.214 K to 0.784 K and `al-physics` from 2.514 K to 2.070 K — both still short of Pure BO's 0.449 K.
- **Nothing physics-informed matches Pure BO at any budget.** The arms that do match it — `ei-raw`, `hyb-anneal`, `hyb-const`, `kg-raw` — are all raw-coordinate improvements over the same GP, and none of them *beats* it. The physics arms sit on a plateau: `al-physics` E10 2.289 K, E15 2.116 K, E30 2.514 K, `ei-phys` E10 1.818 K, E15 1.705 K, E30 1.645 K, against Pure BO E10 0.769 K, E15 0.574 K, E30 0.449 K.
- **The physics path is numerically chaotic.** Between this run and the cross-checked one 30 of 474 shared cells moved: 29 of them in arms fitted in the physics features (`al-phys-nostop` 8/26 cells (largest 2.893 K); `al-physics` 9/29 cells (largest 2.893 K); `ei-phys` 2/30 cells (largest 2.730 K); `hyb-phys-anneal` 7/29 cells (largest 2.893 K); `kg-phys` 1/30 cells (largest 1.994 K); `ucb-phys` 2/30 cells (largest 1.994 K)) and 1 in `al-nostop` 1/30 cells (largest 0.250 K) in raw-fitted arms. Every arm whose surrogate is fitted in the physics features moved, and the largest raw move is 0.25 K against 2.89 K for the physics arms.
  Arms that did not move a single cell between machines: `al`, `ei-raw`, `fixed-doe`, `hyb-anneal`, `hyb-const`, `kg-raw`, `pure-bo`, `ucb-anneal`, `ucb-raw`.


## Cross-machine check

This run against `e15c_05_acquisition_ablation_xhost.json` (python 3.12.3, numpy 2.5.5), same build, protocol and seeds: 30 of 474 shared cells came out with a different regret, largest gap 2.893 K. Moved: `al-nostop` 1/30 cells; `al-phys-nostop` 8/26 cells; `al-physics` 9/29 cells; `ei-phys` 2/30 cells; `hyb-phys-anneal` 7/29 cells; `kg-phys` 1/30 cells; `ucb-phys` 2/30 cells; unmoved: `al`, `ei-raw`, `fixed-doe`, `hyb-anneal`, `hyb-const`, `kg-raw`, `pure-bo`, `ucb-anneal`, `ucb-raw`.

The reproduction control is exact and the seeds are the same, so this is not a protocol or a seed difference: it is a criterion whose pool-wide separation sits below double-precision noise, handing the argmax to whichever BLAS kernel this machine picked. An arm that moves between machines is an arm whose next point is not determined by its own model, and the arms that moved here are almost all the ones fitted in the physics features: the fit is where the model stopped discriminating between candidates, and that is where a last-bit difference decides.
## Where the information arms lose

- `al` at E=30: mean regret 1.214 K against Pure BO's 0.449 K; mean spend 56% of budget over 16.9 evaluations (12.9 purchases); stops {'uncertainty below threshold': 2, 'converged': 8}; mean distance from a purchase to the incumbent it was chosen against 0.740 window spans; 0.3 purchases of 12.9 within a quarter-span of the optimum; 1.4 purchases improved the objective at all.
- `al-physics` at E=30: mean regret 2.514 K against Pure BO's 0.449 K; mean spend 48% of budget over 14.3 evaluations (10.3 purchases); stops {'converged': 10}; mean distance from a purchase to the incumbent it was chosen against 0.550 window spans; 0.0 purchases of 10.3 within a quarter-span of the optimum; 0.8 purchases improved the objective at all.
- `al-nostop` at E=30: mean regret 0.784 K against Pure BO's 0.449 K; mean spend 100% of budget over 30.0 evaluations (26.0 purchases); stops {'budget exhausted': 10}; mean distance from a purchase to the incumbent it was chosen against 0.746 window spans; 0.3 purchases of 26.0 within a quarter-span of the optimum; 2.4 purchases improved the objective at all.
- `al-phys-nostop` at E=30: mean regret 2.070 K against Pure BO's 0.449 K; mean spend 100% of budget over 30.0 evaluations (26.0 purchases); stops {'budget exhausted': 10}; mean distance from a purchase to the incumbent it was chosen against 0.569 window spans; 0.0 purchases of 26.0 within a quarter-span of the optimum; 1.3 purchases improved the objective at all.

## Coordinate-space diagnostics

For each (budget, seed) the leading 12 master rows — the rows every arm starts from — are fitted in both coordinate spaces (fewer rows where the budget is smaller). `RMSE` and `cov95` are out-of-fold accuracy and 95% interval coverage, `z_std` the standardised residual spread with 1.0 calibrated, and `latent/pred` the mean latent and predictive posterior spread over a fresh pool. `sep` is the acquisition's own max-minus-median over that pool, in output units: the advantage a criterion claims for its favourite row over a typical one, which is the lever it steers by, and a criterion whose separation is orders of magnitude below the target regret cannot steer. `EIG sep` is the same for the information term the AL arms steer by alone; `rho(EI,EIG)` is their Spearman rank agreement over the pool; `d(opt)` is each criterion's favourite row, in unit-window Chebyshev distance from the analytic optimum. Pool and probe follow the campaign's own seeded recipes.

| space | oof RMSE | z_std | cov95 | EIG sep | sep EI | rho(EI,EIG) | d(opt) EI |
|---|---|---|---|---|---|---|---|
| raw | 0.281 | 1.059 | 0.917 | 1.61e-05 | 4.37e-01 | 0.39 | 0.632 |
| physics | 0.004 | 0.550 | 1.000 | 9.92e-14 | 5.32e-01 | 0.21 | 0.099 |

| E | seed | rows | space | oof RMSE | z_std | cov95 | latent/pred | EIG sep | rho(EI,EIG) | sep EI | sep UCB | sep KG | d(opt) EI | d(opt) UCB | d(opt) KG |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0 | 10 | raw | 0.229 | 0.735 | 1.00 | 0.17/0.17 | 5.04e-05 | 0.38 | 1.52e+00 | 4.47e+00 | 1.52e+00 | 0.138 | 0.138 | 0.138 |
| 10 | 0 | 10 | physics | 0.002 | 0.412 | 1.00 | 0.00/0.00 | 1.63e-13 | 0.19 | 1.76e+00 | 4.55e+00 | 1.76e+00 | 0.036 | 0.036 | 0.036 |
| 10 | 1 | 10 | raw | 0.258 | 1.008 | 0.90 | 0.18/0.18 | 4.94e-05 | 0.68 | 1.79e-01 | 4.47e+00 | 1.79e-01 | 0.826 | 0.826 | 0.826 |
| 10 | 1 | 10 | physics | 0.005 | 0.707 | 1.00 | 0.00/0.00 | 1.11e-12 |  | 0.00e+00 | 3.70e+00 | 0.00e+00 | 0.490 | 0.071 | 0.490 |
| 10 | 2 | 10 | raw | 0.489 | 1.311 | 0.90 | 0.17/0.19 | 1.36e-05 | 0.42 | 3.78e-01 | 3.74e+00 | 3.75e-01 | 0.432 | 0.432 | 0.432 |
| 10 | 2 | 10 | physics | 0.006 | 1.074 | 1.00 | 0.01/0.01 | 9.69e-12 | -0.07 | 4.86e-01 | 3.54e+00 | 4.86e-01 | 0.085 | 0.085 | 0.085 |
| 10 | 3 | 10 | raw | 0.569 | 1.201 | 0.90 | 0.17/0.17 | 4.21e-05 | 0.69 | 2.09e-06 | 3.55e+00 | 2.08e-06 | 0.274 | 0.274 | 0.274 |
| 10 | 3 | 10 | physics | 0.008 | 0.454 | 1.00 | 0.00/0.00 | 9.92e-14 |  | 0.00e+00 | 3.43e+00 | 0.00e+00 | 0.278 | 0.149 | 0.278 |
| 10 | 4 | 10 | raw | 0.284 | 1.166 | 0.90 | 0.14/0.14 | 3.29e-05 | 0.21 | 2.04e-01 | 3.95e+00 | 2.04e-01 | 0.741 | 0.741 | 0.741 |
| 10 | 4 | 10 | physics | 0.008 | 1.030 | 0.80 | 0.00/0.00 | 1.82e-13 | 0.37 | 1.52e-01 | 3.73e+00 | 1.52e-01 | 0.095 | 0.095 | 0.095 |
| 10 | 5 | 10 | raw | 0.460 | 0.787 | 1.00 | 0.24/0.24 | 3.80e-04 | 0.35 | 9.78e-01 | 3.46e+00 | 9.78e-01 | 0.632 | 0.632 | 0.632 |
| 10 | 5 | 10 | physics | 0.007 | 0.842 | 1.00 | 0.00/0.00 | 9.83e-15 | 0.39 | 1.78e+00 | 3.96e+00 | 1.78e+00 | 0.099 | 0.099 | 0.099 |
| 10 | 6 | 10 | raw | 0.624 | 1.073 | 0.90 | 0.14/0.14 | 4.42e-05 | 0.36 | 8.60e-01 | 4.38e+00 | 8.60e-01 | 0.814 | 0.814 | 0.814 |
| 10 | 6 | 10 | physics | 0.007 | 0.417 | 1.00 | 0.00/0.00 | 1.27e-14 | 0.39 | 9.24e-01 | 4.15e+00 | 9.24e-01 | 0.155 | 0.155 | 0.155 |
| 10 | 7 | 10 | raw | 0.265 | 0.840 | 1.00 | 0.12/0.12 | 8.51e-06 | 0.27 | 8.35e-01 | 3.44e+00 | 8.35e-01 | 0.735 | 0.735 | 0.735 |
| 10 | 7 | 10 | physics | 0.013 | 0.670 | 1.00 | 0.00/0.00 | 3.69e-14 | 0.38 | 9.95e-01 | 3.44e+00 | 9.95e-01 | 0.166 | 0.166 | 0.166 |
| 10 | 8 | 10 | raw | 0.442 | 1.299 | 0.90 | 0.31/0.31 | 9.11e-04 | 0.38 | 1.53e+00 | 4.49e+00 | 1.53e+00 | 0.235 | 0.235 | 0.235 |
| 10 | 8 | 10 | physics | 0.003 | 0.850 | 1.00 | 0.00/0.00 | 2.80e-12 | 0.39 | 1.24e+00 | 3.55e+00 | 1.24e+00 | 0.085 | 0.085 | 0.085 |
| 10 | 9 | 10 | raw | 0.541 | 1.398 | 0.90 | 0.16/0.16 | 2.84e-05 | 0.69 | 2.01e-05 | 3.93e+00 | 2.01e-05 | 0.888 | 0.171 | 0.888 |
| 10 | 9 | 10 | physics | 0.020 | 1.005 | 0.90 | 0.00/0.00 | 1.97e-13 |  | 0.00e+00 | 3.63e+00 | 0.00e+00 | 0.529 | 0.095 | 0.529 |
| 15 | 0 | 12 | raw | 0.258 | 1.097 | 0.92 | 0.10/0.10 | 5.74e-06 | 0.60 | 1.27e+00 | 4.74e+00 | 1.27e+00 | 0.138 | 0.138 | 0.138 |
| 15 | 0 | 12 | physics | 0.001 | 0.397 | 1.00 | 0.00/0.00 | 2.97e-13 | 0.17 | 1.45e+00 | 4.57e+00 | 1.45e+00 | 0.036 | 0.036 | 0.036 |
| 15 | 1 | 12 | raw | 0.390 | 0.722 | 1.00 | 0.11/0.11 | 3.48e-06 | 0.71 | 1.25e+00 | 4.01e+00 | 1.25e+00 | 0.565 | 0.565 | 0.565 |
| 15 | 1 | 12 | physics | 0.013 | 0.632 | 1.00 | 0.00/0.00 | 7.69e-13 | 0.34 | 1.23e+00 | 3.70e+00 | 1.23e+00 | 0.071 | 0.071 | 0.071 |
| 15 | 2 | 12 | raw | 0.292 | 0.998 | 1.00 | 0.12/0.12 | 2.96e-06 | 0.56 | 8.89e-14 | 3.42e+00 | 8.89e-14 | 0.432 | 0.432 | 0.432 |
| 15 | 2 | 12 | physics | 0.001 | 0.389 | 1.00 | 0.00/0.00 | 1.61e-13 |  | 0.00e+00 | 3.53e+00 | 0.00e+00 | 0.322 | 0.085 | 0.322 |
| 15 | 3 | 12 | raw | 0.196 | 0.896 | 1.00 | 0.14/0.14 | 7.58e-06 | 0.27 | 5.63e-01 | 3.36e+00 | 5.63e-01 | 0.723 | 0.723 | 0.723 |
| 15 | 3 | 12 | physics | 0.002 | 0.480 | 1.00 | 0.00/0.00 | 5.21e-15 | 0.20 | 6.92e-01 | 3.44e+00 | 6.92e-01 | 0.149 | 0.149 | 0.149 |
| 15 | 4 | 12 | raw | 0.187 | 0.581 | 1.00 | 0.10/0.10 | 5.01e-06 | 0.56 | 1.99e-01 | 4.32e+00 | 1.99e-01 | 0.741 | 0.741 | 0.741 |
| 15 | 4 | 12 | physics | 0.004 | 0.460 | 1.00 | 0.00/0.00 | 8.18e-16 |  | 0.00e+00 | 3.73e+00 | 0.00e+00 | 0.498 | 0.095 | 0.498 |
| 15 | 5 | 12 | raw | 0.251 | 1.046 | 1.00 | 0.14/0.15 | 1.53e-05 | 0.26 | 7.80e-01 | 3.87e+00 | 7.80e-01 | 0.632 | 0.632 | 0.632 |
| 15 | 5 | 12 | physics | 0.002 | 0.355 | 1.00 | 0.00/0.00 | 6.00e-13 | 0.03 | 8.49e-01 | 3.96e+00 | 8.49e-01 | 0.099 | 0.099 | 0.099 |
| 15 | 6 | 12 | raw | 0.483 | 1.746 | 0.75 | 0.19/0.22 | 6.91e-05 | 0.34 | 2.23e-01 | 4.23e+00 | 2.16e-01 | 0.814 | 0.814 | 0.814 |
| 15 | 6 | 12 | physics | 0.002 | 0.405 | 1.00 | 0.00/0.00 | 2.32e-12 | 0.03 | 1.53e-01 | 4.15e+00 | 1.53e-01 | 0.155 | 0.155 | 0.155 |
| 15 | 7 | 12 | raw | 0.480 | 1.589 | 0.83 | 0.15/0.17 | 1.68e-05 | 0.40 | 3.85e-02 | 3.37e+00 | 2.80e-02 | 0.735 | 0.735 | 0.735 |
| 15 | 7 | 12 | physics | 0.011 | 0.681 | 1.00 | 0.00/0.00 | 2.07e-14 | 0.26 | 9.87e-03 | 3.44e+00 | 9.87e-03 | 0.166 | 0.166 | 0.166 |
| 15 | 8 | 12 | raw | 0.488 | 1.570 | 0.83 | 0.19/0.21 | 2.63e-05 | 0.26 | 7.21e-01 | 3.32e+00 | 7.20e-01 | 0.235 | 0.235 | 0.235 |
| 15 | 8 | 12 | physics | 0.021 | 0.704 | 1.00 | 0.00/0.00 | 1.79e-13 | 0.37 | 9.87e-01 | 3.56e+00 | 9.87e-01 | 0.085 | 0.085 | 0.085 |
| 15 | 9 | 12 | raw | 0.602 | 1.383 | 0.83 | 0.13/0.13 | 2.56e-05 | 0.40 | 6.97e-01 | 3.85e+00 | 6.97e-01 | 0.171 | 0.171 | 0.171 |
| 15 | 9 | 12 | physics | 0.005 | 0.602 | 1.00 | 0.00/0.00 | 3.36e-13 | -0.00 | 5.25e-01 | 3.63e+00 | 5.25e-01 | 0.095 | 0.095 | 0.095 |
| 30 | 0 | 12 | raw | 0.223 | 1.193 | 0.92 | 0.12/0.12 | 1.20e-05 | 0.28 | 2.32e-02 | 4.14e+00 | 2.32e-02 | 0.138 | 0.138 | 0.138 |
| 30 | 0 | 12 | physics | 0.004 | 0.498 | 1.00 | 0.01/0.01 | 7.08e-13 | 0.31 | 3.14e-01 | 4.59e+00 | 3.14e-01 | 0.036 | 0.036 | 0.036 |
| 30 | 1 | 12 | raw | 0.278 | 0.800 | 1.00 | 0.11/0.11 | 8.88e-06 | 0.54 | 9.19e-05 | 3.86e+00 | 9.19e-05 | 0.565 | 0.565 | 0.565 |
| 30 | 1 | 12 | physics | 0.005 | 0.726 | 1.00 | 0.00/0.00 | 8.67e-16 |  | 0.00e+00 | 3.70e+00 | 0.00e+00 | 0.490 | 0.071 | 0.490 |
| 30 | 2 | 12 | raw | 0.707 | 1.684 | 0.83 | 0.18/0.18 | 2.53e-05 | 0.41 | 3.62e-01 | 3.51e+00 | 3.62e-01 | 0.432 | 0.432 | 0.432 |
| 30 | 2 | 12 | physics | 0.014 | 0.692 | 1.00 | 0.00/0.00 | 5.36e-14 | 0.00 | 5.40e-01 | 3.53e+00 | 5.40e-01 | 0.085 | 0.085 | 0.085 |
| 30 | 3 | 12 | raw | 0.174 | 0.899 | 0.92 | 0.08/0.08 | 1.69e-06 | 0.33 | 7.59e-02 | 3.46e+00 | 7.59e-02 | 0.723 | 0.723 | 0.723 |
| 30 | 3 | 12 | physics | 0.002 | 1.086 | 0.92 | 0.00/0.00 | 9.92e-14 | 0.09 | 1.55e-01 | 3.44e+00 | 1.55e-01 | 0.149 | 0.149 | 0.149 |
| 30 | 4 | 12 | raw | 0.147 | 0.699 | 1.00 | 0.14/0.15 | 1.29e-05 | 0.39 | 1.36e+00 | 3.91e+00 | 1.36e+00 | 0.741 | 0.741 | 0.741 |
| 30 | 4 | 12 | physics | 0.002 | 0.484 | 1.00 | 0.00/0.00 | 4.18e-15 | 0.52 | 1.40e+00 | 3.73e+00 | 1.40e+00 | 0.095 | 0.095 | 0.095 |
| 30 | 5 | 12 | raw | 0.247 | 0.977 | 1.00 | 0.11/0.11 | 4.37e-06 | 0.19 | 4.97e-01 | 3.50e+00 | 4.96e-01 | 0.632 | 0.632 | 0.632 |
| 30 | 5 | 12 | physics | 0.001 | 0.339 | 1.00 | 0.00/0.00 | 4.52e-15 | 0.20 | 1.08e+00 | 3.96e+00 | 1.08e+00 | 0.099 | 0.099 | 0.099 |
| 30 | 6 | 12 | raw | 0.217 | 1.240 | 0.75 | 0.13/0.14 | 1.54e-05 | 0.49 | 6.06e-02 | 4.47e+00 | 5.66e-02 | 0.814 | 0.814 | 0.814 |
| 30 | 6 | 12 | physics | 0.001 | 0.435 | 1.00 | 0.00/0.00 | 4.00e-14 | 0.22 | 9.47e-03 | 4.15e+00 | 9.47e-03 | 0.155 | 0.155 | 0.155 |
| 30 | 7 | 12 | raw | 0.238 | 0.917 | 1.00 | 0.20/0.20 | 5.64e-04 | 0.76 | 1.35e+00 | 3.89e+00 | 1.35e+00 | 0.735 | 0.735 | 0.735 |
| 30 | 7 | 12 | physics | 0.001 | 0.314 | 1.00 | 0.00/0.00 | 7.90e-14 | 0.60 | 1.99e+00 | 3.45e+00 | 1.99e+00 | 0.166 | 0.166 | 0.166 |
| 30 | 8 | 12 | raw | 0.323 | 1.271 | 0.83 | 0.13/0.14 | 7.39e-06 | 0.15 | 8.92e-02 | 3.32e+00 | 8.09e-02 | 0.235 | 0.235 | 0.235 |
| 30 | 8 | 12 | physics | 0.002 | 0.411 | 1.00 | 0.00/0.00 | 2.37e-14 | 0.09 | 1.77e-01 | 3.55e+00 | 1.77e-01 | 0.085 | 0.085 | 0.085 |
| 30 | 9 | 12 | raw | 0.079 | 0.675 | 1.00 | 0.11/0.11 | 4.11e-05 | 0.32 | 1.03e+00 | 3.82e+00 | 1.03e+00 | 0.171 | 0.171 | 0.171 |
| 30 | 9 | 12 | physics | 0.001 | 0.711 | 0.92 | 0.00/0.00 | 3.45e-15 | 0.13 | 1.04e+00 | 3.63e+00 | 1.04e+00 | 0.095 | 0.095 | 0.095 |

## Paired tests against Pure BO

Positive diff = arm better. `hits` counts seeds where the arm hit the target and Pure BO did not, over the reverse. The verdict is read against the Holm-adjusted p and the equivalence margin together: `improves` and `worse` are detectable differences beyond the margin, `equivalent` is a detectable difference too small to matter, `matches` is no detectable difference within the margin, and `drifts` is an outside-margin mean difference this few seeds cannot confirm.

| arm | E | metric | n | median diff | 95% CI | p raw | p Holm | verdict | hits arm/base |
|---|---|---|---|---|---|---|---|---|---|
| `al` | 10 | real_evaluations | 10 | -0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 1/0 |
| `al-nostop` | 10 | real_evaluations | 10 | -0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 1/0 |
| `al-phys-nostop` | 10 | real_evaluations | 10 | -0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `al-physics` | 10 | real_evaluations | 10 | -0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `ei-phys` | 10 | real_evaluations | 10 | -0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `ei-raw` | 10 | real_evaluations | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 1/0 |
| `hyb-anneal` | 10 | real_evaluations | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 1/0 |
| `hyb-const` | 10 | real_evaluations | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 1/0 |
| `hyb-phys-anneal` | 10 | real_evaluations | 10 | -0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `kg-phys` | 10 | real_evaluations | 10 | -0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `kg-raw` | 10 | real_evaluations | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 1/0 |
| `ucb-anneal` | 10 | real_evaluations | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `ucb-phys` | 10 | real_evaluations | 10 | -0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `ucb-raw` | 10 | real_evaluations | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `al` | 10 | regret | 10 | -0.043 | [-0.226, +0.019] | 0.1484 | 1.0000 | drifts | 1/0 |
| `al-nostop` | 10 | regret | 10 | -0.043 | [-0.226, +0.019] | 0.1484 | 1.0000 | drifts | 1/0 |
| `al-phys-nostop` | 10 | regret | 10 | -1.493 | [-2.336, -0.736] | 0.0039 | 0.0547 | drifts | 0/0 |
| `al-physics` | 10 | regret | 10 | -1.493 | [-2.336, -0.736] | 0.0039 | 0.0547 | drifts | 0/0 |
| `ei-phys` | 10 | regret | 10 | -1.004 | [-1.583, -0.512] | 0.0039 | 0.0547 | drifts | 0/0 |
| `ei-raw` | 10 | regret | 10 | +0.000 | [+0.000, +0.060] | 1.0000 | 1.0000 | drifts | 1/0 |
| `hyb-anneal` | 10 | regret | 10 | +0.000 | [+0.000, +0.060] | 1.0000 | 1.0000 | drifts | 1/0 |
| `hyb-const` | 10 | regret | 10 | +0.000 | [+0.000, +0.060] | 1.0000 | 1.0000 | drifts | 1/0 |
| `hyb-phys-anneal` | 10 | regret | 10 | -1.359 | [-1.904, -0.642] | 0.0039 | 0.0547 | drifts | 0/0 |
| `kg-phys` | 10 | regret | 10 | -1.004 | [-1.583, -0.512] | 0.0039 | 0.0547 | drifts | 0/0 |
| `kg-raw` | 10 | regret | 10 | +0.000 | [+0.000, +0.060] | 1.0000 | 1.0000 | matches | 1/0 |
| `ucb-anneal` | 10 | regret | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `ucb-phys` | 10 | regret | 10 | -1.004 | [-1.583, -0.512] | 0.0039 | 0.0547 | drifts | 0/0 |
| `ucb-raw` | 10 | regret | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `al` | 15 | real_evaluations | 10 | -0.000 | [-1.500, +0.000] | 1.0000 | 1.0000 | drifts | 0/3 |
| `al-nostop` | 15 | real_evaluations | 10 | -0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/3 |
| `al-phys-nostop` | 15 | real_evaluations | 8 | -0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/2 |
| `al-physics` | 15 | real_evaluations | 9 | -3.000 | [-3.000, +0.000] | 0.0781 | 1.0000 | drifts | 0/3 |
| `ei-phys` | 15 | real_evaluations | 10 | -0.000 | [-3.000, +0.000] | 1.0000 | 1.0000 | drifts | 0/4 |
| `ei-raw` | 15 | real_evaluations | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | drifts | 0/0 |
| `hyb-anneal` | 15 | real_evaluations | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | drifts | 0/0 |
| `hyb-const` | 15 | real_evaluations | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | drifts | 0/0 |
| `hyb-phys-anneal` | 15 | real_evaluations | 9 | -3.000 | [-3.000, +0.000] | 0.0781 | 1.0000 | drifts | 0/3 |
| `kg-phys` | 15 | real_evaluations | 10 | -0.000 | [-3.000, +0.000] | 1.0000 | 1.0000 | drifts | 0/4 |
| `kg-raw` | 15 | real_evaluations | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | drifts | 0/0 |
| `ucb-anneal` | 15 | real_evaluations | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | drifts | 0/1 |
| `ucb-phys` | 15 | real_evaluations | 10 | -0.000 | [-3.000, +0.000] | 1.0000 | 1.0000 | drifts | 0/4 |
| `ucb-raw` | 15 | real_evaluations | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | drifts | 0/0 |
| `al` | 15 | regret | 10 | -0.232 | [-0.716, +0.000] | 0.0156 | 0.1406 | drifts | 0/3 |
| `al-nostop` | 15 | regret | 10 | -0.232 | [-0.716, +0.000] | 0.0156 | 0.1406 | drifts | 0/3 |
| `al-phys-nostop` | 15 | regret | 8 | -1.737 | [-2.528, -0.463] | 0.0156 | 0.1406 | drifts | 0/2 |
| `al-physics` | 15 | regret | 9 | -1.653 | [-2.528, -0.463] | 0.0078 | 0.0859 | drifts | 0/3 |
| `ei-phys` | 15 | regret | 10 | -1.117 | [-1.625, -0.650] | 0.0039 | 0.0547 | drifts | 0/4 |
| `ei-raw` | 15 | regret | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `hyb-anneal` | 15 | regret | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `hyb-const` | 15 | regret | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `hyb-phys-anneal` | 15 | regret | 9 | -1.653 | [-2.528, -0.463] | 0.0078 | 0.0859 | drifts | 0/3 |
| `kg-phys` | 15 | regret | 10 | -1.117 | [-1.625, -0.650] | 0.0039 | 0.0547 | drifts | 0/4 |
| `kg-raw` | 15 | regret | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `ucb-anneal` | 15 | regret | 10 | +0.000 | [-0.026, +0.000] | 1.0000 | 1.0000 | matches | 0/1 |
| `ucb-phys` | 15 | regret | 10 | -1.117 | [-1.625, -0.650] | 0.0039 | 0.0547 | drifts | 0/4 |
| `ucb-raw` | 15 | regret | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/0 |
| `al` | 30 | real_evaluations | 10 | -12.000 | [-18.000, -9.000] | 0.0020 | 0.0273 | worse | 0/8 |
| `al-nostop` | 30 | real_evaluations | 10 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/7 |
| `al-phys-nostop` | 30 | real_evaluations | 10 | -0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | matches | 0/8 |
| `al-physics` | 30 | real_evaluations | 10 | -18.000 | [-18.000, -13.000] | 0.0020 | 0.0273 | worse | 0/8 |
| `ei-phys` | 30 | real_evaluations | 10 | -16.000 | [-18.000, -13.000] | 0.0020 | 0.0273 | worse | 0/8 |
| `ei-raw` | 30 | real_evaluations | 10 | +4.500 | [-11.000, +8.000] | 0.7695 | 1.0000 | drifts | 0/1 |
| `hyb-anneal` | 30 | real_evaluations | 10 | +5.000 | [-11.000, +8.000] | 0.7695 | 1.0000 | drifts | 0/1 |
| `hyb-const` | 30 | real_evaluations | 10 | +5.000 | [-11.000, +8.000] | 0.7695 | 1.0000 | drifts | 0/1 |
| `hyb-phys-anneal` | 30 | real_evaluations | 10 | -18.000 | [-18.000, -13.000] | 0.0020 | 0.0273 | worse | 0/8 |
| `kg-phys` | 30 | real_evaluations | 10 | -16.000 | [-18.000, -13.000] | 0.0020 | 0.0273 | worse | 0/8 |
| `kg-raw` | 30 | real_evaluations | 10 | +4.500 | [-11.000, +8.000] | 0.7695 | 1.0000 | drifts | 0/1 |
| `ucb-anneal` | 30 | real_evaluations | 10 | +2.000 | [-11.000, +7.000] | 0.6523 | 1.0000 | drifts | 0/2 |
| `ucb-phys` | 30 | real_evaluations | 10 | -16.000 | [-18.000, -13.000] | 0.0020 | 0.0273 | worse | 0/8 |
| `ucb-raw` | 30 | real_evaluations | 10 | +2.000 | [-11.000, +7.000] | 0.6523 | 1.0000 | drifts | 0/2 |
| `al` | 30 | regret | 10 | -0.859 | [-0.993, -0.350] | 0.0020 | 0.0273 | worse | 0/8 |
| `al-nostop` | 30 | regret | 10 | -0.303 | [-0.418, -0.182] | 0.0039 | 0.0273 | worse | 0/7 |
| `al-phys-nostop` | 30 | regret | 10 | -1.743 | [-2.055, -1.002] | 0.0020 | 0.0273 | worse | 0/8 |
| `al-physics` | 30 | regret | 10 | -1.960 | [-2.848, -1.374] | 0.0020 | 0.0273 | worse | 0/8 |
| `ei-phys` | 30 | regret | 10 | -1.194 | [-1.669, -0.721] | 0.0020 | 0.0273 | worse | 0/8 |
| `ei-raw` | 30 | regret | 10 | +0.000 | [-0.076, +0.000] | 1.0000 | 1.0000 | matches | 0/1 |
| `hyb-anneal` | 30 | regret | 10 | +0.000 | [-0.076, +0.000] | 1.0000 | 1.0000 | matches | 0/1 |
| `hyb-const` | 30 | regret | 10 | +0.000 | [-0.076, +0.000] | 1.0000 | 1.0000 | matches | 0/1 |
| `hyb-phys-anneal` | 30 | regret | 10 | -1.960 | [-2.848, -1.374] | 0.0020 | 0.0273 | worse | 0/8 |
| `kg-phys` | 30 | regret | 10 | -1.194 | [-1.669, -0.721] | 0.0020 | 0.0273 | worse | 0/8 |
| `kg-raw` | 30 | regret | 10 | +0.000 | [-0.076, +0.000] | 1.0000 | 1.0000 | matches | 0/1 |
| `ucb-anneal` | 30 | regret | 10 | +0.000 | [-0.129, +0.000] | 1.0000 | 1.0000 | drifts | 0/2 |
| `ucb-phys` | 30 | regret | 10 | -1.194 | [-1.669, -0.721] | 0.0020 | 0.0273 | worse | 0/8 |
| `ucb-raw` | 30 | regret | 10 | +0.000 | [-0.129, +0.000] | 1.0000 | 1.0000 | drifts | 0/2 |

## Declared deviations

- single rung (`fdm-fine`) for every arm: the question is the acquisition, and a ladder would add a factor
- the E15-10 shared controls are read from its frozen protocol file rather than restated
- the signed-rank test is two-sided, and Holm runs over all candidate arms at once within (budget, metric)
- the budget-only stop keeps the protocol tolerance and step cap and disables the other two criteria, so a budget-only arm is the protocol arm with one criterion removed
- coordinate diagnostics use the leading 12 master rows, which every arm starts from
- post-hoc proximity diagnostics use the analytic optimum, which no arm sees; regret remains the truth at the arm's own observations

Python 3.13.18, numpy 2.5.5, scipy 1.18.1, revision `9522784` on Linux-7.2.11-x86_64-with-glibc2.41; 315 s wall with 4 worker processes. Reproduce: `PYTHONPATH=src python benchmarks/bench_e15c_05_acquisition_ablation.py -o benchmarks/results/e15c/e15c_05_acquisition_ablation.json --jobs 4`.

