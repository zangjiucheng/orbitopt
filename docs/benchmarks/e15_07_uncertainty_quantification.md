# E15-07 uncertainty quantification — measured results

Run 182fcd5 on Python 3.13.18 (numpy 2.5.5, scipy 1.18.1), 286.1 s total: 5 cases, design 192, direct 2048, surrogate 8192, Sobol 512, coverage 30 replicates x 64 rows.

## Every case
| case | output | direct mean | direct 95% CI | surrogate bias (ref-se) | parameter var | surrogate var | surrogate share | GP epist. var (mean) | coverage 68% | coverage 95% | surro coverage 68%/95% | model ranking | metamodel ranking | Spearman | max ST gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `e15.heat-1d-steady` | `T_mid` | 338.139 | [336.652, 339.626] | 0.0757 | 1122 | 0.0001573 | 0.000 | 1.284e-06 [exact-blocked, 72.9x] | 67% | 93% | 67%/93% | T1, T0, L, k, q | T1, T0, L, k, q | 1.000 | 0.000 |
| `e15.quadrature-sine` | `integral` | 1.13919 | [1.11354, 1.16484] | 0.176 | 0.3519 | 2.585e-07 | 0.000 | 1.992e-09 [exact-blocked, 96.0x] | 73% | 97% | 73%/97% | a, b, n | a, b, n | 1.000 | 0.000 |
| `e15.poisson-unit-square` | `u_center` | 0.999462 | [0.999404, 0.999521] | 2.64 | 1.812e-06 | 1.979e-14 | 0.000 | 1.277e-16 [exact-blocked, 492.3x] | 67% | 90% | 67%/90% | n | n | 1.000 | 0.000 |
| `e15.surrogate-hohmann-dv` | `dv_total` | 3.57968 | [3.5712, 3.58816] | 0.0233 | 0.04137 | 4.97e-10 | 0.000 | 3.392e-12 [exact-blocked, 340.9x] | 83% | 97% | 83%/97% | r1, r2 | r1, r2 | 1.000 | 0.000 |
| `e15.ishigami` | `y` | 2.48345 | [2.46473, 2.50217] | -2.68 | 0.1879 | 2.851e-09 | 0.000 | 1.945e-11 [exact-blocked, 174.1x] | 63% | 97% | 63%/97% | x2, x1, x3 | x2, x1, x3 | 1.000 | 0.000 |

`GP epist. var (mean)` is the variance the GP posterior assigns to the propagated mean itself, `(1/n²)·1'K_post 1` — the epistemic errors at different evaluation nodes are correlated, so it shrinks far slower than the Monte Carlo term as `n` grows and never collapses to zero the way `total/n` does. The bracket gives how the quadratic form was summed (`exact-blocked` up to 16384 nodes, `subsampled-rows` above) and the amplification over the naive diagonal-over-n rule.

## Ishigami against the closed form

Uniform on `[-pi, pi]^3`, 1,000,000 evaluations, 1.6 s of model time. The analytic mean is 3.5 and the analytic variance 13.8446; the Monte Carlo is 3.50277 (95% CI [3.49548, 3.51006]) for the mean, relative error 0.08%, and 13.8185 for the variance, relative error 0.19%.

The Saltelli design at n = 16,384 (bootstrap, 500 resamples) reproduces the closed-form ranking; every closed-form index lands inside its own interval:

| input | S1 closed form | S1 measured | S1 95% CI | ST closed form | ST measured | ST 95% CI | covers both |
| --- | --- | --- | --- | --- | --- | --- | --- |
| x1 | 0.3139 | 0.3027 | [0.2817, 0.3256] | 0.5576 | 0.5592 | [0.5383, 0.5817] | yes |
| x2 | 0.4424 | 0.4371 | [0.4125, 0.4576] | 0.4424 | 0.4471 | [0.4363, 0.4577] | yes |
| x3 | 0.0000 | -0.0054 | [-0.0278, 0.0177] | 0.2437 | 0.2482 | [0.2402, 0.2562] | yes |

Each study follows: the propagation with its variance split, the measured coverage, and the two sensitivity tables with their bootstrap intervals.

## e15.heat-1d-steady — T_mid at fidelity fdm-2nd

Specification: L ~ U(0.75, 1.25) m, k ~ U(7.5, 12.5) W/(m*K), q ~ U(750, 1250) W/m^3, T0 ~ U(225, 375) K, T1 ~ U(262.5, 437.5) K. One seeded run (seed base 20261129): 192 LHS design points to fit the metamodel, 2048 evaluations for the direct propagation, 8192 through the metamodel, 30 coverage replicates of 64 rows, 512 Saltelli base rows for each Sobol table. Metamodel: gp(kernel=rbf, restarts=3, all fitted). 7744 model evaluations in 21.2 s.

### Propagation: direct Monte Carlo against the metamodel

| Estimator | mean | variance | s.e. of mean | CI 95% |
|---|---|---|---|---|
| direct (2048 evals) | 338.139 | 1178.73 | 0.759 | [336.652, 339.626] |
| surrogate-accelerated (8192 rows) | 338.197 | 1121.62 (param 1121.62 + surrogate 0.000157331) | 0.37 (MC 0.37 + GP epistemic 0.00113) | [337.471, 338.922] |

The metamodel's mean sits +0.0575 from the direct mean — 0.1 direct standard errors (the direct mean itself is known to 0.759). The surrogate's own share of the reported output variance is 0.0%; the rest is the inputs' spread, which no metamodel can shrink.

### Interval coverage, measured against the direct mean

30 replicates of 64 rows each; an interval covers when it contains the large-sample direct mean (338.139 ± 0.759).

| level | direct coverage | surrogate coverage | mean width (direct) | mean width (surrogate) |
|---|---|---|---|---|
| 68% | 67% | 67% | 16.1 | 16.1 |
| 95% | 93% | 93% | 16.1 | 16.1 |

### Sensitivity: Sobol indices from Saltelli's design

| input | first-order (model) | total (model) | first-order (metamodel) | total (metamodel) |
|---|---|---|---|---|
| L | -0.145 | 0.013 | -0.145 | 0.013 |
| k | 0.013 | 0.004 | 0.013 | 0.004 |
| q | -0.076 | 0.004 | -0.076 | 0.004 |
| T0 | 0.713 | 0.401 | 0.713 | 0.401 |
| T1 | 0.708 | 0.589 | 0.708 | 0.589 |

Model ranking (total, most influential first): T1, T0, L, k, q. Metamodel ranking: T1, T0, L, k, q. Rank correlation 1.000; largest disagreement 0.000 (total), 0.000 (first-order). Intervals are a row-wise bootstrap at 95% in the JSON document.

## e15.quadrature-sine — integral at fidelity trapezoid

Specification: a ~ U(-2.5, 2.5) 1, b ~ U(2.35619, 3.92699) 1, n ~ U(48, 80) 1. One seeded run (seed base 20261130): 192 LHS design points to fit the metamodel, 2048 evaluations for the direct propagation, 8192 through the metamodel, 30 coverage replicates of 64 rows, 512 Saltelli base rows for each Sobol table. Metamodel: gp(kernel=rbf, restarts=3, all fitted). 6720 model evaluations in 16.7 s.

### Propagation: direct Monte Carlo against the metamodel

| Estimator | mean | variance | s.e. of mean | CI 95% |
|---|---|---|---|---|
| direct (2048 evals) | 1.13919 | 0.350696 | 0.0131 | [1.11354, 1.16484] |
| surrogate-accelerated (8192 rows) | 1.1415 | 0.351881 (param 0.351881 + surrogate 2.5847e-07) | 0.00655 (MC 0.00655 + GP epistemic 4.46e-05) | [1.12865, 1.15434] |

The metamodel's mean sits +0.00231 from the direct mean — 0.2 direct standard errors (the direct mean itself is known to 0.0131). The surrogate's own share of the reported output variance is 0.0%; the rest is the inputs' spread, which no metamodel can shrink.

### Interval coverage, measured against the direct mean

30 replicates of 64 rows each; an interval covers when it contains the large-sample direct mean (1.13919 ± 0.0131).

| level | direct coverage | surrogate coverage | mean width (direct) | mean width (surrogate) |
|---|---|---|---|---|
| 68% | 73% | 73% | 0.291 | 0.291 |
| 95% | 97% | 97% | 0.291 | 0.291 |

### Sensitivity: Sobol indices from Saltelli's design

| input | first-order (model) | total (model) | first-order (metamodel) | total (metamodel) |
|---|---|---|---|---|
| a | 0.913 | 0.955 | 0.913 | 0.955 |
| b | 0.031 | 0.021 | 0.031 | 0.021 |
| n | 0.006 | 0.000 | 0.006 | 0.000 |

Model ranking (total, most influential first): a, b, n. Metamodel ranking: a, b, n. Rank correlation 1.000; largest disagreement 0.000 (total), 0.000 (first-order). Intervals are a row-wise bootstrap at 95% in the JSON document.

## e15.poisson-unit-square — u_center at fidelity dst-direct

Specification: n ~ U(23.25, 38.75) 1. One seeded run (seed base 20261131): 192 LHS design points to fit the metamodel, 2048 evaluations for the direct propagation, 8192 through the metamodel, 30 coverage replicates of 64 rows, 512 Saltelli base rows for each Sobol table. Metamodel: gp(kernel=rbf, restarts=3, all fitted). 5696 model evaluations in 218.8 s.

### Propagation: direct Monte Carlo against the metamodel

| Estimator | mean | variance | s.e. of mean | CI 95% |
|---|---|---|---|---|
| direct (2048 evals) | 0.999462 | 1.82394e-06 | 2.98e-05 | [0.999404, 0.999521] |
| surrogate-accelerated (8192 rows) | 0.999541 | 1.81208e-06 (param 1.81208e-06 + surrogate 1.97852e-14) | 1.49e-05 (MC 1.49e-05 + GP epistemic 1.13e-08) | [0.999512, 0.99957] |

The metamodel's mean sits +7.89e-05 from the direct mean — 2.6 direct standard errors (the direct mean itself is known to 2.98e-05). The surrogate's own share of the reported output variance is 0.0%; the rest is the inputs' spread, which no metamodel can shrink.

### Interval coverage, measured against the direct mean

30 replicates of 64 rows each; an interval covers when it contains the large-sample direct mean (0.999462 ± 2.98e-05).

| level | direct coverage | surrogate coverage | mean width (direct) | mean width (surrogate) |
|---|---|---|---|---|
| 68% | 67% | 67% | 0.000654 | 0.000654 |
| 95% | 90% | 90% | 0.000654 | 0.000654 |

### Sensitivity: Sobol indices from Saltelli's design

| input | first-order (model) | total (model) | first-order (metamodel) | total (metamodel) |
|---|---|---|---|---|
| n | -23.187 | 1.000 | -23.187 | 1.000 |

Model ranking (total, most influential first): n. Metamodel ranking: n. Rank correlation 1.000; largest disagreement 0.000 (total), 0.000 (first-order). Intervals are a row-wise bootstrap at 95% in the JSON document.

## e15.surrogate-hohmann-dv — dv_total at fidelity polyfit-5

Specification: r1 ~ U(6.678e+06, 8.3475e+06) km, r2 ~ U(3.1623e+07, 5.2705e+07) km. One seeded run (seed base 20261132): 192 LHS design points to fit the metamodel, 2048 evaluations for the direct propagation, 8192 through the metamodel, 30 coverage replicates of 64 rows, 512 Saltelli base rows for each Sobol table. Metamodel: gp(kernel=rbf, restarts=3, all fitted). 6208 model evaluations in 14.6 s.

### Propagation: direct Monte Carlo against the metamodel

| Estimator | mean | variance | s.e. of mean | CI 95% |
|---|---|---|---|---|
| direct (2048 evals) | 3.57968 | 0.0383315 | 0.00433 | [3.5712, 3.58816] |
| surrogate-accelerated (8192 rows) | 3.57978 | 0.0413676 (param 0.0413676 + surrogate 4.96995e-10) | 0.00225 (MC 0.00225 + GP epistemic 1.84e-06) | [3.57538, 3.58419] |

The metamodel's mean sits +0.000101 from the direct mean — 0.0 direct standard errors (the direct mean itself is known to 0.00433). The surrogate's own share of the reported output variance is 0.0%; the rest is the inputs' spread, which no metamodel can shrink.

### Interval coverage, measured against the direct mean

30 replicates of 64 rows each; an interval covers when it contains the large-sample direct mean (3.57968 ± 0.00433).

| level | direct coverage | surrogate coverage | mean width (direct) | mean width (surrogate) |
|---|---|---|---|---|
| 68% | 83% | 83% | 0.099 | 0.099 |
| 95% | 97% | 97% | 0.099 | 0.099 |

### Sensitivity: Sobol indices from Saltelli's design

| input | first-order (model) | total (model) | first-order (metamodel) | total (metamodel) |
|---|---|---|---|---|
| r1 | 0.586 | 0.730 | 0.586 | 0.730 |
| r2 | -1.106 | 0.365 | -1.106 | 0.365 |

Model ranking (total, most influential first): r1, r2. Metamodel ranking: r1, r2. Rank correlation 1.000; largest disagreement 0.000 (total), 0.000 (first-order). Intervals are a row-wise bootstrap at 95% in the JSON document.

## e15.ishigami — y at fidelity closed-form

Specification: x1 ~ U(0.75, 1.25) 1, x2 ~ U(0.375, 0.625) 1, x3 ~ U(-0.3125, -0.1875) 1. One seeded run (seed base 20261133): 192 LHS design points to fit the metamodel, 2048 evaluations for the direct propagation, 8192 through the metamodel, 30 coverage replicates of 64 rows, 512 Saltelli base rows for each Sobol table. Metamodel: gp(kernel=rbf, restarts=3, all fitted). 6720 model evaluations in 13.1 s.

### Propagation: direct Monte Carlo against the metamodel

| Estimator | mean | variance | s.e. of mean | CI 95% |
|---|---|---|---|---|
| direct (2048 evals) | 2.48345 | 0.186824 | 0.00955 | [2.46473, 2.50217] |
| surrogate-accelerated (8192 rows) | 2.45786 | 0.187908 (param 0.187908 + surrogate 2.85079e-09) | 0.00479 (MC 0.00479 + GP epistemic 4.41e-06) | [2.44847, 2.46725] |

The metamodel's mean sits -0.0256 from the direct mean — 2.7 direct standard errors (the direct mean itself is known to 0.00955). The surrogate's own share of the reported output variance is 0.0%; the rest is the inputs' spread, which no metamodel can shrink.

### Interval coverage, measured against the direct mean

30 replicates of 64 rows each; an interval covers when it contains the large-sample direct mean (2.48345 ± 0.00955).

| level | direct coverage | surrogate coverage | mean width (direct) | mean width (surrogate) |
|---|---|---|---|---|
| 68% | 63% | 63% | 0.214 | 0.214 |
| 95% | 97% | 97% | 0.214 | 0.214 |

### Sensitivity: Sobol indices from Saltelli's design

| input | first-order (model) | total (model) | first-order (metamodel) | total (metamodel) |
|---|---|---|---|---|
| x1 | 0.031 | 0.037 | 0.031 | 0.037 |
| x2 | 1.121 | 0.965 | 1.121 | 0.965 |
| x3 | 0.015 | 0.000 | 0.015 | 0.000 |

Model ranking (total, most influential first): x2, x1, x3. Metamodel ranking: x2, x1, x3. Rank correlation 1.000; largest disagreement 0.000 (total), 0.000 (first-order). Intervals are a row-wise bootstrap at 95% in the JSON document.

