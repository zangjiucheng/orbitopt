# E15-07 uncertainty quantification — measured results

Run b49b045 on Python 3.12.3 (numpy 2.5.5, scipy 1.18.1), 33.6 s total: 5 cases, design 192, direct 1024, surrogate 8192, Sobol 512, coverage 30 replicates x 64 rows.

## Every case
| case | output | direct mean | direct 95% CI | surrogate bias (ref-se) | parameter var | surrogate var | surrogate share | coverage 68% | coverage 95% | surro coverage 68%/95% | model ranking | metamodel ranking | Spearman | max ST gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `e15.heat-1d-steady` | `T_mid` | 337.201 | [335.054, 339.347] | 0.909 | 1122 | 0.000291 | 0.000 | 67% | 90% | 67%/90% | T1, T0, L, k, q | T1, T0, L, k, q | 1.000 | 0.000 |
| `e15.quadrature-sine` | `integral` | 1.13701 | [1.10082, 1.17319] | 0.243 | 0.3519 | 1.539e-08 | 0.000 | 70% | 97% | 70%/97% | a, b, n | a, b, n | 1.000 | 0.000 |
| `e15.poisson-unit-square` | `u_center` | 0.999451 | [0.999368, 0.999534] | 2.13 | 1.812e-06 | 1.979e-14 | 0.000 | 67% | 90% | 67%/90% | n | n | 1.000 | 0.000 |
| `e15.surrogate-hohmann-dv` | `dv_total` | 3.58147 | [3.56938, 3.59357] | -0.274 | 0.04137 | 4.955e-10 | 0.000 | 83% | 93% | 83%/93% | r1, r2 | r1, r2 | 1.000 | 0.000 |
| `e15.ishigami` | `y` | 2.50495 | [2.47872, 2.53118] | -3.52 | 0.1879 | 2.884e-09 | 0.000 | 50% | 90% | 50%/90% | x2, x1, x3 | x2, x1, x3 | 1.000 | 0.000 |

## Ishigami against the closed form

Uniform on `[-pi, pi]^3`, 1,000,000 evaluations, 0.3 s of model time. The analytic mean is 3.5 and the analytic variance 13.8446; the Monte Carlo is 3.50277 (95% CI [3.49548, 3.51006]) for the mean, relative error 0.08%, and 13.8185 for the variance, relative error 0.19%.

The Saltelli design at n = 16,384 (bootstrap, 500 resamples) reproduces the closed-form ranking; every closed-form index lands inside its own interval:

| input | S1 closed form | S1 measured | S1 95% CI | ST closed form | ST measured | ST 95% CI | covers both |
| --- | --- | --- | --- | --- | --- | --- | --- |
| x1 | 0.3139 | 0.3027 | [0.2817, 0.3256] | 0.5576 | 0.5592 | [0.5383, 0.5817] | yes |
| x2 | 0.4424 | 0.4371 | [0.4125, 0.4576] | 0.4424 | 0.4471 | [0.4363, 0.4577] | yes |
| x3 | 0.0000 | -0.0054 | [-0.0278, 0.0177] | 0.2437 | 0.2482 | [0.2402, 0.2562] | yes |

Each study follows: the propagation with its variance split, the measured coverage, and the two sensitivity tables with their bootstrap intervals.

## e15.heat-1d-steady — T_mid at fidelity fdm-2nd

Specification: L ~ U(0.75, 1.25) m, k ~ U(7.5, 12.5) W/(m*K), q ~ U(750, 1250) W/m^3, T0 ~ U(225, 375) K, T1 ~ U(262.5, 437.5) K. One seeded run (seed base 20261129): 192 LHS design points to fit the metamodel, 1024 evaluations for the direct propagation, 8192 through the metamodel, 30 coverage replicates of 64 rows, 512 Saltelli base rows for each Sobol table. Metamodel: gp(kernel=rbf, restarts=3, all fitted). 6720 model evaluations in 1.1 s.

### Propagation: direct Monte Carlo against the metamodel

| Estimator | mean | variance | s.e. of mean | CI 95% |
|---|---|---|---|---|
| direct (1024 evals) | 337.201 | 1227.99 | 1.1 | [335.054, 339.347] |
| surrogate-accelerated (8192 rows) | 338.197 | 1121.51 (param 1121.51 + surrogate 0.000291) | 0.37 | [337.471, 338.922] |

The metamodel's mean sits +0.996 from the direct mean — 0.9 direct standard errors (the direct mean itself is known to 1.1). The surrogate's own share of the reported output variance is 0.0%; the rest is the inputs' spread, which no metamodel can shrink.

### Interval coverage, measured against the direct mean

30 replicates of 64 rows each; an interval covers when it contains the large-sample direct mean (337.201 ± 1.1).

| level | direct coverage | surrogate coverage | mean width (direct) | mean width (surrogate) |
|---|---|---|---|---|
| 68% | 67% | 67% | 16.1 | 16.1 |
| 95% | 90% | 90% | 16.1 | 16.1 |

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

Specification: a ~ U(-2.5, 2.5) 1, b ~ U(2.35619, 3.92699) 1, n ~ U(48, 80) 1. One seeded run (seed base 20261130): 192 LHS design points to fit the metamodel, 1024 evaluations for the direct propagation, 8192 through the metamodel, 30 coverage replicates of 64 rows, 512 Saltelli base rows for each Sobol table. Metamodel: gp(kernel=rbf, restarts=3, all fitted). 5696 model evaluations in 0.6 s.

### Propagation: direct Monte Carlo against the metamodel

| Estimator | mean | variance | s.e. of mean | CI 95% |
|---|---|---|---|---|
| direct (1024 evals) | 1.13701 | 0.348971 | 0.0185 | [1.10082, 1.17319] |
| surrogate-accelerated (8192 rows) | 1.14148 | 0.351901 (param 0.351901 + surrogate 1.53863e-08) | 0.00655 | [1.12864, 1.15433] |

The metamodel's mean sits +0.00448 from the direct mean — 0.2 direct standard errors (the direct mean itself is known to 0.0185). The surrogate's own share of the reported output variance is 0.0%; the rest is the inputs' spread, which no metamodel can shrink.

### Interval coverage, measured against the direct mean

30 replicates of 64 rows each; an interval covers when it contains the large-sample direct mean (1.13701 ± 0.0185).

| level | direct coverage | surrogate coverage | mean width (direct) | mean width (surrogate) |
|---|---|---|---|---|
| 68% | 70% | 70% | 0.291 | 0.291 |
| 95% | 97% | 97% | 0.291 | 0.291 |

### Sensitivity: Sobol indices from Saltelli's design

| input | first-order (model) | total (model) | first-order (metamodel) | total (metamodel) |
|---|---|---|---|---|
| a | 0.913 | 0.955 | 0.913 | 0.955 |
| b | 0.031 | 0.021 | 0.031 | 0.021 |
| n | 0.006 | 0.000 | 0.006 | 0.000 |

Model ranking (total, most influential first): a, b, n. Metamodel ranking: a, b, n. Rank correlation 1.000; largest disagreement 0.000 (total), 0.000 (first-order). Intervals are a row-wise bootstrap at 95% in the JSON document.

## e15.poisson-unit-square — u_center at fidelity dst-direct

Specification: n ~ U(23.25, 38.75) 1. One seeded run (seed base 20261131): 192 LHS design points to fit the metamodel, 1024 evaluations for the direct propagation, 8192 through the metamodel, 30 coverage replicates of 64 rows, 512 Saltelli base rows for each Sobol table. Metamodel: gp(kernel=rbf, restarts=3, all fitted). 4672 model evaluations in 29.1 s.

### Propagation: direct Monte Carlo against the metamodel

| Estimator | mean | variance | s.e. of mean | CI 95% |
|---|---|---|---|---|
| direct (1024 evals) | 0.999451 | 1.84282e-06 | 4.24e-05 | [0.999368, 0.999534] |
| surrogate-accelerated (8192 rows) | 0.999541 | 1.81208e-06 (param 1.81208e-06 + surrogate 1.97852e-14) | 1.49e-05 | [0.999512, 0.99957] |

The metamodel's mean sits +9.02e-05 from the direct mean — 2.1 direct standard errors (the direct mean itself is known to 4.24e-05). The surrogate's own share of the reported output variance is 0.0%; the rest is the inputs' spread, which no metamodel can shrink.

### Interval coverage, measured against the direct mean

30 replicates of 64 rows each; an interval covers when it contains the large-sample direct mean (0.999451 ± 4.24e-05).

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

Specification: r1 ~ U(6.678e+06, 8.3475e+06) km, r2 ~ U(3.1623e+07, 5.2705e+07) km. One seeded run (seed base 20261132): 192 LHS design points to fit the metamodel, 1024 evaluations for the direct propagation, 8192 through the metamodel, 30 coverage replicates of 64 rows, 512 Saltelli base rows for each Sobol table. Metamodel: gp(kernel=rbf, restarts=3, all fitted). 5184 model evaluations in 1.8 s.

### Propagation: direct Monte Carlo against the metamodel

| Estimator | mean | variance | s.e. of mean | CI 95% |
|---|---|---|---|---|
| direct (1024 evals) | 3.58147 | 0.0390211 | 0.00617 | [3.56938, 3.59357] |
| surrogate-accelerated (8192 rows) | 3.57978 | 0.0413676 (param 0.0413676 + surrogate 4.95524e-10) | 0.00225 | [3.57538, 3.58419] |

The metamodel's mean sits -0.00169 from the direct mean — 0.3 direct standard errors (the direct mean itself is known to 0.00617). The surrogate's own share of the reported output variance is 0.0%; the rest is the inputs' spread, which no metamodel can shrink.

### Interval coverage, measured against the direct mean

30 replicates of 64 rows each; an interval covers when it contains the large-sample direct mean (3.58147 ± 0.00617).

| level | direct coverage | surrogate coverage | mean width (direct) | mean width (surrogate) |
|---|---|---|---|---|
| 68% | 83% | 83% | 0.099 | 0.099 |
| 95% | 93% | 93% | 0.099 | 0.099 |

### Sensitivity: Sobol indices from Saltelli's design

| input | first-order (model) | total (model) | first-order (metamodel) | total (metamodel) |
|---|---|---|---|---|
| r1 | 0.586 | 0.730 | 0.586 | 0.730 |
| r2 | -1.106 | 0.365 | -1.106 | 0.365 |

Model ranking (total, most influential first): r1, r2. Metamodel ranking: r1, r2. Rank correlation 1.000; largest disagreement 0.000 (total), 0.000 (first-order). Intervals are a row-wise bootstrap at 95% in the JSON document.

## e15.ishigami — y at fidelity closed-form

Specification: x1 ~ U(0.75, 1.25) 1, x2 ~ U(0.375, 0.625) 1, x3 ~ U(-0.3125, -0.1875) 1. One seeded run (seed base 20261133): 192 LHS design points to fit the metamodel, 1024 evaluations for the direct propagation, 8192 through the metamodel, 30 coverage replicates of 64 rows, 512 Saltelli base rows for each Sobol table. Metamodel: gp(kernel=rbf, restarts=3, all fitted). 5696 model evaluations in 0.6 s.

### Propagation: direct Monte Carlo against the metamodel

| Estimator | mean | variance | s.e. of mean | CI 95% |
|---|---|---|---|---|
| direct (1024 evals) | 2.50495 | 0.183371 | 0.0134 | [2.47872, 2.53118] |
| surrogate-accelerated (8192 rows) | 2.45786 | 0.18791 (param 0.18791 + surrogate 2.88406e-09) | 0.00479 | [2.44847, 2.46724] |

The metamodel's mean sits -0.0471 from the direct mean — 3.5 direct standard errors (the direct mean itself is known to 0.0134). The surrogate's own share of the reported output variance is 0.0%; the rest is the inputs' spread, which no metamodel can shrink.

### Interval coverage, measured against the direct mean

30 replicates of 64 rows each; an interval covers when it contains the large-sample direct mean (2.50495 ± 0.0134).

| level | direct coverage | surrogate coverage | mean width (direct) | mean width (surrogate) |
|---|---|---|---|---|
| 68% | 50% | 50% | 0.214 | 0.214 |
| 95% | 90% | 90% | 0.214 | 0.214 |

### Sensitivity: Sobol indices from Saltelli's design

| input | first-order (model) | total (model) | first-order (metamodel) | total (metamodel) |
|---|---|---|---|---|
| x1 | 0.031 | 0.037 | 0.031 | 0.037 |
| x2 | 1.121 | 0.965 | 1.121 | 0.965 |
| x3 | 0.015 | 0.000 | 0.015 | 0.000 |

Model ranking (total, most influential first): x2, x1, x3. Metamodel ranking: x2, x1, x3. Rank correlation 1.000; largest disagreement 0.000 (total), 0.000 (first-order). Intervals are a row-wise bootstrap at 95% in the JSON document.

