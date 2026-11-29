# E15-03 surrogate model registry: accuracy and calibration on the E15-01 cases

40 Latin-hypercube points per case in a window of fraction 0.25 around each contract's canonical inputs, split 75%/25% into a training pool and an untouched test set; 5-fold cross-validation inside the pool only. The five models are the default roster of `orbitopt.science.surrogates.default_models()`: a Gaussian process with an RBF kernel and one with a Matern-3/2 kernel, both with every hyperparameter fitted by marginal likelihood, and polynomial regressions with no penalty, ridge and lasso.

Coverage is how often the model's own normal interval caught the held-out truth; a *z* standard deviation near 1 says the model sized its intervals correctly, below 1 that they were too wide, above 1 that it was over-confident. `R²` uses the mean of the held-out truth as its baseline, so it is comparable across the four cases. The reference table puts the simulator's own error against its reference first: a metamodel cannot be closer to a target than the model that generated it.

Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt from git 6819482, seed base 20261129, total 24 s.

### Steady 1-D conduction, uniform source, 65-node FDM — `e15.heat-1d-steady`

Fidelity `fdm-2nd`, output `T_mid` (K), 40 Latin-hypercube points inside a window of fraction 0.25 around the reference's canonical inputs (seed 20261129, 0.003 s of model time).
Training pool 30 rows, 5-fold cross-validation inside it; independent test set 10 rows (25%), used for nothing but the test columns below; the two index sets share no row.

| model | CV RMSE | CV R² | test RMSE | test MAE | test R² | fit (s) |
| --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 0.7364 | 0.9995 | 0.3986 | 0.2174 | 0.9999 | 3.256 |
| gp(kernel=matern32, restarts=3, all fitted) | 2.861 | 0.992 | 1.789 | 1.22 | 0.997 | 2.8 |
| poly-ols(degree=2) | 0.5026 | 0.9998 | 0.331 | 0.2531 | 0.9999 | 0.01153 |
| poly-ridge(degree=3, ridge=0.001) | 6.53 | 0.9585 | 2.238 | 1.148 | 0.9953 | 0.01805 |
| poly-lasso(degree=3, lasso=0.01) | 0.5146 | 0.9997 | 0.1576 | 0.1222 | 1 | 3.955 |

Cross-validation asks what the model would do with a few more points; the test columns ask what it did with the points it was given. Both are out-of-sample; only the test set was never used for anything, including the choice of model.

| model | coverage 68% (CV) | coverage 95% (CV) | z std (CV) | coverage 95% (test) | z std (test) | mean width (test) |
| --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 53% | 80% | 1.408 | 90% | 0.9565 | 0.8599 |
| gp(kernel=matern32, restarts=3, all fitted) | 90% | 100% | 0.5001 | 100% | 0.4606 | 11.34 |
| poly-ols(degree=2) | 57% | 77% | 2.148 | 100% | 0.8573 | 1.194 |
| poly-ridge(degree=3, ridge=0.001) | 37% | 43% | 5.888 | 90% | 0.9331 | 4.644 |
| poly-lasso(degree=3, lasso=0.01) | 60% | 77% | 1.417 | 100% | 0.6298 | 0.755 |

A z standard deviation near 1 means the model's own standard deviations are the right size; coverage is then what it should be. Below 1 is over-dispersed, above 1 is over-confident.

What each model actually fitted:

| model | fitted hyperparameters |
| --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | kernel=rbf, length_scale=[4.738, 5, 5, 4.762, 5], signal_std=4.862, noise_std=0.002073, log_marginal_likelihood=73.68 |
| gp(kernel=matern32, restarts=3, all fitted) | kernel=matern32, length_scale=[5, 5, 5, 2.699, 2.442], signal_std=1.436, noise_std=0.000147, log_marginal_likelihood=39.12 |
| poly-ols(degree=2) | degree=2, penalty=none, n_terms=20, n_active=20, dof=20, residual_std=0.1693 |
| poly-ridge(degree=3, ridge=0.001) | degree=3, penalty=ridge, lambda=0.001, n_terms=55, n_active=55, dof=26.7, residual_std=0.4967 |
| poly-lasso(degree=3, lasso=0.01) | degree=3, penalty=lasso, lambda=0.01, n_terms=55, n_active=17, dof=17, residual_std=0.1491 |

Reading those rows: these are not failures, but they change what the numbers above are allowed to mean.

- gp(kernel=rbf, restarts=3, all fitted): a fitted length scale sits at its upper bound 5: the model reads that input as nearly linear across the window
- gp(kernel=matern32, restarts=3, all fitted): a fitted length scale sits at its upper bound 5: the model reads that input as nearly linear across the window
- poly-ols(degree=2): 20 fitted degrees of freedom against 24 rows per fold: the fit is nearly interpolating, so its residual scale and its intervals say little about the response between points
- poly-ridge(degree=3, ridge=0.001): 26.7043 fitted degrees of freedom against 24 rows per fold: the fit is nearly interpolating, so its residual scale and its intervals say little about the response between points

Against the contract's reference solution at its canonical inputs — the simulator's own error first, since no metamodel can be judged against a target the model itself misses:

| model | surrogate value | model value | reference | surrogate − reference | relative | model − reference | tolerance | surrogate within tolerance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 337.5 | 337.5 | 337.5 | 0.008771 | 2.6e-05 | 3.07e-12 | 4.37e-06 | no |
| gp(kernel=matern32, restarts=3, all fitted) | 338.1 | 337.5 | 337.5 | 0.6294 | 0.001865 | 3.07e-12 | 4.37e-06 | no |
| poly-ols(degree=2) | 337.4 | 337.5 | 337.5 | 0.1071 | 0.000317 | 3.07e-12 | 4.37e-06 | no |
| poly-ridge(degree=3, ridge=0.001) | 337.1 | 337.5 | 337.5 | 0.3806 | 0.001128 | 3.07e-12 | 4.37e-06 | no |
| poly-lasso(degree=3, lasso=0.01) | 337.6 | 337.5 | 337.5 | 0.07472 | 0.000221 | 3.07e-12 | 4.37e-06 | no |

The tolerance is the contract's code-verification tolerance, measured on the simulator; no metamodel fitted over a design box is expected to meet it, which is why the relative error is reported beside the raw difference and the pass column is shown for the record rather than as a gate.


### Composite quadrature of sin against the exact integral — `e15.quadrature-sine`

Fidelity `trapezoid`, output `integral` (1), 40 Latin-hypercube points inside a window of fraction 0.25 around the reference's canonical inputs (seed 20261130, 0.001 s of model time).
Training pool 30 rows, 5-fold cross-validation inside it; independent test set 10 rows (25%), used for nothing but the test columns below; the two index sets share no row.

| model | CV RMSE | CV R² | test RMSE | test MAE | test R² | fit (s) |
| --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 0.01801 | 0.9991 | 0.002751 | 0.001614 | 1 | 2.793 |
| gp(kernel=matern32, restarts=3, all fitted) | 0.04859 | 0.9936 | 0.05599 | 0.03938 | 0.9888 | 3.511 |
| poly-ols(degree=2) | 0.134 | 0.951 | 0.1088 | 0.0973 | 0.9577 | 0.008685 |
| poly-ridge(degree=3, ridge=0.001) | 0.2541 | 0.8238 | 0.1081 | 0.09335 | 0.9583 | 0.01117 |
| poly-lasso(degree=3, lasso=0.01) | 0.1755 | 0.916 | 0.154 | 0.1187 | 0.9154 | 0.2333 |

Cross-validation asks what the model would do with a few more points; the test columns ask what it did with the points it was given. Both are out-of-sample; only the test set was never used for anything, including the choice of model.

| model | coverage 68% (CV) | coverage 95% (CV) | z std (CV) | coverage 95% (test) | z std (test) | mean width (test) |
| --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 77% | 93% | 0.8691 | 100% | 0.5219 | 0.02034 |
| gp(kernel=matern32, restarts=3, all fitted) | 93% | 100% | 0.5618 | 100% | 0.861 | 0.1932 |
| poly-ols(degree=2) | 63% | 93% | 1.075 | 100% | 0.9996 | 0.438 |
| poly-ridge(degree=3, ridge=0.001) | 53% | 83% | 1.522 | 100% | 0.8259 | 0.5519 |
| poly-lasso(degree=3, lasso=0.01) | 57% | 97% | 0.9898 | 100% | 0.9106 | 0.6506 |

A z standard deviation near 1 means the model's own standard deviations are the right size; coverage is then what it should be. Below 1 is over-dispersed, above 1 is over-confident.

What each model actually fitted:

| model | fitted hyperparameters |
| --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | kernel=rbf, length_scale=[0.4775, 1.358, 5], signal_std=2.014, noise_std=0.000148, log_marginal_likelihood=73.77 |
| gp(kernel=matern32, restarts=3, all fitted) | kernel=matern32, length_scale=[0.6573, 2.23, 5], signal_std=1.14, noise_std=0.000225, log_marginal_likelihood=38.8 |
| poly-ols(degree=2) | degree=2, penalty=none, n_terms=9, n_active=9, dof=9, residual_std=0.0931 |
| poly-ridge(degree=3, ridge=0.001) | degree=3, penalty=ridge, lambda=0.001, n_terms=19, n_active=19, dof=14.69, residual_std=0.11 |
| poly-lasso(degree=3, lasso=0.01) | degree=3, penalty=lasso, lambda=0.01, n_terms=19, n_active=6, dof=6, residual_std=0.154 |

Reading those rows: these are not failures, but they change what the numbers above are allowed to mean.

- gp(kernel=rbf, restarts=3, all fitted): a fitted length scale sits at its upper bound 5: the model reads that input as nearly linear across the window
- gp(kernel=matern32, restarts=3, all fitted): a fitted length scale sits at its upper bound 5: the model reads that input as nearly linear across the window

Against the contract's reference solution at its canonical inputs — the simulator's own error first, since no metamodel can be judged against a target the model itself misses:

| model | surrogate value | model value | reference | surrogate − reference | relative | model − reference | tolerance | surrogate within tolerance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 2 | 2 | 2 | 0.000418 | 0.000209 | 0.000402 | 0.002502 | yes |
| gp(kernel=matern32, restarts=3, all fitted) | 2 | 2 | 2 | 0.000207 | 0.000104 | 0.000402 | 0.002502 | yes |
| poly-ols(degree=2) | 1.925 | 2 | 2 | 0.07495 | 0.03748 | 0.000402 | 0.002502 | no |
| poly-ridge(degree=3, ridge=0.001) | 1.913 | 2 | 2 | 0.08719 | 0.0436 | 0.000402 | 0.002502 | no |
| poly-lasso(degree=3, lasso=0.01) | 1.741 | 2 | 2 | 0.2587 | 0.1293 | 0.000402 | 0.002502 | no |

The tolerance is the contract's code-verification tolerance, measured on the simulator; no metamodel fitted over a design box is expected to meet it, which is why the relative error is reported beside the raw difference and the pass column is shown for the record rather than as a gate.


### Manufactured Poisson solve on the unit square, direct DST — `e15.poisson-unit-square`

Fidelity `dst-direct`, output `u_center` (1), 40 Latin-hypercube points inside a window of fraction 0.25 around the reference's canonical inputs (seed 20261131, 0.798 s of model time).
Training pool 30 rows, 5-fold cross-validation inside it; independent test set 10 rows (25%), used for nothing but the test columns below; the two index sets share no row.
Heads-up on that independence: 10 of the 10 test rows carry a design point that is also in the training pool — distinct rows, same point, which an integer input sampled onto few levels does. Their test columns are optimistic by that much.

| model | CV RMSE | CV R² | test RMSE | test MAE | test R² | fit (s) |
| --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 0.000614 | 0.7959 | 1.57e-13 | 1.47e-13 | 1 | 1.232 |
| gp(kernel=matern32, restarts=3, all fitted) | 0.000633 | 0.7833 | 9.63e-12 | 9.03e-12 | 1 | 1.425 |
| poly-ols(degree=2) | 0.001492 | -0.2039 | 0.001253 | 0.001206 | 0.05824 | 0.006406 |
| poly-ridge(degree=3, ridge=0.001) | 0.001547 | -0.2945 | 0.001271 | 0.00122 | 0.03027 | 0.005982 |
| poly-lasso(degree=3, lasso=0.01) | 0.001397 | -0.05649 | 0.001299 | 0.001238 | -0.01201 | 0.005626 |

Cross-validation asks what the model would do with a few more points; the test columns ask what it did with the points it was given. Both are out-of-sample; only the test set was never used for anything, including the choice of model.

| model | coverage 68% (CV) | coverage 95% (CV) | z std (CV) | coverage 95% (test) | z std (test) | mean width (test) |
| --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 97% | 100% | 0.3738 | 100% | 8.44e-07 | 7.05e-07 |
| gp(kernel=matern32, restarts=3, all fitted) | 97% | 100% | 0.4267 | 100% | 5.17e-05 | 7.05e-07 |
| poly-ols(degree=2) | 63% | 100% | 1.018 | 100% | 0.8676 | 0.005608 |
| poly-ridge(degree=3, ridge=0.001) | 57% | 100% | 1.04 | 100% | 0.8711 | 0.005679 |
| poly-lasso(degree=3, lasso=0.01) | 57% | 100% | 1.036 | 100% | 0.9495 | 0.005329 |

A z standard deviation near 1 means the model's own standard deviations are the right size; coverage is then what it should be. Below 1 is over-dispersed, above 1 is over-confident.

What each model actually fitted:

| model | fitted hyperparameters |
| --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | kernel=rbf, length_scale=[0.02], signal_std=7.945, noise_std=0.0001, log_marginal_likelihood=80.81 |
| gp(kernel=matern32, restarts=3, all fitted) | kernel=matern32, length_scale=[0.02], signal_std=1.035, noise_std=0.0001, log_marginal_likelihood=105.4 |
| poly-ols(degree=2) | degree=2, penalty=none, n_terms=2, n_active=2, dof=2, residual_std=0.001399 |
| poly-ridge(degree=3, ridge=0.001) | degree=3, penalty=ridge, lambda=0.001, n_terms=3, n_active=3, dof=2.55, residual_std=0.001411 |
| poly-lasso(degree=3, lasso=0.01) | degree=3, penalty=lasso, lambda=0.01, n_terms=3, n_active=0, dof=0, residual_std=0.00136 |

Reading those rows: these are not failures, but they change what the numbers above are allowed to mean.

- gp(kernel=rbf, restarts=3, all fitted): a fitted length scale sits at its lower bound 0.02: the model reads that input as rougher than this design resolves, so its cross-validation score is the pessimistic one
- gp(kernel=rbf, restarts=3, all fitted): the fitted noise is at its lower bound, as it must be for a deterministic simulator: the predictive interval is then the response surface's own
- gp(kernel=matern32, restarts=3, all fitted): a fitted length scale sits at its lower bound 0.02: the model reads that input as rougher than this design resolves, so its cross-validation score is the pessimistic one
- gp(kernel=matern32, restarts=3, all fitted): the fitted noise is at its lower bound, as it must be for a deterministic simulator: the predictive interval is then the response surface's own
- poly-lasso(degree=3, lasso=0.01): the lasso kept no term: the penalty exceeds the signal this design can see, and the reported residual scale is that of the mean alone

Against the contract's reference solution at its canonical inputs — the simulator's own error first, since no metamodel can be judged against a target the model itself misses:

| model | surrogate value | model value | reference | surrogate − reference | relative | model − reference | tolerance | surrogate within tolerance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 1.001 | 1.001 | 1 | 0.000804 | 0.000804 | 0.000804 | 0.04 | yes |
| gp(kernel=matern32, restarts=3, all fitted) | 1.001 | 1.001 | 1 | 0.000804 | 0.000804 | 0.000804 | 0.04 | yes |
| poly-ols(degree=2) | 0.9997 | 1.001 | 1 | 0.000253 | 0.000253 | 0.000804 | 0.04 | yes |
| poly-ridge(degree=3, ridge=0.001) | 0.9998 | 1.001 | 1 | 0.000249 | 0.000249 | 0.000804 | 0.04 | yes |
| poly-lasso(degree=3, lasso=0.01) | 0.9996 | 1.001 | 1 | 0.000351 | 0.000351 | 0.000804 | 0.04 | yes |

The tolerance is the contract's code-verification tolerance, measured on the simulator; no metamodel fitted over a design box is expected to meet it, which is why the relative error is reported beside the raw difference and the pass column is shown for the record rather than as a gate.


### Degree-5 metamodel for Hohmann delta-v, exact reference — `e15.surrogate-hohmann-dv`

Fidelity `polyfit-5`, output `dv_total` (km/s), 40 Latin-hypercube points inside a window of fraction 0.25 around the reference's canonical inputs (seed 20261132, 0.000 s of model time).
Training pool 30 rows, 5-fold cross-validation inside it; independent test set 10 rows (25%), used for nothing but the test columns below; the two index sets share no row.

| model | CV RMSE | CV R² | test RMSE | test MAE | test R² | fit (s) |
| --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 0.000117 | 1 | 8.03e-05 | 3.48e-05 | 1 | 2.267 |
| gp(kernel=matern32, restarts=3, all fitted) | 0.003339 | 0.9996 | 0.009124 | 0.004077 | 0.9978 | 1.748 |
| poly-ols(degree=2) | 0.003175 | 0.9997 | 0.0032 | 0.002747 | 0.9997 | 0.006933 |
| poly-ridge(degree=3, ridge=0.001) | 0.006669 | 0.9985 | 0.004618 | 0.003743 | 0.9994 | 0.006255 |
| poly-lasso(degree=3, lasso=0.01) | 0.02889 | 0.9724 | 0.03971 | 0.02368 | 0.9583 | 0.009279 |

Cross-validation asks what the model would do with a few more points; the test columns ask what it did with the points it was given. Both are out-of-sample; only the test set was never used for anything, including the choice of model.

| model | coverage 68% (CV) | coverage 95% (CV) | z std (CV) | coverage 95% (test) | z std (test) | mean width (test) |
| --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 67% | 97% | 0.915 | 100% | 0.2027 | 0.000566 |
| gp(kernel=matern32, restarts=3, all fitted) | 93% | 100% | 0.3877 | 100% | 0.5919 | 0.01774 |
| poly-ols(degree=2) | 57% | 87% | 1.161 | 100% | 0.9977 | 0.01119 |
| poly-ridge(degree=3, ridge=0.001) | 67% | 87% | 1.34 | 100% | 0.7438 | 0.02012 |
| poly-lasso(degree=3, lasso=0.01) | 73% | 93% | 1.068 | 80% | 1.202 | 0.106 |

A z standard deviation near 1 means the model's own standard deviations are the right size; coverage is then what it should be. Below 1 is over-dispersed, above 1 is over-confident.

What each model actually fitted:

| model | fitted hyperparameters |
| --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | kernel=rbf, length_scale=[4.426, 1.3], signal_std=20.65, noise_std=0.000282, log_marginal_likelihood=145.1 |
| gp(kernel=matern32, restarts=3, all fitted) | kernel=matern32, length_scale=[5, 5], signal_std=3.203, noise_std=0.0001, log_marginal_likelihood=77.98 |
| poly-ols(degree=2) | degree=2, penalty=none, n_terms=5, n_active=5, dof=5, residual_std=0.002399 |
| poly-ridge(degree=3, ridge=0.001) | degree=3, penalty=ridge, lambda=0.001, n_terms=9, n_active=9, dof=7.517, residual_std=0.003698 |
| poly-lasso(degree=3, lasso=0.01) | degree=3, penalty=lasso, lambda=0.01, n_terms=9, n_active=2, dof=2, residual_std=0.02571 |

Reading those rows: these are not failures, but they change what the numbers above are allowed to mean.

- gp(kernel=matern32, restarts=3, all fitted): a fitted length scale sits at its upper bound 5: the model reads that input as nearly linear across the window
- gp(kernel=matern32, restarts=3, all fitted): the fitted noise is at its lower bound, as it must be for a deterministic simulator: the predictive interval is then the response surface's own

Against the contract's reference solution at its canonical inputs — the simulator's own error first, since no metamodel can be judged against a target the model itself misses:

| model | surrogate value | model value | reference | surrogate − reference | relative | model − reference | tolerance | surrogate within tolerance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 3.891 | 3.891 | 3.893 | 0.001505 | 0.000387 | 0.001461 | 0.05893 | yes |
| gp(kernel=matern32, restarts=3, all fitted) | 3.89 | 3.891 | 3.893 | 0.002385 | 0.000613 | 0.001461 | 0.05893 | yes |
| poly-ols(degree=2) | 3.891 | 3.891 | 3.893 | 0.001957 | 0.000503 | 0.001461 | 0.05893 | yes |
| poly-ridge(degree=3, ridge=0.001) | 3.885 | 3.891 | 3.893 | 0.007279 | 0.00187 | 0.001461 | 0.05893 | yes |
| poly-lasso(degree=3, lasso=0.01) | 3.844 | 3.891 | 3.893 | 0.0487 | 0.01251 | 0.001461 | 0.05893 | yes |

The tolerance is the contract's code-verification tolerance, measured on the simulator; no metamodel fitted over a design box is expected to meet it, which is why the relative error is reported beside the raw difference and the pass column is shown for the record rather than as a gate.


