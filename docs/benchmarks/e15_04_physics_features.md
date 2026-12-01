# E15-04 physics-informed features: paired against the raw inputs

40 Latin-hypercube points per case per seed in the window each feature set was derived over (fraction 0.25 of the distance from each contract's canonical inputs to its declared bounds), split 75%/25% into a training pool and an untouched test set, 5-fold cross-validation inside the pool only, 3 seeds per case. Both arms are the same rows: the raw arm is fitted in the contract's own inputs, the physics arm in the features registered for that output in `orbitopt.science.physics_features`, its target inverted back to the contract's unit before scoring. The 5 models are the default roster of `orbitopt.science.surrogates.default_models()`.

Every difference is `physics - raw`, so a negative median means the physics arm was better. The headline test is grouped (E15C-06): the mean difference per prior run — one model, one seed, one shared master sample — sign-flip tested with a bootstrap interval over runs, stated per case below. The Wilcoxon p-values are the older pooled statistic, two-sided signed-rank tests over the pooled paired differences of all 5 models: per-fold for the cross-validated RMSE, per held-out point for the out-of-fold absolute error; folds and points of one fit are correlated, so they are reported as descriptive only. *Violations* counts the probes across every model and seed whose residual exceeded the constraint's tolerance, and *unexplained* the subset the model's own 95 % interval did not span — a model that admits it is unsure where the physics is broken is a different failure from one that asserts it. Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt from git 0217128, seed base 20261129, total 384 s.

## The four cases at a glance

| case | output (unit) | features | fold pairs | median CV RMSE Δ | Wilcoxon p | verdict | out-of-fold points | median \|err\| Δ | OOF p | violations raw | violations physics | unexplained raw | unexplained physics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `e15.heat-1d-steady` | `flux_left` (W/m^2) | `conduction_flux`, `generation_flux` | 75 | -57.94 | 5.28e-14 | better | 450 | -38.18 | 4.65e-75 | 145 | 4 | 29 | 0 |
| `e15.quadrature-sine` | `integral` (1) | `exact_integral`, `maclaurin_correction` | 75 | -0.1064 | 5.28e-14 | better | 450 | -0.04747 | 5.53e-75 | 133 | 0 | 0 | 0 |
| `e15.poisson-unit-square` | `u_center` (1) | `node_value`, `h_squared` | 75 | -0.0008729 | 2.7e-11 | better | 450 | -0.0005929 | 5.3e-34 | 43 | 0 | 0 | 0 |
| `e15.surrogate-hohmann-dv` | `dv_total` (km/s) | `log_ratio` | 75 | -0.000523 | 0.168 | no difference at this sample size | 450 | -0.0001265 | 0.000189 | 9 | 0 | 0 | 0 |

Each study follows: its features and the argument for each, the paired accuracy tables, and what each constraint claims and where that claim comes from.

### Steady 1-D conduction, uniform source, 65-node FDM — `e15.heat-1d-steady`

Fidelity `fdm-2nd`, output `flux_left` (W/m^2), 40 shared design points per seed inside a window of fraction 0.25 around the reference's canonical inputs, seeds 20261129, 20261130, 20261131, 5-fold cross-validation inside a training pool held out from a 25% test set.

Both arms are fitted to the *same rows*: the physics arm is the raw sample re-expressed in the features below, never a second sample, so every difference below is a difference at the same sample size. The folds are shared too, fold for fold.

#### The features

| feature | kind | expression | dimension | why | provenance |
| --- | --- | --- | --- | --- | --- |
| `conduction_flux` | conservation | `k * (T0 - T1) / L` | W/m^2 | the conductive part of the steady one-dimensional balance: the flux the wall carries when the two faces are held at T0 and T1 and nothing is generated inside it | steady heat equation d/dx(k dT/dx) = -q integrated twice and superposed; verified against the contract's fdm-2nd fidelity to 1e-9 W/m^2 at the window's corners |
| `generation_flux` | conservation | `q * L` | W/m^2 | the total heat generated per unit wall area, which the steady balance sends out through the two faces in proportions that depend only on the face temperatures; the flux is exactly half of it when the faces are equal | integral form of the same balance: flux_left + flux_right + q*L = 0; exact for every quadratic temperature profile the discretisation reproduces |

The target is fitted as `y` (dimension as declared: the contract's output as observed, neither scaled nor shifted); predictions are inverted back to W/m^2 before any error below is computed.

Notes on this set: modelled on the left-wall flux rather than the contract's first output T_mid, because the flux is exactly linear in these two columns while the mid-plane temperature is not; the two features are the terms of one balance, so a violation of the balance shows up as a disagreement between them

#### Accuracy, paired

Headline (E15C-06): over 15 paired runs — the unit of independence is one paired run: one model, one seed, one shared master sample and fold assignment — the grouped tests count runs, the pooled Wilcoxon counts their folds and points — the mean fold-RMSE difference (physics − raw) is -72.66 W/m^2 [-82.95, -62.63] (bootstrap over runs), sign-flip p = 1.000e-04 → better. Per-point version over the same runs: mean -56.63 W/m^2 [-64.45, -49.13], p = 1.000e-04 → better.

For continuity with E15-04: pooled over 75 fold pairs the median difference (physics − raw) is -57.94 W/m^2, Wilcoxon p = 5.280e-14; pooled over 450 out-of-fold points the median absolute-error difference is -38.18 W/m^2, p = 4.650e-75. These pooled p-values treat every fold and point as independent and are reported as descriptive only — the grouped test above is the one to quote. The physics arm won 75 of 75 fold pairs on RMSE.

| model | seed | CV RMSE raw | CV RMSE physics | fold Δ | fold p | OOF \|err\| Δ | OOF p | test RMSE raw | test RMSE physics | fit raw (s) | fit physics (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 20261129 | 84.92 | 0.08497 | -96.65 | 0.0625 | -40.08 | 1.863e-09 | 21.53 | 9.596e-04 | 9.325 | 5.035 |
| gp(kernel=matern32, restarts=3, all fitted) | 20261129 | 121.6 | 16.21 | -60.17 | 0.0625 | -19.48 | 4.657e-08 | 33.49 | 0.5828 | 5.881 | 6.051 |
| poly-ols(degree=2) | 20261129 | 90.14 | 4.055e-11 | -100.3 | 0.0625 | -39.71 | 1.863e-09 | 56.26 | 2.878e-11 | 0.05913 | 0.02742 |
| poly-ridge(degree=3, ridge=0.001) | 20261129 | 100.1 | 6.3 | -53.69 | 0.0625 | -48.7 | 1.863e-09 | 75.05 | 1.893 | 0.04159 | 0.007837 |
| poly-lasso(degree=3, lasso=0.01) | 20261129 | 61.95 | 0.01754 | -62.01 | 0.0625 | -43.27 | 1.863e-09 | 50.39 | 0.009059 | 16.95 | 0.5073 |
| gp(kernel=rbf, restarts=3, all fitted) | 20261130 | 58.15 | 0.01814 | -50.83 | 0.0625 | -26.96 | 1.863e-09 | 22.51 | 0.01868 | 15.73 | 9.12 |
| gp(kernel=matern32, restarts=3, all fitted) | 20261130 | 91.9 | 7.496 | -55.53 | 0.0625 | -52.78 | 1.863e-09 | 34.27 | 2.114 | 13.39 | 7.294 |
| poly-ols(degree=2) | 20261130 | 117.6 | 4.444e-11 | -113.2 | 0.0625 | -64.66 | 1.863e-09 | 26.92 | 3.025e-11 | 0.1029 | 0.03337 |
| poly-ridge(degree=3, ridge=0.001) | 20261130 | 116.9 | 5.151 | -87.04 | 0.0625 | -36.77 | 3.725e-09 | 38.04 | 6.187 | 0.1292 | 0.03746 |
| poly-lasso(degree=3, lasso=0.01) | 20261130 | 60.15 | 0.01474 | -57.94 | 0.0625 | -40.54 | 1.863e-09 | 21.31 | 0.01347 | 15.88 | 0.1104 |
| gp(kernel=rbf, restarts=3, all fitted) | 20261131 | 42.97 | 0.2356 | -23 | 0.0625 | -18.97 | 1.863e-09 | 34.85 | 9.891e-04 | 8.107 | 4.469 |
| gp(kernel=matern32, restarts=3, all fitted) | 20261131 | 98 | 22.74 | -62.45 | 0.0625 | -26.23 | 5.588e-09 | 32.57 | 0.492 | 18.2 | 8.824 |
| poly-ols(degree=2) | 20261131 | 48.18 | 4.511e-11 | -48.24 | 0.0625 | -37.24 | 1.863e-09 | 73.82 | 6.142e-11 | 0.08936 | 0.02635 |
| poly-ridge(degree=3, ridge=0.001) | 20261131 | 108.7 | 13.3 | -96.55 | 0.0625 | -52.91 | 3.539e-08 | 88.74 | 2.283 | 0.05334 | 0.02075 |
| poly-lasso(degree=3, lasso=0.01) | 20261131 | 51.92 | 0.01542 | -52.78 | 0.0625 | -35.05 | 1.863e-09 | 66.06 | 0.01218 | 26.7 | 0.2293 |

#### Physical consistency of the predictions

Every constraint is asked of both arms by the same probe rows — the training designs — and scored in the output's unit. *explained* is the subset of violations a model's own 95 % interval spans: a model that says it is unsure where the physics is being broken is not the failure mode here.

| constraint | kind | probes | raw violations | raw explained | physics violations | physics explained | worst residual raw | worst residual physics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wall-balance | conservation | 440 | 134 | 105 | 4 | 4 | 259.7 | 31.03 |
| flux-falls-with-generation | monotonicity | 900 | 11 | 11 | 0 | 0 | 17.15 | 0 |

What each constraint claims, and where that claim comes from:

| constraint | kind | statement | provenance | tolerance |
| --- | --- | --- | --- | --- |
| wall-balance | conservation | at one design and the same design with T0 and T1 interchanged, the two left-wall fluxes sum to -q*L (W/m^2), because what leaves the left face of one is what enters the right face of the other, and the generation must leave somewhere | integral of the steady balance over the wall; measured on the contract's own simulator at the window's corners, residual 1.4e-10 W/m^2 | 1e-06 absolute + 0.01 relative |
| flux-falls-with-generation | monotonicity | raising the volumetric source q at fixed L lowers the left-wall flux: more heat generated inside the wall leaves through the right face, so flux_left moves downwards | d flux_left / d q = -L/2 exactly; the window's smallest L is 0.75 m and a 5% step in q is 25 W/m^3, so the physics guarantees a drop of at least 9.38 W/m^2, and the 2.5 W/m^2 tolerance below is a quarter of that guarantee | 2.5 absolute + 0 relative |

Across the study: the raw arm violated 145 of 670 probes (29 not covered by its own interval), the physics arm 4 of 670 (0 unexplained).



### Composite quadrature of sin against the exact integral — `e15.quadrature-sine`

Fidelity `trapezoid`, output `integral` (1), 40 shared design points per seed inside a window of fraction 0.25 around the reference's canonical inputs, seeds 20261132, 20261133, 20261134, 5-fold cross-validation inside a training pool held out from a 25% test set.

Both arms are fitted to the *same rows*: the physics arm is the raw sample re-expressed in the features below, never a second sample, so every difference below is a difference at the same sample size. The folds are shared too, fold for fold.

#### The features

| feature | kind | expression | dimension | why | provenance |
| --- | --- | --- | --- | --- | --- |
| `exact_integral` | asymptotics | `cos(a) - cos(b)` | 1 | the n -> infinity limit of the composite trapezoid rule, which the fitted response must approach as n grows; every panel-count response is a perturbation of it | antiderivative of sin over [a, b]; the contract's own analytical reference is the same expression at its canonical inputs |
| `maclaurin_correction` | asymptotics | `(cos(a) - cos(b)) * (b - a)^2 / n^2` | 1 | the leading discretisation error of the trapezoid rule is h^2/12 * (f'(b) - f'(a)), and for f = sin that is exactly -1/12 times this column, so the fitted response is the exact integral less this column over twelve plus O(n^-4) | Euler-Maclaurin summation formula, first correction term; residual against the contract's trapezoid fidelity is 1.2e-7 in absolute value over 40 random designs in the window |

The target is fitted as `y` (dimension as declared: the contract's output as observed, neither scaled nor shifted); predictions are inverted back to 1 before any error below is computed.

Notes on this set: the window's b range straddles pi, so the integral is not monotone in b across the whole box; the monotonicity constraint says so and restricts itself to b <= pi instead of reporting a false violation

#### Accuracy, paired

Headline (E15C-06): over 15 paired runs — the unit of independence is one paired run: one model, one seed, one shared master sample and fold assignment — the grouped tests count runs, the pooled Wilcoxon counts their folds and points — the mean fold-RMSE difference (physics − raw) is -0.1146 1 [-0.1547, -0.07474] (bootstrap over runs), sign-flip p = 1.000e-04 → better. Per-point version over the same runs: mean -0.08718 1 [-0.117, -0.05687], p = 1.000e-04 → better.

For continuity with E15-04: pooled over 75 fold pairs the median difference (physics − raw) is -0.1064 1, Wilcoxon p = 5.280e-14; pooled over 450 out-of-fold points the median absolute-error difference is -0.04747 1, p = 5.529e-75. These pooled p-values treat every fold and point as independent and are reported as descriptive only — the grouped test above is the one to quote. The physics arm won 75 of 75 fold pairs on RMSE.

| model | seed | CV RMSE raw | CV RMSE physics | fold Δ | fold p | OOF \|err\| Δ | OOF p | test RMSE raw | test RMSE physics | fit raw (s) | fit physics (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 20261132 | 0.01894 | 1.803e-05 | -0.005365 | 0.0625 | -0.004836 | 1.863e-09 | 0.008034 | 1.779e-06 | 3.563 | 4.756 |
| gp(kernel=matern32, restarts=3, all fitted) | 20261132 | 0.06967 | 0.00424 | -0.02315 | 0.0625 | -0.0183 | 1.863e-08 | 0.08236 | 0.003123 | 13.96 | 7.479 |
| poly-ols(degree=2) | 20261132 | 0.1181 | 4.287e-09 | -0.1044 | 0.0625 | -0.05906 | 1.863e-09 | 0.1526 | 3.471e-09 | 0.007096 | 0.008058 |
| poly-ridge(degree=3, ridge=0.001) | 20261132 | 0.2566 | 0.006022 | -0.1711 | 0.0625 | -0.09969 | 1.863e-09 | 0.2216 | 0.01119 | 0.007492 | 0.007024 |
| poly-lasso(degree=3, lasso=0.01) | 20261132 | 0.1619 | 0.01136 | -0.1372 | 0.0625 | -0.1098 | 5.588e-09 | 0.1792 | 0.01233 | 0.1323 | 0.009896 |
| gp(kernel=rbf, restarts=3, all fitted) | 20261133 | 0.006864 | 6.530e-05 | -0.003612 | 0.0625 | -0.002942 | 1.863e-09 | 0.002175 | 2.351e-06 | 5.448 | 4.543 |
| gp(kernel=matern32, restarts=3, all fitted) | 20261133 | 0.04139 | 0.00501 | -0.03893 | 0.0625 | -0.01925 | 3.725e-09 | 0.03891 | 4.909e-04 | 7.185 | 6.754 |
| poly-ols(degree=2) | 20261133 | 0.1347 | 2.860e-09 | -0.121 | 0.0625 | -0.08858 | 1.863e-09 | 0.1582 | 4.977e-09 | 0.007098 | 0.007735 |
| poly-ridge(degree=3, ridge=0.001) | 20261133 | 0.241 | 0.006942 | -0.2334 | 0.0625 | -0.07764 | 1.863e-09 | 0.2584 | 0.002988 | 0.007794 | 0.007504 |
| poly-lasso(degree=3, lasso=0.01) | 20261133 | 0.1779 | 0.01067 | -0.1408 | 0.0625 | -0.141 | 1.863e-09 | 0.1862 | 0.009664 | 0.3774 | 0.008868 |
| gp(kernel=rbf, restarts=3, all fitted) | 20261134 | 0.01709 | 3.484e-05 | -0.01714 | 0.0625 | -0.004222 | 3.725e-09 | 0.003473 | 1.012e-05 | 6.848 | 5.02 |
| gp(kernel=matern32, restarts=3, all fitted) | 20261134 | 0.05844 | 0.001418 | -0.04771 | 0.0625 | -0.01657 | 1.863e-09 | 0.04241 | 0.00155 | 8.835 | 8.582 |
| poly-ols(degree=2) | 20261134 | 0.1226 | 1.895e-09 | -0.1104 | 0.0625 | -0.06117 | 1.863e-09 | 0.09339 | 7.414e-09 | 0.009671 | 0.009795 |
| poly-ridge(degree=3, ridge=0.001) | 20261134 | 0.2582 | 0.005498 | -0.1697 | 0.0625 | -0.091 | 3.725e-09 | 0.1341 | 0.004337 | 0.01136 | 0.0125 |
| poly-lasso(degree=3, lasso=0.01) | 20261134 | 0.2234 | 0.01033 | -0.201 | 0.0625 | -0.1518 | 1.863e-09 | 0.1628 | 0.01193 | 0.5255 | 0.01206 |

#### Physical consistency of the predictions

Every constraint is asked of both arms by the same probe rows — the training designs — and scored in the output's unit. *explained* is the subset of violations a model's own 95 % interval spans: a model that says it is unsure where the physics is being broken is not the failure mode here.

| constraint | kind | probes | raw violations | raw explained | physics violations | physics explained | worst residual raw | worst residual physics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sine-amplitude-bound | bound | 900 | 3 | 3 | 0 | 0 | 0.09903 | 0 |
| integral-grows-with-upper-limit | monotonicity | 470 | 0 | 0 | 0 | 0 | 0.00512 | 0 |
| converges-to-exact-integral | asymptotics | 480 | 130 | 130 | 0 | 0 | 0.3104 | 0.002383 |

What each constraint claims, and where that claim comes from:

| constraint | kind | statement | provenance | tolerance |
| --- | --- | --- | --- | --- |
| sine-amplitude-bound | bound | |integral| <= |b - a|: the trapezoid sum weights node values by positive panel widths that sum to less than |b - a|, and |sin| never exceeds one | |sin| <= 1 and the trapezoid weights h*(1, 2, ..., 2, 1)/2 with h = (b - a)/n | 0 absolute + 0 relative |
| integral-grows-with-upper-limit | monotonicity | raising the upper limit b while a is held fixed raises the integral, for b up to pi where the integrand is still positive; past pi the accumulated area turns back, so probes that cross pi are not asked | d/da..db of the exact integral is -cos(b), which is at least +0.707 over the window's b range; a 5% step in b is 0.0785 rad, so the guarantee is a rise of at least 0.055 and the tolerance is a quarter of it | 0.015 absolute + 0 relative |
| converges-to-exact-integral | asymptotics | with a and b held, taking 16 more panels must land the prediction closer to cos(a) - cos(b) than it already was, because the trapezoid error is O(n^-2) and its sign is fixed by the endpoint derivatives over this window | composite trapezoid error -h^2/12 * (f'(b) - f'(a)) with O(h^4) remainder; the step is a sixteenth of the window's n range so the pair spans a real refinement. The absolute floor is 0.25% of the canonical integral: the relative tolerance alone is a fraction of how far the coarser prediction still sits from the limit, so it shrinks to nothing as a model gets accurate, and a residual of 5e-4 would be called a violation of a claim that is true to within rounding. Raw-arm residuals here run to 0.12, twenty times the floor | 0.005 absolute + 0.05 relative |

Across the study: the raw arm violated 133 of 925 probes (0 not covered by its own interval), the physics arm 0 of 925 (0 unexplained).



### Manufactured Poisson solve on the unit square, direct DST — `e15.poisson-unit-square`

Fidelity `dst-direct`, output `u_center` (1), 40 shared design points per seed inside a window of fraction 0.25 around the reference's canonical inputs, seeds 20261135, 20261136, 20261137, 5-fold cross-validation inside a training pool held out from a 25% test set.

Both arms are fitted to the *same rows*: the physics arm is the raw sample re-expressed in the features below, never a second sample, so every difference below is a difference at the same sample size. The folds are shared too, fold for fold.

#### The features

| feature | kind | expression | dimension | why | provenance |
| --- | --- | --- | --- | --- | --- |
| `node_value` | symmetry | `1 if n is odd else cos(pi / (2 * (n + 1)))^2` | 1 | what the exact solution sin(pi*x) sin(pi*y) is worth at the node the output samples. With an odd n the grid is reflection-symmetric about the centre and has a node exactly on the peak, so that node is worth 1; with an even n the nearest nodes straddle the peak and are worth cos^2(pi*h/2) each. The output's sawtooth in n is this symmetry change, and this column carries it | the contract's own reference solution evaluated at the sampled node x = y = 0.5 (odd n) or x = y = 0.5 -+ h/2 (even n), with h = 1 / (n + 1) |
| `h_squared` | asymptotics | `(1 / (n + 1))^2` | 1 | the second-order discretisation's own small parameter: the discrete solution differs from the manufactured one by this times a bounded factor, so with node_value fixing where the node sits this column fixes the rest | the measured defect is 0.82 * h^2 across the whole window to two significant figures, at both parities: the coefficient is the discrete eigenvalue's own O(h^2) error |

The target is fitted as `y` (dimension as declared: the contract's output as observed, neither scaled nor shifted); predictions are inverted back to 1 before any error below is computed.

Notes on this set: the raw response is a sawtooth in n and no polynomial of it is honest; the parity of n is a symmetry property of the grid, which is why node_value is registered as a symmetry feature and the convergence constraint steps by two

#### Accuracy, paired

Headline (E15C-06): over 15 paired runs — the unit of independence is one paired run: one model, one seed, one shared master sample and fold assignment — the grouped tests count runs, the pooled Wilcoxon counts their folds and points — the mean fold-RMSE difference (physics − raw) is -8.840e-04 1 [-0.001197, -5.813e-04] (bootstrap over runs), sign-flip p = 6.000e-04 → better. Per-point version over the same runs: mean -7.362e-04 1 [-0.001055, -4.376e-04], p = 6.000e-04 → better.

For continuity with E15-04: pooled over 75 fold pairs the median difference (physics − raw) is -8.729e-04 1, Wilcoxon p = 2.697e-11; pooled over 450 out-of-fold points the median absolute-error difference is -5.929e-04 1, p = 5.302e-34. These pooled p-values treat every fold and point as independent and are reported as descriptive only — the grouped test above is the one to quote. The physics arm won 56 of 75 fold pairs on RMSE.

| model | seed | CV RMSE raw | CV RMSE physics | fold Δ | fold p | OOF \|err\| Δ | OOF p | test RMSE raw | test RMSE physics | fit raw (s) | fit physics (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 20261135 | 4.621e-04 | 2.876e-08 | -3.947e-04 | 0.125 | 5.370e-09 | 0.05708 | 6.238e-04 | 2.823e-09 | 3.905 | 2.856 |
| gp(kernel=matern32, restarts=3, all fitted) | 20261135 | 4.749e-04 | 2.045e-06 | -3.998e-04 | 0.125 | 5.317e-11 | 0.1204 | 6.490e-04 | 3.649e-10 | 4.748 | 2.87 |
| poly-ols(degree=2) | 20261135 | 0.001502 | 2.142e-10 | -0.001536 | 0.0625 | -0.001299 | 1.729e-06 | 0.001303 | 3.867e-10 | 0.005486 | 0.009384 |
| poly-ridge(degree=3, ridge=0.001) | 20261135 | 0.001463 | 8.632e-07 | -0.001526 | 0.0625 | -0.001237 | 1.729e-06 | 0.001318 | 7.046e-07 | 0.005573 | 0.007871 |
| poly-lasso(degree=3, lasso=0.01) | 20261135 | 0.001465 | 0.001465 | 0 | — | 0 | — | 0.001159 | 0.001159 | 0.004805 | 0.008325 |
| gp(kernel=rbf, restarts=3, all fitted) | 20261136 | 7.626e-04 | 1.108e-07 | -6.039e-04 | 0.125 | 4.045e-09 | 0.3709 | 3.887e-04 | 5.108e-09 | 3.178 | 3.865 |
| gp(kernel=matern32, restarts=3, all fitted) | 20261136 | 7.888e-04 | 7.483e-06 | -6.239e-04 | 0.125 | 2.971e-11 | 0.3933 | 4.068e-04 | 1.023e-06 | 3.706 | 3.686 |
| poly-ols(degree=2) | 20261136 | 0.001535 | 2.397e-10 | -0.001496 | 0.0625 | -0.001448 | 1.729e-06 | 0.001294 | 6.197e-11 | 0.005749 | 0.008757 |
| poly-ridge(degree=3, ridge=0.001) | 20261136 | 0.001586 | 1.307e-06 | -0.001472 | 0.0625 | -0.001466 | 1.729e-06 | 0.001322 | 8.254e-07 | 0.004796 | 0.01378 |
| poly-lasso(degree=3, lasso=0.01) | 20261136 | 0.001385 | 0.001385 | 0 | — | 0 | — | 0.001229 | 0.001229 | 0.01035 | 0.01914 |
| gp(kernel=rbf, restarts=3, all fitted) | 20261137 | 9.533e-04 | 1.153e-07 | -8.729e-04 | 0.0625 | 2.073e-09 | 0.102 | 9.114e-12 | 1.523e-08 | 4.961 | 2.873 |
| gp(kernel=matern32, restarts=3, all fitted) | 20261137 | 9.829e-04 | 2.646e-05 | -8.912e-04 | 0.0625 | 7.194e-14 | 0.08586 | 8.094e-12 | 9.812e-11 | 4.137 | 5.181 |
| poly-ols(degree=2) | 20261137 | 0.00171 | 2.373e-10 | -0.001387 | 0.0625 | -0.00122 | 1.730e-06 | 0.001352 | 1.609e-10 | 0.01445 | 0.0373 |
| poly-ridge(degree=3, ridge=0.001) | 20261137 | 0.001756 | 2.037e-06 | -0.00139 | 0.0625 | -0.001277 | 1.730e-06 | 0.001371 | 7.765e-07 | 0.008615 | 0.008377 |
| poly-lasso(degree=3, lasso=0.01) | 20261137 | 0.001382 | 0.001382 | 0 | — | 0 | — | 0.001359 | 0.001359 | 0.004797 | 0.02665 |

Heads-up on the test columns: up to 10 test rows per seed sit on a design point that is also in the training pool — distinct rows, same point, which an integer input sampled onto few levels does. Both arms are inflated by exactly that much, so the differences above stand while the absolute test numbers are optimistic.

#### Physical consistency of the predictions

Every constraint is asked of both arms by the same probe rows — the training designs — and scored in the output's unit. *explained* is the subset of violations a model's own 95 % interval spans: a model that says it is unsure where the physics is being broken is not the failure mode here.

| constraint | kind | probes | raw violations | raw explained | physics violations | physics explained | worst residual raw | worst residual physics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| discrete-maximum-principle | bound | 900 | 0 | 0 | 0 | 0 | 0 | 0 |
| converges-to-one | asymptotics | 760 | 43 | 43 | 0 | 0 | 2.432e-04 | 0 |

What each constraint claims, and where that claim comes from:

| constraint | kind | statement | provenance | tolerance |
| --- | --- | --- | --- | --- |
| discrete-maximum-principle | bound | 0 < u_center <= 1.002: the forcing is non-positive with zero Dirichlet data, so the discrete solution is positive by the maximum principle, and the node it samples cannot exceed the continuous maximum of 1 by more than the discretisation's own eigenvalue defect | discrete maximum principle for an M-matrix; the margin is measured, not guessed - the simulator's own worst value over the window is 1.00122 at the coarsest odd grid, against a bound of 1.002 | 0 absolute + 0 relative |
| converges-to-one | asymptotics | adding two nodes must bring the centre value closer to 1 than it was. The step is two, not one, because one node changes which node is sampled and that is a different experiment; with the parity held the method is second-order and monotone | measured on the simulator over the window's grid levels: |u_center - 1| falls monotonically within each parity class, from 1.22e-3 at n = 25 to 5.14e-4 at n = 39 on the odd branch and from 2.63e-3 at n = 24 to 1.08e-3 at n = 38 on the even branch | 0 absolute + 0.25 relative |

Across the study: the raw arm violated 43 of 830 probes (0 not covered by its own interval), the physics arm 0 of 830 (0 unexplained).



### Degree-5 metamodel for Hohmann delta-v, exact reference — `e15.surrogate-hohmann-dv`

Fidelity `polyfit-5`, output `dv_total` (km/s), 40 shared design points per seed inside a window of fraction 0.25 around the reference's canonical inputs, seeds 20261138, 20261139, 20261140, 5-fold cross-validation inside a training pool held out from a 25% test set.

Both arms are fitted to the *same rows*: the physics arm is the raw sample re-expressed in the features below, never a second sample, so every difference below is a difference at the same sample size. The folds are shared too, fold for fold.

#### The features

| feature | kind | expression | dimension | why | provenance |
| --- | --- | --- | --- | --- | --- |
| `log_ratio` | dimensionless-group | `log10(r2 / r1)` | 1 | the transfer is a function of the two radii only through their ratio once the speed scale is taken out, so the ratio - in log, because the physics is a power law in it and the window spans a factor two - is the whole design space | the contract's metamodel is itself a degree-5 polynomial in log10(r2/r1), and the Hohmann formula it stands in for is homogeneous of degree -1/2 in length |

The target is fitted as `dv_total / sqrt(mu / r1)` (dimension 1: dividing the total delta-v by the circular speed at the initial radius strips the problem's only remaining velocity scale, which leaves a number that depends on nothing but the ratio; fitted raw, the same response still carries a sqrt(1/r1) the design matrix cannot express); predictions are inverted back to km/s before any error below is computed.

Notes on this set: one feature and one response scaling, taken from the problem's homogeneity: the metamodel is a function of the ratio alone once the circular speed is divided out, so any second input column would only be variance

#### Accuracy, paired

Headline (E15C-06): over 15 paired runs — the unit of independence is one paired run: one model, one seed, one shared master sample and fold assignment — the grouped tests count runs, the pooled Wilcoxon counts their folds and points — the mean fold-RMSE difference (physics − raw) is 0.008627 km/s [-0.001416, 0.01903] (bootstrap over runs), sign-flip p = 0.2467 → no difference at this sample size. Per-point version over the same runs: mean 0.007757 km/s [-0.001166, 0.01703], p = 0.2467 → no difference at this sample size.

For continuity with E15-04: pooled over 75 fold pairs the median difference (physics − raw) is -5.230e-04 km/s, Wilcoxon p = 0.1681; pooled over 450 out-of-fold points the median absolute-error difference is -1.265e-04 km/s, p = 1.891e-04. These pooled p-values treat every fold and point as independent and are reported as descriptive only — the grouped test above is the one to quote. The physics arm won 56 of 75 fold pairs on RMSE.

| model | seed | CV RMSE raw | CV RMSE physics | fold Δ | fold p | OOF \|err\| Δ | OOF p | test RMSE raw | test RMSE physics | fit raw (s) | fit physics (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp(kernel=rbf, restarts=3, all fitted) | 20261138 | 8.222e-05 | 1.652e-05 | -4.386e-05 | 0.0625 | -1.653e-05 | 1.863e-08 | 4.148e-05 | 5.542e-07 | 7.317 | 3.42 |
| gp(kernel=matern32, restarts=3, all fitted) | 20261138 | 0.005143 | 0.003982 | -0.001427 | 0.0625 | -6.458e-04 | 1.863e-09 | 0.004235 | 4.437e-04 | 9.564 | 4.913 |
| poly-ols(degree=2) | 20261138 | 0.004042 | 0.00169 | -0.00181 | 0.0625 | -0.00147 | 2.552e-07 | 0.004141 | 9.634e-04 | 0.0154 | 0.01137 |
| poly-ridge(degree=3, ridge=0.001) | 20261138 | 0.006438 | 0.005901 | -0.002923 | 0.3125 | -0.002235 | 5.055e-04 | 0.009449 | 0.002851 | 0.01552 | 0.01413 |
| poly-lasso(degree=3, lasso=0.01) | 20261138 | 0.02544 | 0.07756 | 0.04512 | 0.0625 | 0.04379 | 8.009e-08 | 0.03515 | 0.09202 | 0.02986 | 0.0145 |
| gp(kernel=rbf, restarts=3, all fitted) | 20261139 | 1.203e-04 | 4.317e-06 | -1.006e-04 | 0.0625 | -1.957e-05 | 1.863e-09 | 2.302e-05 | 9.987e-07 | 4.375 | 3.086 |
| gp(kernel=matern32, restarts=3, all fitted) | 20261139 | 0.004046 | 0.001337 | -0.002368 | 0.0625 | -2.961e-04 | 1.863e-09 | 5.181e-04 | 7.126e-06 | 5.129 | 3.757 |
| poly-ols(degree=2) | 20261139 | 0.00299 | 0.001204 | -0.001348 | 0.0625 | -0.001181 | 4.422e-06 | 0.003033 | 7.530e-04 | 0.02331 | 0.006896 |
| poly-ridge(degree=3, ridge=0.001) | 20261139 | 0.00438 | 0.003738 | -0.002347 | 0.625 | -4.205e-04 | 0.1772 | 0.00404 | 0.001685 | 0.005701 | 0.007079 |
| poly-lasso(degree=3, lasso=0.01) | 20261139 | 0.02854 | 0.07756 | 0.04422 | 0.0625 | 0.03898 | 5.974e-06 | 0.01643 | 0.075 | 0.007977 | 0.006865 |
| gp(kernel=rbf, restarts=3, all fitted) | 20261140 | 9.409e-05 | 3.355e-06 | -3.571e-05 | 0.0625 | -1.980e-05 | 9.313e-09 | 4.928e-05 | 2.984e-06 | 7.111 | 3.317 |
| gp(kernel=matern32, restarts=3, all fitted) | 20261140 | 0.004171 | 7.085e-04 | -8.886e-04 | 0.0625 | -4.450e-04 | 8.009e-08 | 0.001697 | 8.466e-05 | 6.496 | 5.014 |
| poly-ols(degree=2) | 20261140 | 0.003373 | 0.001011 | -0.001673 | 0.0625 | -0.001824 | 3.856e-07 | 0.002933 | 7.564e-04 | 0.00691 | 0.007796 |
| poly-ridge(degree=3, ridge=0.001) | 20261140 | 0.006674 | 0.003599 | -0.002493 | 0.1875 | -0.001835 | 0.01205 | 0.005666 | 0.002608 | 0.009402 | 0.009245 |
| poly-lasso(degree=3, lasso=0.01) | 20261140 | 0.0254 | 0.07802 | 0.05888 | 0.0625 | 0.04279 | 1.639e-07 | 0.02595 | 0.07589 | 0.01117 | 0.009704 |

#### Physical consistency of the predictions

Every constraint is asked of both arms by the same probe rows — the training designs — and scored in the output's unit. *explained* is the subset of violations a model's own 95 % interval spans: a model that says it is unsure where the physics is being broken is not the failure mode here.

| constraint | kind | probes | raw violations | raw explained | physics violations | physics explained | worst residual raw | worst residual physics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self-similar-scaling | symmetry | 740 | 9 | 9 | 0 | 0 | 0.0589 | 5.840e-08 |
| dv-grows-with-target-radius | monotonicity | 900 | 0 | 0 | 0 | 0 | 0 | 0 |

What each constraint claims, and where that claim comes from:

| constraint | kind | statement | provenance | tolerance |
| --- | --- | --- | --- | --- |
| self-similar-scaling | symmetry | scaling both radii by f multiplies the total delta-v by f^-1/2, because gravity plus two radii has no length scale of its own | homogeneity of the Hohmann formula; the simulator's own dimensionless answer is invariant to 4.3e-16 relative, so any drift a model reports here is the model's, not the problem's | 0 absolute + 0.01 relative |
| dv-grows-with-target-radius | monotonicity | raising the target radius r2 at fixed r1 raises the total delta-v, up to r2/r1 = 11.5: the Hohmann cost peaks near a ratio of 11.94 and this window only reaches 7.89, but the probes check the ratio too so the claim is never tested past the peak | d dv_total / d r2 > 0 for r2/r1 below the maximum; a 5% step in r2 is 1054 km and the guaranteed rise over the window is 9.14e-3 km/s, of which the tolerance is a quarter | 0.0025 absolute + 0 relative |

Across the study: the raw arm violated 9 of 820 probes (0 not covered by its own interval), the physics arm 0 of 820 (0 unexplained).



