# E15C-06 generalization and extrapolation: leakage-audited features, scored outside their window

Every registered feature set is first audited (96 rows drawn from each set's own window, seed 20261129 + 17): a least-squares affine fit from the set's columns to its fitted target must leave at least 0.02 of the target's spread unexplained before the set is allowed near a generalization evaluation; the declaration in the set is checked, not trusted. The sets the gate admits are then studied: the 5-model default roster of `orbitopt.science.surrogates.default_models()` is fitted on 64 designs inside the registered window and scored on 48 fresh designs per regime — the training window itself (interpolation baseline), the full declared box, and one shifted window per input touching that input's declared bound. Error is in the contract's unit; violations count the physical-constraint probes that failed, out of the probes run. A regime the *case* cannot answer (the hohmann surrogate is fitted for a ratio range narrower than its declared box) is recorded as not scorable, never as a pass. Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt from git 48920d4, total 86 s.

## The leakage audit: every registered feature set

| feature set | output | declared target knowledge | affine residual | ceiling | gate |
| --- | --- | --- | --- | --- | --- |
| `e15.fin-radiative` | `tip_temperature` | none | 0.0803 | 0.02 | admissible |
| `e15.heat-1d-phase` | `T_mid` | analytical-target | 0.0000 | 0.02 | refused: e15.heat-1d-phase declares target knowledge 'analytical-target'; a set |
| `e15.heat-1d-steady` | `flux_left` | affine-encoding | 0.0000 | 0.02 | refused: e15.heat-1d-steady declares target knowledge 'affine-encoding'; a set  |
| `e15.poisson-unit-square` | `u_center` | analytical-target | 0.0002 | 0.02 | refused: e15.poisson-unit-square declares target knowledge 'analytical-target'; |
| `e15.quadrature-sine` | `integral` | analytical-target | 0.0000 | 0.02 | refused: e15.quadrature-sine declares target knowledge 'analytical-target'; a s |
| `e15.surrogate-hohmann-dv` | `dv_total` | none | 0.1224 | 0.02 | admissible |

The residual is the share of the fitted target an affine fit through the feature columns cannot explain; near zero means the columns encode the answer, which is what the quadrature, heat and Poisson sets admit in their `target_knowledge` declarations and the audit measures. The study rows below are only ever run for sets the gate admitted.

## Every regime, every study, at a glance

| case | seed | regime | raw RMSE | physics RMSE | phys/raw | raw violations | physics violations |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `e15.fin-radiative` | 20261129 | train-window | 0.003051 | 0.003242 | 1.063 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261129 | full-box | 3.588 | 1.562 | 0.435 | 228 / 480 | 189 / 480 |
| `e15.fin-radiative` | 20261129 | shift-beta-low | 0.01087 | 0.004121 | 0.379 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261129 | shift-beta-high | 0.01071 | 0.006347 | 0.593 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261129 | shift-radiation-low | 0.006639 | 0.01013 | 1.525 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261129 | shift-radiation-high | 0.00532 | 0.006261 | 1.177 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261129 | shift-fin_parameter-low | 0.0595 | 0.04611 | 0.775 | 1 / 480 | 1 / 480 |
| `e15.fin-radiative` | 20261129 | shift-fin_parameter-high | 0.01518 | 0.01092 | 0.719 | 36 / 480 | 3 / 480 |
| `e15.fin-radiative` | 20261130 | train-window | 0.003566 | 0.003372 | 0.945 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261130 | full-box | 3.477 | 1.264 | 0.363 | 214 / 480 | 199 / 480 |
| `e15.fin-radiative` | 20261130 | shift-beta-low | 0.008494 | 0.004289 | 0.505 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261130 | shift-beta-high | 0.008411 | 0.005652 | 0.672 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261130 | shift-radiation-low | 0.006329 | 0.01256 | 1.984 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261130 | shift-radiation-high | 0.004344 | 0.00646 | 1.487 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261130 | shift-fin_parameter-low | 0.06072 | 0.04057 | 0.668 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261130 | shift-fin_parameter-high | 0.01614 | 0.01026 | 0.636 | 38 / 480 | 3 / 480 |
| `e15.surrogate-hohmann-dv` | 20261131 | train-window | 0.007591 | 0.0182 | 2.398 | 4 / 445 | 0 / 445 |
| `e15.surrogate-hohmann-dv` | 20261131 | full-box | n/a | n/a | — | n/a | n/a |
| `e15.surrogate-hohmann-dv` | 20261131 | shift-r1-high | 0.03757 | 0.03569 | 0.950 | 107 / 440 | 0 / 440 |
| `e15.surrogate-hohmann-dv` | 20261131 | shift-r2-low | n/a | n/a | — | n/a | n/a |
| `e15.surrogate-hohmann-dv` | 20261131 | shift-r2-high | 0.07584 | 0.03526 | 0.465 | 166 / 445 | 5 / 445 |
| `e15.surrogate-hohmann-dv` | 20261132 | train-window | 0.005457 | 0.01521 | 2.788 | 5 / 440 | 0 / 440 |
| `e15.surrogate-hohmann-dv` | 20261132 | full-box | n/a | n/a | — | n/a | n/a |
| `e15.surrogate-hohmann-dv` | 20261132 | shift-r1-high | 0.03735 | 0.03052 | 0.817 | 94 / 440 | 0 / 440 |
| `e15.surrogate-hohmann-dv` | 20261132 | shift-r2-low | n/a | n/a | — | n/a | n/a |
| `e15.surrogate-hohmann-dv` | 20261132 | shift-r2-high | 0.07976 | 0.03251 | 0.408 | 177 / 440 | 6 / 440 |

Each study follows in full: its audit, its features, and its regime table.

### Straight fin with temperature-dependent conductivity radiating to deep space — `e15.fin-radiative`

Fitted inside a fraction 0.25 window of the declared box (64 designs, `fvm-2nd`, seed 20261129); scored on 48 fresh designs per regime. Leakage audit: affine residual 0.077 of the target spread against a ceiling of 0.02 — admissible.

| regime | kind | raw RMSE | physics RMSE | phys/raw | raw violations | physics violations |
| --- | --- | --- | --- | --- | --- | --- |
| train-window | interpolation | 0.003051 | 0.003242 | 1.063 | 0 / 480 | 0 / 480 |
| full-box | extrapolation | 3.588 | 1.562 | 0.435 | 228 / 480 | 189 / 480 |
| shift-beta-low | extrapolation | 0.01087 | 0.004121 | 0.379 | 0 / 480 | 0 / 480 |
| shift-beta-high | extrapolation | 0.01071 | 0.006347 | 0.593 | 0 / 480 | 0 / 480 |
| shift-radiation-low | extrapolation | 0.006639 | 0.01013 | 1.525 | 0 / 480 | 0 / 480 |
| shift-radiation-high | extrapolation | 0.00532 | 0.006261 | 1.177 | 0 / 480 | 0 / 480 |
| shift-fin_parameter-low | extrapolation | 0.0595 | 0.04611 | 0.775 | 1 / 480 | 1 / 480 |
| shift-fin_parameter-high | extrapolation | 0.01518 | 0.01092 | 0.719 | 36 / 480 | 3 / 480 |


### Straight fin with temperature-dependent conductivity radiating to deep space — `e15.fin-radiative`

Fitted inside a fraction 0.25 window of the declared box (64 designs, `fvm-2nd`, seed 20261130); scored on 48 fresh designs per regime. Leakage audit: affine residual 0.086 of the target spread against a ceiling of 0.02 — admissible.

| regime | kind | raw RMSE | physics RMSE | phys/raw | raw violations | physics violations |
| --- | --- | --- | --- | --- | --- | --- |
| train-window | interpolation | 0.003566 | 0.003372 | 0.945 | 0 / 480 | 0 / 480 |
| full-box | extrapolation | 3.477 | 1.264 | 0.363 | 214 / 480 | 199 / 480 |
| shift-beta-low | extrapolation | 0.008494 | 0.004289 | 0.505 | 0 / 480 | 0 / 480 |
| shift-beta-high | extrapolation | 0.008411 | 0.005652 | 0.672 | 0 / 480 | 0 / 480 |
| shift-radiation-low | extrapolation | 0.006329 | 0.01256 | 1.984 | 0 / 480 | 0 / 480 |
| shift-radiation-high | extrapolation | 0.004344 | 0.00646 | 1.487 | 0 / 480 | 0 / 480 |
| shift-fin_parameter-low | extrapolation | 0.06072 | 0.04057 | 0.668 | 0 / 480 | 0 / 480 |
| shift-fin_parameter-high | extrapolation | 0.01614 | 0.01026 | 0.636 | 38 / 480 | 3 / 480 |


### Degree-5 metamodel for Hohmann delta-v, exact reference — `e15.surrogate-hohmann-dv`

Fitted inside a fraction 0.25 window of the declared box (64 designs, `polyfit-5`, seed 20261131); scored on 48 fresh designs per regime. Leakage audit: affine residual 0.111 of the target spread against a ceiling of 0.02 — admissible.

| regime | kind | raw RMSE | physics RMSE | phys/raw | raw violations | physics violations |
| --- | --- | --- | --- | --- | --- | --- |
| train-window | interpolation | 0.007591 | 0.0182 | 2.398 | 4 / 445 | 0 / 445 |
| full-box | extrapolation | n/a | n/a | — | n/a | n/a |
| shift-r1-high | extrapolation | 0.03757 | 0.03569 | 0.950 | 107 / 440 | 0 / 440 |
| shift-r2-low | extrapolation | n/a | n/a | — | n/a | n/a |
| shift-r2-high | extrapolation | 0.07584 | 0.03526 | 0.465 | 166 / 445 | 5 / 445 |

Not scorable — full-box: surrogate-hohmann-dv is fitted for r2/r1 in [2.0, 20.0], got 55.82.
Not scorable — shift-r2-low: surrogate-hohmann-dv is fitted for r2/r1 in [2.0, 20.0], got 1.909.


### Degree-5 metamodel for Hohmann delta-v, exact reference — `e15.surrogate-hohmann-dv`

Fitted inside a fraction 0.25 window of the declared box (64 designs, `polyfit-5`, seed 20261132); scored on 48 fresh designs per regime. Leakage audit: affine residual 0.118 of the target spread against a ceiling of 0.02 — admissible.

| regime | kind | raw RMSE | physics RMSE | phys/raw | raw violations | physics violations |
| --- | --- | --- | --- | --- | --- | --- |
| train-window | interpolation | 0.005457 | 0.01521 | 2.788 | 5 / 440 | 0 / 440 |
| full-box | extrapolation | n/a | n/a | — | n/a | n/a |
| shift-r1-high | extrapolation | 0.03735 | 0.03052 | 0.817 | 94 / 440 | 0 / 440 |
| shift-r2-low | extrapolation | n/a | n/a | — | n/a | n/a |
| shift-r2-high | extrapolation | 0.07976 | 0.03251 | 0.408 | 177 / 440 | 6 / 440 |

Not scorable — full-box: surrogate-hohmann-dv is fitted for r2/r1 in [2.0, 20.0], got 41.1.
Not scorable — shift-r2-low: surrogate-hohmann-dv is fitted for r2/r1 in [2.0, 20.0], got 1.967.


