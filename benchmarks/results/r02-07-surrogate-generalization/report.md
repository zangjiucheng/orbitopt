# R02-07 surrogate generalization on expensive simulations

Experiment only: the registered `default_models()` roster, fitted on raw inputs, no new model and no new physics feature set. Frozen protocol digest `sha256:0df4e825042b8cdc` (5 of at most 5 cases, window fraction 0.25, seed base 20261221, default sizes: {'train_n': 32, 'test_n': 24, 'seed_offsets': [0, 1]}); every number below is from that protocol, run on Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt from git d1bc34f, 117 s in total.

## Cost: which chosen fidelities are actually expensive

| case | fidelity | wall s/eval | expensive (>= 0.01 s) |
| --- | --- | --- | --- |
| `e15c.panel-nonlinear` | `fdm-mid` | 0.1375 | yes |
| `e15c.heat-2d-steady` | `fdm-mid` | 0.0190 | yes |
| `e15.fin-radiative` | `fvm-fine` | 0.0184 | yes |
| `e15.poisson-unit-square` | `dst-direct` | 0.0314 | yes |
| `e15.heat-1d-phase` | `fdm-fine` | 0.0010 | no |

Measured with `measure_ladder` (repeats=3) before the studies. A case that misses the threshold is reported as not expensive rather than dropped: the cost claim is measured.

## Interpolation vs extrapolation, per case

| case | fidelity | interp RMSE (med) | extrap RMSE (med) | degradation ratio | interp MAE | extrap MAE | regimes scored / failed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `e15c.panel-nonlinear` | `fdm-mid` | 0.05872 | 0.3646 | 6.209 | 0.04158 | 0.2639 | 20 / 0 |
| `e15c.heat-2d-steady` | `fdm-mid` | 0.1244 | 0.8922 | 7.173 | 0.08984 | 0.6761 | 16 / 0 |
| `e15.fin-radiative` | `fvm-fine` | 0.002864 | 0.01245 | 4.345 | 0.002156 | 0.01071 | 16 / 0 |
| `e15.poisson-unit-square` | `dst-direct` | 0.0008516 | 0.008151 | 9.571 | 0.0007746 | 0.006237 | 8 / 0 |
| `e15.heat-1d-phase` | `fdm-fine` | 0.08167 | 0.7539 | 9.23 | 0.05794 | 0.5553 | 20 / 0 |

Pooled means over the five models per regime, medians over seeds and regimes. A degradation ratio above 1 is the expected cost of leaving the training window; the regime table below shows whether it is uniform or driven by one axis.

## Every regime

| case | seed | regime | kind | pooled RMSE | pooled MAE | models | failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `e15c.panel-nonlinear` | 20261221 | train-window | interpolation | 0.05318 | 0.03921 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261221 | full-box | extrapolation | 3.749 | 2.672 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261221 | shift-A-low | extrapolation | 2.772 | 2.095 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261221 | shift-A-high | extrapolation | 2.2 | 1.733 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261221 | shift-B-low | extrapolation | 0.2606 | 0.1825 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261221 | shift-B-high | extrapolation | 0.3224 | 0.246 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261221 | shift-gamma-low | extrapolation | 0.2183 | 0.1573 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261221 | shift-gamma-high | extrapolation | 0.3707 | 0.2658 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261221 | shift-beta-low | extrapolation | 0.4125 | 0.3056 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261221 | shift-beta-high | extrapolation | 0.2192 | 0.1593 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261222 | train-window | interpolation | 0.06426 | 0.04394 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261222 | full-box | extrapolation | 4.173 | 3.007 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261222 | shift-A-low | extrapolation | 2.473 | 1.943 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261222 | shift-A-high | extrapolation | 2.081 | 1.615 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261222 | shift-B-low | extrapolation | 0.3585 | 0.2621 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261222 | shift-B-high | extrapolation | 0.4562 | 0.3407 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261222 | shift-gamma-low | extrapolation | 0.1631 | 0.1132 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261222 | shift-gamma-high | extrapolation | 0.2398 | 0.1908 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261222 | shift-beta-low | extrapolation | 0.3397 | 0.2267 | 5 | 0 |
| `e15c.panel-nonlinear` | 20261222 | shift-beta-high | extrapolation | 0.2298 | 0.1692 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261321 | train-window | interpolation | 0.1472 | 0.09879 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261321 | full-box | extrapolation | 18.42 | 11.07 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261321 | shift-A-low | extrapolation | 1.472 | 1.068 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261321 | shift-A-high | extrapolation | 1.07 | 0.8306 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261321 | shift-B-low | extrapolation | 0.7057 | 0.5138 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261321 | shift-B-high | extrapolation | 0.5473 | 0.4193 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261321 | shift-b-low | extrapolation | 0.7143 | 0.5216 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261321 | shift-b-high | extrapolation | 0.3953 | 0.2717 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261322 | train-window | interpolation | 0.1016 | 0.08089 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261322 | full-box | extrapolation | 27.43 | 19.02 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261322 | shift-A-low | extrapolation | 2.409 | 1.839 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261322 | shift-A-high | extrapolation | 1.773 | 1.375 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261322 | shift-B-low | extrapolation | 1.208 | 0.9004 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261322 | shift-B-high | extrapolation | 0.57 | 0.3775 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261322 | shift-b-low | extrapolation | 0.6515 | 0.4991 | 5 | 0 |
| `e15c.heat-2d-steady` | 20261322 | shift-b-high | extrapolation | 0.4938 | 0.3387 | 5 | 0 |
| `e15.fin-radiative` | 20261421 | train-window | interpolation | 0.002974 | 0.002237 | 5 | 0 |
| `e15.fin-radiative` | 20261421 | full-box | extrapolation | 3.893 | 2.505 | 5 | 0 |
| `e15.fin-radiative` | 20261421 | shift-beta-low | extrapolation | 0.01293 | 0.01112 | 5 | 0 |
| `e15.fin-radiative` | 20261421 | shift-beta-high | extrapolation | 0.01196 | 0.01029 | 5 | 0 |
| `e15.fin-radiative` | 20261421 | shift-radiation-low | extrapolation | 0.008225 | 0.005787 | 5 | 0 |
| `e15.fin-radiative` | 20261421 | shift-radiation-high | extrapolation | 0.004908 | 0.004057 | 5 | 0 |
| `e15.fin-radiative` | 20261421 | shift-fin_parameter-low | extrapolation | 0.06381 | 0.05087 | 5 | 0 |
| `e15.fin-radiative` | 20261421 | shift-fin_parameter-high | extrapolation | 0.01845 | 0.01422 | 5 | 0 |
| `e15.fin-radiative` | 20261422 | train-window | interpolation | 0.002755 | 0.002075 | 5 | 0 |
| `e15.fin-radiative` | 20261422 | full-box | extrapolation | 3.885 | 2.492 | 5 | 0 |
| `e15.fin-radiative` | 20261422 | shift-beta-low | extrapolation | 0.01149 | 0.01022 | 5 | 0 |
| `e15.fin-radiative` | 20261422 | shift-beta-high | extrapolation | 0.009596 | 0.007916 | 5 | 0 |
| `e15.fin-radiative` | 20261422 | shift-radiation-low | extrapolation | 0.00605 | 0.004829 | 5 | 0 |
| `e15.fin-radiative` | 20261422 | shift-radiation-high | extrapolation | 0.005335 | 0.00443 | 5 | 0 |
| `e15.fin-radiative` | 20261422 | shift-fin_parameter-low | extrapolation | 0.05953 | 0.04569 | 5 | 0 |
| `e15.fin-radiative` | 20261422 | shift-fin_parameter-high | extrapolation | 0.01797 | 0.01385 | 5 | 0 |
| `e15.poisson-unit-square` | 20261521 | train-window | interpolation | 0.0007965 | 0.0007559 | 5 | 0 |
| `e15.poisson-unit-square` | 20261521 | full-box | extrapolation | 0.08983 | 0.05287 | 5 | 0 |
| `e15.poisson-unit-square` | 20261521 | shift-n-low | extrapolation | 0.007398 | 0.005621 | 5 | 0 |
| `e15.poisson-unit-square` | 20261521 | shift-n-high | extrapolation | 0.002341 | 0.001926 | 5 | 0 |
| `e15.poisson-unit-square` | 20261522 | train-window | interpolation | 0.0009067 | 0.0007932 | 5 | 0 |
| `e15.poisson-unit-square` | 20261522 | full-box | extrapolation | 0.0926 | 0.05425 | 5 | 0 |
| `e15.poisson-unit-square` | 20261522 | shift-n-low | extrapolation | 0.008904 | 0.006853 | 5 | 0 |
| `e15.poisson-unit-square` | 20261522 | shift-n-high | extrapolation | 0.002162 | 0.001831 | 5 | 0 |
| `e15.heat-1d-phase` | 20261621 | train-window | interpolation | 0.08214 | 0.05824 | 5 | 0 |
| `e15.heat-1d-phase` | 20261621 | full-box | extrapolation | 1.047e+06 | 6.924e+05 | 5 | 0 |
| `e15.heat-1d-phase` | 20261621 | shift-k-low | extrapolation | 7.77 | 5.336 | 5 | 0 |
| `e15.heat-1d-phase` | 20261621 | shift-k-high | extrapolation | 1.536 | 1.153 | 5 | 0 |
| `e15.heat-1d-phase` | 20261621 | shift-q0-low | extrapolation | 0.8432 | 0.6911 | 5 | 0 |
| `e15.heat-1d-phase` | 20261621 | shift-q0-high | extrapolation | 0.8957 | 0.5883 | 5 | 0 |
| `e15.heat-1d-phase` | 20261621 | shift-a-low | extrapolation | 0.2402 | 0.1802 | 5 | 0 |
| `e15.heat-1d-phase` | 20261621 | shift-a-high | extrapolation | 0.2401 | 0.1901 | 5 | 0 |
| `e15.heat-1d-phase` | 20261621 | shift-phi-low | extrapolation | 0.3354 | 0.2131 | 5 | 0 |
| `e15.heat-1d-phase` | 20261621 | shift-phi-high | extrapolation | 0.2978 | 0.2307 | 5 | 0 |
| `e15.heat-1d-phase` | 20261622 | train-window | interpolation | 0.08121 | 0.05764 | 5 | 0 |
| `e15.heat-1d-phase` | 20261622 | full-box | extrapolation | 1.203e+06 | 8.766e+05 | 5 | 0 |
| `e15.heat-1d-phase` | 20261622 | shift-k-low | extrapolation | 7.931 | 5.291 | 5 | 0 |
| `e15.heat-1d-phase` | 20261622 | shift-k-high | extrapolation | 1.401 | 1.045 | 5 | 0 |
| `e15.heat-1d-phase` | 20261622 | shift-q0-low | extrapolation | 0.6645 | 0.5223 | 5 | 0 |
| `e15.heat-1d-phase` | 20261622 | shift-q0-high | extrapolation | 1.026 | 0.7825 | 5 | 0 |
| `e15.heat-1d-phase` | 20261622 | shift-a-low | extrapolation | 0.2908 | 0.225 | 5 | 0 |
| `e15.heat-1d-phase` | 20261622 | shift-a-high | extrapolation | 0.367 | 0.2762 | 5 | 0 |
| `e15.heat-1d-phase` | 20261622 | shift-phi-low | extrapolation | 0.2784 | 0.2035 | 5 | 0 |
| `e15.heat-1d-phase` | 20261622 | shift-phi-high | extrapolation | 0.3968 | 0.2944 | 5 | 0 |

## Failures (0)

None recorded.
