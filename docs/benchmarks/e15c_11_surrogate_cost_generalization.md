# E15C-11 surrogate cost and generalization on a closed-form-free panel

Case `e15c.panel-nonlinear`: patterned nonlinear conduction on a unit square, three checkable FVM rungs and a Chebyshev reference; no closed form exists anywhere in the studied window (the declared pattern amplitude excludes the Kirchhoff limit). Costs are **measured wall seconds** — the simulation column from the costed evaluator, the surrogate column from timed fit entry points, the decision column the residual — at equal billed fine-rung budgets [16, 32] (a billed budget is 16–32 × the measured fine-rung cost of 0.195 s).

| rung | wall s/eval | billed ms/eval |
| --- | --- | --- |
| `fdm-coarse` | 0.0073 | 7.3 |
| `fdm-mid` | 0.0297 | 29.7 |
| `fdm-fine` | 0.1947 | 194.7 |

## Campaigns at equal billed simulation cost

| arm | budget | n | median regret (K) | sim s | surrogate s | decision s | wall s | hit rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `doe-only` | 16 | 4 | 0.748 | 2.74 | 0.00 | 0.00 | 2.75 | 0.25 |
| `doe-only` | 32 | 4 | 0.504 | 5.63 | 0.00 | 0.00 | 5.63 | 0.50 |
| `single-bo` | 16 | 4 | 0.107 | 3.22 | 0.56 | 0.02 | 3.80 | 1.00 |
| `single-bo` | 32 | 4 | 0.059 | 6.34 | 1.65 | 0.05 | 8.05 | 1.00 |
| `mf-bo` | 16 | 4 | 0.171 | 3.17 | 10.18 | 0.40 | 13.74 | 1.00 |
| `mf-bo` | 32 | 4 | 0.141 | 4.77 | 18.30 | 0.79 | 23.86 | 1.00 |

Regret is against the pattern-searched fine-rung window optimum (13.445 K at seed 991); a hit is a regret of at most 0.5 K. Grouped paired tests take one campaign at a shared seed as one observation:

- `mf-bo-vs-single-bo@16`: mean Δregret (challenger − reference) +0.066 K over 4 campaign groups, p 0.3763 (Holm 0.7635), verdict *no difference at this sample size*.
- `single-bo-vs-doe-only@16`: mean Δregret (challenger − reference) -0.613 K over 4 campaign groups, p 0.1272 (Holm 0.7635), verdict *no difference at this sample size*.
- `mf-bo-vs-doe-only@16`: mean Δregret (challenger − reference) -0.547 K over 4 campaign groups, p 0.1272 (Holm 0.7635), verdict *no difference at this sample size*.
- `mf-bo-vs-single-bo@32`: mean Δregret (challenger − reference) +0.094 K over 4 campaign groups, p 0.2541 (Holm 0.7635), verdict *no difference at this sample size*.
- `single-bo-vs-doe-only@32`: mean Δregret (challenger − reference) -0.415 K over 4 campaign groups, p 0.1272 (Holm 0.7635), verdict *no difference at this sample size*.
- `mf-bo-vs-doe-only@32`: mean Δregret (challenger − reference) -0.321 K over 4 campaign groups, p 0.1272 (Holm 0.7635), verdict *no difference at this sample size*.

## Leakage-gated features, in and out of distribution

The registered feature set passed the affine-leakage gate (residual 0.0331 ≥ 0.02), so both arms below are fit-free of any closed form. The paired feature study (5 models, seeds [0, 1, 2], fidelity `fdm-mid`) and the extrapolation study over the declared box's regimes follow in full; violation counts pooled across every regime:

- raw arm: 397 violations of 21600 probes;
- physics arm: 351 violations of 21600 probes.

Grouped OOD test (physics − raw regime RMSE, one observation per extrapolation regime and seed; the in-window baseline is excluded):

- better (mean -0.2036, p 0.023498825058747064, physics better in 13 and worse in 14 of 27 groups: the mean is carried by the regimes with the largest errors).

The two studies follow verbatim (schema-versioned JSON in the artifact beside this report).

### Steady 2-D non-linear conduction in a patterned composite panel, FDM mesh ladder — `e15c.panel-nonlinear`

Fitted inside a fraction 0.25 window of the declared box (64 designs, `fdm-mid`, seed 20262202); scored on 48 fresh designs per regime. Leakage audit: affine residual 0.033 of the target spread against a ceiling of 0.02 — admissible.

| regime | kind | raw RMSE | physics RMSE | phys/raw | raw violations | physics violations |
| --- | --- | --- | --- | --- | --- | --- |
| train-window | interpolation | 0.03261 | 0.0519 | 1.592 | 0 / 720 | 0 / 720 |
| full-box | extrapolation | 3.005 | 2.556 | 0.851 | 41 / 720 | 40 / 720 |
| shift-A-low | extrapolation | 2.539 | 1.315 | 0.518 | 31 / 720 | 77 / 720 |
| shift-A-high | extrapolation | 2.099 | 1.117 | 0.532 | 14 / 720 | 1 / 720 |
| shift-B-low | extrapolation | 0.1813 | 0.3964 | 2.187 | 0 / 720 | 0 / 720 |
| shift-B-high | extrapolation | 0.1587 | 0.2626 | 1.654 | 6 / 720 | 1 / 720 |
| shift-gamma-low | extrapolation | 0.124 | 0.1338 | 1.079 | 0 / 720 | 0 / 720 |
| shift-gamma-high | extrapolation | 0.1814 | 0.2368 | 1.306 | 0 / 720 | 0 / 720 |
| shift-beta-low | extrapolation | 0.28 | 0.3461 | 1.236 | 14 / 720 | 8 / 720 |
| shift-beta-high | extrapolation | 0.1699 | 0.1455 | 0.856 | 28 / 720 | 6 / 720 |


### Steady 2-D non-linear conduction in a patterned composite panel, FDM mesh ladder — `e15c.panel-nonlinear`

Fitted inside a fraction 0.25 window of the declared box (64 designs, `fdm-mid`, seed 20262203); scored on 48 fresh designs per regime. Leakage audit: affine residual 0.036 of the target spread against a ceiling of 0.02 — admissible.

| regime | kind | raw RMSE | physics RMSE | phys/raw | raw violations | physics violations |
| --- | --- | --- | --- | --- | --- | --- |
| train-window | interpolation | 0.04481 | 0.04293 | 0.958 | 2 / 720 | 0 / 720 |
| full-box | extrapolation | 3.261 | 2.64 | 0.810 | 49 / 720 | 37 / 720 |
| shift-A-low | extrapolation | 2.361 | 1.594 | 0.675 | 32 / 720 | 37 / 720 |
| shift-A-high | extrapolation | 2.079 | 1.079 | 0.519 | 14 / 720 | 0 / 720 |
| shift-B-low | extrapolation | 0.1648 | 0.3797 | 2.304 | 1 / 720 | 0 / 720 |
| shift-B-high | extrapolation | 0.1712 | 0.2736 | 1.599 | 11 / 720 | 3 / 720 |
| shift-gamma-low | extrapolation | 0.09699 | 0.09082 | 0.936 | 0 / 720 | 0 / 720 |
| shift-gamma-high | extrapolation | 0.2245 | 0.2349 | 1.047 | 2 / 720 | 3 / 720 |
| shift-beta-low | extrapolation | 0.2914 | 0.2971 | 1.019 | 21 / 720 | 6 / 720 |
| shift-beta-high | extrapolation | 0.2832 | 0.2535 | 0.895 | 36 / 720 | 25 / 720 |


### Steady 2-D non-linear conduction in a patterned composite panel, FDM mesh ladder — `e15c.panel-nonlinear`

Fitted inside a fraction 0.25 window of the declared box (64 designs, `fdm-mid`, seed 20262204); scored on 48 fresh designs per regime. Leakage audit: affine residual 0.039 of the target spread against a ceiling of 0.02 — admissible.

| regime | kind | raw RMSE | physics RMSE | phys/raw | raw violations | physics violations |
| --- | --- | --- | --- | --- | --- | --- |
| train-window | interpolation | 0.02749 | 0.03777 | 1.374 | 0 / 720 | 0 / 720 |
| full-box | extrapolation | 3.389 | 3.397 | 1.002 | 40 / 720 | 36 / 720 |
| shift-A-low | extrapolation | 2.502 | 2.03 | 0.811 | 27 / 720 | 61 / 720 |
| shift-A-high | extrapolation | 2.09 | 1.035 | 0.495 | 12 / 720 | 0 / 720 |
| shift-B-low | extrapolation | 0.1199 | 0.4139 | 3.452 | 0 / 720 | 0 / 720 |
| shift-B-high | extrapolation | 0.1906 | 0.2796 | 1.467 | 0 / 720 | 2 / 720 |
| shift-gamma-low | extrapolation | 0.1017 | 0.1038 | 1.020 | 2 / 720 | 1 / 720 |
| shift-gamma-high | extrapolation | 0.2126 | 0.2183 | 1.027 | 0 / 720 | 0 / 720 |
| shift-beta-low | extrapolation | 0.2036 | 0.1705 | 0.837 | 0 / 720 | 1 / 720 |
| shift-beta-high | extrapolation | 0.1668 | 0.1507 | 0.904 | 14 / 720 | 6 / 720 |


