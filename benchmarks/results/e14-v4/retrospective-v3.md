# Campaign v3 data under statistical protocol v4 — POST HOC

Protocol digest `sha256:97125546b855f3a903d4a2dfd42a654744f7ac02f321b0fad242d9839c1c8655`. protocol v4 (frozen by E14C-08 AFTER campaign v3) applied to v3's frozen cells.csv as a retrospective check of the v3 anomaly; scored numbers in the v3 report are unchanged

## Probability of solving (all cells; verdict allowed)

| comparison | scope | n_inst | informative | p_holm | CI | verdict |
|---|---|---|---|---|---|---|
| B vs A | overall | 29 | 16 | 0.0004272 | [+0.190, +0.328] | superior |
| C vs A | overall | 29 | 27 | 0.912 | [-0.238, -0.038] | not shown different |
| D vs A | overall | 29 | 9 | 0.03906 | [-0.300, -0.259] | inferior |
| E-LLM vs D | overall | 29 | 15 | 0.04216 | [+0.159, +0.345] | superior |
| E-LLM vs B | overall | 29 | 13 | 0.07285 | [-0.352, -0.221] | not shown different |
| E-LLM vs E-rule | overall | 29 | 10 | 0.003906 | [-0.379, -0.252] | inferior |
| B vs A | algebraic | 10 | 9 | 0.05078 | [+0.440, +0.810] | not shown different |
| C vs A | algebraic | 10 | 9 | 1 | [-0.080, +0.280] | not shown different |
| D vs A | algebraic | 10 | 0 | 1 | [+0.000, +0.000] | not testable |
| E-LLM vs D | algebraic | 10 | 9 | 0.05078 | [+0.440, +0.810] | not shown different |
| E-LLM vs B | algebraic | 10 | 0 | 1 | [+0.000, +0.000] | not testable |
| E-LLM vs E-rule | algebraic | 10 | 0 | 1 | [+0.000, +0.000] | not testable |
| B vs A | continuous_nonconvex | 10 | 2 | 1 | [+0.000, +0.090] | not testable |
| C vs A | continuous_nonconvex | 10 | 9 | 1 | [-0.010, +0.360] | not shown different |
| D vs A | continuous_nonconvex | 10 | 0 | 1 | [+0.000, +0.000] | not testable |
| E-LLM vs D | continuous_nonconvex | 10 | 6 | 1 | [-0.100, +0.300] | not shown different |
| E-LLM vs B | continuous_nonconvex | 10 | 4 | 1 | [-0.120, +0.260] | not testable |
| E-LLM vs E-rule | continuous_nonconvex | 10 | 1 | 1 | [-0.300, +0.000] | not testable |
| B vs A | black_box | 6 | 4 | 1 | [+0.033, +0.233] | not testable |
| C vs A | black_box | 6 | 6 | 0.4688 | [-0.883, -0.517] | not shown different |
| D vs A | black_box | 6 | 6 | 0.4688 | [-0.967, -0.767] | not shown different |
| E-LLM vs D | black_box | 6 | 0 | 1 | [+0.000, +0.000] | not testable |
| E-LLM vs B | black_box | 6 | 6 | 0.4688 | [-1.000, -1.000] | not shown different |
| E-LLM vs E-rule | black_box | 6 | 6 | 0.09375 | [-1.000, -1.000] | not shown different |
| B vs A | multi_objective | 3 | 1 | 1 | [+0.000, +0.100] | not testable |
| C vs A | multi_objective | 3 | 3 | 1 | [-1.000, -0.600] | not testable |
| D vs A | multi_objective | 3 | 3 | 1 | [-1.000, -0.900] | not testable |
| E-LLM vs D | multi_objective | 3 | 0 | 1 | [+0.000, +0.000] | not testable |
| E-LLM vs B | multi_objective | 3 | 3 | 1 | [-1.000, -1.000] | not testable |
| E-LLM vs E-rule | multi_objective | 3 | 3 | 0.75 | [-1.000, -0.200] | not testable |
| B vs A | symbolically_disclosed | 12 | 5 | 0.5625 | [+0.100, +0.175] | not testable |
| C vs A | symbolically_disclosed | 12 | 12 | 1 | [-0.333, -0.050] | not shown different |
| D vs A | symbolically_disclosed | 12 | 2 | 1 | [-0.167, -0.150] | not testable |
| E-LLM vs D | symbolically_disclosed | 12 | 7 | 0.2031 | [+0.175, +0.325] | not shown different |
| E-LLM vs B | symbolically_disclosed | 12 | 5 | 1 | [-0.100, +0.017] | not testable |
| E-LLM vs E-rule | symbolically_disclosed | 12 | 2 | 1 | [-0.150, -0.033] | not testable |
| B vs A | structure_hidden | 9 | 5 | 0.875 | [+0.389, +0.556] | not testable |
| C vs A | structure_hidden | 9 | 7 | 0.9375 | [+0.278, +0.511] | not shown different |
| D vs A | structure_hidden | 9 | 1 | 1 | [-0.111, -0.111] | not testable |
| E-LLM vs D | structure_hidden | 9 | 6 | 1 | [+0.300, +0.467] | not shown different |
| E-LLM vs B | structure_hidden | 9 | 2 | 1 | [-0.200, -0.200] | not testable |
| E-LLM vs E-rule | structure_hidden | 9 | 2 | 0.5 | [-0.222, -0.222] | not testable |
| B vs A | novel_composed | 8 | 6 | 0.375 | [+0.062, +0.275] | not shown different |
| C vs A | novel_composed | 8 | 8 | 0.1172 | [-0.837, -0.550] | not shown different |
| D vs A | novel_composed | 8 | 6 | 0.375 | [-0.725, -0.575] | not shown different |
| E-LLM vs D | novel_composed | 8 | 2 | 1 | [+0.025, +0.125] | not testable |
| E-LLM vs B | novel_composed | 8 | 6 | 0.375 | [-0.750, -0.750] | not shown different |
| E-LLM vs E-rule | novel_composed | 8 | 6 | 0.09375 | [-0.750, -0.750] | not shown different |

## Conditional cost (evaluations) — joint-success instances only (verdict is conditional)

| comparison | scope | joint n | coverage | mean −ln ratio | p_holm | CI | claim wording |
|---|---|---|---|---|---|---|---|
| B vs A | overall | 22 | 22/29 | +1.499 | 0.07285 | [+1.221, +1.768] | not shown different (conditional on both arms solving, 22/29 instances) |
| C vs A | overall | 15 | 15/29 | +4.261 | 0.0007935 | [+3.586, +4.880] | superior (conditional on both arms solving, 15/29 instances) |
| D vs A | overall | 13 | 13/29 | -0.000 | 1 | [-0.000, +0.000] | not shown different (conditional on both arms solving, 13/29 instances) |
| E-LLM vs D | overall | 12 | 12/29 | -0.126 | 1 | [-0.297, +0.043] | not shown different (conditional on both arms solving, 12/29 instances) |
| E-LLM vs B | overall | 17 | 17/29 | -2.579 | 0.07285 | [-2.801, -2.346] | not shown different (conditional on both arms solving, 17/29 instances) |
| E-LLM vs E-rule | overall | 18 | 18/29 | +0.211 | 0.4631 | [+0.156, +0.249] | not shown different (conditional on both arms solving, 18/29 instances) |
| B vs A | algebraic | 5 | 5/10 | +4.969 | 0.6875 | [+4.184, +5.755] | not testable (conditional on both arms solving, 5/10 instances) |
| C vs A | algebraic | 3 | 3/10 | +3.367 | 1 | [+3.169, +3.564] | not testable (conditional on both arms solving, 3/10 instances) |
| D vs A | algebraic | 5 | 5/10 | +0.000 | 1 | [+0.000, +0.000] | not testable (conditional on both arms solving, 5/10 instances) |
| E-LLM vs D | algebraic | 5 | 5/10 | -0.605 | 1 | [-0.966, -0.244] | not testable (conditional on both arms solving, 5/10 instances) |
| E-LLM vs B | algebraic | 10 | 10/10 | -4.563 | 0.0293 | [-4.931, -4.175] | inferior (conditional on both arms solving, 10/10 instances) |
| E-LLM vs E-rule | algebraic | 10 | 10/10 | +0.323 | 0.0625 | [+0.322, +0.324] | not shown different (conditional on both arms solving, 10/10 instances) |
| B vs A | continuous_nonconvex | 8 | 8/10 | -0.035 | 1 | [-0.045, -0.023] | not shown different (conditional on both arms solving, 8/10 instances) |
| C vs A | continuous_nonconvex | 8 | 8/10 | +5.632 | 0.1172 | [+4.340, +6.757] | not shown different (conditional on both arms solving, 8/10 instances) |
| D vs A | continuous_nonconvex | 8 | 8/10 | -0.000 | 1 | [-0.000, +0.000] | not shown different (conditional on both arms solving, 8/10 instances) |
| E-LLM vs D | continuous_nonconvex | 7 | 7/10 | +0.216 | 1 | [+0.065, +0.316] | not shown different (conditional on both arms solving, 7/10 instances) |
| E-LLM vs B | continuous_nonconvex | 7 | 7/10 | +0.256 | 0.7812 | [+0.101, +0.359] | not shown different (conditional on both arms solving, 7/10 instances) |
| E-LLM vs E-rule | continuous_nonconvex | 8 | 8/10 | +0.072 | 1 | [-0.053, +0.157] | not shown different (conditional on both arms solving, 8/10 instances) |
| B vs A | black_box | 6 | 6/6 | +1.413 | 0.4688 | [+0.749, +2.119] | not shown different (conditional on both arms solving, 6/6 instances) |
| C vs A | black_box | 3 | 3/6 | +1.699 | 1 | [+1.205, +1.984] | not testable (conditional on both arms solving, 3/6 instances) |
| D vs A | black_box | 0 | 0/6 | — | — | — | joint-success set empty (0/6 instances) |
| E-LLM vs D | black_box | 0 | 0/6 | — | — | — | joint-success set empty (0/6 instances) |
| E-LLM vs B | black_box | 0 | 0/6 | — | — | — | joint-success set empty (0/6 instances) |
| E-LLM vs E-rule | black_box | 0 | 0/6 | — | — | — | joint-success set empty (0/6 instances) |
| B vs A | multi_objective | 3 | 3/3 | -0.025 | 1 | [-0.063, -0.005] | not testable (conditional on both arms solving, 3/3 instances) |
| C vs A | multi_objective | 1 | 1/3 | +3.669 | 1 | [+3.669, +3.669] | not testable (conditional on both arms solving, 1/3 instances) |
| D vs A | multi_objective | 0 | 0/3 | — | — | — | joint-success set empty (0/3 instances) |
| E-LLM vs D | multi_objective | 0 | 0/3 | — | — | — | joint-success set empty (0/3 instances) |
| E-LLM vs B | multi_objective | 0 | 0/3 | — | — | — | joint-success set empty (0/3 instances) |
| E-LLM vs E-rule | multi_objective | 0 | 0/3 | — | — | — | joint-success set empty (0/3 instances) |
| B vs A | symbolically_disclosed | 10 | 10/12 | +0.988 | 1 | [+0.763, +1.214] | not shown different (conditional on both arms solving, 10/12 instances) |
| C vs A | symbolically_disclosed | 7 | 7/12 | +4.608 | 0.2031 | [+3.471, +5.746] | not shown different (conditional on both arms solving, 7/12 instances) |
| D vs A | symbolically_disclosed | 8 | 8/12 | -0.000 | 1 | [-0.000, +0.000] | not shown different (conditional on both arms solving, 8/12 instances) |
| E-LLM vs D | symbolically_disclosed | 8 | 8/12 | -0.069 | 1 | [-0.228, +0.090] | not shown different (conditional on both arms solving, 8/12 instances) |
| E-LLM vs B | symbolically_disclosed | 9 | 9/12 | -1.328 | 1 | [-1.560, -1.095] | not shown different (conditional on both arms solving, 9/12 instances) |
| E-LLM vs E-rule | symbolically_disclosed | 10 | 10/12 | +0.344 | 1 | [+0.244, +0.412] | not shown different (conditional on both arms solving, 10/12 instances) |
| B vs A | structure_hidden | 4 | 4/9 | +0.687 | 1 | [+0.687, +0.687] | not testable (conditional on both arms solving, 4/9 instances) |
| C vs A | structure_hidden | 4 | 4/9 | +5.866 | 1 | [+5.866, +5.866] | not testable (conditional on both arms solving, 4/9 instances) |
| D vs A | structure_hidden | 3 | 3/9 | +0.000 | 1 | [+0.000, +0.000] | not testable (conditional on both arms solving, 3/9 instances) |
| E-LLM vs D | structure_hidden | 2 | 2/9 | +0.277 | 1 | [+0.277, +0.277] | not testable (conditional on both arms solving, 2/9 instances) |
| E-LLM vs B | structure_hidden | 6 | 6/9 | -3.085 | 0.875 | [-3.497, -2.697] | not shown different (conditional on both arms solving, 6/9 instances) |
| E-LLM vs E-rule | structure_hidden | 6 | 6/9 | +0.059 | 0.09375 | [+0.059, +0.060] | not shown different (conditional on both arms solving, 6/9 instances) |
| B vs A | novel_composed | 8 | 8/8 | +2.542 | 0.1172 | [+1.935, +3.156] | not shown different (conditional on both arms solving, 8/8 instances) |
| C vs A | novel_composed | 4 | 4/8 | +2.049 | 1 | [+1.679, +2.263] | not testable (conditional on both arms solving, 4/8 instances) |
| D vs A | novel_composed | 2 | 2/8 | +0.000 | 1 | [+0.000, +0.000] | not testable (conditional on both arms solving, 2/8 instances) |
| E-LLM vs D | novel_composed | 2 | 2/8 | -0.759 | 1 | [-1.316, -0.202] | not testable (conditional on both arms solving, 2/8 instances) |
| E-LLM vs B | novel_composed | 2 | 2/8 | -6.689 | 1 | [-7.007, -6.372] | not testable (conditional on both arms solving, 2/8 instances) |
| E-LLM vs E-rule | novel_composed | 2 | 2/8 | +0.000 | 1 | [+0.000, +0.000] | not testable (conditional on both arms solving, 2/8 instances) |

## Conditional cost (wall_clock) — joint-success instances only (verdict is conditional)

| comparison | scope | joint n | coverage | mean −ln ratio | p_holm | CI | claim wording |
|---|---|---|---|---|---|---|---|
| B vs A | overall | 22 | 22/29 | +1.021 | 0.04216 | [+0.898, +1.148] | superior (conditional on both arms solving, 22/29 instances) |
| C vs A | overall | 15 | 15/29 | -3.611 | 0.0007935 | [-3.988, -3.269] | inferior (conditional on both arms solving, 15/29 instances) |
| D vs A | overall | 13 | 13/29 | -1.788 | 0.002686 | [-1.929, -1.633] | inferior (conditional on both arms solving, 13/29 instances) |
| E-LLM vs D | overall | 12 | 12/29 | -0.406 | 0.3086 | [-0.582, -0.237] | not shown different (conditional on both arms solving, 12/29 instances) |
| E-LLM vs B | overall | 17 | 17/29 | -4.367 | 0.0002289 | [-4.668, -4.095] | inferior (conditional on both arms solving, 17/29 instances) |
| E-LLM vs E-rule | overall | 18 | 18/29 | -2.169 | 2.289e-05 | [-2.547, -1.810] | inferior (conditional on both arms solving, 18/29 instances) |
| B vs A | algebraic | 5 | 5/10 | +3.587 | 0.6875 | [+3.063, +4.140] | not testable (conditional on both arms solving, 5/10 instances) |
| C vs A | algebraic | 3 | 3/10 | -3.704 | 1 | [-3.880, -3.528] | not testable (conditional on both arms solving, 3/10 instances) |
| D vs A | algebraic | 5 | 5/10 | -1.914 | 0.6875 | [-2.118, -1.689] | not testable (conditional on both arms solving, 5/10 instances) |
| E-LLM vs D | algebraic | 5 | 5/10 | +0.220 | 1 | [+0.100, +0.416] | not testable (conditional on both arms solving, 5/10 instances) |
| E-LLM vs B | algebraic | 10 | 10/10 | -5.580 | 0.0293 | [-6.034, -5.212] | inferior (conditional on both arms solving, 10/10 instances) |
| E-LLM vs E-rule | algebraic | 10 | 10/10 | -2.174 | 0.005859 | [-2.700, -1.697] | inferior (conditional on both arms solving, 10/10 instances) |
| B vs A | continuous_nonconvex | 8 | 8/10 | +0.059 | 1 | [-0.036, +0.146] | not shown different (conditional on both arms solving, 8/10 instances) |
| C vs A | continuous_nonconvex | 8 | 8/10 | -3.014 | 0.1172 | [-3.685, -2.429] | not shown different (conditional on both arms solving, 8/10 instances) |
| D vs A | continuous_nonconvex | 8 | 8/10 | -1.709 | 0.1172 | [-1.896, -1.495] | not shown different (conditional on both arms solving, 8/10 instances) |
| E-LLM vs D | continuous_nonconvex | 7 | 7/10 | -0.853 | 0.1875 | [-1.130, -0.609] | not shown different (conditional on both arms solving, 7/10 instances) |
| E-LLM vs B | continuous_nonconvex | 7 | 7/10 | -2.634 | 0.1875 | [-3.002, -2.251] | not shown different (conditional on both arms solving, 7/10 instances) |
| E-LLM vs E-rule | continuous_nonconvex | 8 | 8/10 | -2.163 | 0.02344 | [-2.712, -1.613] | inferior (conditional on both arms solving, 8/10 instances) |
| B vs A | black_box | 6 | 6/6 | +0.808 | 0.4688 | [+0.658, +0.942] | not shown different (conditional on both arms solving, 6/6 instances) |
| C vs A | black_box | 3 | 3/6 | -5.133 | 1 | [-5.644, -4.488] | not testable (conditional on both arms solving, 3/6 instances) |
| D vs A | black_box | 0 | 0/6 | — | — | — | joint-success set empty (0/6 instances) |
| E-LLM vs D | black_box | 0 | 0/6 | — | — | — | joint-success set empty (0/6 instances) |
| E-LLM vs B | black_box | 0 | 0/6 | — | — | — | joint-success set empty (0/6 instances) |
| E-LLM vs E-rule | black_box | 0 | 0/6 | — | — | — | joint-success set empty (0/6 instances) |
| B vs A | multi_objective | 3 | 3/3 | -0.262 | 1 | [-0.337, -0.201] | not testable (conditional on both arms solving, 3/3 instances) |
| C vs A | multi_objective | 1 | 1/3 | -3.543 | 1 | [-3.543, -3.543] | not testable (conditional on both arms solving, 1/3 instances) |
| D vs A | multi_objective | 0 | 0/3 | — | — | — | joint-success set empty (0/3 instances) |
| E-LLM vs D | multi_objective | 0 | 0/3 | — | — | — | joint-success set empty (0/3 instances) |
| E-LLM vs B | multi_objective | 0 | 0/3 | — | — | — | joint-success set empty (0/3 instances) |
| E-LLM vs E-rule | multi_objective | 0 | 0/3 | — | — | — | joint-success set empty (0/3 instances) |
| B vs A | symbolically_disclosed | 10 | 10/12 | +0.688 | 1 | [+0.555, +0.820] | not shown different (conditional on both arms solving, 10/12 instances) |
| C vs A | symbolically_disclosed | 7 | 7/12 | -3.423 | 0.2031 | [-4.091, -2.755] | not shown different (conditional on both arms solving, 7/12 instances) |
| D vs A | symbolically_disclosed | 8 | 8/12 | -1.803 | 0.1094 | [-1.997, -1.580] | not shown different (conditional on both arms solving, 8/12 instances) |
| E-LLM vs D | symbolically_disclosed | 8 | 8/12 | -0.649 | 0.3906 | [-0.848, -0.433] | not shown different (conditional on both arms solving, 8/12 instances) |
| E-LLM vs B | symbolically_disclosed | 9 | 9/12 | -3.770 | 0.05859 | [-4.057, -3.473] | not shown different (conditional on both arms solving, 9/12 instances) |
| E-LLM vs E-rule | symbolically_disclosed | 10 | 10/12 | -2.375 | 0.005859 | [-2.901, -1.826] | inferior (conditional on both arms solving, 10/12 instances) |
| B vs A | structure_hidden | 4 | 4/9 | +0.445 | 1 | [+0.445, +0.445] | not testable (conditional on both arms solving, 4/9 instances) |
| C vs A | structure_hidden | 4 | 4/9 | -2.812 | 1 | [-2.812, -2.812] | not testable (conditional on both arms solving, 4/9 instances) |
| D vs A | structure_hidden | 3 | 3/9 | -1.778 | 1 | [-1.778, -1.778] | not testable (conditional on both arms solving, 3/9 instances) |
| E-LLM vs D | structure_hidden | 2 | 2/9 | -0.300 | 1 | [-0.300, -0.300] | not testable (conditional on both arms solving, 2/9 instances) |
| E-LLM vs B | structure_hidden | 6 | 6/9 | -4.796 | 0.4688 | [-5.009, -4.516] | not shown different (conditional on both arms solving, 6/9 instances) |
| E-LLM vs E-rule | structure_hidden | 6 | 6/9 | -2.150 | 0.09375 | [-2.659, -1.667] | not shown different (conditional on both arms solving, 6/9 instances) |
| B vs A | novel_composed | 8 | 8/8 | +1.726 | 0.1172 | [+1.540, +1.916] | not shown different (conditional on both arms solving, 8/8 instances) |
| C vs A | novel_composed | 4 | 4/8 | -4.739 | 1 | [-5.122, -4.255] | not testable (conditional on both arms solving, 4/8 instances) |
| D vs A | novel_composed | 2 | 2/8 | -1.741 | 1 | [-2.014, -1.467] | not testable (conditional on both arms solving, 2/8 instances) |
| E-LLM vs D | novel_composed | 2 | 2/8 | +0.458 | 1 | [+0.239, +0.678] | not testable (conditional on both arms solving, 2/8 instances) |
| E-LLM vs B | novel_composed | 2 | 2/8 | -5.763 | 1 | [-6.183, -5.343] | not testable (conditional on both arms solving, 2/8 instances) |
| E-LLM vs E-rule | novel_composed | 2 | 2/8 | -1.199 | 1 | [-1.806, -0.591] | not testable (conditional on both arms solving, 2/8 instances) |

## Censored time-to-target (evaluations) — all cells, descriptive

| comparison | scope | cells | censored | KM median T/E (budget fraction) | p |
|---|---|---|---|---|---|
| B vs A | overall | 580 | 128 | 0.0512 / 0.919 | 0.1632 |
| C vs A | overall | 580 | 241 | 0.015 / 0.919 | 9.999e-05 |
| D vs A | overall | 580 | 284 | 0.92 / 0.919 | 0.7509 |
| E-LLM vs D | overall | 580 | 293 | 0.57 / 0.92 | 0.8793 |
| E-LLM vs B | overall | 580 | 137 | 0.57 / 0.0512 | 0.0456 |
| E-LLM vs E-rule | overall | 580 | 129 | 0.57 / 0.61 | 0.8996 |
| B vs A | algebraic | 200 | 62 | 0.0006 / 0.908 | 0.0026 |
| C vs A | algebraic | 200 | 114 | 0.0125 / 0.908 | 0.015 |
| D vs A | algebraic | 200 | 124 | 0.907 / 0.908 | 1 |
| E-LLM vs D | algebraic | 200 | 62 | 0.342 / 0.907 | 0.6533 |
| E-LLM vs B | algebraic | 200 | 0 | 0.342 / 0.0006 | 0.0026 |
| E-LLM vs E-rule | algebraic | 200 | 0 | 0.342 / 0.342 | 0.0304 |
| B vs A | continuous_nonconvex | 200 | 58 | 1 / 0.923 | 0.1222 |
| C vs A | continuous_nonconvex | 200 | 43 | 0.00095 / 0.923 | 0.0026 |
| D vs A | continuous_nonconvex | 200 | 62 | 0.923 / 0.923 | 0.7509 |
| E-LLM vs D | continuous_nonconvex | 200 | 51 | 0.939 / 0.923 | 0.7036 |
| E-LLM vs B | continuous_nonconvex | 200 | 47 | 0.939 / 1 | 0.6706 |
| E-LLM vs E-rule | continuous_nonconvex | 200 | 30 | 0.939 / 0.835 | 0.5403 |
| B vs A | black_box | 120 | 7 | 0.0132 / 0.0813 | 0.0304 |
| C vs A | black_box | 120 | 57 | 0.0253 / 0.0813 | 0.2486 |
| D vs A | black_box | 120 | 67 | not reached / 0.0813 | 1 |
| E-LLM vs D | black_box | 120 | 120 | not reached / not reached | 1 |
| E-LLM vs B | black_box | 120 | 60 | not reached / 0.0132 | 1 |
| E-LLM vs E-rule | black_box | 120 | 60 | not reached / 0.595 | 1 |
| B vs A | multi_objective | 60 | 1 | 1 / 0.994 | 0.2486 |
| C vs A | multi_objective | 60 | 27 | not reached / 0.994 | 1 |
| D vs A | multi_objective | 60 | 31 | not reached / 0.994 | 1 |
| E-LLM vs D | multi_objective | 60 | 60 | not reached / not reached | 1 |
| E-LLM vs B | multi_objective | 60 | 30 | not reached / 1 | 1 |
| E-LLM vs E-rule | multi_objective | 60 | 39 | not reached / 0.343 | 1 |
| B vs A | symbolically_disclosed | 240 | 46 | 1 / 0.926 | 0.2969 |
| C vs A | symbolically_disclosed | 240 | 84 | 0.0238 / 0.926 | 0.0038 |
| D vs A | symbolically_disclosed | 240 | 81 | 0.92 / 0.926 | 1 |
| E-LLM vs D | symbolically_disclosed | 240 | 70 | 0.57 / 0.92 | 0.1805 |
| E-LLM vs B | symbolically_disclosed | 240 | 35 | 0.57 / 1 | 0.55 |
| E-LLM vs E-rule | symbolically_disclosed | 240 | 29 | 0.57 / 0.785 | 0.6731 |
| B vs A | structure_hidden | 180 | 69 | 0.0537 / 0.926 | 0.4489 |
| C vs A | structure_hidden | 180 | 75 | 0.00095 / 0.926 | 0.007299 |
| D vs A | structure_hidden | 180 | 124 | 0.923 / 0.926 | 1 |
| E-LLM vs D | structure_hidden | 180 | 97 | 0.6 / 0.923 | 0.0309 |
| E-LLM vs B | structure_hidden | 180 | 42 | 0.6 / 0.0537 | 0.131 |
| E-LLM vs E-rule | structure_hidden | 180 | 40 | 0.6 / 0.641 | 0.5381 |
| B vs A | novel_composed | 160 | 13 | 0.008 / 0.0849 | 0.007299 |
| C vs A | novel_composed | 160 | 82 | 0.0253 / 0.0849 | 0.1222 |
| D vs A | novel_composed | 160 | 79 | 0.427 / 0.0849 | 1 |
| E-LLM vs D | novel_composed | 160 | 126 | 0.342 / 0.427 | 0.4953 |
| E-LLM vs B | novel_composed | 160 | 60 | 0.342 / 0.008 | 0.4953 |
| E-LLM vs E-rule | novel_composed | 160 | 60 | 0.342 / 0.594 | 1 |

## Censored time-to-target (wall_clock) — all cells, descriptive

| comparison | scope | cells | censored | KM median T/E (budget fraction) | p |
|---|---|---|---|---|---|
| B vs A | overall | 580 | 128 | 3.61e-05 / 0.00087 | 0.0024 |
| C vs A | overall | 580 | 241 | 0.0298 / 0.00087 | 9.999e-05 |
| D vs A | overall | 580 | 284 | 0.00692 / 0.00087 | 9.999e-05 |
| E-LLM vs D | overall | 580 | 293 | 0.00759 / 0.00692 | 0.6536 |
| E-LLM vs B | overall | 580 | 137 | 0.00759 / 3.61e-05 | 9.999e-05 |
| E-LLM vs E-rule | overall | 580 | 129 | 0.00759 / 0.000551 | 9.999e-05 |
| B vs A | algebraic | 200 | 62 | 2.22e-05 / 0.00126 | 0.0026 |
| C vs A | algebraic | 200 | 114 | 0.0386 / 0.00126 | 0.06069 |
| D vs A | algebraic | 200 | 124 | 0.00736 / 0.00126 | 0.06069 |
| E-LLM vs D | algebraic | 200 | 62 | 0.0042 / 0.00736 | 0.0309 |
| E-LLM vs B | algebraic | 200 | 0 | 0.0042 / 2.22e-05 | 0.0026 |
| E-LLM vs E-rule | algebraic | 200 | 0 | 0.0042 / 0.000472 | 0.0026 |
| B vs A | continuous_nonconvex | 200 | 58 | 0.00116 / 0.00114 | 0.7874 |
| C vs A | continuous_nonconvex | 200 | 43 | 0.012 / 0.00114 | 0.007299 |
| D vs A | continuous_nonconvex | 200 | 62 | 0.00648 / 0.00114 | 0.007299 |
| E-LLM vs D | continuous_nonconvex | 200 | 51 | 0.0119 / 0.00648 | 0.007299 |
| E-LLM vs B | continuous_nonconvex | 200 | 47 | 0.0119 / 0.00116 | 0.007299 |
| E-LLM vs E-rule | continuous_nonconvex | 200 | 30 | 0.0119 / 0.00149 | 0.0038 |
| B vs A | black_box | 120 | 7 | 2.66e-05 / 6.15e-05 | 0.0304 |
| C vs A | black_box | 120 | 57 | not reached / 6.15e-05 | 0.0304 |
| D vs A | black_box | 120 | 67 | not reached / 6.15e-05 | 0.0304 |
| E-LLM vs D | black_box | 120 | 120 | not reached / not reached | 1 |
| E-LLM vs B | black_box | 120 | 60 | not reached / 2.66e-05 | 1 |
| E-LLM vs E-rule | black_box | 120 | 60 | not reached / 0.000158 | 1 |
| B vs A | multi_objective | 60 | 1 | 0.00105 / 0.00084 | 0.2486 |
| C vs A | multi_objective | 60 | 27 | not reached / 0.00084 | 0.2486 |
| D vs A | multi_objective | 60 | 31 | not reached / 0.00084 | 0.2486 |
| E-LLM vs D | multi_objective | 60 | 60 | not reached / not reached | 1 |
| E-LLM vs B | multi_objective | 60 | 30 | not reached / 0.00105 | 1 |
| E-LLM vs E-rule | multi_objective | 60 | 39 | not reached / 0.000135 | 1 |
| B vs A | symbolically_disclosed | 240 | 46 | 0.000531 / 0.000859 | 0.6585 |
| C vs A | symbolically_disclosed | 240 | 84 | 0.0479 / 0.000859 | 0.0026 |
| D vs A | symbolically_disclosed | 240 | 81 | 0.00659 / 0.000859 | 0.0026 |
| E-LLM vs D | symbolically_disclosed | 240 | 70 | 0.00957 / 0.00659 | 0.3127 |
| E-LLM vs B | symbolically_disclosed | 240 | 35 | 0.00957 / 0.000531 | 0.0038 |
| E-LLM vs E-rule | symbolically_disclosed | 240 | 29 | 0.00957 / 0.000579 | 0.0026 |
| B vs A | structure_hidden | 180 | 69 | 6.46e-05 / 0.00114 | 0.1259 |
| C vs A | structure_hidden | 180 | 75 | 0.00725 / 0.00114 | 0.1222 |
| D vs A | structure_hidden | 180 | 124 | 0.00649 / 0.00114 | 0.1222 |
| E-LLM vs D | structure_hidden | 180 | 97 | 0.00525 / 0.00649 | 0.5012 |
| E-LLM vs B | structure_hidden | 180 | 42 | 0.00525 / 6.46e-05 | 0.015 |
| E-LLM vs E-rule | structure_hidden | 180 | 40 | 0.00525 / 0.000926 | 0.015 |
| B vs A | novel_composed | 160 | 13 | 2.52e-05 / 6.66e-05 | 0.007299 |
| C vs A | novel_composed | 160 | 82 | not reached / 6.66e-05 | 0.007299 |
| D vs A | novel_composed | 160 | 79 | 0.00983 / 6.66e-05 | 0.007299 |
| E-LLM vs D | novel_composed | 160 | 126 | 0.0043 / 0.00983 | 0.4953 |
| E-LLM vs B | novel_composed | 160 | 60 | 0.0043 / 2.52e-05 | 0.4953 |
| E-LLM vs E-rule | novel_composed | 160 | 60 | 0.0043 / 0.000168 | 0.4953 |

## The v3 anomaly, re-read

```json
{
  "E-LLM vs B": {
    "censored_ttt_evaluations": {
      "median_ttt_budget_fraction": {
        "control": 0.05125,
        "treatment": 0.5702
      },
      "n_cells": 580,
      "n_censored": 137,
      "p": 0.04559544045595441
    },
    "conditional_cost_evaluations": {
      "claim_wording": "not shown different (conditional on both arms solving, 17/29 instances)",
      "coverage": "17/29",
      "n_instances": 17,
      "p": 0.0128631591796875,
      "p_holm": 0.072845458984375
    },
    "pos": {
      "n_informative": 13,
      "p": 0.01171875,
      "p_holm": 0.072845458984375,
      "verdict": "not shown different"
    }
  },
  "E-LLM vs D": {
    "censored_ttt_evaluations": {
      "median_ttt_budget_fraction": {
        "control": 0.92045,
        "treatment": 0.5702
      },
      "n_cells": 580,
      "n_censored": 293,
      "p": 0.8793120687931207
    },
    "conditional_cost_evaluations": {
      "claim_wording": "not shown different (conditional on both arms solving, 12/29 instances)",
      "coverage": "12/29",
      "n_instances": 12,
      "p": 0.791015625,
      "p_holm": 1.0
    },
    "pos": {
      "n_informative": 15,
      "p": 0.0052490234375,
      "p_holm": 0.04216432571411133,
      "verdict": "superior"
    }
  },
  "E-LLM vs E-rule": {
    "censored_ttt_evaluations": {
      "median_ttt_budget_fraction": {
        "control": 0.61,
        "treatment": 0.5702
      },
      "n_cells": 580,
      "n_censored": 129,
      "p": 0.8996100389961004
    },
    "conditional_cost_evaluations": {
      "claim_wording": "not shown different (conditional on both arms solving, 18/29 instances)",
      "coverage": "18/29",
      "n_instances": 18,
      "p": 0.463134765625,
      "p_holm": 0.463134765625
    },
    "pos": {
      "n_informative": 10,
      "p": 0.001953125,
      "p_holm": 0.00390625,
      "verdict": "inferior"
    }
  }
}
```
