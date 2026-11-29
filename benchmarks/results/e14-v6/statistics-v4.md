# Campaign scored cells under statistical protocol v4

Protocol digest `sha256:97125546b855f3a903d4a2dfd42a654744f7ac02f321b0fad242d9839c1c8655`; cells from `benchmarks/results/e14-v6/cells.csv`; arms analysed: A, B, B-verify, E-rule. Every statistic is stamped with its own sample set; no verdict splices families. Scores for arms absent from these cells are not in scope here.

## Solve-rate marginals (overall; all cells, cluster bootstrap CI)

| arm | cells | instances | solve rate | 95% CI |
|---|---|---|---|---|
| A | 290 | 29 | 0.652 | [0.572, 0.728] |
| B | 290 | 29 | 0.907 | [0.879, 0.948] |
| B-verify | 290 | 29 | 0.903 | [0.872, 0.945] |
| E-rule | 290 | 29 | 0.879 | [0.828, 0.938] |

## Probability of solving (all cells; verdict allowed)

| comparison | scope | n_inst | informative | p_holm | CI | verdict |
|---|---|---|---|---|---|---|
| B vs A | overall | 29 | 16 | 9.155e-05 | [+0.190, +0.328] | superior |
| B vs A | algebraic | 10 | 9 | 0.01172 | [+0.440, +0.810] | superior |
| B vs A | continuous_nonconvex | 10 | 2 | 0.9219 | [+0.000, +0.090] | not testable |
| B vs A | black_box | 6 | 4 | 0.125 | [+0.033, +0.233] | not testable |
| B vs A | multi_objective | 3 | 1 | 1 | [+0.000, +0.100] | not testable |
| B vs A | symbolically_disclosed | 12 | 5 | 0.1875 | [+0.100, +0.175] | not testable |
| B vs A | structure_hidden | 9 | 5 | 0.1875 | [+0.389, +0.556] | not testable |
| B vs A | novel_composed | 8 | 6 | 0.03125 | [+0.062, +0.275] | superior |

## Conditional cost (evaluations) — joint-success instances only (verdict is conditional)

| comparison | scope | joint n | coverage | mean −ln ratio | p_holm | CI | claim wording |
|---|---|---|---|---|---|---|---|
| B vs A | overall | 22 | 22/29 | +1.499 | 0.01041 | [+1.221, +1.768] | superior (conditional on both arms solving, 22/29 instances) |
| B vs A | algebraic | 5 | 5/10 | +4.969 | 0.125 | [+4.184, +5.755] | not testable (conditional on both arms solving, 5/10 instances) |
| B vs A | continuous_nonconvex | 8 | 8/10 | -0.035 | 0.375 | [-0.045, -0.023] | not shown different (conditional on both arms solving, 8/10 instances) |
| B vs A | black_box | 6 | 6/6 | +1.413 | 0.09375 | [+0.749, +2.119] | not shown different (conditional on both arms solving, 6/6 instances) |
| B vs A | multi_objective | 3 | 3/3 | -0.025 | 0.75 | [-0.063, -0.005] | not testable (conditional on both arms solving, 3/3 instances) |
| B vs A | symbolically_disclosed | 10 | 10/12 | +0.988 | 1 | [+0.763, +1.214] | not shown different (conditional on both arms solving, 10/12 instances) |
| B vs A | structure_hidden | 4 | 4/9 | +0.687 | 1 | [+0.687, +0.687] | not testable (conditional on both arms solving, 4/9 instances) |
| B vs A | novel_composed | 8 | 8/8 | +2.542 | 0.02344 | [+1.935, +3.156] | superior (conditional on both arms solving, 8/8 instances) |

## Conditional cost (wall_clock) — joint-success instances only (verdict is conditional)

| comparison | scope | joint n | coverage | mean −ln ratio | p_holm | CI | claim wording |
|---|---|---|---|---|---|---|---|
| B vs A | overall | 22 | 22/29 | +1.557 | 0.005703 | [+1.380, +1.734] | superior (conditional on both arms solving, 22/29 instances) |
| B vs A | algebraic | 5 | 5/10 | +2.936 | 0.125 | [+2.476, +3.446] | not testable (conditional on both arms solving, 5/10 instances) |
| B vs A | continuous_nonconvex | 8 | 8/10 | +0.060 | 0.9219 | [-0.034, +0.149] | not shown different (conditional on both arms solving, 8/10 instances) |
| B vs A | black_box | 6 | 6/6 | +3.301 | 0.09375 | [+2.812, +3.789] | not shown different (conditional on both arms solving, 6/6 instances) |
| B vs A | multi_objective | 3 | 3/3 | -0.233 | 0.75 | [-0.292, -0.175] | not testable (conditional on both arms solving, 3/3 instances) |
| B vs A | symbolically_disclosed | 10 | 10/12 | +0.543 | 1 | [+0.426, +0.661] | not shown different (conditional on both arms solving, 10/12 instances) |
| B vs A | structure_hidden | 4 | 4/9 | +0.431 | 1 | [+0.431, +0.431] | not testable (conditional on both arms solving, 4/9 instances) |
| B vs A | novel_composed | 8 | 8/8 | +3.388 | 0.02344 | [+2.990, +3.800] | superior (conditional on both arms solving, 8/8 instances) |

## Censored time-to-target (evaluations) — all cells, descriptive

| comparison | scope | cells | censored | KM median T/E (budget fraction) | p |
|---|---|---|---|---|---|
| B vs A | overall | 580 | 128 | 0.0512 / 0.919 | 0.1632 |
| B vs A | algebraic | 200 | 62 | 0.0006 / 0.908 | 0.0026 |
| B vs A | continuous_nonconvex | 200 | 58 | 1 / 0.923 | 0.1222 |
| B vs A | black_box | 120 | 7 | 0.0132 / 0.0813 | 0.0304 |
| B vs A | multi_objective | 60 | 1 | 1 / 0.994 | 0.2486 |
| B vs A | symbolically_disclosed | 240 | 46 | 1 / 0.926 | 0.2969 |
| B vs A | structure_hidden | 180 | 69 | 0.0537 / 0.926 | 0.4489 |
| B vs A | novel_composed | 160 | 13 | 0.008 / 0.0849 | 0.007299 |

## Censored time-to-target (wall_clock) — all cells, descriptive

| comparison | scope | cells | censored | KM median T/E (budget fraction) | p |
|---|---|---|---|---|---|
| B vs A | overall | 580 | 128 | 6.54e-05 / 0.00111 | 0.0007999 |
| B vs A | algebraic | 200 | 62 | 4.09e-05 / 0.00127 | 0.0026 |
| B vs A | continuous_nonconvex | 200 | 58 | 0.00118 / 0.00116 | 0.3323 |
| B vs A | black_box | 120 | 7 | 3.28e-05 / 0.00109 | 0.0304 |
| B vs A | multi_objective | 60 | 1 | 0.00115 / 0.000945 | 0.2486 |
| B vs A | symbolically_disclosed | 240 | 46 | 0.000541 / 0.00096 | 0.4914 |
| B vs A | structure_hidden | 180 | 69 | 7.89e-05 / 0.00117 | 0.06979 |
| B vs A | novel_composed | 160 | 13 | 4.16e-05 / 0.00116 | 0.007299 |

## Performance and data profiles (descriptive; overall scope)

```json
{
  "A": {
    "data_profile": {
      "0.05": 0.034482758620689655,
      "0.1": 0.22758620689655173,
      "0.2": 0.2517241379310345,
      "0.3": 0.2689655172413793,
      "0.5": 0.2896551724137931,
      "0.7": 0.296551724137931,
      "1.0": 0.6517241379310345
    },
    "performance_profile": {
      "1.0": 0.010344827586206896,
      "1.5": 0.2206896551724138,
      "10.0": 0.4862068965517241,
      "100.0": 0.5724137931034483,
      "2.0": 0.3275862068965517,
      "20.0": 0.5206896551724138,
      "3.0": 0.4241379310344828,
      "5.0": 0.4413793103448276,
      "50.0": 0.5275862068965518
    }
  },
  "B": {
    "data_profile": {
      "0.05": 0.4827586206896552,
      "0.1": 0.5517241379310345,
      "0.2": 0.5517241379310345,
      "0.3": 0.5517241379310345,
      "0.5": 0.5517241379310345,
      "0.7": 0.5517241379310345,
      "1.0": 0.906896551724138
    },
    "performance_profile": {
      "1.0": 0.41379310344827586,
      "1.5": 0.6275862068965518,
      "10.0": 0.906896551724138,
      "100.0": 0.906896551724138,
      "2.0": 0.6827586206896552,
      "20.0": 0.906896551724138,
      "3.0": 0.7896551724137931,
      "5.0": 0.8379310344827586,
      "50.0": 0.906896551724138
    }
  },
  "B-verify": {
    "data_profile": {
      "0.05": 0.4482758620689655,
      "0.1": 0.5517241379310345,
      "0.2": 0.5517241379310345,
      "0.3": 0.5517241379310345,
      "0.5": 0.5517241379310345,
      "0.7": 0.5517241379310345,
      "1.0": 0.903448275862069
    },
    "performance_profile": {
      "1.0": 0.013793103448275862,
      "1.5": 0.49310344827586206,
      "10.0": 0.8344827586206897,
      "100.0": 0.903448275862069,
      "2.0": 0.5758620689655173,
      "20.0": 0.8689655172413793,
      "3.0": 0.696551724137931,
      "5.0": 0.7655172413793103,
      "50.0": 0.8689655172413793
    }
  },
  "E-rule": {
    "data_profile": {
      "0.05": 0.27586206896551724,
      "0.1": 0.3103448275862069,
      "0.2": 0.3448275862068966,
      "0.3": 0.3448275862068966,
      "0.5": 0.43103448275862066,
      "0.7": 0.6931034482758621,
      "1.0": 0.8793103448275862
    },
    "performance_profile": {
      "1.0": 0.49310344827586206,
      "1.5": 0.5275862068965518,
      "10.0": 0.596551724137931,
      "100.0": 0.8379310344827586,
      "2.0": 0.5275862068965518,
      "20.0": 0.696551724137931,
      "3.0": 0.5620689655172414,
      "5.0": 0.5620689655172414,
      "50.0": 0.7586206896551724
    }
  }
}
```
