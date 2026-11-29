# E15-05 Bayesian optimization vs the E14 black-box solvers, at one evaluation budget

Budget **50** evaluations, **10** paired seeds (0…9), arms: Bayesian optimization plus the E14 black-box solvers that accept each problem (differential evolution always; CMA-ES only where its backend is installed and there are no constraints). Every objective call is a real simulation reached through a `ToolCall`; every final candidate is independently re-evaluated by the E14 verification guard before it is reported.

Statistics follow E14C-08 (v4): one exact Wilcoxon test per (case, baseline) over that case's own seed set, Holm-adjusted within the case, and a paired bootstrap on the median difference. A case is never pooled with another to make a headline number.

| case | arms | BO median | BO feas | per-baseline: median · p_holm · verdict |
|---|---|---|---|---|
| Steady 1-D heat conduction (d=5, flux-capped) | DE | 225.5 | 100% | DE 258.8 p=0.000977 bo better |
| Sine-quadrature simulation (d=3) | DE | -0.54 | 100% | DE -0.4784 p=0.042 bo better |
| Hohmann transfer Δv surrogate (d=2) | DE | 8.405e-05 | 100% | DE 8.774e-05 p=0.000977 bo better |

## Steady 1-D heat conduction (d=5, flux-capped)

20 cells (10 seeds × 2 arms: BO, DE) at budget 50; the objective shown is the guard's re-measured value on the real simulation.

Reference (contract canonical point) objective: 337.5.

- **vs DE**: median improvement 32.87 [95% CI 13.23, 41.62] over 10 paired-feasible seeds; exact p 0.000977, Holm p 0.000977; BO strictly better on 10/10 paired seeds; DE feasible 100%, BO feasible 100%. Verdict: **bo better**.
- BO never reported convergence on any seed: yes. Guard verdict passed on 100% of BO cells; median BO evaluation spend 24/50.

## Sine-quadrature simulation (d=3)

20 cells (10 seeds × 2 arms: BO, DE) at budget 50; the objective shown is the guard's re-measured value on the real simulation.

Reference (contract canonical point) objective: 2.

- **vs DE**: median improvement 0.05987 [95% CI 0.02808, 0.2433] over 10 paired-feasible seeds; exact p 0.042, Holm p 0.042; BO strictly better on 9/10 paired seeds; DE feasible 100%, BO feasible 100%. Verdict: **bo better**.
- BO never reported convergence on any seed: yes. Guard verdict passed on 100% of BO cells; median BO evaluation spend 50/50.

## Hohmann transfer Δv surrogate (d=2)

20 cells (10 seeds × 2 arms: BO, DE) at budget 50; the objective shown is the guard's re-measured value on the real simulation.

Reference (contract canonical point) objective: 3.893.

- **vs DE**: median improvement 3.646e-06 [95% CI 1.386e-06, 5.691e-06] over 10 paired-feasible seeds; exact p 0.000977, Holm p 0.000977; BO strictly better on 10/10 paired seeds; DE feasible 100%, BO feasible 100%. Verdict: **bo better**.
- BO never reported convergence on any seed: yes. Guard verdict passed on 100% of BO cells; median BO evaluation spend 11/50.
