# E14C-06 analytical structure recognition

Success rates per disclosure class, never pooled. Numerical baseline: campaign v3 arm B scored cells under the identical per-cell budget.

| class | scoring instances | analytical success | arm B success | misjudged | analytical evals/cell | arm B evals/cell |
|---|---|---|---|---|---|---|
| symbolically_disclosed | 12 | 8/12 | 105/120 | 0 | 110.7 | 13730.0 |
| structure_hidden | 9 | 8/9 | 78/90 | 0 | 65.1 | 6794.7 |
| novel_composed | 8 | 0/8 | 80/80 | 0 | 0.0 | 86.5 |

Mutation battery: 5/5 detected, 2 of them recognised-then-refuted (misjudgement path); honest-catalogue refutations: 0.

- `rastrigin_stated_vs_scored_shift`: refuted (detected=True) — expression names one shift, callables use another: the claimed optimum scores f != 0
- `rastrigin_mixed_amplitude`: declined (detected=True) — one coordinate has amplitude 15: no shared profile, decline
- `rosenbrock_broken_chain`: declined (detected=True) — the zero set is inconsistent: every base cannot vanish at once, decline
- `ackley_stated_vs_scored_shift`: refuted (detected=True) — claim x = s (data), callables use s' != s: objective mismatch
- `rastrigin_shift_outside_box`: declined (detected=True) — s[2] = 1.9 is outside [-1.5, 1.5]: the claim must die on feasibility
