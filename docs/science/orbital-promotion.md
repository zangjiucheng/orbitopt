# Multi-fidelity orbital promotion

`orbitopt.science.promotion` answers a different question from the
co-kriging study: not "which rung should the next evaluation buy", but
"can a cheap screening shortlist survive a higher-fidelity re-ranking".
The case is `e28.orbit-j2`, one expensive orbital propagation:

| rung | model | cost | error at the canonical inputs |
|---|---|---|---|
| `kepler-2body` | Keplerian, no J2 | 40 flops | ~32 km |
| `rk4-j2-coarse` | RK4 + J2, 32 steps/orbit | 1,216 flops | ~2.2 km |
| `rk4-j2-mid` | RK4 + J2, 128 steps/orbit | 4,776 flops | ~5 m |
| `rk4-j2-fine` | RK4 + J2, 512 steps/orbit | 19,016 flops | ~2 cm |

The reference is an independent DOP853 integration of the same equations;
the reference tolerance is sized to that Keplerian rung (40 km), so its
check passes on its J2 omission alone and the agreement rows record
the real per-rung errors.

## Pinned budgets

Each stage of a `PromotionPlan` pins two budgets before any evaluation
runs: `max_evaluations` and `compute_budget` in the evaluator's own units,
guarded by `cost_ceiling_per_eval`. The next evaluation is refused when
`spent + ceiling` would exceed the budget, and an evaluation that reports
a different compute kind or breaks its ceiling raises `PromotionError`.
The ceiling for the orbital case is exact:
`orbital_j2.compute_ceiling(fidelity, a_min, t_max)` bounds the step
count over a window, since steps scale per orbital period.

## Promotion

The first stage evaluates a seeded Latin-hypercube design at the cheapest
rung. Each later stage re-evaluates only the previous stage's best
`promote_to_next` candidates, in ranked order, at a strictly higher rung.
The winner is the best observation at the final stage. A low-fidelity
score steers the search; it never stands as the result.

The benchmark (`benchmarks/bench_e28_01_orbital_promotion.py`) runs the
48 Kepler -> 12 coarse -> 6 fine plan against a fine-only control drawing
the same six fine evaluations, per seed, on miss distance to a fixed
target position. See the [benchmark report](../benchmarks/e28_01_orbital_promotion.md)
for the measured numbers; do not read a winner from this page.
