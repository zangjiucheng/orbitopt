# E15C-03: expensive scientific benchmark — method comparison under equal total compute

Case `e15c.heat-2d-steady` (Steady 2-D conduction with a heterogeneous conductivity on an FDM mesh ladder (E15C-03 case)., digest sha256:0219b09d30c8d326): steady 2-D conduction with a heterogeneous conductivity, conservative five-point FDM, a fresh sparse LU per evaluation, closed-form manufactured reference. Budgets are **billed wall-clock milliseconds** (each arm's evaluator charges the solver's measured seconds), so equal budget means equal total simulation cost — not merely equal top-rung counts.

## Verified cost separation (measured, `measure_ladder`, repeats=3)

| rung | grid | billed ms/eval | wall s/eval | max error (K) | reference passed |
|---|---|---|---|---|---|
| `fdm-coarse` | 16 cells | 2.5 | 0.0027 | 4.253 | True |
| `fdm-mid` | 64 cells | 34.9 | 0.0336 | 0.265 | True |
| `fdm-fine` | 128 cells | 208.1 | 0.1884 | 0.066 | True |

Ratios (billed): mid/coarse **13.7x**, fine/mid **6.0x**, fine/coarse **82x** — the cost hierarchy the AC asks for is measured, not declared. The analytical reference rung costs nothing. Against the E15-10 ladder's top rung (0.48-1.30 ms) this fine rung is ~100x more expensive per evaluation: the regime where a campaign's wall clock is its science.

## Campaign

Arms `fixed-doe`, `pure-bo`, `mf-bo`, `al`, `llm-al`; budgets [20, 40, 80] top-rung equivalents (equal billed sim cost, = E x 208 ms); seeds [0, 1, 2, 3, 4, 5]; shared master LHS per (budget, seed); regret against the analytic optimum 328.7500 K, hit threshold 1.5 K; stop policy and per-step settings as in E15-10. Environment: Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt 0a41792; campaign wall 1206 s (slowest shard; shards ran in parallel).

## Per-arm, per-budget summary (means of the cost columns, medians of regret and wall)

| budget | arm | n | top evals | evals by rung | regret (med) | hit rate | sim s | surrogate s | planner s | wall s (med) |
|---|---|---|---|---|---|---|---|---|---|---|
| 20 | `fixed-doe` | 6 | 20.0 | coarse=0.0, fine=20.0, mid=0.0 | 8.729 K | 0.00 [0.00, 0.46] | 3.3 | 0.00 | 0.00 | 3.2 |
| 20 | `pure-bo` | 6 | 17.7 | fine=17.7 | 2.231 K | 0.33 [0.04, 0.78] | 3.4 | 9.29 | 0.07 | 14.1 |
| 20 | `mf-bo` | 6 | 9.5 | coarse=73.8, fine=9.5, mid=22.8 | 2.998 K | 0.00 [0.00, 0.46] | 3.4 | 173.33 | 2.37 | 189.9 |
| 20 | `al` | 6 | 10.8 | fine=10.8 | 7.103 K | 0.00 [0.00, 0.46] | 3.4 | 5.38 | 0.12 | 9.2 |
| 20 | `llm-al` | 6 | 12.7 | fine=12.7 | 6.170 K | 0.00 [0.00, 0.46] | 3.7 | 5.51 | 0.11 | 9.1 |
| 40 | `fixed-doe` | 6 | 40.0 | coarse=0.0, fine=40.0, mid=0.0 | 10.930 K | 0.00 [0.00, 0.46] | 11.9 | 0.00 | 0.00 | 8.7 |
| 40 | `pure-bo` | 6 | 26.8 | fine=26.8 | 2.007 K | 0.33 [0.04, 0.78] | 6.8 | 22.64 | 0.16 | 31.5 |
| 40 | `mf-bo` | 6 | 14.7 | coarse=103.7, fine=14.7, mid=29.7 | 2.002 K | 0.33 [0.04, 0.78] | 5.9 | 368.31 | 5.59 | 380.4 |
| 40 | `al` | 6 | 15.2 | fine=15.2 | 7.301 K | 0.00 [0.00, 0.46] | 3.8 | 7.28 | 0.14 | 10.0 |
| 40 | `llm-al` | 6 | 15.2 | fine=15.2 | 7.301 K | 0.00 [0.00, 0.46] | 3.4 | 7.82 | 0.14 | 10.6 |
| 80 | `fixed-doe` | 6 | 80.0 | coarse=0.0, fine=80.0, mid=0.0 | 7.350 K | 0.00 [0.00, 0.46] | 15.8 | 0.00 | 0.01 | 16.7 |
| 80 | `pure-bo` | 6 | 75.0 | fine=75.0 | 1.124 K | 0.83 [0.36, 1.00] | 13.6 | 54.79 | 0.42 | 71.1 |
| 80 | `mf-bo` | 6 | 13.7 | coarse=105.5, fine=13.7, mid=28.8 | 2.496 K | 0.17 [0.00, 0.64] | 5.7 | 324.90 | 4.96 | 371.5 |
| 80 | `al` | 6 | 14.5 | fine=14.5 | 5.042 K | 0.00 [0.00, 0.46] | 2.7 | 5.31 | 0.10 | 7.8 |
| 80 | `llm-al` | 6 | 14.5 | fine=14.5 | 5.042 K | 0.00 [0.00, 0.46] | 2.4 | 5.24 | 0.10 | 7.4 |

## Declared tests (one Wilcoxon per comparison x budget x metric, Holm within cell)

| budget | comparison | metric | n | median diff (baseline - treatment) | 95% CI | p_raw | p_holm | reject |
|---|---|---|---|---|---|---|---|---|
| 20 | llm-al vs al | regret | 6 | +0.0000 | [+0.0000, +0.9332] | 1.0000 | 1.0000 | no |
| 20 | mf-bo vs pure-bo | regret | 6 | -0.7670 | [-1.2365, -0.4716] | 1.0000 | 1.0000 | no |
| 20 | pure-bo vs fixed-doe | regret | 6 | +7.5386 | [+3.9628, +9.2475] | 0.0156 | 0.0938 | no |
| 20 | llm-al vs al | wall_s | 6 | -0.5955 | [-1.0926, +0.3812] | 0.9219 | 1.0000 | no |
| 20 | mf-bo vs pure-bo | wall_s | 6 | -174.8130 | [-192.8948, -131.2939] | 1.0000 | 1.0000 | no |
| 20 | pure-bo vs fixed-doe | wall_s | 6 | -10.8606 | [-11.7921, -5.8166] | 1.0000 | 1.0000 | no |
| 40 | llm-al vs al | regret | 6 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | 1.0000 | no |
| 40 | mf-bo vs pure-bo | regret | 6 | +0.1133 | [-1.1356, +0.9715] | 0.5000 | 1.0000 | no |
| 40 | pure-bo vs fixed-doe | regret | 6 | +9.1766 | [+5.9342, +12.7670] | 0.0156 | 0.0938 | no |
| 40 | llm-al vs al | wall_s | 6 | +0.2734 | [-2.5177, +1.8602] | 0.5781 | 1.0000 | no |
| 40 | mf-bo vs pure-bo | wall_s | 6 | -348.8429 | [-410.2722, -291.7002] | 1.0000 | 1.0000 | no |
| 40 | pure-bo vs fixed-doe | wall_s | 6 | -22.9199 | [-24.7891, -5.1896] | 0.9844 | 1.0000 | no |
| 80 | llm-al vs al | regret | 6 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | 1.0000 | no |
| 80 | mf-bo vs pure-bo | regret | 6 | -1.1580 | [-2.0410, -0.4345] | 1.0000 | 1.0000 | no |
| 80 | pure-bo vs fixed-doe | regret | 6 | +6.3876 | [+2.7790, +9.2490] | 0.0156 | 0.0938 | no |
| 80 | llm-al vs al | wall_s | 6 | +0.3380 | [-0.3516, +1.2443] | 0.1562 | 0.7812 | no |
| 80 | mf-bo vs pure-bo | wall_s | 6 | -296.4947 | [-327.1400, -176.8440] | 1.0000 | 1.0000 | no |
| 80 | pure-bo vs fixed-doe | wall_s | 6 | -53.9361 | [-64.9739, -39.9521] | 1.0000 | 1.0000 | no |

## Verdict (AC-3)

**E=20** (equal billed 4162 ms of fine-rung solve): no significant difference at this budget (p_holm 1.000 on regret, 1.000 on wall_s).

**E=40** (equal billed 8325 ms of fine-rung solve): no significant difference at this budget (p_holm 1.000 on regret, 1.000 on wall_s).

**E=80** (equal billed 16649 ms of fine-rung solve): no significant difference at this budget (p_holm 1.000 on regret, 1.000 on wall_s).

The LLM arm ran shadowed (no provider call was made or paid for); its Wilcoxon rows compare the identical AL path against itself and certify the harness, not the LLM contribution. Live LLM-assisted selection remains gated behind the E15-10 cost-ceiling rule: the states the stall hook recorded were priced with the pre-approval estimator instead.

Pre-approval estimate for the live LLM arm: **36 calls** scheduled by the stall hook across the campaign, worst-case reservation **0.0276 USD** at the pinned prices (https://api-docs.deepseek.com/quick_start/pricing, read 2026-11-28).

## Deviations

- COLLECTED from 6 single-seed shards (e15c_shard0.json, e15c_shard1.json, e15c_shard2.json, e15c_shard3.json, e15c_shard4.json, e15c_shard5.json); each shard measured its own ladder, and the merged statistics are identical to a sequential run of the same grid because every cell is independent

