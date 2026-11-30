# E15-10 benchmark & ablation campaign: does LLM help save real simulations?

Protocol `e15-10/v1` (`sha256:3fca4ed9a6f2228f`, frozen 2026-11-29T00:00:00Z). Case `e15.heat-1d-phase`, output `T_mid`, ladder `fdm-coarse`, `fdm-mid`, `fdm-fine`; the top rung costs 4104 flop_estimate per evaluation, about 30x the coarsest rung — the expensive-evaluation regime of the question. Regret target 0.5 K; analytic optimum 331.2050 K.

Arms: `fixed-doe`, `pure-bo`, `mf-bo`, `al`, `llm-al`, `al-physics`. Budgets are equal real-evaluation equivalents [10, 15, 30] on one shared master LHS per (budget, seed); seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Statistics are E14C-08 v4: one exact one-sided Wilcoxon per (comparison, budget, metric) over the declared seeds, Holm within (budget, metric), paired-bootstrap median difference CI (10000 resamples, seed 1410), Clopper-Pearson hit rates, no pooling across budgets, alpha 0.05. Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt git 7a10552, total 1093 s.

## LLM cost gate

**NOT RUN — awaiting user cost-ceiling confirmation.**

The acceptance names it: the LLM group runs only after the user confirms the ceiling. The proposed ceiling is 130 calls / 1.5 USD (10 seeds x 3 budgets x <=4 stall-triggered calls = 120 scheduled worst case, +10 headroom; worst-case reservation per call ~0.0085 USD at the pinned peak prices gives < $1.05, the ceiling rounds up with margin). Until it is confirmed, llm-al is recorded not_run with a worst-case reservation estimate built from every scheduled call's exact prompt, and H1 is reported as not tested.

Pre-approval estimate: the adaptive hook would have scheduled **82 calls**; worst-case reservation **0.0621 USD** at the pinned peak prices (single-call max 0.0008 USD, mean prompt 1729 wire chars). This is the figure the user is asked to approve before the LLM group runs.

## Arm summaries

Regret is stated twice on purpose: *mean/median regret* averages only the cells that reached a recommendation, so it always travels with the *completion* column it is conditional on; *penalized mean* charges each attempted-but-incomplete cell the worst regret seen at that budget, which is the number an arm cannot improve by failing on its hardest seeds. A gated group is not an attempt. *fit rec.* counts surrogate fits the recovery layer had to substitute (E15C-04).

### Budget 10 top-rung evaluations

| arm | completed | median real evals | mean regret (K) | penalized mean (K) | worst case (K) | hit rate [95% CP] | median flops | median wall (s) | mean LLM calls | LLM USD | fit rec. |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `al` | 10/10 (—) | 10.0 | 1.011 | — | — | 10% [0.00, 0.45] | 41040 | 1.20 | 0.0 | — | 0 |
| `al-physics` | 10/10 (—) | 10.0 | 2.289 | — | — | 0% [0.00, 0.31] | 41040 | 1.57 | 0.0 | — | 0 |
| `fixed-doe` | 10/10 (—) | 10.0 | 1.697 | — | — | 10% [0.00, 0.45] | 41040 | 0.02 | 0.0 | — | 0 |
| `llm-al` | 0/10 (—) | — | — | — | — | — | — | — | 1.4 | ~0.0104 (est.) | 0 |
| `mf-bo` | 10/10 (—) | 6.0 | 0.805 | — | — | 0% [0.00, 0.31] | 40984 | 23.98 | 0.0 | — | 0 |
| `pure-bo` | 10/10 (—) | 10.0 | 0.769 | — | — | 0% [0.00, 0.31] | 41040 | 0.99 | 0.0 | — | 0 |

### Budget 15 top-rung evaluations

| arm | completed | median real evals | mean regret (K) | penalized mean (K) | worst case (K) | hit rate [95% CP] | median flops | median wall (s) | mean LLM calls | LLM USD | fit rec. |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `al` | 10/10 (—) | 15.0 | 0.966 | — | — | 20% [0.03, 0.56] | 61560 | 1.24 | 0.0 | — | 0 |
| `al-physics` | 9/10 (—) | 12 | 2.116 | — | — | 11% [0.00, 0.48] | 49248 | 1.44 | 0.0 | — | 0 |
| `fixed-doe` | 10/10 (—) | 15.0 | 1.478 | — | — | 10% [0.00, 0.45] | 61560 | 0.02 | 0.0 | — | 0 |
| `llm-al` | 0/10 (—) | — | — | — | — | — | — | — | 3.2 | ~0.0243 (est.) | 0 |
| `mf-bo` | 10/10 (—) | 10.0 | 0.579 | — | — | 40% [0.12, 0.74] | 61496 | 22.06 | 0.0 | — | 0 |
| `pure-bo` | 10/10 (—) | 15.0 | 0.574 | — | — | 50% [0.19, 0.81] | 61560 | 1.26 | 0.0 | — | 0 |

### Budget 30 top-rung evaluations

| arm | completed | median real evals | mean regret (K) | penalized mean (K) | worst case (K) | hit rate [95% CP] | median flops | median wall (s) | mean LLM calls | LLM USD | fit rec. |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `al` | 10/10 (—) | 18.0 | 1.214 | — | — | 0% [0.00, 0.31] | 73872 | 1.02 | 0.0 | — | 0 |
| `al-physics` | 10/10 (—) | 12.0 | 2.514 | — | — | 0% [0.00, 0.31] | 49248 | 1.19 | 0.0 | — | 0 |
| `fixed-doe` | 10/10 (—) | 30.0 | 1.021 | — | — | 10% [0.00, 0.45] | 123120 | 0.03 | 0.0 | — | 0 |
| `llm-al` | 0/10 (—) | — | — | — | — | — | — | — | 3.6 | ~0.0274 (est.) | 0 |
| `mf-bo` | 10/10 (—) | 16.0 | 0.524 | — | — | 50% [0.19, 0.81] | 100896 | 39.59 | 0.0 | — | 0 |
| `pure-bo` | 10/10 (—) | 30.0 | 0.449 | — | — | 80% [0.44, 0.97] | 123120 | 2.62 | 0.0 | — | 0 |

## Pre-registered comparisons

Positive median difference favours the treatment (fewer real evaluations / lower regret, and a real-evaluation test never credits a treatment at worse regret). `hit ±` is the exact paired sign count (treatment-only − baseline-only hits). Holm-adjusted p within each (budget, metric) family. These tests are paired, so a pair whose cell did not complete is dropped and counted below; the arm summaries' penalized mean regret is the counterpart that keeps every attempted cell.

| budget | metric | comparison | contribution | n | median diff | 95% CI | hit ± | p (Holm) | reject |
| --: | --- | --- | --- | --: | --: | --: | --: | --: | :--: |
| 10 | real_evaluations | al-physics vs al | physics features | 10 | 0.000 | [0.000, 0.000] | 0-1 | 1.0000 | no |
| 10 | real_evaluations | llm-al vs al | LLM assistance | 0 | nan | [nan, nan] | 0-0 | 1.0000 | no |
| 10 | real_evaluations | mf-bo vs pure-bo | multi-fidelity | 10 | 4.000 | [-4.000, 4.000] | 0-0 | 1.0000 | no |
| 10 | real_evaluations | al vs pure-bo | active learning vs improvement-driven BO | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | no |
| 10 | real_evaluations | llm-al vs pure-bo | LLM-assisted AL vs the strongest non-LLM optimiser | 0 | nan | [nan, nan] | 0-0 | 1.0000 | no |
| 10 | real_evaluations | pure-bo vs fixed-doe | Bayesian optimisation over a fixed design | 10 | 0.000 | [0.000, 0.000] | 0-1 | 1.0000 | no |
| 10 | regret | al-physics vs al | physics features | 10 | -1.512 | [-2.133, -0.548] | 0-1 | 1.0000 | no |
| 10 | regret | llm-al vs al | LLM assistance | 0 | nan | [nan, nan] | 0-0 | 1.0000 | no |
| 10 | regret | mf-bo vs pure-bo | multi-fidelity | 10 | 0.023 | [-0.337, 0.171] | 0-0 | 1.0000 | no |
| 10 | regret | al vs pure-bo | active learning vs improvement-driven BO | 10 | -0.043 | [-0.226, 0.019] | 1-0 | 1.0000 | no |
| 10 | regret | llm-al vs pure-bo | LLM-assisted AL vs the strongest non-LLM optimiser | 0 | nan | [nan, nan] | 0-0 | 1.0000 | no |
| 10 | regret | pure-bo vs fixed-doe | Bayesian optimisation over a fixed design | 10 | 1.059 | [0.299, 1.585] | 0-1 | 0.0352 | yes |
| 15 | real_evaluations | al-physics vs al | physics features | 9 | -2.000 | [-3.000, 0.000] | 0-1 | 1.0000 | no |
| 15 | real_evaluations | llm-al vs al | LLM assistance | 0 | nan | [nan, nan] | 0-0 | 1.0000 | no |
| 15 | real_evaluations | mf-bo vs pure-bo | multi-fidelity | 10 | 5.000 | [-5.000, 5.000] | 1-2 | 0.9668 | no |
| 15 | real_evaluations | al vs pure-bo | active learning vs improvement-driven BO | 10 | 0.000 | [-1.500, 0.000] | 0-3 | 1.0000 | no |
| 15 | real_evaluations | llm-al vs pure-bo | LLM-assisted AL vs the strongest non-LLM optimiser | 0 | nan | [nan, nan] | 0-0 | 1.0000 | no |
| 15 | real_evaluations | pure-bo vs fixed-doe | Bayesian optimisation over a fixed design | 10 | 0.000 | [0.000, 0.000] | 4-0 | 1.0000 | no |
| 15 | regret | al-physics vs al | physics features | 9 | -1.145 | [-2.256, 0.000] | 0-1 | 1.0000 | no |
| 15 | regret | llm-al vs al | LLM assistance | 0 | nan | [nan, nan] | 0-0 | 1.0000 | no |
| 15 | regret | mf-bo vs pure-bo | multi-fidelity | 10 | 0.035 | [-0.078, 0.068] | 1-2 | 1.0000 | no |
| 15 | regret | al vs pure-bo | active learning vs improvement-driven BO | 10 | -0.232 | [-0.716, 0.000] | 0-3 | 1.0000 | no |
| 15 | regret | llm-al vs pure-bo | LLM-assisted AL vs the strongest non-LLM optimiser | 0 | nan | [nan, nan] | 0-0 | 1.0000 | no |
| 15 | regret | pure-bo vs fixed-doe | Bayesian optimisation over a fixed design | 10 | 0.826 | [0.442, 1.323] | 4-0 | 0.0117 | yes |
| 30 | real_evaluations | al-physics vs al | physics features | 10 | -2.000 | [-6.500, 0.000] | 0-0 | 1.0000 | no |
| 30 | real_evaluations | llm-al vs al | LLM assistance | 0 | nan | [nan, nan] | 0-0 | 1.0000 | no |
| 30 | real_evaluations | mf-bo vs pure-bo | multi-fidelity | 10 | -14.000 | [-14.000, 14.000] | 0-3 | 1.0000 | no |
| 30 | real_evaluations | al vs pure-bo | active learning vs improvement-driven BO | 10 | -12.000 | [-18.000, -9.000] | 0-8 | 1.0000 | no |
| 30 | real_evaluations | llm-al vs pure-bo | LLM-assisted AL vs the strongest non-LLM optimiser | 0 | nan | [nan, nan] | 0-0 | 1.0000 | no |
| 30 | real_evaluations | pure-bo vs fixed-doe | Bayesian optimisation over a fixed design | 10 | 0.000 | [0.000, 0.000] | 7-0 | 1.0000 | no |
| 30 | regret | al-physics vs al | physics features | 10 | -1.277 | [-2.202, 0.000] | 0-0 | 1.0000 | no |
| 30 | regret | llm-al vs al | LLM assistance | 0 | nan | [nan, nan] | 0-0 | 1.0000 | no |
| 30 | regret | mf-bo vs pure-bo | multi-fidelity | 10 | -0.059 | [-0.126, 0.003] | 0-3 | 1.0000 | no |
| 30 | regret | al vs pure-bo | active learning vs improvement-driven BO | 10 | -0.859 | [-0.993, -0.350] | 0-8 | 1.0000 | no |
| 30 | regret | llm-al vs pure-bo | LLM-assisted AL vs the strongest non-LLM optimiser | 0 | nan | [nan, nan] | 0-0 | 1.0000 | no |
| 30 | regret | pure-bo vs fixed-doe | Bayesian optimisation over a fixed design | 10 | 0.420 | [0.247, 1.002] | 7-0 | 0.0059 | yes |

## Verdict on the research question

At budget 10 the LLM arm did not run, so H1 is **not tested** — no estimate is a verdict. At budget 15 the LLM arm did not run, so H1 is **not tested** — no estimate is a verdict. At budget 30 the LLM arm did not run, so H1 is **not tested** — no estimate is a verdict. Per the pre-registered decision rule the research question is answered by this llm-al vs al row on the primary endpoint per budget; the null (H0) stands wherever a test fails to reject. Ablation rows: al-physics vs al isolates the physics features, mf-bo vs pure-bo isolates multi-fidelity.

## Deviations

- the task's multi-fidelity arm is realised as the E15-06 co-kriging arm (run_bo multi_fidelity=True) rather than an MF variant of the AL arm, so the MF ablation is a clean single-factor swap against pure-bo
- physics features enter at campaign level as the fitted surrogate's coordinates (featurized GP in the same loop), which is where the campaign can consume them; the E15-04 fit-quality comparison remains the fine-grained instrument
- E14C-03 adaptive invocation is realised as the stall-triggered hook (call when the loop is stuck, capped per cell), the same semantics the E15-08 page describes as the hook to add
- one case, not several: the ladder case with an independent analytic truth and a registered feature set is the only contract that supports all six arms; per-protocol a single case is a single sample set and its verdicts stay local to it

