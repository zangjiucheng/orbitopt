# E15-10 benchmark & ablation campaign: does LLM help save real simulations?

Protocol `e15-10/v1` (`sha256:3fca4ed9a6f2228f`, frozen 2026-11-29T00:00:00Z). Case `e15.heat-1d-phase`, output `T_mid`, ladder `fdm-coarse`, `fdm-mid`, `fdm-fine`; the top rung costs 4104 flop_estimate per evaluation, about 30x the coarsest rung — the expensive-evaluation regime of the question. Regret target 0.5 K; analytic optimum 331.2050 K.

Arms: `fixed-doe`, `pure-bo`, `mf-bo`, `al`, `llm-al`, `al-physics`. Budgets are equal real-evaluation equivalents [10, 15, 30] on one shared master LHS per (budget, seed); seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Statistics are E14C-08 v4: one exact one-sided Wilcoxon per (comparison, budget, metric) over the declared seeds, Holm within (budget, metric), paired-bootstrap median difference CI (10000 resamples, seed 1410), Clopper-Pearson hit rates, no pooling across budgets, alpha 0.05. Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt git 8f69615, total 0 s.

## LLM cost gate

**LIVE — the LLM arm ran under the user-confirmed ceiling.**

The llm-al arm made live provider calls under the Ledger hard stop (Ledger: benchmarks/e14_llm.py Ledger); the tables carry settled usage, not estimates.

## Arm summaries

Regret is stated twice on purpose: *mean/median regret* averages only the cells that reached a recommendation, so it always travels with the *completion* column it is conditional on; *penalized mean* charges each attempted-but-incomplete cell the worst regret seen at that budget, which is the number an arm cannot improve by failing on its hardest seeds. A gated group is not an attempt. *fit rec.* counts surrogate fits the recovery layer had to substitute (E15C-04).

### Budget 10 top-rung evaluations

| arm | completed | median real evals | mean regret (K) | penalized mean (K) | worst case (K) | hit rate [95% CP] | median flops | median wall (s) | mean LLM calls | LLM USD | fit rec. |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `al` | 10/10 (100%) | 10.0 | 1.011 | 1.011 | 2.505 | 10% [0.00, 0.45] | 41040 | 1.20 | 0.0 | — | 0 |
| `al-physics` | 10/10 (100%) | 10.0 | 2.289 | 2.289 | 4.064 | 0% [0.00, 0.31] | 41040 | 1.57 | 0.0 | — | 0 |
| `fixed-doe` | 10/10 (100%) | 10.0 | 1.697 | 1.697 | 2.663 | 10% [0.00, 0.45] | 41040 | 0.02 | 0.0 | — | 0 |
| `llm-al` | 10/10 (100%) | 10.0 | 0.992 | 0.992 | 2.505 | 20% [0.03, 0.56] | 41040 | 65.18 | 1.4 | — | 0 |
| `mf-bo` | 10/10 (100%) | 6.0 | 0.805 | 0.805 | 1.153 | 0% [0.00, 0.31] | 40984 | 23.98 | 0.0 | — | 0 |
| `pure-bo` | 10/10 (100%) | 10.0 | 0.769 | 0.769 | 0.980 | 0% [0.00, 0.31] | 41040 | 0.99 | 0.0 | — | 0 |

### Budget 15 top-rung evaluations

| arm | completed | median real evals | mean regret (K) | penalized mean (K) | worst case (K) | hit rate [95% CP] | median flops | median wall (s) | mean LLM calls | LLM USD | fit rec. |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `al` | 10/10 (100%) | 15.0 | 0.966 | 0.966 | 1.904 | 20% [0.03, 0.56] | 61560 | 1.24 | 0.0 | — | 0 |
| `al-physics` | 10/10 (100%) | 12.0 | 2.117 | 2.117 | 3.325 | 10% [0.00, 0.45] | 49248 | 1.54 | 0.0 | — | 1 |
| `fixed-doe` | 10/10 (100%) | 15.0 | 1.478 | 1.478 | 2.387 | 10% [0.00, 0.45] | 61560 | 0.02 | 0.0 | — | 0 |
| `llm-al` | 10/10 (100%) | 15.0 | 0.910 | 0.910 | 1.904 | 30% [0.07, 0.65] | 61560 | 115.81 | 3.2 | — | 0 |
| `mf-bo` | 10/10 (100%) | 10.0 | 0.579 | 0.579 | 0.753 | 40% [0.12, 0.74] | 61496 | 22.06 | 0.0 | — | 0 |
| `pure-bo` | 10/10 (100%) | 15.0 | 0.574 | 0.574 | 0.809 | 50% [0.19, 0.81] | 61560 | 1.26 | 0.0 | — | 0 |

### Budget 30 top-rung evaluations

| arm | completed | median real evals | mean regret (K) | penalized mean (K) | worst case (K) | hit rate [95% CP] | median flops | median wall (s) | mean LLM calls | LLM USD | fit rec. |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `al` | 10/10 (100%) | 18.0 | 1.214 | 1.214 | 2.238 | 0% [0.00, 0.31] | 73872 | 1.02 | 0.0 | — | 0 |
| `al-physics` | 10/10 (100%) | 12.0 | 2.514 | 2.514 | 4.122 | 0% [0.00, 0.31] | 49248 | 1.19 | 0.0 | — | 0 |
| `fixed-doe` | 10/10 (100%) | 30.0 | 1.021 | 1.021 | 1.829 | 10% [0.00, 0.45] | 123120 | 0.03 | 0.0 | — | 0 |
| `llm-al` | 10/10 (100%) | 18.0 | 1.214 | 1.214 | 2.238 | 0% [0.00, 0.31] | 73872 | 135.96 | 3.6 | — | 0 |
| `mf-bo` | 10/10 (100%) | 16.0 | 0.524 | 0.524 | 0.723 | 50% [0.19, 0.81] | 100896 | 39.59 | 0.0 | — | 0 |
| `pure-bo` | 10/10 (100%) | 30.0 | 0.449 | 0.449 | 0.622 | 80% [0.44, 0.97] | 123120 | 2.62 | 0.0 | — | 0 |

## Pre-registered comparisons

Positive median difference favours the treatment (fewer real evaluations / lower regret, and a real-evaluation test never credits a treatment at worse regret). `hit ±` is the exact paired sign count (treatment-only − baseline-only hits). Holm-adjusted p within each (budget, metric) family. These tests are paired, so a pair whose cell did not complete is dropped and counted below; the arm summaries' penalized mean regret is the counterpart that keeps every attempted cell.

| budget | metric | comparison | contribution | n | median diff | 95% CI | hit ± | p (Holm) | reject |
| --: | --- | --- | --- | --: | --: | --: | --: | --: | :--: |
| 10 | real_evaluations | al-physics vs al | physics features | 10 | 0.000 | [0.000, 0.000] | 0-1 | 1.0000 | no |
| 10 | real_evaluations | llm-al vs al | LLM assistance | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | no |
| 10 | real_evaluations | mf-bo vs pure-bo | multi-fidelity | 10 | 4.000 | [-4.000, 4.000] | 0-0 | 1.0000 | no |
| 10 | real_evaluations | al vs pure-bo | active learning vs improvement-driven BO | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | no |
| 10 | real_evaluations | llm-al vs pure-bo | LLM-assisted AL vs the strongest non-LLM optimiser | 10 | 0.000 | [0.000, 0.000] | 2-0 | 1.0000 | no |
| 10 | real_evaluations | pure-bo vs fixed-doe | Bayesian optimisation over a fixed design | 10 | 0.000 | [0.000, 0.000] | 0-1 | 1.0000 | no |
| 10 | regret | al-physics vs al | physics features | 10 | -1.512 | [-2.133, -0.548] | 0-1 | 1.0000 | no |
| 10 | regret | llm-al vs al | LLM assistance | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | no |
| 10 | regret | mf-bo vs pure-bo | multi-fidelity | 10 | 0.023 | [-0.337, 0.171] | 0-0 | 1.0000 | no |
| 10 | regret | al vs pure-bo | active learning vs improvement-driven BO | 10 | -0.043 | [-0.226, 0.019] | 1-0 | 1.0000 | no |
| 10 | regret | llm-al vs pure-bo | LLM-assisted AL vs the strongest non-LLM optimiser | 10 | -0.043 | [-0.226, 0.060] | 2-0 | 1.0000 | no |
| 10 | regret | pure-bo vs fixed-doe | Bayesian optimisation over a fixed design | 10 | 1.059 | [0.299, 1.585] | 0-1 | 0.0352 | yes |
| 15 | real_evaluations | al-physics vs al | physics features | 10 | -2.500 | [-3.000, 0.000] | 0-1 | 1.0000 | no |
| 15 | real_evaluations | llm-al vs al | LLM assistance | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | no |
| 15 | real_evaluations | mf-bo vs pure-bo | multi-fidelity | 10 | 5.000 | [-5.000, 5.000] | 1-2 | 0.9668 | no |
| 15 | real_evaluations | al vs pure-bo | active learning vs improvement-driven BO | 10 | 0.000 | [-1.500, 0.000] | 0-3 | 1.0000 | no |
| 15 | real_evaluations | llm-al vs pure-bo | LLM-assisted AL vs the strongest non-LLM optimiser | 10 | 0.000 | [-1.500, 0.000] | 1-3 | 1.0000 | no |
| 15 | real_evaluations | pure-bo vs fixed-doe | Bayesian optimisation over a fixed design | 10 | 0.000 | [0.000, 0.000] | 4-0 | 1.0000 | no |
| 15 | regret | al-physics vs al | physics features | 10 | -1.321 | [-2.186, 0.000] | 0-1 | 1.0000 | no |
| 15 | regret | llm-al vs al | LLM assistance | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | no |
| 15 | regret | mf-bo vs pure-bo | multi-fidelity | 10 | 0.035 | [-0.078, 0.068] | 1-2 | 1.0000 | no |
| 15 | regret | al vs pure-bo | active learning vs improvement-driven BO | 10 | -0.232 | [-0.716, 0.000] | 0-3 | 1.0000 | no |
| 15 | regret | llm-al vs pure-bo | LLM-assisted AL vs the strongest non-LLM optimiser | 10 | -0.089 | [-0.716, 0.000] | 1-3 | 1.0000 | no |
| 15 | regret | pure-bo vs fixed-doe | Bayesian optimisation over a fixed design | 10 | 0.826 | [0.442, 1.323] | 4-0 | 0.0117 | yes |
| 30 | real_evaluations | al-physics vs al | physics features | 10 | -2.000 | [-6.500, 0.000] | 0-0 | 1.0000 | no |
| 30 | real_evaluations | llm-al vs al | LLM assistance | 10 | 0.000 | [0.000, 0.000] | 0-0 | 1.0000 | no |
| 30 | real_evaluations | mf-bo vs pure-bo | multi-fidelity | 10 | -14.000 | [-14.000, 14.000] | 0-3 | 1.0000 | no |
| 30 | real_evaluations | al vs pure-bo | active learning vs improvement-driven BO | 10 | -12.000 | [-18.000, -9.000] | 0-8 | 1.0000 | no |
| 30 | real_evaluations | llm-al vs pure-bo | LLM-assisted AL vs the strongest non-LLM optimiser | 10 | -12.000 | [-18.000, -9.000] | 0-8 | 1.0000 | no |
| 30 | real_evaluations | pure-bo vs fixed-doe | Bayesian optimisation over a fixed design | 10 | 0.000 | [0.000, 0.000] | 7-0 | 1.0000 | no |
| 30 | regret | al-physics vs al | physics features | 10 | -1.277 | [-2.202, 0.000] | 0-0 | 1.0000 | no |
| 30 | regret | llm-al vs al | LLM assistance | 10 | 0.000 | [0.000, 0.000] | 0-0 | 1.0000 | no |
| 30 | regret | mf-bo vs pure-bo | multi-fidelity | 10 | -0.059 | [-0.126, 0.003] | 0-3 | 1.0000 | no |
| 30 | regret | al vs pure-bo | active learning vs improvement-driven BO | 10 | -0.859 | [-0.993, -0.350] | 0-8 | 1.0000 | no |
| 30 | regret | llm-al vs pure-bo | LLM-assisted AL vs the strongest non-LLM optimiser | 10 | -0.859 | [-0.993, -0.350] | 0-8 | 1.0000 | no |
| 30 | regret | pure-bo vs fixed-doe | Bayesian optimisation over a fixed design | 10 | 0.420 | [0.247, 1.002] | 7-0 | 0.0059 | yes |

## Verdict on the research question

At budget 10: llm-al vs al does not reject (Holm p 1.0000) — a **tie reported in full**, exactly the negative result the protocol promises to keep. At budget 15: llm-al vs al does not reject (Holm p 1.0000) — a **tie reported in full**, exactly the negative result the protocol promises to keep. At budget 30: llm-al vs al does not reject (Holm p 1.0000) — a **tie reported in full**, exactly the negative result the protocol promises to keep. Per the pre-registered decision rule the research question is answered by this llm-al vs al row on the primary endpoint per budget; the null (H0) stands wherever a test fails to reject. Ablation rows: al-physics vs al isolates the physics features, mf-bo vs pure-bo isolates multi-fidelity.

## Deviations

- the task's multi-fidelity arm is realised as the E15-06 co-kriging arm (run_bo multi_fidelity=True) rather than an MF variant of the AL arm, so the MF ablation is a clean single-factor swap against pure-bo
- physics features enter at campaign level as the fitted surrogate's coordinates (featurized GP in the same loop), which is where the campaign can consume them; the E15-04 fit-quality comparison remains the fine-grained instrument
- E14C-03 adaptive invocation is realised as the stall-triggered hook (call when the loop is stuck, capped per cell), the same semantics the E15-08 page describes as the hook to add
- one case, not several: the ladder case with an independent analytic truth and a registered feature set is the only contract that supports all six arms; per-protocol a single case is a single sample set and its verdicts stay local to it
- RUN DEVIATION: the live provider is 'qwen3.8-flash-next' (kind openai_compat), not the protocol-pinned 'deepseek-flash' — the execution environment carries no credentials for the pinned provider; the ledger's 130-call and $1.50 hard stops bind the substitute all the same, and the self-hosted endpoint bills no per-token API price, so settled USD is the truth at zero
- RUN DEVIATION: live per-reply budget 6000 tokens (protocol 400) and per-cell token budget 144000 — the live provider is a reasoning model whose thinking span alone exceeds the protocol's budget, which was pinned for a non-reasoning model; every protocol cap that binds what the arm buys (calls per cell, proposals per call) is unchanged

## LLM accounting

The live arm scheduled **82 hook calls** and settled **100 provider completions** on the ledger (`benchmarks/results/e15/llm_ledger.jsonl`; 18 were schema-repair retries, each capped by the cell meter and the campaign ledger alike) against the approved ceiling of 130 calls / 1.50 USD — 63% of the call ceiling. Structured-output failures counted at the state: 34; proposals accepted after clamping: 192; of those adopted as improvements: 2.

Tokens: 70,309 in, 466,758 out — the substitute model is a reasoning model and its thinking span is billed as output, under the raised per-reply budget of 6000 tokens recorded as a deviation. LLM wall time 2940 s across the campaign, 29.4 s per provider completion on average. Every call is replayable from the cassettes in `benchmarks/results/e15/cassettes`.

Settled spend **0.0000 USD** against the 1.50 USD ceiling: the substitute provider's price row is zero, so the ledger settles at the truth at zero — and its reservations were zero too, priced the same way, so the dollar ceiling never had anything to refuse; the call ceiling saw 82 hook calls (100 ledger settlements) of 130, with the protocol's per-cell hook cap ending each cell first. Had the pinned provider (`deepseek-flash`) answered the same prompts at the pinned prices, the upper bound — every input token billed as a cache miss — would be **0.5812 USD**, well inside the approved cap; that figure is hypothetical, not spend.

