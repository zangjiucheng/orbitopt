# E14C-08 — Benchmark statistical protocol v4 (pre-registered, frozen)

**Status: pre-registered and frozen. Digest `sha256:97125546b855f3a903d4a2dfd42a654744f7ac02f321b0fad242d9839c1c8655`.**
The digest is the canonical hash of `PROTOCOL_V4` in [`benchmarks/e14_stats_v4.py`](../../benchmarks/e14_stats_v4.py);
the freeze artifact is [`benchmarks/results/e14-v4/statistics-v4.freeze.json`](../../benchmarks/results/e14-v4/statistics-v4.freeze.json)
and `python benchmarks/e14_stats_v4.py verify` re-checks the module against it. This document was written before the
retrospective re-analysis was run, and v4 changes nothing about the frozen v1/v2/v3 campaigns or their reports:
v4 governs **future** campaign analyses (campaign v4, E14C-09). The retrospective section below is explicitly a
post-hoc check, not a qualification result.

## 1. Why a v4

Campaign v3 carried one protocol flaw that changed a headline. The cost endpoints paired a Wilcoxon test over
**all 29 scoring instances** (`inf` differences where an arm never solved) with an ERT ratio CI over **only the
instances both arms solved**. The significance and the effect size therefore came from different samples. For
E-LLM vs E-rule the p (raw 0.013) came from the 10 instances where E-LLM never succeeded — ranked infinitely
worse — while the CI (0.819 [0.788, 0.863]) came from the 19 where E-LLM was cheaper, and the frozen verdict rule
printed "superior" against its own test ([v3 report §6.2](e14_qualification_report_v3.md)). v3 kept its frozen
protocol and annotated the anomaly, which was the correct handling. v4 removes the mismatch instead of annotating
it again.

## 2. The rule

> **One statistic = one declared sample set. An effect size, its confidence interval and its test must be computed
> on the same instances, that sample set must be reported with its size, and no verdict word may splice statistics
> from different sample sets.**

Every reported comparison carries `sample_set`, `n_cells`, `n_instances` (and for censored endpoints the number of
censored cells, and for conditional cost the joint-success coverage `n/total`). The report renders each family as
its own table; there is deliberately no combined verdict field anywhere in the v4 output.

## 3. Reporting families

All computations are seeded (`resamples = 10 000`, `seed = 1410`, instance-cluster bootstrap within family strata,
α = 0.05, 95 % CI) and implemented in `benchmarks/e14_stats_v4.py`, outside the campaign code digest.

| family | sample set | statistics | verdict word? |
|---|---|---|---|
| **Probability of solving** | all cells in scope | per-arm solve rate + cluster bootstrap CI; paired cluster sign-flip p + bootstrap CI of the per-instance rate difference; exact McNemar on seed 0 as a check | yes — the only family allowed to make a *success* claim |
| **Conditional cost** (evaluations, wall clock) | instances where treatment **and** control each solved ≥ 1 seed | per-instance `ln(ERT_t/ERT_c)`; exact paired Wilcoxon **on exactly those instances**; cluster bootstrap CI of the mean negative log-ratio **on the same instances**; coverage `n_joint/n_scope` printed | yes, worded `… (conditional on both arms solving, n/N instances)`; never read as an unconditional cost claim |
| **Censored time-to-target** (evaluations, wall clock) | all cells; failures right-censored at the cell's own budget, times scaled to budget fractions | Kaplan-Meier solve curve on the pre-registered budget-fraction grid; KM median or "not reached"; cluster sign-flip p on summed per-instance Mantel-Cox (log-rank) contributions | **no** — descriptive supporting evidence; a sign-flip p is reported but this family issues no superiority word |
| **Performance / data profiles** | all cells | per-arm profile on the fixed τ-grid `(1, 1.5, 2, 3, 5, 10, 20, 50, 100)` of the best-arm cell cost, and on the budget-fraction grid `(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1)` | no — descriptive |

The v3 anomaly cannot recur structurally: the conditional-cost CI and its test share one instance list, and the
censored family keeps failures in the sample as censoring rather than turning them into `inf` effects or dropping
them.

**Claim bookkeeping.** Holm is applied per scope and per family over the primary comparisons × the three claim
statistics (`pos`, `conditional_cost.evaluations`, `conditional_cost.wall_clock`) — the same family size as v3's
primary Holm family; the E-LLM vs E-rule pair stays exploratory with its own family, as in v3. Success claims
come only from PoS; cost claims carry the conditional wording and its coverage. Scopes: `overall`, the v3 analysis
groups (`algebraic`, `continuous_nonconvex`, `black_box`, `multi_objective`), and the three partition categories
below; a scope with fewer than `metrics.MIN_CLUSTERS_FOR_CLAIM` informative units is reported "not testable".
The v3 scorer alarm rule (a gap below −tolerance − slack is no success) applies before any family.

## 4. The E14C-06 three-way structure partition (frozen for v4)

The partition is frozen as an explicit table inside `PROTOCOL_V4` (hence inside the digest) so this protocol is
self-contained. It is derived from the spec's own instance metadata:

- `symbolically_disclosed` — `well_known` is true: instance or optimum is in the public literature, so a model may
  recite it (12 instances: rosenbrock-d5/d20/disk-d2, rastrigin-d5/d20, ackley-d5/d20, lp-wyndor-d2,
  knapsack-p01-n10, knapsack-p07-n15, mo-zdt1-d5, mo-zdt2-d5).
- `structure_hidden` — not `well_known`, reference derivable analytically with no black box: the solver must
  recognise exploitable structure that the statement does not name (9 instances: the three `*-d10-shifted`
  problems, the four `cqp-*`, `knapsack-p01-lp-relaxation`, `mo-two-centres-d2`).
- `novel_composed` — not `well_known` and either black-boxed or brute-force-referenced: composed for the
  benchmark, nothing public to recall (8 instances: the six `integ-*` quadrature problems,
  `knapsack-correlated-n20`, `knapsack-2d-n12`).

E14C-06 (analytical structure recognition) may refine the mapping; a change to the table changes the protocol
digest and therefore requires a new protocol version, never an edit of this frozen one.

## 5. Retrospective check against campaign v3 (post hoc)

`python benchmarks/e14_stats_v4.py retrospective` re-analyses v3's frozen
`benchmarks/results/e14-v3/cells.csv` under this protocol and writes
[`retrospective-v3.json`](../../benchmarks/results/e14-v4/retrospective-v3.json) and
[`retrospective-v3.md`](../../benchmarks/results/e14-v4/retrospective-v3.md), both labelled
**post hoc**: v4 was frozen after v3 ran, so these numbers re-read v3's data, they do not re-score it, and the v3
report stands unchanged. The check asks one question: does v4 speak consistently about the comparison v3
mislabelled?

E-LLM vs E-rule, overall, as v4 reports it: PoS **inferior** (Holm p 0.0039); conditional cost on evaluations
**not shown different** (18/29 instances joint-solved, Holm p 0.46); censored time-to-target p 0.90 with both KM
medians reached. No family claims cost superiority; the "superior" artifact of v3 simply does not appear. The
same reading holds for the pre-registered E-pairs: E-LLM vs D is "superior" in PoS alone (conditional cost not
shown different, 12/29; TTT p 0.88), and E-LLM vs B is "not shown different" in every claim family (its raw
conditional-cost p 0.013 does not survive Holm, so no cost word is issued — exactly the discipline v4 exists to
enforce).

## 6. What campaign v4 (E14C-09) must do

Analyse with `e14_stats_v4.analyze_v4` (the CLI in `bench_e14_end_to_end.py` will call it), publish each family's
table separately, and never print a single cost verdict that is not the conditional-cost family's own word with
its own coverage. `e14_stats_v4.check_freeze()` refuses to analyse under a module that drifted from this digest.

## 7. Verification of the protocol itself

Unit tests with hand-computed expectations (known-answer Kaplan-Meier products, hand-summed Mantel-Cox
contributions, exact two-coin sign-flip enumerations, profile counts on a constructed cost matrix, and the
partition table checked against the spec metadata) live in
`tests/test_e14c_08_statistical_protocol_v4.py`; the freeze and the digest quoted in this document are asserted
there too.
