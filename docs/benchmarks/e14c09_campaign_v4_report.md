# E14C-09 — campaign v4 on deepseek-flash: run of record (first wave)

Task #452, epic #440. The task says "campaign v4": the formal scored campaign the plan calls v4, run on
`deepseek-flash` under the frozen statistical protocol v4 and the strict budgets of E14C-05. In freeze terms this
is **campaign v6** (`e14-10-campaign/6`): the v4 campaign freeze
([`results/e14-v4/freeze.json`](../../benchmarks/results/e14-v4/freeze.json)) was sealed against code that
predates E14C-05's budget enforcement and E14C-07's verification classes, and a freeze is never rewritten, so the
campaign runs under a new freeze at HEAD:
`benchmarks/results/e14-v6/freeze.json`, protocol digest `sha256:d7012b8dfcb0bce7f2cdfb7c69ce2eae8fa85b9b027d60055a57d8f54d6d5f51`,
code digest `sha256:efb09f6286db02c7872ae7684c259f9c0a1a0d14144876922330f9f67d622eb7`
(commit `fd9b2a8`). The analysis follows statistical protocol v4
([`e14c08_statistical_protocol_v4.md`](e14c08_statistical_protocol_v4.md), digest `sha256:97125546b855f3a903d4a2dfd42a654744f7ac02f321b0fad242d9839c1c8655`)
via `python benchmarks/e14_stats_v4.py analyze`. v1–v3 results and both older freezes are untouched.

## What ran, what did not, and why

| unit | state | reason |
|---|---|---|
| `cells.scoring.{A,B,E-rule,B-verify}.*` (32 shards, 1160 rows) | scored, sealed | ran on the compute host, 4-way parallel |
| `faults.scoring.*` (8 shards, 1008 graded fault paths) | scored, sealed | ran in the same pass |
| `cells.tuning.*` (64 shards) | not archived | same convention as v3/v5: the archive unit is the scoring split |
| `cells.scoring.{E-LLM,E-adaptive}.*` (16 shards) | **not_run** | no DeepSeek API key exists in this environment (`DEEPSEEK_API_KEY` is empty; no `~/.llm_env` on any reachable host) — nothing was spent and nothing was faked |
| `formulation.scoring` (1 shard) | **not_run** | same reason (the suite is model calls) |
| `cells.scoring.{C,D}.*` (16 shards) | **excluded** | the task fixes the comparison set to A, B, E-rule, E-LLM, E-adaptive + the analytical path; C (no solver) showed no value in v3 and D's compile path is exercised by the formulation suite itself |
| pipeline-smoke, all 137 shards incl. provider arms | ran offline (`MockProvider`) | plumbing evidence only, never scores |

Cost: **$0.00 spent**. The v3-approved **$5 hard stop** and the 14 210-call cap are recorded in the launcher
env and in `LLM_PROTOCOL`; E14C-05's per-cell budgets are enforced in the running code. Running the remaining
shards is mechanically complete once a `deepseek-flash` key and the cost confirmation are provided:
[`launchers/`](../../benchmarks/results/e14-v6/launchers) resumes from cassettes without repeating a paid call
(v3's provider-arm cost was $3.33 including C; without C the estimate is $1–3, inside the cap).
The E14C-05 strict budgets are active: `safety.budget_enforcement` in `analysis.json` passes 290/290 cells for
every arm with `max_used_over_budget ≤ 1.0` — no cell overspent.

### User decisions (2026-11-29)

- **Cost cap confirmed: $5 hard stop** (14 210-call cap), as approved for v3.
- **Model: `deepseek-flash`** (the frozen provider in `freeze.json`; the container's `deepseek-v4-flash`
  default is not used).
- **Arms C and D excluded** from this campaign, confirmed.
- **Verification runs on the user's local machine.** No `deepseek-flash` key exists in the container or on the
  compute host, so the provider shards are run locally with
  [`launchers/run-provider-shards-local.sh`](../../benchmarks/results/e14-v6/launchers/run-provider-shards-local.sh)
  (`LLM_API_KEY=... bash benchmarks/results/e14-v6/launchers/run-provider-shards-local.sh` from the repo root).
  It runs the 16 E-LLM/E-adaptive cell shards and `formulation.scoring` under the $5 stop, then
  reconcile → collect → verify → analyze → report → `e14_stats_v4.py analyze`. Already-written shards are skipped
  and cassette-held calls are replayed, so an interrupted run resumes without paying twice.
  Run it from a checkout whose code digest still equals the freeze's (`efb09f62…`), such as a worktree of
  this branch's tip. Any later change under `src/orbitopt/` moves the digest, including main's E13 commits
  once this branch is merged, and then `check_freeze` refuses every scored shard before a model call. Check with
  `python benchmarks/bench_e14_end_to_end.py plan --out benchmarks/results/e14-v6`: its `code_digest` must
  match `freeze.json`.

### Refreeze on main (2026-11-29, before any model call)

The v6 code digest hashed all of `src/orbitopt/`, so later merges to main moved it from `efb09f62…` to
`99958c7f…` and `check_freeze` refused every scored shard. `CODE_GLOBS` in `benchmarks/e14_common.py` now lists
only the files a scored run reads. They were measured with an `open()` audit hook in the runner and in every walled
cell over a pipeline-smoke of all 137 shards:

- the `bench_e14_*`, `e14_common`, `e14_llm` and `e14_spec` files (scope unchanged);
- `src/orbitopt/__init__.py`, `src/orbitopt/llm_env.py`, `src/orbitopt/agent/**`, `src/orbitopt/optimization/**`
  and `src/orbitopt/science/**`;
- `schemas/agent-*.json` and `schemas/optimization-*.json`;
- `tests/data/agent/formulation_cases.json`, which is new to the digest.

[`tests/test_e14c_09_code_scope.py`](../../tests/test_e14c_09_code_scope.py) fails if a run reads a repository file
outside that list. The protocol digest `d7012b8d…` and the spec digest `e5104c34…` are unchanged. The code digest
is now `sha256:b99814ad6170bd5067aad5685898f5fa464cfaec3658f32b7e91b2677abc3f86`, and the freeze content digest
changed from `88bdaa8b…` to `1ffd5aeb…`. The one in-scope code change since the old freeze is E15-05's
`scipy.bayesian_optimization` in `default_registry()`. E-rule traces now list it as a candidate, which moves
`trace_digest` in 160 rows, but no rule arm runs it. E-adaptive cells use it as the guard's alternate solver,
which is why `science` is in scope.

A, B, B-verify, E-rule and the fault matrix were re-run on `ubuntu2404-008` under the new freeze and resealed.
All 1160 cell rows and 2016 fault rows (1008 faults, each graded by `verify_result` and `verify_run`) match the sealed ones on success, status, stop, objective, evaluations and
verdict, and on every other field except wall clock and the digests over it (row, artifact and trace digests).
Solve rates and the evaluation statistics are unchanged. The wall-clock statistics move with wall clock. Two
Holm-adjusted p-values move with them because both share one Holm family, and no verdict changes. Run the provider
shards from main: `plan` must print `b99814ad…`. This replaces the `efb09f62…` instruction above.

### BO kept out of the campaign (2026-11-29, before any model call)

With `scipy.bayesian_optimization` in the registry, a pipeline-smoke rerun differed from the committed one in 55
E-adaptive rows, because the guard picked BO as its alternate solver. The runtime arms now solve and replay with
`campaign_registry()` in `benchmarks/e14_common.py`. That is `default_registry()` cut to the seven solver ids it
held before E15-05. `default_registry()` itself is unchanged. No scored process imports `orbitopt.science` any
more (measured with the audit hook over all 137 smoke shards), so `src/orbitopt/science/**` left `CODE_GLOBS`.
Refrozen: spec `e5104c34…` and protocol `d7012b8d…` are unchanged. The code digest is now
`sha256:ae5efc9f8f65eb785991ad3aaec146384b42c35a4948feaa726e829020ffc9ac`.

- Pipeline-smoke, all 137 shards, each on its original host (`ubuntu2404-006` and `-010`): all 4656 rows and the
  58 formulation rows match the committed smoke on every field except wall clock and the digests over it.
- A, B, B-verify, E-rule and the fault matrix were re-run on `ubuntu2404-008` and resealed: all 3176 rows match.
  Every non-volatile field, `trace_digest` included, equals the v6 rows sealed before E15-05. No verdict changes.

Run the provider shards from main: `plan` must print `ae5efc9f…`.

## Scored results so far (arms A, B, B-verify, E-rule)

Tables: [`tables.md`](../../benchmarks/results/e14-v6/tables.md) (v3-style), [`statistics-v4.md`](../../benchmarks/results/e14-v6/statistics-v4.md)
(protocol v4, one sample set per statistic). Headline (overall, protocol v4):

| arm | cells | solve rate | 95% CI |
|---|---|---|---|
| A | 290 | 0.652 | [0.572, 0.728] |
| B | 290 | 0.907 | [0.879, 0.948] |
| B-verify | 290 | 0.903 | [0.872, 0.945] |
| E-rule | 290 | 0.879 | [0.828, 0.938] |

- **B vs A**: superior on solve probability (Holm p 9e-5, rate-diff CI [+0.190, +0.328]); conditional on joint
  success (22/29 instances) B is also cheaper on evaluations (p 0.010, mean −ln-ratio +1.499). The split verdict
  is exactly what protocol v4 asks for: same sample per statistic, no spliced word.
- **Censored time-to-target** supports B (descriptive family; KM medians 0.051 vs 0.919 of budget, p 2e-5).
- **Fault injection** (hosts A, B, E-rule): 1008 graded paths, **0 false passes**, 993 with the typed reason
  named, 95% upper bound 0.003 — E14C-07's verification matrix replicates under the strict-budget code.
- **Equal-validation control**: B-verify gives up 0.4 pp of solve rate versus B (0.903 vs 0.907) at slightly
  *lower* mean evaluations (7493 vs 7814): verification is close to free, as E14C-07 found.
- **Analytical identification path** (E14C-06, [`results/e14c-06/`](../../benchmarks/results/e14c-06)): its
  numerical baseline is v3 arm B, and since v6 arm B is identical to v3 to the cell, the E14C-06 numbers
  (deterministic mutation battery: every injected semantic mutation detected, 0 false passes) carry over to
  v6 unchanged — the structure-recognition stage is already covered without any LLM call.

## v6 vs v3 rule-arm replication

A and B are identical to v3 to the cell (solve rates 0.6517 and 0.9069, 290/290). E-rule differs: v3 0.934,
v5 0.845, v6 0.879, and the stop distribution changes the interpretation — v3's E-rule stopped 89/290 cells by
`budget_exhausted:evaluations`, v5 and v6 stop 0 by budget (the runtime stops within budget instead). Part of
v3's E-rule headline was bought with budget overshoot that E14C-05 forbids; the strict-budget solve rate is
0.879 (mean evaluations 6411 vs v3's 9614). Reporting this is part of the point of the strict-budget protocol.

v5's A and B are not identical to v3 (A 186/290, B 260/290): 35 cells differ, all in shards that ran on host
`ubuntu2404-010` (A and B Ackley, A constrained quadratic, one A knapsack cell). Every v5 shard from another host
matches v3 to the cell, and v6 (later code, v3's host) matches v3 on all 580 A and B cells. That points to host
floating point, not a code change in the rule arms.

## What this campaign can and cannot yet say about LLM value

With provider arms unrun, this wave establishes the scored rule-arm baseline under protocol v4 on the exact
digests the provider shards will use, the fault/verification replication, and the replication of v3's rule arms.
The question the task asks — on which problem classes and at which stage (modelling, structure recognition,
failure diagnosis, iteration) the LLM pays — **cannot be answered from this wave and is deliberately not
answered here**; it needs the E-LLM/E-adaptive/formulation shards run through the committed launchers, then
`e14_stats_v4.py analyze` over the complete `cells.csv` (the analysis refuses a spliced verdict across sample
sets, so no partial substitute is reported). v2/v3 results remain in place and unmodified.
