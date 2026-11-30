# The expensive-evaluation ablation campaign

The E15 question, asked its sharpest way: **when one science simulation costs
far more than an LLM call, does LLM-assisted optimisation reduce the number of
real simulation evaluations?** Task E15-10 answers it with a benchmark and an
ablation, under a protocol that was written, frozen and digested
(`sha256` in the report) *before* any arm ran — the E14C-08 v4 statistical
protocol: one exact test per declared sample set, no pooling, negatives kept.

The package needs `numpy` and `scipy` (the `orbitopt[solvers]` extra); the LLM
arm additionally needs a configured provider (see [LLM providers](../agent/providers.md)).

## The regime

One case carries all six arms: `e15.heat-1d-phase`, a 1-D steady heat problem
with a sinusoidal source, solved on 16 / 64 / 512 cells (`fdm-coarse` 136,
`fdm-mid` 520, `fdm-fine` 4104 flop_estimate per evaluation — the top rung is
~30× the coarsest and is the *real* evaluation). The truth is the closed-form
analytic solution, so regret is measured, never estimated. The LLM alternative
at the pinned deepseek-flash list prices costs well under one US cent per call:
the ratio the research question is about is roughly 10⁴ simulations-dollars per
simulation against 10⁻³ dollars per LLM call.

## The arms and their ablations

| Arm | What it is | Isolates |
|---|---|---|
| `fixed-doe` | evaluate the shared master LHS at the top rung, keep the best | the no-adaptivity floor |
| `pure-bo` | textbook EI at the top rung only (E15-06 single-fidelity) | improvement-driven BO |
| `mf-bo` | co-kriging across the ladder, least-weighted-spent rung | **multi-fidelity** |
| `al` | the autonomous loop scoring `sqrt(EIG)/cost^0.5` only — no objective credit | pure active learning |
| `llm-al` | `al` plus the stall-triggered LLM proposer | **LLM assistance** |
| `al-physics` | `al` with the registered physics-feature set as the GP's coordinates | **physics features** |

All arms face one shared master LHS per (budget, seed) — leading prefixes, so
every arm's initial rows are the fixed design's rows — and one budget of E top-rung
flop equivalents at E ∈ {10, 15, 30}, ten seeds. The proposed point of an LLM
call joins the candidate pool and may only win by the same ledger score; the
adaptive hook (the E14C-03 semantics) fires only after a stall, at most four
calls per cell. Physics features for the case decompose the closed-form
reference exactly: the uniform-source parabola plus one `sin(phi)` modulation
sum to the analytic `T_mid` to 6e-14, so the featurized GP sees only the
scheme's discretisation left.

## The LLM cost gate

The acceptance names it: **the LLM group runs only after the user confirms a
cost ceiling.** Until then the campaign runs every non-LLM arm and records
`llm-al` as `not_run`, carrying a measured pre-approval estimate: a shadow AL
run with a recording hook captures the exact state of every call the hook would
have scheduled; each state is rebuilt into its real provider request and priced
under the ledger's reservation rule (worst-case prompt tokens at the cache-miss
price, `max_tokens` at the output price). The proposed ceiling is 130 calls /
1.5 USD. Running with `--llm-live` additionally requires
`LLM_CAMPAIGN_MAX_CALLS` / `LLM_CAMPAIGN_MAX_USD` in the environment — the
Ledger refuses any call that would cross them and the run resumes from its
cassettes.

```
# non-LLM arms + the estimate, no provider spend:
PYTHONPATH=src python benchmarks/bench_e15_10_campaign.py \
    -o benchmarks/results/e15/e15_10_campaign.json

# after the user confirms the ceiling:
LLM_KIND=deepseek LLM_MODEL=deepseek-flash \
LLM_CAMPAIGN_MAX_CALLS=130 LLM_CAMPAIGN_MAX_USD=1.5 \
PYTHONPATH=src python benchmarks/bench_e15_10_campaign.py --llm-live \
    -o benchmarks/results/e15/e15_10_campaign.json
```

## Reading the results

The full frozen-protocol run is reported in
[the campaign report](../benchmarks/e15_10_benchmark_ablation.md): per-budget
arm tables (real evaluations, regret, hit rate with Clopper-Pearson intervals,
flops, wall, LLM calls and USD), the pre-registered comparison table (exact
one-sided Wilcoxon per comparison-budget-metric, Holm-adjusted, paired
bootstrap median-difference CIs), and the verdict stated per budget on the
primary endpoint. While the LLM gate stands closed, the `llm-al vs al` rows
read *not tested* — the pre-registered null is not replaced by the estimate.

## What was learned

The first frozen-protocol run (180 cells: 149 run, 30 `llm-al` gated, 1 recorded
cell error) says the following. **The research question itself is not yet
answered**: `llm-al` did not run, so H1 reads *not tested* at every budget, and
the pre-registration forbids reading the shadow estimate as a verdict. The
estimate is on file for the gate: 82 scheduled calls, worst-case reservation
0.062 USD at the pinned prices — about 24 times under the 1.5 USD
proposed ceiling.

What the run *does* answer, per budget and with the numbers on the table:

- **Adaptivity beats a fixed design on regret, not on evaluations.** `pure-bo`
  vs `fixed-doe` rejects on regret at all three budgets (Holm p 0.035 / 0.012 /
  0.006; median regret gain 1.06 / 0.83 / 0.42 K) and never on real-evaluations
  — both arms spend the full budget, and BO's win is precision per evaluation,
  not fewer evaluations.
- **Multi-fidelity shifts cost down the ladder without buying regret.** The
  co-kriger spent 16 top-rung evaluations (median) against `pure-bo`'s 30 at
  E = 30 — median flops 100,896 vs 123,120 — but its final regret was 0.059 K
  *worse*, so the pre-registered guard ("a real-evaluation test never credits a
  treatment at worse regret") scored the row as a penalty, not a saving.
  Multi-fidelity bought cheaper evaluations, not better ones.
- **Pure active learning is the wrong prior when the goal is optimisation.**
  With objective credit disabled, `al` stopped early (median 18 of 30
  evaluations) and lost regret badly: −0.86 K vs `pure-bo` at E = 30
  (CI [−0.99, −0.35]), 0 wins against 8 hit-losses. This is the baseline
  `llm-al` must beat, and it frames the hypothesis sharply: an LLM that only
  injects unexplored regions may help exactly where the information score alone
  hurts.
- **The physics-feature ablation is a kept negative result.** Even though the
  two features reconstruct the analytic `T_mid` to 6e-14, the featurized GP was
  worse at every budget (mean regret 2.1–2.5 K, −1.1 to −1.5 K vs plain `al`):
  absorbing the known physics left the surrogate blind to the discretisation
  residual the optimiser actually needs. One featurized cell also refused its GP
  fit (`al-physics`, E = 15, seed 8 — no restart reached a finite marginal
  likelihood on 12 points). This run recorded it as `cell_error` and dropped it
  from the paired tests (n = 9), not hidden; the recovery layer that failure
  motivated now substitutes a regularized GP and finishes the cell, so a re-run
  scores it instead of losing it.

Every mean regret here is conditional on a cell reaching a recommendation, which
is why the report prints the completion count beside it, and prints a penalized
mean that charges each attempted-but-incomplete cell the worst regret seen at that
budget: an arm cannot improve its standing by failing on its hardest seeds
(E15C-04).

The instruments — the frozen protocol JSON, the stall proposer, the shadow-run
estimate, the E14C-08 v4 statistics table — are in
`benchmarks/bench_e15_10_campaign.py` and `benchmarks/e15_10_llm.py`; re-running
the script resumes completed cells and rebuilds every figure from the same
seeds, so the live `llm-al` group can be added the moment the cost ceiling is
confirmed.

## The expensive follow-up: `e15c.heat-2d-steady` (E15C-03)

The regime E15-10 could not test — a top rung with real wall-clock cost — is now
the suite `e15c.heat-2d-steady`: steady 2-D conduction, heterogeneous
conductivity, conservative five-point FDM with a fresh sparse LU per evaluation
on a 16 / 64 / 128 ladder, closed-form manufactured reference, and **billed
wall-clock milliseconds** as the one currency every arm spends. Measured cost
separation (billed ms per evaluation, `measure_ladder`): 2.5 / 34.9 / 208.1 —
13.7x and 6.0x between adjacent rungs, 82x across the ladder, so budgets
E in {20, 40, 80} are equal *total simulation cost* in the strict sense.

The campaign (six seeds; harness `benchmarks/bench_e15c_03_expensive_suite.py`,
artifact `benchmarks/results/e15c/e15c_03_expensive_suite.md`) answers the
question with a measured negative under this ladder:

- Under equal billed compute, neither `mf-bo` nor `llm-al` beats `pure-bo`; no
  declared test rejects. `pure-bo` vs `fixed-doe` is 0.0156 raw (not after
  Holm) at every budget, as expected from the E15-10 direction.
- The reason is now visible in the cost breakdown the harness records: CoKriging
  refits put `mf-bo` at 173–368 s of surrogate time per cell against 3–6 s of
  billed simulation, so its wall-clock loss to `pure-bo` is −296 to −350 s
  (all p_holm 1.000). The ladder *does* buy cheap evaluations (median 13.7 top
  evals at E = 80 against `pure-bo`'s 75) — but at this dimensionality the GP
  overhead swamps the saving, matching E15-10's "cheaper, not better" finding
  and now explaining it in milliseconds.
- `llm-al` ran shadowed exactly as here: the identical AL path, priced
  pre-approval only (36 calls, worst case 0.028 USD), regret identical to `al`.

The cost-ceiling rule from the section above is untouched: this suite makes the
simulation side of the comparison honest, it does not license paying for LLM
calls.

## The acquisition follow-up (E15C-05)

The two losses above were measured but not attributed: the E15-10 table says
`al` and `al-physics` lose, not why. The follow-up ablation
([acquisition ablation report](../benchmarks/e15c_05_acquisition_ablation.md))
re-runs the frozen protocol with 16 arms that vary one factor at a time — the
acquisition objective, the coordinate space the surrogate is fitted in, and the
stop rule — over the same three budgets and ten seeds, and compares every arm to
`pure-bo` with the same exact paired Wilcoxon, Holm adjustment and a 0.05 K
equivalence margin. Four things come out of it.

- **It is not prediction.** The physics GP is the *more* accurate model
  (out-of-fold RMSE 0.004 K against 0.281 K raw, 95% coverage 1.000 against
  0.917). What it is bad at is ranking candidates: median EIG separation over a
  fresh pool collapses from 1.6e-5 K raw to 9.9e-14 K in physics coordinates, a
  factor of 10^8, so the information term has nothing left to prefer.
- **The stop rule is a separate leak.** Removing the two early-stop criteria and
  keeping everything else fixed moves `al` from 1.214 K to 0.784 K mean regret
  and `al-physics` from 2.514 K to 2.070 K at E = 30 — both still short of Pure
  BO's 0.449 K, so over-confidence explains the *early* exit, not the whole gap.
- **No physics-informed acquisition matches Pure BO at any budget.** The four
  arms that do match it (`ei-raw`, `kg-raw`, `hyb-const`, `hyb-anneal`) are
  raw-coordinate improvements over the same GP, and none of them beats it: their
  best median paired difference is 0.000 K, never positive.
- **The physics arms are numerically chaotic.** The same build on a second
  machine rerouted 30 of 474 shared cells, 29 of them in physics-fitted arms
  (largest gap 2.89 K) and none of the raw improvement arms moved at all. An arm
  whose next point depends on the BLAS kernel is not a deterministic optimiser.

The report also carries a coordinate-space diagnostic (one probe per budget and
seed: out-of-fold error, calibration, EIG and EI spread, and how far each
criterion's pick sits from the known optimum) and a reproduction control against
the frozen E15-10 artifact: 119 shared cells, largest regret gap 0.0 K.

```bash
PYTHONPATH=src python benchmarks/bench_e15c_05_acquisition_ablation.py \
    -o benchmarks/results/e15c/e15c_05_acquisition_ablation.json \
    --markdown docs/benchmarks/e15c_05_acquisition_ablation.md --jobs 4 \
    --cross-check benchmarks/results/e15c/e15c_05_acquisition_ablation_xhost.json
```
