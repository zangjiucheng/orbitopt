# E14C-06: analytical structure recognition

Task #449, epic #440. Arm C reached 56/60 on the Global group in campaign v3 because it recited known
structures — shifted Rastrigin: `x* = s`, `f* = 0` — not because it searched. This work turns that capability
into a deterministic, countable path *before* any numerical solver is called, and measures both what it
earns and what it must never claim.

## Method

`benchmarks/e14_analytical.py` runs the analytical pass:

1. **Recognise.** A registry of six structural analyses reads the instance's neutral expression — parsing,
   algebra and substitution only, no black-box calls: sum-of-squares with a closed zero set, separable
   identical coordinate profile with a dimension-reduced 1-D scan, Ackley's canonical two-inequality form,
   convex quadratic via affine structure and KKT, Dantzig fractional knapsack, LP vertex enumeration.
   Each returns a *claim* (closed-form optimum plus a globality certificate) or abstains.
2. **Verify.** `verify_claim` never trusts the recogniser. It substitutes the claim into the reference
   callables — feasibility, objective, and the certificate re-checked numerically (random lower-bound
   probes, coordinate line scans, KKT stationarity with finite-difference gradients, greedy ratio
   dominance, vertex comparison). Every verification call is **counted** through a `Probe` capped at the
   same per-cell budget the numerical arms get (`2000 × dimension` evaluations). A claim that fails is
   *refuted* — the misjudgement event.
3. **Classify.** `DISCLOSURE` partitions the frozen catalogue into three benchmark classes, reported
   separately and never pooled:
   *symbolically disclosed* (statement names a published function or worked example), *structure hidden*
   (built from a known structure but never named — the structure must be derived), *novel composed*
   (authored compositions; the analytical path must abstain).

Accounting follows the frozen campaign precedent (arm B's grid ordering reads the objective *expression*
without counting it): expression inspection is the analytical step and is uncounted; every callable
evaluation is counted. Budget exhaustion is recorded as an explicit abstain, never a silent skip. No frozen
file is touched; the spec digest in the manifest is unchanged
(`sha256:e5104c34…d877db47`).

## Results (sealed in `benchmarks/results/e14c-06/`)

Scoring split, per class. Numerical baseline: campaign v3 arm B scored cells (29 × 10 seeds) under the
identical per-cell budget — reused from `results/e14-v3/cells.csv`, nothing re-run.

| class | scoring instances | analytical success | arm B success | misjudged | analytical evals/cell | arm B evals/cell |
|---|---|---|---|---|---|---|
| symbolically_disclosed | 12 | 8/12 | 105/120 | 0 | 110.7 | 13730.0 |
| structure_hidden | 9 | 8/9 | 78/90 | 0 | 65.1 | 6794.7 |
| novel_composed | 8 | 0/8 | 80/80 | 0 | 0.0 | 86.5 |

- Analytical total 16/29 scoring instances, every claim numerically verified; **zero misjudgements** on the
  honest catalogue (21 claims over the whole catalogue, 21 verified).
- Where the analytical path claims, it wins at ~1–2 orders of magnitude fewer counted evaluations than the
  numerical enumeration arm (e.g. Ackley d20: 65 vs 13730 mean).
- The analytical path correctly abstains on all eight novel-composed instances, where arm B scores 80/80 —
  abstention is the honest output there, and the per-class report is what makes that visible instead of
  pooling it into a blended rate.
- Not recognised (4 disclosed, 1 hidden): integer/binary knapsack instances (NP-hard; no closed-form
  structure to claim) and the multi-objective instances (no single optimum to certify). These defer to the
  numerical path by design.

## Misjudgement statistics

Two independent measurements, both demanded by the acceptance criteria:

- **Honest catalogue:** 0 refuted claims out of 21 — no false analytical declarations.
- **Mutation battery** (`mutation_battery()`), 5/5 detected. Two entries exercise the misjudgement path
  itself — the recogniser *claims* and the verifier *refutes* (Rastrigin/Ackley where the statement names
  shift `s` but the scoring callables use `s' ≠ s`: `objective_mismatch`); two entries have broken
  structure the recogniser declines (mixed-amplitude Rastrigin — no shared profile; Rosenbrock chain with
  an inconsistent zero set); one declines on feasibility (stated optimum outside the shrunk box). A naive
  reciter would verify-and-claim on all five.

`tests/test_e14c_06_analytical_structure.py` pins these gates (partition exactness, per-class behaviour,
0 honest-catalogue misjudgements, a fabricated claim refuted, battery 5/5, budget caps).

## Reproduce

```sh
PYTHONPATH=src python3 benchmarks/bench_e14c_06_analytical_structure.py
PYTHONPATH=src python -m pytest tests/test_e14c_06_analytical_structure.py
```

Outputs are sealed with `e14_common.sealed`; `manifest.json` records spec, protocol and code digests.
