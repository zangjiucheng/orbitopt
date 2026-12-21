# R02-08 — Cross-distribution calibration acceptance gate

Task #623 resolved the gate's two TBDs before any acceptance run.
The frozen definition lives in
`src/orbitopt/flightlab/recovery/cross_distribution.py`
(`frozen_protocol()` carries a digest over every constant the verdict
depends on); E27 risk methods consume the gate's verdict rather than
re-deriving thresholds.

## What counts as cross-distribution

A distribution is cross-distribution relative to a declared reference
when its generating process differs from the reference — a different
family, or the same family with different parameters — and the
difference is declared along one of the frozen shift axes:

| Axis | Meaning |
|---|---|
| `mean` | Location shift |
| `variance` | Scale shift |
| `tail` | Heavy-tail / mixture change |
| `correlation` | Dependence between latent draws |
| `family` | Different generating family entirely |

A resample of the reference distribution, or a shift left undeclared,
does not count; the gate rejects declarations that contradict the
actual family/parameters. An acceptance suite must cover all four
required axes (`mean`, `variance`, `tail`, `correlation`, the shift
kinds E16C-07 grades) with at least one cross-distribution each.

## Frozen gate

Single metric, per distribution: **expected calibration error (ECE)**
as computed by `calibration_report` over the default calibration
bins. A cross-distribution passes when it has at least **50**
(prediction, outcome) pairs and its ECE is at most **0.05**.
Insufficient data fails — it never passes by default. The reference
distribution is recorded with its metric but is not graded
(`gate_applies: false`). The report records pass/fail per
distribution, not only an aggregate, so a risk-acceptance decision
shows which shifts were actually graded.

## Evidence

`benchmarks/bench_r02_08_cross_distribution_calibration.py` runs a
synthetic forecaster with analytically known true probabilities
through the gate on five distributions (n = 800 each, seed 20261221).
The calibrated forecaster passes every cross-distribution; the
overconfident negative control fails every one. Regenerate with:

```sh
PYTHONPATH=src python benchmarks/bench_r02_08_cross_distribution_calibration.py
```

Output: `benchmarks/results/r02-08-cross-distribution/report.json`.
