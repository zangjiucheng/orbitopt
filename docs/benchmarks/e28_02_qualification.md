# E28-02 qualification on holdouts

Case `e28.orbit-j2`: the E28-01 promotion plan (48 Kepler -> 12 coarse -> 6 fine) and a fine-only control drawing the same six fine evaluations, qualified on holdout seeds [100, 101, 102, 103] (E28-01 used 0, 1) and a rung-accuracy holdout of 16 points at seed 9001, all inside the 0.25-fraction window around the canonical inputs. The thresholds below were pinned before the holdout was drawn (see `orbitopt.science.qualification.preregistered_thresholds`): per-rung error caps sized from the canonical-input errors, median spend at most 1.5x the fine-only control, and the median promotion winner miss no worse than the median fine-only winner miss.

Python 3.12.13, numpy 2.5.4, scipy 1.18.1, orbitopt from git 03732bb, total 0 s.

## Rung accuracy against the DOP853 truth

| fidelity | n | max error (m) | median error (m) | max cost | threshold (m) | passed |
|---|---|---|---|---|---|---|
| `kepler-2body` | 16 | 82847.4 | 62963.3 | 40 | 200000 | yes |
| `rk4-j2-coarse` | 16 | 3603.3 | 2442.44 | 1576 | 10000 | yes |
| `rk4-j2-mid` | 16 | 8.82044 | 6.26399 | 6176 | 100 | yes |
| `rk4-j2-fine` | 16 | 0.0310294 | 0.0221414 | 24576 | 1 | yes |

## Promotion versus fine-only on holdout seeds

| seed | promotion miss (m) | fine-only miss (m) | promotion spent | fine-only spent | within budget |
|---|---|---|---|---|---|
| 100 | 468748.9 | 269171.5 | 134608 | 109976 | yes |
| 101 | 464877.7 | 999071.9 | 135008 | 108296 | yes |
| 102 | 635678.5 | 2688764.8 | 132568 | 109736 | yes |
| 103 | 406521.7 | 1312416.6 | 133128 | 107136 | yes |

Median miss 466813.3 m versus fine-only 1155744.2 m; median spend 133868 versus 109016 (ratio 1.23, cap 1.50). Accuracy: PASS. Promotion: PASS. Overall: PASS.

## Negative results

- seed 100: promotion lost, miss 468748.9 m versus fine-only 269171.5 m (spent 134608 versus 109976).

## Out-of-domain rejection

Each probe is classified before any evaluation runs; every probe below spent nothing.

- `in_domain`: `{'a_m': 7000000.0, 'e': 0.05, 'i': 0.9, 't_prop': 5400.0}` (inside the qualified window).
- `out_of_window`: `{'a_m': 7000000.0, 'e': 0.05, 'i': 0.9, 't_prop': 1800.0}` (t_prop: 1800.0 outside qualified window [4050.0, 6750.0]).
- `out_of_window`: `{'a_m': 7000000.0, 'e': 0.0, 'i': 0.9, 't_prop': 5400.0}` (e: 0.0 outside qualified window [0.037500000000000006, 0.0625]).
- `out_of_contract`: `{'a_m': 5000000.0, 'e': 0.05, 'i': 0.9, 't_prop': 5400.0}` (input a_m: 5000000.0 is below its lower bound 6600000.0 'm').

## Limits

- Qualified only inside the 0.25 design window around the canonical inputs; outside it, inputs are rejected, not extrapolated.
- The reference is an independent DOP853 integration of the same two-body + J2 equations, not independent physics: agreement measures discretisation and the J2 omission only.
- Winner miss distance is dominated by design coverage (48 screened points versus 6 direct fine points), not by rung fidelity; four seeds cannot establish a promotion win.
- Costs are flop_estimate units from the case, not wall time or energy.
