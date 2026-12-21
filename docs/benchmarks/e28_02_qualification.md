# E28-02 qualification on holdouts

Case `e28.orbit-j2`: the E28-01 promotion plan (48 Kepler -> 12 coarse -> 6 fine) and a fine-only control drawing the same six fine evaluations, qualified on holdout seeds [100, 101, 102, 103] (E28-01 used 0, 1) and a rung-accuracy holdout of 16 points at seed 9001, all inside the 0.25-fraction window around the canonical inputs. The thresholds below were pinned before the holdout was drawn (see `orbitopt.science.qualification.preregistered_thresholds`): per-rung error caps sized from the canonical-input errors, median spend at most 1.5x the fine-only control, and the median promotion winner miss no worse than the median fine-only winner miss.

Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt from git 0c387c6, total 5 s.

## Rung accuracy against the DOP853 truth

| fidelity | n | max error (m) | median error (m) | max cost | threshold (m) | passed |
|---|---|---|---|---|---|---|
| `kepler-2body` | 16 | 124238 | 50122.9 | 40 | 200000 | yes |
| `rk4-j2-coarse` | 16 | 3581.97 | 2444.36 | 1576 | 10000 | yes |
| `rk4-j2-mid` | 16 | 8.79449 | 6.26408 | 6176 | 100 | yes |
| `rk4-j2-fine` | 16 | 0.030883 | 0.02217 | 24576 | 1 | yes |

## Promotion versus fine-only on holdout seeds

| seed | promotion miss (m) | fine-only miss (m) | promotion spent | fine-only spent | within budget |
|---|---|---|---|---|---|
| 100 | 457368.9 | 274786.5 | 134608 | 109976 | yes |
| 101 | 440241.1 | 949315.8 | 135008 | 108296 | yes |
| 102 | 683062.0 | 2521524.4 | 132568 | 109736 | yes |
| 103 | 405483.2 | 1420588.7 | 133128 | 107136 | yes |

Median miss 448805.0 m versus fine-only 1184952.2 m; median spend 133868 versus 109016 (ratio 1.23, cap 1.50). Accuracy: PASS. Promotion: PASS. Overall: PASS.

## Negative results

- seed 100: promotion lost, miss 457368.9 m versus fine-only 274786.5 m (spent 134608 versus 109976).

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
