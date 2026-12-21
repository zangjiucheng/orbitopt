# E28-01 multi-fidelity orbital promotion

Case `e28.orbit-j2`: two-body + J2 propagation from perigee over a window of fraction 0.25 around the canonical inputs. Objective: miss distance to the fixed target position `[6535169.811515668, -1740599.1969343973, -1500008.7076926723]` (m). The promotion plan screens 48 Keplerian evaluations, promotes 12 to RK4+J2 coarse, then 6 to RK4+J2 fine; the fine-only baseline draws the same number of fine evaluations (6) directly, through the same engine. Every winner below is a fine-rung observation, never a screening score.

Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt from git 3d3edcd, seeds [0, 1], total 0 s.

## promotion

- seed 0: winner miss 507225.6 m, spent 135168 flop_estimate, 66 evaluations, 0.1 s
  - `kepler-2body`: 48 evaluations, spent 1920 of 1920, best objective 415329.9 m, stop: pool exhausted
  - `rk4-j2-coarse`: 12 evaluations, spent 15272 of 19872, best objective 509530.8 m, stop: pool exhausted
  - `rk4-j2-fine`: 6 evaluations, spent 117976 of 155616, best objective 507225.6 m, stop: pool exhausted
- seed 1: winner miss 880657.3 m, spent 135688 flop_estimate, 66 evaluations, 0.1 s
  - `kepler-2body`: 48 evaluations, spent 1920 of 1920, best objective 836130.9 m, stop: pool exhausted
  - `rk4-j2-coarse`: 12 evaluations, spent 15152 of 19872, best objective 883553.7 m, stop: pool exhausted
  - `rk4-j2-fine`: 6 evaluations, spent 118616 of 155616, best objective 880657.3 m, stop: pool exhausted

## fine-only

- seed 0: winner miss 344137.8 m, spent 109376 flop_estimate, 6 evaluations, 0.0 s
  - `rk4-j2-fine`: 6 evaluations, spent 109376 of 155616, best objective 344137.8 m, stop: pool exhausted
- seed 1: winner miss 1870894.7 m, spent 105856 flop_estimate, 6 evaluations, 0.1 s
  - `rk4-j2-fine`: 6 evaluations, spent 105856 of 155616, best objective 1870894.7 m, stop: pool exhausted

## Winner comparison

| seed | promotion miss (m) | fine-only miss (m) |
|---|---|---|
| 0 | 507225.6 | 344137.8 |
| 1 | 880657.3 | 1870894.7 |
