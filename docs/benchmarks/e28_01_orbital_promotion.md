# E28-01 multi-fidelity orbital promotion

Case `e28.orbit-j2`: two-body + J2 propagation from perigee over a window of fraction 0.25 around the canonical inputs. Objective: miss distance to the fixed target position `[6518616.396904396, -1809857.2825042116, -1490544.9602653016]` (m). The promotion plan screens 48 Keplerian evaluations, promotes 12 to RK4+J2 coarse, then 6 to RK4+J2 fine; the fine-only baseline draws the same number of fine evaluations (6) directly, through the same engine. Every winner below is a fine-rung observation, never a screening score.

Python 3.12.13, numpy 2.5.4, scipy 1.18.1, orbitopt from git 03732bb, seeds [0, 1], total 0 s.

## promotion

- seed 0: winner miss 501235.2 m, spent 134968 flop_estimate, 66 evaluations, 0.0 s
  - `kepler-2body`: 48 evaluations, spent 1920 of 1920, best objective 439338.6 m, stop: pool exhausted
  - `rk4-j2-coarse`: 12 evaluations, spent 15072 of 19872, best objective 503493.5 m, stop: pool exhausted
  - `rk4-j2-fine`: 6 evaluations, spent 117976 of 155616, best objective 501235.2 m, stop: pool exhausted
- seed 1: winner miss 948077.1 m, spent 135688 flop_estimate, 66 evaluations, 0.0 s
  - `kepler-2body`: 48 evaluations, spent 1920 of 1920, best objective 897056.6 m, stop: pool exhausted
  - `rk4-j2-coarse`: 12 evaluations, spent 15152 of 19872, best objective 951035.3 m, stop: pool exhausted
  - `rk4-j2-fine`: 6 evaluations, spent 118616 of 155616, best objective 948077.1 m, stop: pool exhausted

## fine-only

- seed 0: winner miss 371066.5 m, spent 109376 flop_estimate, 6 evaluations, 0.0 s
  - `rk4-j2-fine`: 6 evaluations, spent 109376 of 155616, best objective 371066.5 m, stop: pool exhausted
- seed 1: winner miss 1825725.5 m, spent 105856 flop_estimate, 6 evaluations, 0.0 s
  - `rk4-j2-fine`: 6 evaluations, spent 105856 of 155616, best objective 1825725.5 m, stop: pool exhausted

## Winner comparison

| seed | promotion miss (m) | fine-only miss (m) |
|---|---|---|
| 0 | 501235.2 | 371066.5 |
| 1 | 948077.1 | 1825725.5 |
