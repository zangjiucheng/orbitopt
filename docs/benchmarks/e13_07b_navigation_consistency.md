# E13C Q-12: navigation-consistency re-qualification, per LVLH axis (task #536)

Epic #533 (QC carry-over). The E13-07 independent GNC verification
([report](e13_07_gnc_independent_reflight.md) /
[artifact](e13_07_gnc_independent_reflight.json)) matched the campaign verdicts
24/24 but failed **navigation consistency 24/24**: observation NIS passed at
about 1.00/dof, while estimate NEES averaged **14.29/dof** with about 74% gate
violations. This benchmark finds the cause, fixes it in the filter, and
re-qualifies the same 24 reference samples per LVLH axis, so axes that err in
opposite directions cannot cancel.

**Verdict: NOT PASSED.** 15 of 17 declared gates pass. The two per-axis ANEES
gates fail. Averaged over time, every axis is inside its chi-square band on
both the holdout and the ensemble arm. Epoch by epoch, cross-track is not:
cross-track rate is inside the band on only 52% of holdout epochs, below the
declared 70%.

The machine reading is
[`e13_07b_navigation_consistency.json`](e13_07b_navigation_consistency.json),
written whole by the bench at commit `b795951`. To reproduce:

```console
PYTHONPATH=src python benchmarks/bench_e13_07b_navigation_consistency.py --jobs 24
```

The run took 378 s at 24 jobs on CPU only, with Python 3.10.22, numpy 1.26.4
and scipy 1.13.1, built from `envs/cpu.conda-lock.yml`. It flew 66 tuning
flights and 116 matrix flights, and ran a 66-draw calibration. The artifact
binds the frozen E13-07 evidence by SHA-256 `f0081577…2c9c`, and that file is
unmodified.

## Root cause: the filter's LVLH frame does not roll

The CW model in the EKF assumes `rho_dot = d(rho)/dt`.
`orbitopt.relative.frames.eci_to_lvlh` produces the `rho_dot` it is fed, but
removes only the frame rate about the orbit normal, `(r x v)/|r|^2`. Under J2
the chief accelerates out of its orbit plane, so the LVLH axes also roll about
the radial axis at `w_x = |r| (a . h_hat) / |h|`:

```
d(rho)/dt = rho_dot + w_x * (0, rho_z, -rho_y)
```

At 10 to 20 km along-track, that missing term is about 13 mm/s cross-track
(rms 12.7, max 19.5 mm/s), four times the 3 mm/s velocity sensor. When the
term is added, the finite-difference mismatch drops to 0.0004 mm/s
(`test_rolling_rate_is_the_time_derivative_of_rho_and_eci_to_lvlh_rate_is_not`).

This is a velocity-level error entering position. A white-acceleration
process noise `Q` cannot represent it, because `Q` puts `q T^3/3` on
position for every `q T` on velocity. The calibration shows the shape over 66
train draws: one-interval CW prediction residuals, with the position-block
second moment divided by its white-acceleration value (1 for white
acceleration, 0.75 for acceleration held constant over the interval):

| `rho_dot` convention | radial | along | cross |
|---|---|---|---|
| normal-only (`eci_to_lvlh`, what the filter used) | 0.76 | 0.74 | **731** |
| rolling (`d(rho)/dt`) | 0.76 | 0.75 | 2.86 |

The previous fix raised one scalar `q` to 1.03e-5 m²s⁻³. That was enough to
cover the cross-track position error, but it left velocity over-covered by
about 10x. The 6-dof NEES passed 24/24 only because the two errors cancelled.
The ablation arm below re-flies that fix and shows the cancellation.

## The fix

- **`gnc.ekf`**: `RelativeNavEKF(..., chief_accel=...)` runs the filter on the
  rolling-frame rate. Cartesian readings pick up the roll term when they come
  in, with `R` mapped through the same linear map, and `make_estimate` takes
  the term back out, so published estimates keep the `eci_to_lvlh`
  convention. `q_accel_m2_s3` takes one density or one per LVLH axis.
  Defaults are unchanged and bit-identical: the baseline arm reproduces the
  frozen E13-07 counts exactly.
- **`rendezvous.gnc_campaign`**: `ClosedLoopSampleConfig.lvlh_roll` turns
  this on. The chief acceleration is the planning model (two-body plus
  nominal J2), not the truth.
- **Calibration, train arm only**: `calibrate_q_accel` flies each train draw
  open loop on the truth plant along its own plan (pre-gate drift, executed
  gate burn, transfer). It collects one-sensor-period CW residuals per LVLH
  axis in both conventions and returns the pooled rolling-convention
  densities.
- **Tuning, train arm only**: one-interval residuals understate a model error
  that stays correlated across the filter's memory. The error is also not
  stationary: on the drift leg q is about 2e-7 radial and along-track, and
  on the transfer it is about 2e-8 and 1e-8. So the measured q is only the
  starting point. Three declared rounds of
  `q_i <- q_i * ANEES(velocity_i)^1.2` set the scale. Each round flies
  closed loop on train calibration draws (clusters 0–21, index 0). Position
  axes are not tuned, so they serve as the independent check.

| round | q (radial, along, cross) m²s⁻³ | ANEES (r, a, c, ṙ, ȧ, ċ) |
|---|---|---|
| measured | 4.59e-8, 3.86e-8, 2.18e-9 | 1.34, 1.90, 6.99, 3.88, 4.48, 12.28 |
| 1 | 2.34e-7, 2.33e-7, 2.18e-8 | 1.29, 1.21, 1.25, 1.22, 1.19, 1.00 |
| 2 | 2.96e-7, 2.87e-7, 2.19e-8 | 1.26, 1.17, 1.24, 1.09, 1.08, 1.00 |
| final (flown on the reported arms) | **3.27e-7, 3.17e-7, 2.20e-8** | |

No holdout sample contributed to calibration or tuning. The ensemble arm uses
train index 3, which lies outside the calibration indices 0–2.

## Results: per-axis ANEES across runs

The ANEES is computed per LVLH axis over the N runs of an arm, on the 202
epochs every run scored. The test is the 95% band chi²(N)/N (Bar-Shalom, Li
& Kirubarajan sec. 5.4). The gate needs the time-averaged ANEES inside the
band and the per-epoch ANEES inside it on at least 70% of epochs. Values
outside the band are in bold.

**ANEES** (holdout N = 24, band [0.517, 1.640]; ensemble N = 22, band
[0.499, 1.672]):

| arm | radial | along | cross | radial rate | along rate | cross rate |
|---|---|---|---|---|---|---|
| baseline, q = 3e-8, no roll | 1.45 | **2.39** | **61.9** | **6.00** | **5.88** | 1.60 |
| previous fix, q = 1.03e-5, no roll | 0.60 | 0.61 | **3.18** | **0.11** | **0.11** | **0.07** |
| qualified (holdout) | 1.16 | 1.16 | 1.15 | 1.07 | 1.01 | 1.05 |
| qualified (train ensemble) | 1.08 | 1.10 | 1.57 | 1.09 | 1.06 | 1.09 |

**Fraction of epochs inside the band** (floor 0.70):

| arm | radial | along | cross | radial rate | along rate | cross rate |
|---|---|---|---|---|---|---|
| baseline | 0.74 | 0.49 | 0.07 | 0.49 | 0.38 | 0.49 |
| previous fix | 0.64 | 0.67 | 0.40 | 0.00 | 0.00 | 0.00 |
| qualified (holdout) | 0.97 | 0.87 | 0.98 | 0.79 | 0.80 | **0.52** |
| qualified (train ensemble) | 0.73 | 0.95 | **0.58** | 0.75 | 0.87 | **0.59** |

The same quantity in inertial axes, as the per-case mean of error²/variance
averaged over cases:

| arm | x | y | z | vx | vy | vz |
|---|---|---|---|---|---|---|
| baseline | 23.1 | 19.3 | 22.5 | 5.47 | 4.30 | 4.61 |
| previous fix | 1.47 | 1.34 | 1.58 | 0.092 | 0.089 | 0.087 |
| qualified (holdout) | 1.13 | 1.16 | 1.18 | 1.10 | 0.90 | 1.04 |

### Why the per-epoch gate fails

The holdout cross-track-rate ANEES, averaged over each tenth of the
4030 s scored span:

```
t from (s)  10    410   810   1210  1610  2010  2410  2810  3210  3610
ANEES       0.80  1.69  2.07  2.04  1.22  0.69  0.46  0.49  0.54  0.56
```

Cross-track is under-covered in the first half of the transfer and
over-covered in the second. A constant per-axis `q` cannot follow that
pattern. After the roll is removed, the remaining cross-track model error is
the J2 dynamics that CW leaves out (the rolling residual still has a 2.9x
position block on that axis), and its size changes with the transfer
geometry. Fixing this means giving the filter a process model with J2
cross-track terms, such as Schweighart–Sedwick, or a cross-track `Q` that
follows the geometry. Neither was attempted here. Lowering the floor or
narrowing what the gate measures would make the gate pass without making
cross-track consistent, so this run reports the failure instead.

## Six-dof gates (same 24 reference samples, same verdict API)

| arm | est NEES pass | mean/dof (max) | per-row χ²(6) band rate, min | 3σ coverage, min | obs NIS pass |
|---|---|---|---|---|---|
| baseline (reproduces frozen) | **0/24** | 14.29 (17.33) | 0.015 | 0.267 | 24/24 |
| previous fix | 24/24 | 0.815 (1.11) | 0.559 | 0.921 | 24/24 |
| qualified | **24/24** | 1.064 (1.43) | **0.777** | 0.926 | 24/24 |
| train ensemble, baseline | 0/22 | 13.92 | 0.094 | 0.312 | 22/22 |
| train ensemble, qualified | 21/22 | 1.117 (2.07) | 0.574 | 0.802 | 22/22 |

The per-row band-rate floor is back at **0.70**, the value first declared,
and the qualified holdout arm clears it at 0.777. The previous fix failed it
at 0.559. The band-rate and coverage gates apply only to the reference arm.
On the ensemble they are recorded but not gated, and there the ensemble's
0.574 and 0.802 would not clear them.

**Independent dynamics.** Each qualified reference run is re-flown with
scipy dop853 from the recorded truth initial state plus the executed control
events. The reconstruction matches the recorded truth to within 1.0 mm and
1.0 µm/s. Re-scored against that track, the mean NEES/dof stays within 1.10x
of the recorded value. The bench does not re-fly with TudatPy, so the
artifact records that line as `not_checked` with the reason. The E13-07
TudatPy line stands as recorded there.

## Acceptance changes

The bench writes these into the artifact under `acceptance_changes`, and all
were declared before the run:

- `qualified.chi2_band_rate` is gated again at the first-declared floor of
  0.70. The c39fc54 artifact had dropped it after it failed at 0.559. That
  record was an `amendment` field added to the JSON by hand, and it argued
  that the shortfall was harmless over-dispersion. In fact it was
  under-dispersed position cancelling over-dispersed velocity. This artifact
  replaces that record, and its JSON has no hand-added fields.
- `qualified.per_axis_anees` and `ensemble.per_axis_anees` are new. The
  per-axis test runs across independent runs, not within one: a single
  run's per-axis time mean is too autocorrelated (lag-1 about 0.9 on
  position) for a chi-square band. Per-case per-axis means are recorded, not
  gated.
- `calibration.q_hat_increases` is dropped. The scalar q was large because it
  was covering a frame error, so its size is not a criterion.
- `ablation.previous_fix_cancels` is new. The previous fix passes the 6-dof
  verdict (24/24) and fails the per-axis test.

## Tests

`tests/test_e13_07b_navigation_consistency.py` covers both layers:

- **Unit layer.** The roll term is the time derivative that `eci_to_lvlh`
  omits, and a filter without it drifts in cross-track. The interval
  estimator recovers white acceleration and flags a velocity-level error. A
  synthetic covariance with position under-dispersed and velocity
  over-dispersed passes the 6-dof mean, upper-tail and band-rate checks but
  fails the per-axis ANEES.
- **Evidence layer.** The verdict follows the gates. The acceptance record
  equals the bench's own declaration. Each per-axis ANEES gate is rebuilt
  from the artifact's per-epoch series against a band computed in the test.
  The frozen E13-07 evidence is intact. The recorded outcome is asserted:
  both per-axis gates fail, the time-averaged ANEES is in band, and the
  shortfall is the cross-track epoch rate.
