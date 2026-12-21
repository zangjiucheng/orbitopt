# E13C Q-12: navigation-consistency re-qualification, per LVLH axis (task #536)

Epic #533 (QC carry-over). The E13-07 independent GNC verification
([report](e13_07_gnc_independent_reflight.md) /
[artifact](e13_07_gnc_independent_reflight.json)) matched the campaign verdicts
24/24 but failed **navigation consistency 24/24**: observation NIS passed at
about 1.00/dof, while estimate NEES averaged **14.29/dof** with about 74% gate
violations. This benchmark finds the cause, fixes it in the filter, and
re-qualifies the same 24 reference samples per LVLH axis, so axes that err in
opposite directions cannot cancel.

**Verdict: PASSED.** All 17 declared gates pass. Task #617 closed the last
gate of the `1e99234` run, `ensemble.per_axis_anees`, inside the bound that
run used (central 95% chi²(N)/N band per axis, per-epoch ANEES inside on
≥ 0.70 of common epochs): cross-track **position** on the 22-run train
ensemble is inside the band on 77% of epochs (59% at `1e99234`), and its
time-averaged ANEES is 1.32 against the band [0.499, 1.672]. The holdout
passes the per-axis test on all six axes, cross-track rate inside on 92% of
epochs, up from 52% at `b795951`.

The machine reading is
[`e13_07b_navigation_consistency.json`](e13_07b_navigation_consistency.json),
written whole by the bench in the task #617 run (snapshot commit
`c111ee9e…`, the synced tree on the compute host, which has no `.git` of
its own). The process-model choice was made on train draws only, in
[`e13_07b_process_model_study.json`](e13_07b_process_model_study.json),
written by `benchmarks/bench_e13_07b_process_model_study.py` at `1e99234`.
To reproduce:

```console
PYTHONPATH=src python benchmarks/bench_e13_07b_navigation_consistency.py --jobs 32
```

The qualification took 649 s at 32 jobs, CPU only, with Python 3.12.3,
numpy 2.5.4 and scipy 1.18.1 (`q12venv` on the compute host). It flew 66
velocity-tuning flights, 330 pooled roll-scale grid flights, 116 matrix
flights, and ran a 66-draw calibration. The artifact binds the frozen
E13-07 evidence by SHA-256 `f0081577…2c9c`, and that file is unmodified.
The bound was frozen before the run: no gate, band, or floor changed.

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

## Second cause: the J2 cross-track acceleration CW leaves out

With the roll carried and one constant density per axis (`b795951`), the
holdout cross-track rate ANEES ran about 2 from 800 to 1600 s and about 0.5
after 2400 s. Three questions decided the fix, all answered on train draws
before the holdout was flown again.

**Is the 0.70 epoch floor reachable?** Yes. A filter that is consistent by
construction (truth drawn from its own CW + white-acceleration model, exact
Kalman filter, this bench's cadence and sensor, 202 scored epochs) has a mean
epoch-in-band rate of 0.95 on every axis. Over 1000 simulated ensembles, all
six axes clear 0.70 together in 100% of them at N = 24 and in 99.3% at
N = 22. With a near-zero density, which makes the errors strongly
autocorrelated, the rates are still 97.2% and 96.1%. The floor is not too
strict for a consistent filter, so the shortfall is a model gap.

**What is the cross-track error?** It is the acceleration CW leaves out.
`gnc.ekf.lvlh_relative_dynamics` linearises the relative motion about the
chief on two-body + nominal J2, in the rolling LVLH frame. On the 66
calibration draws its omitted term `(A - A_CW) x` removes 99.7% of the
one-interval cross-track velocity residual (rms 0.209 mm/s, down to
0.012 mm/s), and it has the shape of the failure:

```
t from (s)               0    400   800   1200  1600  2000  2400  2800  3200  3600
CW cross-rate rms mm/s   0.17  0.32  0.37  0.33  0.21  0.09  0.02  0.01  0.03  0.08
```

**Model it, or shape the noise?** Each process model was flown through
`RelativeNavEKF` on open-loop train flights with synthetic readings, tuned
on index 0 by this bench's rule, and scored on indices 0, 3 and 1 (N = 22
each). The cross-track-rate epoch-in-band rate:

| process model | index 0 | index 3 | index 1 | whole per-axis gate |
|---|---|---|---|---|
| CW, constant density (`b795951`) | **0.64** | **0.67** | 0.75 | fails 2 of 3 |
| two-body + nominal J2, own chief | **0.67** | **0.47** | **0.44** | fails 3 of 3 |
| two-body + nominal J2, truth-chief frames | **0.64** | **0.53** | **0.56** | fails 3 of 3 |
| two-body + the draw's true J2 coefficient | 1.00 | 0.81 | 1.00 | passes 2 of 3 |
| CW, cross-track density follows the omitted term | 0.97 | 0.78 | 0.94 | **passes 3 of 3** |

Modelling nominal J2 does not fix it. The J2 coefficient varies by 3% per
cluster in the campaign, and that 3% error has the same time shape as the
whole term. With the J2 term modelled, the tuned density drops about 100x,
so the 3% part sets the inconsistency on its own. The oracle row confirms
this: given the draw's true coefficient, cross-track rate is consistent. A
navigation filter cannot know that coefficient. The density that follows the
omitted term passes the whole gate on every scored train index, so the
qualification uses it.

## The fix

- **Shaped cross-track density.** `RelativeNavEKF(q_shape_tau_s=...)` adds
  `tau_i * a_i^2` to axis `i` at every predict, where `a = (A - A_CW) x` is
  the acceleration CW leaves out at the current estimate. `A` is built from
  the last chief state the filter was handed and the planning model's
  two-body + nominal J2. A model error that stays correlated over a time
  `tau` has white-noise-equivalent density about `tau * a^2`. Only
  cross-track is shaped (`SHAPED_AXES`): in the train replays, shaping
  radial and along-track as well moved no in-plane statistic.
  `ClosedLoopSampleConfig.q_shape_tau_s` turns it on. By default it is
  off and the filter is unchanged bit for bit: the baseline arm reproduces
  the frozen E13-07 counts exactly.
- **Calibration.** `calibrate_q_accel` also splits the rolling residual into
  the omitted term and a remainder (`omitted_cw_term`). Cross-track starts
  at the remainder density, 7.18e-12 m²s⁻³, plus the omitted term's
  one-interval density `tau = T = 20 s`. The omitted term explains 82% of
  the radial, 56% of the along-track and 99.7% of the cross-track velocity
  residual.
- **Position-only roll noise (task #617).** The shaped density fixed
  cross-track velocity but left cross-track *position* under-dispersed on
  the train ensemble: a velocity-level error enters position directly, and
  raising the velocity density to cover it over-covers velocity. So
  `RelativeNavEKF(roll_position_noise_scale=...)` adds
  `(scale * dt * w_x)^2 * m m'` to the position block of `P` only, with
  `m = (0, rho_z, -rho_y)` the roll coupling at the current estimate.
  The scale is not tuned on the ensemble index: it is picked by grid
  search (0.03, 0.1, 0.3, 1.0, 3.0; 0.03 is the campaign's J2 `sigma_rel`)
  on pooled closed-loop flights of all calibration indices 0–2 (66 runs),
  for the pooled cross-track ANEES closest to 1 in log subject to the
  pooled cross epoch rate ≥ 0.70. The pooled cross ANEES ran
  1.166, 1.155, 1.081, 0.865, 0.694 across the grid; 1.0 and 3.0 fall below
  the epoch floor (0.64, 0.47), so the search selects **0.3**. Off by
  default (`scale = 0`): the baseline arm is unchanged bit for bit.

### The roll fix (`b795951`, kept)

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
  that stays correlated across the filter's memory, so the measured density
  is only the starting point. Three declared rounds of
  `q_i <- q_i * ANEES(velocity_i)^1.2` set the scale. On cross-track the
  step scales `q_c` and `tau_c` together, so the shape stays the one the
  physics gives. Each round flies closed loop on train calibration draws
  (clusters 0–21, index 0). Position axes are not tuned, so they serve as
  the independent check.

| round | q (radial, along, cross) m²s⁻³ | tau_c s | ANEES (r, a, c, ṙ, ȧ, ċ) |
|---|---|---|---|
| measured | 4.59e-8, 3.86e-8, 7.18e-12 | 20 | 1.34, 1.90, 3.85, 3.88, 4.48, 7.94 |
| 1 | 2.34e-7, 2.33e-7, 7.18e-11 | 200 | 1.29, 1.21, 1.14, 1.22, 1.19, 0.97 |
| 2 | 2.96e-7, 2.87e-7, 6.93e-11 | 193 | 1.26, 1.17, 1.15, 1.09, 1.08, 0.99 |
| final (flown on the reported arms) | **3.27e-7, 3.17e-7, 6.85e-11** | **191** | |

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
| `b795951`, roll, constant q (holdout) | 1.16 | 1.16 | 1.15 | 1.07 | 1.01 | 1.05 |
| `b795951`, roll, constant q (train ensemble) | 1.08 | 1.10 | 1.57 | 1.09 | 1.06 | 1.09 |
| qualified, shaped cross-track (holdout, `1e99234`) | 1.16 | 1.16 | 1.09 | 1.07 | 1.01 | 1.13 |
| qualified, shaped cross-track (train ensemble, `1e99234`) | 1.08 | 1.10 | 1.46 | 1.09 | 1.06 | 1.16 |
| qualified, + roll-position noise 0.3 (holdout) | 1.16 | 1.16 | 1.00 | 1.07 | 1.01 | 1.12 |
| qualified, + roll-position noise 0.3 (train ensemble) | 1.08 | 1.10 | 1.32 | 1.09 | 1.06 | 1.14 |

**Fraction of epochs inside the band** (floor 0.70):

| arm | radial | along | cross | radial rate | along rate | cross rate |
|---|---|---|---|---|---|---|
| baseline | 0.74 | 0.49 | 0.07 | 0.49 | 0.38 | 0.49 |
| previous fix | 0.64 | 0.67 | 0.40 | 0.00 | 0.00 | 0.00 |
| `b795951` (holdout) | 0.97 | 0.87 | 0.98 | 0.79 | 0.80 | **0.52** |
| `b795951` (train ensemble) | 0.73 | 0.95 | **0.58** | 0.75 | 0.87 | **0.59** |
| qualified (holdout, `1e99234`) | 0.97 | 0.87 | 0.99 | 0.79 | 0.80 | 0.92 |
| qualified (train ensemble, `1e99234`) | 0.73 | 0.95 | **0.59** | 0.75 | 0.87 | 0.89 |
| qualified + roll noise (holdout) | 0.97 | 0.87 | 1.00 | 0.79 | 0.80 | 0.92 |
| qualified + roll noise (train ensemble) | 0.73 | 0.95 | 0.77 | 0.75 | 0.87 | 0.85 |

The same quantity in inertial axes, as the per-case mean of error²/variance
averaged over cases:

| arm | x | y | z | vx | vy | vz |
|---|---|---|---|---|---|---|
| baseline | 23.1 | 19.3 | 22.5 | 5.47 | 4.30 | 4.61 |
| previous fix | 1.47 | 1.34 | 1.58 | 0.092 | 0.089 | 0.087 |
| `b795951` (holdout) | 1.13 | 1.16 | 1.18 | 1.10 | 0.90 | 1.04 |

### Cross-track rate, epoch by epoch

The holdout cross-track-rate ANEES, averaged over each tenth of the
4030 s scored span:

```
t from (s)             10    410   810   1210  1610  2010  2410  2810  3210  3610
b795951, constant q    0.80  1.69  2.07  2.04  1.22  0.69  0.46  0.49  0.54  0.56
shaped cross-track     1.02  1.06  0.92  0.99  1.11  1.43  1.32  0.93  0.92  1.56
```

### The final gate: ensemble cross-track position (closed, task #617)

At `1e99234` the train ensemble's cross-track position ANEES ran 1.6 to 2.4
from about 800 to 2800 s, above the band on 41% of epochs, concentrated in
a few draws (cluster 9, J2 coefficient 5.8% off nominal, per-case mean 6.4
against a median of 1.15; per-case correlation with the J2 error 0.3).
On the holdout the same axis was in band on 99% of epochs. The
position-level process noise suggested here was tried as the
roll-position noise above: it is shaped by the same `w_x * rho` coupling
that carries the roll error, it inflates position variance only, and its
scale is selected on calibration indices 0–2, never on the ensemble
index 3 or the holdout. With scale 0.3 the ensemble cross-track epoch
rate is 0.77 and the time-averaged ANEES 1.32, inside the frozen band;
the holdout cross-track epoch rate is 1.00. All 17 gates pass. What
remains unproven is the mechanism: the position-level noise closes the
gate whether or not the J2-coefficient roll error is its whole cause,
and a J2-coefficient state was not attempted.

## Six-dof gates (same 24 reference samples, same verdict API)

| arm | est NEES pass | mean/dof (max) | per-row χ²(6) band rate, min | 3σ coverage, min | obs NIS pass |
|---|---|---|---|---|---|
| baseline (reproduces frozen) | **0/24** | 14.29 (17.33) | 0.015 | 0.267 | 24/24 |
| previous fix | 24/24 | 0.815 (1.11) | 0.559 | 0.921 | 24/24 |
| qualified | **24/24** | 1.057 (1.46) | **0.817** | 0.936 | 24/24 |
| train ensemble, baseline | 0/22 | 13.92 | 0.094 | 0.312 | 22/22 |
| train ensemble, qualified | **22/22** | 1.093 (1.87) | 0.678 | 0.837 | 22/22 |

The per-row band-rate floor is back at **0.70**, the value first declared,
and the qualified holdout arm clears it at 0.792. The previous fix failed it
at 0.559. The band-rate and coverage gates apply only to the reference arm.
On the ensemble they are recorded but not gated, and there the ensemble's
0.574 and 0.802 would not clear them.

**Independent dynamics.** Each qualified reference run is re-flown with
scipy dop853 from the recorded truth initial state plus the executed control
events. The reconstruction matches the recorded truth to within 1.0 mm. Re-scored
against that track, the mean NEES/dof is at most 1.113x the recorded
value. The bench does not re-fly with TudatPy, so the
artifact records that line as `not_checked` with the reason. The E13-07
TudatPy line stands as recorded there.

## Acceptance changes

No gate changed in the task #617 run either: the declaration and its
floors are the ones `b795951` ran under, and the new roll-position noise
is a filter change only, recorded in `acceptance_changes` with the
previous entries. All were declared before the run that produced the
artifact. The bench writes these changes into the artifact under
`acceptance_changes`:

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
  omits, and a filter without it drifts in cross-track.
  `lvlh_relative_dynamics` is CW on a circular two-body orbit, and on a
  two-body + J2 pair it leaves under 1e-6 m/s² of cross-track acceleration
  where CW leaves about 2e-5. The shaped density is the base density plus
  `tau a^2` and enters `P` exactly so. Without a shape the filter is
  unchanged bit for bit. The calibration's omitted term carries over 99% of
  the cross-track velocity residual. The interval estimator recovers white
  acceleration and flags a velocity-level error. A synthetic covariance with
  position under-dispersed and velocity over-dispersed passes the 6-dof
  mean, upper-tail and band-rate checks but fails the per-axis ANEES.
- **Evidence layer.** The verdict follows the gates. The acceptance record
  equals the bench's own declaration. Each per-axis ANEES gate is rebuilt
  from the artifact's per-epoch series against a band computed in the test.
  The frozen E13-07 evidence is intact. The recorded outcome is asserted:
  all gates pass inside the frozen bound, and the roll-position scale is
  selected on calibration indices only. The study artifact is checked too:
  the ideal filter clears the floor, nominal-J2 models leave cross-track rate
  short, and the shaped density passes on every scored train index.
