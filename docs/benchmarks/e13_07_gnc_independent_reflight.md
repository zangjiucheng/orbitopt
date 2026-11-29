# E13C-02 — independent GNC benchmark: TudatPy re-flight of the E13-04 closed-loop campaign (task #454)

Epic #441. E13-04 characterized the closed loop (258/264 passes) but the
campaign had no independent-dynamics archive at the scale of E12-10's
re-flight, so the closed-loop results could not yet be called
*independently verified*. This benchmark re-flies the recorded closed-loop
samples in TudatPy — an independent multi-arc propagator that never ran in
the campaign — re-grades them, and records the agreement. The
machine reading is
[`e13_07_gnc_independent_reflight.json`](e13_07_gnc_independent_reflight.json);
reproduce with

```console
PYTHONPATH=src /path/to/env-with-tudatpy/bin/python \
  benchmarks/bench_e13_07_gnc_independent_reflight.py --jobs 16 --require-checked \
  -o docs/benchmarks/e13_07_gnc_independent_reflight.json
```

(≈10 min wall at 16 jobs; CPU only. Without a TudatPy backend the run
records `not_checked` + `REFLIGHT_BACKEND_MISSING` and `--require-checked`
exits 4 — it never imputes a pass.)

## Sample selection rule

Selection is made **only from the frozen E13-04 artifact** before anything
flies, and the chosen roles are recorded per sample:

1. **Every failure sample** (stride to 8/class if a class holds more) —
   6/6 `safety_violation` samples; no other class had failures.
2. **Boundary successes read out of the frozen reasons**: worst arrival-gate
   success (max `position_error_m`), smallest positive safety margin, and
   highest realized Δv (fuel budget boundary).
3. **Successes by stride** over sorted (cluster, index), capped at 16.
4. Total cap 32. This run selected **24** samples (6 failures, 18
   successes = 16 stride + 2 additional boundary samples).

## Method

* **Identity guard.** Each selected sample is first re-run through the
  frozen campaign call (`fly_closed_loop_sample`, same mission/campaign
  YAMLs, shas recorded). If a re-run disagrees with the frozen row on
  outcome or failure class the run aborts (exit 2); 0 drifts.
* **Evidence binding.** Every sample carries the E13-07 replay's
  run/verification digests (`verify_evidence_binding` re-checked), and the
  archive binds the E13-04 artifact sha256, both mission YAML digests and
  the sealed ground-plan digest.
* **Independent verdict.** The recorded Control Events (impulses from the
  run log, plus the passive releases) are replayed in TudatPy
  (`propagate_multi_arc`, J2+drag, dense states on the outcome time grid)
  and the **same** mission grader (`robustness.grade_flight`, tolerances
  untouched) re-decides success/failure, including keep-out margins during
  the passive contingency coast. A **verdict flip** is
  independent failure class ≠ frozen failure class.
* **Bands** (agreement on the acceptance quantities, stated up front):
  arrival position error ≤ 100 m, relative speed at gate ≤ 0.05 m/s,
  min-range difference ≤ 100 m, passive keep-out margin difference ≤ 400 m,
  realized Δv ≤ 1e-6 m/s. The E13-07 `model_error` line (state re-flight,
  100 m / 0.05 m/s) is tracked per sample.

## What the numbers say

* **24/24 samples independently checked. 0 verdict flips. 0 band
  violations.** All 6 recorded failures reproduce as failures (all
  `safety_violation`, same class); every re-flown success stays a success.
* **Max residuals** (independent − recorded): arrival position error
  **0.156 m** (band 100), relative speed at gate **1.4 mm/s** (band 0.05),
  min-range **0.052 m** (band 100), passive keep-out margin **58.3 m**
  (band 400), realized Δv **1.8e-15 m/s**. The closed loop's realized
  behavior transfers across propagators at metre level; the passive-coast
  margin difference is dominated by J2/drag phase drift over the 5400 s
  contingency, well inside the declared band.
* **Error classes** (E13-07 replay of each run log): `model_error`,
  `numerical_error`, `optimizer_control_nonconvergence` pass on all 24.
  `navigation_inconsistency` **fails** on all: the observation NIS is
  consistent (mean ≈ 1.0), but the estimate-NEES gate violates on every
  sample (mean NEES/dof ≈ 14). E13-04's EKF under-claims its own
  estimate covariance. This is recorded as an error class of the *producer
  record*; it does not bear on the independent model agreement, but it is
  the honest caveat on any statement that leans on the filter's covariance.
* **Classification**: label earned — *Independently Verified Closed-Loop
  Guidance Characterization* (checked + full failure coverage + 0 flips +
  0 band violations). The wording claims independent evidence, not design
  robustness or safety.

## Coverage, honestly stated

24/264 closed-loop samples re-flown: **failures 6/6 (all)**, successes
**18/258 (sampled** — stride cap 16 plus 2 boundary additions; **NOT every
success was re-flown**, unlike E12-10, because this campaign holds 258
successes). The verdict agreement is therefore demonstrated on the full
failure population and on a rule-selected success stratum, not on every
success. The campaign remains a *characterization* under its declared
stress conditions.
