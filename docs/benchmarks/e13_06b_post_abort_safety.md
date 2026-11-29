# E13-06b — post-abort keep-out safety: unsafe-coast abort + capped separation burn (task #455)

Epic #441. E13-06 showed detection and post-abort safety are different
properties: on the nav-fault campaign every real truth violation was aborted
(0 / 247 missed) yet only 155 / 264 post-abort coasts stayed outside the
keep-out sphere. This task analyzes those 109 failures and improves the
abort policy. The machine reading is
[`e13_06b_post_abort_safety.json`](e13_06b_post_abort_safety.json);
reproduce with `PYTHONPATH=src python benchmarks/bench_e13_06b_post_abort_safety.py
--jobs 16 -o …` (≈30 min wall at 16 jobs, CPU only, 792 flights).

## Why the 109 post-abort failures happen

All 109 failed samples abort at t = 710–730 s — late in the E13-06 chain
warning → hold → `passive_unsafe` resume → delayed hard trip — with truth
still **outside** the sphere at the abort tick (min post-abort margins are
−1 to −485 m, reached minutes into the coast, not at the abort epoch). The
mechanism is the deferral, not the abort: under the 7.5 km line-of-sight
bias the inner law steers on the estimate the supervisor has just declared
untrustworthy, so by the time the speed-cap trip fires, the true trajectory
is inbound and a burn-free coast cannot undo the remaining approach. The
supervisor's own coast prediction sees the danger (the warnings fire) but
E13-06 treats it as a reason to hand command *back* to guidance.

## The two policy changes (`SupervisorConfig`)

*`abort_on_unsafe_coast` (bool, default False = E13-06 bit-identical).* The
two deferral gates become abort triggers: a debounced warning whose coast
lower bound fails the 200 m holdable margin, and a hold whose coast
prediction turns red, each go straight to ABORT. Monitors, bands, debounce,
truth scoring and the keep-out definition are untouched.

*`abort_burn_max_m_s` (float, default 0.0 = zero-thrust abort, E13-06).*
The tick that enters ABORT may command one impulse: in-plane grid search
(12 directions × 25–100 % of the cap) scored by the same covariance-grown
coast model the passive monitor uses, candidate covariance inflated by 30 %
of the commanded magnitude per velocity axis for execution error; smallest
clearing magnitude, else best improver > 5 m, else no burn. Burns are
recorded outside the alert stream, and the campaign re-grades TRUTH after
the burn — the cap is applied to the commanded impulse, realized through the
same execution-error actuator as every other burn. Here the cap is 1.0 m/s.

## Results (identical draws, 22 × 12, seed base 20 000 000)

| arm | n | missed / truth violations | aborted | post-abort keep-out passed (Wilson 95 %) | false-alarm samples | burn samples / Σdv |
| --- | --- | --- | --- | --- | --- | --- |
| fault, baseline policy | 264 | 0 / 247 (upper 1.5 %) | 264 | **155 / 264 = 58.7 % [52.7, 64.5]** | 239 (90.5 %) | 0 |
| fault, improved policy | 264 | 0 / 40 (upper 8.8 %) | 264 | **251 / 264 = 95.1 % [91.8, 97.1]** | 237 (89.8 %) | 251 / 232.2 m/s |
| clean, improved policy | 264 | 0 / 0 | 1 | 1 / 1 | 1 (0.4 %) | 1 / 0.75 m/s |

*Post-abort safety (the headline).* The baseline arm reproduces the E13-06
artifact exactly (155 / 264, 0 / 247 missed, 239 false-alarm samples),
confirming the paired comparison starts from the same run. Safety moves
58.7 % → 95.1 %, paired McNemar exact
test on the 264 identical samples: 98 fail→pass vs 2 pass→fail, p = 8.0e-27.
The keep-out definition is unchanged and is graded independently
(`evaluate_trajectory_safety` on the flown truth samples after the first
abort, both arms). Every cluster improves or holds; no cluster loses a
passing sample on net (per-cluster counts and per-cluster McNemar in the
artifact, `per_cluster`).

*Detection is unchanged at zero missed.* The improved arm's smaller
violation denominator (40 vs 247) is a side effect of the cure — aborting
120 s earlier and burning stops the corrupted approach before most truth
violations form. No new missed alarms appear in either arm, and the clean
arm's specificity is unchanged: the same single sample (cluster 12, index 2)
as E13-06 aborts, now earlier via the passive gate with a 0.75 m/s burn and
a post-abort coast 3029 m clear.

*False alarms.* 239 → 237 false-alarm samples (−2: two marginal samples now
abort sooner and re-arm), alert intervals 352 → 237 (earlier decisive aborts
shorten alert durations). The improved policy is not quieter on purpose;
the two removed are the same debounced warnings that became aborts.

*What the burn costs.* 251 of 264 faulted aborts carry one impulse, median
1.0 m/s (cap-bound: these coasts need the whole cap), Σdv 232 m/s across
the campaign, against a plan of 10.3 m/s — aborts are mission-ending, so
this is insurance spent on flights that already stopped trying to dock.

## Limitations stated plainly

- The 2 pass→fail regressions (clusters 17/18, t = 590 s aborts) are the
  honest cost of aborting earlier: the burn model is CW-linearized around
  the corrupted estimate and execution error draws land differently; both
  sit within the 13-sample residual.
- 11 samples stay unsafe (fail-fail): the burn grid finds no > 5 m improver
  within 1 m/s on those geometries (closure too fast, horizon too long);
  a larger cap or out-of-plane directions were not tuned — one cap value
  (1 m/s) is declared up front and the artifact reports it as shipped.
- Sigma optimism remains: the coast lower bound is delta-method, and the
  30 % execution inflation is a DESIGN ASSUMPTION; the campaign's truth
  re-check is the real verdict, and 12 of the 13 residual failures land
  within 350 m of the sphere.
- Detection statistics on the improved arm have a small denominator (40)
  precisely because early aborts prevent violations; the artifact reports
  both denominators, and zero-missed is claimed per arm, not pooled.
