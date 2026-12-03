# E17-10 independent numerical qualification

Status: **PASS** (128 gate rows, 0 failing). Created 2026-12-03T17:52:42Z. Protocol digest `040beb1b069e795d...`.

## Scope and reference basis

Independent numerical qualification of the E17 CR3BP stack (Earth-Moon, DE441 GMs, mu = 0.01215058426722356). The campaign is hermetic: every reference is either re-derived from published equations inside this script, a Decimal(60) high-precision solve, a published value frozen in the protocol before measurement, or the committed e17-06 periodic-orbit catalog (which itself was built against the JPL DES-216/DE441 constant set). The JPL Three-Body Periodic Orbit catalog endpoint (3bp.jpl.nasa.gov) was unreachable from the campaign network; the catalog file `benchmarks/results/e17-06` is the committed independent-reference dataset for closure/period/stability cross-verification, and libration-point locations are checked against the published Koon-Lo-Marsden-Ross Earth-Moon table.

## Independent references

| Reference |
| --- |
| Murray & Dermott, Solar System Dynamics (2000), ch. 4 (field) |
| Koon, Lo, Marsden & Ross (2006), Sec. 3.4 (libration table) |
| Richardson & Cary (1975) third-order Lyapunov expansion |
| Broucke (1969) stability indices |
| committed catalog benchmarks/results/e17-06 (periodic orbits) |

## Gate table (frozen before measurement)

| Gate | Value |
| --- | ---: |
| `c1_field_max_abs_err` | 1e-12 |
| `c2_decimal_vs_double` | 1e-12 |
| `c2_residual` | 1e-12 |
| `c2_published_pos` | 0.0005 |
| `c2_published_c` | 0.0001 |
| `c2_analytic_c` | 1e-12 |
| `c3_jacobi_factor` | 100 |
| `c3_reverse_factor` | 1000 |
| `c4_inertial_position` | 1e-08 |
| `c4_frame_identity` | 1e-09 |
| `c5_closure_margin` | 10 |
| `c5_period` | 1e-06 |
| `c5_trace` | 1e-06 |
| `c5_lyapunov` | 1e-06 |
| `c5_jacobi` | 1e-12 |
| `c5_richardson_period_rel` | 0.03 |
| `c5_richardson_state` | 0.02 |
| `c6_slope_min_dop853` | 0.68 |
| `c6_slope_min_rk45` | 0.6 |

## Checks

### C1: Independent field re-implementation (Murray & Dermott ch. 4)

Rows: 3, failing: 0, digest `f3d964b7bb76cbbb...`, verdict: **PASS**

| Subject | Metric | Value | Gate | Passed |
| --- | --- | ---: | ---: | --- |
| pseudo-potential | `max_abs_error_vs_independent` | 1.77636e-15 | 1e-12 | yes |
| equations_of_motion | `max_abs_error_vs_independent` | 1.42109e-14 | 1e-12 | yes |
| jacobi_constant | `max_abs_error_vs_independent` | 3.55271e-15 | 1e-12 | yes |

### C2: Libration points: Decimal(60) solver and published table

Rows: 18, failing: 0, digest `7290fd1eee4ecf64...`, verdict: **PASS**

| Subject | Metric | Value | Gate | Passed |
| --- | --- | ---: | ---: | --- |
| L1 quintic root | `abs_decimal_minus_double` | 1.11022e-16 | 1e-12 | yes |
| L1 equilibrium residual | `abs_residual` | 1.05551e-15 | 1e-12 | yes |
| L2 quintic root | `abs_decimal_minus_double` | 0 | 1e-12 | yes |
| L2 equilibrium residual | `abs_residual` | 5.08542e-16 | 1e-12 | yes |
| L3 quintic root | `abs_decimal_minus_double` | 0 | 1e-12 | yes |
| L3 equilibrium residual | `abs_residual` | 2.03361e-16 | 1e-12 | yes |
| L1 vs published | `abs_position_error` | 1.51324e-05 | 0.0005 | yes |
| L1 vs published position | `jacobi_error_vs_reference_field_at_published_pos` | -2.58632e-09 | 0.0001 | yes |
| L2 vs published | `abs_position_error` | 1.78397e-05 | 0.0005 | yes |
| L2 vs published position | `jacobi_error_vs_reference_field_at_published_pos` | -2.34882e-09 | 0.0001 | yes |
| L3 vs published | `abs_position_error` | 0.000362645 | 0.0005 | yes |
| L3 vs published position | `jacobi_error_vs_reference_field_at_published_pos` | -3.97444e-07 | 0.0001 | yes |
| L4 vs published | `abs_position_error` | 5.55632e-05 | 0.0005 | yes |
| L4 vs published position | `jacobi_error_vs_reference_field_at_published_pos` | -6.46578e-09 | 0.0001 | yes |
| L4 analytic invariant C=3 | `abs_jacobi_error_vs_analytic` | 0 | 1e-12 | yes |
| L5 vs published | `abs_position_error` | 5.55632e-05 | 0.0005 | yes |
| L5 vs published position | `jacobi_error_vs_reference_field_at_published_pos` | -6.46578e-09 | 0.0001 | yes |
| L5 analytic invariant C=3 | `abs_jacobi_error_vs_analytic` | 0 | 1e-12 | yes |

### C3: Jacobi conservation and time reversibility

Rows: 48, failing: 0, digest `9d81b74d8af57a87...`, verdict: **PASS**

| Subject | Metric | Value | Gate | Passed |
| --- | --- | ---: | ---: | --- |
| L2-Lyapunov(e17-08) / DOP853 / tight | `jacobi_drift_inf` | 8.88178e-16 | 1.1e-11 | yes |
| L2-Lyapunov(e17-08) / DOP853 / tight | `reversal_state_error_inf` | 9.12447e-09 | 0.000331662 | yes |
| L2-Lyapunov(e17-08) / DOP853 / standard | `jacobi_drift_inf` | 8.88178e-16 | 1.1e-09 | yes |
| L2-Lyapunov(e17-08) / DOP853 / standard | `reversal_state_error_inf` | 2.27585e-08 | 0.00331662 | yes |
| L2-Lyapunov(e17-08) / DOP853 / loose | `jacobi_drift_inf` | 7.68274e-14 | 1.1e-07 | yes |
| L2-Lyapunov(e17-08) / DOP853 / loose | `reversal_state_error_inf` | 6.14968e-07 | 0.0331662 | yes |
| L2-Lyapunov(e17-08) / RK45 / tight | `jacobi_drift_inf` | 8.88178e-16 | 1.1e-11 | yes |
| L2-Lyapunov(e17-08) / RK45 / tight | `reversal_state_error_inf` | 1.65224e-08 | 0.000331662 | yes |
| L2-Lyapunov(e17-08) / RK45 / standard | `jacobi_drift_inf` | 7.54952e-15 | 1.1e-09 | yes |
| L2-Lyapunov(e17-08) / RK45 / standard | `reversal_state_error_inf` | 3.39792e-08 | 0.00331662 | yes |
| L2-Lyapunov(e17-08) / RK45 / loose | `jacobi_drift_inf` | 7.08766e-13 | 1.1e-07 | yes |
| L2-Lyapunov(e17-08) / RK45 / loose | `reversal_state_error_inf` | 3.37855e-06 | 0.0331662 | yes |
| L2-planar-Lyapunov(C=3.349) / DOP853 / tight | `jacobi_drift_inf` | 1.94955e-13 | 1.1e-11 | yes |
| L2-planar-Lyapunov(C=3.349) / DOP853 / tight | `reversal_state_error_inf` | 5.81187e-11 | 0.000331662 | yes |
| L2-planar-Lyapunov(C=3.349) / DOP853 / standard | `jacobi_drift_inf` | 2.84901e-11 | 1.1e-09 | yes |
| L2-planar-Lyapunov(C=3.349) / DOP853 / standard | `reversal_state_error_inf` | 1.00908e-08 | 0.00331662 | yes |
| L2-planar-Lyapunov(C=3.349) / DOP853 / loose | `jacobi_drift_inf` | 3.99305e-09 | 1.1e-07 | yes |
| L2-planar-Lyapunov(C=3.349) / DOP853 / loose | `reversal_state_error_inf` | 1.40888e-06 | 0.0331662 | yes |
| L2-planar-Lyapunov(C=3.349) / RK45 / tight | `jacobi_drift_inf` | 2.56639e-12 | 1.1e-11 | yes |
| L2-planar-Lyapunov(C=3.349) / RK45 / tight | `reversal_state_error_inf` | 8.66523e-10 | 0.000331662 | yes |
| L2-planar-Lyapunov(C=3.349) / RK45 / standard | `jacobi_drift_inf` | 2.43825e-10 | 1.1e-09 | yes |
| L2-planar-Lyapunov(C=3.349) / RK45 / standard | `reversal_state_error_inf` | 8.38779e-08 | 0.00331662 | yes |
| L2-planar-Lyapunov(C=3.349) / RK45 / loose | `jacobi_drift_inf` | 2.33429e-08 | 1.1e-07 | yes |
| L2-planar-Lyapunov(C=3.349) / RK45 / loose | `reversal_state_error_inf` | 8.02626e-06 | 0.0331662 | yes |
| L2-planar-Lyapunov(C=2.857) / DOP853 / tight | `jacobi_drift_inf` | 2.93099e-14 | 1.1e-11 | yes |
| L2-planar-Lyapunov(C=2.857) / DOP853 / tight | `reversal_state_error_inf` | 3.79585e-13 | 0.000331662 | yes |
| L2-planar-Lyapunov(C=2.857) / DOP853 / standard | `jacobi_drift_inf` | 4.28413e-12 | 1.1e-09 | yes |
| L2-planar-Lyapunov(C=2.857) / DOP853 / standard | `reversal_state_error_inf` | 3.36573e-11 | 0.00331662 | yes |
| L2-planar-Lyapunov(C=2.857) / DOP853 / loose | `jacobi_drift_inf` | 6.0142e-10 | 1.1e-07 | yes |
| L2-planar-Lyapunov(C=2.857) / DOP853 / loose | `reversal_state_error_inf` | 1.08559e-08 | 0.0331662 | yes |
| L2-planar-Lyapunov(C=2.857) / RK45 / tight | `jacobi_drift_inf` | 4.08562e-14 | 1.1e-11 | yes |
| L2-planar-Lyapunov(C=2.857) / RK45 / tight | `reversal_state_error_inf` | 5.84656e-13 | 0.000331662 | yes |
| L2-planar-Lyapunov(C=2.857) / RK45 / standard | `jacobi_drift_inf` | 3.85514e-12 | 1.1e-09 | yes |
| L2-planar-Lyapunov(C=2.857) / RK45 / standard | `reversal_state_error_inf` | 5.96056e-11 | 0.00331662 | yes |
| L2-planar-Lyapunov(C=2.857) / RK45 / loose | `jacobi_drift_inf` | 3.63629e-10 | 1.1e-07 | yes |
| L2-planar-Lyapunov(C=2.857) / RK45 / loose | `reversal_state_error_inf` | 5.96675e-09 | 0.0331662 | yes |
| L4-perturbed / DOP853 / tight | `jacobi_drift_inf` | 8.88178e-16 | 1.1e-11 | yes |
| L4-perturbed / DOP853 / tight | `reversal_state_error_inf` | 7.00048e-15 | 0.000331662 | yes |
| L4-perturbed / DOP853 / standard | `jacobi_drift_inf` | 3.33067e-14 | 1.1e-09 | yes |
| L4-perturbed / DOP853 / standard | `reversal_state_error_inf` | 5.48029e-13 | 0.00331662 | yes |
| L4-perturbed / DOP853 / loose | `jacobi_drift_inf` | 1.93712e-12 | 1.1e-07 | yes |
| L4-perturbed / DOP853 / loose | `reversal_state_error_inf` | 1.21652e-10 | 0.0331662 | yes |
| L4-perturbed / RK45 / tight | `jacobi_drift_inf` | 1.33227e-15 | 1.1e-11 | yes |
| L4-perturbed / RK45 / tight | `reversal_state_error_inf` | 1.04472e-13 | 0.000331662 | yes |
| L4-perturbed / RK45 / standard | `jacobi_drift_inf` | 1.33227e-13 | 1.1e-09 | yes |
| L4-perturbed / RK45 / standard | `reversal_state_error_inf` | 9.42535e-12 | 0.00331662 | yes |
| L4-perturbed / RK45 / loose | `jacobi_drift_inf` | 1.1815e-11 | 1.1e-07 | yes |
| L4-perturbed / RK45 / loose | `reversal_state_error_inf` | 9.4269e-10 | 0.0331662 | yes |

### C4: Rotating vs inertial frame equivalence

Rows: 3, failing: 0, digest `c8b1ce8d2fc5a1a7...`, verdict: **PASS**

| Subject | Metric | Value | Gate | Passed |
| --- | --- | ---: | ---: | --- |
| L2-Lyapunov arc, synodic->inertial | `max_position_error_vs_independent_inertial` | 1.00766e-10 | 1e-08 | yes |
| L2-Lyapunov arc, synodic->inertial | `max_velocity_error_vs_independent_inertial` | 2.39871e-10 | 1e-07 | yes |
| frame identity C = 2(h_z - E_in) + mu(1-mu) | `max_identity_error` | 8.88178e-16 | 1e-09 | yes |

### C5: Periodic orbits vs committed e17-06 catalog + Richardson

Rows: 48, failing: 0, digest `bef8e857f20b1363...`, verdict: **PASS**

| Subject | Metric | Value | Gate | Passed |
| --- | --- | ---: | ---: | --- |
| L1-halo-N / L1-halo-N:029 | `closure_inf_recomputed` | 3.92227e-13 | 1e-09 | yes |
| L1-halo-N / L1-halo-N:029 | `abs_jacobi_error_vs_catalog` | 0 | 1e-12 | yes |
| L1-halo-N / L1-halo-N:029 | `abs_monodromy_trace_error_vs_catalog` | 2.71848e-09 | 0.00257283 | yes |
| L1-halo-N / L1-halo-N:029 | `abs_lyapunov_index_error_vs_catalog` | 1.05871e-12 | 7.85121e-06 | yes |
| L1-halo-N / L1-halo-N:029 | `broucke_sum_residual_vs_trace` | 0 | 2.57283e-05 | yes |
| L1-halo-S / L1-halo-S:029 | `closure_inf_recomputed` | 3.92227e-13 | 1e-09 | yes |
| L1-halo-S / L1-halo-S:029 | `abs_jacobi_error_vs_catalog` | 0 | 1e-12 | yes |
| L1-halo-S / L1-halo-S:029 | `abs_monodromy_trace_error_vs_catalog` | 2.71848e-09 | 0.00257283 | yes |
| L1-halo-S / L1-halo-S:029 | `abs_lyapunov_index_error_vs_catalog` | 1.05871e-12 | 7.85121e-06 | yes |
| L1-halo-S / L1-halo-S:029 | `broucke_sum_residual_vs_trace` | 0 | 2.57283e-05 | yes |
| L1-planar-Lyapunov / L1-planar-Lyapunov:b-1:000 | `closure_inf_recomputed` | 1.31592e-12 | 1e-09 | yes |
| L1-planar-Lyapunov / L1-planar-Lyapunov:b-1:000 | `abs_jacobi_error_vs_catalog` | 0 | 1e-12 | yes |
| L1-planar-Lyapunov / L1-planar-Lyapunov:b-1:000 | `abs_monodromy_trace_error_vs_catalog` | 1.80989e-09 | 0.00267938 | yes |
| L1-planar-Lyapunov / L1-planar-Lyapunov:b-1:000 | `abs_lyapunov_index_error_vs_catalog` | 6.76792e-13 | 7.89186e-06 | yes |
| L1-planar-Lyapunov / L1-planar-Lyapunov:b-1:000 | `broucke_sum_residual_vs_trace` | 0 | 2.67938e-05 | yes |
| L1-vertical /  | `closure_inf_recomputed` | 8.04095e-13 | 1e-09 | yes |
| L1-vertical /  | `abs_jacobi_error_vs_catalog` | 0 | 1e-12 | yes |
| L1-vertical /  | `abs_monodromy_trace_error_vs_catalog` | 2.82125e-09 | 0.00299298 | yes |
| L1-vertical /  | `abs_lyapunov_index_error_vs_catalog` | 9.43245e-13 | 8.00271e-06 | yes |
| L1-vertical /  | `broucke_sum_residual_vs_trace` | 4.54747e-13 | 2.99298e-05 | yes |
| L2-halo-N / L2-halo-N:015 | `closure_inf_recomputed` | 5.51424e-13 | 1e-09 | yes |
| L2-halo-N / L2-halo-N:015 | `abs_jacobi_error_vs_catalog` | 0 | 1e-12 | yes |
| L2-halo-N / L2-halo-N:015 | `abs_monodromy_trace_error_vs_catalog` | 3.2594e-10 | 0.000717734 | yes |
| L2-halo-N / L2-halo-N:015 | `abs_lyapunov_index_error_vs_catalog` | 4.55636e-13 | 6.57101e-06 | yes |
| L2-halo-N / L2-halo-N:015 | `broucke_sum_residual_vs_trace` | 0 | 7.17734e-06 | yes |
| L2-halo-S / L2-halo-S:015 | `closure_inf_recomputed` | 5.51424e-13 | 1e-09 | yes |
| L2-halo-S / L2-halo-S:015 | `abs_jacobi_error_vs_catalog` | 0 | 1e-12 | yes |
| L2-halo-S / L2-halo-S:015 | `abs_monodromy_trace_error_vs_catalog` | 3.2594e-10 | 0.000717734 | yes |
| L2-halo-S / L2-halo-S:015 | `abs_lyapunov_index_error_vs_catalog` | 4.55636e-13 | 6.57101e-06 | yes |
| L2-halo-S / L2-halo-S:015 | `broucke_sum_residual_vs_trace` | 0 | 7.17734e-06 | yes |
| L2-planar-Lyapunov / L2-planar-Lyapunov:001 | `closure_inf_recomputed` | 2.21998e-13 | 1e-09 | yes |
| L2-planar-Lyapunov / L2-planar-Lyapunov:001 | `abs_jacobi_error_vs_catalog` | 0 | 1e-12 | yes |
| L2-planar-Lyapunov / L2-planar-Lyapunov:001 | `abs_monodromy_trace_error_vs_catalog` | 4.50018e-09 | 0.00144903 | yes |
| L2-planar-Lyapunov / L2-planar-Lyapunov:001 | `abs_lyapunov_index_error_vs_catalog` | 3.11395e-12 | 7.27593e-06 | yes |
| L2-planar-Lyapunov / L2-planar-Lyapunov:001 | `broucke_sum_residual_vs_trace` | 0 | 1.44903e-05 | yes |
| L2-vertical / L2-vertical:017 | `closure_inf_recomputed` | 6.23677e-13 | 1e-09 | yes |
| L2-vertical / L2-vertical:017 | `abs_jacobi_error_vs_catalog` | 0 | 1e-12 | yes |
| L2-vertical / L2-vertical:017 | `abs_monodromy_trace_error_vs_catalog` | 8.61519e-10 | 0.00164149 | yes |
| L2-vertical / L2-vertical:017 | `abs_lyapunov_index_error_vs_catalog` | 5.25802e-13 | 7.401e-06 | yes |
| L2-vertical / L2-vertical:017 | `broucke_sum_residual_vs_trace` | 0 | 1.64149e-05 | yes |
| L1 planar frequency | `rel_error_lib_vs_independent_fd` | 1.40416e-09 | 1e-08 | yes |
| L1 Richardson A=0.01 order=2 | `rel_period_error_vs_independent_linear` | 1.40416e-09 | 1e-08 | yes |
| L1 Richardson A=0.01 order=3 | `rel_period_error_vs_independent_linear` | 0.000597253 | 0.03 | yes |
| L1 Richardson seed -> corrector | `closure_inf` | 6.03725e-13 | 1e-08 | yes |
| L2 planar frequency | `rel_error_lib_vs_independent_fd` | 8.62821e-10 | 1e-08 | yes |
| L2 Richardson A=0.01 order=2 | `rel_period_error_vs_independent_linear` | 8.62821e-10 | 1e-08 | yes |
| L2 Richardson A=0.01 order=3 | `rel_period_error_vs_independent_linear` | 0.000145518 | 0.03 | yes |
| L2 Richardson seed -> corrector | `closure_inf` | 6.43232e-14 | 1e-08 | yes |

### C6: Tolerance-convergence ladder (error vs tolerance slope)

Rows: 8, failing: 0, digest `5b4f386763de187e...`, verdict: **PASS**

| Subject | Metric | Value | Gate | Passed |
| --- | --- | ---: | ---: | --- |
| DOP853 rtol=1e-06 | `final_state_error_inf_vs_reference` | 1.99552e-08 | 0.0011 | yes |
| DOP853 rtol=1e-07 | `final_state_error_inf_vs_reference` | 2.45889e-09 | 0.00011 | yes |
| DOP853 rtol=1e-08 | `final_state_error_inf_vs_reference` | 2.55395e-10 | 1.1e-05 | yes |
| DOP853 ladder slope | `observed_error_vs_tolerance_slope` | 0.946422 | 0.68 | yes |
| RK45 rtol=1e-06 | `final_state_error_inf_vs_reference` | 2.26325e-07 | 0.0011 | yes |
| RK45 rtol=1e-07 | `final_state_error_inf_vs_reference` | 2.53351e-08 | 0.00011 | yes |
| RK45 rtol=1e-08 | `final_state_error_inf_vs_reference` | 2.60916e-09 | 1.1e-05 | yes |
| RK45 ladder slope | `observed_error_vs_tolerance_slope` | 0.969116 | 0.6 | yes |

## Error bounds and convergence

C3 Jacobi gates scale linearly with the declared per-call tolerance (factor 100); the reversal-round-trip gate scales with the square root of the tolerance (factor 1000 sqrt(rtol + atol)) because retrace error carries accumulated phase slip on near-equilibrium periodic arcs. Observed errors sit well below the gates at every rung. C6 measures the observed log-log slope of the final-state error over rtol = 1e-6 .. 1e-8 against a 1e-13 reference; embedded-RK error control gives an expected slope (p-1)/p on a short non-stiff arc, so the gates require at least 0.68 (DOP853, expected 7/8) and 0.6 (RK45, expected 4/5).

## Verdict

- Status: **PASS**
- Failed checks: none
- Wall time: 43.037 s
- Artifact digest: `bc32a6dd4d2fc4e54f8d398676a14123067ca908343a9209bd6bb6f03edc7b60`
