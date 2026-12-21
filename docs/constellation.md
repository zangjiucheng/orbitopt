# Constellation access and coverage (E26-01)

`orbitopt.constellation` declares a Walker-delta constellation and
computes, for a declared window, either the refined access intervals to
one ground point or per-cell coverage of a ground grid. It is the
first stage of the E26 constellation work; E26-02 verifies it against
independent analytical cases and measures scaling before any
distributed dependency is added.

## Contracts

| Type | Declares |
|---|---|
| `ConstellationGeometry` | Pattern (`walker_delta` only), planes, satellites per plane, inclination, altitude, eccentricity, argument of perigee, Walker phase offset `F`, first RAAN. Satellite elements are derived, never stored. |
| `Scale` | Window (`start_s`, `end_s`) and the sampling step that brackets access boundaries. |
| `ResourceEnvelope` | Hard budgets: satellites, planes, duration, grid cells, and estimated elevation evaluations (`satellites × targets × samples`). A stage that exceeds one is refused at construction. |
| `AccessStage` / `CoverageStage` | One ground point, or a `CoverageGrid` at a required simultaneous multiplicity. |
| `AccessArtifact` / `CoverageArtifact` | Intervals or per-cell results plus metrics, validated against `schemas/constellation-stage-1.0.json`. |

## Model

Keplerian two-body propagation from epoch `t = 0`, spherical Earth
(mean radius 6371.0088 km) rotating sidereally. Access intervals are
bracketed on the sample grid and both edges are bisected on elevation,
including the exact window end in the sampling budget. A pass or gap
entirely between samples can be missed. Choose a step smaller than the
shortest event of interest. Peak elevation is the sampled maximum. Coverage is built from the
same refined intervals per cell: covered time is the interval union,
multiplicity is a sweep over interval endpoints, and a cell meets its
requirement only when the multiplicity is met at every instant.

Not modelled (disclosed on every artifact): `j2_and_perturbations`,
`aerodynamic_drag`, `eclipse`, `terrain_masking`,
`link_budget_and_attenuation`, `satellite_availability_and_outages`.

## Planner and Workbench

`ConstellationPlanner.capability_report()` is derived from the contract
vocabularies; `check_stage_supported` refuses stages outside it.
`ConstellationWorkbench` (`orbitopt.viz.workbench.constellation`) is the
Qt-free control model: `stage_from_controls` builds the typed stage
from plain control values, `run` returns the artifact document.
`ConstellationCoveragePanel` (Library > Constellation coverage in the
Workbench) renders those controls as widgets; computation is
synchronous and envelope-gated.

## Verification and scaling (E26-02)

`benchmarks/bench_e26_02_constellation_verification.py` verifies the
stages without reusing `orbitopt.constellation.propagation` (only the
contract's Walker element derivation and the declared physical
constants are shared): access edges against the closed-form maximum
central angle `acos((Re/r) cos e) - e` divided by the relative
satellite/ground angular rate; positions against a bisection-Kepler,
rotation-matrix transcription (eccentric included); and coverage
against fine-sample (2 s) counting with no intervals. The committed
record `benchmarks/results/e26-02/verification.json` passes 155/155
rows. Verification caught one real defect, fixed in
`propagation._union_stats`: the longest below-required run was reset
at every interval event, so a never-doubly-covered cell reported
2558.75 s instead of the full 3600 s window; it now spans events.

Scaling was measured as min-of-5 wall time for `plan_coverage` with
one factor varied at a time (log-log exponent against that factor).
Exponents: satellites 0.80, cells 0.96, duration 1.06, sample count
0.78 — all inside the [0.7, 1.4] gate (values below 1 reflect fixed
overhead and bisection at small sizes, not sublinear work). The
largest case measured (48 satellites, 25 cells, 3600 s) took a median
11.2 s, and at ~17 µs per estimated evaluation the default envelope
(4,000,000 evaluations) extrapolates to ~70 s single-process. No
distributed dependency is warranted; the default envelope is
batch-scale, and interactive Workbench runs should use smaller
envelopes. Re-run with
`PYTHONPATH=src python3 benchmarks/bench_e26_02_constellation_verification.py`
(`--quick` for the smaller test-scale sweeps).
