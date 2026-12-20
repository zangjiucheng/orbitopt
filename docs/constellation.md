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
so they do not depend on sample placement. Coverage is built from the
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
