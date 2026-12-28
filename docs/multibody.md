---
title: Multi-body astrodynamics
nav_order: 4.8
---

# Multi-body astrodynamics

The **Multi-body** workspace studies the circular restricted three-body
problem (CR3BP). Choose a system preset, initial state, propagation span and
integrator, then click **Run study**. Result tabs show trajectories, Hill
regions, Poincare sections, orbit families and the study record. Choose
**Help › Tutorials › Multi-body (CR3BP) Studies…** for a guided walkthrough
in the app.

## Coordinates and interfaces

States use canonical distance and time units in the synodic frame. Use the
system's declared scales when converting to physical units. **Frame: synodic**
switches the trajectory display to the inertial frame.

| Task | Python reference |
|---|---|
| System presets, units and artifacts | [Multi-body contract]({{ site.baseurl }}/api/python/orbitopt.astro.multibody/) |
| Equations of motion, Jacobi constant and propagation | [CR3BP]({{ site.baseurl }}/api/python/orbitopt.astro.cr3bp/) |
| Synodic and inertial transformations | [Frames]({{ site.baseurl }}/api/python/orbitopt.astro.frames/) |
| Equilibria and allowed regions | [Lagrange points]({{ site.baseurl }}/api/python/orbitopt.astro.lagrange/), [Hill regions]({{ site.baseurl }}/api/python/orbitopt.astro.hill_regions/) |
| Periodic families and stability | [Periodic orbits]({{ site.baseurl }}/api/python/orbitopt.astro.periodic_orbits/), [stability]({{ site.baseurl }}/api/python/orbitopt.astro.stability/) |
| Surface-of-section analysis | [Poincare sections]({{ site.baseurl }}/api/python/orbitopt.astro.poincare/) |

## Recorded qualification

The committed [E17 numerical qualification](benchmarks/e17_10_multibody_qualification.md)
passes **144/144 gate rows** for the declared Earth–Moon system. It checks
the field, equilibria, propagation, frames, periodic orbits and stability
against analytic results, independently implemented calculations and defect
criteria.

The report identifies the convergence checks that compare the library with
itself, the loose reversal bounds on strongly unstable arcs, and the use of
an independent periodic-orbit corrector in place of a published orbit table.
Its verdict applies to those recorded cases and gates.

The published-orbit-table comparison is R02-03:
`orbitopt.astro.external_cr3bp` compares the in-house periodic-orbit
correctors against seven pinned Earth–Moon entries from the NASA/JPL
Three-Body Periodic Orbits API (version 1.0, retrieved 2026-12-20;
L1/L2 halo north and south, L1/L2 Lyapunov, DRO), vendored with SHA-256
digests in `src/orbitopt/data/jpl_cr3bp_reference.json`. Each orbit is
judged on independent propagation with a separately written right-hand
side and on an in-house correction at the JPL mass ratio, against
tolerances frozen in `TOLERANCES`. The per-orbit report is
`benchmarks/results/r02-03-jpl-reference/report.json` (regenerate with
`benchmarks/bench_r02_03_external_cr3bp.py`).

The DRO bounds are R02-05: `orbitopt.astro.dro_bounds` re-judges
in-house DRO candidates independently of the machinery that produced
them, against criteria frozen in `DRO_BOUNDS` (independent closure and
Jacobi recomputation, half-period symmetry, the Moon-centred annulus
`0.18..0.85` DU with `|winding| = 1`). A candidate passes only when
every independent check holds *and* its period and Jacobi constant
match the pinned JPL DRO entry; a refuted check fails it, and
everything else — a DRO-shaped orbit with no external counterpart, a
different mass ratio, a missing reported Jacobi constant — stays
`inconclusive`, never a pass. The report is
`benchmarks/results/r02-05-dro-bounds/report.json` (regenerate with
`benchmarks/bench_r02_05_dro_bounds.py`).
