---
title: Multi-body astrodynamics
nav_order: 15
---

# Multi-body astrodynamics

The **Multi-body** workspace studies the circular restricted three-body
problem (CR3BP). Choose a system preset, initial state, propagation span and
integrator, then click **Run study**. Result tabs show trajectories, Hill
regions, Poincare sections, orbit families and the study record.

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
