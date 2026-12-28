---
title: Space environment
nav_order: 4.9
---

# Space environment

The **Environment** workspace compares two force-model stacks on one orbit.
Choose the models, inspect their applicability and provenance, and click
**Run the comparison**. The result shows force profiles, trajectory
divergence, environment conditions and verification. Choose
**Help › Tutorials › Environment Comparison…** for a guided walkthrough in
the app.

## Space-weather scenarios

Choose **Quiet**, **Moderate** or **Storm** for each stack to compare activity
conditions. Hover over the scenario selector to inspect its index values.
Weather-dependent drag models receive the scenario's F10.7, mean F10.7,
Ap and Kp indices at every sample. The exponential atmosphere uses the
scenario's density and scale-height factors. Each model uses one of these
mechanisms.

The **Verification** tab shows the space-weather indices saved for each
stack. New runs seal them in `comparison.json` using
[`env-comparison-1.1`]({{ site.baseurl }}/api/schemas/env-comparison-1.1/),
so replay uses the recorded conditions. Older 1.0 records still load and
replay and display **not recorded** in the space-weather column. A model
requiring weather inputs raises an error if its record omits them.

## Select and replay

From an installed checkout, inspect registered models at a chosen altitude
and epoch.

```bash
orbitopt env select --frame GCRS --altitude-km 400 --epoch-mjd2000 0 --indent 2
orbitopt env select --stack force-stack.json --indent 2
orbitopt env replay path/to/saved-comparison
```

The selection report discloses applicability, data provenance, measured cost
and validity limits. Add `--foundation` to include the Tudat/SPICE reference
third-body models when the backend and required data are installed.
The selection digest excludes measured runtime cost.

## Interfaces

| Task | Python reference |
|---|---|
| Samples, model metadata and validity contracts | [Environment API]({{ site.baseurl }}/api/python/orbitopt.environment/) |
| Register and compose models | [Registry]({{ site.baseurl }}/api/python/orbitopt.environment.registry/), [force stacks]({{ site.baseurl }}/api/python/orbitopt.environment.stack/) |
| Gravity and ephemerides | [Gravity]({{ site.baseurl }}/api/python/orbitopt.environment.gravity/), [third bodies]({{ site.baseurl }}/api/python/orbitopt.environment.third_body/) |
| Atmosphere and historical indices | [Atmosphere]({{ site.baseurl }}/api/python/orbitopt.environment.atmosphere/), [space weather]({{ site.baseurl }}/api/python/orbitopt.environment.space_weather/) |
| Scenario indices and comparison records | [Weather indices]({{ site.baseurl }}/api/python/orbitopt.environment.spaceweather/), [comparison API]({{ site.baseurl }}/api/python/orbitopt.viz.envcompare.compare/) |
| Radiation pressure and eclipses | [SRP]({{ site.baseurl }}/api/python/orbitopt.environment.srp/), [shadow geometry]({{ site.baseurl }}/api/python/orbitopt.environment.shadow/) |
| Model selection and error budgets | [Selection]({{ site.baseurl }}/api/python/orbitopt.environment.selection/), [error budget]({{ site.baseurl }}/api/python/orbitopt.environment.error_budget/) |

Model accuracy depends on the declared validity domain, data coverage and
reference backend. Review these disclosures with the comparison's verification
results when choosing a stack.

The per-component error budget (acceleration budgets and 7-day divergences
for six canonical regimes, re-qualified for R02-04) is published in
[E20-08 error budget]({{ site.baseurl }}/benchmarks/e20-08_error_budget.html)
from the sealed `benchmarks/results/e20-08/error-budget.json`.
