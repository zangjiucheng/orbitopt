# Scientific experimentation

`orbitopt.science` puts simulation models under a contract before anything
experiments with them: declared inputs and outputs with units, an ordered
fidelity ladder, the expected cost of one evaluation, and an independent
reference solution. Every evaluation becomes a provenance record in the
[experiment store](../agent/experiments.md), so a campaign can ask not only
"what solved best" but "what did each evaluation cost" — the question E15 is
about: does LLM guidance earn its keep when evaluations are expensive?

| Page | |
|---|---|
| [Experiment contract](experiment-contract.md) | The model and record schemas, units, fidelity, cost and reference checks. |
| [Surrogate models](surrogates.md) | The metamodel registry: fit/predict with uncertainty, cross-validation and calibration against an independent test set. |
| [Multi-fidelity optimisation](multi-fidelity.md) | Co-kriging across a fidelity ladder and cost-aware Bayesian optimisation, against single-fidelity BO at one shared budget. |

## Status

E15-01 delivered the contract and four starter cases (conduction, quadrature,
Poisson, an engineering metamodel), each with an independent reference that
re-registers from its own method. E15-03 added the surrogate registry those cases
are taught to — Gaussian processes and penalised polynomials behind one
interface, scored on the same held-out rows. E15-06 added the ladder case
(`e15.heat-1d-phase`, one problem on three meshes) and the budgeted loop that
spends a flop budget across its rungs, benchmarked against single-fidelity BO
at the same total cost. The campaign machinery that spends
the cost budget lives in later E15 tasks; the records it will read are already
here.

## From Python

```python
import orbitopt.science as sci
from orbitopt.agent.experiments import ArtifactStore

store = ArtifactStore("runs")
heat = sci.case("e15.heat-1d-steady")
run = sci.run_experiment(heat, store)             # canonical inputs, lowest fidelity
run.cost.wall_time_s                              # measured, not estimated
run.reference_check.passed                        # checked against the closed form
```

`orbitopt.science` needs only the base install: the contracts, records and the
four starter cases are standard library plus `jsonschema`. The surrogate
registry in `orbitopt.science.surrogates` needs `numpy` and `scipy`
(`orbitopt[solvers]`) and is re-exported lazily from the package.
