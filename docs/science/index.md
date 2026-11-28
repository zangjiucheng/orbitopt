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

## Status

E15-01 delivered the contract and four starter cases (conduction, quadrature,
Poisson, an engineering metamodel), each with an independent reference that
re-registers from its own method. The campaign machinery that spends the cost
budget lives in later E15 tasks; the records it will read are already here.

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
four starter cases are standard library plus `jsonschema`.
