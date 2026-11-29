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
| [Design of experiments](design-of-experiments.md) | Sampling strategies, space-filling criteria, and the budget that pays for an initial design. |
| [Surrogate models](surrogates.md) | The metamodel registry: fit/predict with uncertainty, cross-validation and calibration against an independent test set. |
| [Physics-informed features](physics-features.md) | Engineered design coordinates and the physical constraints a model must not contradict, scored against the raw inputs on the same rows. |
| [Multi-fidelity optimisation](multi-fidelity.md) | Co-kriging across a fidelity ladder and cost-aware Bayesian optimisation, against single-fidelity BO at one shared budget. |
| [Uncertainty quantification](uncertainty.md) | Propagating input distributions through a case, splitting surrogate from parameter variance, measured coverage, cross-checked Sobol. |
| [Autonomous experiment selection](autonomous-experiment-selection.md) | The campaign that chooses the next experiment by gain, information and cost, stops on its own criteria, and records every decision. |
| [Expensive-evaluation ablation](expensive-evaluation-ablation.md) | The pre-registered six-arm ablation of the E15 question itself — and the cost gate that holds the LLM arm until its ceiling is confirmed. |

## Status

E15-01 delivered the contract and four starter cases (conduction, quadrature,
Poisson, an engineering metamodel), each with an independent reference that
re-registers from its own method. E15-02 added the initial designs a campaign
starts from: five samplers, two space-filling criteria, and an evaluation budget
that is reserved before a single point is drawn. E15-03 added the surrogate registry those cases
are taught to — Gaussian processes and penalised polynomials behind one
interface, scored on the same held-out rows. E15-04 added the physics-informed
features and the constraint checks that say whether a metamodel's predictions
contradict the case they were fitted on. E15-06 added the ladder case
(`e15.heat-1d-phase`, one problem on three meshes) and the budgeted loop that
spends a flop budget across its rungs, benchmarked against single-fidelity BO
at the same total cost. E15-07 added the uncertainty layer:
Monte Carlo and surrogate-accelerated propagation with the two variances kept
apart, intervals whose coverage is counted rather than assumed, and Sobol
rankings checked against a second design and a closed-form table. E15-08 added
the loop that runs them: an active-learning campaign that scores each candidate
and rung by gain, information and cost, stops on budget, convergence or
uncertainty, keeps a decision record for every experiment it buys, and is
benchmarked against a fixed design and pure BO at the same number of real
evaluations. E15-10 froze and ran the ablation of the question itself: six arms on one shared design at equal real-evaluation budgets, the LLM, multi-fidelity and physics-feature contributions tested separately under E14C-08 v4, the LLM arm held behind a user-confirmed cost ceiling with a measured reservation estimate beside it. The records it writes are already here.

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
four starter cases are standard library plus `jsonschema`. The surrogate registry in
`orbitopt.science.surrogates` and the feature layer in
`orbitopt.science.physics_features` need `numpy` and `scipy`
(`orbitopt[solvers]`) and are re-exported lazily from the package.
