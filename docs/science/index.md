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
| [Multi-fidelity orbital promotion](orbital-promotion.md) | Screening a J2-propagated orbital case at Kepler fidelity, promoting the best candidates to RK4+J2, under pinned per-stage budgets. |
| [Qualification on holdouts](qualification.md) | Preregistered accuracy and cost gates, out-of-domain rejection and published negative results for the promotion experiment. |
| [Uncertainty quantification](uncertainty.md) | Propagating input distributions through a case, splitting surrogate from parameter variance, measured coverage, cross-checked Sobol. |
| [Autonomous experiment selection](autonomous-experiment-selection.md) | The campaign that chooses the next experiment by gain, information and cost, stops on its own criteria, and records every decision. |
| [Bounded scientific investigation](bounded-investigation.md) | Composing qualified stages under a user-approved budget and preregistered stopping rules, with every selection and stop reason recorded. |
| [Expensive-evaluation ablation](expensive-evaluation-ablation.md) | The pre-registered six-arm ablation of the E15 question itself — and the cost gate that holds the LLM arm until its ceiling is confirmed. |
| [Experiment Artifact Standard](experiment-artifact-standard.md) | Strict RFC 8259 artifacts, `null` paired with a status, the serializer that enforces it, and the CI check. |

## Replay and benchmark results

Open **Optimize → Library → Science studies** from a repository checkout to
replay the four starter cases against the recorded surrogate benchmark. Follow the
[desktop walkthrough](../agent/studio.md#replay-a-science-case).

The [expensive-evaluation ablation](../benchmarks/e15_10_benchmark_ablation.md)
compares five measured methods on the three-mesh conduction case. The
LLM-assisted arm is recorded as `not_run`, so its effect on evaluation
cost remains unmeasured. Its follow-up, the
[acquisition ablation](../benchmarks/e15c_05_acquisition_ablation.md), traces
why the information-driven arms lost: the physics features improved prediction
and destroyed the ranking signal, and the early-stop rule was a second,
independent leak.

The [E15C generalization benchmark](../benchmarks/e15c_06_generalization.md)
compares leakage-audited feature sets on in-window, full-domain and shifted
samples. Its E15C-11 follow-up, the
[surrogate cost and generalization benchmark](../benchmarks/e15c_11_surrogate_cost_generalization.md),
bills the full end-to-end cost (simulation, surrogate fitting, acquisition) on a
closed-form-free non-linear panel and keeps the comparison leakage-gated.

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
