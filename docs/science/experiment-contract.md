# Experiment contract

A *simulation model contract* says everything an experimenter needs before
spending an evaluation, and a *run record* says everything needed afterwards.
Use the [model schema]({{ site.baseurl }}/api/schemas/scientific-model-1.0/)
and [run schema]({{ site.baseurl }}/api/schemas/scientific-run-1.0/) for the
JSON fields. In Python, `parse_model` and `SimulationRun.from_dict` validate
input dictionaries and return `SimulationModel` and `SimulationRun` records.

## The model contract

| Field | Meaning |
|---|---|
| `model_id`, `title`, `description` | What the model is; ids match `^e15\.[a-z0-9][a-z0-9.-]*$`. |
| `fidelities` | The fidelity ladder, ordered low to high. An evaluation names one level; a level the contract does not declare is a `FidelityMismatchError`, never a silent fallback. |
| `reference_fidelity` | The fidelity the reference answer was produced at — outside the ladder is normal (`"analytical"`). |
| `checkable` | The ladder levels allowed to be checked against the reference. A model may run at a fidelity whose result the reference cannot speak to. |
| `inputs`, `outputs` | Fields with `unit` (the optimization IR's unit grammar), `kind` (`continuous` / `integer`) and SI-scaled domain bounds. |
| `cost` | `CostEstimate`: expected wall-clock seconds and a `ComputeMeasure` per evaluation. |
| `reference` | Canonical `inputs`, expected `values`, a `Tolerance` and a `reproduce` note that says how a stranger recomputes the reference without importing this package. |

`contract.digest` is the [canonical digest](../optimization/ir.md) of the
contract, and every record stores it — a record can always be traced back to
the exact contract version it was made against.

### Units

A given value may carry any unit that parses to the field's dimensions: a
field declared in `m` accepts `{"value": 1000, "unit": "mm"}` and the record
stores both what was given and the SI value. A value whose dimensions the
field does not accept (`K` into `L: m`) raises `UnitMismatchError` before the
model is evaluated — there is no silent coercion and no dimensionless fallback.

### Fidelity

The ladder only orders; it never converts. `run_experiment` evaluates at
exactly the named level, defaulting to the lowest. Checking against the
reference additionally requires the level to be in `checkable`, so
`"analytical"`-as-run can never "verify" itself:

```python
sci.run_experiment(poisson, store, fidelity="analytical")   # FidelityMismatchError
```

### Cost is a first-class field

Every record measures `wall_time_s` around the single evaluation with
`time.perf_counter`, and the evaluator must report what it spent as a
dimensionless `ComputeMeasure` (`flop_estimate`, `function_evaluations`,
`iterations` or `grid_points`). The contract's `CostEstimate` is the promise
made before spending; records let a campaign compare promise and truth per
evaluation — the raw material for testing whether LLM-guided search pays off
when evaluations are expensive.

## The run record

A record is one evaluation: model id and contract digest, fidelity, seed, the
inputs as given plus their SI values, the outputs in their declared units, the
measured `cost`, provenance (orbitopt/python/platform/UTC timestamp) and a
`reference_check` or `null`. `run_experiment` stores it through the E14
`ArtifactStore`, so the run id is the digest of the record's bytes and a
tampered record fails its read-back.

The reference check compares the record's outputs with the contract's
reference values, but only when the inputs still are the reference's canonical
ones (`ReferenceDisagreementError` otherwise — the reference answers exactly
one question). Agreement per output is

```
|model − reference| ≤ absolute + relative · max(|reference|, 1)
```

A failing tolerance is not an exception: it is recorded as `passed=False`. The
check exists to make the record honest, not to make the run fail.

## Reproducing a reference

Every registered case carries `compute_reference()`, a callable that
recomputes its `ReferenceSolution` from the method stated in its `reproduce`
note. `case.verify_reference()` reruns it and compares against the contract's
stored reference by canonical digest: a registered case can never carry a
reference its own method disagrees with. All four starter cases are standard
library and pure arithmetic; their references are closed-form (cubic conduction
solution, antiderivative of sin, manufactured sinusoid, vis-viva), so
independent reproduction needs no orbitopt at all.

## Starter cases

| Model id | Model | Reference | Reference fidelity check |
|---|---|---|---|
| `e15.heat-1d-steady` | 65-node FDM of `k T'' + q = 0` | Closed-form cubic | exact at nodes, tight tolerance |
| `e15.quadrature-sine` | Composite trapezoid / Simpson on `[a, b]` | `cos a − cos b` | tolerance sized to the trapezoid error |
| `e15.poisson-unit-square` | Five-point Laplacian, direct DST, n = 31 | `u = sin(πx) sin(πy)`, u_center = 1 | tolerance carries the O(h²) error |
| `e15.surrogate-hohmann-dv` | Degree-5 metamodel of Hohmann Δv | Exact vis-viva, 3.8926 km/s | records the surrogate's real fit error |
| `e15.fin-radiative` | Conservative FVM of a convective–radiative fin, n = 120 / 480 | Shooting DOP853 on the same ODE boundary problem, tip 0.22661, base flux 3.85385 | tolerance sized to the coarse-grid discretisation error |

`e15.fin-radiative` was added by E15C-06 as the suite's first case **without** a
closed-form answer — the point of its reference check is precisely that the only
independent verification available is a different discretisation of the same
boundary-value problem, not a formula.
