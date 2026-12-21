# Bounded scientific investigation

E15 selects experiments one campaign at a time and E28 qualifies fidelity
stages on holdouts. `orbitopt.science.investigation` (E30-01) composes
qualified stages into one investigation whose spending a user approved in
advance and whose stopping rules were written before the first evaluation.
It is pure accounting and selection: stages propose candidates and evaluate
them, the composer decides what is bought and records why.

| Object | Role |
|---|---|
| `EvaluationBudget` | User-approved spend: one compute kind and limit, a maximum evaluation count, an optional wall-clock cap. Candidates whose estimated cost does not fit are not bought; actual costs that overshoot are refused. |
| `PreregisteredStoppingRules` | A frozen set of stop rules (convergence, uncertainty below threshold, target reached, max steps, max consecutive failures). Editing the rules after approval stales the approval. |
| `InvestigationPlan` / `approve_investigation` | Objective, budget, rules and stage order, approved by a named approver. Approval binds the plan digest; any later edit to the plan is refused. |
| `InvestigationStage` / `CallableStage` | A qualified stage: `propose(state)` and `evaluate(candidate)`. Unqualified stages are refused before any evaluation. |
| `run_investigation` | Buys the highest-scoring affordable candidate each step, books its actual cost, stops for the first preregistered reason in fixed precedence (hard budget caps, then target, uncertainty, convergence, step cap, failures). |
| `InvestigationRecord` | Approval, frozen plan digests, every selection — failures included — and the `StopRecord` with the measurements that tripped it. Round-trips through JSON. |

Stop precedence is fixed so two rules firing on one step have one answer.
Convergence counts successful evaluations whose incumbent improvement does
not exceed `tolerance * scale` (the rule's scale, else the spread of
successful values so far).
