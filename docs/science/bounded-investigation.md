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
successful values so far). The step cap counts failed steps too and is
checked before the consecutive-failure cap.

## Deterministic baselines (E30-02)

`orbitopt.science.baselines` runs dull, deterministic policies over the same
approved plan, budget, stopping rules, candidate pools and evaluator, so a
guided investigation can be compared against doing something predictable
under identical bounds. Each pool entry is tried at most once per policy.
Policies: `pool_order` (listed order, stage by stage), `cheapest_first`,
`expensive_first`, and `round_robin` (one candidate per stage, cycling).
Every policy skips entries the remaining budget can no longer buy, so an
unaffordable head of its order does not end the run while cheaper entries
still fit; it stops on `budget_exhausted` only when nothing remaining fits.

`compare_with_baselines` reports, per policy, the incumbent, improvement
over the first successful evaluation, yield per unit of compute, evaluations,
failures, spend against the approved limit, and the stop reason. No policy
is dropped: a run that raises is recorded `failed` with its error, and a run
that finishes with no successful evaluation is recorded `inconclusive`.
`BaselineComparison` round-trips through JSON, digests by content, and
renders the same table as markdown.
