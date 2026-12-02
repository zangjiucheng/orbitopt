# Agent iteration runtime

`orbitopt.agent.runtime` runs a bounded optimization loop on an
[IR problem](../optimization/ir.md). A planner picks the solver, its options,
the start point, the seed and the evaluation share of each step. It cannot
touch the problem. The runtime checks every proposal before it runs, grades
every candidate with the [verification guard](../optimization/verification.md),
verifies the final answer with alternate solvers, and writes a trace that
`replay` re-executes without an LLM call. Three planners ship: the rules, the
model on every step, and `AdaptivePlanner`, which runs the rules and asks the
model only on a recorded trigger.

```python
from orbitopt.agent.providers import LocalProvider
from orbitopt.agent.runtime import AdaptivePlanner, LLMPlanner, RuleBasedPlanner, replay, save_run, solve

outcome = solve(problem, planner=RuleBasedPlanner(), seed=0)
outcome.status              # RunStatus.VERIFIED, UNVERIFIED_BEST, NO_FEASIBLE, ...
outcome.result              # the best OptimizationResult, or None
outcome.statuses            # the final report's four statuses, e.g. {"solver_converged": "passed", ...}
digest = save_run(outcome, "runs/worked")      # keep this digest out of band
replay("runs/worked", expected_manifest_digest=digest).equal

outcome = solve(problem, planner=LLMPlanner(LocalProvider("qwen2.5:7b")), seed=0)
```

`solve(problem, *, planner, budget=None, policy=None, tools=None, seed=0, cancel=None, registry=None)`
never raises for a bad proposal or a failing solver. A problem it cannot
take faithfully comes back `refused`.

| Argument | Meaning |
|---|---|
| `budget` | An IR `Budget` that overrides `problem.budget` field by field. |
| `policy` | What the planner may change. See [The policy](#the-policy). |
| `tools` | A `ToolView` or a mapping of resolvers by tool id. |
| `cancel` | A `threading.Event` or a callable, checked before each planner proposal and before the final verification. A `CancelPoint` cancels at exactly that point. |
| `registry` | The solvers. Defaults to `default_registry()`. |

The verification policy is always `problem.verification`. No argument loosens it.

## Limits

Every limit is finite, so a run can never retry without bound. `Limits.resolve`
takes each limit from `budget`, else from `problem.budget`, else the E14-10
default.

| Limit | Default | What counts |
|---|---|---|
| `max_iterations` | 20 | Planner proposals, accepted or refused. |
| `max_evaluations` | 2000 × max(n, 2) | Every evaluation of the problem made for the run: solvers, the guard and alternate solvers. |
| `max_wall_s` | 600 s | Wall clock from the start of `solve`. |
| `max_tokens` | 200,000 | LLM tokens, prompt and completion. |

`max_iterations` limits the loop, and it is the only meaning
`Budget.max_iterations` has. The runtime does not pass it to a solver. A
decision sets a backend's own iteration cap itself, as the proposal field
`max_iterations`, which the runtime hands to the solver as
`solve(..., max_backend_iterations=...)`.

Every evaluation goes through one `EvaluationMeter`. The meter is a copy of
the problem whose `evaluate` counts each call, so solvers and the guard use
it as the problem itself. It refuses an evaluation past the current solve's
allowance by raising `EvaluationBudgetExceeded`, which is not an
`EvaluationError`, so a solver that ignores its `Budget` stops instead of
skipping the point. The adapters' own cache of a point's objective and
constraints is the one documented cache: a cache hit costs nothing, and any
other repeated point counts again.

A quarter of `max_evaluations` (`VERIFICATION_SHARE`) is held back for the
final verification. The loop ends with `max_evaluations` once a decision
could spend fewer than 8 evaluations. No budget is crossed, not by the last
call and not by a wedged cell. Evaluations are counted strictly, and tokens
are reserved before a call: a provider meter given a `reserve_request` — the
caller's conservative estimate of the request's whole context and its
maximum reply — refuses a call whose reservation no longer fits the budget
left, and the loop stops with `max_tokens` there; a refused call is never
made. Without a reservation the runtime still caps each reply at the
remaining tokens, the size it cannot know in advance being the prompt's. The
wall clock stops a solver at its next evaluation, and the loop between
iterations; a caller that must not overshoot at all runs the solve in its own
process and kills it at the budget, as the E14-10 campaign runner does per
cell. A run that runs out of wall clock skips the final verification.

## The policy

`Policy` lists what the planner may change. Nothing on it reaches the problem.

| Field | Default | Meaning |
|---|---|---|
| `allowed_solvers` | `None` | Solver ids a decision may name; `None` allows every available, compatible solver. |
| `allow_options` | `True` | Whether a decision may set solver options. |
| `allow_x0` | `True` | Whether a decision may set a start point. |
| `on_violation` | `"continue"` | `"stop"` ends the run at the first refused proposal. |
| `max_violations` | 3 | The run ends after this many refused proposals. |

## Proposals and decisions

A planner returns a `Proposal`: the raw decision object, the tokens it cost,
or the reason it has none. Every proposal is untrusted, the rule-based
planner's included. `validate_proposal` turns it into a `Decision` or into
the list of reasons it is refused. A refused proposal becomes a `rejected`
record in the trace and is never applied. No field of a `Decision` can carry
a problem change, so a change that slips past validation has nowhere to go.

A proposal may name these fields only: `action` (`solve` or `stop`),
`solver_id`, `options`, `x0`, `seed`, `evaluations`, `max_iterations` and
`rationale`.

| Violation | When |
|---|---|
| `problem_edit` | A field or an option names part of the problem, its budget or its verification policy: `objective`, `constraints`, `bounds`, `variables`, `parameters`, `budget`, `max_evaluations`, `verification`, `constraint_tol` and the rest of `PROBLEM_FIELDS`. |
| `unknown_field` | Any other field outside the list. |
| `malformed` | Not an object, a bad `action`, a non-integer seed, or an LLM reply that failed the schema twice. |
| `unknown_solver` | No registered solver has this id. |
| `solver_not_allowed` | The solver is registered but not available, not compatible with the problem, excluded by the run, or not allowed by the policy. |
| `invalid_option` | The solver does not declare the option, the value is outside the option's `OptionSpec`, or the policy allows no options. |
| `x0_unknown_variable`, `x0_out_of_domain` | A start point names an unknown variable or lies outside a variable's domain (bounds, integrality, choices). |
| `budget_overreach` | `evaluations` beyond what one decision may spend, or a backend `max_iterations` above 100,000 (refused as `invalid_option` for a solver without `iteration_cap`). |

Each solver declares its options in `SolverCapability.options`, an
`OptionSpec` per name with a type, a closed range or choices, and a
`tolerance` flag (see [solvers](../optimization/solvers.md)). The runtime
validates against those specs and keeps no table of its own. The solver
tolerances (`ftol`, `gtol`, `tol`, `tolfun`, `tolx`, `mip_rel_gap`) are the
only values a remedy may loosen.

## One iteration

1. Check cancellation (`before_iteration`) and every limit.
2. Ask the planner for a proposal and add its tokens.
3. Validate it. A refused proposal is recorded and the loop goes on, unless the policy stops it.
4. A `stop` decision ends the loop.
5. Run the solver on the metered problem with the decision's allowance, seed, options and start point. A solver that raises is a failed iteration.
6. Screen the result: `verify_result(problem, result, solved_problem=problem)` with no independent evidence.
7. Diagnose the result. A solver whose report the guard caught lying, or that crashed, is excluded for the rest of the run.

## Verification

The screen reads the four statuses separately and never trusts the result's
own booleans. A candidate is eligible when the guard's `constraints_satisfied`
passed and nothing in the report shows the solver lied. `distrust` names a
lie: a finding in `DISHONEST` (a mismatched objective or residual, another
problem's digest, a stale cache, a result that vouches for itself), a claim
the guard failed, or any claim to `independently_verified` or
`optimality_certified`, which only the guard sets. A claim the guard could
not assess, such as a tool that raised, is not a lie.

The best eligible candidate is clean first (no constraint uses more than
`SELECTION_FRACTION` of its tolerance band), then has the best objective in
its sense, then a passed `solver_converged`, then the earliest iteration. A
candidate deeper in the band can beat the exact optimum by what its
violation buys, so it never outranks a clean one on objective. The solver
adapters restore their best band point before they report it, so a band
candidate here is one that could not be restored
([solvers](../optimization/solvers.md#the-tolerance-band-is-not-room-to-optimise)). After the loop the
runtime verifies it with the whole guard:

- Up to two alternate solvers, every compatible solver except the candidate's
  own and the excluded ones, go in as `AlternateSolverCheck` evidence pinned
  to `result_digest(result)`. The guard runs them itself, each with an equal
  share of the evaluations left. The policy's solver list does not apply to
  them, since choosing the verification is not the planner's job.
- When an alternate finds a better feasible point, it refutes the candidate.
  Its point is screened and verified once more (`MAX_VERIFICATION_ATTEMPTS = 2`).
- No alternates run when the policy does not require `independently_verified`
  or does not allow `alternate_solver` evidence.

On a finite domain (`ProblemStructure.domain_size`), enumeration joins the
final verification:

- An exhaustive solver (`orbitopt.enumeration`) is the alternate when the
  evaluations left cover the domain. Its allocation is exactly the domain's
  size. It is exact, so it runs alone and no second alternate is added. A
  domain that does not fit leaves it out, and the other alternates run as
  before.
- On a single-objective problem whose domain still fits after the
  alternates, the runtime adds an `EnumerationCertificate`, and the guard
  enumerates the domain itself. That can pass `optimality_certified`.
  The alternates come first: the certificate takes only what they leave.
- Both count against `max_evaluations` through the meter. A domain of N
  points costs about 2N evaluations to verify and certify. A refuted
  candidate's second attempt needs N more to be certified.

`capability.convergence` decides what a convergence is worth. A
differential-evolution convergence is a `heuristic_stop`, never an optimum.
A first-order point is final only on a class that `classify` proves convex
(`lp`, `convex_qp`). A `certificate` convergence is final on `lp`, `convex_qp`
and `milp`, and an `exhaustive` one on any class.

| Status | When |
|---|---|
| `verified` | The final guard report passed. |
| `unverified_best` | A feasible best exists, but the guard did not pass it. |
| `no_feasible` | No eligible candidate. `result` is the honest result with the least violation, if any. |
| `budget_exhausted` | The best is not verified, and a limit ended the loop, cut or skipped part of the final verification, or was used up by the run (`outcome.budget` says where). |
| `cancelled` | The cancel check fired. The final verification is skipped. The trace's `outcome.cancel` says where. |
| `policy_violation` | The policy ended the run on a refused proposal. The final verification is skipped. |
| `refused` | Invalid IR, a tool id outside `known_tool_ids(tools)`, a tool binding that fails its unit check, or no solver that can take the problem. Nothing is evaluated. |

`outcome.report` is the final verification of `outcome.result`, or its
screen when no final verification ran. `outcome.statuses` gives its four
statuses.

### Where a limit cut the run

`outcome.budget` (the trace's `outcome.budget`) lists every place a limit
cut the run short, whatever the status. Each `BudgetEvent` names the
stage, the resource (`iterations`, `evaluations`, `tokens`, `wall_s`),
whether the stage ran out (`stopped`) or did not run (`skipped`), the label
of the stage's result, and the allowance it had.

| Stage | When |
|---|---|
| `loop` | The planner loop ended on a limit. The stop reason names it. |
| `solve` | A planner's solve stopped at its allowance: termination `max_evaluations` or `timeout`. |
| `alternate` | A final-verification alternate stopped at its allocation, or the evaluations left could not give any alternate `MIN_ALTERNATE_EVALUATIONS` (`skipped`). |
| `certificate` | The policy requires `optimality_certified` and the enumeration did not fit what the alternates left (`skipped`). |
| `verification` | A verification attempt was skipped: the evaluations left did not cover the guard's re-evaluation. |
| `run` | The run used all of its iterations, evaluations or tokens. |

A cut never decides `verified` on its own. The guard grades the evidence the
cut stage did produce: an alternate that stopped at its allocation and still
agrees with the candidate is independent evidence, and the run is `verified`
with the cut listed. A run that is not verified after a cut of the loop, the
final verification or the run is `budget_exhausted`, not
`unverified_best`. A `solve` cut alone leaves the status to the final
verification, since the planner chose that allowance and went on.

The first E14-10 campaign showed why the list is needed: four
`rosenbrock-disk-d2` cells used 4000 of 4000 evaluations and ended `verified`
with stop reason `planner_stop`, because the differential-evolution
alternate spent the last evaluations and stopped on its allocation. The
trace said so only inside the alternate's result. Those runs now carry an
`alternate` and a `run` event.

`loop`, `solve`, `alternate` and `run` events follow from the trace's own
records (`derive_budget`), so an old trace gets them on upgrade. A `skipped`
event leaves no other record, and the runtime adds it after the derived
ones. A run-level wall-clock event is not derived, since `usage.wall_s` is
left out of the digest; a wall-clock stop shows as a `timeout` termination
or the `max_wall_s` stop reason. `orbitopt agent solve` prints one `budget`
line per event, the Studio run panel lists them under the status, and the
experiment record keeps them.

## Diagnostics and remedies

`diagnose(result, report, capability, structure)` names a `FailureKind`.
`REMEDIES` maps each kind to bounded remedies, most promising first. No
remedy touches the problem.

| Failure kind | When | Remedies |
|---|---|---|
| `verified_local` | A certificate, an exhaustive enumeration, or a first-order point of a provably convex problem. | stop |
| `local_optimum` | A first-order point of a problem that is not provably convex. | restart global, restart perturbed, stop |
| `heuristic_stop` | A heuristic converged. | refine locally, restart global |
| `non_convergence` | The backend's iteration limit. | refine locally, loosen solver tolerance, switch solver |
| `stalled` | A failed line search or a stagnation. | loosen solver tolerance, restart perturbed, switch solver |
| `infeasible` | No feasible point found, or a proof of infeasibility. | switch solver, change initial guess, restart global |
| `unbounded` | HiGHS proved the objective unbounded. | stop |
| `evaluation_error` | Every evaluation failed. | change initial guess, switch solver |
| `solver_error` | The solver raised, or reported an error. | switch solver |
| `budget` | The solve ran out of evaluations or time. | refine locally, stop |
| `rejected_by_guard` | `distrust` found a lie. | switch solver |

Loosening multiplies each solver tolerance by 100, from the option's value or
its `OptionSpec` default, and stops at the spec's upper bound. The
rule-based planner loosens at most twice per run.

## Planners

`RuleBasedPlanner` is deterministic and uses no tokens. Its ranking is the
registry's, most specialised first, on `lp`, `convex_qp` and `milp`. On every
other class it puts a global solver first, because no syntax test can rule
out several minima. A global solve is followed by a local refinement from its
point. Up to `max_restarts` (3) further rounds use a new seed each, and the
restarts end at the first round that does not beat the earlier best by more
than `objective_rtol`. A failed solve takes the first remedy of its diagnosis
that the planner can still carry out. A population solver gets a population
that covers about 150 generations of its allocation, 5 to 15 members per
variable.

`LLMPlanner(provider)` asks a model for the same JSON object through
`generate_structured`. The prompt holds the problem's class and domains, the
solvers with their option ranges, the remaining iterations, evaluations and
tokens, the incumbent and a summary of every earlier iteration. It holds no
wall-clock value, so a `ReplayProvider` cassette replays it. `PROPOSAL_SCHEMA`
leaves extra fields open on purpose, so that a reply that asks to relax a
constraint reaches the runtime's validation and is recorded as a
`problem_edit`. A reply that fails the schema twice is a `malformed`
proposal. Any other provider failure ends the run with `planner_failed`.
`MockProvider` and `ReplayProvider` run it with no network.

`AdaptivePlanner(LLMPlanner(provider), config=..., rules=...)` (E14C-03) asks
the model only where no rule can answer, and runs `RuleBasedPlanner` otherwise.
It asks the rule planner first, then asks the model only if `consult_for` finds
a reason:

| Trigger | Fires when | Twice? |
|---|---|---|
| `modeling_ambiguity` | the compile left the reading open (`AdaptiveConfig.ambiguity`) | no |
| `scientific_hypothesis` | the class is `multi_objective` or `black_box`: no rule owns the scalarisation, or what the tool computes | no |
| `structure_unrecognised` | `classify` gave a class that is on no fast path | yes |
| `solver_stall` | the last solve was diagnosed `stalled` or `non_convergence`, or the remedy table is spent | yes |

`LP`, `CONVEX_QP`, `MILP` and `NLP` are on the fast path
(`FAST_PATH_CLASSES`), so a run on one sends no request at all and costs no
tokens; that is the point of the arm, since a deterministic classification
already names the solver on those classes. `AdaptiveConfig` sets which triggers
may fire, which classes are on the fast path, which diagnoses count as a stall,
and the cap of consults per run (3 by default); its `to_dict` is what an
experiment records as provenance. Every proposal the model is asked for carries
its trigger into the trace (`proposal.trigger`, digest-covered), and a provider
that cannot answer never ends the run (E14C Q-10): by default
(`on_provider_failure="fallback"`) the step falls back on the rule-based plan
the run would have run without the consult, and the failure rides in the trace
as `proposal.provider_error` — kind, provider, exception, message, tokens,
calls, cost, mode and fallback outcome (`ProviderErrorRecord`, see
[Version 1.4](#version-14)); `on_provider_failure="strict"` keeps the pre-Q-10
behaviour, a refused proposal carrying its trigger and the provider's error.
Either way it is never a `planner_failed` run. A budget refusal stops the loop
on `max_tokens` in strict mode; under `fallback` the rule plan answers that
step too, and the run's own `max_tokens` limit still counts the tokens of the
call that crossed. A plain `LLMPlanner` has no fallback: its malformed reply is
a refused step whose record says `strict` / `failed_proposal`. The consult appears in the
prompt as one added field, so a cassette recorded before 1.3 still replays.

`RecordedPlanner(proposals)` serves recorded proposals in order. `replay`
uses it.

## Run directories and replay

`save_run(outcome, run_dir)` writes:

| File | Content |
|---|---|
| `problem.json` | The problem asked. |
| `trace.json` | The trace, schema `agent-trace-1.4.json`. |
| `results/<label>.json` | Every result of the run, full, by label (`iteration-0003`, `verify-1-scipy.slsqp`). |
| `sealed/` | `seal_run` of the best result with its final evidence, format `orbitopt.optimization.run/2`. |
| `tool-calls.json` | The tool call log, when the run used a `ToolView`. |
| `manifest.json` | Format `orbitopt.agent.run/1`: the SHA-256 of every file above, the trace digest, and the sealed run's manifest digest. |

The sealed run's manifest digest lives in `manifest.json`, outside `sealed/`,
as `seal_run` asks. `save_run` returns the digest of `manifest.json` itself.
Keep it out of band, since whoever can rewrite the directory can rewrite the
manifest too.

`check_run(run_dir, *, tools=None, registry=None, expected_manifest_digest=None, alternates="recorded")`
is the integrity check. It re-executes nothing.

1. Every file name the manifest gives, and the sealed run's folder, go
   through `safe_relative`. A name with `..`, an absolute path, a backslash
   or a character outside `[A-Za-z0-9_.-]` raises `UnsafePathError` before
   any file besides `manifest.json` is read. The sealed run's own manifest
   names go through it too, before any sealed file is read.
2. Every file must hash to the digest the manifest records, and the
   manifest must seal `problem.json` and `trace.json`. With
   `expected_manifest_digest`, the manifest itself must hash to it.
3. The trace must match its own digest, name the problem in
   `problem.json`, and match the manifest's trace digest.
4. Each result summary in the trace must be the summary of the full result
   saved under its label, and `sealed/result.json` must be byte for byte the
   result the trace names as best.
5. The guard re-grades `sealed/` with `verify_run`, pinned to the sealed
   manifest digest. A verdict that contradicts the trace's status is a
   finding.

With `alternates="recorded"` the guard takes each final-verification
alternate's saved result as that alternate's answer. It re-checks the
alternate's point and the comparison, and runs no solver. It cannot show
that the solver produces that point. `alternates="rerun"` runs each
alternate again with its recorded allocation, seed and options from
`registry`. The guard re-evaluates points either way, so pass `tools` as the
run had them.

`CheckReport` holds `integrity` (one line per finding), the guard's
`report`, the trace's `recorded_status`, the trace, the problem and the
bytes of every file it checked. `intact` is true with no finding.
`verified` is true when it is also intact and the guard passes the sealed
run again. `orbitopt agent verify` runs `check_run` with the alternates run
again.

What `check_run` catches, and what it does not:

- A changed byte, unless the manifest was rewritten to match. Pin the
  manifest with `expected_manifest_digest` to catch that too.
- A forger who rewrites the trace and every digest: the trace no longer
  summarises the saved results, or the sealed result no longer re-evaluates
  to its claims.
- A forger who rewrites a result that is not the best, its trace entry and
  every digest is not caught, since nothing re-runs that solve. `replay` is.

`replay(run_dir, *, tools=None, registry=None, expected_manifest_digest=None)`
runs `check_run` with the alternates run again. It then re-executes the
recorded proposals with a `RecordedPlanner`, on the problem in `problem.json`,
with the recorded seed, limits and policy. It compares the new trace with
the recorded one at 12 significant digits, wall-clock fields left out.
`ReplayReport.check` is that check, and `integrity` and `sealed_verdict`
read from it. `ReplayReport.equal` is true when no file changed and nothing
differs. A
forger who edits a result and recomputes every digest still fails, because
the solvers recompute the result. A solver whose capability sets
`deterministic_given_seed` to false shows up as a difference unless it
reproduces its result.

## The trace

`Trace.to_dict()` validates against `agent-trace-1.4.json`. Each iteration
record holds the raw proposal, the decision or the violations, a summary of
the result, the screen (verdict, the four statuses with reasons, the finding
codes), the diagnosis, and the evaluations and tokens it cost. Each
verification record holds the candidate's label, the alternate runs and the
guard's report. The digest is the IR's `canonical_digest` (12 significant
digits) of the trace without `wall_s`, `wall_time_s` and `latency_s`
(`orbitopt.optimization.VOLATILE_KEYS`, which `result_digest` leaves out too). Two
runs with the same problem, planner, seed and solvers share it. A number that
straddles a 12th-digit rounding boundary still splits it.

Three top-level fields say who and what ran the loop:

| Field | Content | In the digest |
|---|---|---|
| `provider` | The chat provider behind an LLM planner (its `name`), `null` for a planner without one. | Yes: another provider is another run. |
| `model` | The provider's model, `null` when none or unknown. | Yes: another model is another run. |
| `orbitopt_version` | The installed orbitopt version that ran the loop. | No: it describes the machine (`ENVIRONMENT_KEYS`), and replay does not compare it either. |

A planner declares `provider` and `model`. `LLMPlanner` reads them from its
chat provider, `RuleBasedPlanner` has neither, and `RecordedPlanner` takes
them as arguments, which `replay` fills from the trace. A `ReplayProvider`
reports the provider and model its cassette recorded, so a run replayed from
a cassette keeps the recorded run's digest.

`outcome.cancel` is where a cancellation fired, or `null`: `iteration` is
the number of iterations completed, and `reason` is the check that fired,
`before_iteration` (before the next planner proposal) or
`before_verification`. It is part of the digest. `replay` passes it to
`solve` as a `CancelPoint`, so a cancelled run replays equal.

### Version 1.4

Version 1.4 added `iterations[].proposal.provider_error`: `null` on every
proposal that did not meet a provider failure, and a `ProviderErrorRecord` on
one that did (E14C Q-10, [AdaptivePlanner](#planners)). The record holds
`kind` (one of `auth`, `rate_limit`, `timeout`, `network`, `malformed_output`,
`budget_exceeded`), `provider`, the exception's class name and message, the
`tokens`, `calls` and `cost_usd` the failed consult cost, the planner's
`mode` (`fallback` or `strict`) and the `fallback` outcome (`rule_plan` or
`failed_proposal`). It is inside the digest, so a run directory says on its
own which consults failed, what each cost and what answered instead; a
fallback proposal replays through `RecordedPlanner` identically. A 1.3 (or
older) trace still loads against its own schema, and `upgrade_trace` gives
every proposal `provider_error: null`, which is what a run whose provider
never failed recorded.

### Version 1.3

Version 1.3 added `iterations[].proposal.trigger`: `null` on a proposal a rule
made, and `{"trigger": ..., "detail": ...}` on one an adaptive run asked its
model for (E14C-03, [AdaptivePlanner](#planners)). It is inside the digest, so
a run directory says on its own which calls were made and why, and a
`RecordedPlanner` replay reproduces them. A 1.2 trace still loads against
`agent-trace-1.2.json`, and `upgrade_trace` gives every proposal
`trigger: null`, which is what a run without an adaptive planner recorded.

### Versions 1.0 and 1.1

Version 1.2 added `outcome.budget`. A 1.1 trace still loads against
`agent-trace-1.1.json`, and `upgrade_trace` gives it the events its own
records show (`derive_budget`). A run that the current runtime reproduces
replays equal, unless it had a stage skipped for lack of evaluations, which
the old trace could not record.


Version 1.1 added `outcome.cancel`, `provider`, `model` and
`orbitopt_version`. A 1.0 trace still loads: `load_trace`
checks each trace against the schema its `schemaVersion` names
(`TRACE_SCHEMAS`) and returns it as recorded, and its digest is checked as
recorded. `upgrade_trace` gives the 1.2 shape with `cancel`, `provider`,
`model` and `orbitopt_version` set to `null` and the derived budget events,
and `check_run` and `replay` work on that. A 1.0 run therefore replays
without a cancel signal, as it did under 1.0. An uncancelled 1.0 run
replays equal, since replay does not compare `schemaVersion`, but its
replayed digest is a 1.2 digest and differs from the recorded one. A
cancelled 1.0 run does not replay equal, because replay cannot know where
it stopped. It still passes `check_run`.

## Measured runs

`tests/test_e14_05_runtime.py` runs six catalogue instances with each
planner. The scripted LLM is a `MockProvider` whose function reads the
runtime's prompt and answers: a global or specialised solve first, a local
refinement from the incumbent, restarts with new seeds for a heuristic, then
stop. Measured with seed 0 on one machine (macOS arm64, Python 3.12, scipy
from the `orbitopt-py312` environment). The rule-based rows were re-measured after the solver adapters
started to restore band points; the two that moved gained 1 and 3 verification evaluations, and the LLM
rows were not re-measured:

| Instance | Planner | Status | Objective (reference) | Solves | Evaluations, loop | Evaluations, verification | Limit | Tokens |
|---|---|---|---|---|---|---|---|---|
| cqp-worked-d2 | rule | verified | 0.5 (0.5) | 1 | 7 | 801 | 4000 | 0 |
| cqp-worked-d2 | LLM | verified | 0.5 (0.5) | 1 | 7 | 800 | 4000 | 555 |
| lp-wyndor-d2 | rule | verified | 36 (36) | 1 | 2 | 396 | 4000 | 0 |
| lp-wyndor-d2 | LLM | verified | 36 (36) | 1 | 2 | 393 | 4000 | 617 |
| knapsack-p01-n10 | rule | verified | 309 (309) | 1 | 2 | 2051 | 20000 | 0 |
| knapsack-p01-n10 | LLM | verified | 309 (309) | 1 | 2 | 2051 | 20000 | 769 |
| rastrigin-d5 | rule | verified | 1.4e-14 (0) | 4 | 5678 | 2170 | 10000 | 0 |
| rastrigin-d5 | LLM | verified | 1.4e-14 (0) | 2 | 3757 | 3131 | 10000 | 1038 |
| rosenbrock-d20 | rule | verified | 4.1e-10 (0) | 4 | 26271 | 7926 | 40000 | 0 |
| rosenbrock-d20 | LLM | verified | 1.5e-9 (0) | 2 | 17500 | 12311 | 40000 | 1578 |
| integ-exp-1e-10 | rule | verified | 5 (5) | 3 | 479 | 2051 | 4000 | 0 |
| integ-exp-1e-10 | LLM | verified | 5 (5) | 4 | 646 | 2051 | 4000 | 1583 |

What limits these numbers:

- On the convex and linear instances the loop costs one solve, and
  verification costs the most. That cost is the alternate differential
  evolution run converging, not the budget: it stops well below its share.
- On Rastrigin and Rosenbrock the loop spends what the planner allots to
  differential evolution, half of what is left per global round, because
  the solve ends on the evaluation limit. The rule-based planner's second
  round does not improve, so its restarts end there.
- On the two finite domains, enumeration verifies. `knapsack-p01-n10` has
  1024 points: the enumeration alternate spends 1024, the guard's own
  enumeration 1024 more, and the final report passes `optimality_certified`
  too. The integration instance (4 rules times N up to 512, 2048 points)
  has differential evolution and enumeration. The enumeration alternate
  confirms N = 5 with 2048 evaluations, so the run is `verified`. The 1470
  evaluations left cannot cover a second enumeration, so
  `optimality_certified` stays not assessed. Before enumeration it had no
  alternate and was `unverified_best`.
- `knapsack-p07-n15` (32,768 points) under the default limit of 30,000 is
  verified by differential evolution against HiGHS, without enumeration.
  With 100,000 evaluations the rule-based run is verified and certified for
  65,539. A run whose first solve is differential evolution, at 1456,
  is refuted by the enumeration alternate and the guard's own count, and
  verified at 1458 on its second attempt.
- Rastrigin's unshifted optimum is the box centre, where SLSQP starts by
  default. The alternate check there agrees trivially. The shifted variants
  have no such shortcut.
- Tokens are the mock's word counts, prompt plus reply, so they show how the
  prompt grows with the history, not what a real model would bill. The
  enumeration solver's entry in the prompt added 32 tokens on the knapsack
  and 80 on the integration instance, over two and four calls.

## Tests

`tests/test_e14_05_runtime.py` covers the budgets against an independent
counter (a tool that every evaluation must call), a solver that ignores its
budget, the iteration, token and wall-clock limits, a scripted LLM that asks
to relax a constraint, change the objective, loosen the verification policy,
name an unknown solver, ask for 10^12 evaluations or start outside the
domain, every failure kind with fault-injecting solvers and problems,
cancellation, replay and tamper detection, determinism, and the E14-10 fault
injectors through the runtime. In that check, a faulty solver returns each
of the eight result faults of `benchmarks/e14_spec/faults.py` that a solver
can commit, on a convex QP and an LP, with a scripted and with the
rule-based planner. The ninth, a tampered artifact, is applied to the run
directory. No faulty result is ever reported verified.

```bash
PYTHONPATH=src python -m pytest -q tests/test_e14_05_runtime.py
```
