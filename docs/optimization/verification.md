# Verification guard

`orbitopt.optimization.verification` grades an `OptimizationResult` against
the problem it should answer. It never trusts what the result says about
itself. The four booleans on a result (`solver_converged`,
`constraints_satisfied`, `independently_verified`, `optimality_certified`)
are claims. The guard derives each status on its own, and a claim that it
cannot confirm is itself a finding. The problem IR is described in
[Optimization IR](ir.md).

## Grade a result

```python
from orbitopt.optimization.verification import ReferenceSolution, result_digest, verify_result

evidence = ReferenceSolution(id="doc", value=0.5, source="worked example",
                             problem_digest=problem.digest(), result_digest=result_digest(result))
report = verify_result(problem, result, evidence=[evidence])
report.verdict                                      # Outcome.PASSED
report.statuses["independently_verified"]           # StatusOutcome(passed, reason, evidence_ids=("doc",))
report.codes                                        # finding codes, empty here
```

`verify_result(problem, result, *, policy=None, evidence=(), artifact_digest=None, solved_problem=None, tools=None, seed=0)`
never raises. An error inside the guard becomes a `guard_error` finding and a
failed verdict.

| Argument | Meaning |
|---|---|
| `policy` | Defaults to `problem.verification`. It names the required statuses and the tolerances. |
| `evidence` | Evidence items for `independently_verified`, and lower-bound and enumeration certificates. The guard checks each item itself. |
| `artifact_digest` | The digest recorded for the result when it was stored. It must equal `result_digest(result)`. |
| `solved_problem` | The problem the solver actually ran, when it differs from the graded one. A cache hit is not an argument: it is `result.provenance.cache_key`, which the result digest covers. |
| `tools` | Resolvers for `ToolCall` objectives and constraints, by tool id. |
| `seed` | The seed for the samples that check a lower-bound certificate. |

`result` may also be the dict form. The guard checks it against
the result schema its `schemaVersion` names (`optimization-result-1.1.json`,
or 1.0 for an older document) first, so a missing field gives
`malformed_result`.

## How each status is derived

Each status is `passed`, `failed` or `not_assessed`, with a reason and the
evidence ids it rests on.

| Status | `passed` when | `failed` when | `not_assessed` when |
|---|---|---|---|
| `solver_converged` | `termination` is `converged`. | Any other termination. | Never. |
| `constraints_satisfied` | The guard re-evaluates `result.x` through `OptimizationProblem.evaluate`, and every bound, integrality rule, discrete choice and hard constraint holds within `constraint_tol`. `OptimizationProblem.constraints_satisfied` must agree. | A value is missing, not a number or not finite, or a domain or constraint is violated, or the problem is not defined at the point. | A `ToolCall` has no resolver, or a tool raised. |
| `independently_verified` | At least one allowed evidence item validates against this result and agrees with the re-evaluated objective. No validated item disagrees. | A validated item disagrees. | No evidence item validates. |
| `optimality_certified` | The guard's enumeration of a finite domain finds nothing better, or the KKT certificate passes, and no lower-bound certificate is refuted. | The point is infeasible, the enumeration finds a better feasible point, the KKT check fails, or a lower-bound certificate is refuted. | Not requested, the problem is outside the certifiable class, or the point could not be evaluated. |

The guard attempts `optimality_certified` when the policy requires it, when
the result claims it, or when a lower-bound or enumeration certificate is
supplied.

## Verdict

The verdict is `passed` only when every status in `policy.required` passed
and no finding is fatal. It is `failed` when a required status failed or any
finding is fatal. Otherwise it is `not_assessed`. A policy that requires no
status never passes.

These checks give fatal findings, whatever the statuses say:

- `problem_mismatch`: `result.problem_digest` is not the digest of the problem
  that the result claims to answer. That problem is `solved_problem` when
  given, and the graded problem otherwise.
- `unauthorized_relaxation` and `formulation_mismatch`: the solved problem's
  `hard_constraint_fingerprint()` differs from the graded problem's. A widened
  domain, a dropped or unlocked user constraint, or a loosened right-hand side
  is a relaxation. Any other change to a user objective, locked constraint,
  variable or parameter is a formulation mismatch. A revision that keeps the
  fingerprint, such as an added agent constraint, is noted as
  `revised_problem`. The point is then graded against the original problem.
- `stale_cache`: a cache hit on an entry stored under another problem digest.
- `digest_mismatch`: `artifact_digest` or a sealed file does not match.
- `objective_mismatch`, `residual_mismatch` and `non_finite`: a claimed value
  differs from the guard's re-evaluation, or is NaN or infinite.
- `constraint_violation` and `domain_violation`: the point breaks a bound or
  constraint, or an integrality rule or discrete choice.
- `claim_contradicted`: the result claims a status that the guard did not pass.
- `forged_verification`: an evidence item comes from the result's own solver.
- `malformed_result`, `malformed_artifact`, `missing_file`, `invalid_problem`
  and `guard_error`.

Notes such as `missing_evidence`, `evidence_mismatch`, `evidence_disagrees` or
`certificate_unsupported` explain a status. They do not fail the verdict by
themselves. They still block a pass when the status they explain is required.
`FindingCode.fatal` tells the two kinds apart.

## Claims (E14C-04)

The verdict is a policy check, not a word to show a user. A single `VERIFIED`
label read as "globally optimal", which is never what the statuses said. The
guard's statuses support one of five claims, named by
`orbitopt.optimization.verification.VerificationClaim`;
`claim_from_report(report)` (and `claim_from_statuses` for a raw status mapping)
returns the strongest one the evidence supports:

| Claim | Supported when |
|---|---|
| `Global Optimality Certified` | `optimality_certified` passed: KKT under convexity, a lower-bound proof, or enumeration. |
| `Independent Agreement` | `independently_verified` passed; `optimality_certified` did not necessarily pass. |
| `Local Optimality Checked` | `solver_converged` passed; no independent check of the optimum. |
| `Feasibility Verified` | `constraints_satisfied` passed; nothing was checked about optimality. |
| `Uncertified Best Known` | A point was recorded but no status passed on it. |

Every claim requires `constraints_satisfied` passed, and the stronger claims
subsume the weaker. A report with a fatal finding is capped at `Uncertified
Best Known` whatever its statuses read; a report that graded nothing has no
claim. Agreement never reaches the top claim: several independent non-convex
optimizers converging to the same point supports `Independent Agreement` and no
more, because their agreement is not a certificate. Only `optimality_certified`
passing — a validity condition, not corroboration — makes `Global Optimality
Certified` true. `VerificationClaim.label` and `.meaning` are the words UIs,
CLIs and reports must use, so no surface invents its own summary.

## Evidence

Every evidence item names `problem_digest` (`problem.digest()`) and
`result_digest` (`result_digest(result)`). An item with a missing digest, a
digest of another problem or result, or a kind that
`policy.independent_methods` does not allow never counts. Evidence inside
`result.evidence` is the solver vouching for itself. The guard ignores it and
records `self_attestation`.

| Type | Kind | What the guard checks |
|---|---|---|
| `AnalyticalOptimum` | `analytical` | A non-empty `derivation`. When `x` is given, the guard checks that `x` is feasible and attains `value`. Then it compares `value` with the re-evaluated objective within `objective_rtol * max(1, abs(value))`. |
| `ReferenceSolution` | `reference_solution` | A non-empty `source`. The tolerance is `min(tolerance, objective_rtol * max(1, abs(value)))`, so a reference can tighten the policy but never loosen it. |
| `AlternateSolverCheck` | `alternate_solver` | The guard calls `solver(problem)` itself. The returned result must answer the graded problem and come from the declared `solver_id`, which must differ from the graded result's. Its point must be feasible on re-evaluation. A better objective than the result's refutes the result. A worse one is inconclusive. The guard compares the objectives as given; the solver adapters report a band point only when they cannot restore it (see below). |
| `LowerBoundCertificate` | `optimality_certificate` | See the next section. |
| `EnumerationCertificate` | `enumeration_certificate` | A request, not a claim. The guard enumerates the domain itself. See the next section. |

`policy.independent_methods` lists the methods for `independently_verified`.
It does not apply to the two certificate kinds (`CERTIFICATE_KINDS`), which
bear on `optimality_certified` only. A certificate's digests must still pin
this problem and this result, and its `producer` must not be the result's
solver.

`AlternateSolver` is a protocol: any callable that takes an
`OptimizationProblem` and returns an `OptimizationResult`. The guard ships no
solver of its own.

### An alternate in the tolerance band

`constraint_tol` is the verification tolerance and stays the only one the
guard uses. A feasible point that uses the band can beat the exact optimum
by its multiplier times its violation, so an alternate that presses against
the band can refute an exact result. In the first E14-10 campaign the
differential-evolution alternate on `cqp-equality-d3` found
f = 0.5454535 at violation 9.54e-7, which is f* - (12/11)(9.54e-7), and
refuted SLSQP's exact 6/11.

The guard's rule did not change. Refutation is the safe direction: it can
fail a correct result, never pass a wrong one, and telling a bought gain
from a real one needs the multiplier, which the guard would have to
estimate. The solver adapters fix the comparison at its source instead: they
rank clean points first and restore their best band point onto the
constraints before they report it
([solvers](solvers.md#the-tolerance-band-is-not-room-to-optimise)). The
restored alternate on that instance answers 0.54545454545465, within
1e-13 of 6/11, and agrees. An alternate that cannot restore its point (no
evaluations left, a failed evaluation) still refutes as before.

## What the guard can certify

`optimality_certified` passes only through a certificate that the guard
computes itself: the enumeration of a finite domain, or the KKT conditions
of a convex problem.

### Enumeration

An `EnumerationCertificate(id, problem_digest, result_digest, objective=None, max_points=MAX_ENUMERATION_POINTS)`
asks the guard to evaluate every point of the domain (`enumeration_certificate`).
It applies to a single-objective problem whose every variable takes finitely
many values: binary, discrete, or integer with both bounds
(`Variable.domain_values`). The product of the domains has at most
`min(max_points, MAX_ENUMERATION_POINTS)` points, and `MAX_ENUMERATION_POINTS`
is 1,048,576 (2^20), whatever the item asks. The guard walks every point with
its own point check, tools included, and compares each feasible point's
objective with the result's.

- `passed`: no feasible point beats the result by more than
  `objective_rtol * max(1, abs(f))` in the objective's sense. That is a
  proof for any objective, a black box included, because nothing was left
  out.
- `failed`: a feasible point beats it. The finding names the point.
- `not_assessed`: a variable is continuous or unbounded, the domain is
  larger than the cap, the problem has several objectives, or some point
  could not be evaluated (no resolver, or a tool raised), since that point
  could be the better one. The guard then goes on to the KKT certificate,
  which does not apply to a discrete problem either.

A point outside an expression's domain is not feasible, as everywhere else
in the guard. The enumeration costs one evaluation per point, which is why
it runs only on request and never on a plain screen.

An enumeration solver's own convergence is never a certificate. Its result
counts toward `independently_verified` as an `AlternateSolverCheck`, like
any other alternate solver. Only the guard's own enumeration passes
`optimality_certified`.

### The KKT conditions

The KKT certificate (`kkt_certificate`) applies to a problem with these
properties:

- It has exactly one objective, and every variable is continuous.
- The objective is structurally a polynomial of degree 2 or less in the
  variables. Parameters and literals count as constants. The Hessian of the
  objective is positive semidefinite when minimising and negative
  semidefinite when maximising. Its smallest eigenvalue must be at least
  `-1e-8` times its largest entry.
- Every constraint is structurally affine.
- Nothing is evaluated through a `ToolCall`.

This class covers linear programs and convex quadratic programs. For them,
the KKT conditions are sufficient for global optimality. The guard computes
gradients by central differences with step `max(1, abs(x_i))`, which is exact
for quadratics up to rounding. An inequality is active when its residual is
within `10 * constraint_tol * tolerance_scale(rhs)` of zero. The multipliers come
from a least-squares solve on the active set. While an inequality multiplier
is negative, that constraint leaves the set and the solve repeats. The point
passes when the stationarity residual is at most
`optimality_gap * max(1, max abs(grad f))` and complementarity is at most
`optimality_gap * max(1, abs(f))`. Primal feasibility comes from
`constraints_satisfied`.

Every other problem is `not_assessed` by KKT: non-convex objectives
(Rosenbrock, Rastrigin, an indefinite quadratic), mixed-integer and discrete
problems, multi-objective problems and tool-evaluated problems. A discrete
problem whose domain is small enough can still be certified by enumeration.
**This guard never certifies global optimality of a continuous non-convex
problem**, even when the point is the known optimum.

A `LowerBoundCertificate` states a bound and its derivation. The guard checks
that the result attains the bound within `optimality_gap`. It also tries to
refute the bound on seeded samples of the feasible set: half of the samples
cover the variable box, and half are small perturbations of the result's
point. A refuted bound or a bound that is not attained fails the status.
Sampling cannot prove a bound, so a bound that survives does not pass the
status. On a convex problem the KKT certificate decides. On any other problem
the status stays `not_assessed`. Sampling can also miss a small basin, as for
a local minimum of Rastrigin. The certificate is therefore a refutation
check, not a proof.

## Sealed runs

`seal_run(problem, result, evidence, run_dir)`
writes four files and returns the manifest digest:

| File | Content |
|---|---|
| `problem.json` | `problem.to_dict()` for the problem the solver ran. |
| `result.json` | `result.to_dict()`, whose `provenance` records a cache hit. |
| `evidence.json` | The evidence items. An `AlternateSolverCheck` is stored without its callable. An `EnumerationCertificate` is stored as it is, so `verify_run` enumerates the domain again. |
| `manifest.json` | Format `orbitopt.optimization.run/2`, the `sha256:` digest of each file's exact bytes, `problem.digest()` and `result_digest(result)`. Format 1 kept the cache record in `evidence.json`; a format 1 run is refused as malformed. |

Every file is canonical JSON: sorted keys, compact separators, UTF-8, and no
NaN or infinity. `verify_run(run_dir, *, problem=None, policy=None, alternate_solvers=None, tools=None, expected_manifest_digest=None, seed=0)`
re-derives everything from the files. A missing file, a changed byte or a
digest mismatch gives a failed report with the finding, and the guard grades
nothing from a modified run. Pass `problem` to grade against the problem that
was asked. Without it, the run is graded against its own `problem.json`, so
whoever wrote the directory chooses the problem. Anyone who can rewrite the
directory can also rewrite the manifest. Keep the digest that `seal_run`
returns, and pass it as `expected_manifest_digest`.

The manifest records the SHA-256 of exact bytes, not the 12-digit quantised
digest that the IR uses. A tamper seal must catch a change in the 13th digit
of `x`. The quantised `result_digest` identifies a result for evidence
pinning, and it is not a tamper seal. It leaves out the wall-clock keys of
`orbitopt.optimization.VOLATILE_KEYS` (`wall_s`, `wall_time_s`, `latency_s`)
at any depth, as the agent trace digest does, so two runs that found the
same answer the same way share a result digest. The byte digests still seal
`wall_time_s`.

## Fault matrix

`tests/test_e14_06_verification_guard.py` applies all nine injectors of
`benchmarks/e14_spec/faults.py` to an honest artifact of each of the 25
catalogue instances that the IR can express. The other instances use black
boxes, have several objectives or store no optimiser. Each faulty artifact
is graded twice, once with `verify_result` and once from a sealed run with
`verify_run`. Of the 450 graded cells, none passes, and each one names the injector's reason
among its findings. Rerun the matrix with this command:

```bash
PYTHONPATH=src python -m pytest -q tests/test_e14_06_verification_guard.py -k "fault_is_never or honest_benchmark"
```

The enumeration certificate has its own run of the matrix. The three
catalogue knapsacks with at most 4096 points (`knapsack-p02-n5`,
`knapsack-p01-n10`, `knapsack-2d-n12`) get every injector, with an
`EnumerationCertificate` pinned to the faulty result and all four statuses
required. Each is graded in memory and from a sealed run. Of the 54 cells,
none passes, and each names the injector's reason. The honest optimum of
each passes all four statuses, through the certificate. Forged
certificates never pass `optimality_certified`: one on a feasible point
that is not optimal fails it, and one pinned to another result or problem,
one from the result's own solver, one that names an unknown objective, one
whose cap does not cover the domain, and one on a domain larger than the
global cap are not assessed.

```bash
PYTHONPATH=src python -m pytest -q tests/test_e14_06_verification_guard.py -k "enumeration or finite_hosts"
```
