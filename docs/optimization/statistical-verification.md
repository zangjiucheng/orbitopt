# Independent statistical verification

`orbitopt.optimization.statistical_verification` audits a candidate design
for an [uncertain problem](uncertainty.md) against the reference simulator.
It is independent by construction: it never opens the solver's samples,
surrogate or dual bound. A solver that overfits its own surrogate, or that
misreads its own risk estimate, is exactly what this layer must catch, and
the [verification guard](verification.md) grades a result against the
deterministic problem it was handed, not against the uncertainty model.

## Verify a candidate

```python
from orbitopt.optimization import CandidateSolution, StatisticalOptions, SolutionClaims, verify_solution

report = verify_solution(uncertain_problem,
                         CandidateSolution(x={"x": 3.0},
                                           claims=SolutionClaims(expected_objective=4.0,
                                                                 feasibility_probability=0.999)),
                         options=StatisticalOptions(n_samples=512, seed=20261201))
report.status            # "qualified" | "falsified" | "rejected" | "inconclusive" | "not_assessed"
report.tier              # strongest guarantee the run actually established
report.checks            # per-operator and per-claim checks, each with its own status
report.sampling          # sample size, seed, method, evaluation failures, wall time
report.write_artifact("audit.json")     # strict JSON, returns the file digest
```

`verify_solution(uncertain_problem, solution, *, options=None, tools=None)`
accepts an `UncertainProblem` (or its wrapper document) and a
`CandidateSolution` (or any result object) and evaluates the embedded
problem itself at fresh scenarios drawn from an independent cube — Sobol
when the method and scipy allow it, transformed through each declared law's
own quantile function; `exponential` laws are inverted from the same
uniforms. `candidate_from_result` converts an E16 solver result (or any
object exposing `x`, `solver_id`, `expected_objective` and `evidence`
fields) into a `CandidateSolution`, reading those fields by name only, so a
third-party candidate is audited on the same terms.

## The verdict taxonomy

The report status is the worst verdict over the checks that ran
(`not_assessed` when none did), and each verdict belongs to a different kind
of guarantee. Do not read a `qualified` report as a proof: it is a
finite-sample statement at the confidence the run asked for.

| Status | Meaning |
|---|---|
| `falsified` | numerical falsification: one *observed* scenario violates a hard constraint, makes the simulator raise, or scores the objective worse than the claim by more than `objective_rtol`. One trace suffices. |
| `rejected` | statistical rejection: an exact Clopper-Pearson confidence bound refutes a chance contract, or the claim's or a risk operator's interval excludes the measured value. No single scenario is at fault; the ensemble says the claim cannot hold. |
| `qualified` | every assessed check holds with its confidence interval inside tolerance, and every solver claim was confirmed. |
| `inconclusive` | a check could not reach a bound at the requested confidence (few samples, no law for a `worst_case` axis); the adversarial search found nothing but nothing was refuted either. |
| `not_assessed` | nothing ran: the candidate violates the variable box, so the simulator was never called. |

The adversarial stage supports falsification, it never certifies: its
scenario count (`adversarial_samples` centres scaled to the budget-set
radius) is a budget, and a miss proves nothing. It searches budgeted
uncertainty sets for constraint violations and for the maximised objective,
recording the worst scenario found as a `worst_case` check with
`tier: numerical_falsification`.

## Confidence bounds

Every statistical certificate states its sample size and interval, and the
reader can re-derive all of it:

* chance contracts and the feasibility probability use exact
  **Clopper-Pearson** bounds under i.i.d. Bernoulli violations, with no normal
  approximation. The feasibility certificate reports the empirical joint
  satisfaction rate, the one-sided certified lower bound, the confidence level,
  the sample size, a direct joint all-constraint bound, and a conservative
  Bonferroni bound. A contract `P(violate) <= epsilon` passes (`ok`) only when
  the one-sided violation upper bound clears `epsilon`; it fails (`rejected`)
  only when the one-sided violation lower bound exceeds it. The equal-tailed
  two-sided interval is kept for reference and claim checks.
* the expectation certificate is a Student-t interval for the mean of the
  scored objective, plus the sample mean, plus a Hoeffding interval when the
  value range is declared. A claim is compared against this interval with
  the policy's `objective_rtol` floor.
* the CVaR certificate (computed when an operator asks, or when
  `cvar_alpha` is set) is a plug-in tail mean over the independent sample
  with a percentile bootstrap interval; when no interval can be formed the
  interval is `null` with `bootstrap_status: not_run` — never a number
  inferred from too few tail draws.
* `worst_case` contracts on a *set* cannot be sampled, so they run against
  the box/ellipsoid/budgeted adversary above, and no `law` for that axis
  makes the honest answer `not_run` — recorded, not skipped silently.
* the mean-variance certificate is the plug-in `mean + risk_aversion * var`
  over the independent sample with a percentile bootstrap interval, and a
  mean-variance claim is additionally tested against the expectation
  interval: a claimed value below an independent lower bound on the plain
  mean cannot be this design's mean-variance value (`rejected`).
* the CVaR certificate records the VaR of the same sample; a claimed
  `value_at_risk` is tested against a bootstrap interval of that quantile.
* a `dro_expectation` item is attacked with laws the verifier constructs
  *inside* the declared ambiguity set — the mean box is probed at its
  boundary with a Bonferroni-tightened t-interval, a Wasserstein or
  total-variation ball is evaluated exactly on its reference atom grid
  (plus the closed-form TV move), and a first-moment set confined to a
  declared `interval` support is probed by the two-point law on the ends of
  that support, scored exactly: that law is a member no sample of the
  reference draws and no reference grid scores, so a grid-only claim dies on
  it. A claim below every constructed
  expectation, or a constraint whose violation expectation exceeds one
  allowance under a constructed member law, is `falsified` with the
  scenario as trace. The claim is never checked at the nominal scenario.
* a declared DRO certification boundary is audited on its own (`dro_scope:`
  check): the tag a result claims per item is re-derived from the IR and from
  the certificate's own validity flags, and a tag claiming more than the model
  allows — exact over a continuum the set leaves unconfined, empirical over a
  parametric law, or a certificate contradicting itself — is `falsified` with a
  `dro_scope_overclaim` finding. A result declaring no boundary is `not_run`:
  nothing claimed, nothing refuted, and foreign results are audited rather than
  rewritten.

Every objective and constraint operator declared in the uncertainty section
gets a `coverage:` check naming the routine that audits it. An operator with
no independent routine fails the audit outright with an
`operator_unverified` finding: the verifier never grades a risk contract by
substituting the nominal evaluation.

Certificates never carry a number without a status: an unmeasured quantity
is `null` with status `not_run`, never a fabricated `0`.

## Strict-JSON artifacts

`write_artifact(path)` validates the report against the packaged schema
`statistical-verification-1.0.json`, writes with `allow_nan=False` (so a
`NaN` or `Infinity` that ever slipped through raises instead of corrupting
the file) and returns `file_digest(path)`. `read_verification_artifact`
re-validates against the same schema and refuses `NaN`/`Infinity` tokens at
parse time. The digests pair with what they cover: `problem_digest` names
the deterministic problem, `digest` the whole uncertainty-aware document,
and the value returned by `write_artifact` covers the file. Every float in
the payload is finite; unmeasured values are `null`.

## Options

| Option | Default | |
|---|---|---|
| `n_samples` | 512 | scored Monte Carlo / QMC scenarios |
| `seed` | 20261201 | stream-independent cube seed; same options and problem give a byte-identical report apart from `sampling.wall_time_s` |
| `confidence` | 0.95 | one-sided level for chance certificates, two-sided level for reference intervals |
| `method` | `auto` | `auto` \| `sobol` \| `iid` |
| `bootstrap_replicates` | 2000 | CVaR interval resamples |
| `cvar_alpha` | `None` | force a CVaR certificate at this tail level |
| `adversarial_samples` | 32 | set centres probed per adversarial objective |
| `traces_max` | 8 | falsification traces kept in the report |
