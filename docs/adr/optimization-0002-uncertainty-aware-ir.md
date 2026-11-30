# ADR optimization-0002: the uncertainty-aware layer on the optimization IR (E16-01)

- **Status:** Accepted.
- **Date:** 2026-11-30
- **Deciders:** E16 robust and uncertainty-aware optimization, E16-01
- **Code:** `src/orbitopt/optimization/uncertainty.py`, `src/orbitopt/schemas/uncertain-optimization-problem-1.0.json`
- **Evidence:** `tests/test_e16_01_uncertainty_ir.py`, `docs/optimization/uncertainty.md`
- **Consumers:** E16-02 robust and stochastic solvers, E14-03 solver registry, E14-05 agent runtime,
  E14-06 verification guard, `orbitopt.science.uq` Monte Carlo

## Context and problem

Every robust and stochastic capability the epic wants has to say the same four
things in four different places today. A chance constraint in the flightlab
recovery model names its samples, its threshold and its inequality in Python. A
`orbitopt.science.uq` campaign names its parameters, its laws and its seed in a
run recipe. The Monte Carlo that scores a dispersion tells each caller its own
count and quantile. And the Optimization IR says none of it: it is deterministic,
so a robust problem is described *around* it, in whatever a solver happens to
accept.

Four things follow from that, and they are the problem this ADR settles.

A solver cannot be handed the problem. `classify` and the registry route a
*deterministic* problem to a solver. Nothing states that this objective is a
CVaR at alpha 0.95 over these two uncertain parameters, so a solver adapter has
to be told, per call, what it is being asked to optimize. Two adapters given the
same physical problem can quietly be solving different problems.

A sealed run cannot be re-graded. The guard re-reads the problem document by
digest. If the uncertainty model lives in a solver's kwargs, the digest does not
cover it, and a run sealed against `CVaR_0.95` cannot be distinguished from one
sealed against the mean.

The same uncertain quantity needs two models. A distribution is what a sampler
or a chance constraint consumes; an uncertainty set is what a robust solver
consumes. A designer who has wind-tunnel scatter usually has both, and wants the
box and the law to be checked against each other rather than kept in two files.

And the unit question recurs. A robust radius on a `kg/m^3` axis is not the same
number as a robust radius on a `deg` axis, and an `sd` in `km` is not an `sd` in
`m`. The deterministic IR already solved this once, by declaring a unit per
quantity and converting at the boundary.

## Decision

**Wrap the deterministic problem; do not touch it.** An uncertainty-aware problem
is a document with the IR 1.1 document under `problem` and a new section under
`uncertainty`. Nothing in `OptimizationProblem`, its schema, its digest or its
sealed artifacts changes. Every artifact already hashed, sealed and replayed
still means what it meant, and a deterministic document still parses through
`parse_uncertain_problem` with an empty uncertainty section.

**The embedded problem owns the names, the units and the nominal value.** Each
uncertain parameter xi is a `Parameter` of the embedded problem, named by
`uncertainty/parameters/i/name`. The deterministic IR only accepts an expression
whose names are declared, so this is the only place a quantity that an expression
reads can declare its unit. It also fixes the nominal value, which is what the
snapshot is and what a solver linearises at. Two consequences are load-bearing:
the embedded document is a valid deterministic problem on its own, and
`problem_digest()` is the unchanged deterministic digest, so adding an
uncertainty section moves nothing that is already sealed.

**Operators are declared per objective and constraint, and are the whole
contract.** `objective_operators` and `constraint_operators` map an item name to
one of `identity`, `expectation`, `worst_case`, `cvar`, `mean_variance`, `chance`
or `dro_expectation`, with the one or two parameters that statement needs
(`alpha`, `epsilon`, `risk_aversion`, `set`, `ambiguity`). Nothing is a callback:
a document says which functional is being optimized, so a solver, a grader and a
cost model all read the same answer. The validator's central rule is that
whatever reads an uncertain parameter must carry a non-`identity` operator, and
that an operator on an item that reads none is rejected. Half a robust problem is
not a robust problem, and the failure mode of an LLM-written one is an objective
that quietly reverted to the nominal value.

**Sets, laws and ambiguity sets are separate declarations, joined by name.** A
`Distribution` is what a sampling operator consumes; an `UncertaintySet` (box,
ellipsoid, budgeted norm ball) is what `worst_case` ranges over; an
`AmbiguitySet` (moment, Wasserstein, total-variation) is what `dro_expectation`
ranges over. A parameter covered by a set needs no law, and a sampling operator
over a parameter covered only by a set is rejected, because it would have to
invent a law. A set or ambiguity set nothing uses is rejected: it would look like
a requirement nothing enforces.

**Units convert at the same boundary as everywhere else.** Distribution
quantities are in the parameter's declared unit and `to_si` / `support_si` do the
conversion, so a sampler never parses a unit string. Set `weights` are per-axis
scales in the axis's unit and `radius` is a dimensionless budget, which is what
lets one set span `kg/m^3` and `deg` axes. `lognormal` and `exponential` require
a dimensionless parameter, because a ratio is the only thing their shape
parameters can be.

**`classify_uncertainty` and `UncertaintyCapability` decide who can solve it.**
The structure is derived, never declared: the operator classes present, the axis
count, and whether every law has bounded support. A capability declares its own
classes, `max_axes` and `bounded_support_required`, and `rejection` names the
limit that binds. This is metadata for routing, not a solver: E16-02 gives these
ids real backends. A structure with no uncertainty in it asks nothing of a
backend, so every capability accepts it and deterministic problems keep routing
through the same call.

**Schema for structure, `validate_uncertain_problem` for meaning.** Same split as
ADR optimization-0001. The schema checks types, required fields and enumerations;
what fields a given kind carries, and every ordering, range, coverage and unit
rule, live in the validator, which returns `ProblemError(code, path, message)`
with pointers into the wrapper document. The embedded problem is checked against
its own schema, with each finding re-rooted at `/problem/...`; its value rules stay `validate_problem`'s, so
passing the pair to both is the full check. Construction never validates, so a
malformed proposal can still be built and asked what is wrong with it.

## Consequences

- Deterministic IR 1.0 and 1.1 documents are uncertainty-aware IR documents with
  an empty section. One boundary reads both, and the CLI can keep taking a plain
  document until it learns to print an uncertainty summary.
- The layer imports nothing beyond the standard library, the IR's own modules and
  jsonschema, like the IR itself. It pulls in no numpy, no sampler and no solver,
  and `orbitopt.optimization` still imports no backend.
- Two digests answer two questions and are kept apart on purpose: `digest()`
  covers the whole contract including the uncertainty section, and
  `problem_digest()` is the deterministic digest and never moves. A run sealed
  against a CVaR and a run sealed against the mean of the same problem have the
  same `problem_digest` and different `digest`.
- A parameter that varies but that nothing reads is allowed, and a set may span
  axes of different dimensions. Both look odd and both are real: an unused
  sensitivity is a report's business, not a validator's, and a per-axis scale is
  what lets a box cover `deg` and `kg/m^3` at once.
- Nothing here computes anything. No sampler, no scenario generator, no robust
  reformulation and no chance-constraint approximation lives in this layer; the
  operators say what is to be computed and E16-02 computes it.
- The uncertainty section has no `metadata` field, and titles and notes are
  outside both digests, so a wording change never re-seals a run.
