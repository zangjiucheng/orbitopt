"""The iteration loop: propose, validate, solve, screen, diagnose; then verify the best candidate independently.

``solve`` owns every limit. Planner proposals, accepted or refused, count as
iterations. Every evaluation of the problem made for the run goes through
one ``EvaluationMeter``: the solver adapters', the guard's re-evaluations
and the alternate solvers' alike, so the evaluation count is a measurement,
not a sum of what solvers report. The meter also refuses any evaluation past
the current allowance, so even a solver that ignores its ``Budget`` cannot
overspend. A quarter of the evaluation budget (``VERIFICATION_SHARE``) is
held back for the final verification, which runs the E14-06 guard with
alternate solvers as independent evidence and, on a finite domain the budget
covers, the guard's enumeration certificate.
"""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import asdict
from typing import Any, Callable, Mapping

from orbitopt.agent.providers import BudgetExceededError
from orbitopt.agent.tools import Caller, ToolError, ToolRegistry, ToolView, bind_problem
from orbitopt.optimization import (MAX_ENUMERATION_POINTS, Budget, OptimizationProblem, OptimizationResult, ToolCall,
                                   validate_problem)
from orbitopt.optimization.classify import classify
from orbitopt.optimization.solvers import (SELECTION_FRACTION, SolverCapability, SolverRegistry, band_fraction,
                                           default_registry)
from orbitopt.optimization.verification import (AlternateSolverCheck, AnalyticalOptimum, EnumerationCertificate,
                                                EvidenceItem, LowerBoundCertificate, Outcome, ReferenceSolution,
                                                VerificationReport, result_digest, unsupported_reason, verify_result)

from .diagnostics import diagnose, distrust, feasible
from .model import (Action, AlternateRun, BudgetEffect, BudgetEvent, BudgetResource, BudgetStage, BudgetUse,
                    CancelPoint, CancelReason, FailureKind, IterationRecord, Limits, Policy, Proposal, RecordKind,
                    RunOutcome, RunStatus, StopReason, Trace, VerificationRecord, Violation, ViolationCode,
                    derive_budget)
from .planners import Planner, PlannerState, PlannerUnavailable, default_options
from .validation import validate_proposal

VERIFICATION_SHARE = 0.25
"""Fraction of ``max_evaluations`` the planner can never spend: it is kept for the final verification."""
MIN_DECISION_EVALUATIONS = 8
"""The loop ends with ``max_evaluations`` once a decision could spend fewer evaluations than this."""
MAX_ALTERNATES = 2
MAX_VERIFICATION_ATTEMPTS = 2
"""A refuted candidate is replaced by the alternate's better point, which is verified once more."""
MIN_ALTERNATE_EVALUATIONS = 8
SCREEN_UNGRADED = frozenset({"independently_verified", "optimality_certified"})
"""Statuses a screen leaves to the final verification: it has no independent evidence and asks for no certificate."""
VERIFICATION_METADATA_KEY = "orbitopt.agent.runtime.verification"
"""Optional problem metadata that changes only how a run is verified, never its contract.

``verification_share`` overrides the fraction of the budget held back for the final verification; ``evidence``
names cheap reference, analytical or lower-bound claims the guard can check itself, so a run need not spend the
alternates a problem class does not need.
"""


def _verification_metadata(problem: OptimizationProblem) -> Mapping[str, Any]:
    """The runtime verification metadata, or an empty mapping when the problem carries none."""
    meta = problem.metadata.get(VERIFICATION_METADATA_KEY)
    return meta if isinstance(meta, Mapping) else {}


def _finite_number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _verification_share(metadata: Mapping[str, Any]) -> float:
    value = _finite_number(metadata.get("verification_share", VERIFICATION_SHARE))
    return VERIFICATION_SHARE if value is None else min(1.0, max(0.0, value))


def _evidence_from_metadata(problem: OptimizationProblem, result: OptimizationResult, problem_digest: str,
                            digest: str) -> list[EvidenceItem]:
    """Reference, analytical or lower-bound evidence declared by problem metadata, pinned to this result."""
    plan = _verification_metadata(problem).get("evidence")
    if not isinstance(plan, Mapping):
        return []
    method = plan.get("method")
    if method not in ("reference", "analytical", "lower_bound"):
        return []
    values = plan.get("values")
    if not isinstance(values, (list, tuple)) or len(values) != len(problem.objectives):
        return []
    producer = str(plan.get("producer") or "runtime metadata")
    tolerance = _finite_number(plan.get("tolerance"))
    if tolerance is not None and tolerance <= 0:
        return []
    source = str(plan.get("source") or "problem metadata")
    derivation = str(plan.get("derivation") or source)
    out: list[EvidenceItem] = []
    for k, (objective, raw) in enumerate(zip(problem.objectives, values)):
        value = _finite_number(raw)
        if value is None:
            return []
        if method == "reference":
            out.append(ReferenceSolution(id=f"metadata:reference:{k}:{objective.name}",
                                         problem_digest=problem_digest, result_digest=digest, value=value,
                                         source=source, tolerance=tolerance, objective=objective.name,
                                         producer=producer))
        elif method == "analytical":
            out.append(AnalyticalOptimum(id=f"metadata:analytical:{k}:{objective.name}",
                                         problem_digest=problem_digest, result_digest=digest, value=value,
                                         derivation=derivation, objective=objective.name, producer=producer))
        elif method == "lower_bound" and len(problem.objectives) == 1:
            out.append(LowerBoundCertificate(id=f"metadata:lower-bound:{k}", problem_digest=problem_digest,
                                             result_digest=digest, bound=value, derivation=derivation,
                                             objective=objective.name, producer=producer))
    return out


def verification_evidence(problem: OptimizationProblem, result: OptimizationResult) -> list[EvidenceItem]:
    """The evidence declared by ``problem`` metadata, pinned to ``result`` (public for non-runtime harnesses)."""
    return _evidence_from_metadata(problem, result, problem.digest(), result_digest(result))


Tools = ToolView | Mapping[str, Callable[..., Any]]
Cancel = threading.Event | Callable[[], bool] | CancelPoint


class EvaluationBudgetExceeded(Exception):
    """Raised by the meter instead of an evaluation past the allowance. Not an ``EvaluationError``: a solver
    must stop on it, not skip the point."""


class EvaluationMeter:
    """Counts every evaluation of one problem and refuses those past ``allowance``.

    ``problem`` is a copy of the problem whose ``evaluate`` goes through the
    meter. The copy has the same fields, so the same digest and fingerprint,
    and solvers and the guard take it as the problem itself.
    """

    def __init__(self, problem: OptimizationProblem, allowance: int):
        self.count = 0
        self.allowance = allowance
        self.problem = copy.copy(problem)
        evaluate = OptimizationProblem.evaluate

        def metered(x, tools=None):
            if self.count >= self.allowance:
                raise EvaluationBudgetExceeded(f"evaluation {self.count + 1} is past the allowance of {self.allowance}")
            self.count += 1
            return evaluate(self.problem, x, tools)

        object.__setattr__(self.problem, "evaluate", metered)


def known_tool_ids(tools: ToolView | ToolRegistry | Mapping[str, Any] | None) -> frozenset[str]:
    """The tool ids a run may evaluate: a view's allowlist, every id of a registry, or a mapping's keys."""
    if tools is None:
        return frozenset()
    if isinstance(tools, ToolView):
        return tools.allowed
    if isinstance(tools, ToolRegistry):
        return frozenset(spec.tool_id for spec in tools.list())
    return frozenset(tools)


def screen_cost(problem: OptimizationProblem) -> int:
    """The most evaluations one guard call makes: the re-evaluation, plus the KKT stencil where it applies.

    The KKT certificate evaluates the point and ``2 n**2`` stencil points; it
    runs only on the class it can certify, and only when asked or claimed.
    """
    n = len(problem.variables)
    return 1 + (2 * n * n + 1 if unsupported_reason(problem) is None else 0)


def solve(problem: OptimizationProblem, *, planner: Planner, budget: Budget | None = None,
          policy: Policy | None = None, tools: Tools | None = None, seed: int = 0, cancel: Cancel | None = None,
          registry: SolverRegistry | None = None) -> RunOutcome:
    """Run ``planner`` on ``problem`` within the limits and return the verified best answer, or say why not.

    ``budget`` overrides ``problem.budget`` field by field; a limit named by
    neither takes the E14-10 default (``Limits.resolve``). ``policy`` says what
    the planner may change. ``tools`` is a ``ToolView`` (its allowlist is the
    set of known tool ids, and every call is logged) or a mapping of resolvers.
    ``cancel`` is checked before each planner proposal and before the final
    verification; the trace records where it fired. A ``CancelPoint`` cancels
    at exactly that point, as ``replay`` does. The verification policy is
    always ``problem.verification``. Never raises for a bad proposal or a
    failing solver; a malformed problem is refused, not raised.
    """
    run = _Run(problem, planner, Limits.resolve(problem.budget, budget, len(problem.variables)), policy or Policy(),
               tools, seed, _cancel_check(cancel), registry or default_registry())
    return run.execute()


def _cancel_check(cancel: Cancel | None) -> Callable[[int, CancelReason], bool]:
    """Whether to cancel after ``done`` iterations at the check ``reason`` names."""
    if cancel is None:
        return lambda done, reason: False
    if isinstance(cancel, CancelPoint):
        return lambda done, reason: (done, reason) == (cancel.iteration, cancel.reason)
    check = cancel.is_set if isinstance(cancel, threading.Event) else cancel
    return lambda done, reason: bool(check())


class _Run:
    """The mutable state of one ``solve`` call; nothing outlives it."""

    def __init__(self, problem, planner, limits, policy, tools, seed, cancelled, registry):
        self.asked, self.planner, self.limits, self.policy = problem, planner, limits, policy
        self.seed, self.cancel_check, self.registry, self.tools = seed, cancelled, registry, tools
        self.cancel_point: CancelPoint | None = None
        self.started = time.perf_counter()
        self.meter = EvaluationMeter(problem, limits.max_evaluations)
        self.problem = self.meter.problem
        self.records: list[IterationRecord] = []
        self.verifications: list[VerificationRecord] = []
        self.skipped: list[BudgetEvent] = []
        self.results: dict[str, OptimizationResult] = {}
        self.screens: dict[str, VerificationReport] = {}
        self.labels: dict[str, IterationRecord] = {}
        self.evidence: dict[str, tuple] = {}
        self.excluded: set[str] = set()
        self.capabilities: tuple[SolverCapability, ...] = ()
        self.resolvers = None if isinstance(tools, ToolView) else tools
        self.tool_log = tools.log if isinstance(tools, ToolView) else None
        self.screen_cost = 1
        self.tokens = 0
        self.violations = 0
        self.verification_share = _verification_share(_verification_metadata(problem))
        self.planning_cap = limits.max_evaluations - int(limits.max_evaluations * self.verification_share)

    # ------------------------------------------------------------------------------------------------- bookkeeping
    def usage(self) -> BudgetUse:
        return BudgetUse(len(self.records), self.meter.count, self.tokens, time.perf_counter() - self.started)

    def wall_left(self) -> float:
        return max(self.limits.max_wall_s - (time.perf_counter() - self.started), 1e-3)

    def choosable(self) -> tuple[SolverCapability, ...]:
        return tuple(c for c in self.capabilities if c.solver_id not in self.excluded
                     and (self.policy.allowed_solvers is None or c.solver_id in self.policy.allowed_solvers))

    def incumbent(self, *, skip: frozenset[str] = frozenset(),
                  verifiable: bool = False) -> tuple[str, OptimizationResult] | None:
        """The best result the guard found feasible and honest: clean points first, then objectives in their
        senses, then converged first, then earliest. ``verifiable`` keeps only results whose screen passed every
        required status that the screen can grade (all but ``independently_verified`` and
        ``optimality_certified``).

        A clean point uses at most ``SELECTION_FRACTION`` of any constraint's tolerance band. A point deeper in
        the band can beat the exact optimum by what its violation buys (multiplier times violation), so it
        never outranks a clean point on objective. The solver adapters restore their best band point onto the
        constraints before they report it, so a band point here is one that could not be restored."""
        signs = [-1.0 if o.sense == "maximize" else 1.0 for o in self.asked.objectives]
        graded = [s for s in self.asked.verification.required if s not in SCREEN_UNGRADED]
        eligible = [(label, r) for label, r in self.results.items() if label not in skip
                    and feasible(r, self.screens.get(label))
                    and (not verifiable or all(self.screens[label].statuses[s].outcome is Outcome.PASSED
                                               for s in graded))]
        if not eligible:
            return None

        def rank(item):
            label, result = item
            converged = self.screens[label].statuses["solver_converged"].outcome is Outcome.PASSED
            band = band_fraction(self.asked, result.constraint_residuals) > SELECTION_FRACTION
            return [band] + [s * result.objective_values.get(o.name, float("inf"))
                             for s, o in zip(signs, self.asked.objectives)] + [not converged]

        return min(eligible, key=rank)

    def cancelled(self, reason: CancelReason) -> bool:
        """Whether the cancel check fires here; the point where it fired goes into the trace."""
        if not self.cancel_check(len(self.records), reason):
            return False
        self.cancel_point = CancelPoint(len(self.records), reason)
        return True

    # ------------------------------------------------------------------------------------------------- the run
    def execute(self) -> RunOutcome:
        refusal = self.admit()
        if refusal:
            return self.finish(StopReason.REFUSED, refusal)
        stop = self.iterate()
        if stop not in (StopReason.CANCELLED, StopReason.POLICY_VIOLATION, StopReason.MAX_WALL_S):
            if self.cancelled(CancelReason.BEFORE_VERIFICATION):
                stop = StopReason.CANCELLED
            else:
                self.verify_best()
        return self.finish(stop, ())

    def admit(self) -> tuple[str, ...]:
        """Refuse a problem the run cannot take faithfully, before anything is evaluated."""
        errors = validate_problem(self.asked)
        if errors:
            return tuple(f"{e.path}: [{e.code.value}] {e.message}" for e in errors)
        called = sorted({item.expression.tool_id for item in (*self.asked.objectives, *self.asked.constraints)
                         if isinstance(item.expression, ToolCall)})
        unknown = [t for t in called if t not in known_tool_ids(self.tools)]
        if unknown:
            return tuple(f"tool {t!r} is not among the known tool ids" for t in unknown)
        if isinstance(self.tools, ToolView):
            try:
                self.resolvers = bind_problem(self.asked, self.tools, Caller("agent-runtime"))
            except ToolError as exc:
                return (f"tool binding failed: [{exc.code.value}] {exc}",)
        self.structure = classify(self.asked)
        self.capabilities = tuple(s.capability for s in self.registry.compatible(self.asked))
        if not self.choosable():
            return (f"no available solver the policy allows can take this {self.structure.problem_class.value} "
                    "problem",)
        self.screen_cost = screen_cost(self.asked)
        return ()

    def iterate(self) -> StopReason:
        while True:
            if self.cancelled(CancelReason.BEFORE_ITERATION):
                return StopReason.CANCELLED
            usage = self.usage()
            reason = usage.exhausted(self.limits)
            if reason is not None:
                return reason
            spendable = self.planning_cap - self.meter.count - self.screen_cost
            if spendable < MIN_DECISION_EVALUATIONS:
                return StopReason.MAX_EVALUATIONS
            state = PlannerState(
                self.asked, self.structure, self.choosable(), tuple(self.records),
                self.incumbent_record(), BudgetUse(self.limits.max_iterations - usage.iterations, spendable,
                                                   self.limits.max_tokens - usage.tokens,
                                                   self.limits.max_wall_s - usage.wall_s), self.seed)
            started = time.perf_counter()
            try:
                proposal = self.planner.propose(state)
            except BudgetExceededError:
                return StopReason.MAX_TOKENS
            except PlannerUnavailable:
                return StopReason.PLANNER_FAILED
            self.tokens += proposal.tokens
            stop = self.step(proposal, state, spendable, started)
            if stop is not None:
                return stop

    def incumbent_record(self) -> IterationRecord | None:
        best = self.incumbent()
        return None if best is None else self.labels[best[0]]

    def step(self, proposal: Proposal, state: PlannerState, spendable: int, started: float) -> StopReason | None:
        index = len(self.records) + 1
        if proposal.error is not None and proposal.raw is None:
            decision = (Violation(ViolationCode.MALFORMED, "", proposal.error),)
        else:
            decision = validate_proposal(proposal.raw, problem=self.asked,
                                         solvers={c.solver_id: c for c in state.solvers},
                                         known_solvers=frozenset(c.solver_id for c in self.registry.capabilities()),
                                         policy=self.policy, available_evaluations=spendable,
                                         default_seed=self.seed)
        if isinstance(decision, tuple):
            self.records.append(IterationRecord(index, RecordKind.REJECTED, proposal, violations=decision,
                                                tokens=proposal.tokens, wall_s=time.perf_counter() - started))
            self.violations += 1
            if self.policy.on_violation == "stop" or self.violations >= self.policy.max_violations:
                return StopReason.POLICY_VIOLATION
            return None
        if decision.action is Action.STOP:
            self.records.append(IterationRecord(index, RecordKind.STOP, proposal, decision, tokens=proposal.tokens,
                                                wall_s=time.perf_counter() - started))
            return StopReason.PLANNER_STOP
        before = self.meter.count
        capability = next(c for c in state.solvers if c.solver_id == decision.solver_id)
        result, error = self.run_solver(capability.solver_id, decision.evaluations, seed=decision.seed,
                                        x0=decision.x0, options=decision.options,
                                        max_backend_iterations=decision.max_iterations)
        screen = None if result is None else self.screen(result)
        diagnosis = diagnose(result, screen, capability, self.structure, error)
        if diagnosis.kind in (FailureKind.REJECTED_BY_GUARD, FailureKind.SOLVER_ERROR):
            self.excluded.add(capability.solver_id)
        record = IterationRecord(index, RecordKind.SOLVE, proposal, decision, result=result, screen=screen,
                                 diagnosis=diagnosis, evaluations=self.meter.count - before, tokens=proposal.tokens,
                                 wall_s=time.perf_counter() - started)
        self.records.append(record)
        if result is not None:
            label = f"iteration-{index:04d}"
            self.results[label], self.screens[label], self.labels[label] = result, screen, record
        return None

    def run_solver(self, solver_id: str, allowance: int, *, seed: int, x0=None, options=None,
                   max_backend_iterations=None) -> tuple[OptimizationResult | None, str]:
        """One solve on the metered problem, with the meter's allowance set to this solve's share."""
        self.meter.allowance = self.meter.count + allowance
        budget = Budget(max_evaluations=allowance, max_wall_s=self.wall_left())
        try:
            result = self.registry.get(solver_id).solve(self.problem, budget=budget, seed=seed, x0=x0,
                                                        options=dict(options or {}) or None, tools=self.resolvers,
                                                        max_backend_iterations=max_backend_iterations)
        except Exception as exc:  # noqa: BLE001 - a solver is third-party code; its crash is a failed iteration
            return None, f"{type(exc).__name__}: {exc}"
        finally:
            self.meter.allowance = self.limits.max_evaluations
        if not isinstance(result, OptimizationResult):
            return None, f"the solver returned {type(result).__name__}, not an OptimizationResult"
        return result, ""

    def screen(self, result: OptimizationResult) -> VerificationReport:
        """The guard's grade of a candidate without independent evidence: feasibility and honesty."""
        return verify_result(self.problem, result, solved_problem=self.problem, tools=self.resolvers, seed=self.seed)

    # ------------------------------------------------------------------------------------------------- verification
    def verify_best(self) -> None:
        tried: set[str] = set()
        for attempt in range(1, MAX_VERIFICATION_ATTEMPTS + 1):
            best = self.incumbent(skip=frozenset(tried), verifiable=True)
            if best is None:
                return
            label, result = best
            tried.add(label)
            remaining = self.limits.max_evaluations - self.meter.count
            if remaining < self.screen_cost:
                self.skipped.append(BudgetEvent(BudgetStage.VERIFICATION, BudgetResource.EVALUATIONS,
                                                BudgetEffect.SKIPPED, label, remaining))
                return
            before, started = self.meter.count, time.perf_counter()
            runs: list[AlternateRun] = []
            evidence = self.alternates(result, remaining, attempt, runs)
            report = verify_result(self.problem, result, evidence=evidence, solved_problem=self.problem,
                                   tools=self.resolvers, seed=self.seed)
            for run in runs:
                if run.result is not None:
                    alt_label = f"verify-{attempt}-{run.solver_id}"
                    self.results[alt_label] = run.result
                    self.screens[alt_label] = self.screen(run.result) if \
                        self.limits.max_evaluations - self.meter.count >= self.screen_cost else None
            self.verifications.append(VerificationRecord(attempt, label, tuple(runs), report,
                                                         self.meter.count - before, time.perf_counter() - started))
            self.evidence[label] = tuple(evidence)
            if report.verdict is Outcome.PASSED:
                return
            following = self.incumbent(skip=frozenset(tried), verifiable=True)
            if following is None or not following[0].startswith(f"verify-{attempt}-"):
                return  # only an alternate's better point is worth another attempt

    def alternates(self, result: OptimizationResult, remaining: int, attempt: int,
                   runs: list[AlternateRun]) -> list[EvidenceItem]:
        """The evidence for the guard: alternate solvers to run, the guard's own enumeration, and metadata evidence.

        Alternates come from every compatible solver except the candidate's
        own and those the run excluded for a dishonest report or a crash. The
        policy's solver list does not apply: it limits the planner, and
        choosing the verification is not the planner's job. An exhaustive
        solver is the alternate when the evaluations left cover the domain,
        with exactly the domain as its allocation; it is exact, so it runs
        alone. Otherwise up to ``MAX_ALTERNATES`` others share what is left
        equally. On a finite single-objective domain that still fits, an
        ``EnumerationCertificate`` asks the guard to enumerate it itself,
        which can pass ``optimality_certified``. The alternates come first:
        the certificate takes only what they leave.
        """
        policy = self.asked.verification
        size = self.structure.domain_size
        wanted = "independently_verified" in policy.required and "alternate_solver" in policy.independent_methods
        others = [c for c in self.capabilities if wanted and c.solver_id != result.solver_id
                  and c.solver_id not in self.excluded]
        spare = remaining - self.screen_cost  # the guard's re-evaluation of the candidate
        exact = [c for c in others if c.convergence == "exhaustive" and size is not None
                 and spare - self.screen_cost >= size][:1]
        rest = [] if exact else [c for c in others if c.convergence != "exhaustive"][:MAX_ALTERNATES]
        spare -= self.screen_cost * (len(exact) + len(rest)) + sum(size for _ in exact)
        certify = size is not None and len(self.asked.objectives) == 1 and size <= MAX_ENUMERATION_POINTS \
            and spare - size >= MIN_ALTERNATE_EVALUATIONS * len(rest)
        if not certify and "optimality_certified" in policy.required and size is not None \
                and len(self.asked.objectives) == 1 and size <= MAX_ENUMERATION_POINTS:
            self.skipped.append(BudgetEvent(BudgetStage.CERTIFICATE, BudgetResource.EVALUATIONS,
                                            BudgetEffect.SKIPPED, allowance=max(spare, 0)))
        spare -= size if certify else 0
        share = spare // len(rest) if rest else 0
        if share < MIN_ALTERNATE_EVALUATIONS and rest:
            self.skipped.append(BudgetEvent(BudgetStage.ALTERNATE, BudgetResource.EVALUATIONS, BudgetEffect.SKIPPED,
                                            allowance=max(share, 0)))
            rest = []
        digest, rdigest = self.asked.digest(), result_digest(result)
        plan = [(c.solver_id, size) for c in exact] + [(c.solver_id, share) for c in rest]
        evidence: list[EvidenceItem] = [
            AlternateSolverCheck(id=f"alternate:{sid}", problem_digest=digest, result_digest=rdigest, solver_id=sid,
                                 solver=self.alternate(sid, allocation, self.seed + attempt + k, runs))
            for k, (sid, allocation) in enumerate(plan)]
        if certify:
            evidence.append(EnumerationCertificate(id="enumeration", problem_digest=digest, result_digest=rdigest))
        evidence.extend(_evidence_from_metadata(self.asked, result, digest, rdigest))
        return evidence

    def alternate(self, solver_id: str, share: int, seed: int, runs: list[AlternateRun]):
        capability = next(c for c in self.capabilities if c.solver_id == solver_id)
        options = default_options(capability, share, len(self.asked.variables))

        def run(problem: OptimizationProblem) -> OptimizationResult | None:
            result, _ = self.run_solver(solver_id, share, seed=seed, options=options)
            runs.append(AlternateRun(solver_id, share, seed, options, result))
            return result

        return run

    # ------------------------------------------------------------------------------------------------- outcome
    def finish(self, stop: StopReason, refusal: tuple[str, ...]) -> RunOutcome:
        passed = [v.candidate for v in self.verifications if v.report.verdict is Outcome.PASSED]
        best = (passed[-1], self.results[passed[-1]]) if passed else self.incumbent()
        report = None
        if best is not None:
            final = [v for v in self.verifications if v.candidate == best[0]]
            report = final[-1].report if final else self.screens[best[0]]
        else:
            best = self.best_effort()
            if best is not None:
                report = self.screens.get(best[0])
        usage = self.usage()
        budget = tuple(derive_budget([r.to_dict() for r in self.records], [v.to_dict() for v in self.verifications],
                                     stop.value, asdict(usage), asdict(self.limits))) + tuple(self.skipped)
        status = _status(stop, bool(passed), best is not None and feasible(best[1], self.screens.get(best[0])),
                         any(e.run_level for e in budget))
        trace = Trace(self.asked.id, self.asked.digest(), self.asked.hard_constraint_fingerprint(), self.planner.name,
                      self.seed, self.limits, self.policy,
                      tuple(c.solver_id for c in self.capabilities), tuple(self.records),
                      tuple(self.verifications), status, stop, None if best is None else best[0], usage,
                      refusal, self.cancel_point, getattr(self.planner, "provider", None),
                      getattr(self.planner, "model", None), budget)
        return RunOutcome(status, stop, None if best is None else best[1], report,
                          self.evidence.get(best[0], ()) if best else (), trace, self.asked, dict(self.results),
                          self.tool_log)

    def best_effort(self) -> tuple[str, OptimizationResult] | None:
        """With nothing feasible: the honest result with a point and the least total violation, if any."""
        honest = [(label, r) for label, r in self.results.items() if r.x and self.screens.get(label) is not None
                  and not distrust(r, self.screens[label])]
        if not honest:
            return None
        by_name = {c.name: c for c in self.asked.constraints}

        def violation(result: OptimizationResult) -> float:
            return sum(max(by_name[n].violation(r), 0.0) / by_name[n].allowance(1.0)
                       for n, r in result.constraint_residuals.items() if n in by_name)

        return min(honest, key=lambda item: violation(item[1]))


def _status(stop: StopReason, verified: bool, feasible_best: bool, verification_cut: bool) -> RunStatus:
    """``verified`` only on the guard's pass, which a budget cut never overrides: the guard grades the evidence
    the cut stage did produce. Otherwise a limit that ended the loop, cut or skipped part of the final
    verification, or was used up by the run makes the status ``budget_exhausted``."""
    if stop is StopReason.REFUSED:
        return RunStatus.REFUSED
    if stop is StopReason.CANCELLED:
        return RunStatus.CANCELLED
    if stop is StopReason.POLICY_VIOLATION:
        return RunStatus.POLICY_VIOLATION
    if verified:
        return RunStatus.VERIFIED
    if stop.budget or verification_cut:
        return RunStatus.BUDGET_EXHAUSTED
    return RunStatus.UNVERIFIED_BEST if feasible_best else RunStatus.NO_FEASIBLE


