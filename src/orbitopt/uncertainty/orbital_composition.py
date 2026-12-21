"""Compose and independently verify orbital optimization (E27-02).

E27-01 froze *what* may be sampled and *how much* each stage may spend.
This module is the composition that spends it: a search stage ranks
candidates on randomized-QMC draws from the protocol registry, and a
verification stage audits every candidate, including the search winner,
on fresh IID Monte Carlo draws under the verification plan. The two
stages never share a seed, a draw, or a statistic: search produces
point estimates only, and only verification issues confidence intervals
(Clopper-Pearson on violation probabilities, Student-t on expected
objectives), through the same provenance gates E27-01 pins.

An evaluator is caller-supplied and pure from this module's point of
view: it maps one expanded scenario ``xi`` (vector variables expanded
to ``name[0]``, ``name[1]``, ... in declared-unit order) and one design
to an :class:`OrbitalEvaluation`. This module invents no physics and
no solver; it only decides which samples each stage may see and what
the resulting evidence may be called.

Verdicts are retained, never filtered. Every candidate verified under
every requested regime appears in the report, whether it came out
``qualified``, ``falsified`` (a concrete violating scenario, trace
attached), ``rejected`` (an independent interval contradicts a claim
the candidate made), or ``inconclusive`` (the sample cannot decide).
A nominal baseline, when one candidate is flagged as such, is verified
on exactly the same verification draws as the search winner, so the
comparison between them is paired on common random numbers rather
than two independent estimates pretending to be a comparison.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import beta, t as t_dist

from .errors import UncertaintyError
from .orbital import (
    OrbitalUncertaintyProtocol,
    Regime,
    SamplingPlan,
    Stage,
    frozen_orbital_protocol,
    require_confidence_interval,
)
from .registry import UncertaintyRegistry

COMPOSITION_SCHEMA_VERSION = "orbitopt-orbital-composition/1"
"""Version stamped into every serialized :class:`CompositionReport`."""

VERDICTS = ("qualified", "falsified", "rejected", "inconclusive")
"""The only verdicts a verification may carry, weakest claim last."""

Evaluator = Callable[[Mapping[str, float], Mapping[str, float]], "OrbitalEvaluation"]
"""``(xi, design) -> OrbitalEvaluation``: one scenario scored once."""


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise UncertaintyError(f"{label} must be a finite number, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class OrbitalEvaluation:
    """One scenario scored: objective to minimize, canonical residuals (``<= 0`` feasible)."""

    objective: float
    residuals: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "objective", _finite(self.objective, "OrbitalEvaluation.objective"))
        clean: dict[str, float] = {}
        for name, value in dict(self.residuals).items():
            if not isinstance(name, str) or not name:
                raise UncertaintyError(f"OrbitalEvaluation residual name {name!r} is blank")
            clean[name] = _finite(value, f"OrbitalEvaluation residual {name!r}")
        object.__setattr__(self, "residuals", clean)


@dataclass(frozen=True)
class OrbitalCandidate:
    """A design to search and verify, with the claims it wants tested.

    ``is_nominal_baseline`` is caller-declared: the design selected (or
    evaluated) at the nominal mean, against which the search winner is
    compared. At most one candidate in a run may carry the flag.
    Claims are checked only under ``claim_regime``; an absent claim is
    not checked and never fabricated.
    """

    name: str
    design: Mapping[str, float] = field(default_factory=dict)
    is_nominal_baseline: bool = False
    claimed_expected_objective: float | None = None
    claimed_violation_probability: float | None = None
    claim_regime: Regime = Regime.NOMINAL

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise UncertaintyError(f"OrbitalCandidate name {self.name!r} is blank")
        clean: dict[str, float] = {}
        for key, value in dict(self.design).items():
            if not isinstance(key, str) or not key:
                raise UncertaintyError(f"candidate {self.name!r} design key {key!r} is blank")
            clean[key] = _finite(value, f"candidate {self.name!r} design[{key!r}]")
        object.__setattr__(self, "design", clean)
        for label, value in (("claimed_expected_objective", self.claimed_expected_objective),
                             ("claimed_violation_probability", self.claimed_violation_probability)):
            if value is not None:
                value = _finite(value, f"candidate {self.name!r} {label}")
                if label.endswith("probability") and not 0.0 <= value <= 1.0:
                    raise UncertaintyError(
                        f"candidate {self.name!r} claimed_violation_probability must lie in [0, 1], got {value}")
                object.__setattr__(self, label, value)
        if not isinstance(self.claim_regime, Regime):
            raise UncertaintyError(f"candidate {self.name!r} claim_regime must be a Regime, got {self.claim_regime!r}")


def _check_candidates(candidates: Sequence[OrbitalCandidate]) -> tuple[OrbitalCandidate, ...]:
    candidates = tuple(candidates)
    if not candidates:
        raise UncertaintyError("at least one candidate is required")
    for candidate in candidates:
        if not isinstance(candidate, OrbitalCandidate):
            raise UncertaintyError(f"candidate {candidate!r} is not an OrbitalCandidate")
    names = [c.name for c in candidates]
    if len(set(names)) != len(names):
        raise UncertaintyError(f"duplicate candidate names: {names}")
    if sum(c.is_nominal_baseline for c in candidates) > 1:
        raise UncertaintyError("at most one candidate may be flagged as the nominal baseline")
    return candidates


def _row_to_xi(names: Sequence[str], registry: UncertaintyRegistry, row: Sequence[float]) -> dict[str, float]:
    """Expand one sampled row: scalar variables by name, vector variables as ``name[i]``."""
    xi: dict[str, float] = {}
    cursor = 0
    for name in names:
        dimension = registry.variable(name).dimension
        if dimension == 1:
            xi[name] = float(row[cursor])
        else:
            for i in range(dimension):
                xi[f"{name}[{i}]"] = float(row[cursor + i])
        cursor += dimension
    return xi


def _evaluate(evaluator: Evaluator, xi: Mapping[str, float], design: Mapping[str, float]) -> OrbitalEvaluation | None:
    """Score once; a raising or non-finite evaluator result is a failed scenario, not a crash."""
    try:
        result = evaluator(dict(xi), dict(design))
    except Exception:
        return None
    if not isinstance(result, OrbitalEvaluation):
        return None
    return result


def _violation(result: OrbitalEvaluation | None, tolerance: float) -> tuple[float, Mapping[str, float]]:
    """``(max residual - tolerance, residuals)``; a failed evaluation violates by +inf."""
    if result is None:
        return math.inf, {}
    return max((v - tolerance for v in result.residuals.values()), default=-math.inf), result.residuals


# ---------------------------------------------------------------------------
# Search (RQMC, point estimates only)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SearchScore:
    """One candidate's search-stage point estimate, over all RQMC replicates."""

    candidate: str
    mean_objective: float
    replicate_means: tuple[float, ...]
    violations: int
    draws: int

    def to_dict(self) -> dict[str, Any]:
        return {"candidate": self.candidate, "mean_objective": self.mean_objective,
                "replicate_means": list(self.replicate_means), "violations": self.violations,
                "draws": self.draws}


@dataclass(frozen=True)
class SearchResult:
    """What search saw and picked. Search scores are point estimates, never intervals."""

    regime: Regime
    plan: SamplingPlan
    scores: tuple[SearchScore, ...]
    selected: str
    sample_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {"regime": self.regime.value, "plan": _plan_dict(self.plan),
                "scores": [s.to_dict() for s in self.scores], "selected": self.selected,
                "sample_digest": self.sample_digest}


def _plan_dict(plan: SamplingPlan) -> dict[str, Any]:
    return {"stage": plan.stage.value, "method": plan.method, "scramble": plan.scramble,
            "n": plan.n, "seed": plan.seed, "rqmc_replicates": plan.rqmc_replicates,
            "provenance": plan.provenance, "seeds": list(plan.seeds())}


def search_candidates(candidates: Sequence[OrbitalCandidate], evaluator: Evaluator,
                      protocol: OrbitalUncertaintyProtocol | None = None,
                      regime: Regime = Regime.NOMINAL,
                      tolerance: float = 0.0) -> SearchResult:
    """Rank ``candidates`` on the protocol's frozen RQMC search draws under ``regime``.

    Every RQMC replicate is drawn from the regime registry under its
    own seed and pooled; the score is the pooled mean objective and
    the violation count. The selected candidate is the feasible-on-
    search one with the lowest mean objective, falling back to the
    lowest violation count, then the lowest mean objective, when
    every candidate violates somewhere in search. All scores are
    retained in the result. No confidence interval is computed or
    implied here: search provenance is randomized QMC.
    """
    protocol = protocol or frozen_orbital_protocol()
    candidates = _check_candidates(candidates)
    tolerance = _finite(tolerance, "tolerance")
    plan = protocol.plan_for(Stage.SEARCH)
    names = [v.name for v in protocol.variables_for(regime)]
    registry = protocol.registry(regime)
    per_candidate: dict[str, list[float]] = {c.name: [] for c in candidates}
    violations: dict[str, int] = {c.name: 0 for c in candidates}
    replicate_means: dict[str, list[float]] = {c.name: [] for c in candidates}
    draws = 0
    cube_hash = hashlib.sha256()
    for seed in plan.seeds():
        rows = registry.sample(names, plan.n, seed=seed, method=plan.method)
        cube_hash.update(rows.astype(">f8").tobytes())
        draws += len(rows)
        for candidate in candidates:
            batch: list[float] = []
            for row in rows:
                result = _evaluate(evaluator, _row_to_xi(names, registry, row), candidate.design)
                worst, _ = _violation(result, tolerance)
                if worst > 0.0:
                    violations[candidate.name] += 1
                if result is not None:
                    batch.append(result.objective)
            replicate_means[candidate.name].append(float(np.mean(batch)) if batch else math.nan)
            per_candidate[candidate.name].extend(batch)
    scores = tuple(
        SearchScore(candidate.name,
                    float(np.mean(per_candidate[candidate.name])) if per_candidate[candidate.name] else math.inf,
                    tuple(replicate_means[candidate.name]), violations[candidate.name], draws)
        for candidate in candidates)
    feasible = [s for s in scores if s.violations == 0]
    pool = feasible if feasible else list(scores)
    selected = min(pool, key=lambda s: (s.mean_objective, s.candidate)).candidate
    return SearchResult(regime, plan, scores, selected, "sha256:" + cube_hash.hexdigest())


# ---------------------------------------------------------------------------
# Independent verification (IID, intervals)
# ---------------------------------------------------------------------------

def _clopper_pearson_upper(k: int, n: int, confidence: float) -> float:
    """One-sided exact upper bound on a binomial proportion given ``k`` of ``n``."""
    if n <= 0:
        raise UncertaintyError("Clopper-Pearson bound needs at least one draw")
    if k >= n:
        return 1.0
    return min(1.0, max(0.0, float(beta.ppf(confidence, k + 1, n - k))))


def _t_interval(values: Sequence[float], confidence: float) -> tuple[float, float, float]:
    """Mean and two-sided Student-t interval; degenerate to the point for fewer than two values."""
    n = len(values)
    mean = float(np.mean(values)) if values else math.nan
    if n < 2:
        return mean, mean, mean
    sd = float(np.std(values, ddof=1))
    margin = float(t_dist.ppf((1.0 + confidence) / 2.0, n - 1)) * sd / math.sqrt(n)
    return mean, mean - margin, mean + margin


def _paired_t_interval(differences: Sequence[float], confidence: float) -> tuple[float, float, float]:
    return _t_interval(list(differences), confidence)


@dataclass(frozen=True)
class FalsificationTrace:
    """One concrete verification scenario under which a candidate failed."""

    candidate: str
    regime: Regime
    draw: int
    xi: Mapping[str, float]
    residuals: Mapping[str, float]
    violation: float
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {"candidate": self.candidate, "regime": self.regime.value, "draw": self.draw,
                "xi": dict(self.xi), "residuals": dict(self.residuals),
                "violation": None if not math.isfinite(self.violation) else self.violation, "note": self.note}


@dataclass(frozen=True)
class CandidateVerification:
    """Independent IID verdict for one candidate under one regime.

    ``verdict`` precedence: ``falsified`` (a violating trace exists)
    over ``rejected`` (an interval contradicts a claim made for this
    regime) over ``inconclusive`` (no violation, but the violation-
    probability upper bound does not clear ``target_violation_prob``)
    over ``qualified``.
    """

    candidate: str
    regime: Regime
    plan: SamplingPlan
    draws: int
    mean_objective: float
    objective_interval: tuple[float, float]
    violations: int
    violation_probability: float
    violation_probability_upper: float
    target_violation_prob: float
    verdict: str
    traces: tuple[FalsificationTrace, ...] = ()
    rejected_claims: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"candidate": self.candidate, "regime": self.regime.value, "plan": _plan_dict(self.plan),
                "draws": self.draws, "mean_objective": self.mean_objective,
                "objective_interval": list(self.objective_interval), "violations": self.violations,
                "violation_probability": self.violation_probability,
                "violation_probability_upper": self.violation_probability_upper,
                "target_violation_prob": self.target_violation_prob, "verdict": self.verdict,
                "traces": [t.to_dict() for t in self.traces], "rejected_claims": list(self.rejected_claims)}


def _verify_on_rows(candidates: Sequence[OrbitalCandidate], evaluator: Evaluator,
                    rows: Sequence[Sequence[float]], names: Sequence[str], registry: UncertaintyRegistry,
                    regime: Regime, plan: SamplingPlan, tolerance: float,
                    target_violation_prob: float, confidence: float,
                    max_traces: int = 8) -> list[CandidateVerification]:
    """Score every candidate on the *same* fresh IID rows (paired by draw)."""
    outcomes: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        values: list[float] = []
        traces: list[FalsificationTrace] = []
        violations = 0
        for i, row in enumerate(rows):
            xi = _row_to_xi(names, registry, row)
            result = _evaluate(evaluator, xi, candidate.design)
            worst, residuals = _violation(result, tolerance)
            if result is not None:
                values.append(result.objective)
            if worst > 0.0:
                violations += 1
                if len(traces) < max_traces:
                    traces.append(FalsificationTrace(
                        candidate.name, regime, i, xi, residuals, worst,
                        "evaluation failed" if result is None else "constraint residual exceeds tolerance"))
        outcomes[candidate.name] = {"values": values, "violations": violations, "traces": traces}
    reports: list[CandidateVerification] = []
    for candidate in candidates:
        entry = outcomes[candidate.name]
        values: list[float] = entry["values"]
        mean, lo, hi = _t_interval(values, confidence)
        k, n = entry["violations"], len(rows)
        upper = _clopper_pearson_upper(k, n, confidence)
        rejected: list[str] = []
        if candidate.claim_regime is regime:
            if candidate.claimed_expected_objective is not None and not (lo <= candidate.claimed_expected_objective <= hi):
                rejected.append("claimed_expected_objective")
            if candidate.claimed_violation_probability is not None and not (
                    0.0 <= candidate.claimed_violation_probability <= upper):
                rejected.append("claimed_violation_probability")
        if entry["traces"]:
            verdict = "falsified"
        elif rejected:
            verdict = "rejected"
        elif upper <= target_violation_prob:
            verdict = "qualified"
        else:
            verdict = "inconclusive"
        reports.append(CandidateVerification(
            candidate.name, regime, plan, n, mean, (lo, hi), k, k / n if n else math.nan, upper,
            target_violation_prob, verdict, tuple(entry["traces"]), tuple(rejected)))
    return reports


def verify_candidates(candidates: Sequence[OrbitalCandidate], evaluator: Evaluator,
                      protocol: OrbitalUncertaintyProtocol | None = None,
                      search_result: SearchResult | None = None,
                      regimes: Sequence[Regime] = (Regime.NOMINAL, Regime.SHIFTED),
                      target_violation_prob: float = 0.05,
                      tolerance: float = 0.0,
                      max_traces: int = 8) -> tuple[CandidateVerification, ...]:
    """Audit every candidate independently on fresh IID draws per regime.

    The verification plan comes from the frozen protocol, so its
    provenance is IID by construction; :func:`require_confidence_interval`
    is still consulted before any interval is issued, and the plan's
    seeds are asserted disjoint from ``search_result``'s when a search
    is supplied. Draws are made once per regime and shared across
    candidates, so candidate-to-candidate comparisons are paired.
    """
    protocol = protocol or frozen_orbital_protocol()
    candidates = _check_candidates(candidates)
    target_violation_prob = _finite(target_violation_prob, "target_violation_prob")
    if not 0.0 <= target_violation_prob <= 1.0:
        raise UncertaintyError(f"target_violation_prob must lie in [0, 1], got {target_violation_prob}")
    tolerance = _finite(tolerance, "tolerance")
    if max_traces < 1:
        raise UncertaintyError(f"max_traces must be at least 1, got {max_traces}")
    plan = protocol.plan_for(Stage.VERIFICATION)
    require_confidence_interval(plan, "Clopper-Pearson / Student-t verification intervals")
    if search_result is not None and not set(plan.seeds()).isdisjoint(search_result.plan.seeds()):
        raise UncertaintyError(
            f"verification seeds {plan.seeds()} overlap search seeds {search_result.plan.seeds()}: "
            "verification must be seed-disjoint from search")
    reports: list[CandidateVerification] = []
    for regime in regimes:
        names = [v.name for v in protocol.variables_for(regime)]
        registry = protocol.registry(regime)
        rows = registry.sample(names, plan.n, seed=plan.seed, method=plan.method)
        reports.extend(_verify_on_rows(candidates, evaluator, rows, names, registry, regime, plan,
                                       tolerance, target_violation_prob, protocol.budget.confidence, max_traces))
    return tuple(reports)


# ---------------------------------------------------------------------------
# Composition: search, then verify, then compare against the nominal baseline
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BaselineComparison:
    """Paired search-winner vs nominal-baseline evidence on shared verification draws."""

    regime: Regime
    selected: str
    baseline: str
    mean_objective_difference: float
    difference_interval: tuple[float, float]
    selected_violations: int
    baseline_violations: int
    draws: int

    def to_dict(self) -> dict[str, Any]:
        return {"regime": self.regime.value, "selected": self.selected, "baseline": self.baseline,
                "mean_objective_difference": self.mean_objective_difference,
                "difference_interval": list(self.difference_interval),
                "selected_violations": self.selected_violations,
                "baseline_violations": self.baseline_violations, "draws": self.draws}


@dataclass(frozen=True)
class CompositionReport:
    """Search selection, every verification, baseline comparisons, one overall verdict.

    ``overall_verdict`` is the search winner's worst verification
    verdict (falsified > rejected > inconclusive > qualified); the
    per-candidate reports are retained regardless of it.
    """

    protocol_id: str
    protocol_digest: str
    search: SearchResult
    verifications: tuple[CandidateVerification, ...]
    comparisons: tuple[BaselineComparison, ...] = ()
    overall_verdict: str = "inconclusive"

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": COMPOSITION_SCHEMA_VERSION, "protocol_id": self.protocol_id,
                "protocol_digest": self.protocol_digest, "search": self.search.to_dict(),
                "verifications": [v.to_dict() for v in self.verifications],
                "comparisons": [c.to_dict() for c in self.comparisons],
                "overall_verdict": self.overall_verdict}

    def digest(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _paired_comparisons(candidates: Sequence[OrbitalCandidate], evaluator: Evaluator,
                        protocol: OrbitalUncertaintyProtocol, selected: str,
                        regimes: Sequence[Regime], tolerance: float,
                        confidence: float) -> tuple[BaselineComparison, ...]:
    """Re-score selected vs baseline on the same fresh IID rows used by verification.

    This deliberately re-draws under the verification plan (same seed,
    same rows, so the paired differences are exact) rather than
    reusing a stored sample: the verifier's independence is about
    search, and both candidates face identical verifier scenarios.
    """
    baseline = next((c for c in candidates if c.is_nominal_baseline), None)
    if baseline is None or baseline.name == selected:
        return ()
    winner = next(c for c in candidates if c.name == selected)
    plan = protocol.plan_for(Stage.VERIFICATION)
    comparisons: list[BaselineComparison] = []
    for regime in regimes:
        names = [v.name for v in protocol.variables_for(regime)]
        registry = protocol.registry(regime)
        rows = registry.sample(names, plan.n, seed=plan.seed, method=plan.method)
        diffs: list[float] = []
        selected_violations = baseline_violations = 0
        for row in rows:
            xi = _row_to_xi(names, registry, row)
            sel = _evaluate(evaluator, xi, winner.design)
            base = _evaluate(evaluator, xi, baseline.design)
            if sel is not None and base is not None:
                diffs.append(sel.objective - base.objective)
            selected_violations += int(_violation(sel, tolerance)[0] > 0.0)
            baseline_violations += int(_violation(base, tolerance)[0] > 0.0)
        mean_diff, lo, hi = _paired_t_interval(diffs, confidence)
        comparisons.append(BaselineComparison(regime, winner.name, baseline.name, mean_diff, (lo, hi),
                                              selected_violations, baseline_violations, len(rows)))
    return tuple(comparisons)


def compose_and_verify(candidates: Sequence[OrbitalCandidate], evaluator: Evaluator,
                       protocol: OrbitalUncertaintyProtocol | None = None,
                       search_regime: Regime = Regime.NOMINAL,
                       regimes: Sequence[Regime] = (Regime.NOMINAL, Regime.SHIFTED),
                       target_violation_prob: float = 0.05,
                       tolerance: float = 0.0) -> CompositionReport:
    """Search under RQMC, verify independently under IID, compare with the nominal baseline.

    Search sees only the frozen RQMC search draws; verification then
    draws fresh IID samples (seed-disjoint by protocol construction
    and asserted against the search result) for every candidate under
    every regime in ``regimes``. When exactly one candidate is flagged
    as the nominal baseline and it is not the search winner, paired
    comparisons of the two on shared verification draws are included.
    Inconclusive and falsified outcomes are retained in the report;
    nothing is dropped because it did not pass.
    """
    protocol = protocol or frozen_orbital_protocol()
    candidates = _check_candidates(candidates)
    search = search_candidates(candidates, evaluator, protocol, regime=search_regime, tolerance=tolerance)
    verifications = verify_candidates(candidates, evaluator, protocol, search_result=search,
                                      regimes=regimes, target_violation_prob=target_violation_prob,
                                      tolerance=tolerance)
    comparisons = _paired_comparisons(candidates, evaluator, protocol, search.selected, regimes,
                                      tolerance, protocol.budget.confidence)
    rank = {"qualified": 0, "inconclusive": 1, "rejected": 2, "falsified": 3}
    winner_verdicts = [v.verdict for v in verifications if v.candidate == search.selected]
    overall = max(winner_verdicts, key=lambda v: rank[v], default="inconclusive")
    return CompositionReport(protocol.protocol_id, protocol.digest(), search, verifications,
                             comparisons, overall)
