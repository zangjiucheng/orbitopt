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
from types import MappingProxyType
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
from .sampling import unit_cube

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


def _json_float(value: float) -> float | None:
    """Strict RFC 8259 JSON float: non-finite values serialize as ``None`` (JSON ``null``)."""
    return None if not math.isfinite(value) else float(value)


@dataclass(frozen=True)
class OrbitalEvaluation:
    """One scenario scored: objective to minimize, canonical residuals (``<= 0`` feasible)."""

    objective: float
    residuals: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "objective", _finite(self.objective, "OrbitalEvaluation.objective"))
        if not isinstance(self.residuals, Mapping):
            raise UncertaintyError(f"OrbitalEvaluation residuals must be a mapping, got {type(self.residuals).__name__}")
        clean: dict[str, float] = {}
        for name, value in self.residuals.items():
            if not isinstance(name, str) or not name.strip():
                raise UncertaintyError(f"OrbitalEvaluation residual name {name!r} is blank")
            clean[name] = _finite(value, f"OrbitalEvaluation residual {name!r}")
        object.__setattr__(self, "residuals", MappingProxyType(clean))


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
        if not isinstance(self.design, Mapping):
            raise UncertaintyError(f"candidate {self.name!r} design must be a mapping, got {type(self.design).__name__}")
        clean: dict[str, float] = {}
        for key, value in self.design.items():
            if not isinstance(key, str) or not key.strip():
                raise UncertaintyError(f"candidate {self.name!r} design key {key!r} is blank")
            clean[key] = _finite(value, f"candidate {self.name!r} design[{key!r}]")
        object.__setattr__(self, "design", MappingProxyType(clean))
        if not isinstance(self.is_nominal_baseline, bool):
            raise UncertaintyError(
                f"candidate {self.name!r} is_nominal_baseline must be a bool, got {self.is_nominal_baseline!r}")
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

    def design_digest(self) -> str:
        """SHA-256 binding this candidate's identity and design vector."""
        payload = {"name": self.name, "design": dict(self.design)}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _check_protocol(protocol: OrbitalUncertaintyProtocol | None) -> OrbitalUncertaintyProtocol:
    if protocol is None:
        return frozen_orbital_protocol()
    if not isinstance(protocol, OrbitalUncertaintyProtocol):
        raise UncertaintyError(f"protocol must be an OrbitalUncertaintyProtocol, got {type(protocol).__name__}")
    return protocol


def _check_evaluator(evaluator: Evaluator) -> Evaluator:
    if not callable(evaluator):
        raise UncertaintyError(f"evaluator must be callable, got {type(evaluator).__name__}")
    return evaluator


def _check_tolerance(tolerance: float) -> float:
    tol = _finite(tolerance, "tolerance")
    if tol < 0.0:
        raise UncertaintyError(f"tolerance must be non-negative, got {tol}")
    return tol


def _check_regimes(regimes: Sequence[Regime]) -> tuple[Regime, ...]:
    if isinstance(regimes, (str, bytes, Mapping)):
        raise UncertaintyError("regimes must be a non-empty sequence of Regime values")
    try:
        items = tuple(regimes)
    except TypeError as exc:
        raise UncertaintyError("regimes must be a non-empty sequence of Regime values") from exc
    if not items:
        raise UncertaintyError("at least one regime is required")
    seen: set[Regime] = set()
    for regime in items:
        if not isinstance(regime, Regime):
            raise UncertaintyError(f"regime {regime!r} is not a Regime")
        if regime in seen:
            raise UncertaintyError(f"duplicate regime in verification request: {regime.value!r}")
        seen.add(regime)
    return items


def _check_max_traces(max_traces: int) -> int:
    if not isinstance(max_traces, int) or isinstance(max_traces, bool) or max_traces < 1:
        raise UncertaintyError(f"max_traces must be an integer >= 1, got {max_traces!r}")
    return max_traces


def _sample_rows(registry: UncertaintyRegistry, names: Sequence[str],
                 plan: SamplingPlan, seed: int) -> np.ndarray:
    """Draw ``plan.n`` rows from ``registry``, honoring both ``plan.method`` and ``plan.scramble``."""
    cube = unit_cube(plan.n, registry.columns(names), seed=seed, method=plan.method, scramble=plan.scramble)
    return registry.sample_uniforms(names, cube)


def _rows_bytes(rows: np.ndarray) -> bytes:
    """Canonical big-endian float64 bytes of ``rows`` (normalizing ``-0.0`` to ``+0.0``)."""
    return (np.asarray(rows, dtype=float) + 0.0).astype(">f8").tobytes()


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
    design_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"candidate": self.candidate, "mean_objective": _json_float(self.mean_objective),
                "replicate_means": [_json_float(m) for m in self.replicate_means],
                "violations": self.violations, "draws": self.draws, "design_digest": self.design_digest}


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
    protocol = _check_protocol(protocol)
    candidates = _check_candidates(candidates)
    evaluator = _check_evaluator(evaluator)
    tolerance = _check_tolerance(tolerance)
    plan = protocol.plan_for(Stage.SEARCH)
    names = [v.name for v in protocol.variables_for(regime)]
    registry = protocol.registry(regime)
    per_candidate: dict[str, list[float]] = {c.name: [] for c in candidates}
    violations: dict[str, int] = {c.name: 0 for c in candidates}
    replicate_means: dict[str, list[float]] = {c.name: [] for c in candidates}
    draws = 0
    cube_hash = hashlib.sha256()
    for seed in plan.seeds():
        rows = _sample_rows(registry, names, plan, seed)
        cube_hash.update(_rows_bytes(rows))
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
                    tuple(replicate_means[candidate.name]), violations[candidate.name], draws,
                    design_digest=candidate.design_digest())
        for candidate in candidates)
    selected = min(scores, key=lambda s: (s.violations, s.mean_objective, s.candidate)).candidate
    return SearchResult(regime, plan, scores, selected, "sha256:" + cube_hash.hexdigest())


# ---------------------------------------------------------------------------
# Independent verification (IID, intervals)
# ---------------------------------------------------------------------------

def _clopper_pearson_upper(k: int, n: int, confidence: float) -> float:
    """One-sided exact upper bound on a binomial proportion given ``k`` of ``n``."""
    if n <= 0:
        raise UncertaintyError("Clopper-Pearson bound needs at least one draw")
    if k < 0:
        raise UncertaintyError(f"Clopper-Pearson violation count must be non-negative, got {k}")
    if k >= n:
        return 1.0
    return min(1.0, max(0.0, float(beta.ppf(confidence, k + 1, n - k))))


def _clopper_pearson_interval(k: int, n: int, confidence: float) -> tuple[float, float]:
    """Equal-tailed two-sided exact Clopper-Pearson interval given ``k`` of ``n``."""
    if n <= 0:
        raise UncertaintyError("Clopper-Pearson interval needs at least one draw")
    if k < 0:
        raise UncertaintyError(f"Clopper-Pearson violation count must be non-negative, got {k}")
    alpha = 1.0 - confidence
    lo = 0.0 if k == 0 else min(1.0, max(0.0, float(beta.ppf(alpha / 2.0, k, n - k + 1))))
    hi = 1.0 if k >= n else min(1.0, max(0.0, float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))))
    return lo, hi


def _t_interval(values: Sequence[float], confidence: float) -> tuple[float, float, float]:
    """Mean and two-sided Student-t interval; interval is undefined (NaN) for fewer than two values."""
    n = len(values)
    mean = float(np.mean(values)) if values else math.nan
    if n < 2:
        return mean, math.nan, math.nan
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

    def __post_init__(self):
        object.__setattr__(self, "xi", MappingProxyType(dict(self.xi)))
        object.__setattr__(self, "residuals", MappingProxyType(dict(self.residuals)))

    def to_dict(self) -> dict[str, Any]:
        return {"candidate": self.candidate, "regime": self.regime.value, "draw": self.draw,
                "xi": dict(self.xi), "residuals": dict(self.residuals),
                "violation": _json_float(self.violation), "note": self.note}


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
    sample_digest: str = ""
    design_digest: str = ""

    def __post_init__(self):
        if not isinstance(self.regime, Regime):
            raise UncertaintyError(f"CandidateVerification regime must be a Regime, got {self.regime!r}")
        if not isinstance(self.plan, SamplingPlan):
            raise UncertaintyError(f"CandidateVerification plan must be a SamplingPlan, got {self.plan!r}")
        if self.verdict not in VERDICTS:
            raise UncertaintyError(f"CandidateVerification verdict {self.verdict!r} is not one of {VERDICTS}")

    def to_dict(self) -> dict[str, Any]:
        return {"candidate": self.candidate, "regime": self.regime.value, "plan": _plan_dict(self.plan),
                "draws": self.draws, "mean_objective": _json_float(self.mean_objective),
                "objective_interval": [_json_float(self.objective_interval[0]),
                                       _json_float(self.objective_interval[1])],
                "violations": self.violations,
                "violation_probability": _json_float(self.violation_probability),
                "violation_probability_upper": _json_float(self.violation_probability_upper),
                "target_violation_prob": self.target_violation_prob, "verdict": self.verdict,
                "traces": [t.to_dict() for t in self.traces], "rejected_claims": list(self.rejected_claims),
                "sample_digest": self.sample_digest, "design_digest": self.design_digest}


def _verify_on_rows(candidates: Sequence[OrbitalCandidate], evaluator: Evaluator,
                    rows: np.ndarray, names: Sequence[str], registry: UncertaintyRegistry,
                    regime: Regime, plan: SamplingPlan, tolerance: float,
                    target_violation_prob: float, confidence: float,
                    max_traces: int = 8,
                    sample_digest: str = "") -> tuple[list[CandidateVerification], dict[str, dict[str, Any]]]:
    """Score every candidate on the *same* fresh IID rows (paired by draw)."""
    outcomes: dict[str, dict[str, Any]] = {}
    n = len(rows)
    xis = [_row_to_xi(names, registry, row) for row in rows]
    for candidate in candidates:
        per_draw_objectives: list[float | None] = []
        values: list[float] = []
        traces: list[FalsificationTrace] = []
        violations = 0
        for i, xi in enumerate(xis):
            result = _evaluate(evaluator, xi, candidate.design)
            worst, residuals = _violation(result, tolerance)
            if result is not None:
                values.append(result.objective)
                per_draw_objectives.append(result.objective)
            else:
                per_draw_objectives.append(None)
            if worst > 0.0:
                violations += 1
                if len(traces) < max_traces:
                    traces.append(FalsificationTrace(
                        candidate.name, regime, i, xi, residuals, worst,
                        "evaluation failed" if result is None else "constraint residual exceeds tolerance"))
        outcomes[candidate.name] = {
            "values": values,
            "per_draw_objectives": per_draw_objectives,
            "violations": violations,
            "traces": traces,
        }
    reports: list[CandidateVerification] = []
    for candidate in candidates:
        entry = outcomes[candidate.name]
        values = entry["values"]
        if len(values) == n:
            mean, lo, hi = _t_interval(values, confidence)
        else:
            # Censored objective sample (at least one evaluation failed):
            # report surviving mean for diagnostics, withhold unconditional IID interval.
            mean = float(np.mean(values)) if values else math.nan
            lo, hi = math.nan, math.nan
        k = entry["violations"]
        upper = _clopper_pearson_upper(k, n, confidence)
        cp_lo, cp_hi = _clopper_pearson_interval(k, n, confidence)
        rejected: list[str] = []
        if candidate.claim_regime is regime:
            if (candidate.claimed_expected_objective is not None
                    and math.isfinite(lo) and math.isfinite(hi)
                    and not (lo <= candidate.claimed_expected_objective <= hi)):
                rejected.append("claimed_expected_objective")
            if (candidate.claimed_violation_probability is not None
                    and not (cp_lo <= candidate.claimed_violation_probability <= cp_hi)):
                rejected.append("claimed_violation_probability")
        if k > 0:
            verdict = "falsified"
        elif rejected:
            verdict = "rejected"
        elif upper <= target_violation_prob:
            verdict = "qualified"
        else:
            verdict = "inconclusive"
        reports.append(CandidateVerification(
            candidate.name, regime, plan, n, mean, (lo, hi), k, k / n if n else math.nan, upper,
            target_violation_prob, verdict, tuple(entry["traces"]), tuple(rejected),
            sample_digest=sample_digest, design_digest=candidate.design_digest()))
    return reports, outcomes


def _verify_candidates_with_outcomes(
    candidates: Sequence[OrbitalCandidate], evaluator: Evaluator,
    protocol: OrbitalUncertaintyProtocol | None = None,
    search_result: SearchResult | None = None,
    regimes: Sequence[Regime] = (Regime.NOMINAL, Regime.SHIFTED),
    target_violation_prob: float = 0.05,
    tolerance: float = 0.0,
    max_traces: int = 8,
) -> tuple[tuple[CandidateVerification, ...], dict[Regime, tuple[int, dict[str, dict[str, Any]]]]]:
    protocol = _check_protocol(protocol)
    candidates = _check_candidates(candidates)
    evaluator = _check_evaluator(evaluator)
    regimes = _check_regimes(regimes)
    target_violation_prob = _finite(target_violation_prob, "target_violation_prob")
    if not 0.0 <= target_violation_prob <= 1.0:
        raise UncertaintyError(f"target_violation_prob must lie in [0, 1], got {target_violation_prob}")
    tolerance = _check_tolerance(tolerance)
    max_traces = _check_max_traces(max_traces)
    plan = protocol.plan_for(Stage.VERIFICATION)
    require_confidence_interval(plan, "Clopper-Pearson / Student-t verification intervals")
    if search_result is not None:
        if not isinstance(search_result, SearchResult):
            raise UncertaintyError(f"search_result must be a SearchResult, got {type(search_result).__name__}")
        if not set(plan.seeds()).isdisjoint(search_result.plan.seeds()):
            raise UncertaintyError(
                f"verification seeds {plan.seeds()} overlap search seeds {search_result.plan.seeds()}: "
                "verification must be seed-disjoint from search")
        recorded_digests = {s.candidate: s.design_digest for s in search_result.scores if s.design_digest}
        for candidate in candidates:
            expected_digest = recorded_digests.get(candidate.name)
            if expected_digest and expected_digest != candidate.design_digest():
                raise UncertaintyError(
                    f"candidate {candidate.name!r} design digest {candidate.design_digest()} does not match "
                    f"search record {expected_digest}: design must not change between search and verification")
    reports: list[CandidateVerification] = []
    outcomes_by_regime: dict[Regime, tuple[int, dict[str, dict[str, Any]]]] = {}
    for regime in regimes:
        names = [v.name for v in protocol.variables_for(regime)]
        registry = protocol.registry(regime)
        rows = _sample_rows(registry, names, plan, plan.seed)
        sample_digest = "sha256:" + hashlib.sha256(_rows_bytes(rows)).hexdigest()
        if (search_result is not None and search_result.regime is regime
                and sample_digest == search_result.sample_digest):
            raise UncertaintyError(
                f"verification sample digest {sample_digest} matches search sample digest under "
                f"{regime.value!r}: verification must draw independent scenarios")
        regime_reports, regime_outcomes = _verify_on_rows(
            candidates, evaluator, rows, names, registry, regime, plan,
            tolerance, target_violation_prob, protocol.budget.confidence, max_traces,
            sample_digest=sample_digest)
        reports.extend(regime_reports)
        outcomes_by_regime[regime] = (len(rows), regime_outcomes)
    return tuple(reports), outcomes_by_regime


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
    reports, _ = _verify_candidates_with_outcomes(
        candidates, evaluator, protocol=protocol, search_result=search_result,
        regimes=regimes, target_violation_prob=target_violation_prob,
        tolerance=tolerance, max_traces=max_traces)
    return reports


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
                "mean_objective_difference": _json_float(self.mean_objective_difference),
                "difference_interval": [_json_float(self.difference_interval[0]),
                                        _json_float(self.difference_interval[1])],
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

    def __post_init__(self):
        if self.overall_verdict not in VERDICTS:
            raise UncertaintyError(f"CompositionReport overall_verdict {self.overall_verdict!r} is not one of {VERDICTS}")

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": COMPOSITION_SCHEMA_VERSION, "protocol_id": self.protocol_id,
                "protocol_digest": self.protocol_digest, "search": self.search.to_dict(),
                "verifications": [v.to_dict() for v in self.verifications],
                "comparisons": [c.to_dict() for c in self.comparisons],
                "overall_verdict": self.overall_verdict}

    def digest(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _paired_comparisons_from_outcomes(
    candidates: Sequence[OrbitalCandidate], selected: str, regimes: Sequence[Regime],
    outcomes_by_regime: Mapping[Regime, tuple[int, dict[str, dict[str, Any]]]],
    confidence: float,
) -> tuple[BaselineComparison, ...]:
    """Compute paired winner vs baseline differences from the verification pass's shared draws."""
    baseline = next((c for c in candidates if c.is_nominal_baseline), None)
    if baseline is None or baseline.name == selected:
        return ()
    comparisons: list[BaselineComparison] = []
    for regime in regimes:
        n, outcomes = outcomes_by_regime[regime]
        sel_entry = outcomes[selected]
        base_entry = outcomes[baseline.name]
        diffs = [
            sel_obj - base_obj
            for sel_obj, base_obj in zip(sel_entry["per_draw_objectives"], base_entry["per_draw_objectives"])
            if sel_obj is not None and base_obj is not None
        ]
        if len(diffs) == n:
            mean_diff, lo, hi = _paired_t_interval(diffs, confidence)
        else:
            mean_diff = float(np.mean(diffs)) if diffs else math.nan
            lo, hi = math.nan, math.nan
        comparisons.append(BaselineComparison(
            regime, selected, baseline.name, mean_diff, (lo, hi),
            sel_entry["violations"], base_entry["violations"], n))
    return tuple(comparisons)


def compose_and_verify(candidates: Sequence[OrbitalCandidate], evaluator: Evaluator,
                       protocol: OrbitalUncertaintyProtocol | None = None,
                       search_regime: Regime = Regime.NOMINAL,
                       regimes: Sequence[Regime] = (Regime.NOMINAL, Regime.SHIFTED),
                       target_violation_prob: float = 0.05,
                       tolerance: float = 0.0,
                       max_traces: int = 8) -> CompositionReport:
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
    protocol = _check_protocol(protocol)
    candidates = _check_candidates(candidates)
    evaluator = _check_evaluator(evaluator)
    regimes = _check_regimes(regimes)
    tolerance = _check_tolerance(tolerance)
    max_traces = _check_max_traces(max_traces)
    search = search_candidates(candidates, evaluator, protocol, regime=search_regime, tolerance=tolerance)
    verifications, outcomes_by_regime = _verify_candidates_with_outcomes(
        candidates, evaluator, protocol=protocol, search_result=search,
        regimes=regimes, target_violation_prob=target_violation_prob,
        tolerance=tolerance, max_traces=max_traces)
    comparisons = _paired_comparisons_from_outcomes(
        candidates, search.selected, regimes, outcomes_by_regime, protocol.budget.confidence)
    rank = {"qualified": 0, "inconclusive": 1, "rejected": 2, "falsified": 3}
    winner_verdicts = [v.verdict for v in verifications if v.candidate == search.selected]
    overall = max(winner_verdicts, key=lambda v: rank[v], default="inconclusive")
    return CompositionReport(protocol.protocol_id, protocol.digest(), search, verifications,
                             comparisons, overall)
